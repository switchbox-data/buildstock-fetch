"""Tests for what a load curve download does when buildings fail: which it retries, what it
writes, what it logs, and what a second run downloads. They run against a fake NREL file server.
"""

import warnings
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from buildstock_fetch import __version__, loadcurves
from buildstock_fetch.building_ import Building
from buildstock_fetch.download_errors import ERROR_LOG_NAME, read_error_log, update_error_log
from buildstock_fetch.loadcurves import SCRATCH_FOLDER, LoadCurve, expected_rows
from buildstock_fetch.main import FetchResult, fetch_bldg_data
from buildstock_fetch.main_new import download_and_process_all, list_buildings
from buildstock_fetch.read import BuildStockRead, MissingBuildingsWarning
from buildstock_fetch.shared import FailedDownload
from buildstock_fetch.types import ReleaseKey, normalize_upgrade_id
from tests.conftest import FakeOEDI, fake_load_curve_15min
from tests.test_bulk import write_per_building
from tests.test_fetch_bldg_data import run_bsf, serve

RELEASE: ReleaseKey = "res_2024_amy2018_2"
BASELINE = normalize_upgrade_id("0")
# tenacity tries a download 9 times. The last pass, after the other buildings, is one more.
TRIES_BEFORE_THE_LAST_PASS = 9

# The real rule, kept from before the fake_oedi fixture swaps in the one for two-hour files.
rows_in_a_whole_year = expected_rows


def two_ny_buildings() -> list[Building]:
    return list_buildings(RELEASE, "NY", BASELINE, 2)


def serve_load_curve(fake_oedi: FakeOEDI, *buildings: Building) -> None:
    for building in buildings:
        fake_oedi.add_parquet(building.load_curve_15min_path, fake_load_curve_15min(RELEASE, building.id))


def downloads(fake_oedi: FakeOEDI, building: Building) -> int:
    return fake_oedi.count("GET", building.load_curve_15min_path)


# --- Which failures are retried ---


async def test_a_building_nrel_does_not_have_is_asked_for_once(fake_oedi: FakeOEDI, tmp_path: Path):
    found, missing = two_ny_buildings()
    serve_load_curve(fake_oedi, found)

    result = await download_and_process_all(tmp_path, [found, missing], ["load_curve_15min"])

    assert downloads(fake_oedi, missing) == 1
    assert result.paths == [tmp_path / found.file_path("load_curve_15min")]
    assert [(f.building, f.file_type, f.kind) for f in result.failed] == [(missing, "load_curve_15min", "not_found")]
    assert "404" in result.failed[0].reason


async def test_a_network_failure_is_retried_until_it_works(fake_oedi: FakeOEDI, tmp_path: Path):
    building = two_ny_buildings()[0]
    serve_load_curve(fake_oedi, building)
    fake_oedi.fail(building.load_curve_15min_path, times=2)

    result = await download_and_process_all(tmp_path, [building], ["load_curve_15min"])

    assert downloads(fake_oedi, building) == 3
    assert result.paths == [tmp_path / building.file_path("load_curve_15min")]
    assert result.failed == []


async def test_a_file_that_arrives_damaged_is_downloaded_again(fake_oedi: FakeOEDI, tmp_path: Path):
    building = two_ny_buildings()[0]
    serve_load_curve(fake_oedi, building)
    fake_oedi.cut_short(building.load_curve_15min_path, times=1)

    result = await download_and_process_all(tmp_path, [building], ["load_curve_15min", "load_curve_hourly"])

    assert downloads(fake_oedi, building) == 2
    assert result.failed == []
    assert pl.read_parquet(tmp_path / building.file_path("load_curve_hourly")).height == 2


async def test_a_download_that_keeps_failing_can_recover_on_the_last_pass(fake_oedi: FakeOEDI, tmp_path: Path):
    steady, flaky = two_ny_buildings()
    serve_load_curve(fake_oedi, steady, flaky)
    fake_oedi.fail(flaky.load_curve_15min_path, times=TRIES_BEFORE_THE_LAST_PASS)

    result = await download_and_process_all(tmp_path, [steady, flaky], ["load_curve_15min"])

    assert downloads(fake_oedi, flaky) == TRIES_BEFORE_THE_LAST_PASS + 1
    assert downloads(fake_oedi, steady) == 1
    assert set(result.paths) == {tmp_path / b.file_path("load_curve_15min") for b in (steady, flaky)}
    assert result.failed == []
    assert result.error_logs == []
    assert not (tmp_path / RELEASE / ERROR_LOG_NAME).exists()


async def test_a_download_that_never_recovers_is_in_the_error_log(fake_oedi: FakeOEDI, tmp_path: Path):
    steady, broken = two_ny_buildings()
    serve_load_curve(fake_oedi, steady, broken)
    fake_oedi.fail(broken.load_curve_15min_path, times=100)

    result = await download_and_process_all(tmp_path, [steady, broken], ["load_curve_15min", "load_curve_hourly"])

    assert downloads(fake_oedi, broken) == TRIES_BEFORE_THE_LAST_PASS + 1
    # Everything that worked is written.
    assert set(result.paths) == {tmp_path / steady.file_path(_) for _ in ("load_curve_15min", "load_curve_hourly")}
    assert {(f.file_type, f.kind) for f in result.failed} == {
        ("load_curve_15min", "network"),
        ("load_curve_hourly", "network"),
    }
    assert result.error_logs == [tmp_path / RELEASE / ERROR_LOG_NAME]
    log = read_error_log(tmp_path / RELEASE)
    assert log.drop("error", "time").to_dicts() == [
        {
            "bldg_id": broken.id,
            "release": RELEASE,
            "state": "NY",
            "upgrade": 0,
            "file_type": file_type,
            "kind": "network",
            "bsf_version": __version__,
        }
        for file_type in ("load_curve_15min", "load_curve_hourly")
    ]
    assert all("503" in error for error in log["error"])
    assert all(datetime.fromisoformat(time).tzinfo is not None for time in log["time"])


def test_the_bsf_command_exits_with_an_error_code_and_names_the_log_when_a_download_never_recovers(
    fake_oedi: FakeOEDI, tmp_path: Path
):
    buildings = [b for u in ("0", "1") for b in list_buildings(RELEASE, "NY", normalize_upgrade_id(u), 2)]
    serve(fake_oedi, buildings)
    fake_oedi.fail(buildings[0].load_curve_15min_path, times=100)

    result = run_bsf(tmp_path, ("load_curve_15min",))

    assert result.exit_code == 1
    assert "Downloaded 3 files" in result.output
    assert "1 files could not be downloaded" in result.output
    assert ERROR_LOG_NAME in result.output.replace("\n", "")
    assert read_error_log(tmp_path / RELEASE)["bldg_id"].to_list() == [buildings[0].id]


def test_fetch_bldg_data_still_unpacks_as_two_lists_and_says_what_kind_each_failure_is(
    fake_oedi: FakeOEDI, tmp_path: Path
):
    found, missing, broken = list_buildings(RELEASE, "NY", BASELINE, 3)
    serve_load_curve(fake_oedi, found, broken)
    fake_oedi.fail(broken.load_curve_15min_path, times=100)

    result = fetch_bldg_data([found, missing, broken], ["load_curve_15min"], tmp_path)
    paths, failed = result

    assert isinstance(result, FetchResult)
    assert paths == [tmp_path / found.file_path("load_curve_15min")]
    assert set(failed) == {str(tmp_path / b.file_path("load_curve_15min")) for b in (missing, broken)}
    assert [f.building for f in result.not_found_failures] == [missing]
    assert [f.building for f in result.network_failures] == [broken]
    assert result.processing_failures == []
    assert not result.ok
    assert result.error_logs == [tmp_path / RELEASE / ERROR_LOG_NAME]
    assert read_error_log(tmp_path / RELEASE).sort("kind")["kind"].to_list() == ["network", "not_found"]


def serve_file_the_hourly_curve_cannot_be_built_from(fake_oedi: FakeOEDI, building: Building) -> None:
    """A whole 15-minute file that lacks the columns the aggregation rules name."""
    incomplete = fake_load_curve_15min(RELEASE, building.id).select("timestamp", "bldg_id")
    fake_oedi.add_parquet(building.load_curve_15min_path, incomplete)


async def test_a_curve_that_cannot_be_built_is_a_processing_failure_and_is_not_downloaded_again(
    fake_oedi: FakeOEDI, tmp_path: Path
):
    building = two_ny_buildings()[0]
    serve_file_the_hourly_curve_cannot_be_built_from(fake_oedi, building)

    result = await download_and_process_all(tmp_path, [building], ["load_curve_15min", "load_curve_hourly"])

    # The same file would give the same error, so neither the retries nor the last pass ask for it again.
    assert downloads(fake_oedi, building) == 1
    assert result.paths == [tmp_path / building.file_path("load_curve_15min")]
    assert [(f.file_type, f.kind) for f in result.failed] == [("load_curve_hourly", "processing")]
    assert read_error_log(tmp_path / RELEASE).select("file_type", "kind").rows() == [
        ("load_curve_hourly", "processing")
    ]


def test_the_bsf_command_exits_with_an_error_code_and_says_so_when_a_curve_cannot_be_built(
    fake_oedi: FakeOEDI, tmp_path: Path
):
    buildings = [b for u in ("0", "1") for b in list_buildings(RELEASE, "NY", normalize_upgrade_id(u), 2)]
    serve(fake_oedi, buildings)
    serve_file_the_hourly_curve_cannot_be_built_from(fake_oedi, buildings[0])

    result = run_bsf(tmp_path, ("load_curve_hourly",))

    assert result.exit_code == 1
    assert "Downloaded 3 files" in result.output
    assert "1 files were downloaded but could not be built" in result.output
    assert "could not be downloaded" not in result.output


def test_a_result_is_ok_when_nothing_is_missing_except_files_nrel_does_not_have(fake_oedi: FakeOEDI, tmp_path: Path):
    found, missing = two_ny_buildings()
    serve_load_curve(fake_oedi, found)

    result = fetch_bldg_data([found, missing], ["load_curve_15min"], tmp_path)

    assert [f.building for f in result.not_found_failures] == [missing]
    assert result.ok


async def test_a_building_listed_once_per_county_is_downloaded_once(fake_oedi: FakeOEDI, tmp_path: Path):
    # Some ComStock releases list a building in each county it is in. Its load curve is one file.
    release: ReleaseKey = "com_2024_amy2018_2"
    in_two_counties = [Building(7, release, BASELINE, "RI", county) for county in ("G4400010", "G4400030")]
    assert len({b.file_path("load_curve_hourly") for b in in_two_counties}) == 1
    fake_oedi.add_parquet(in_two_counties[0].load_curve_15min_path, fake_load_curve_15min(release, 7))

    result = await download_and_process_all(tmp_path, in_two_counties, ["load_curve_15min", "load_curve_hourly"])

    assert downloads(fake_oedi, in_two_counties[0]) == 1
    assert result.failed == []
    assert set(result.paths) == {
        tmp_path / in_two_counties[0].file_path(_) for _ in ("load_curve_15min", "load_curve_hourly")
    }


# --- The check against the request ---


def a_year_of_15_minute_rows(bldg_id: int, days: int = 365) -> pl.DataFrame:
    """A 15-minute file with the rows of a whole year. Only the columns the 15-minute copy needs."""
    rows = days * 96
    start = datetime(2018, 1, 1, 0, 15)
    return pl.DataFrame({
        "timestamp": pl.datetime_range(start, start + timedelta(minutes=15 * (rows - 1)), "15m", eager=True),
        "bldg_id": [bldg_id] * rows,
    })


def test_a_complete_load_curve_has_a_whole_year_of_rows():
    assert rows_in_a_whole_year("res_2024_amy2018_2", "load_curve_15min") == 35_040
    assert rows_in_a_whole_year("res_2024_amy2018_2", "load_curve_hourly") == 8_760
    assert rows_in_a_whole_year("res_2024_amy2018_2", "load_curve_daily") == 365
    assert rows_in_a_whole_year("res_2024_amy2018_2", "load_curve_monthly") == 12
    # The 2022 ResStock releases with 2012 weather keep 29 February. The 2025 ones with 2012 weather cover 365 days.
    assert rows_in_a_whole_year("res_2022_amy2012_1", "load_curve_hourly") == 8_784
    assert rows_in_a_whole_year("res_2022_amy2012_1.1", "load_curve_15min") == 35_136
    assert rows_in_a_whole_year("res_2025_amy2012_1", "load_curve_hourly") == 8_760
    assert rows_in_a_whole_year("com_2025_amy2012_2", "load_curve_hourly") == 8_760


async def test_a_file_without_a_whole_year_of_rows_is_not_written(
    fake_oedi: FakeOEDI, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(loadcurves, "expected_rows", rows_in_a_whole_year)
    whole, short = two_ny_buildings()
    fake_oedi.add_parquet(whole.load_curve_15min_path, a_year_of_15_minute_rows(whole.id))
    fake_oedi.add_parquet(short.load_curve_15min_path, a_year_of_15_minute_rows(short.id, days=364))

    result = await download_and_process_all(tmp_path, [whole, short], ["load_curve_15min"])

    assert result.paths == [tmp_path / whole.file_path("load_curve_15min")]
    assert pl.read_parquet(result.paths[0]).height == 35_040
    assert [(f.building, f.kind) for f in result.failed] == [(short, "network")]
    assert "has 34,944 rows, and a complete one has 35,040" in result.failed[0].reason
    assert not (tmp_path / short.file_path("load_curve_15min")).exists()
    assert read_error_log(tmp_path / RELEASE)["bldg_id"].to_list() == [short.id]


# --- Running the same request again ---


async def test_a_rerun_requests_only_the_missing_buildings(fake_oedi: FakeOEDI, tmp_path: Path):
    there, late, never = list_buildings(RELEASE, "NY", BASELINE, 3)
    serve_load_curve(fake_oedi, there, late)
    fake_oedi.fail(late.load_curve_15min_path, times=TRIES_BEFORE_THE_LAST_PASS + 1)
    file_types = ["load_curve_15min", "load_curve_hourly"]
    first = await download_and_process_all(tmp_path, [there, late, never], file_types)
    assert {f.building for f in first.failed} == {late, never}
    assert set(read_error_log(tmp_path / RELEASE)["bldg_id"]) == {late.id, never.id}
    fake_oedi.requests.clear()

    second = await download_and_process_all(tmp_path, [there, late, never], file_types)

    assert downloads(fake_oedi, there) == 0
    assert downloads(fake_oedi, late) == 1
    assert downloads(fake_oedi, never) == 1
    assert set(second.already_there) == {tmp_path / there.file_path(_) for _ in file_types}
    assert set(second.paths) == {tmp_path / late.file_path(_) for _ in file_types}
    assert {(f.building, f.kind) for f in second.failed} == {(never, "not_found")}
    # The log lists what is missing now: the building that arrived is taken out of it.
    assert set(read_error_log(tmp_path / RELEASE)["bldg_id"]) == {never.id}


async def test_a_rerun_writes_only_the_curves_a_building_lacks(fake_oedi: FakeOEDI, tmp_path: Path):
    building = two_ny_buildings()[0]
    serve_load_curve(fake_oedi, building)
    await download_and_process_all(tmp_path, [building], ["load_curve_15min"])
    copy = tmp_path / building.file_path("load_curve_15min")
    written_at = copy.stat().st_mtime_ns

    result = await download_and_process_all(tmp_path, [building], ["load_curve_15min", "load_curve_hourly"])

    assert result.already_there == [copy]
    assert result.paths == [tmp_path / building.file_path("load_curve_hourly")]
    assert copy.stat().st_mtime_ns == written_at


async def test_when_the_log_has_no_rows_left_it_is_deleted(fake_oedi: FakeOEDI, tmp_path: Path):
    building = two_ny_buildings()[0]
    await download_and_process_all(tmp_path, [building], ["load_curve_15min"])
    assert (tmp_path / RELEASE / ERROR_LOG_NAME).exists()
    serve_load_curve(fake_oedi, building)

    result = await download_and_process_all(tmp_path, [building], ["load_curve_15min"])

    assert result.failed == []
    assert not (tmp_path / RELEASE / ERROR_LOG_NAME).exists()


async def test_redownload_downloads_what_is_already_there(fake_oedi: FakeOEDI, tmp_path: Path):
    building = two_ny_buildings()[0]
    serve_load_curve(fake_oedi, building)
    await download_and_process_all(tmp_path, [building], ["load_curve_15min"])

    result = await download_and_process_all(tmp_path, [building], ["load_curve_15min"], redownload=True)

    assert downloads(fake_oedi, building) == 2
    assert result.already_there == []
    assert result.paths == [tmp_path / building.file_path("load_curve_15min")]


def test_the_bsf_command_downloads_only_what_is_missing_unless_told_to_redownload(fake_oedi: FakeOEDI, tmp_path: Path):
    buildings = [b for u in ("0", "1") for b in list_buildings(RELEASE, "NY", normalize_upgrade_id(u), 2)]
    serve(fake_oedi, buildings)
    assert run_bsf(tmp_path, ("load_curve_15min",)).exit_code == 0

    again = run_bsf(tmp_path, ("load_curve_15min",))

    assert again.exit_code == 0
    assert "Downloaded 0 files" in again.output
    assert "4 load curve files were already there" in again.output
    assert all(downloads(fake_oedi, building) == 1 for building in buildings)

    everything = run_bsf(tmp_path, ("load_curve_15min",), extra=("--redownload",))

    assert everything.exit_code == 0
    assert "Downloaded 4 files" in everything.output
    assert all(downloads(fake_oedi, building) == 2 for building in buildings)


# --- A run that stops partway ---


async def test_an_interrupted_run_leaves_no_damaged_file_behind(
    fake_oedi: FakeOEDI, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    building = two_ny_buildings()[0]
    serve_load_curve(fake_oedi, building)
    write = loadcurves._write_load_curve_aggregate
    half_written: list[Path] = []

    def stop_halfway(target_path: Path, file_path: Path, aggregate: LoadCurve, building: Building) -> None:
        write(target_path, file_path, aggregate, building)
        target_path.write_bytes(target_path.read_bytes()[: target_path.stat().st_size // 2])
        half_written.append(target_path)
        msg = "the run stopped here"
        raise RuntimeError(msg)

    monkeypatch.setattr(loadcurves, "_write_load_curve_aggregate", stop_halfway)
    interrupted = await download_and_process_all(tmp_path, [building], ["load_curve_hourly"])

    # The half-written file never had the building's name, and nothing is in the data folders.
    data_folder = (tmp_path / building.file_path("load_curve_hourly")).parent
    assert [path.parent for path in half_written] != [data_folder]
    assert interrupted.paths == []
    assert list(tmp_path.rglob("*.parquet")) == []

    # A run that is killed can't tidy up, and leaves the half-written file in the scratch folder.
    half_written[0].parent.mkdir(parents=True)
    half_written[0].write_bytes(b"half a file")
    monkeypatch.setattr(loadcurves, "_write_load_curve_aggregate", write)
    rerun = await download_and_process_all(tmp_path, [building], ["load_curve_hourly"])

    assert rerun.failed == []
    assert pl.read_parquet(tmp_path / building.file_path("load_curve_hourly")).height == 2
    assert not (tmp_path / RELEASE / SCRATCH_FOLDER).exists()
    # The data folder holds Parquet files only, so Polars can scan it.
    assert pl.scan_parquet(data_folder).collect().height == 2


async def test_a_damaged_file_left_under_the_real_name_is_downloaded_again(fake_oedi: FakeOEDI, tmp_path: Path):
    # Versions of bsf before the scratch folder wrote straight to the real name, so a killed run could leave this.
    building = two_ny_buildings()[0]
    serve_load_curve(fake_oedi, building)
    damaged = tmp_path / building.file_path("load_curve_15min")
    damaged.parent.mkdir(parents=True)
    damaged.write_bytes(b"PAR1 and then the run was killed")

    result = await download_and_process_all(tmp_path, [building], ["load_curve_15min"])

    assert result.already_there == []
    assert result.paths == [damaged]
    assert pl.read_parquet(damaged).height == 8


# --- The error log ---


def failure(building: Building, kind: str = "network", reason: str = "ReadTimeout: timed out") -> FailedDownload:
    return FailedDownload("load_curve_hourly", Path("unused"), reason, kind, building)  # type: ignore[arg-type]


def test_the_error_log_keeps_the_rows_of_files_a_download_did_not_ask_for(tmp_path: Path):
    ny_first, ny_second = two_ny_buildings()
    ri = list_buildings(RELEASE, "RI", BASELINE, 1)[0]
    update_error_log(tmp_path, [(ri, "load_curve_hourly")], [failure(ri, "not_found")])
    update_error_log(
        tmp_path,
        [(ny_first, "load_curve_hourly"), (ny_second, "load_curve_hourly")],
        [failure(ny_first), failure(ny_second)],
    )

    # A later download of New York only: one building arrived, and one failed for another reason.
    path = update_error_log(
        tmp_path,
        [(ny_first, "load_curve_hourly"), (ny_second, "load_curve_hourly")],
        [failure(ny_second, reason="ConnectError: connection\nreset")],
    )

    assert path == tmp_path / ERROR_LOG_NAME
    log = read_error_log(tmp_path)
    assert log.select("state", "bldg_id", "kind", "error").rows() == [
        ("NY", ny_second.id, "network", "ConnectError: connection reset"),
        ("RI", ri.id, "not_found", "ReadTimeout: timed out"),
    ]
    # One line per row, so the log can be read with grep.
    assert len(path.read_text().splitlines()) == 1 + 2


async def test_the_error_log_is_not_in_a_folder_that_holds_data(fake_oedi: FakeOEDI, tmp_path: Path):
    found, missing = two_ny_buildings()
    serve_load_curve(fake_oedi, found)

    await download_and_process_all(tmp_path, [found, missing], ["load_curve_15min"])

    assert (tmp_path / RELEASE / ERROR_LOG_NAME).exists()
    # Polars refuses to scan a folder that holds files of two types.
    assert pl.scan_parquet(tmp_path / RELEASE / "load_curve_15min").collect().height == 8


# --- Reading ---

RI_IDS = [b.id for b in list_buildings(RELEASE, "RI", BASELINE, 6)]


@pytest.fixture
def ri_with_three_missing(tmp_path: Path) -> Path:
    """A data folder with hourly curves for three RI buildings, and an error log that lists three more."""
    write_per_building(tmp_path / RELEASE, RI_IDS[:3])
    missing = list_buildings(RELEASE, "RI", BASELINE, 6)[3:]
    update_error_log(
        tmp_path / RELEASE,
        [(building, "load_curve_hourly") for building in missing],
        [failure(missing[0], "not_found"), failure(missing[1]), failure(missing[2], "processing")],
    )
    return tmp_path


def test_a_read_that_covers_buildings_in_the_error_log_warns_with_their_number(ri_with_three_missing: Path):
    reader = BuildStockRead(ri_with_three_missing, RELEASE, states="RI")

    with pytest.warns(MissingBuildingsWarning) as caught:
        frame = reader.read_load_curve_hourly()

    message = str(caught[0].message)
    assert "load_curve_hourly: 3 of the buildings this read covers could not be downloaded" in message
    assert "(1 that NREL does not have, 1 whose download failed and may work if it is run again," in message
    assert "1 that were downloaded but whose load curve could not be built)" in message
    assert str(ri_with_three_missing / RELEASE / ERROR_LOG_NAME) in message
    # The rows of the other buildings are returned as usual. Nothing is filled in for the missing ones.
    assert set(frame.collect()["bldg_id"]) == set(RI_IDS[:3])


def test_the_warning_counts_only_the_listed_buildings_that_are_missing(ri_with_three_missing: Path):
    reader = BuildStockRead(ri_with_three_missing, RELEASE, states="RI")

    with pytest.warns(MissingBuildingsWarning, match="1 of the buildings this read covers"):
        reader.read_load_curve_hourly(building_ids=[RI_IDS[0], RI_IDS[4]])


def test_a_read_that_covers_no_missing_building_does_not_warn(ri_with_three_missing: Path):
    reader = BuildStockRead(ri_with_three_missing, RELEASE, states="RI")

    with warnings.catch_warnings():
        warnings.simplefilter("error", MissingBuildingsWarning)
        reader.read_load_curve_hourly(building_ids=RI_IDS[:3])
        # The log lists hourly curves of upgrade 0. Nothing is known to be missing from another file type.
        write_per_building(ri_with_three_missing / RELEASE, RI_IDS[:3], "load_curve_daily")
        reader.read_load_curve_daily()
