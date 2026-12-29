"""Tests for fetch_bldg_data, the Python API for downloading. They run against a fake NREL file server."""

import _thread
import asyncio
import signal
import threading
import time
from collections.abc import Collection
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from buildstock_fetch import main
from buildstock_fetch.building import BuildingID
from buildstock_fetch.building_ import Building, UnavailableFileTypeError
from buildstock_fetch.cli.main import app, log_memory_every
from buildstock_fetch.main import fetch_bldg_data, fetch_bldg_ids
from buildstock_fetch.main_new import list_buildings
from buildstock_fetch.shared import DownloadResult
from buildstock_fetch.types import normalize_upgrade_id
from tests.conftest import FakeOEDI, fake_load_curve_15min, fake_metadata_and_annual_results

RELEASE = "res_2024_amy2018_2"
BASELINE = normalize_upgrade_id("0")
FILE_TYPES = ("metadata", "load_curve_15min", "load_curve_hourly", "load_curve_annual")
UPGRADES = ("0", "1")


def two_ny_bldg_ids() -> list[BuildingID]:
    return fetch_bldg_ids("resstock", "2024", "amy2018", "2", "NY", "0")[:2]


def serve(fake_oedi: FakeOEDI, buildings: Collection[Building]) -> None:
    """Make the fake server hold the metadata, annual results and 15-minute curves of these buildings."""
    for building in buildings:
        fake_oedi.add_parquet(building.metadata_path, fake_metadata_and_annual_results(buildings))
        fake_oedi.add_parquet(building.load_curve_15min_path, fake_load_curve_15min(building.release, building.id))


def files_in(folder: Path) -> set[Path]:
    return {path for path in folder.rglob("*") if path.is_file()}


def test_fetch_bldg_data_writes_the_files_and_returns_their_paths(fake_oedi: FakeOEDI, tmp_path: Path):
    buildings = list_buildings(RELEASE, "NY", BASELINE, 2)
    serve(fake_oedi, buildings)

    paths, failed = fetch_bldg_data(two_ny_bldg_ids(), FILE_TYPES, tmp_path)

    assert failed == []
    assert set(paths) == files_in(tmp_path)
    assert set(paths) == {tmp_path / b.file_path(file_type) for b in buildings for file_type in FILE_TYPES}


def run_bsf(
    output_directory: Path,
    file_types: Collection[str],
    states: Collection[str] = ("NY",),
    extra: Collection[str] = (),
) -> Any:
    """Run the bsf command for the first 2 buildings of each state and upgrade."""
    return CliRunner().invoke(
        app,
        [
            *("--product", "resstock", "--release_year", "2024", "--weather_file", "amy2018", "--release_version", "2"),
            *("--states", " ".join(states), "--upgrade_id", " ".join(UPGRADES), "--file_type", " ".join(file_types)),
            *("--output_directory", str(output_directory), "--sample", "2"),
            *extra,
        ],
    )


def test_the_bsf_command_and_fetch_bldg_data_write_identical_files(fake_oedi: FakeOEDI, tmp_path: Path):
    states = ("NY", "RI")
    serve(
        fake_oedi,
        [b for s in states for u in UPGRADES for b in list_buildings(RELEASE, s, normalize_upgrade_id(u), 2)],
    )

    from_command = run_bsf(tmp_path / "command", FILE_TYPES, states)
    assert from_command.exit_code == 0, from_command.output
    bldg_ids = [
        bldg_id
        for state in states
        for upgrade in UPGRADES
        for bldg_id in fetch_bldg_ids("resstock", "2024", "amy2018", "2", state, upgrade)[:2]
    ]
    paths, failed = fetch_bldg_data(bldg_ids, FILE_TYPES, tmp_path / "python")

    def contents(folder: Path) -> dict[Path, bytes]:
        return {path.relative_to(folder): path.read_bytes() for path in files_in(folder)}

    assert failed == []
    assert set(paths) == files_in(tmp_path / "python")
    # 2 states x 2 upgrades, each with a metadata file, an annual results file, and 2 curves for each of 2 buildings.
    assert len(paths) == 2 * 2 * (1 + 1 + 2 * 2)
    assert contents(tmp_path / "command") == contents(tmp_path / "python")


def test_the_bsf_command_exits_with_an_error_code_when_a_download_fails(fake_oedi: FakeOEDI, tmp_path: Path):
    # A script that runs bsf has only the exit code to go by.
    found, *failing = [b for u in UPGRADES for b in list_buildings(RELEASE, "NY", normalize_upgrade_id(u), 2)]
    serve(fake_oedi, [found, *failing])
    for building in failing:
        fake_oedi.fail(building.load_curve_15min_path, times=100)

    result = run_bsf(tmp_path, ("load_curve_15min",))

    assert result.exit_code == 1
    assert "Downloaded 1 files" in result.output
    assert "3 files could not be downloaded" in result.output
    assert set(tmp_path.rglob("*.parquet")) == {tmp_path / found.file_path("load_curve_15min")}


def test_the_bsf_command_exits_normally_when_the_only_missing_files_are_ones_nrel_does_not_have(
    fake_oedi: FakeOEDI, tmp_path: Path
):
    # No run can get these, so a script should not stop for them. They are warned about and logged.
    found = list_buildings(RELEASE, "NY", normalize_upgrade_id("0"), 1)
    serve(fake_oedi, found)

    result = run_bsf(tmp_path, ("load_curve_15min",))

    assert result.exit_code == 0
    assert "Downloaded 1 files" in result.output
    assert "3 files are missing because NREL does not have them" in result.output
    assert "could not be downloaded" not in result.output
    assert "download_errors.csv" in result.output.replace("\n", "")
    assert set(tmp_path.rglob("*.parquet")) == {tmp_path / found[0].file_path("load_curve_15min")}


def test_the_bsf_command_exits_normally_when_every_download_works(fake_oedi: FakeOEDI, tmp_path: Path):
    serve(fake_oedi, [b for u in UPGRADES for b in list_buildings(RELEASE, "NY", normalize_upgrade_id(u), 2)])

    result = run_bsf(tmp_path, ("load_curve_15min",))

    assert result.exit_code == 0
    assert "Downloaded 4 files" in result.output
    assert "could not be downloaded" not in result.output


def test_the_bsf_command_exits_normally_when_a_state_has_no_weather_files(fake_oedi: FakeOEDI, tmp_path: Path):
    # Nothing can be downloaded and nothing was attempted. The command says so, and it is not an error.
    result = run_bsf(tmp_path, ("weather",))

    assert result.exit_code == 0
    assert "The following state is not available for weather files: NY" in result.output
    assert "Downloaded 0 files" in result.output
    assert fake_oedi.requests == []


def test_logmem_reports_memory_use_until_the_block_ends(capsys: pytest.CaptureFixture[str]):
    with log_memory_every(0.01):
        time.sleep(0.3)

    assert "RSS Memory Usage" in capsys.readouterr().out
    assert [thread for thread in threading.enumerate() if thread.name == "buildstock-fetch-logmem"] == []


def test_fetch_bldg_data_takes_building_objects_too(fake_oedi: FakeOEDI, tmp_path: Path):
    buildings = list_buildings(RELEASE, "NY", BASELINE, 2)
    serve(fake_oedi, buildings)

    from_buildings, _ = fetch_bldg_data(buildings, FILE_TYPES, tmp_path / "a")
    from_bldg_ids, _ = fetch_bldg_data(two_ny_bldg_ids(), FILE_TYPES, tmp_path / "b")

    assert {p.relative_to(tmp_path / "a") for p in from_buildings} == {
        p.relative_to(tmp_path / "b") for p in from_bldg_ids
    }


def test_fetch_bldg_data_returns_the_downloads_that_failed(fake_oedi: FakeOEDI, tmp_path: Path):
    found, missing = list_buildings(RELEASE, "NY", BASELINE, 2)
    serve(fake_oedi, [found])

    paths, failed = fetch_bldg_data(two_ny_bldg_ids(), ("load_curve_15min",), tmp_path)

    assert paths == [tmp_path / found.file_path("load_curve_15min")]
    assert failed == [str(tmp_path / missing.file_path("load_curve_15min"))]


async def test_fetch_bldg_data_works_when_an_event_loop_is_already_running(fake_oedi: FakeOEDI, tmp_path: Path):
    # As in a Jupyter notebook. asyncio.run raises RuntimeError here.
    assert asyncio.get_running_loop().is_running()
    buildings = list_buildings(RELEASE, "NY", BASELINE, 2)
    serve(fake_oedi, buildings)

    paths, failed = fetch_bldg_data(two_ny_bldg_ids(), FILE_TYPES, tmp_path)

    assert failed == []
    assert set(paths) == files_in(tmp_path)
    assert len(paths) == 6


def test_interrupting_a_download_running_in_its_own_thread_stops_it():
    # In a notebook the download runs in a second thread. Interrupting the cell has to stop that thread too.
    # A shell can start pytest with interrupts ignored (as a background job). Handle them as usual here.
    previous_handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    running = threading.Event()
    stopped = threading.Event()

    async def download_until_stopped() -> None:
        running.set()
        try:
            # Far longer than the test needs. It ends the test if the interrupt never arrives.
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            stopped.set()
            raise

    def interrupt_once_running() -> None:
        if running.wait(10):
            _thread.interrupt_main()

    interrupter = threading.Thread(target=interrupt_once_running)
    interrupter.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            main._run_in_new_thread(download_until_stopped())
    finally:
        interrupter.join()
        signal.signal(signal.SIGINT, previous_handler)

    assert stopped.is_set()


def test_fetch_bldg_data_finds_each_county_a_comstock_building_is_in(fake_oedi: FakeOEDI, tmp_path: Path):
    # This release stores metadata by county. A BuildingID has no county, and one ID can be in several.
    in_ri = list_buildings("com_2024_amy2018_2", "RI", BASELINE)
    bldg_id = in_ri[0].id
    in_each_county = [b for b in in_ri if b.id == bldg_id]
    serve(fake_oedi, in_each_county)
    requested = BuildingID(bldg_id, "2", "2024", "comstock", "amy2018", "0", "RI")

    paths, failed = fetch_bldg_data([requested], ("metadata",), tmp_path)

    assert failed == []
    assert paths == [tmp_path / in_each_county[0].file_path("metadata")]
    assert {path for method, path in fake_oedi.requests if method == "GET"} == {b.metadata_path for b in in_each_county}


@pytest.fixture
def engine_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace the downloader with one that records how it was called."""
    calls: list[dict[str, Any]] = []

    async def record(target_folder: Path, buildings: Any, file_types: Any, **options: Any) -> DownloadResult:
        calls.append({"target_folder": target_folder, "buildings": buildings, "file_types": file_types, **options})
        return DownloadResult()

    monkeypatch.setattr(main, "download_and_process_all", record)
    return calls


@pytest.mark.parametrize(
    ("options", "expected_max_tasks"),
    [({}, 15), ({"max_workers": 3}, 3), ({"max_tasks": 7}, 7), ({"max_workers": 7, "max_tasks": 7}, 7)],
)
def test_max_workers_is_the_older_name_for_max_tasks(
    engine_calls: list[dict[str, Any]], tmp_path: Path, options: dict[str, int], expected_max_tasks: int
):
    _ = fetch_bldg_data(two_ny_bldg_ids(), ("metadata",), tmp_path, **options)

    assert engine_calls[0]["max_tasks"] == expected_max_tasks


def test_max_workers_and_max_tasks_must_agree(engine_calls: list[dict[str, Any]], tmp_path: Path):
    with pytest.raises(ValueError, match="pass only one of them"):
        _ = fetch_bldg_data(two_ny_bldg_ids(), ("metadata",), tmp_path, max_workers=3, max_tasks=7)
    assert engine_calls == []


def test_the_newer_settings_are_passed_to_the_downloader(engine_calls: list[dict[str, Any]], tmp_path: Path):
    _ = fetch_bldg_data(
        two_ny_bldg_ids(), "metadata", str(tmp_path), max_tasks=4, max_connections=8, max_processing_tasks=2
    )

    call = engine_calls[0]
    assert (call["max_tasks"], call["max_connections"], call["max_processing_tasks"]) == (4, 8, 2)
    assert call["target_folder"] == tmp_path
    assert call["file_types"] == {"metadata"}
    assert call["buildings"] == list_buildings(RELEASE, "NY", BASELINE, 2)


def test_weather_states_is_accepted_and_ignored(engine_calls: list[dict[str, Any]], tmp_path: Path):
    with pytest.warns(DeprecationWarning, match="weather_states is no longer needed"):
        _ = fetch_bldg_data(two_ny_bldg_ids(), ("metadata",), tmp_path, weather_states=["NY"])
    assert len(engine_calls) == 1


def test_no_buildings_downloads_nothing(engine_calls: list[dict[str, Any]], tmp_path: Path):
    assert fetch_bldg_data([], ("metadata",), tmp_path) == ([], [])
    assert engine_calls == []


def test_an_unknown_file_type_is_refused(engine_calls: list[dict[str, Any]], tmp_path: Path):
    with pytest.raises(ValueError, match="Unknown file type: 'load_curve_weekly'"):
        _ = fetch_bldg_data(two_ny_bldg_ids(), ("metadata", "load_curve_weekly"), tmp_path)
    assert engine_calls == []


def test_a_file_type_the_release_does_not_offer_is_refused(engine_calls: list[dict[str, Any]], tmp_path: Path):
    bldg_ids = fetch_bldg_ids("resstock", "2021", "tmy3", "1", "NY", "0")[:1]
    with pytest.raises(UnavailableFileTypeError):
        _ = fetch_bldg_data(bldg_ids, ("metadata", "hpxml"), tmp_path)
    assert engine_calls == []


def test_a_building_that_is_not_in_its_release_and_state_is_refused(engine_calls: list[dict[str, Any]], tmp_path: Path):
    real = two_ny_bldg_ids()[0]
    in_the_wrong_state = BuildingID(real.bldg_id, "2", "2024", "resstock", "amy2018", "0", "RI")
    with pytest.raises(ValueError, match=rf"1 building\(s\) are not in their release and state: {real.bldg_id}"):
        _ = fetch_bldg_data([real, in_the_wrong_state], ("metadata",), tmp_path)
    assert engine_calls == []
