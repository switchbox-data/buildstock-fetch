"""Download tests that run against a fake NREL file server instead of the network."""

import asyncio
import io
import logging
import zipfile
from pathlib import Path

import httpx
import polars as pl
import pytest

from buildstock_fetch.annualcurves import _download_and_process_annual_results
from buildstock_fetch.building_ import Building
from buildstock_fetch.constants import OEDI_WEB_URL
from buildstock_fetch.main_new import download_and_process_all, list_buildings
from buildstock_fetch.shared import DownloadAndProcessProgress
from buildstock_fetch.types import FileType, normalize_upgrade_id
from tests.conftest import FakeOEDI, fake_load_curve_15min, fake_metadata_and_annual_results

BASELINE = normalize_upgrade_id("0")


async def test_metadata_is_written_for_every_state_that_shares_one_source_file(fake_oedi: FakeOEDI, tmp_path: Path):
    # The 2021 releases and res_2024_tmy3_1 keep every state in one national metadata file.
    states = ("CA", "MA")
    buildings = [b for state in states for b in list_buildings("res_2021_tmy3_1", state, BASELINE, 3)]
    assert len({b.metadata_path for b in buildings}) == 1
    fake_oedi.add_parquet(buildings[0].metadata_path, fake_metadata_and_annual_results(buildings))

    await download_and_process_all(tmp_path, buildings, ["metadata"])

    for state in states:
        written = pl.read_parquet(tmp_path / "res_2021_tmy3_1" / "metadata" / f"state={state}" / "upgrade=00")
        assert set(written["bldg_id"]) == {b.id for b in buildings if b.state == state}


async def test_annual_results_are_written_for_every_output_that_shares_one_source_file(
    fake_oedi: FakeOEDI, tmp_path: Path
):
    # No release shares an annual results file between outputs today. This covers the same loop as metadata.
    first = Building(1, "res_2024_amy2018_2", BASELINE, "NY", None)
    second = Building(2, "res_2024_amy2018_2", BASELINE, "NY", None)
    fake_oedi.add_parquet("annual.parquet", fake_metadata_and_annual_results([first, second]))

    async with httpx.AsyncClient() as client:
        _ = await _download_and_process_annual_results(
            tmp_path,
            client,
            OEDI_WEB_URL + "annual.parquet",
            {Path("first.parquet"): [first], Path("second.parquet"): [second]},
            DownloadAndProcessProgress(0, 1, "test"),
            asyncio.Semaphore(1),
        )

    assert pl.read_parquet(tmp_path / "first.parquet")["bldg_id"].to_list() == [1]
    assert pl.read_parquet(tmp_path / "second.parquet")["bldg_id"].to_list() == [2]


async def test_weather_download_is_retried_after_a_server_error(fake_oedi: FakeOEDI, tmp_path: Path):
    building = list_buildings("res_2022_amy2012_1", "NY", BASELINE, 1)[0]
    weather_path = building.weather_path
    assert weather_path is not None
    fake_oedi.add(weather_path, b"date_time,dry_bulb\n")
    fake_oedi.fail(weather_path, times=2)

    await download_and_process_all(tmp_path, [building], ["weather"])

    assert (tmp_path / building.file_path("weather")).read_bytes() == b"date_time,dry_bulb\n"
    assert fake_oedi.count("GET", weather_path) == 3


RELEASE = "res_2024_amy2018_2"


def two_ny_buildings() -> list[Building]:
    return list_buildings(RELEASE, "NY", BASELINE, 2)


async def test_download_returns_the_files_it_wrote(fake_oedi: FakeOEDI, tmp_path: Path):
    buildings = two_ny_buildings()
    # In this release one file per state and upgrade holds both the metadata and the annual results.
    fake_oedi.add_parquet(buildings[0].metadata_path, fake_metadata_and_annual_results(buildings))
    for building in buildings:
        fake_oedi.add_parquet(building.load_curve_15min_path, fake_load_curve_15min(RELEASE, building.id))
    file_types: list[FileType] = ["metadata", "load_curve_15min", "load_curve_hourly", "load_curve_annual"]

    result = await download_and_process_all(tmp_path, buildings, file_types)

    assert result.failed == []
    assert len(result.paths) == len(set(result.paths)) == 6
    assert set(result.paths) == {p for p in tmp_path.rglob("*") if p.is_file()}
    assert set(result.paths) == {tmp_path / b.file_path(file_type) for b in buildings for file_type in file_types}


async def test_download_returns_what_failed_instead_of_raising(fake_oedi: FakeOEDI, tmp_path: Path):
    found, missing = two_ny_buildings()
    fake_oedi.add_parquet(found.load_curve_15min_path, fake_load_curve_15min(RELEASE, found.id))

    result = await download_and_process_all(tmp_path, [found, missing], ["load_curve_15min", "load_curve_hourly"])

    assert set(result.paths) == {tmp_path / found.file_path(_) for _ in ("load_curve_15min", "load_curve_hourly")}
    assert {(f.file_type, f.path) for f in result.failed} == {
        ("load_curve_15min", tmp_path / missing.file_path("load_curve_15min")),
        ("load_curve_hourly", tmp_path / missing.file_path("load_curve_hourly")),
    }
    assert all("404" in f.reason for f in result.failed)
    assert not any(f.path.exists() for f in result.failed)


async def test_one_curve_that_cannot_be_built_does_not_lose_the_others(fake_oedi: FakeOEDI, tmp_path: Path):
    building = two_ny_buildings()[0]
    # Without the columns the aggregation rules name, the hourly curve cannot be built. The 15-minute copy can.
    incomplete = fake_load_curve_15min(RELEASE, building.id).select("timestamp", "bldg_id")
    fake_oedi.add_parquet(building.load_curve_15min_path, incomplete)

    result = await download_and_process_all(tmp_path, [building], ["load_curve_15min", "load_curve_hourly"])

    assert result.paths == [tmp_path / building.file_path("load_curve_15min")]
    assert [(f.file_type, f.path) for f in result.failed] == [
        ("load_curve_hourly", tmp_path / building.file_path("load_curve_hourly"))
    ]


async def test_a_file_missing_from_the_energy_model_archive_is_reported(fake_oedi: FakeOEDI, tmp_path: Path):
    building = two_ny_buildings()[0]
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zip_file:
        zip_file.writestr("in.xml", "<HPXML/>")
    fake_oedi.add(building.energy_models_path, archive.getvalue())

    result = await download_and_process_all(tmp_path, [building], ["hpxml", "schedule"])

    assert result.paths == [tmp_path / building.file_path("hpxml")]
    assert result.paths[0].read_text() == "<HPXML/>"
    assert [(f.file_type, f.path) for f in result.failed] == [("schedule", tmp_path / building.file_path("schedule"))]


async def test_a_file_type_the_state_does_not_have_is_skipped_with_a_warning(
    fake_oedi: FakeOEDI, tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    # Nothing is attempted, so it is not a failed download.
    with caplog.at_level(logging.WARNING):
        result = await download_and_process_all(tmp_path, two_ny_buildings(), ["weather"])

    assert result.paths == []
    assert result.failed == []
    assert "Weather files are not available for res_2024_amy2018_2 in NY: skipped 2 buildings" in caplog.text
    assert fake_oedi.requests == []
