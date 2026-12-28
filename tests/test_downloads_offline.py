"""Download tests that run against a fake NREL file server instead of the network."""

import asyncio
from pathlib import Path

import httpx
import polars as pl

from buildstock_fetch.annualcurves import _download_and_process_annual_results
from buildstock_fetch.building_ import Building
from buildstock_fetch.constants import OEDI_WEB_URL
from buildstock_fetch.main_new import download_and_process_all, list_buildings
from buildstock_fetch.shared import DownloadAndProcessProgress
from buildstock_fetch.types import normalize_upgrade_id
from tests.conftest import FakeOEDI, fake_metadata_and_annual_results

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
