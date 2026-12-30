"""Tests for reading load curves that are in S3 from the bulk layout or per-building files.

They run against the fake S3 server of conftest.py, so they need no AWS account and no
network. The load curves are a year of made-up hourly values for 24 real Rhode Island
buildings: 0.3 MB per building, so that a download is mostly data, as with real files.
"""

import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import polars as pl
import pytest

from buildstock_fetch.bulk import convert_load_curves
from buildstock_fetch.layout_choice import Estimate
from buildstock_fetch.read import BuildStockRead, PerBuildingFilesFasterWarning
from tests.test_bulk import RELEASE, STATE, puma_by_bldg_id, write_metadata

pytest.importorskip("moto.server", reason="the S3 tests need moto: install the 'test' extra")
werkzeug_serving = pytest.importorskip("werkzeug.serving")

HOURS = 8760
BUILDINGS = 24
PER_BUILDING = f"load_curve_hourly/state={STATE}/upgrade=00"
BULK = f"load_curve_hourly_bulk/state={STATE}/upgrade=00"
VALUES = [f"out.{index}.energy_consumption" for index in range(4)]
SETTINGS = {"download_mb_per_second": 100.0, "seconds_per_request": 0.02}


@pytest.fixture(scope="module")
def bldg_ids() -> list[int]:
    return sorted(puma_by_bldg_id(RELEASE, STATE))[:BUILDINGS]


@pytest.fixture(scope="module")
def local(tmp_path_factory: pytest.TempPathFactory, bldg_ids: list[int]) -> Path:
    """The data folder on disk, in both layouts: 4 buildings per row group, 12 per file."""
    data_path = tmp_path_factory.mktemp("year")
    folder = data_path / RELEASE / PER_BUILDING
    folder.mkdir(parents=True)
    hours = [datetime(2018, 1, 1) + timedelta(hours=hour) for hour in range(HOURS)]
    for bldg_id in bldg_ids:
        rng = random.Random(bldg_id)
        pl.DataFrame({
            "timestamp": pl.Series(hours, dtype=pl.Datetime("us")),
            **{name: [rng.random() for _ in range(HOURS)] for name in VALUES},
            "bldg_id": pl.Series([bldg_id] * HOURS, dtype=pl.Int64),
        }).write_parquet(folder / f"{bldg_id}-0.parquet")
    write_metadata(data_path / RELEASE, bldg_ids)
    convert_load_curves(data_path, RELEASE, "bulk", rows_per_row_group=HOURS * 4, rows_per_file=HOURS * 12)
    return data_path


@pytest.fixture(scope="module")
def data_url(s3: Any, local: Path) -> str:
    """The same data folder in S3."""
    s3.create_bucket(Bucket="bsf-read-test")
    for path in sorted((local / RELEASE).rglob("*.parquet")):
        key = f"data/{path.relative_to(local).as_posix()}"
        s3.put_object(Bucket="bsf-read-test", Key=key, Body=path.read_bytes())
    return "s3://bsf-read-test/data"


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Every request the fake server answers from here on: its method, and the key or the listed prefix."""
    seen: list[tuple[str, str]] = []

    def log_request(self: Any, code: object = "-", size: object = "-") -> None:
        path, _, query = unquote(self.path).partition("?")
        seen.append((self.command, path if "." in path.rsplit("/", 1)[-1] else f"{path}?{query}"))

    monkeypatch.setattr(werkzeug_serving.WSGIRequestHandler, "log_request", log_request)
    return seen


def in_order(frame: pl.LazyFrame) -> pl.DataFrame:
    return frame.collect().sort("bldg_id", "timestamp")


@pytest.fixture(scope="module")
def per_building_only_url(s3: Any, local: Path) -> str:
    """A second bucket that holds the per-building files only, as a download leaves it."""
    s3.create_bucket(Bucket="bsf-read-test-per-building")
    for path in sorted((local / RELEASE / PER_BUILDING).glob("*.parquet")):
        key = f"data/{RELEASE}/{PER_BUILDING}/{path.name}"
        s3.put_object(Bucket="bsf-read-test-per-building", Key=key, Body=path.read_bytes())
    return "s3://bsf-read-test-per-building/data"


@pytest.mark.parametrize("columns", [None, ["bldg_id", "timestamp", VALUES[0]]], ids=["all-columns", "three-columns"])
def test_reader_gives_the_same_rows_from_either_layout_in_s3_as_on_disk(
    data_url: str, local: Path, bldg_ids: list[int], columns: list[str] | None
) -> None:
    listed = bldg_ids[2:20:3]
    on_disk = BuildStockRead(local, RELEASE, states=STATE, **SETTINGS)
    expected = in_order(on_disk.read_load_curve_hourly("0", listed, columns, layout="per_building"))
    in_s3 = BuildStockRead(data_url, RELEASE, states=STATE, **SETTINGS)

    for layout in ("bulk", "per_building", "auto"):
        frame = in_s3.read_load_curve_hourly("0", listed, columns, layout=layout)  # type: ignore[arg-type]
        assert in_order(frame).equals(expected), layout
    assert expected.height == len(listed) * HOURS
    everything = in_order(in_s3.read_load_curve_hourly("0", columns=columns))
    assert everything.equals(in_order(on_disk.read_load_curve_hourly("0", columns=columns)))


@pytest.mark.parametrize("columns", [None, ["timestamp", VALUES[0]]], ids=["all-columns", "two-columns"])
@pytest.mark.parametrize("count", [1, 6, 24])
def test_estimate_counts_the_requests_polars_makes(
    data_url: str, bldg_ids: list[int], requests: list[tuple[str, str]], columns: list[str] | None, count: int
) -> None:
    """The estimate is only as good as its count of requests. This checks it against Polars itself."""
    listed = bldg_ids[:: BUILDINGS // count][:count]
    bsr = BuildStockRead(data_url, RELEASE, states=STATE, **SETTINGS)
    bsr.read_load_curve_hourly("0", listed, columns)
    (choice,) = bsr.last_layout_choices
    estimates: dict[str, Estimate | None] = {"bulk": choice.bulk, "per_building": choice.per_building}

    for layout, estimate in estimates.items():
        frame = bsr.read_load_curve_hourly("0", listed, columns, layout=layout)  # type: ignore[arg-type]
        requests.clear()
        rows = frame.collect().height
        made = len(requests)

        assert estimate is not None
        assert rows == count * HOURS
        assert {key.rsplit("/", 2)[-2] for _, key in requests} == {"upgrade=00"}, "Polars listed a folder"
        assert abs(estimate.requests - made) <= max(1, 0.2 * made), (layout, estimate.requests, made)


def test_reader_asks_s3_only_about_the_listed_buildings(
    per_building_only_url: str, bldg_ids: list[int], requests: list[tuple[str, str]]
) -> None:
    """A state has tens of thousands of per-building files. Reading three must not list or open the rest."""
    bsr = BuildStockRead(per_building_only_url, RELEASE, states=STATE, **SETTINGS)
    not_stored = 10**9
    requests.clear()

    frame = bsr.read_load_curve_hourly("0", [bldg_ids[3], bldg_ids[8], bldg_ids[15], not_stored])
    preparing = list(requests)
    found = frame.collect()

    asked_about = sorted(key.rsplit("/", 1)[-1] for method, key in preparing if method == "HEAD")
    assert asked_about == sorted(
        f"{bldg_id}-0.parquet" for bldg_id in (bldg_ids[3], bldg_ids[8], bldg_ids[15], not_stored)
    )
    # Finding the folders of each layout: the states, and each state's upgrades. Never the files of an upgrade.
    listings = [key for method, key in preparing if method == "GET"]
    assert len(listings) <= 4
    assert not [key for key in listings if "upgrade=00" in key]
    assert sorted(found["bldg_id"].unique().to_list()) == [bldg_ids[3], bldg_ids[8], bldg_ids[15]]
    opened = {key.rsplit("/", 1)[-1] for _, key in requests[len(preparing) :]}
    assert opened == {f"{bldg_id}-0.parquet" for bldg_id in (bldg_ids[3], bldg_ids[8], bldg_ids[15])}


def test_footers_are_read_once_and_the_connection_is_measured_once(
    data_url: str, bldg_ids: list[int], requests: list[tuple[str, str]]
) -> None:
    bsr = BuildStockRead(data_url, RELEASE, states=STATE)
    requests.clear()

    bsr.read_load_curve_hourly("0", bldg_ids[:3])
    first = len(requests)
    (choice,) = bsr.last_layout_choices
    requests.clear()
    bsr.read_load_curve_hourly("0", bldg_ids[5:9])
    second = [key for _, key in requests if "part-" in key]

    assert choice.bulk is not None and choice.per_building is not None
    assert choice.bulk.seconds > 0 and choice.per_building.seconds > 0
    # The second read only lists the bulk folder again, to see that its files are the same.
    assert second == []
    assert len(requests) < first


def test_warning_for_a_bucket_says_how_to_get_the_files_into_it(s3: Any, local: Path, bldg_ids: list[int]) -> None:
    """bsf downloads to a disk, so for S3 the warning adds the command that copies the files to the bucket."""
    s3.create_bucket(Bucket="bsf-read-test-bulk")
    for path in sorted((local / RELEASE / BULK).glob("*.parquet")):
        s3.put_object(Bucket="bsf-read-test-bulk", Key=f"data/{RELEASE}/{BULK}/{path.name}", Body=path.read_bytes())
    bsr = BuildStockRead(
        "s3://bsf-read-test-bulk/data", RELEASE, states=STATE, download_mb_per_second=0.01, seconds_per_request=0.01
    )

    with pytest.warns(PerBuildingFilesFasterWarning) as caught:
        frame = bsr.read_load_curve_hourly("0", bldg_ids[5:6])

    message = str(caught[0].message)
    release_url = f"s3://bsf-read-test-bulk/data/{RELEASE}"
    assert (
        f"  bsf convert s3://bsf-read-test-bulk/data {RELEASE} --to per_building --file_type load_curve_hourly "
        f"--states {STATE} "
        "--upgrade_id 0 --bldg_ids_file bldg_ids.txt\n"
    ) in message
    assert message.endswith(
        "or download them from NREL again to a folder on your disk, and copy them to the bucket:\n"
        "  bsf --product resstock --release_year 2024 --weather_file amy2018 --release_version 2 "
        f"--file_type load_curve_hourly --states {STATE} --upgrade_id 0 --bldg_ids_file bldg_ids.txt "
        "--output_directory ./data\n"
        f"  aws s3 sync ./data/{RELEASE}/{PER_BUILDING}/ {release_url}/{PER_BUILDING}/"
    )
    assert frame.collect()["bldg_id"].unique().to_list() == [bldg_ids[5]]
