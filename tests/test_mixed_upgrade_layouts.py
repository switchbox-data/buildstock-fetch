"""Tests for MixedUpgradeScenario on load curves stored in either layout, on disk and in S3.

The load curves are made up: a few hourly rows for each of 20 real Rhode Island buildings,
at baseline (upgrade 0) and at upgrade 2. A building's values differ between the two
upgrades, so a test can tell which upgrade a row was read from. The tests need no network:
the S3 ones run against the fake S3 server of conftest.py.
"""

import logging
import shutil
from collections.abc import Collection
from pathlib import Path
from typing import Any, Literal

import polars as pl
import pytest

from buildstock_fetch.bulk import convert_load_curves
from buildstock_fetch.mixed_upgrade import MixedUpgradeScenario
from tests.test_bulk import RELEASE, ROWS, SMALL_SIZES, STATE, building_frame, puma_by_bldg_id, write_metadata

BUILDINGS = 20
UPGRADE = 2
# A quarter of the buildings adopt the upgrade in year 0, half by year 1 and all by year 2.
SCENARIO = {UPGRADE: [0.25, 0.5, 1.0]}
ELECTRICITY = "out.electricity.total.energy_consumption"
COLUMNS = ["year", "bldg_id", "upgrade_id", "timestamp", ELECTRICITY]

Stored = Literal["per_building", "both", "bulk"]
FOLDERS: dict[Stored, list[str]] = {
    "per_building": ["load_curve_hourly"],
    "both": ["load_curve_hourly", "load_curve_hourly_bulk"],
    "bulk": ["load_curve_hourly_bulk"],
}


def load_curve(bldg_id: int, upgrade: int) -> pl.DataFrame:
    """A building's made-up hourly load curve at one upgrade."""
    return building_frame(bldg_id).with_columns(pl.col(ELECTRICITY) + 1_000_000 * upgrade)


def write_data(data_path: Path, bldg_ids: list[int], stored: Stored, without: Collection[int] = ()) -> Path:
    """Write the metadata of the buildings and their hourly load curves at both upgrades.

    Args:
        stored: The layout or layouts the load curves are stored in.
        without: Buildings that get no load curve at upgrade 2, in either layout.
    """
    release_dir = data_path / RELEASE
    for upgrade in (0, UPGRADE):
        folder = release_dir / "load_curve_hourly" / f"state={STATE}" / f"upgrade={upgrade:02d}"
        folder.mkdir(parents=True)
        for bldg_id in bldg_ids:
            if upgrade == 0 or bldg_id not in without:
                load_curve(bldg_id, upgrade).write_parquet(folder / f"{bldg_id}-{upgrade}.parquet")
        write_metadata(release_dir, bldg_ids, upgrade=f"{upgrade:02d}")
    if stored != "per_building":
        convert_load_curves(data_path, RELEASE, "bulk", **SMALL_SIZES)
    if stored == "bulk":
        shutil.rmtree(release_dir / "load_curve_hourly")
    assert sorted(path.name for path in release_dir.iterdir()) == [*FOLDERS[stored], "metadata"]
    return data_path


def upload(s3: Any, bucket: str, data_path: Path) -> str:
    """Copy a data folder to the fake S3 server, and return its URL."""
    for path in sorted((data_path / RELEASE).rglob("*.parquet")):
        s3.put_object(Bucket=bucket, Key=f"data/{path.relative_to(data_path).as_posix()}", Body=path.read_bytes())
    return f"s3://{bucket}/data"


def scenario(data_path: Path | str) -> MixedUpgradeScenario:
    """The scenario over a data folder. The same buildings adopt in the same years every time."""
    return MixedUpgradeScenario(data_path, "test", RELEASE, states=STATE, random=42, scenario=SCENARIO)  # type: ignore[arg-type]


def adopter_in_year_1(tmp_path: Path, bldg_ids: list[int]) -> int:
    """A building that is at baseline in year 0 and on the upgrade from year 1.

    Who adopts when depends on the metadata and the random seed only, so it is read from a
    scenario over a folder that holds the metadata alone.
    """
    write_metadata(tmp_path / "plan" / RELEASE, bldg_ids)
    upgrade_of = scenario(tmp_path / "plan").materialized_scenario
    return next(bldg_id for bldg_id in bldg_ids if (upgrade_of[0][bldg_id], upgrade_of[1][bldg_id]) == (0, UPGRADE))


def expected_rows(mus: MixedUpgradeScenario) -> pl.DataFrame:
    """Every building's load curve in every year, at the upgrade the scenario assigns it that year."""
    frames = [
        load_curve(bldg_id, upgrade).with_columns(
            pl.lit(year, dtype=pl.Int32).alias("year"),
            pl.lit(upgrade, dtype=pl.Int32).alias("upgrade_id"),
        )
        for year, upgrade_of_building in mus.materialized_scenario.items()
        for bldg_id, upgrade in upgrade_of_building.items()
    ]
    return pl.concat(frames).select(COLUMNS).sort(COLUMNS)


@pytest.fixture(scope="module")
def bldg_ids() -> list[int]:
    return sorted(puma_by_bldg_id(RELEASE, STATE))[:BUILDINGS]


@pytest.mark.parametrize("in_s3", [False, True], ids=["on-disk", "in-s3"])
def test_scenario_reads_hourly_load_curves_stored_only_in_the_bulk_layout(
    in_s3: bool, tmp_path: Path, bldg_ids: list[int], request: pytest.FixtureRequest, caplog: pytest.LogCaptureFixture
) -> None:
    """The upgrades of the bulk layout count as stored, so nothing is reported missing.

    bsf 1.6.7 looked for upgrades in `load_curve_hourly/` only, and raised FileNotFoundError here.
    """
    data_path: Path | str = write_data(tmp_path / "data", bldg_ids, "bulk")
    if in_s3:
        data_path = upload(request.getfixturevalue("s3"), request.getfixturevalue("bucket"), tmp_path / "data")
    mus = scenario(data_path)

    with caplog.at_level(logging.WARNING, logger="buildstock_fetch"):
        rows = mus.read_load_curve_hourly().select(COLUMNS).collect().sort(COLUMNS)

    assert rows.equals(expected_rows(mus))
    # Year by year: every building is there, and the right number of them are on the upgrade.
    adopters = rows.filter(pl.col("upgrade_id") == UPGRADE).group_by("year").agg(pl.col("bldg_id").n_unique())
    assert dict(adopters.iter_rows()) == {0: 5, 1: 10, 2: 20}
    assert rows.group_by("year").agg(pl.col("bldg_id").n_unique())["bldg_id"].to_list() == [BUILDINGS] * 3
    assert rows.height == 3 * BUILDINGS * ROWS
    assert not caplog.records


@pytest.mark.parametrize("in_s3", [False, True], ids=["on-disk", "in-s3"])
@pytest.mark.parametrize("stored", list(FOLDERS))
def test_building_with_no_load_curve_at_its_upgrade_is_reported_in_every_layout(
    stored: Stored,
    in_s3: bool,
    tmp_path: Path,
    bldg_ids: list[int],
    request: pytest.FixtureRequest,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The warning used to come from the names of per-building files, so nothing was reported
    for an upgrade that had a bulk folder."""
    missing = adopter_in_year_1(tmp_path, bldg_ids)
    data_path: Path | str = write_data(tmp_path / "data", bldg_ids, stored, without=[missing])
    if in_s3:
        data_path = upload(request.getfixturevalue("s3"), request.getfixturevalue("bucket"), tmp_path / "data")

    with caplog.at_level(logging.WARNING, logger="buildstock_fetch"):
        scenario(data_path).read_load_curve_hourly()

    # The building is on the upgrade in years 1 and 2, and is reported for each.
    assert [record.getMessage() for record in caplog.records] == [
        f"load_curve_hourly: 1 of the {adopters} buildings on upgrade 2 in year_idx {year} have no load curve "
        f"stored at that upgrade, so their rows are missing (example IDs: [{missing}])"
        for year, adopters in ((1, 10), (2, 20))
    ]


def test_building_stored_in_one_layout_only_is_read_and_not_reported(
    tmp_path: Path, bldg_ids: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    """Both layouts are stored, and at upgrade 2 they hold different buildings. Either layout counts."""
    only_a_file, only_in_bulk = adopter_in_year_1(tmp_path, bldg_ids), bldg_ids[0]
    data_path = write_data(tmp_path / "data", bldg_ids, "both", without=[only_a_file])
    # One building is downloaded after the conversion, and another loses its per-building file.
    files = data_path / RELEASE / "load_curve_hourly" / f"state={STATE}" / f"upgrade={UPGRADE:02d}"
    load_curve(only_a_file, UPGRADE).write_parquet(files / f"{only_a_file}-{UPGRADE}.parquet")
    (files / f"{only_in_bulk}-{UPGRADE}.parquet").unlink()
    mus = scenario(data_path)
    stored = mus.baseline_reader.stored_buildings("load_curve_hourly", str(UPGRADE), [only_a_file, only_in_bulk])
    assert sorted(stored.select("bldg_id", "per_building", "bulk").rows()) == sorted([
        (only_a_file, True, False),
        (only_in_bulk, False, True),
    ])

    with caplog.at_level(logging.WARNING, logger="buildstock_fetch"):
        rows = mus.read_load_curve_hourly().select(COLUMNS).collect().sort(COLUMNS)

    assert rows.equals(expected_rows(mus))
    assert not caplog.records
