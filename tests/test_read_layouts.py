"""Tests for reading load curves from the bulk layout, per-building files, or whichever is faster.

Everything here is offline. The per-building files are the made-up ones of test_bulk.py:
they belong to real Rhode Island buildings of res_2024_amy2018_2, so their PUMAs come from
the building list that ships with bsf.
"""

import logging
import random
import re
import shlex
import shutil
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from buildstock_fetch import read
from buildstock_fetch.bulk import BulkBuilding, convert_load_curves, write_bulk_load_curves
from buildstock_fetch.cli.main import app
from buildstock_fetch.layout_choice import row_group_stats, row_groups_to_read, split_by_puma
from buildstock_fetch.mixed_upgrade import MixedUpgradeScenario
from buildstock_fetch.read import (
    BuildStockRead,
    LayoutNotFoundError,
    NoUpgradesFoundError,
    PerBuildingFilesFasterWarning,
    UpgradeNotFoundError,
)
from tests.test_bulk import (
    BUILDINGS,
    RELEASE,
    ROWS,
    SMALL_SIZES,
    STATE,
    building_frame,
    puma_by_bldg_id,
    write_metadata,
    write_per_building,
)

PER_BUILDING = Path("load_curve_hourly") / f"state={STATE}" / "upgrade=00"
BULK = Path("load_curve_hourly_bulk") / f"state={STATE}" / "upgrade=00"
ELECTRICITY = "out.electricity.total.energy_consumption"

# Connections that make one part of the estimate decide: the time per request, or the bytes.
ONLY_REQUESTS_COUNT = {"download_mb_per_second": 1e6, "seconds_per_request": 1.0}
ONLY_BYTES_COUNT = {"download_mb_per_second": 0.001, "seconds_per_request": 1e-9}


@pytest.fixture(scope="module")
def ri_pumas() -> dict[int, str | None]:
    return puma_by_bldg_id(RELEASE, STATE)


@pytest.fixture(scope="module")
def bldg_ids(ri_pumas: dict[int, str | None]) -> list[int]:
    """Fifty RI buildings. In ID order they are scattered across RI's seven PUMAs."""
    return sorted(ri_pumas)[:BUILDINGS]


@pytest.fixture
def per_building_only(tmp_path: Path, bldg_ids: list[int]) -> Path:
    """A data folder with hourly per-building files for fifty RI buildings, as a download leaves it."""
    write_per_building(tmp_path / RELEASE, bldg_ids)
    write_metadata(tmp_path / RELEASE, bldg_ids)
    return tmp_path


@pytest.fixture
def both(per_building_only: Path) -> Path:
    """The same data folder after converting to the bulk layout: 8 buildings per row group, 20 per file."""
    convert_load_curves(per_building_only, RELEASE, "bulk", **SMALL_SIZES)
    return per_building_only


@pytest.fixture
def bulk_only(both: Path) -> Path:
    shutil.rmtree(both / RELEASE / "load_curve_hourly")
    return both


def reader(data_path: Path, **settings: float) -> BuildStockRead:
    return BuildStockRead(data_path, RELEASE, states=STATE, **(settings or ONLY_REQUESTS_COUNT))  # type: ignore[arg-type]


def in_order(frame: pl.LazyFrame) -> pl.DataFrame:
    """The rows in a fixed order. The two layouts return the same rows in a different order."""
    return frame.collect().sort("state", "upgrade", "bldg_id", "timestamp")


def one_puma(bldg_ids: list[int], pumas: dict[int, str | None]) -> list[int]:
    """The buildings of the PUMA with the most of the fifty."""
    counts: dict[str | None, list[int]] = {}
    for bldg_id in bldg_ids:
        counts.setdefault(pumas[bldg_id], []).append(bldg_id)
    return max(counts.values(), key=len)


# --- The same rows and columns from either layout ---


@pytest.mark.parametrize("listed", [None, "some", "all"])
@pytest.mark.parametrize("columns", [None, ["timestamp", "bldg_id", ELECTRICITY], ["upgrade", ELECTRICITY, "bldg_id"]])
def test_both_layouts_give_the_same_rows_and_columns(
    both: Path, bldg_ids: list[int], listed: str | None, columns: list[str] | None
) -> None:
    building_ids = {None: None, "some": bldg_ids[3:40:4], "all": bldg_ids}[listed]
    bsr = reader(both)

    from_bulk = bsr.read_load_curve_hourly("0", building_ids, columns, layout="bulk")
    from_files = bsr.read_load_curve_hourly("0", building_ids, columns, layout="per_building")
    chosen = bsr.read_load_curve_hourly("0", building_ids, columns)

    assert from_bulk.collect_schema() == from_files.collect_schema() == chosen.collect_schema()
    if columns is not None:
        assert from_bulk.collect_schema().names() == columns
        from_bulk, from_files, chosen = (frame.sort(columns) for frame in (from_bulk, from_files, chosen))
        assert from_bulk.collect().equals(from_files.collect())
        assert chosen.collect().equals(from_files.collect())
    else:
        assert in_order(from_bulk).equals(in_order(from_files))
        assert in_order(chosen).equals(in_order(from_files))
    assert from_files.select(pl.len()).collect().item() == len(building_ids or bldg_ids) * ROWS


def test_columns_are_the_ones_the_reader_returned_before_the_bulk_layout(both: Path, bldg_ids: list[int]) -> None:
    """Before, the reader scanned the whole per-building folder with hive partitioning and filtered."""
    listed = bldg_ids[::3]
    before = (
        pl.scan_parquet(str(both / RELEASE / "load_curve_hourly") + "/")
        .filter(pl.col("state").is_in([STATE]))
        .filter(pl.col("upgrade").is_in([0]))
        .filter(pl.col("bldg_id").is_in(listed))
    )
    bsr = reader(both)

    for layout in ("bulk", "per_building"):
        now = bsr.read_load_curve_hourly("0", listed, layout=layout)
        assert now.collect_schema() == before.collect_schema()
        assert in_order(now).equals(in_order(before))
    assert "in.puma" not in before.collect_schema().names()


def test_puma_and_bsf_version_are_read_from_the_bulk_layout_when_asked_for(
    both: Path, bldg_ids: list[int], ri_pumas: dict[int, str | None]
) -> None:
    bsr = reader(both, **ONLY_BYTES_COUNT)

    frame = bsr.read_load_curve_hourly("0", bldg_ids[:1], ["bldg_id", "in.puma", "bsf_version"]).collect()

    assert bsr.last_layout_choices[0].layout == "bulk"
    assert frame.columns == ["bldg_id", "in.puma", "bsf_version"]
    assert frame["in.puma"].unique().to_list() == [ri_pumas[bldg_ids[0]]]
    with pytest.raises(ValueError, match="only in the bulk layout"):
        bsr.read_load_curve_hourly("0", bldg_ids[:1], ["bldg_id", "in.puma"], layout="per_building")


def test_puma_can_not_be_read_where_only_per_building_files_are_stored(
    per_building_only: Path, bldg_ids: list[int]
) -> None:
    with pytest.raises(LayoutNotFoundError, match="is not stored as the bulk layout"):
        reader(per_building_only).read_load_curve_hourly("0", bldg_ids[:1], ["bldg_id", "in.puma"])


# --- Choosing a layout ---


def test_no_building_list_reads_the_bulk_layout_when_it_is_stored(both: Path) -> None:
    bsr = reader(both)

    frame = bsr.read_load_curve_hourly("0")

    assert [choice.layout for choice in bsr.last_layout_choices] == ["bulk"]
    assert frame.select(pl.len()).collect().item() == BUILDINGS * ROWS


def test_many_buildings_are_read_from_the_bulk_layout_when_requests_are_slow(both: Path, bldg_ids: list[int]) -> None:
    bsr = reader(both, **ONLY_REQUESTS_COUNT)

    bsr.read_load_curve_hourly("0", bldg_ids)

    (choice,) = bsr.last_layout_choices
    assert choice.layout == "bulk"
    assert choice.buildings == BUILDINGS
    assert choice.bulk is not None and choice.per_building is not None
    assert (choice.bulk.files, choice.per_building.files) == (3, BUILDINGS)
    # Each file: its size, its end, which holds the whole footer of a file this small, and its data.
    assert choice.per_building.requests == BUILDINGS * 3
    assert choice.bulk.requests < choice.per_building.requests / 5
    assert choice.bulk.seconds < choice.per_building.seconds


def test_one_building_is_read_from_its_own_file_when_downloading_is_slow(both: Path, bldg_ids: list[int]) -> None:
    bsr = reader(both, **ONLY_BYTES_COUNT)

    frame = bsr.read_load_curve_hourly("0", bldg_ids[10:11]).collect()

    (choice,) = bsr.last_layout_choices
    assert choice.layout == "per_building"
    assert choice.bulk is not None and choice.per_building is not None
    # The bulk layout would download the 8 buildings of a row group to get this one.
    assert choice.bulk.bytes > choice.per_building.bytes
    assert frame["bldg_id"].unique().to_list() == [bldg_ids[10]]


def test_choice_depends_on_how_the_listed_buildings_are_spread(
    both: Path, bldg_ids: list[int], ri_pumas: dict[int, str | None]
) -> None:
    """The same number of buildings: together in one PUMA, or one from here and one from there."""
    together = one_puma(bldg_ids, ri_pumas)
    by_puma, _ = split_by_puma(bldg_ids, STATE, read.release_building_list(RELEASE))
    scattered = [members[0] for members in by_puma.values()]
    scattered += [bldg_id for bldg_id in bldg_ids if bldg_id not in scattered][: len(together) - len(scattered)]
    assert len(scattered) == len(together)
    bsr = reader(both, **ONLY_BYTES_COUNT)

    bsr.read_load_curve_hourly("0", together)
    for_together = bsr.last_layout_choices[0]
    bsr.read_load_curve_hourly("0", scattered)
    for_scattered = bsr.last_layout_choices[0]

    assert for_together.bulk is not None and for_scattered.bulk is not None
    assert for_together.per_building is not None and for_scattered.per_building is not None
    # Together they are in one bulk file. Scattered, they are in all three.
    assert (for_together.bulk.files, for_scattered.bulk.files) == (1, 3)
    assert for_scattered.bulk.requests == 3 * for_together.bulk.requests
    assert for_scattered.bulk.bytes > 1.5 * for_together.bulk.bytes
    assert for_scattered.per_building.bytes == pytest.approx(for_together.per_building.bytes, rel=0.05)


def test_polars_reads_the_row_groups_the_estimate_counted(
    both: Path, bldg_ids: list[int], ri_pumas: dict[int, str | None], capfd: pytest.CaptureFixture[str]
) -> None:
    folder = both / RELEASE / BULK
    stored = [
        row_group
        for path in sorted(folder.glob("*.parquet"))
        for row_group in row_group_stats(pq.read_metadata(path), path.name)
    ]
    building_list = read.release_building_list(RELEASE)
    lists = {
        "one PUMA": one_puma(bldg_ids, ri_pumas),
        "one building": bldg_ids[20:21],
        "five scattered": bldg_ids[::10],
        "all": bldg_ids,
        "one that is not stored": [max(ri_pumas)],
    }
    bsr = reader(both)
    counted = 0
    for label, listed in lists.items():
        expected = row_groups_to_read(stored, *split_by_puma(listed, STATE, building_list), others_have_no_puma=True)
        frame = bsr.read_load_curve_hourly("0", listed, layout="bulk")
        capfd.readouterr()
        with pl.Config(verbose=True):
            found = frame.collect()
        told = re.findall(r"reading (\d+) / (\d+) row groups", capfd.readouterr().err)

        assert sorted(found["bldg_id"].unique().to_list()) == sorted(set(listed) & set(bldg_ids)), label
        if told:
            counted += 1
            assert sum(int(read_) for read_, _ in told) == len(expected), label
            # Polars is only given the files that hold a row group to read.
            assert len(told) == len({row_group.file for row_group in expected}), label
    if not counted:
        pytest.skip("this version of Polars doesn't say how many row groups it reads")


def test_layout_argument_forces_either_layout(both: Path, bldg_ids: list[int]) -> None:
    bsr = reader(both)
    for layout in ("bulk", "per_building"):
        for listed in (None, bldg_ids[:5]):
            frame = bsr.read_load_curve_hourly("0", listed, layout=layout)

            (choice,) = bsr.last_layout_choices
            assert choice.layout == layout
            assert choice.reason == f'layout="{layout}" was asked for.'
            assert frame.select(pl.len()).collect().item() == (5 if listed else BUILDINGS) * ROWS


def test_forcing_a_layout_that_is_not_stored_is_an_error(
    per_building_only: Path, bldg_ids: list[int], tmp_path_factory: pytest.TempPathFactory
) -> None:
    with pytest.raises(LayoutNotFoundError, match=f"bsf convert <data folder> {RELEASE} --to bulk"):
        reader(per_building_only).read_load_curve_hourly("0", bldg_ids[:5], layout="bulk")
    with pytest.raises(LayoutNotFoundError, match=f"load_curve_hourly for {STATE}, upgrade 0 "):
        reader(per_building_only).read_load_curve_hourly("0", layout="bulk")

    other = tmp_path_factory.mktemp("bulk-only")
    write_per_building(other / RELEASE, bldg_ids)
    write_metadata(other / RELEASE, bldg_ids)
    convert_load_curves(other, RELEASE, "bulk", **SMALL_SIZES)
    shutil.rmtree(other / RELEASE / "load_curve_hourly")
    with pytest.raises(LayoutNotFoundError, match="is not stored as per-building files"):
        reader(other).read_load_curve_hourly("0", bldg_ids[:5], layout="per_building")


def test_layout_argument_is_checked(both: Path) -> None:
    bsr = reader(both)

    with pytest.raises(ValueError, match='layout must be "auto", "bulk" or "per_building"'):
        bsr.read_load_curve_hourly("0", layout="fastest")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="metadata has one layout only"):
        bsr.read_parquets("metadata", "0", layout="bulk")


@pytest.mark.parametrize("setting", ["download_mb_per_second", "seconds_per_request"])
def test_connection_settings_must_be_more_than_zero(both: Path, setting: str) -> None:
    with pytest.raises(ValueError, match=f"{setting} must be more than 0"):
        BuildStockRead(both, RELEASE, states=STATE, **{setting: 0})  # type: ignore[arg-type]


def test_connection_is_measured_when_no_setting_is_given(
    both: Path, bldg_ids: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    bsr = BuildStockRead(both, RELEASE, states=STATE)

    with caplog.at_level(logging.INFO, logger="buildstock_fetch.read"):
        frame = bsr.read_load_curve_hourly("0", bldg_ids[:5])

    (choice,) = bsr.last_layout_choices
    assert choice.bulk is not None and choice.per_building is not None
    assert choice.bulk.seconds > 0 and choice.per_building.seconds > 0
    assert frame.select(pl.len()).collect().item() == 5 * ROWS
    assert any(record.message.startswith("Measured ") for record in caplog.records)


def test_one_setting_can_be_given_and_the_other_measured(both: Path, bldg_ids: list[int]) -> None:
    slow_requests = BuildStockRead(both, RELEASE, states=STATE, seconds_per_request=5.0)

    slow_requests.read_load_curve_hourly("0", bldg_ids)

    (choice,) = slow_requests.last_layout_choices
    assert choice.per_building is not None
    assert choice.per_building.seconds == pytest.approx(BUILDINGS * 3 / 10 * 5.0, rel=0.05)


def test_choice_is_logged_with_both_estimates(
    both: Path, bldg_ids: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    bsr = reader(both)

    with caplog.at_level(logging.INFO, logger="buildstock_fetch.read"):
        bsr.read_load_curve_hourly("0", bldg_ids)

    (message,) = [record.message for record in caplog.records if "reading" in record.message]
    assert message.startswith(f"load_curve_hourly, {STATE}, upgrade 0: reading the bulk layout. ")
    assert "It has the lower estimate for these 50 buildings." in message
    assert re.search(r"Bulk layout: about .* \(3 files, \d+ requests, \d+ MB\)\.", message)
    assert re.search(r"Per-building files: about .* \(50 files, 150 requests, \d+ MB\)\.", message)


# --- Folders that hold one layout, or layouts that differ ---


def test_folder_with_only_per_building_files_reads_as_before(per_building_only: Path, bldg_ids: list[int]) -> None:
    bsr = reader(per_building_only)

    everything = bsr.read_load_curve_hourly("0")
    assert [(choice.layout, choice.reason) for choice in bsr.last_layout_choices] == [
        ("per_building", "There is no bulk layout.")
    ]
    some = bsr.read_load_curve_hourly("0", [bldg_ids[7], bldg_ids[2], 10**9])
    (choice,) = bsr.last_layout_choices

    assert sorted(everything.collect()["bldg_id"].unique().to_list()) == bldg_ids
    assert sorted(some.collect()["bldg_id"].unique().to_list()) == [bldg_ids[2], bldg_ids[7]]
    assert (choice.layout, choice.bulk, choice.per_building) == ("per_building", None, None)


def test_listed_buildings_are_read_by_file_name_so_other_files_are_not_opened(
    per_building_only: Path, bldg_ids: list[int]
) -> None:
    """A file that isn't Parquet stops a read of the whole folder, but not a read of other buildings."""
    (per_building_only / RELEASE / PER_BUILDING / "999999999-0.parquet").write_bytes(b"not a parquet file")
    bsr = reader(per_building_only)

    frame = bsr.read_load_curve_hourly("0", bldg_ids[:3]).collect()

    assert sorted(frame["bldg_id"].unique().to_list()) == bldg_ids[:3]
    with pytest.raises(pl.exceptions.ComputeError):
        bsr.read_load_curve_hourly("0").collect()


def test_folder_with_only_the_bulk_layout(bulk_only: Path, bldg_ids: list[int]) -> None:
    bsr = reader(bulk_only)

    everything = bsr.read_load_curve_hourly()
    reason_for_everything = bsr.last_layout_choices[0].reason
    some = bsr.read_load_curve_hourly("0", bldg_ids[5:9])
    (choice,) = bsr.last_layout_choices

    assert sorted(everything.collect()["bldg_id"].unique().to_list()) == bldg_ids
    assert reason_for_everything == "There are no per-building files."
    assert sorted(some.collect()["bldg_id"].unique().to_list()) == bldg_ids[5:9]
    assert (choice.layout, choice.reason) == ("bulk", "There are no per-building files.")
    # Both are still estimated, to tell whether per-building files would be worth having.
    assert choice.bulk is not None and choice.per_building is not None
    assert choice.per_building.files == 4


def test_upgrades_are_found_in_either_layout(both: Path, bldg_ids: list[int]) -> None:
    """Upgrade 0 in both layouts, upgrade 1 as per-building files only, upgrade 2 in the bulk layout only."""
    release_dir = both / RELEASE
    write_per_building(release_dir, bldg_ids[:6], upgrade="01")
    write_per_building(release_dir, bldg_ids[:4], upgrade="02")
    convert_load_curves(release_dir.parent, release_dir.name, "bulk", upgrades=["2"], **SMALL_SIZES)
    shutil.rmtree(release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=02")
    bsr = reader(both)

    frame = bsr.read_load_curve_hourly().collect()

    assert bsr.stored_upgrades("load_curve_hourly")["upgrade"].to_list() == [0, 1, 2]
    assert [(choice.upgrade, choice.layout) for choice in bsr.last_layout_choices] == [
        ("0", "bulk"),
        ("1", "per_building"),
        ("2", "bulk"),
    ]
    assert frame.group_by("upgrade").agg(pl.col("bldg_id").n_unique()).sort("upgrade").rows() == [
        (0, 50),
        (1, 6),
        (2, 4),
    ]
    assert frame.schema["upgrade"] == pl.Int64
    with pytest.raises(UpgradeNotFoundError):
        bsr.read_load_curve_hourly("3")


def test_nothing_stored_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(NoUpgradesFoundError):
        reader(tmp_path).read_load_curve_hourly()
    with pytest.raises(NoUpgradesFoundError):
        reader(tmp_path).read_load_curve_hourly(upgrades=[])


@pytest.mark.parametrize("stored", ["both", "bulk_only", "per_building_only"])
def test_empty_lists_read_no_rows_but_keep_the_columns(stored: str, request: pytest.FixtureRequest) -> None:
    bsr = reader(request.getfixturevalue(stored))
    everything = bsr.read_load_curve_hourly("0").collect()

    for nothing in (
        bsr.read_load_curve_hourly("0", building_ids=[]),
        bsr.read_load_curve_hourly(upgrades=[]),
        bsr.read_load_curve_hourly("0", building_ids=[10**9]),
    ):
        assert nothing.collect().height == 0
        assert nothing.collect_schema() == everything.schema


def test_building_without_a_per_building_file_is_read_from_the_bulk_layout(both: Path, bldg_ids: list[int]) -> None:
    (both / RELEASE / PER_BUILDING / f"{bldg_ids[4]}-0.parquet").unlink()
    bsr = reader(both, **ONLY_BYTES_COUNT)

    frame = bsr.read_load_curve_hourly("0", bldg_ids[3:6]).collect()

    (choice,) = bsr.last_layout_choices
    assert (choice.layout, choice.reason) == ("bulk", "1 of the 3 listed buildings have no per-building file.")
    assert sorted(frame["bldg_id"].unique().to_list()) == bldg_ids[3:6]
    # Asked for by name, per-building files give the buildings they have.
    forced = bsr.read_load_curve_hourly("0", bldg_ids[3:6], layout="per_building").collect()
    assert sorted(forced["bldg_id"].unique().to_list()) == [bldg_ids[3], bldg_ids[5]]


def test_buildings_the_building_list_does_not_put_in_the_state_are_still_read(
    tmp_path: Path, bldg_ids: list[int], ri_pumas: dict[int, str | None]
) -> None:
    """The building list is used to find buildings faster, never to leave a stored building out.

    `bsf convert` refuses buildings that aren't in the state's building list, so the bulk
    folder is written directly here, with no PUMA for them.
    """
    in_ny = sorted(puma_by_bldg_id(RELEASE, "NY"))[:3]
    unknown = 10**9
    stored = [*bldg_ids[:10], *in_ny, unknown]
    write_per_building(tmp_path / RELEASE, stored)
    write_bulk_load_curves(
        tmp_path / RELEASE / BULK,
        [BulkBuilding(bldg_id, ri_pumas.get(bldg_id)) for bldg_id in stored],
        lambda ids: pl.concat([building_frame(bldg_id) for bldg_id in ids]),
        ROWS,
        **SMALL_SIZES,
    )
    bsr = reader(tmp_path, **ONLY_BYTES_COUNT)
    listed = [bldg_ids[1], in_ny[0], unknown]

    for layout in ("bulk", "per_building", "auto"):
        frame = bsr.read_load_curve_hourly("0", listed, layout=layout).collect()  # type: ignore[arg-type]
        assert sorted(frame["bldg_id"].unique().to_list()) == sorted(listed), layout
    assert sorted(bsr.read_load_curve_hourly("0").collect()["bldg_id"].unique().to_list()) == sorted(stored)
    # Rhode Island's own buildings are still looked for by PUMA: the folder follows the building list.
    assert bsr._load_curves._follows_building_list == {BULK.as_posix(): True}


def test_bulk_folder_written_with_other_pumas_is_filtered_by_building_alone(
    tmp_path: Path, bldg_ids: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    """`write_bulk_load_curves` takes any PUMA. Looking for a building in the PUMA of bsf's
    building list would then miss it, so the reader checks before it relies on the PUMAs."""
    folder = tmp_path / RELEASE / BULK
    made_up = [BulkBuilding(bldg_id, f"X{bldg_id % 4}") for bldg_id in bldg_ids]
    write_bulk_load_curves(
        folder,
        made_up,
        lambda ids: pl.concat([building_frame(bldg_id) for bldg_id in ids]),
        ROWS,
        **SMALL_SIZES,
    )
    bsr = reader(tmp_path)

    with caplog.at_level(logging.INFO, logger="buildstock_fetch.read"):
        frame = bsr.read_load_curve_hourly("0", bldg_ids[::7], ["bldg_id", "in.puma"]).collect()

    assert sorted(frame["bldg_id"].unique().to_list()) == bldg_ids[::7]
    assert set(frame["in.puma"]) <= {"X0", "X1", "X2", "X3"}
    assert any("filtered by building ID alone" in record.message for record in caplog.records)


def test_bulk_folder_that_changes_is_read_again(both: Path, bldg_ids: list[int]) -> None:
    """What the reader learned from the footers is dropped when the files change."""
    bsr = reader(both)
    assert sorted(bsr.read_load_curve_hourly("0", bldg_ids, layout="bulk").collect()["bldg_id"].unique()) == bldg_ids

    shutil.rmtree(both / RELEASE / "load_curve_hourly_bulk")
    for path in sorted((both / RELEASE / PER_BUILDING).glob("*.parquet"))[25:]:
        path.unlink()
    convert_load_curves(both, RELEASE, "bulk", rows_per_row_group=ROWS * 4, rows_per_file=ROWS * 8)
    kept = sorted(int(path.name.split("-")[0]) for path in (both / RELEASE / PER_BUILDING).glob("*.parquet"))

    frame = bsr.read_load_curve_hourly("0", bldg_ids, layout="bulk").collect()

    assert len(kept) == 25
    assert sorted(frame["bldg_id"].unique().to_list()) == kept


def test_states_are_each_read_from_their_own_folders(both: Path, bldg_ids: list[int]) -> None:
    """Rhode Island in both layouts, Connecticut as per-building files only, and one list for both."""
    in_ct = sorted(puma_by_bldg_id(RELEASE, "CT"))[:6]
    write_per_building(both / RELEASE, in_ct, state="CT")
    listed = [*bldg_ids[:4], *in_ct[:2]]
    bsr = BuildStockRead(both, RELEASE, states=[STATE, "CT"], **ONLY_REQUESTS_COUNT)

    frame = bsr.read_load_curve_hourly("0", listed).collect()

    by_state = {choice.state: choice for choice in bsr.last_layout_choices}
    assert by_state["CT"].layout == "per_building"
    # Connecticut's buildings are not counted against Rhode Island's files, or the other way round.
    assert (by_state[STATE].buildings, by_state["CT"].buildings) == (4, 2)
    assert by_state[STATE].per_building is not None and by_state[STATE].per_building.files == 4
    assert frame.group_by("state").agg(pl.col("bldg_id").n_unique()).sort("state").rows() == [("CT", 2), (STATE, 4)]
    assert frame.schema["state"] == pl.String

    only_ri = BuildStockRead(both, RELEASE, states=STATE, **ONLY_REQUESTS_COUNT).read_load_curve_hourly("0", listed)
    assert sorted(only_ri.collect()["bldg_id"].unique().to_list()) == bldg_ids[:4]
    every_state = BuildStockRead(both, RELEASE, **ONLY_REQUESTS_COUNT).read_load_curve_hourly("0")
    assert every_state.collect()["bldg_id"].n_unique() == BUILDINGS + 6


@pytest.mark.parametrize("file_type", ["load_curve_15min", "load_curve_daily", "load_curve_monthly"])
def test_other_load_curve_types_have_both_layouts_too(tmp_path: Path, bldg_ids: list[int], file_type: str) -> None:
    write_per_building(tmp_path / RELEASE, bldg_ids[:12], file_type)
    write_metadata(tmp_path / RELEASE, bldg_ids[:12])
    convert_load_curves(tmp_path, RELEASE, "bulk", **SMALL_SIZES)
    bsr = reader(tmp_path)

    from_bulk = bsr.read_parquets(file_type, "0", bldg_ids[2:9], layout="bulk")  # type: ignore[arg-type]
    from_files = bsr.read_parquets(file_type, "0", bldg_ids[2:9], layout="per_building")  # type: ignore[arg-type]

    assert from_bulk.collect_schema() == from_files.collect_schema()
    assert in_order(from_bulk).equals(in_order(from_files))
    assert from_bulk.collect()["bldg_id"].n_unique() == 7


def test_sample_is_read_from_the_bulk_layout(bulk_only: Path, bldg_ids: list[int]) -> None:
    # The sample is drawn from the metadata, which lists the fifty buildings.
    bsr = BuildStockRead(bulk_only, RELEASE, states=STATE, sample_n=6, random=3, **ONLY_REQUESTS_COUNT)

    frame = bsr.read_load_curve_hourly("0").collect()
    assert bsr.sampled_buildings is not None
    in_sample_and_list = bsr.read_load_curve_hourly("0", [*sorted(bsr.sampled_buildings)[:2], 10**9]).collect()

    assert sorted(frame["bldg_id"].unique().to_list()) == sorted(bsr.sampled_buildings)
    assert len(bsr.sampled_buildings) == 6
    assert sorted(in_sample_and_list["bldg_id"].unique().to_list()) == sorted(bsr.sampled_buildings)[:2]


# --- The warning that per-building files would be much faster ---

HOURS = 8760


@pytest.fixture(scope="module")
def year_in_bulk_only(tmp_path_factory: pytest.TempPathFactory, bldg_ids: list[int]) -> Path:
    """A year of hourly values for 24 buildings, in the bulk layout only: 4 buildings per row group.

    The values are random, so a building takes 0.3 MB, far more than a footer. With the
    24-row files of the other tests, footers are most of every download.
    """
    data_path = tmp_path_factory.mktemp("year")
    folder = data_path / RELEASE / PER_BUILDING
    folder.mkdir(parents=True)
    timestamps = pl.Series(
        [datetime(2018, 1, 1) + timedelta(hours=hour) for hour in range(HOURS)], dtype=pl.Datetime("us")
    )
    for bldg_id in bldg_ids[:24]:
        rng = random.Random(bldg_id)
        pl.DataFrame({
            "timestamp": timestamps,
            **{f"out.{index}.energy_consumption": [rng.random() for _ in range(HOURS)] for index in range(4)},
            "bldg_id": pl.Series([bldg_id] * HOURS, dtype=pl.Int64),
        }).write_parquet(folder / f"{bldg_id}-0.parquet")
    write_metadata(data_path / RELEASE, bldg_ids[:24])
    convert_load_curves(data_path, RELEASE, "bulk", rows_per_row_group=HOURS * 4, rows_per_file=HOURS * 12)
    shutil.rmtree(data_path / RELEASE / "load_curve_hourly")
    return data_path


def test_warns_when_missing_per_building_files_would_be_much_faster(
    year_in_bulk_only: Path, bldg_ids: list[int]
) -> None:
    """One building, on a connection where a megabyte takes 100 seconds: its row group holds four."""
    bsr = BuildStockRead(
        year_in_bulk_only, RELEASE, states=STATE, download_mb_per_second=0.01, seconds_per_request=0.01
    )

    with pytest.warns(PerBuildingFilesFasterWarning) as caught:
        frame = bsr.read_load_curve_hourly("0", bldg_ids[5:6])

    (choice,) = bsr.last_layout_choices
    assert choice.layout == "bulk"
    assert choice.bulk is not None and choice.per_building is not None
    assert choice.per_building.seconds < choice.bulk.seconds / 2
    assert choice.bulk.seconds - choice.per_building.seconds >= 30
    # The file it would read is taken to be as large as the bulk layout is per building.
    assert choice.per_building.bytes == pytest.approx(0.3e6 + 64 * 1024, rel=0.15)
    message = str(caught[0].message)
    assert f"load_curve_hourly, {STATE}, upgrade 0: only the bulk layout is stored" in message
    assert "per-building files would be much faster for these 1 buildings" in message
    assert (
        f"  bsf convert {year_in_bulk_only} {RELEASE} --to per_building --file_type load_curve_hourly --states {STATE} "
        "--upgrade_id 0 --bldg_ids_file bldg_ids.txt\n"
    ) in message
    assert message.endswith(
        "or download them from NREL again:\n"
        "  bsf --product resstock --release_year 2024 --weather_file amy2018 --release_version 2 "
        f"--file_type load_curve_hourly --states {STATE} --upgrade_id 0 --bldg_ids_file bldg_ids.txt "
        f"--output_directory {year_in_bulk_only}"
    )
    # It is a warning only: the read still works, from the bulk layout.
    assert frame.collect()["bldg_id"].unique().to_list() == [bldg_ids[5]]


def test_does_not_warn_when_per_building_files_would_not_be_much_faster(
    year_in_bulk_only: Path, bldg_ids: list[int]
) -> None:
    slow = BuildStockRead(
        year_in_bulk_only, RELEASE, states=STATE, download_mb_per_second=0.01, seconds_per_request=0.01
    )
    fast = BuildStockRead(
        year_in_bulk_only, RELEASE, states=STATE, download_mb_per_second=100, seconds_per_request=0.01
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Every building: the bulk layout downloads nothing that isn't asked for.
        slow.read_load_curve_hourly("0", bldg_ids[:24])
        # One building on a fast connection: half the time, but only a fraction of a second saved.
        fast.read_load_curve_hourly("0", bldg_ids[5:6])
        # No list of buildings: there is nothing to compare.
        slow.read_load_curve_hourly("0")
        # A layout that was asked for is not second-guessed.
        slow.read_load_curve_hourly("0", bldg_ids[5:6], layout="bulk")


def test_command_in_the_warning_writes_the_per_building_files(
    year_in_bulk_only: Path, bldg_ids: list[int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the `bsf convert` line the warning prints, and the next read uses the files it wrote."""
    data_path = tmp_path / "data"
    shutil.copytree(year_in_bulk_only, data_path)
    settings = {"download_mb_per_second": 0.01, "seconds_per_request": 0.01}
    with pytest.warns(PerBuildingFilesFasterWarning) as caught:
        BuildStockRead(data_path, RELEASE, states=STATE, **settings).read_load_curve_hourly("0", bldg_ids[5:6])
    (command,) = [line.strip() for line in str(caught[0].message).splitlines() if line.startswith("  bsf convert")]
    (tmp_path / "bldg_ids.txt").write_text(f"{bldg_ids[5]}\n")
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(app, shlex.split(command)[1:])

    assert result.exit_code == 0, result.output
    bsr = BuildStockRead(data_path, RELEASE, states=STATE, **settings)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame = bsr.read_load_curve_hourly("0", bldg_ids[5:6]).collect()
    assert bsr.last_layout_choices[0].layout == "per_building"
    assert frame.height == HOURS


# --- Which buildings are stored ---


@pytest.fixture
def late(ri_pumas: dict[int, str | None]) -> int:
    """A Rhode Island building that is not one of the fifty."""
    return sorted(ri_pumas)[BUILDINGS]


@pytest.fixture
def differing(both: Path, bldg_ids: list[int], late: int) -> Path:
    """Both layouts, holding different buildings.

    One of the fifty has lost its per-building file, so only the bulk layout holds it. One
    more building was downloaded after the conversion, so it only has a per-building file.
    """
    folder = both / RELEASE / PER_BUILDING
    (folder / f"{bldg_ids[4]}-0.parquet").unlink()
    building_frame(late).write_parquet(folder / f"{late}-0.parquet")
    return both


def upload(s3: Any, bucket: str, data_path: Path) -> str:
    """Copy a data folder to the fake S3 server, and return its URL."""
    for path in sorted((data_path / RELEASE).rglob("*.parquet")):
        s3.put_object(Bucket=bucket, Key=f"data/{path.relative_to(data_path).as_posix()}", Body=path.read_bytes())
    return f"s3://{bucket}/data"


@pytest.mark.parametrize(
    ("stored", "per_building", "bulk"),
    [("per_building_only", True, False), ("bulk_only", False, True), ("both", True, True)],
)
def test_stored_buildings_are_the_same_whichever_layout_holds_them(
    stored: str, per_building: bool, bulk: bool, request: pytest.FixtureRequest, bldg_ids: list[int]
) -> None:
    frame = reader(request.getfixturevalue(stored)).stored_buildings("load_curve_hourly")

    assert dict(frame.schema) == {
        "state": pl.String,
        "upgrade": pl.Int64,
        "bldg_id": pl.Int64,
        "per_building": pl.Boolean,
        "bulk": pl.Boolean,
    }
    assert frame.rows() == [(STATE, 0, bldg_id, per_building, bulk) for bldg_id in bldg_ids]


def test_stored_buildings_says_which_layout_holds_each_building(
    differing: Path, bldg_ids: list[int], late: int
) -> None:
    frame = reader(differing).stored_buildings("load_curve_hourly", "0")

    layouts = {bldg_id: (per_building, bulk) for _, _, bldg_id, per_building, bulk in frame.rows()}
    in_both = dict.fromkeys(bldg_ids, (True, True))
    assert layouts == {**in_both, bldg_ids[4]: (False, True), late: (True, False)}


def test_a_per_building_file_is_one_with_the_name_bsf_gives_it(per_building_only: Path, bldg_ids: list[int]) -> None:
    """A read finds a building's file by that name, so a file with another name isn't one."""
    folder = per_building_only / RELEASE / PER_BUILDING
    (folder / "notes.txt").write_text("not a load curve")
    building_frame(7).write_parquet(folder / "7-1.parquet")  # named for another upgrade
    building_frame(8).write_parquet(folder / "building-8.parquet")

    assert reader(per_building_only).stored_buildings("load_curve_hourly")["bldg_id"].to_list() == bldg_ids


def test_stored_buildings_of_the_states_upgrades_and_buildings_asked_for(both: Path, bldg_ids: list[int]) -> None:
    in_ct = sorted(puma_by_bldg_id(RELEASE, "CT"))[:6]
    write_per_building(both / RELEASE, bldg_ids[:3], upgrade="02")
    write_per_building(both / RELEASE, in_ct, state="CT")
    write_per_building(both / RELEASE, in_ct[:2], state="CT", upgrade="02")
    bsr = BuildStockRead(both, RELEASE, states=[STATE, "CT"])

    every = bsr.stored_buildings("load_curve_hourly")
    assert every.group_by("state", "upgrade").len().sort("state", "upgrade").rows() == [
        ("CT", 0, 6),
        ("CT", 2, 2),
        (STATE, 0, BUILDINGS),
        (STATE, 2, 3),
    ]
    assert every.equals(every.sort("state", "upgrade", "bldg_id"))
    assert bsr.stored_buildings("load_curve_hourly", "2")["bldg_id"].to_list() == [*in_ct[:2], *bldg_ids[:3]]
    # A listed building is reported where it is stored. One that is stored nowhere has no row.
    listed = bsr.stored_buildings("load_curve_hourly", ["0", "2"], [bldg_ids[1], in_ct[5], 10**9])
    assert listed.select("state", "upgrade", "bldg_id").rows() == [
        ("CT", 0, in_ct[5]),
        (STATE, 0, bldg_ids[1]),
        (STATE, 2, bldg_ids[1]),
    ]
    none = bsr.stored_buildings("load_curve_hourly", building_ids=[])
    assert none.is_empty() and none.columns == every.columns
    only_ri = BuildStockRead(both, RELEASE, states=STATE).stored_buildings("load_curve_hourly")
    assert only_ri["state"].unique().to_list() == [STATE]
    with pytest.raises(UpgradeNotFoundError):
        bsr.stored_buildings("load_curve_hourly", "1")


def test_stored_buildings_are_the_sampled_ones_when_there_is_a_sample(both: Path) -> None:
    bsr = BuildStockRead(both, RELEASE, states=STATE, sample_n=5, random=1)

    frame = bsr.stored_buildings("load_curve_hourly")

    assert frame.height == 5
    assert set(frame["bldg_id"]) == bsr.sampled_buildings


def test_stored_buildings_is_for_load_curves_stored_per_building(both: Path) -> None:
    with pytest.raises(ValueError, match="load curves stored per building"):
        reader(both).stored_buildings("metadata")


def test_stored_buildings_looks_at_a_bulk_folder_again_when_it_changes(both: Path, bldg_ids: list[int]) -> None:
    bsr = reader(both)
    assert bsr.stored_buildings("load_curve_hourly").filter("bulk")["bldg_id"].to_list() == bldg_ids

    shutil.rmtree(both / RELEASE / "load_curve_hourly_bulk")
    for path in sorted((both / RELEASE / PER_BUILDING).glob("*.parquet"))[25:]:
        path.unlink()
    convert_load_curves(both, RELEASE, "bulk", rows_per_row_group=ROWS * 4, rows_per_file=ROWS * 8)
    kept = sorted(int(path.name.split("-")[0]) for path in (both / RELEASE / PER_BUILDING).glob("*.parquet"))

    assert bsr.stored_buildings("load_curve_hourly").rows() == [(STATE, 0, bldg_id, True, True) for bldg_id in kept]


def test_stored_buildings_in_s3(s3: Any, bucket: str, differing: Path) -> None:
    on_disk = reader(differing).stored_buildings("load_curve_hourly")

    in_s3 = BuildStockRead(upload(s3, bucket, differing), RELEASE, states=STATE).stored_buildings("load_curve_hourly")  # type: ignore[arg-type]

    assert on_disk.height == BUILDINGS + 1
    assert in_s3.equals(on_disk)


# --- Which upgrades each state has ---


def test_stored_upgrades_of_each_state_in_either_layout(both: Path, bldg_ids: list[int], s3: Any, bucket: str) -> None:
    """RI: upgrade 0 in both layouts, 1 as per-building files only, 2 in the bulk layout only. CT: upgrade 0."""
    release_dir = both / RELEASE
    write_per_building(release_dir, bldg_ids[:6], upgrade="01")
    write_per_building(release_dir, bldg_ids[:4], upgrade="02")
    convert_load_curves(both, RELEASE, "bulk", upgrades=["2"], **SMALL_SIZES)
    shutil.rmtree(release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=02")
    write_per_building(release_dir, sorted(puma_by_bldg_id(RELEASE, "CT"))[:3], state="CT")
    # A folder left empty on disk holds no upgrade.
    (release_dir / "load_curve_hourly" / "state=CT" / "upgrade=05").mkdir()
    two_states = BuildStockRead(both, RELEASE, states=[STATE, "CT"])  # type: ignore[arg-type]

    stored = two_states.stored_upgrades("load_curve_hourly")

    assert stored.schema == {"state": pl.String, "upgrade": pl.Int64}
    assert stored.rows() == [("CT", 0), (STATE, 0), (STATE, 1), (STATE, 2)]
    assert reader(both).stored_upgrades("load_curve_hourly").rows() == [(STATE, 0), (STATE, 1), (STATE, 2)]
    in_s3 = BuildStockRead(upload(s3, bucket, both), RELEASE, states=[STATE, "CT"])  # type: ignore[arg-type]
    assert in_s3.stored_upgrades("load_curve_hourly").equals(stored)


def test_stored_upgrades_of_metadata_are_those_of_the_version_the_reader_reads(tmp_path: Path) -> None:
    release_dir = tmp_path / RELEASE
    ri, ct = sorted(puma_by_bldg_id(RELEASE, STATE))[:3], sorted(puma_by_bldg_id(RELEASE, "CT"))[:3]
    write_metadata(release_dir, ri)
    write_metadata(release_dir, ri, upgrade="02")
    write_metadata(release_dir, ri, upgrade="04", name="metadata-sb.parquet")
    write_metadata(release_dir, ct, state="CT")

    def stored(**options: Any) -> list[tuple[Any, ...]]:
        return BuildStockRead(tmp_path, RELEASE, **options).stored_upgrades("metadata").rows()

    assert stored() == [("CT", 0), (STATE, 0), (STATE, 2)]
    assert stored(states="CT") == [("CT", 0)]
    assert stored(metadata_variant="sb") == [(STATE, 4)]


def test_stored_upgrades_of_a_file_type_with_one_layout_and_of_one_that_is_not_stored(tmp_path: Path) -> None:
    release_dir = tmp_path / RELEASE
    write_metadata(release_dir, sorted(puma_by_bldg_id(RELEASE, STATE))[:3])
    for state, upgrade in ((STATE, "00"), (STATE, "02"), ("CT", "00")):
        folder = release_dir / "load_curve_annual" / f"state={state}" / f"upgrade={upgrade}"
        folder.mkdir(parents=True)
        pl.DataFrame({"bldg_id": [1]}).write_parquet(folder / "annual.parquet")
    bsr = BuildStockRead(tmp_path, RELEASE)

    assert bsr.stored_upgrades("load_curve_annual").rows() == [("CT", 0), (STATE, 0), (STATE, 2)]
    assert BuildStockRead(tmp_path, RELEASE, states=STATE).stored_upgrades("load_curve_annual").rows() == [
        (STATE, 0),
        (STATE, 2),
    ]
    for file_type in ("load_curve_hourly", "load_curve_15min"):
        nothing = bsr.stored_upgrades(file_type)  # type: ignore[arg-type]
        assert nothing.is_empty()
        assert nothing.schema == {"state": pl.String, "upgrade": pl.Int64}


# --- An upgrade that only some states have ---


def write_annual(release_dir: Path, ids: list[int], state: str, upgrade: str) -> None:
    folder = release_dir / "load_curve_annual" / f"state={state}" / f"upgrade={upgrade}"
    folder.mkdir(parents=True)
    pl.DataFrame({"bldg_id": pl.Series(ids, dtype=pl.Int64)}).write_parquet(folder / "annual.parquet")


@pytest.fixture(params=["metadata", "per_building", "bulk", "load_curve_annual"])
def uneven(request: pytest.FixtureRequest, tmp_path: Path) -> tuple[Path, str]:
    """One file type stored for Rhode Island at upgrades 0 and 2, and for Connecticut at upgrade 0 only.

    Returns the data folder and the file type. The hourly load curves come twice: as
    per-building files, and in the bulk layout alone.
    """
    release_dir = tmp_path / RELEASE
    buildings = {STATE: sorted(puma_by_bldg_id(RELEASE, STATE))[:4], "CT": sorted(puma_by_bldg_id(RELEASE, "CT"))[:3]}
    for state, upgrade in ((STATE, "00"), (STATE, "02"), ("CT", "00")):
        write_metadata(release_dir, buildings[state], state=state, upgrade=upgrade)
        if request.param in ("per_building", "bulk"):
            write_per_building(release_dir, buildings[state], state=state, upgrade=upgrade)
        elif request.param == "load_curve_annual":
            write_annual(release_dir, buildings[state], state, upgrade)
    if request.param == "bulk":
        convert_load_curves(tmp_path, RELEASE, "bulk", **SMALL_SIZES)
        shutil.rmtree(release_dir / "load_curve_hourly")
    return tmp_path, "load_curve_hourly" if request.param in ("per_building", "bulk") else request.param


def states_and_upgrades(frame: pl.LazyFrame) -> list[tuple[Any, ...]]:
    """The states and upgrades a read returned rows for."""
    return frame.select("state", "upgrade").unique().sort("state", "upgrade").collect().rows()


@pytest.mark.parametrize("states", [[STATE, "CT"], None], ids=["states given", "no states given"])
def test_upgrade_asked_for_has_to_be_stored_for_every_state(uneven: tuple[Path, str], states: list[str] | None) -> None:
    """The rule is the same for metadata, for load curves in either layout and for annual load curves.

    bsf 1.7.1 read the metadata of the states that had the upgrade and left the others
    out, with no error. For load curves it raised an error that named no state.
    """
    data_path, file_type = uneven
    bsr = BuildStockRead(data_path, RELEASE, states=states)  # type: ignore[arg-type]

    with pytest.raises(UpgradeNotFoundError) as raised:
        bsr.read_parquets(file_type, upgrades="2")  # type: ignore[arg-type]

    assert raised.value.missing_upgrades == ("2",)
    assert raised.value.states_without == {"2": ["CT"]}
    assert list(raised.value.available_upgrades) == ["0"]
    assert str(raised.value) == (
        f"Upgrade 2 is not found on disk for release {RELEASE}. States without it: CT. "
        "Upgrades stored for every state: ['0']. Please download the data using bsf first."
    )
    with pytest.raises(UpgradeNotFoundError) as several:
        bsr.read_parquets(file_type, upgrades=["0", "2", "4"])  # type: ignore[arg-type]
    assert str(several.value) == (
        f"Upgrades ['2', '4'] are not found on disk for release {RELEASE}. "
        "States without them: upgrade 2: CT; upgrade 4: CT, RI. "
        "Upgrades stored for every state: ['0']. Please download the data using bsf first."
    )
    # The upgrade that both states have is read for both.
    assert states_and_upgrades(bsr.read_parquets(file_type, upgrades="0")) == [("CT", 0), (STATE, 0)]  # type: ignore[arg-type]
    # Rhode Island alone has upgrade 2.
    only_ri = BuildStockRead(data_path, RELEASE, states=STATE)  # type: ignore[arg-type]
    assert states_and_upgrades(only_ri.read_parquets(file_type, upgrades="2")) == [(STATE, 2)]  # type: ignore[arg-type]


@pytest.mark.parametrize("states", [[STATE, "CT"], None], ids=["states given", "no states given"])
def test_with_no_upgrade_asked_for_everything_stored_is_read(
    uneven: tuple[Path, str], states: list[str] | None
) -> None:
    """Each state comes with the upgrades it has.

    bsf 1.7.1 read load curves at the upgrades that every state had, and so left out
    Rhode Island's upgrade 2 without an error. It read all of the metadata.
    """
    data_path, file_type = uneven
    bsr = BuildStockRead(data_path, RELEASE, states=states)  # type: ignore[arg-type]

    everything = [("CT", 0), (STATE, 0), (STATE, 2)]
    assert states_and_upgrades(bsr.read_parquets(file_type)) == everything  # type: ignore[arg-type]
    assert bsr.stored_upgrades(file_type).rows() == everything  # type: ignore[arg-type]
    if file_type == "load_curve_hourly":
        stored = bsr.stored_buildings("load_curve_hourly")
        assert stored.select("state", "upgrade").unique().sort("state", "upgrade").rows() == everything


def test_state_given_to_the_reader_with_nothing_stored_lacks_the_upgrade(uneven: tuple[Path, str]) -> None:
    """New York is asked for and has no files. A reader that is given no states reads the states that have files."""
    data_path, file_type = uneven
    bsr = BuildStockRead(data_path, RELEASE, states=[STATE, "NY"])  # type: ignore[arg-type]

    with pytest.raises(UpgradeNotFoundError, match=r"Upgrade 0 is not found on disk .* States without it: NY\. "):
        bsr.read_parquets(file_type, upgrades="0")  # type: ignore[arg-type]

    assert states_and_upgrades(bsr.read_parquets(file_type)) == [(STATE, 0), (STATE, 2)]  # type: ignore[arg-type]


def test_metadata_upgrade_is_stored_when_the_version_the_reader_reads_is(tmp_path: Path) -> None:
    """Upgrade 2 has `metadata-sb.parquet` only. bsf 1.7.1 returned no rows for it to a reader of `metadata.parquet`."""
    ids = sorted(puma_by_bldg_id(RELEASE, STATE))[:3]
    write_metadata(tmp_path / RELEASE, ids)
    write_metadata(tmp_path / RELEASE, ids, name="metadata-sb.parquet")
    write_metadata(tmp_path / RELEASE, ids, upgrade="02", name="metadata-sb.parquet")

    with pytest.raises(UpgradeNotFoundError, match="States without it: RI"):
        BuildStockRead(tmp_path, RELEASE, states=STATE).read_metadata(upgrades="2")  # type: ignore[arg-type]

    sb = BuildStockRead(tmp_path, RELEASE, states=STATE, metadata_variant="sb")  # type: ignore[arg-type]
    assert states_and_upgrades(sb.read_metadata(upgrades="2")) == [(STATE, 2)]


# --- Layouts that hold different buildings ---


@pytest.mark.parametrize("listed", [True, False], ids=["a list", "no list"])
@pytest.mark.parametrize("settings", [ONLY_REQUESTS_COUNT, ONLY_BYTES_COUNT], ids=["slow requests", "slow bytes"])
def test_building_downloaded_after_the_conversion_is_read_with_the_bulk_layout(
    both: Path, bldg_ids: list[int], late: int, settings: dict[str, float], listed: bool
) -> None:
    """The bulk layout is read and doesn't hold the building, so its rows come from its file."""
    building_frame(late).write_parquet(both / RELEASE / PER_BUILDING / f"{late}-0.parquet")
    bsr = reader(both, **settings)
    ids = [*bldg_ids, late]

    frame = bsr.read_load_curve_hourly("0", ids if listed else None).collect()

    (choice,) = bsr.last_layout_choices
    assert choice.layout == "bulk"
    assert choice.reason.endswith("only stored as per-building files, and are read from those.")
    assert sorted(frame["bldg_id"].unique().to_list()) == ids
    assert frame.height == len(ids) * ROWS
    assert frame.filter(pl.col("bldg_id") == late).drop("state", "upgrade").equals(building_frame(late))
    assert frame.schema == bsr.read_load_curve_hourly("0", layout="bulk").collect_schema()


@pytest.mark.parametrize("listed", [True, False], ids=["a list", "no list"])
def test_buildings_are_read_from_whichever_layout_holds_them(
    differing: Path, bldg_ids: list[int], late: int, listed: bool
) -> None:
    bsr = reader(differing)
    ids = [*bldg_ids, late]

    frame = bsr.read_load_curve_hourly("0", ids if listed else None, ["bldg_id", ELECTRICITY]).collect()

    assert frame.columns == ["bldg_id", ELECTRICITY]
    assert sorted(frame["bldg_id"].unique().to_list()) == ids
    assert frame.height == len(ids) * ROWS
    stored = bsr.stored_buildings("load_curve_hourly", "0")
    assert stored["bldg_id"].to_list() == ids


def test_buildings_are_read_from_whichever_layout_holds_them_in_s3(
    s3: Any, bucket: str, differing: Path, bldg_ids: list[int], late: int
) -> None:
    bsr = BuildStockRead(upload(s3, bucket, differing), RELEASE, states=STATE, **ONLY_REQUESTS_COUNT)  # type: ignore[arg-type]
    ids = [*bldg_ids, late]

    for listed in (ids, None):
        frame = bsr.read_load_curve_hourly("0", listed, ["bldg_id", ELECTRICITY]).collect()
        assert sorted(frame["bldg_id"].unique().to_list()) == ids
        assert frame.height == len(ids) * ROWS


def test_listed_building_without_a_file_is_read_from_the_bulk_layout_when_files_are_read(
    tmp_path: Path, bldg_ids: list[int], ri_pumas: dict[int, str | None]
) -> None:
    """Per-building files are read when every listed building of the state has one. A listed
    building that bsf's building list doesn't put in the state can still be in the bulk layout."""
    unknown = 10**9
    write_per_building(tmp_path / RELEASE, bldg_ids[:10])
    write_bulk_load_curves(
        tmp_path / RELEASE / BULK,
        [BulkBuilding(bldg_id, ri_pumas.get(bldg_id)) for bldg_id in [*bldg_ids[:10], unknown]],
        lambda ids: pl.concat([building_frame(bldg_id) for bldg_id in ids]),
        ROWS,
        **SMALL_SIZES,
    )
    bsr = reader(tmp_path, **ONLY_BYTES_COUNT)

    frame = bsr.read_load_curve_hourly("0", [bldg_ids[1], unknown]).collect()

    (choice,) = bsr.last_layout_choices
    assert choice.layout == "per_building"
    assert choice.reason.endswith(
        "1 other listed buildings have no per-building file, and are read from the bulk layout."
    )
    assert sorted(frame["bldg_id"].unique().to_list()) == [bldg_ids[1], unknown]
    assert frame.height == 2 * ROWS


def test_asking_for_a_layout_reads_the_buildings_of_that_layout_only(
    differing: Path, bldg_ids: list[int], late: int
) -> None:
    bsr = reader(differing)
    ids = [*bldg_ids, late]
    in_bulk, with_a_file = bldg_ids, sorted(set(ids) - {bldg_ids[4]})

    for listed in (ids, None):
        bulk = bsr.read_load_curve_hourly("0", listed, layout="bulk").collect()
        per_building = bsr.read_load_curve_hourly("0", listed, layout="per_building").collect()
        with_puma = bsr.read_load_curve_hourly("0", listed, ["bldg_id", "in.puma"]).collect()
        assert sorted(bulk["bldg_id"].unique().to_list()) == in_bulk
        assert sorted(per_building["bldg_id"].unique().to_list()) == with_a_file
        # in.puma is only in the bulk layout, so asking for it reads the bulk layout.
        assert sorted(with_puma["bldg_id"].unique().to_list()) == in_bulk


def test_only_the_row_groups_that_are_read_are_looked_at_for_the_listed_buildings(
    both: Path, bldg_ids: list[int], ri_pumas: dict[int, str | None]
) -> None:
    """Finding out which listed buildings the bulk layout holds must not cost a read of the whole folder."""
    row_groups = sum(pq.read_metadata(path).num_row_groups for path in (both / RELEASE / BULK).glob("*.parquet"))
    from_bulk = reader(both, **ONLY_REQUESTS_COUNT)
    from_files = reader(both, **ONLY_BYTES_COUNT)

    from_bulk.read_load_curve_hourly("0", one_puma(bldg_ids, ri_pumas))
    from_files.read_load_curve_hourly("0", bldg_ids[:1])

    assert [choice.layout for choice in from_bulk.last_layout_choices] == ["bulk"]
    assert 0 < len(from_bulk._load_curves._bulk_ids[BULK.as_posix()]) < row_groups
    # Every listed building has a file, so the bulk layout isn't looked at.
    assert [choice.layout for choice in from_files.last_layout_choices] == ["per_building"]
    assert not from_files._load_curves._bulk_ids.get(BULK.as_posix())


# --- Mixed upgrade scenarios, which read through BuildStockRead ---


def test_mixed_upgrade_scenario_reads_load_curves_stored_in_the_bulk_layout(
    tmp_path: Path, bldg_ids: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    release_dir = tmp_path / RELEASE
    for upgrade in ("00", "01"):
        write_per_building(release_dir, bldg_ids[:10], upgrade=upgrade)
        write_metadata(release_dir, bldg_ids[:10], upgrade=upgrade)
    convert_load_curves(release_dir.parent, release_dir.name, "bulk", **SMALL_SIZES)
    # Upgrade 0 is left in the bulk layout only. Upgrade 1 keeps the per-building files of two buildings.
    shutil.rmtree(release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00")
    for path in sorted((release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=01").glob("*.parquet"))[2:]:
        path.unlink()
    scenario = MixedUpgradeScenario(
        data_path=tmp_path,
        scenario_name="half-then-all",
        release=RELEASE,
        states=STATE,
        scenario={1: [0.5, 1.0]},
        random=1,
    )

    with caplog.at_level(logging.WARNING):
        frame = scenario.read_load_curve_hourly().collect()

    adopted = frame.group_by("year", "upgrade_id").agg(pl.col("bldg_id").n_unique()).sort("year", "upgrade_id")
    assert adopted.rows() == [(0, 0, 5), (0, 1, 5), (1, 1, 10)]
    assert frame.height == 20 * ROWS
    # Every building is in one layout or the other at its upgrade, so none is reported missing.
    assert not caplog.records
