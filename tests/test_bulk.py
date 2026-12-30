"""Tests for the bulk load-curve layout: the writer, and converting a folder in both directions.

Everything here is offline. The per-building files and the metadata are made up, but they
belong to real Rhode Island buildings of res_2024_amy2018_2, and the metadata gives each
one the PUMA it has in the building list that ships with bsf.
"""

import functools
import os
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from buildstock_fetch import bulk
from buildstock_fetch.bulk import (
    BuildingsExistError,
    BulkBuilding,
    ConversionError,
    TargetNotEmptyError,
    convert_load_curves,
    plan_bulk_files,
    write_bulk_load_curves,
)
from buildstock_fetch.cli.main import app
from buildstock_fetch.layout_choice import release_building_list

RELEASE = "res_2024_amy2018_2"
STATE = "RI"
ROWS = 24  # rows per building in the made-up files
BUILDINGS = 50
# With 24 rows per building: 8 buildings per row group and 20 per file.
SMALL_SIZES = {"rows_per_row_group": ROWS * 8, "rows_per_file": ROWS * 20}

# How each load curve type differs in the files bsf writes.
STEP = {
    "load_curve_15min": timedelta(minutes=15),
    "load_curve_hourly": timedelta(hours=1),
    "load_curve_daily": timedelta(days=1),
    "load_curve_monthly": timedelta(days=31),
}


@functools.cache
def puma_by_bldg_id(release: str, state: str) -> dict[int, str | None]:
    """The PUMA of every building of a release and state, in the building list that ships with bsf.

    The tests take real building IDs from it, and give them these PUMAs in the metadata they write.
    """
    listed = release_building_list(release)  # type: ignore[arg-type]
    assert listed is not None
    in_state = listed.filter(pl.col("state") == state)
    return dict(zip(in_state["bldg_id"].to_list(), in_state["puma"].to_list(), strict=True))


@pytest.fixture(scope="module")
def ri_pumas() -> dict[int, str | None]:
    return puma_by_bldg_id(RELEASE, STATE)


@pytest.fixture(scope="module")
def bldg_ids(ri_pumas: dict[int, str | None]) -> list[int]:
    """Fifty RI buildings. In ID order they are scattered across RI's seven PUMAs."""
    ids = sorted(ri_pumas)[:BUILDINGS]
    assert len({ri_pumas[bldg_id] for bldg_id in ids}) > 3
    return ids


def building_frame(bldg_id: int, file_type: str = "load_curve_hourly", rows: int = ROWS) -> pl.DataFrame:
    """A made-up load curve with the column types of the file bsf writes for this load curve type."""
    time_unit = "ns" if file_type == "load_curve_15min" else "us"
    timestamps = [datetime(2018, 1, 1) + index * STEP[file_type] for index in range(rows)]
    frame = pl.DataFrame({
        "timestamp": pl.Series(timestamps, dtype=pl.Datetime(time_unit)),
        "out.electricity.total.energy_consumption": [bldg_id + index / 8 for index in range(rows)],
        "out.natural_gas.total.energy_consumption": [None if index % 5 == 0 else index * 0.1 for index in range(rows)],
        "bldg_id": pl.Series([bldg_id] * rows, dtype=pl.Int64),
    })
    if file_type != "load_curve_15min":
        frame = frame.with_columns(
            pl.col("timestamp").dt.year().cast(pl.Int32).alias("year"),
            pl.col("timestamp").dt.month().cast(pl.Int8).alias("month"),
        )
    return frame


def write_per_building(
    release_dir: Path,
    ids: list[int],
    file_type: str = "load_curve_hourly",
    state: str = STATE,
    upgrade: str = "00",
) -> Path:
    folder = release_dir / file_type / f"state={state}" / f"upgrade={upgrade}"
    folder.mkdir(parents=True)
    for bldg_id in ids:
        building_frame(bldg_id, file_type).write_parquet(folder / f"{bldg_id}-{int(upgrade)}.parquet")
    return folder


def write_metadata(
    release_dir: Path,
    ids: list[int],
    state: str = STATE,
    upgrade: str = "00",
    pumas: dict[int, str | None] | None = None,
    puma_column: str = "in.puma",
    name: str = "metadata.parquet",
) -> Path:
    """Write the metadata of some buildings as bsf downloads it, with the two columns the conversion reads."""
    if pumas is None:
        pumas = puma_by_bldg_id(RELEASE, state)
    folder = release_dir / "metadata" / f"state={state}" / f"upgrade={upgrade}"
    folder.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({
        "bldg_id": pl.Series(ids, dtype=pl.Int64),
        puma_column: pl.Series([pumas[bldg_id] for bldg_id in ids], dtype=pl.String),
    }).write_parquet(folder / name)
    return folder / name


def read_folder(folder: Path) -> dict[str, pl.DataFrame]:
    return {path.name: pl.read_parquet(path, hive_partitioning=False) for path in sorted(folder.glob("*.parquet"))}


def row_groups(path: Path) -> list[pl.DataFrame]:
    parquet_file = pq.ParquetFile(path)
    return [pl.from_arrow(parquet_file.read_row_group(index)) for index in range(parquet_file.num_row_groups)]  # type: ignore[misc]


def scratch_folders(release_dir: Path) -> list[Path]:
    return list(release_dir.glob(".bsf-convert-*"))


@pytest.fixture
def release_dir(tmp_path: Path, bldg_ids: list[int]) -> Path:
    """A release folder with hourly per-building files and metadata for fifty RI buildings."""
    folder = tmp_path / RELEASE
    write_per_building(folder, bldg_ids)
    write_metadata(folder, bldg_ids)
    return folder


@pytest.fixture
def bulk_dir(release_dir: Path) -> Path:
    """The same release folder after converting to the bulk layout with small file and row-group sizes."""
    convert_load_curves(release_dir.parent, release_dir.name, "bulk", **SMALL_SIZES)
    return release_dir / "load_curve_hourly_bulk" / f"state={STATE}" / "upgrade=00"


# --- Deciding which buildings go in which file and row group ---


def buildings(count: int) -> list[BulkBuilding]:
    return [BulkBuilding(bldg_id, f"G44{bldg_id % 7:06d}") for bldg_id in range(1, count + 1)]


def test_plan_for_a_small_state_at_the_default_sizes() -> None:
    plans = plan_bulk_files(buildings(1911), rows_per_building=8760)

    assert [plan.filename for plan in plans] == [f"part-{index:05d}.parquet" for index in range(8)]
    assert sorted(len(plan.buildings) for plan in plans) == [238] + [239] * 7
    for plan in plans:
        assert len(plan.row_groups) == 4
        assert {len(row_group) for row_group in plan.row_groups} <= {59, 60}


def test_plan_for_new_york_matches_the_layout_in_the_design() -> None:
    plans = plan_bulk_files(buildings(33_791), rows_per_building=8760)

    assert len(plans) == 132
    assert plans[-1].filename == "part-00131.parquet"
    assert {len(plan.buildings) for plan in plans} == {255, 256}
    assert max(len(row_group) for plan in plans for row_group in plan.row_groups) == 64


@pytest.mark.parametrize(
    ("rows_per_building", "per_row_group", "per_file"),
    [(35_040, 16, 64), (8760, 64, 256), (365, 1536, 6144), (12, 46_720, 186_880)],
)
def test_default_sizes_are_in_rows_so_they_carry_over_to_every_resolution(
    rows_per_building: int, per_row_group: int, per_file: int
) -> None:
    # Enough buildings to fill two files.
    plans = plan_bulk_files([BulkBuilding(i, "G44000100") for i in range(per_file * 2)], rows_per_building)

    assert [len(plan.buildings) for plan in plans] == [per_file, per_file]
    assert {len(row_group) for plan in plans for row_group in plan.row_groups} == {per_row_group}


def test_plan_sorts_by_puma_then_building_and_puts_buildings_without_a_puma_last() -> None:
    unsorted = [
        BulkBuilding(5, "G44000300"),
        BulkBuilding(9, None),
        BulkBuilding(7, "G44000100"),
        BulkBuilding(2, "G44000300"),
        BulkBuilding(3, "G44000100"),
    ]

    plans = plan_bulk_files(unsorted, rows_per_building=10, rows_per_row_group=20, rows_per_file=40)

    assert [building.bldg_id for plan in plans for building in plan.buildings] == [3, 7, 2, 5, 9]
    assert [len(plan.buildings) for plan in plans] == [3, 2]


def test_plan_never_splits_a_building_even_if_it_is_larger_than_a_row_group() -> None:
    plans = plan_bulk_files(buildings(3), rows_per_building=100, rows_per_row_group=10, rows_per_file=10)

    assert [[len(row_group) for row_group in plan.row_groups] for plan in plans] == [[1], [1], [1]]


def test_plan_of_no_buildings_is_no_files() -> None:
    assert plan_bulk_files([], rows_per_building=8760) == []


def test_plan_rejects_sizes_that_cannot_work() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        plan_bulk_files(buildings(2), rows_per_building=0)
    with pytest.raises(ValueError, match="must be at least rows_per_row_group"):
        plan_bulk_files(buildings(2), rows_per_building=10, rows_per_row_group=100, rows_per_file=50)
    with pytest.raises(ValueError, match="more than once"):
        plan_bulk_files([BulkBuilding(1, "a"), BulkBuilding(1, "a")], rows_per_building=10)


# --- Per-building files to the bulk layout ---


def test_bulk_files_and_row_groups_are_equal_sized(bulk_dir: Path) -> None:
    files = sorted(bulk_dir.glob("*"))

    assert [path.name for path in files] == ["part-00000.parquet", "part-00001.parquet", "part-00002.parquet"]
    buildings_per_row_group = [[group["bldg_id"].n_unique() for group in row_groups(path)] for path in files]
    # 50 buildings at 20 per file is 3 files of 17, 17 and 16. At 8 per row group at most, 17 buildings
    # need 3 row groups (6, 6, 5) and 16 need 2 (8, 8).
    assert buildings_per_row_group == [[6, 6, 5], [6, 6, 5], [8, 8]]


def test_no_building_is_split_across_row_groups(bulk_dir: Path, bldg_ids: list[int]) -> None:
    seen: set[int] = set()
    for path in sorted(bulk_dir.glob("*.parquet")):
        for group in row_groups(path):
            ids = set(group["bldg_id"].unique().to_list())
            assert not ids & seen
            assert group.height == len(ids) * ROWS
            seen |= ids
    assert seen == set(bldg_ids)


def test_bulk_rows_are_sorted_by_puma_then_building_then_timestamp(bulk_dir: Path) -> None:
    rows = pl.concat(read_folder(bulk_dir).values()).select("in.puma", "bldg_id", "timestamp")

    assert rows.equals(rows.sort("in.puma", "bldg_id", "timestamp"))
    assert rows["in.puma"].n_unique() > 3


def test_in_puma_matches_the_building_list(bulk_dir: Path, ri_pumas: dict[int, str | None]) -> None:
    written = pl.concat(read_folder(bulk_dir).values()).select("bldg_id", "in.puma").unique()

    assert written.height == BUILDINGS
    assert dict(written.iter_rows()) == {bldg_id: ri_pumas[bldg_id] for bldg_id in written["bldg_id"]}
    assert written.schema["in.puma"] == pl.String


def test_every_building_has_all_its_rows_once(bulk_dir: Path, bldg_ids: list[int]) -> None:
    rows = pl.concat(read_folder(bulk_dir).values())

    counts = rows.group_by("bldg_id").len()
    assert sorted(counts["bldg_id"].to_list()) == bldg_ids
    assert counts["len"].unique().to_list() == [ROWS]
    assert rows.select("bldg_id", "timestamp").is_unique().all()


def test_bulk_keeps_the_columns_and_adds_two_at_the_end(bulk_dir: Path, bldg_ids: list[int]) -> None:
    original = building_frame(bldg_ids[0])

    for frame in read_folder(bulk_dir).values():
        assert frame.columns == [*original.columns, "in.puma", "bsf_version"]
        assert frame.drop("in.puma", "bsf_version").schema == original.schema


def test_bsf_version_is_empty_unless_given(release_dir: Path, bulk_dir: Path) -> None:
    without = pl.concat(read_folder(bulk_dir).values())
    assert without.schema["bsf_version"] == pl.String
    assert without["bsf_version"].null_count() == without.height

    convert_load_curves(release_dir.parent, release_dir.name, "bulk", bsf_version="1.6.7", replace=True, **SMALL_SIZES)

    assert pl.concat(read_folder(bulk_dir).values())["bsf_version"].unique().to_list() == ["1.6.7"]


def test_row_groups_record_their_puma_range_so_a_reader_can_skip_them(bulk_dir: Path, bldg_ids: list[int]) -> None:
    for path in bulk_dir.glob("*.parquet"):
        metadata = pq.read_metadata(path)
        column = metadata.schema.names.index("in.puma")
        for index in range(metadata.num_row_groups):
            statistics = metadata.row_group(index).column(column).statistics
            assert statistics.has_min_max
            assert statistics.min <= statistics.max

    # A filter on PUMA through Polars, the way a reader would do it, returns exactly those buildings.
    all_rows = pl.concat(read_folder(bulk_dir).values())
    puma = all_rows["in.puma"][0]
    filtered = pl.scan_parquet(str(bulk_dir) + "/").filter(pl.col("in.puma").is_in([puma])).collect()
    assert set(filtered["bldg_id"]) == set(all_rows.filter(pl.col("in.puma") == puma)["bldg_id"])


def test_bulk_folder_scans_with_its_state_and_upgrade(release_dir: Path, bulk_dir: Path) -> None:
    frame = pl.scan_parquet(str(release_dir / "load_curve_hourly_bulk") + "/", hive_partitioning=True).collect()

    assert frame.height == BUILDINGS * ROWS
    assert frame["state"].unique().to_list() == [STATE]


def test_converting_leaves_the_source_files_and_no_scratch_folder(release_dir: Path, bldg_ids: list[int]) -> None:
    source = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    before = {path.name: path.read_bytes() for path in source.iterdir()}

    conversion = convert_load_curves(release_dir.parent, release_dir.name, "bulk", **SMALL_SIZES)

    assert {path.name: path.read_bytes() for path in source.iterdir()} == before
    assert scratch_folders(release_dir) == []
    (folder,) = conversion.folders
    assert (folder.file_type, folder.state, folder.upgrade) == ("load_curve_hourly", STATE, "00")
    assert (folder.buildings, folder.files, folder.rows) == (BUILDINGS, 3, BUILDINGS * ROWS)
    assert folder.target == release_dir / "load_curve_hourly_bulk" / f"state={STATE}" / "upgrade=00"


# --- Round trip ---


@pytest.mark.parametrize(
    "file_type", ["load_curve_15min", "load_curve_hourly", "load_curve_daily", "load_curve_monthly"]
)
def test_round_trip_gives_back_exactly_the_files_it_started_from(
    tmp_path: Path, bldg_ids: list[int], file_type: str
) -> None:
    release_dir = tmp_path / RELEASE
    per_building = write_per_building(release_dir, bldg_ids, file_type)
    write_metadata(release_dir, bldg_ids)
    original = read_folder(per_building)

    convert_load_curves(release_dir.parent, release_dir.name, "bulk", bsf_version="1.6.7", **SMALL_SIZES)
    convert_load_curves(release_dir.parent, release_dir.name, "per_building", replace=True)

    back = read_folder(per_building)
    assert list(back) == list(original)
    for name, frame in original.items():
        assert back[name].schema == frame.schema, name
        assert back[name].equals(frame), name


def test_bulk_to_per_building_into_an_empty_folder(release_dir: Path, bulk_dir: Path, bldg_ids: list[int]) -> None:
    per_building = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    original = read_folder(per_building)
    for path in per_building.iterdir():
        path.unlink()

    conversion = convert_load_curves(release_dir.parent, release_dir.name, "per_building")

    assert read_folder(per_building).keys() == original.keys()
    assert sorted(original) == sorted(f"{bldg_id}-0.parquet" for bldg_id in bldg_ids)
    assert conversion.folders[0].buildings == BUILDINGS
    assert conversion.bldg_ids_not_found == frozenset()
    assert scratch_folders(release_dir) == []


def test_bulk_to_per_building_for_a_list_of_buildings(release_dir: Path, bulk_dir: Path, bldg_ids: list[int]) -> None:
    per_building = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    original = read_folder(per_building)
    shutil.rmtree(per_building)
    wanted = [bldg_ids[0], bldg_ids[17], bldg_ids[49]]

    conversion = convert_load_curves(
        release_dir.parent, release_dir.name, "per_building", bldg_ids=[*wanted, 999_999_999]
    )

    back = read_folder(per_building)
    assert sorted(back) == sorted(f"{bldg_id}-0.parquet" for bldg_id in wanted)
    for name, frame in back.items():
        assert frame.equals(original[name])
    assert conversion.folders[0].buildings == 3
    assert conversion.bldg_ids_not_found == frozenset({999_999_999})


def test_per_building_files_are_added_next_to_the_ones_already_there(
    release_dir: Path, bulk_dir: Path, bldg_ids: list[int]
) -> None:
    per_building = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    original = read_folder(per_building)
    first_list, second_list = bldg_ids[:3], bldg_ids[3:6]
    for bldg_id in first_list + second_list:
        (per_building / f"{bldg_id}-0.parquet").unlink()
    kept = {path.name: path.read_bytes() for path in per_building.iterdir()}
    assert len(kept) == BUILDINGS - 6

    # One list now and another later, with no --replace: neither touches what is already there.
    convert_load_curves(release_dir.parent, release_dir.name, "per_building", bldg_ids=first_list)
    convert_load_curves(release_dir.parent, release_dir.name, "per_building", bldg_ids=second_list)

    back = read_folder(per_building)
    assert back.keys() == original.keys()
    for bldg_id in first_list + second_list:
        assert back[f"{bldg_id}-0.parquet"].equals(original[f"{bldg_id}-0.parquet"])
    assert {name: (per_building / name).read_bytes() for name in kept} == kept
    assert scratch_folders(release_dir) == []


def test_stops_before_writing_when_a_building_to_convert_already_has_a_file(
    release_dir: Path, bulk_dir: Path, bldg_ids: list[int]
) -> None:
    per_building = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    (per_building / f"{bldg_ids[0]}-0.parquet").unlink()
    before = {path.name: path.read_bytes() for path in per_building.iterdir()}

    # bldg_ids[0] has no file, but the two others do.
    with pytest.raises(BuildingsExistError, match=r"2 building\(s\) to convert already have a file") as error:
        convert_load_curves(release_dir.parent, release_dir.name, "per_building", bldg_ids=bldg_ids[:3])

    assert error.value.existing == {per_building: bldg_ids[1:3]}
    assert "Other buildings' files are kept" in str(error.value)
    assert {path.name: path.read_bytes() for path in per_building.iterdir()} == before
    assert scratch_folders(release_dir) == []

    # The same goes for converting every building back.
    with pytest.raises(BuildingsExistError, match=f"{BUILDINGS - 1} building"):
        convert_load_curves(release_dir.parent, release_dir.name, "per_building")


def test_replace_overwrites_only_the_buildings_being_converted(
    release_dir: Path, bulk_dir: Path, bldg_ids: list[int]
) -> None:
    per_building = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    original = read_folder(per_building)
    wanted = bldg_ids[:3]
    for bldg_id in wanted:
        # Stand-ins for files that were changed after the bulk copy was made.
        building_frame(bldg_id).head(2).write_parquet(per_building / f"{bldg_id}-0.parquet")
    others = {
        path.name: path.read_bytes()
        for path in per_building.iterdir()
        if path.name not in {f"{bldg_id}-0.parquet" for bldg_id in wanted}
    }

    conversion = convert_load_curves(
        release_dir.parent, release_dir.name, "per_building", bldg_ids=wanted, replace=True
    )

    back = read_folder(per_building)
    assert back.keys() == original.keys()
    for bldg_id in wanted:
        assert back[f"{bldg_id}-0.parquet"].equals(original[f"{bldg_id}-0.parquet"])
    assert {name: (per_building / name).read_bytes() for name in others} == others
    assert conversion.folders[0].buildings == 3


def test_a_failure_while_writing_per_building_files_changes_nothing(
    release_dir: Path, bulk_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    per_building = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    before = {path.name: path.read_bytes() for path in per_building.iterdir()}
    split_row_group = bulk._split_row_group
    calls = []

    def fail_on_the_third_row_group(*args: object) -> int:
        calls.append(args)
        if len(calls) == 3:
            msg = "disk full"
            raise OSError(msg)
        return split_row_group(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(bulk, "_split_row_group", fail_on_the_third_row_group)

    with pytest.raises(OSError, match="disk full"):
        convert_load_curves(release_dir.parent, release_dir.name, "per_building", replace=True)

    assert {path.name: path.read_bytes() for path in per_building.iterdir()} == before
    assert scratch_folders(release_dir) == []


def test_a_list_that_matches_no_building_writes_nothing(release_dir: Path, bulk_dir: Path) -> None:
    per_building = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    before = sorted(path.name for path in per_building.iterdir())

    conversion = convert_load_curves(
        release_dir.parent, release_dir.name, "per_building", bldg_ids=[999_999_999], replace=True
    )

    assert conversion.folders == []
    assert conversion.bldg_ids_not_found == frozenset({999_999_999})
    assert sorted(path.name for path in per_building.iterdir()) == before


# --- Existing data in the target, and failures ---


def test_stops_before_writing_when_the_target_holds_data(release_dir: Path, bulk_dir: Path) -> None:
    before = {path.name: path.read_bytes() for path in bulk_dir.iterdir()}

    with pytest.raises(TargetNotEmptyError, match="--replace") as error:
        convert_load_curves(release_dir.parent, release_dir.name, "bulk")

    assert error.value.targets == [bulk_dir]
    assert {path.name: path.read_bytes() for path in bulk_dir.iterdir()} == before
    assert scratch_folders(release_dir) == []


def test_replace_swaps_the_whole_folder(release_dir: Path, bulk_dir: Path) -> None:
    assert len(list(bulk_dir.iterdir())) == 3

    # At the default sizes fifty small buildings fit in one file: the two other files must not stay behind.
    convert_load_curves(release_dir.parent, release_dir.name, "bulk", replace=True)

    assert [path.name for path in bulk_dir.iterdir()] == ["part-00000.parquet"]
    assert pl.read_parquet(bulk_dir / "part-00000.parquet")["bldg_id"].n_unique() == BUILDINGS


def test_a_failure_while_writing_leaves_the_target_as_it_was(
    release_dir: Path, bulk_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = {path.name: path.read_bytes() for path in bulk_dir.iterdir()}
    row_group_frame = bulk._row_group_frame
    calls = []

    def fail_on_the_third_row_group(*args: object) -> pl.DataFrame:
        calls.append(args)
        if len(calls) == 3:
            msg = "disk full"
            raise OSError(msg)
        return row_group_frame(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(bulk, "_row_group_frame", fail_on_the_third_row_group)

    with pytest.raises(OSError, match="disk full"):
        convert_load_curves(release_dir.parent, release_dir.name, "bulk", replace=True, **SMALL_SIZES)

    assert {path.name: path.read_bytes() for path in bulk_dir.iterdir()} == before
    assert scratch_folders(release_dir) == []


def test_a_failure_while_moving_into_place_puts_the_old_data_back(
    release_dir: Path, bulk_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = {path.name: path.read_bytes() for path in bulk_dir.iterdir()}
    rename = os.rename

    def fail_to_move_the_new_folder(source: Path, target: Path) -> None:
        if Path(source).name == "new":
            msg = "cannot move"
            raise OSError(msg)
        rename(source, target)

    monkeypatch.setattr(os, "rename", fail_to_move_the_new_folder)

    with pytest.raises(OSError, match="cannot move"):
        convert_load_curves(release_dir.parent, release_dir.name, "bulk", replace=True)

    assert {path.name: path.read_bytes() for path in bulk_dir.iterdir()} == before
    assert scratch_folders(release_dir) == []


def test_a_failure_leaves_no_new_target_folder(release_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object) -> pl.DataFrame:
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr(bulk, "_row_group_frame", fail)

    with pytest.raises(OSError, match="disk full"):
        convert_load_curves(release_dir.parent, release_dir.name, "bulk", **SMALL_SIZES)

    assert not (release_dir / "load_curve_hourly_bulk" / f"state={STATE}" / "upgrade=00").exists()
    assert scratch_folders(release_dir) == []


def test_building_not_in_the_metadata_is_an_error(release_dir: Path) -> None:
    source = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    building_frame(999_999_999).write_parquet(source / "999999999-0.parquet")

    with pytest.raises(ConversionError, match=r"1 building\(s\) in .* are not in the metadata for RI in .*999999999"):
        convert_load_curves(release_dir.parent, release_dir.name, "bulk")

    assert not (release_dir / "load_curve_hourly_bulk").exists()


def test_files_with_different_columns_are_an_error(release_dir: Path, bldg_ids: list[int]) -> None:
    source = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    odd = building_frame(bldg_ids[3]).with_columns(pl.lit(1.0).alias("out.extra"))
    odd.write_parquet(source / f"{bldg_ids[3]}-0.parquet")

    with pytest.raises(ConversionError, match=r"doesn't have the same columns.*Extra columns: \['out.extra'\]"):
        convert_load_curves(release_dir.parent, release_dir.name, "bulk")


def test_a_building_in_two_files_is_an_error(release_dir: Path, bldg_ids: list[int]) -> None:
    source = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    building_frame(bldg_ids[0]).write_parquet(source / "copy.parquet")

    with pytest.raises(ConversionError, match=f"Building {bldg_ids[0]} is in two files"):
        convert_load_curves(release_dir.parent, release_dir.name, "bulk")


def test_a_file_with_two_buildings_is_an_error(release_dir: Path, bldg_ids: list[int]) -> None:
    source = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    two = pl.concat([building_frame(bldg_ids[0]), building_frame(bldg_ids[1])])
    two.write_parquet(source / f"{bldg_ids[0]}-0.parquet")

    with pytest.raises(ConversionError, match="holds 2 buildings"):
        convert_load_curves(release_dir.parent, release_dir.name, "bulk")


# --- Choosing what to convert ---


def test_release_is_the_name_of_a_folder_in_the_data_folder(tmp_path: Path, bldg_ids: list[int]) -> None:
    for release in (RELEASE, "res_2024_tmy3_2"):
        write_per_building(tmp_path / release, bldg_ids[:5])
        write_metadata(tmp_path / release, bldg_ids[:5])

    conversion = convert_load_curves(tmp_path, RELEASE, "bulk")

    # Only the release that was named is converted. A string works as well as a Path.
    assert [folder.target for folder in conversion.folders] == [
        tmp_path / RELEASE / "load_curve_hourly_bulk" / f"state={STATE}" / "upgrade=00"
    ]
    assert not (tmp_path / "res_2024_tmy3_2" / "load_curve_hourly_bulk").exists()
    assert convert_load_curves(str(tmp_path), RELEASE, "bulk", replace=True).folders == conversion.folders


@pytest.mark.parametrize("release", ["", ".", "..", f"data/{RELEASE}", f"data\\{RELEASE}"])
def test_release_must_be_a_folder_name_not_a_path(tmp_path: Path, release: str) -> None:
    with pytest.raises(ValueError, match="release must be the name of a folder"):
        convert_load_curves(tmp_path, release, "bulk")


def test_a_release_that_is_not_in_the_data_folder_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=f"There is no release named {RELEASE} in "):
        convert_load_curves(tmp_path, RELEASE, "bulk")


# --- Where each building's PUMA comes from ---


def bulk_pumas(release_dir: Path, upgrade: str = "00") -> dict[int, str | None]:
    """The PUMA each building is stored under in a bulk folder."""
    folder = release_dir / "load_curve_hourly_bulk" / f"state={STATE}" / f"upgrade={upgrade}"
    frame = pl.read_parquet(folder, hive_partitioning=False).select("bldg_id", "in.puma").unique()
    return dict(zip(frame["bldg_id"].to_list(), frame["in.puma"].to_list(), strict=True))


def test_pumas_are_read_from_the_metadata_of_the_release_whatever_its_name(tmp_path: Path, bldg_ids: list[int]) -> None:
    # Not the PUMAs of the building list that ships with bsf, and not a release bsf knows.
    pumas: dict[int, str | None] = {bldg_id: f"G9900{index % 4}" for index, bldg_id in enumerate(bldg_ids)}
    release_dir = tmp_path / "my_copy"
    write_per_building(release_dir, bldg_ids)
    write_metadata(release_dir, bldg_ids, pumas=pumas)

    conversion = convert_load_curves(tmp_path, "my_copy", "bulk", **SMALL_SIZES)

    assert conversion.folders[0].buildings == BUILDINGS
    assert bulk_pumas(release_dir) == pumas
    first_file = pl.read_parquet(conversion.folders[0].target / "part-00000.parquet")  # type: ignore[operator]
    # Sorted by those PUMAs: the twenty buildings of the first file are the thirteen of one PUMA and seven of the next.
    assert sorted(first_file["in.puma"].unique().to_list()) == ["G99000", "G99001"]


def test_metadata_of_any_upgrade_of_the_state_will_do(tmp_path: Path, bldg_ids: list[int]) -> None:
    release_dir = tmp_path / RELEASE
    write_per_building(release_dir, bldg_ids[:10], upgrade="02")
    # Half the buildings are listed in the metadata of upgrade 0, the others in that of upgrade 1.
    write_metadata(release_dir, bldg_ids[:5], upgrade="00")
    write_metadata(release_dir, bldg_ids[5:10], upgrade="01")

    convert_load_curves(tmp_path, RELEASE, "bulk")

    assert bulk_pumas(release_dir, "02").keys() == set(bldg_ids[:10])


def test_a_building_listed_in_two_metadata_files_needs_the_same_puma_in_both(
    tmp_path: Path, bldg_ids: list[int], ri_pumas: dict[int, str | None]
) -> None:
    release_dir = tmp_path / RELEASE
    write_per_building(release_dir, bldg_ids[:10])
    write_metadata(release_dir, bldg_ids[:10])
    write_metadata(release_dir, bldg_ids[:10], name="metadata-sb.parquet")

    convert_load_curves(tmp_path, RELEASE, "bulk")
    assert bulk_pumas(release_dir) == {bldg_id: ri_pumas[bldg_id] for bldg_id in bldg_ids[:10]}

    elsewhere: dict[int, str | None] = dict.fromkeys(bldg_ids[:10], "G99000")
    write_metadata(release_dir, bldg_ids[:10], upgrade="01", pumas=elsewhere)
    with pytest.raises(ConversionError, match="gives some buildings more than one PUMA"):
        convert_load_curves(tmp_path, RELEASE, "bulk", replace=True)


def test_the_puma_column_has_another_name_in_some_releases(tmp_path: Path, bldg_ids: list[int]) -> None:
    release_dir = tmp_path / RELEASE
    write_per_building(release_dir, bldg_ids[:10])
    write_metadata(release_dir, bldg_ids[:10], puma_column="in.nhgis_puma_gisjoin")

    convert_load_curves(tmp_path, RELEASE, "bulk")

    assert None not in bulk_pumas(release_dir).values()


def test_a_state_without_metadata_stops_the_conversion_before_anything_is_written(
    tmp_path: Path, bldg_ids: list[int]
) -> None:
    release_dir = tmp_path / RELEASE
    write_per_building(release_dir, bldg_ids[:5])
    write_metadata(release_dir, bldg_ids[:5])
    write_per_building(release_dir, sorted(puma_by_bldg_id(RELEASE, "VT"))[:5], state="VT")

    with pytest.raises(ConversionError, match=r"There is no metadata for VT in .*metadata"):
        convert_load_curves(tmp_path, RELEASE, "bulk")

    # Rhode Island has metadata and comes first, but it is not converted either.
    assert not (release_dir / "load_curve_hourly_bulk").exists()
    assert scratch_folders(release_dir) == []
    assert [folder.state for folder in convert_load_curves(tmp_path, RELEASE, "bulk", states=["RI"]).folders] == ["RI"]


def test_metadata_without_a_puma_column_is_an_error(tmp_path: Path, bldg_ids: list[int]) -> None:
    release_dir = tmp_path / RELEASE
    write_per_building(release_dir, bldg_ids[:5])
    write_metadata(release_dir, bldg_ids[:5], puma_column="in.county")

    with pytest.raises(ConversionError, match="has no file with a 'bldg_id' column and a PUMA column"):
        convert_load_curves(tmp_path, RELEASE, "bulk")


def test_metadata_can_be_read_from_somewhere_else_in_the_data_folder(tmp_path: Path, bldg_ids: list[int]) -> None:
    # A copy of a release that has load curves only. The release it was copied from has the metadata.
    write_per_building(tmp_path / "my_copy", bldg_ids[:10])
    one_file = write_metadata(tmp_path / RELEASE, bldg_ids[:10])
    with pytest.raises(ConversionError, match=r"There is no metadata for RI in .*my_copy.metadata"):
        convert_load_curves(tmp_path, "my_copy", "bulk")

    # A metadata folder, by its path inside the data folder or by its full path, or one file.
    for metadata in (
        f"{RELEASE}/metadata",
        tmp_path / RELEASE / "metadata",
        str(tmp_path / RELEASE / "metadata") + "/",
        one_file.relative_to(tmp_path).as_posix(),
    ):
        conversion = convert_load_curves(tmp_path, "my_copy", "bulk", metadata=metadata, replace=True)
        assert conversion.folders[0].buildings == 10

    # Going back needs no metadata: the PUMA is already in the files.
    convert_load_curves(tmp_path, "my_copy", "per_building", replace=True)


@pytest.mark.parametrize("metadata", ["/somewhere/else/metadata", "../other/metadata", "s3://bucket/metadata", "/"])
def test_metadata_must_be_inside_the_data_folder(release_dir: Path, metadata: str) -> None:
    with pytest.raises(ValueError, match="metadata must be a path inside"):
        convert_load_curves(release_dir.parent, release_dir.name, "bulk", metadata=metadata)


def test_a_metadata_file_that_does_not_exist_is_an_error(release_dir: Path) -> None:
    with pytest.raises(ConversionError, match=r"The metadata file .*nowhere.parquet was not found"):
        convert_load_curves(release_dir.parent, release_dir.name, "bulk", metadata="nowhere.parquet")

    assert not (release_dir / "load_curve_hourly_bulk").exists()


# --- Converting to whichever layout is missing ---


def test_both_writes_the_layout_each_folder_does_not_have_yet(tmp_path: Path, bldg_ids: list[int]) -> None:
    release_dir = tmp_path / RELEASE
    # Upgrade 0 is stored per building only, upgrade 1 in the bulk layout only, upgrade 2 in both.
    for upgrade in ("00", "01", "02"):
        write_per_building(release_dir, bldg_ids[:10], upgrade=upgrade)
    write_metadata(release_dir, bldg_ids[:10])
    convert_load_curves(tmp_path, RELEASE, "bulk", upgrades=[1, 2], **SMALL_SIZES)
    shutil.rmtree(release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=01")
    before = {
        upgrade: read_folder(release_dir / "load_curve_hourly" / f"state={STATE}" / f"upgrade={upgrade}")
        for upgrade in ("00", "02")
    }

    conversion = convert_load_curves(tmp_path, RELEASE, "both", **SMALL_SIZES)

    assert [(folder.upgrade, folder.layout, folder.buildings) for folder in conversion.folders] == [
        ("00", "bulk", 10),
        ("01", "per_building", 10),
    ]
    assert conversion.already_in_both == [release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=02"]
    for upgrade in ("00", "01", "02"):
        per_building = release_dir / "load_curve_hourly" / f"state={STATE}" / f"upgrade={upgrade}"
        bulk_folder = release_dir / "load_curve_hourly_bulk" / f"state={STATE}" / f"upgrade={upgrade}"
        assert len(read_folder(per_building)) == 10
        assert pl.read_parquet(bulk_folder, hive_partitioning=False)["bldg_id"].n_unique() == 10
    # The files that were already there are the ones the new ones were made from, and are unchanged.
    for upgrade, files in before.items():
        after = read_folder(release_dir / "load_curve_hourly" / f"state={STATE}" / f"upgrade={upgrade}")
        assert after.keys() == files.keys()
        assert all(after[name].equals(files[name]) for name in files)

    # A second run finds nothing left to do, and that is not an error.
    again = convert_load_curves(tmp_path, RELEASE, "both")
    assert again.folders == []
    assert len(again.already_in_both) == 3


def test_both_gives_back_the_files_bsf_downloaded(release_dir: Path, bulk_dir: Path) -> None:
    per_building = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    original = read_folder(per_building)
    shutil.rmtree(per_building)

    conversion = convert_load_curves(release_dir.parent, release_dir.name, "both")

    assert [folder.layout for folder in conversion.folders] == ["per_building"]
    written = read_folder(per_building)
    assert written.keys() == original.keys()
    assert all(written[name].equals(original[name]) for name in original)


def test_both_takes_a_bsf_version_but_no_list_of_buildings(tmp_path: Path, bldg_ids: list[int]) -> None:
    release_dir = tmp_path / RELEASE
    write_per_building(release_dir, bldg_ids[:10])
    write_metadata(release_dir, bldg_ids[:10])

    # A list of buildings would leave one layout with fewer buildings than the other.
    with pytest.raises(ValueError, match="bldg_ids only applies"):
        convert_load_curves(tmp_path, RELEASE, "both", bldg_ids=bldg_ids[:2])
    convert_load_curves(tmp_path, RELEASE, "both", bsf_version="1.6.7", **SMALL_SIZES)

    bulk_folder = release_dir / "load_curve_hourly_bulk" / f"state={STATE}" / "upgrade=00"
    assert pl.read_parquet(bulk_folder, hive_partitioning=False)["bsf_version"].unique().to_list() == ["1.6.7"]


def test_both_needs_metadata_only_for_what_it_writes_in_the_bulk_layout(tmp_path: Path, bldg_ids: list[int]) -> None:
    release_dir = tmp_path / RELEASE
    write_per_building(release_dir, bldg_ids[:5])
    write_metadata(release_dir, bldg_ids[:5])
    convert_load_curves(tmp_path, RELEASE, "bulk")
    shutil.rmtree(release_dir / "metadata")
    shutil.rmtree(release_dir / "load_curve_hourly")

    conversion = convert_load_curves(tmp_path, RELEASE, "both")
    assert [folder.layout for folder in conversion.folders] == ["per_building"]

    # The other way, each building's PUMA has to be looked up.
    shutil.rmtree(release_dir / "load_curve_hourly_bulk")
    with pytest.raises(ConversionError, match="There is no metadata for RI"):
        convert_load_curves(tmp_path, RELEASE, "both")
    assert scratch_folders(release_dir) == []


@pytest.fixture
def one_more(release_dir: Path, ri_pumas: dict[int, str | None], bldg_ids: list[int]) -> int:
    """A fifty-first RI building, which the metadata of `release_dir` lists as well. It has no load curve yet."""
    bldg_id = sorted(ri_pumas)[BUILDINGS]
    write_metadata(release_dir, [*bldg_ids, bldg_id])
    return bldg_id


def test_both_completes_both_layouts_when_they_hold_different_buildings(
    release_dir: Path, bldg_ids: list[int], one_more: int, ri_pumas: dict[int, str | None]
) -> None:
    per_building = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    bulk_dir = release_dir / "load_curve_hourly_bulk" / f"state={STATE}" / "upgrade=00"
    convert_load_curves(release_dir.parent, release_dir.name, "bulk", bsf_version="1.6.7", **SMALL_SIZES)
    original = read_folder(per_building)
    # One building loses its per-building file, and one gets a file that the bulk layout doesn't have.
    (per_building / f"{bldg_ids[0]}-0.parquet").unlink()
    building_frame(one_more).write_parquet(per_building / f"{one_more}-0.parquet")
    kept = {path: path.stat().st_mtime_ns for path in per_building.iterdir()}

    conversion = convert_load_curves(release_dir.parent, release_dir.name, "both", bsf_version="1.7.0", **SMALL_SIZES)

    (difference,) = conversion.differences
    assert (difference.file_type, difference.state, difference.upgrade) == ("load_curve_hourly", STATE, "00")
    assert (difference.per_building, difference.bulk) == (per_building, bulk_dir)
    assert difference.only_in_bulk == {bldg_ids[0]}
    assert difference.only_in_per_building == {one_more}
    assert difference.in_both == set(bldg_ids[1:])
    assert str(difference) == (
        f"load_curve_hourly, {STATE}, upgrade 0: 1 building(s) had a per-building file and were not in the bulk "
        "layout, and 1 building(s) were in the bulk layout and had no per-building file"
    )
    assert conversion.already_in_both == []
    # The missing per-building file is written from the bulk layout, then the bulk folder from all 51 files.
    assert [(folder.layout, folder.buildings, folder.files) for folder in conversion.folders] == [
        ("per_building", 1, 1),
        ("bulk", 51, 3),
    ]
    every = sorted([*bldg_ids, one_more])
    after = read_folder(per_building)
    assert list(after) == sorted(f"{bldg_id}-0.parquet" for bldg_id in every)
    assert after[f"{bldg_ids[0]}-0.parquet"].equals(original[f"{bldg_ids[0]}-0.parquet"])
    # The per-building files that were there are not written again.
    assert {path: path.stat().st_mtime_ns for path in kept} == kept
    in_bulk = pl.read_parquet(bulk_dir, hive_partitioning=False)
    assert sorted(in_bulk["bldg_id"].unique().to_list()) == every
    assert in_bulk.height == ROWS * 51
    assert bulk_pumas(release_dir) == {bldg_id: ri_pumas[bldg_id] for bldg_id in every}
    # A building keeps the bsf version the old bulk folder recorded. The new one gets the version given now.
    versions = in_bulk.select("bldg_id", "bsf_version").unique()
    assert dict(zip(versions["bldg_id"].to_list(), versions["bsf_version"].to_list(), strict=True)) == {
        **dict.fromkeys(bldg_ids, "1.6.7"),
        one_more: "1.7.0",
    }
    assert scratch_folders(release_dir) == []

    # Now the two match.
    again = convert_load_curves(release_dir.parent, release_dir.name, "both")
    assert (again.folders, again.differences) == ([], [])
    assert again.already_in_both == [per_building]


def test_both_leaves_the_bulk_folder_alone_when_only_per_building_files_are_missing(
    tmp_path: Path, bldg_ids: list[int]
) -> None:
    release_dir = tmp_path / RELEASE
    write_per_building(release_dir, bldg_ids[:10], upgrade="00")
    write_per_building(release_dir, bldg_ids[:10], upgrade="01")
    write_metadata(release_dir, bldg_ids[:10])
    convert_load_curves(tmp_path, RELEASE, "bulk", upgrades=[0], **SMALL_SIZES)
    per_building = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    bulk_dir = release_dir / "load_curve_hourly_bulk" / f"state={STATE}" / "upgrade=00"
    (per_building / f"{bldg_ids[3]}-0.parquet").unlink()
    # Nothing has to be looked up to write per-building files, so the metadata isn't needed for upgrade 0.
    bulk_before = {path: path.stat().st_mtime_ns for path in bulk_dir.iterdir()}

    conversion = convert_load_curves(tmp_path, RELEASE, "both", **SMALL_SIZES)

    # Upgrade 1 had no bulk folder and gets one. Upgrade 0 gets the one per-building file it was missing.
    assert [(folder.upgrade, folder.layout, folder.buildings) for folder in conversion.folders] == [
        ("01", "bulk", 10),
        ("00", "per_building", 1),
    ]
    assert [(difference.upgrade, difference.only_in_bulk) for difference in conversion.differences] == [
        ("00", {bldg_ids[3]})
    ]
    assert len(read_folder(per_building)) == 10
    assert {path: path.stat().st_mtime_ns for path in bulk_dir.iterdir()} == bulk_before


def test_both_stops_before_writing_when_a_building_to_add_to_bulk_is_not_in_the_metadata(
    release_dir: Path, bulk_dir: Path, bldg_ids: list[int]
) -> None:
    per_building = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    (per_building / f"{bldg_ids[0]}-0.parquet").unlink()
    building_frame(999_999_999).write_parquet(per_building / "999999999-0.parquet")
    before = {path: path.stat().st_mtime_ns for folder in (per_building, bulk_dir) for path in folder.iterdir()}

    with pytest.raises(ConversionError, match=r"1 building\(s\) in .* are not in the metadata for RI.*999999999"):
        convert_load_curves(release_dir.parent, release_dir.name, "both")

    # Not even the per-building file that could have been written.
    assert {path: path.stat().st_mtime_ns for folder in (per_building, bulk_dir) for path in folder.iterdir()} == before


def test_a_file_that_is_not_named_as_bsf_names_it_is_not_a_buildings_file(
    release_dir: Path, bulk_dir: Path, bldg_ids: list[int]
) -> None:
    per_building = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    # A reader looks for <building ID>-<upgrade>.parquet, so it would not find this building's file.
    (per_building / f"{bldg_ids[0]}-0.parquet").rename(per_building / f"{bldg_ids[0]}-1.parquet")

    conversion = convert_load_curves(release_dir.parent, release_dir.name, "both")

    assert [difference.only_in_bulk for difference in conversion.differences] == [{bldg_ids[0]}]
    assert conversion.differences[0].only_in_per_building == set()
    assert [(folder.layout, folder.buildings) for folder in conversion.folders] == [("per_building", 1)]
    assert (per_building / f"{bldg_ids[0]}-0.parquet").exists()


def test_both_with_no_load_curves_at_all_is_an_error(tmp_path: Path) -> None:
    (tmp_path / RELEASE / "metadata").mkdir(parents=True)

    with pytest.raises(ConversionError, match="No load curves to convert were found"):
        convert_load_curves(tmp_path, RELEASE, "both")


def test_converts_every_type_state_and_upgrade_found_unless_narrowed(tmp_path: Path, bldg_ids: list[int]) -> None:
    release_dir = tmp_path / RELEASE
    write_per_building(release_dir, bldg_ids[:5], "load_curve_hourly", upgrade="00")
    write_per_building(release_dir, bldg_ids[:5], "load_curve_hourly", upgrade="01")
    write_per_building(release_dir, bldg_ids[:5], "load_curve_monthly", upgrade="00")
    vt_ids = sorted(puma_by_bldg_id(RELEASE, "VT"))[:5]
    write_per_building(release_dir, vt_ids, "load_curve_hourly", state="VT")
    write_metadata(release_dir, bldg_ids[:5])
    write_metadata(release_dir, vt_ids, state="VT")

    def converted(**narrowing: object) -> list[tuple[str, str, str]]:
        result = convert_load_curves(release_dir.parent, release_dir.name, "bulk", replace=True, **narrowing)  # type: ignore[arg-type]
        return [(folder.file_type, folder.state, folder.upgrade) for folder in result.folders]

    assert converted() == [
        ("load_curve_hourly", "RI", "00"),
        ("load_curve_hourly", "RI", "01"),
        ("load_curve_hourly", "VT", "00"),
        ("load_curve_monthly", "RI", "00"),
    ]
    assert converted(file_types=["load_curve_monthly"]) == [("load_curve_monthly", "RI", "00")]
    assert converted(states=["vt"]) == [("load_curve_hourly", "VT", "00")]
    assert converted(upgrades=["1"], states=["RI"]) == [("load_curve_hourly", "RI", "01")]
    assert converted(upgrades=[0], file_types=["load_curve_hourly"]) == [
        ("load_curve_hourly", "RI", "00"),
        ("load_curve_hourly", "VT", "00"),
    ]


def test_nothing_to_convert_is_an_error(release_dir: Path) -> None:
    with pytest.raises(ConversionError, match="No per-building load curves"):
        convert_load_curves(release_dir.parent, release_dir.name, "bulk", states=["NY"])
    with pytest.raises(ConversionError, match="No bulk load curves"):
        convert_load_curves(release_dir.parent, release_dir.name, "per_building")


def test_arguments_that_do_not_fit_the_direction_are_rejected(release_dir: Path) -> None:
    with pytest.raises(ValueError, match="bldg_ids only applies"):
        convert_load_curves(release_dir.parent, release_dir.name, "bulk", bldg_ids=[1])
    with pytest.raises(ValueError, match="bsf_version only applies"):
        convert_load_curves(release_dir.parent, release_dir.name, "per_building", bsf_version="1.6.7")
    with pytest.raises(ValueError, match="Only load curves have a bulk layout"):
        convert_load_curves(release_dir.parent, release_dir.name, "bulk", file_types=["metadata"])
    with pytest.raises(ValueError, match="to must be one of"):
        convert_load_curves(release_dir.parent, release_dir.name, "parquet")  # type: ignore[arg-type]


# --- The writer on its own ---


def test_writer_sorts_rows_it_is_given_out_of_order(tmp_path: Path) -> None:
    listed = [BulkBuilding(1, "G44000300"), BulkBuilding(2, "G44000100"), BulkBuilding(3, None)]

    def shuffled(ids: object) -> pl.DataFrame:
        return pl.concat([building_frame(bldg_id) for bldg_id in ids]).sample(fraction=1, shuffle=True, seed=1)  # type: ignore[attr-defined]

    paths = write_bulk_load_curves(tmp_path, listed, shuffled, rows_per_building=ROWS)

    written = pl.read_parquet(paths[0])
    assert written["bldg_id"].unique(maintain_order=True).to_list() == [2, 1, 3]
    assert written["in.puma"].unique(maintain_order=True).to_list() == ["G44000100", "G44000300", None]
    for bldg_id in (1, 2, 3):
        assert (
            written.filter(pl.col("bldg_id") == bldg_id).drop("in.puma", "bsf_version").equals(building_frame(bldg_id))
        )


def test_writer_keeps_a_bsf_version_that_the_rows_already_have(tmp_path: Path) -> None:
    listed = [BulkBuilding(1, "G44000100"), BulkBuilding(2, "G44000100")]
    versions = {1: "1.6.5", 2: None}

    def rows(ids: object) -> pl.DataFrame:
        return pl.concat(  # type: ignore[attr-defined]
            building_frame(bldg_id).with_columns(pl.lit(versions[bldg_id], dtype=pl.String).alias("bsf_version"))
            for bldg_id in ids
        )

    paths = write_bulk_load_curves(tmp_path, listed, rows, rows_per_building=ROWS, bsf_version="1.7.0")

    written = pl.read_parquet(paths[0]).select("bldg_id", "bsf_version").unique().sort("bldg_id")
    assert written.rows() == [(1, "1.6.5"), (2, None)]


def test_writer_refuses_rows_for_other_buildings_than_it_asked_for(tmp_path: Path) -> None:
    def wrong(ids: object) -> pl.DataFrame:
        return building_frame(7)

    with pytest.raises(ConversionError, match="got other buildings back"):
        write_bulk_load_curves(tmp_path, [BulkBuilding(1, "G44000100")], wrong, rows_per_building=ROWS)

    assert list(tmp_path.iterdir()) == []


def test_writer_reports_the_error_that_stopped_it_not_the_stop_itself(tmp_path: Path) -> None:
    # Three files written at once; the last one fails. The error raised must be that failure.
    def rows(ids: list[int]) -> pl.DataFrame:
        if 9 in ids:
            msg = "bad building 9"
            raise RuntimeError(msg)
        return pl.concat([building_frame(bldg_id) for bldg_id in ids])

    listed = [BulkBuilding(bldg_id, "G44000100") for bldg_id in range(1, 10)]

    with pytest.raises(RuntimeError, match="bad building 9"):
        write_bulk_load_curves(
            tmp_path, listed, rows, rows_per_building=ROWS, rows_per_row_group=ROWS, rows_per_file=ROWS * 3
        )

    assert not list(tmp_path.glob(".*.tmp"))


# --- The bsf convert command ---

runner = CliRunner()


def test_bsf_convert_to_bulk_and_back(release_dir: Path, bldg_ids: list[int]) -> None:
    per_building = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    original = read_folder(per_building)

    # Bulk is the default direction.
    to_bulk = runner.invoke(
        app,
        [
            "convert",
            str(release_dir.parent),
            release_dir.name,
            "--bsf_version",
            "1.6.7",
            "--rows_per_row_group",
            "192",
            "--rows_per_file",
            "480",
        ],
    )

    assert to_bulk.exit_code == 0, to_bulk.output
    bulk_dir = release_dir / "load_curve_hourly_bulk" / f"state={STATE}" / "upgrade=00"
    assert len(list(bulk_dir.glob("part-*.parquet"))) == 3
    assert pl.read_parquet(bulk_dir / "part-00000.parquet")["bsf_version"][0] == "1.6.7"
    assert "Converted to the bulk layout" in to_bulk.output

    ids_file = release_dir / "ids.txt"
    ids_file.write_text(f"{bldg_ids[0]}\n{bldg_ids[1]}\n42\n")
    convert = ["convert", str(release_dir.parent), release_dir.name]
    back = runner.invoke(app, [*convert, "--to", "per_building", "--bldg_ids_file", str(ids_file), "--replace"])

    assert back.exit_code == 0, back.output
    # The two buildings' files are overwritten; the 48 others stay.
    assert read_folder(per_building).keys() == original.keys()
    assert read_folder(per_building)[f"{bldg_ids[0]}-0.parquet"].equals(original[f"{bldg_ids[0]}-0.parquet"])
    assert "1 requested building(s) were not found: 42" in back.output

    without_replace = runner.invoke(app, [*convert, "--to", "per_building", "--bldg_ids_file", str(ids_file)])

    assert without_replace.exit_code == 1
    assert "2 building(s) to convert already have a file" in without_replace.output


def test_bsf_convert_exits_1_and_says_why_when_the_target_holds_data(release_dir: Path, bulk_dir: Path) -> None:
    result = runner.invoke(app, ["convert", str(release_dir.parent), release_dir.name])

    assert result.exit_code == 1
    assert "already hold data" in result.output
    assert "--replace" in result.output


def test_bsf_convert_exits_1_when_the_folder_does_not_exist(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["convert", str(tmp_path), RELEASE])

    assert result.exit_code == 1
    assert "is not a folder" in result.output.replace("\n", "")


def test_bsf_convert_narrows_by_state_type_and_upgrade(release_dir: Path) -> None:
    result = runner.invoke(
        app,
        [
            "convert",
            str(release_dir.parent),
            release_dir.name,
            "--states",
            "NY",
            "--file_type",
            "load_curve_hourly",
            "--upgrade_id",
            "0",
        ],
    )

    assert result.exit_code == 1
    assert "No per-building load curves to convert were found" in result.output.replace("\n", "")


def test_bsf_convert_to_both(release_dir: Path, bldg_ids: list[int]) -> None:
    per_building = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    convert = ["convert", str(release_dir.parent), release_dir.name, "--to", "both"]

    to_bulk = runner.invoke(app, convert)
    again = runner.invoke(app, convert)
    shutil.rmtree(per_building)
    to_per_building = runner.invoke(app, convert)

    assert to_bulk.exit_code == 0, to_bulk.output
    assert "Bulk layout" in to_bulk.output
    assert again.exit_code == 0, again.output
    assert "1 folder(s) were already stored in both layouts, with the same buildings" in again.output.replace("\n", "")
    assert to_per_building.exit_code == 0, to_per_building.output
    assert "Per-building files" in to_per_building.output
    assert len(read_folder(per_building)) == len(bldg_ids)


def test_bsf_convert_to_both_completes_layouts_that_hold_different_buildings(
    release_dir: Path, bulk_dir: Path, bldg_ids: list[int]
) -> None:
    per_building = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    (per_building / f"{bldg_ids[0]}-0.parquet").unlink()

    result = runner.invoke(app, ["convert", str(release_dir.parent), release_dir.name, "--to", "both"])

    output = " ".join(result.output.split())
    assert result.exit_code == 0, result.output
    assert "1 folder(s) were stored in both layouts, but not with the same buildings" in output
    assert "0 building(s) had a per-building file and were not in the bulk layout, and 1 building(s) were" in output
    assert (per_building / f"{bldg_ids[0]}-0.parquet").exists()


def test_bsf_convert_reads_pumas_from_the_metadata_it_is_pointed_at(tmp_path: Path, bldg_ids: list[int]) -> None:
    write_per_building(tmp_path / "my_copy", bldg_ids[:5])
    write_metadata(tmp_path / RELEASE, bldg_ids[:5])
    convert = ["convert", str(tmp_path), "my_copy"]

    without = runner.invoke(app, convert)
    pointed = runner.invoke(app, [*convert, "--metadata", f"{RELEASE}/metadata"])

    assert without.exit_code == 1
    assert "There is no metadata for RI" in " ".join(without.output.split())
    assert pointed.exit_code == 0, pointed.output


def test_bsf_convert_needs_the_data_folder_and_the_release(release_dir: Path) -> None:
    # The release folder alone was what the command took before.
    result = runner.invoke(app, ["convert", str(release_dir)])

    assert result.exit_code == 2
    assert "Missing argument" in result.output
    assert "{data_directory} {release}" in result.output


def test_bsf_without_a_subcommand_still_takes_its_options() -> None:
    # `bsf` became a command with a subcommand; its own options must keep working as before.
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert "buildstock-fetch version" in result.output
