"""Load curves in the bulk layout: a few large files per state and upgrade, sorted by PUMA.

bsf downloads load curves as one file per building:

    <release>/load_curve_hourly/state=NY/upgrade=00/100-0.parquet

The bulk layout holds the same rows in a few large files, in a folder of its own next to
the per-building one:

    <release>/load_curve_hourly_bulk/state=NY/upgrade=00/part-00000.parquet

In the bulk layout:

- Buildings are sorted by `in.puma`, then `bldg_id`. Each building's rows are sorted by `timestamp`.
- Buildings are split evenly into files, and each file evenly into row groups, so no file or
  row group is a small leftover. A building is never split across two row groups.
- Two columns are added at the end: `in.puma`, so a reader can filter by geography and skip
  row groups, and `bsf_version`, the version of bsf that downloaded the building (empty when
  it isn't known).

Both layouts can be on disk or in S3.

This module has the code that writes the bulk layout (`plan_bulk_files`,
`write_bulk_load_curves`) and the function that converts a folder from one layout to the
other (`convert_load_curves`).
"""

import contextlib
import io
import logging
import os
import re
import shutil
import threading
import uuid
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar, cast, get_args

import botocore.config
import botocore.exceptions
import botocore.session
import polars as pl
import pyarrow as pa
import pyarrow.fs
import pyarrow.parquet as pq

__all__ = [
    "BSF_VERSION_COLUMN",
    "BULK_FOLDER_SUFFIX",
    "DEFAULT_ROWS_PER_FILE",
    "DEFAULT_ROWS_PER_ROW_GROUP",
    "LOAD_CURVE_FILE_TYPES",
    "METADATA_FOLDER",
    "PUMA_COLUMN",
    "PUMA_COLUMNS_IN_METADATA",
    "BuildingsExistError",
    "BulkBuilding",
    "BulkFilePlan",
    "Conversion",
    "ConversionError",
    "ConvertTo",
    "ConvertedFolder",
    "Layout",
    "LayoutDifference",
    "LoadCurveFileType",
    "Location",
    "TargetNotEmptyError",
    "convert_load_curves",
    "plan_bulk_files",
    "write_bulk_load_curves",
]

logger = logging.getLogger(__name__)

Layout = Literal["bulk", "per_building"]
ConvertTo = Literal["bulk", "per_building", "both"]
"""What `convert_load_curves` is asked to write. "both" writes whichever layout a folder doesn't have yet."""
LoadCurveFileType = Literal["load_curve_15min", "load_curve_hourly", "load_curve_daily", "load_curve_monthly"]

LOAD_CURVE_FILE_TYPES: tuple[LoadCurveFileType, ...] = get_args(LoadCurveFileType)
"""The file types bsf writes one file per building, and so the ones that have a bulk layout."""

BULK_FOLDER_SUFFIX = "_bulk"
"""Added to a file type to name its bulk folder: `load_curve_hourly_bulk`."""

PUMA_COLUMN = "in.puma"

METADATA_FOLDER = "metadata"
"""The folder of a release that holds its metadata, as `state=XX/upgrade=NN/*.parquet`."""

PUMA_COLUMNS_IN_METADATA = ("in.puma", "in.nhgis_puma_gisjoin", "in.resstock_puma_id")
"""What the releases call the PUMA column in their metadata. The first one a file has is read."""
BSF_VERSION_COLUMN = "bsf_version"

# Chosen by the benchmark in switchbox-data/rate-design-platform#707. For hourly data (8,760
# rows per building) they are 64 buildings per row group and 256 buildings per file.
DEFAULT_ROWS_PER_ROW_GROUP = 560_640
DEFAULT_ROWS_PER_FILE = 2_242_560

# Each worker holds one row group in memory. Converting Rhode Island's hourly curves at the default
# sizes peaked at 2.4 GB with 1 worker and 6.6 GB with 4, and 8 workers were no faster than 4.
DEFAULT_MAX_WORKERS = 4

_ORDER_COLUMN = "__bsf_order"

_OTHER_LAYOUT: dict[Layout, Layout] = {"bulk": "per_building", "per_building": "bulk"}
# The name bsf gives a per-building file: <building ID>-<upgrade>.parquet.
_PER_BUILDING_NAME = re.compile(r"(\d+)-(\d+)\.parquet")
# What a conversion reads, for the message that says none was found. Ends in a space unless empty.
_SOURCE_NAMES: dict[ConvertTo, str] = {"bulk": "per-building ", "per_building": "bulk ", "both": ""}
_FOOTER_THREADS = 16

T = TypeVar("T")

ReadRows = Callable[[Sequence[int]], pl.DataFrame]
"""Given building IDs, returns all their load curve rows in one frame."""

Location = Path | str
"""Where a folder or file is: a `Path` on disk, or an "s3://bucket/key" string."""

ProgressCallback = Callable[[Location, int, int], None]
"""Called with the folder being written, the steps done so far and the total number of steps."""


class ConversionError(ValueError):
    """The data cannot be written in, or read from, the bulk layout."""


class _StoppedError(Exception):
    """Raised in a worker thread to end it early, after another thread failed."""


class TargetNotEmptyError(FileExistsError):
    """A bulk folder the conversion would write already holds data."""

    def __init__(self, targets: Sequence[Location]) -> None:
        self.targets = list(targets)
        listed = "\n".join(f"  {target}" for target in self.targets)
        super().__init__(
            f"{len(self.targets)} target folder(s) already hold data:\n{listed}\n"
            "Pass replace=True (--replace) to delete what they hold and write the converted data in its place."
        )


class BuildingsExistError(FileExistsError):
    """Buildings the conversion would write already have a per-building file."""

    def __init__(self, existing: dict[Location, list[int]]) -> None:
        self.existing = existing
        listed = "\n".join(
            f"  {target}: {len(bldg_ids)} building(s), such as {', '.join(str(bldg_id) for bldg_id in bldg_ids[:5])}"
            for target, bldg_ids in existing.items()
        )
        super().__init__(
            f"{sum(len(bldg_ids) for bldg_ids in existing.values())} building(s) to convert already have a file:\n"
            f"{listed}\n"
            "Pass replace=True (--replace) to overwrite the files of those buildings. Other buildings' files are kept."
        )


@dataclass(frozen=True)
class BulkBuilding:
    """A building to write in the bulk layout, with the PUMA it is sorted by."""

    bldg_id: int
    puma: str | None


@dataclass(frozen=True)
class BulkFilePlan:
    """One file of the bulk layout: its name, and the buildings of each of its row groups."""

    filename: str
    row_groups: tuple[tuple[BulkBuilding, ...], ...]

    @property
    def buildings(self) -> tuple[BulkBuilding, ...]:
        return tuple(building for row_group in self.row_groups for building in row_group)


@dataclass(frozen=True)
class ConvertedFolder:
    """What a conversion wrote for one file type, state and upgrade."""

    file_type: LoadCurveFileType
    state: str
    upgrade: str
    layout: Layout
    """The layout that was written."""
    source: Location
    target: Location
    buildings: int
    files: int
    rows: int


@dataclass(frozen=True)
class Conversion:
    """The result of `convert_load_curves`."""

    folders: list[ConvertedFolder]
    bldg_ids_not_found: frozenset[int]
    """The requested building IDs that are in none of the converted folders."""
    already_in_both: list[Location] = field(default_factory=list)
    """With `to="both"`: the per-building folders that already had a bulk folder next to them
    with the same buildings. Nothing was written for them."""
    differences: list["LayoutDifference"] = field(default_factory=list)
    """With `to="both"`: the folders that were stored in both layouts, but not with the same
    buildings. Each was completed, so both layouts now hold every building of either; what
    was written for that is in `folders`."""


@dataclass(frozen=True)
class LayoutDifference:
    """A file type, state and upgrade that was stored in both layouts, but not with the same buildings.

    It says what a conversion with `to="both"` found, before it completed both layouts.
    """

    file_type: LoadCurveFileType
    state: str
    upgrade: str
    per_building: Location
    bulk: Location
    in_both: frozenset[int]
    """The buildings that had a per-building file and were in the bulk layout."""
    only_in_per_building: frozenset[int]
    """The buildings that had a per-building file and were not in the bulk layout."""
    only_in_bulk: frozenset[int]
    """The buildings that were in the bulk layout and had no per-building file."""

    @property
    def buildings(self) -> frozenset[int]:
        """Every building of either layout."""
        return self.in_both | self.only_in_per_building | self.only_in_bulk

    def __str__(self) -> str:
        return (
            f"{self.file_type}, {self.state}, upgrade {int(self.upgrade)}: {len(self.only_in_per_building):,} "
            f"building(s) had a per-building file and were not in the bulk layout, and {len(self.only_in_bulk):,} "
            "building(s) were in the bulk layout and had no per-building file"
        )


def plan_bulk_files(
    buildings: Iterable[BulkBuilding],
    rows_per_building: int,
    rows_per_row_group: int = DEFAULT_ROWS_PER_ROW_GROUP,
    rows_per_file: int = DEFAULT_ROWS_PER_FILE,
) -> list[BulkFilePlan]:
    """Decide which buildings go in which file and row group of the bulk layout.

    Buildings are sorted by PUMA, then building ID (buildings without a PUMA go last). They
    are split evenly into as few files as hold at most `rows_per_file` rows each, and each
    file evenly into as few row groups as hold at most `rows_per_row_group` rows each. A
    row group always holds at least one whole building.

    For example, 1,911 buildings of 8,760 rows at the default sizes fit 64 to a row group
    and 256 to a file. That gives 8 files of 238 or 239 buildings, each with 4 row groups
    of 59 or 60 buildings.

    Args:
        buildings: The buildings to write.
        rows_per_building: How many rows one building has: 8,760 for hourly data.
        rows_per_row_group: The most rows a row group may hold.
        rows_per_file: The most rows a file may hold.

    Returns:
        One plan per file, in order: `part-00000.parquet`, `part-00001.parquet`, and so on.

    Raises:
        ValueError: If a size is not positive, a file would be smaller than a row group, or
            a building is listed twice.
    """
    if rows_per_building < 1 or rows_per_row_group < 1 or rows_per_file < 1:
        msg = "rows_per_building, rows_per_row_group and rows_per_file must all be at least 1"
        raise ValueError(msg)
    if rows_per_file < rows_per_row_group:
        msg = f"rows_per_file ({rows_per_file}) must be at least rows_per_row_group ({rows_per_row_group})"
        raise ValueError(msg)

    ordered = sorted(buildings, key=_sort_key)
    if len({building.bldg_id for building in ordered}) != len(ordered):
        msg = "A building is listed more than once"
        raise ValueError(msg)

    buildings_per_row_group = max(1, rows_per_row_group // rows_per_building)
    buildings_per_file = max(buildings_per_row_group, rows_per_file // rows_per_building)
    return [
        BulkFilePlan(
            filename=f"part-{index:05d}.parquet",
            row_groups=tuple(tuple(group) for group in _split_evenly(in_file, buildings_per_row_group)),
        )
        for index, in_file in enumerate(_split_evenly(ordered, buildings_per_file))
    ]


def write_bulk_load_curves(
    target_dir: Location,
    buildings: Iterable[BulkBuilding],
    read_rows: ReadRows,
    rows_per_building: int,
    *,
    bsf_version: str | None = None,
    rows_per_row_group: int = DEFAULT_ROWS_PER_ROW_GROUP,
    rows_per_file: int = DEFAULT_ROWS_PER_FILE,
    max_workers: int | None = None,
    on_buildings_written: Callable[[int], None] | None = None,
) -> list[Location]:
    """Write buildings' load curves into `target_dir` in the bulk layout.

    One row group is read and written at a time, so each worker never holds more than one
    row group in memory. A file only appears under its name when it is complete, so a crash
    never leaves a half-written `part-*.parquet`.

    `target_dir` should be empty. Files already there are not removed.

    Args:
        target_dir: The folder to write the `part-*.parquet` files to: a path on disk, or an
            "s3://bucket/key" string. Created if missing.
        buildings: The buildings to write, each with its PUMA.
        read_rows: Called with the building IDs of one row group; returns all their rows.
            The frame must have `bldg_id` and `timestamp` columns, and the same columns
            every time. If it has a `bsf_version` column, those values are kept.
        rows_per_building: How many rows one building has. See `plan_bulk_files`.
        bsf_version: The bsf version that downloaded these buildings, written to the
            `bsf_version` column. Leave as None when it isn't known.
        rows_per_row_group: The most rows a row group may hold.
        rows_per_file: The most rows a file may hold.
        max_workers: How many files to write at the same time. Defaults to 4.
        on_buildings_written: Called after each row group with the number of buildings in it.
            It can be called from several threads.

    Returns:
        The files written, in order.

    Raises:
        ConversionError: If `read_rows` returns other buildings than were asked for, lacks
            a needed column, or returns different columns for different row groups.
    """
    plans = plan_bulk_files(buildings, rows_per_building, rows_per_row_group, rows_per_file)
    store = _open_store(target_dir)
    written = _write_bulk_files(store, "", plans, read_rows, bsf_version, max_workers, on_buildings_written)
    return [store.location(path) for path in written]


def convert_load_curves(  # noqa: C901
    data_path: Location,
    release: str,
    to: ConvertTo = "bulk",
    *,
    metadata: Location | None = None,
    file_types: Collection[str] | None = None,
    states: Collection[str] | None = None,
    upgrades: Collection[str | int] | None = None,
    bldg_ids: Collection[int] | None = None,
    bsf_version: str | None = None,
    rows_per_row_group: int = DEFAULT_ROWS_PER_ROW_GROUP,
    rows_per_file: int = DEFAULT_ROWS_PER_FILE,
    replace: bool = False,
    max_workers: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> Conversion:
    """Convert load curves that are already downloaded from one layout to the other, on disk or in S3.

    The load curves are those of one release: the folder named `release` inside `data_path`.

    With `to="bulk"`, each `<file type>/state=XX/upgrade=NN/` folder of per-building files
    is written as `<file type>_bulk/state=XX/upgrade=NN/part-*.parquet`. With
    `to="per_building"` it goes the other way, and the two columns the bulk layout adds
    (`in.puma`, `bsf_version`) are dropped, so the files match what bsf downloads. With
    `to="both"`, each file type, state and upgrade that is stored in one layout only is
    written in the other one. One that is already stored in both is checked: if its two
    layouts hold the same buildings, nothing is written. If they don't, both are completed,
    so that each holds every building of either. First the buildings that only the bulk
    layout has get a per-building file. Then, if some buildings had a per-building file
    only, the bulk folder is written again from the per-building files, in place of the
    old one. For a building that was in both, that keeps the rows of its per-building
    file, and the `bsf_version` the old bulk folder recorded for it.

    Writing the bulk layout needs each building's PUMA, which is read from the release's
    metadata: `<release>/metadata/state=XX/upgrade=NN/*.parquet`, the layout bsf downloads.
    The metadata of any upgrade of the state will do. If a state has none, the conversion
    stops before it writes anything.

    The source folders are not changed. Everything is first written under a temporary name
    inside the release folder, so a conversion that fails or is interrupted leaves the
    target as it was:

    - A bulk folder is moved into place whole when it is complete. If the target already
      holds data, the conversion stops, unless `replace` is given: then the new folder
      takes the place of the old one.
    - Per-building files are added to the target folder, next to the files already there.
      If a building to convert already has a file, the conversion stops, unless `replace`
      is given: then those buildings' files are overwritten. Other buildings' files are
      never touched.

    In S3, files are read from and written to the bucket directly; nothing is stored on
    local disk. S3 cannot rename a folder, so the finished files are copied from the
    temporary folder to the target one after the other. That last step is short, but if
    the process is killed during it the target folder holds only some of the files: run
    the conversion again with `replace=True`.

    Args:
        data_path: The folder that holds the release folders: `./data`, or
            `"s3://my-bucket/data"`. Pass an S3 location as a string. S3 credentials and
            region come from the usual AWS settings.
        release: The name of the release folder inside `data_path`, the one that holds
            `load_curve_hourly/` and the other file types. It can have any name: a bsf
            release such as "res_2024_amy2018_2", or "res_2024_amy2018_2_sb".
        to: The layout to write: "bulk", "per_building" (one file per building), or "both"
            (whichever of the two a file type, state and upgrade doesn't have yet).
        metadata: Where each building's PUMA is read from, when it is not the release's
            own metadata folder. A path inside `data_path`, such as
            "res_2024_amy2018_2/metadata" (the full path, starting with `data_path`, is
            taken too): a metadata folder in the layout bsf downloads, or one Parquet file
            with a `bldg_id` column and a PUMA column (`in.puma`). Only used when writing
            the bulk layout.
        file_types: The load curve types to convert. Defaults to every type found.
        states: The states to convert, such as ["NY", "RI"]. Defaults to every state found.
        upgrades: The upgrades to convert, such as ["0", "1"]. Defaults to every upgrade found.
        bldg_ids: Only write these buildings. Only with `to="per_building"`.
        bsf_version: The bsf version that downloaded the per-building files, written to the
            `bsf_version` column. The files themselves don't record it, so the column is
            left empty unless this is given. Only applies to the bulk layout, so it can't
            be given with `to="per_building"`.
        rows_per_row_group: The most rows a row group may hold. Only used when writing the bulk layout.
        rows_per_file: The most rows a file may hold. Only used when writing the bulk layout.
        replace: When writing the bulk layout, delete what a target folder already holds
            and write the converted data in its place. When writing per-building files,
            overwrite the files of the buildings being converted. Without this, the
            conversion stops before writing anything if it finds such data.
        max_workers: How many files to work on at the same time. Defaults to 4. Each worker
            holds one row group in memory, and needs about 1.5 GB at the default sizes.
        on_progress: Called as the work advances with the target folder, the steps done and
            the total (buildings when writing bulk, row groups when writing per-building).

    Returns:
        What was written for each file type, state and upgrade, the requested building
        IDs that were found nowhere, and with `to="both"` the folders that were already
        stored in both layouts: those with the same buildings in both, and those that had
        to be completed.

    Raises:
        TargetNotEmptyError: If a bulk target folder already holds data and `replace` is False.
        BuildingsExistError: If buildings to convert already have a per-building file and
            `replace` is False.
        ConversionError: If there is nothing to convert, a state has no metadata or a
            building is not in it, the files of a folder don't have the same columns, or
            a request to S3 fails.
        ValueError: If an argument is not valid.
    """
    if to not in get_args(ConvertTo):
        msg = f"to must be one of {get_args(ConvertTo)}, not {to!r}"
        raise ValueError(msg)
    if to == "per_building" and bsf_version is not None:
        msg = "bsf_version only applies when converting to the bulk layout"
        raise ValueError(msg)
    if to != "per_building" and bldg_ids is not None:
        msg = 'bldg_ids only applies with to="per_building"'
        raise ValueError(msg)
    selected_types = _parse_file_types(file_types)
    release_dir = _release_location(data_path, release)
    store = _open_store(release_dir)
    if isinstance(store, _LocalStore) and not store.exists():
        msg = f"There is no release named {release} in {data_path}: {release_dir} is not a folder"
        raise ValueError(msg)
    metadata_path = _metadata_path(data_path, release, metadata)
    wanted = None if bldg_ids is None else frozenset(bldg_ids)

    folders, in_both = _find_folders(
        store,
        to,
        selected_types,
        None if states is None else {state.upper() for state in states},
        None if upgrades is None else {int(upgrade) for upgrade in upgrades},
    )
    if not folders and not in_both:
        msg = f"No {_SOURCE_NAMES[to]}load curves to convert were found in {release_dir}"
        raise ConversionError(msg)
    # A folder stored in both layouts is checked before anything is written, like everything else.
    same: list[Location] = []
    to_complete: list[tuple[_Folder, LayoutDifference]] = []
    for pair, per_building_names in in_both:
        difference = _compare_layouts(store, pair, per_building_names)
        if difference is None:
            same.append(store.location(pair.target))
        else:
            logger.info("The two layouts don't hold the same buildings, so both are completed: %s", difference)
            to_complete.append((pair, difference))
    bulk_again = [(pair, difference) for pair, difference in to_complete if difference.only_in_per_building]

    pumas: _MetadataPumas | None = None
    bulk_states = {folder.state for folder in folders if folder.layout == "bulk"} | {
        pair.state for pair, _ in bulk_again
    }
    if bulk_states:
        pumas = _MetadataPumas(_open_store(data_path), metadata_path)
        # Read now, so a state without metadata stops the conversion before anything is written.
        for state in sorted(bulk_states):
            pumas.of_state(state)
        for pair, difference in bulk_again:
            unknown = sorted(difference.buildings - pumas.of_state(pair.state).keys())
            if unknown:
                raise _not_in_metadata(store.location(pair.target), pair.state, pumas, unknown)
    if not replace:
        _stop_if_targets_hold_data(store, folders, wanted)

    converted: list[ConvertedFolder] = []
    found: set[int] = set()

    def convert(folder: _Folder, only: frozenset[int] | None, versions: dict[int, str] | None = None) -> None:
        scratch = f".bsf-convert-{uuid.uuid4().hex[:12]}"
        new = f"{scratch}/new"
        try:
            if folder.layout == "bulk":
                assert pumas is not None  # noqa: S101
                written = _write_as_bulk(
                    store,
                    folder,
                    new,
                    pumas,
                    bsf_version,
                    versions,
                    rows_per_row_group,
                    rows_per_file,
                    max_workers,
                    on_progress,
                )
            else:
                written = _write_as_per_building(store, folder, new, only, max_workers, on_progress)
            found.update(written.bldg_ids)
            if not written.bldg_ids:
                return
            if folder.layout == "bulk":
                store.place_folder(new, folder.target)
            else:
                store.place_files(new, folder.target)
        finally:
            _discard(store, scratch)
        result = ConvertedFolder(
            file_type=folder.file_type,
            state=folder.state,
            upgrade=folder.upgrade,
            layout=folder.layout,
            source=store.location(folder.source),
            target=store.location(folder.target),
            buildings=len(written.bldg_ids),
            files=written.files,
            rows=written.rows,
        )
        logger.info(
            "Wrote %s: %d buildings in %d files (%d rows)", result.target, result.buildings, result.files, result.rows
        )
        converted.append(result)

    for folder in folders:
        convert(folder, wanted)
    for pair, difference in to_complete:
        # First the per-building files that are missing. After that the per-building folder
        # holds every building, so the bulk folder can be written again from it alone.
        if difference.only_in_bulk:
            convert(pair, difference.only_in_bulk)
        if difference.only_in_per_building:
            names = tuple(_per_building_name(bldg_id, pair.upgrade) for bldg_id in sorted(difference.buildings))
            from_files = _Folder(pair.file_type, pair.state, pair.upgrade, pair.target, pair.source, names, "bulk")
            convert(from_files, None, _bsf_versions_in_bulk(store, pair))

    not_found = frozenset() if wanted is None else wanted - found
    if not_found:
        logger.warning("%d requested building(s) were not found in the converted folders", len(not_found))
    return Conversion(
        folders=converted,
        bldg_ids_not_found=not_found,
        already_in_both=same,
        differences=[difference for _, difference in to_complete],
    )


# --- Where the files are: on disk or in S3 ---
#
# The conversion names every file by its path inside the release folder, with "/" between
# the parts ("load_curve_hourly/state=NY/upgrade=00/100-0.parquet"). A store turns such a
# path into a file on disk or an object in S3, and knows how to put finished files in place.


class _LocalStore:
    """A release folder on disk."""

    io_threads = 16

    def __init__(self, root: Path) -> None:
        self._root = root

    @property
    def name(self) -> str:
        return self._root.resolve().name

    def exists(self) -> bool:
        return self._root.is_dir()

    def location(self, path: str) -> Location:
        return self._root / path if path else self._root

    def _path(self, path: str) -> Path:
        return self._root / path if path else self._root

    def subfolders(self, path: str) -> list[str]:
        folder = self._path(path)
        return sorted(child.name for child in folder.iterdir() if child.is_dir()) if folder.is_dir() else []

    def files(self, path: str) -> list[str]:
        folder = self._path(path)
        return sorted(child.name for child in folder.iterdir() if child.is_file()) if folder.is_dir() else []

    def has_files(self, path: str) -> bool:
        folder = self._path(path)
        return folder.is_dir() and any(child.is_file() for child in folder.iterdir())

    def file_sizes(self, folder: str, names: Collection[str] | None = None) -> dict[str, int]:
        """The size in bytes of the files of a folder that exist: all of them, or the ones named."""
        target = self._path(folder)
        if names is None:
            return {name: (target / name).stat().st_size for name in self.files(folder)}
        sizes = {}
        for name in names:
            with contextlib.suppress(FileNotFoundError):
                sizes[name] = (target / name).stat().st_size
        return sizes

    def read_bytes(self, path: str) -> bytes:
        return self._path(path).read_bytes()

    def read_range(self, path: str, start: int, length: int) -> bytes:
        with self._path(path).open("rb") as source:
            source.seek(start)
            return source.read(length)

    def read_metadata(self, path: str) -> Any:
        return pq.read_metadata(self._path(path))

    def open_parquet(self, path: str) -> Any:
        return pq.ParquetFile(self._path(path))

    def open_writer(self, path: str, schema: Any) -> Any:
        target = self._path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        return pq.ParquetWriter(target, schema, **_BULK_PARQUET_OPTIONS)

    def write_files(self, folder: str, files: Sequence[tuple[str, bytes]]) -> None:
        target = self._path(folder)
        target.mkdir(parents=True, exist_ok=True)
        for name, data in files:
            (target / name).write_bytes(data)

    def temporary_name(self, path: str) -> str:
        """A file is written under this name and renamed when complete, so a crash leaves no half-written file."""
        folder, _, name = path.rpartition("/")
        return _join(folder, f".{name}.tmp")

    def finish_file(self, temporary: str, path: str) -> None:
        os.replace(self._path(temporary), self._path(path))

    def delete_file(self, path: str) -> None:
        self._path(path).unlink(missing_ok=True)

    def place_folder(self, new: str, target: str) -> None:
        """Make the finished folder the target, in one rename. What the target held is moved aside first."""
        new_dir, target_dir = self._path(new), self._path(target)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        replaced = new_dir.parent / "replaced"
        had_data = target_dir.exists()
        if had_data:
            os.rename(target_dir, replaced)
        try:
            os.rename(new_dir, target_dir)
        except BaseException:
            if had_data:
                os.rename(replaced, target_dir)
            raise

    def place_files(self, new: str, target: str) -> None:
        """Add the finished files to the target folder. A file of the same name is overwritten."""
        target_dir = self._path(target)
        target_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(self._path(new).iterdir()):
            os.replace(path, target_dir / path.name)

    def remove_folder(self, path: str) -> None:
        shutil.rmtree(self._path(path), ignore_errors=True)


class _S3Store:
    """A release folder in S3: `s3://bucket/some/prefix`.

    Parquet data goes through pyarrow's S3 filesystem. Listing, copying and deleting go
    through botocore, because pyarrow's own delete leaves an empty "folder" object behind.
    Credentials and region come from the usual AWS settings for both.
    """

    io_threads = 64

    def __init__(self, url: str) -> None:
        bucket, _, prefix = url.removeprefix("s3://").partition("/")
        if not bucket:
            msg = f"{url} has no bucket name"
            raise ValueError(msg)
        self._bucket = bucket
        self._prefix = prefix.strip("/")
        try:
            # Looks up the region the bucket is in.
            self._filesystem: Any = pyarrow.fs.FileSystem.from_uri(f"s3://{bucket}")[0]
        except OSError as error:
            msg = f"Could not reach the S3 bucket {bucket}: {error}"
            raise ConversionError(msg) from error
        with _s3_errors():
            self._client: Any = botocore.session.get_session().create_client(
                "s3",
                region_name=self._filesystem.region or None,
                config=botocore.config.Config(max_pool_connections=self.io_threads),
            )

    @property
    def name(self) -> str:
        return (self._prefix or self._bucket).rsplit("/", 1)[-1]

    def location(self, path: str) -> Location:
        return f"s3://{self._bucket}/{self._key(path)}"

    def _key(self, path: str) -> str:
        return _join(self._prefix, path)

    def _arrow_path(self, path: str) -> str:
        return f"{self._bucket}/{self._key(path)}"

    def _list(self, path: str, recursive: bool = False) -> tuple[list[str], dict[str, int]]:
        """The folders under a path, and its files with their size in bytes, as names relative to it."""
        key = self._key(path)
        prefix = f"{key}/" if key else ""
        request = {"Bucket": self._bucket, "Prefix": prefix} | ({} if recursive else {"Delimiter": "/"})
        folders: list[str] = []
        files: dict[str, int] = {}
        with _s3_errors():
            for page in self._client.get_paginator("list_objects_v2").paginate(**request):
                folders += [found["Prefix"][len(prefix) :].rstrip("/") for found in page.get("CommonPrefixes", [])]
                # A key that ends in "/" is an empty "folder" object some tools create, not a file.
                files |= {
                    found["Key"][len(prefix) :]: found["Size"]
                    for found in page.get("Contents", [])
                    if not found["Key"].endswith("/")
                }
        return sorted(folders), dict(sorted(files.items()))

    def subfolders(self, path: str) -> list[str]:
        return self._list(path)[0]

    def files(self, path: str) -> list[str]:
        return list(self._list(path)[1])

    def has_files(self, path: str) -> bool:
        """In S3 a folder only shows up in a listing because it holds files, so one that was listed has them."""
        return True

    def file_sizes(self, folder: str, names: Collection[str] | None = None) -> dict[str, int]:
        """The size in bytes of the files of a folder that exist: all of them, or the ones named."""
        if names is None or len(names) > _S3_MOST_FILES_TO_ASK_FOR_ONE_BY_ONE:
            # Listing returns 1,000 files per request, which is cheaper than one request per file.
            listed = self._list(folder)[1]
            return listed if names is None else {name: listed[name] for name in names if name in listed}

        def size(name: str) -> int | None:
            try:
                found = self._client.head_object(Bucket=self._bucket, Key=self._key(_join(folder, name)))
            except botocore.exceptions.ClientError as error:
                if error.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                    return None
                raise
            return int(found["ContentLength"])

        if not names:
            return {}
        ordered = list(names)
        # Each thread opens a connection, which takes about as long as 10 of these requests,
        # so a short list is quicker with few threads.
        threads = min(len(ordered), self.io_threads, max(16, len(ordered) // 20))
        with _s3_errors(), ThreadPoolExecutor(threads) as executor:
            sizes = list(executor.map(size, ordered))
        return {name: found for name, found in zip(ordered, sizes, strict=True) if found is not None}

    def read_bytes(self, path: str) -> bytes:
        with self._filesystem.open_input_file(self._arrow_path(path)) as source:
            return cast(bytes, source.read())

    def read_range(self, path: str, start: int, length: int) -> bytes:
        """Read part of a file, in one request."""
        with _s3_errors():
            found = self._client.get_object(
                Bucket=self._bucket, Key=self._key(path), Range=f"bytes={start}-{start + length - 1}"
            )
            return cast(bytes, found["Body"].read())

    def read_metadata(self, path: str) -> Any:
        return pq.read_metadata(self._arrow_path(path), filesystem=self._filesystem)

    def open_parquet(self, path: str) -> Any:
        # pre_buffer fetches a row group's columns in a few large requests, not one per column.
        return pq.ParquetFile(self._arrow_path(path), filesystem=self._filesystem, pre_buffer=True)

    def open_writer(self, path: str, schema: Any) -> Any:
        return pq.ParquetWriter(self._arrow_path(path), schema, filesystem=self._filesystem, **_BULK_PARQUET_OPTIONS)

    def write_files(self, folder: str, files: Sequence[tuple[str, bytes]]) -> None:
        """Upload small files, each in one request, many at a time."""

        def put(file: tuple[str, bytes]) -> None:
            self._client.put_object(Bucket=self._bucket, Key=self._key(_join(folder, file[0])), Body=file[1])

        if files:
            with _s3_errors(), ThreadPoolExecutor(min(len(files), self.io_threads)) as executor:
                list(executor.map(put, files))

    def temporary_name(self, path: str) -> str:
        """An S3 object only appears when its upload completes, so it needs no temporary name."""
        return path

    def finish_file(self, temporary: str, path: str) -> None:
        pass

    def delete_file(self, path: str) -> None:
        with _s3_errors():
            self._client.delete_object(Bucket=self._bucket, Key=self._key(path))

    def place_folder(self, new: str, target: str) -> None:
        """Make the finished files the target folder's content.

        S3 has no rename, so this is not one step. What the target held is deleted first,
        then the new files are copied in: if this is cut short, the folder is incomplete
        but never a mix of old and new files.
        """
        sizes = self._sizes_s3_can_copy(new)
        self.remove_folder(target)
        self._copy(new, target, sizes)

    def place_files(self, new: str, target: str) -> None:
        """Copy the finished files into the target folder, inside S3. A file of the same name is overwritten."""
        self._copy(new, target, self._sizes_s3_can_copy(new))

    def _sizes_s3_can_copy(self, folder: str) -> dict[str, int]:
        """The files of a folder. Raises if S3 can't copy one of them in a single request."""
        sizes = self._list(folder)[1]
        too_large = [name for name, size in sizes.items() if size > _S3_COPY_LIMIT]
        if too_large:
            msg = (
                f"{len(too_large)} converted file(s), such as {too_large[0]}, are larger than 5 GB, the most S3 "
                "copies in one step. Nothing was changed. Convert with a smaller rows_per_file (--rows_per_file)."
            )
            raise ConversionError(msg)
        return sizes

    def _copy(self, new: str, target: str, names: Collection[str]) -> None:
        def copy(name: str) -> None:
            self._client.copy_object(
                Bucket=self._bucket,
                Key=self._key(_join(target, name)),
                CopySource={"Bucket": self._bucket, "Key": self._key(_join(new, name))},
            )

        if names:
            with _s3_errors(), ThreadPoolExecutor(min(len(names), self.io_threads)) as executor:
                list(executor.map(copy, names))

    def remove_folder(self, path: str) -> None:
        names = list(self._list(path, recursive=True)[1])
        with _s3_errors():
            for start in range(0, len(names), _S3_DELETE_BATCH):
                keys = [{"Key": self._key(_join(path, name))} for name in names[start : start + _S3_DELETE_BATCH]]
                response = self._client.delete_objects(Bucket=self._bucket, Delete={"Objects": keys, "Quiet": True})
                if response.get("Errors"):
                    msg = f"Could not delete {len(response['Errors'])} object(s) under {self.location(path)}"
                    raise ConversionError(msg)


_Store = _LocalStore | _S3Store

_BULK_PARQUET_OPTIONS: dict[str, Any] = {"compression": "zstd", "compression_level": 3}
_S3_DELETE_BATCH = 1000  # the most keys S3 deletes in one request
_S3_COPY_LIMIT = 5 * 1024**3  # the largest object S3 copies in one request
_S3_MOST_FILES_TO_ASK_FOR_ONE_BY_ONE = 2000  # above this, list the folder to learn which files exist


def _open_store(location: Location) -> _Store:
    text = str(location)
    if text.startswith("s3://"):
        return _S3Store(text)
    if text.startswith("s3:/"):
        msg = f"Pass an S3 location as a string starting with s3://, not as a Path: got {text}"
        raise ValueError(msg)
    return _LocalStore(Path(location))


@contextlib.contextmanager
def _s3_errors() -> Iterator[None]:
    """Turn botocore's errors (no credentials, no such bucket, access denied) into a ConversionError."""
    try:
        yield
    except (botocore.exceptions.BotoCoreError, botocore.exceptions.ClientError) as error:
        msg = f"A request to S3 failed: {error}"
        raise ConversionError(msg) from error


def _discard(store: _Store, scratch: str) -> None:
    """Delete the temporary folder. Failing to must not hide the error that got us here."""
    try:
        store.remove_folder(scratch)
    except Exception:
        logger.warning("Could not delete the temporary folder %s", store.location(scratch), exc_info=True)


def _join(*parts: str) -> str:
    return "/".join(part for part in parts if part)


# --- Writing the bulk layout ---


class _SameSchema:
    """Checks that every row group written by one call has the same columns and types."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._schema: Any = None

    def check(self, schema: Any, filename: str) -> None:
        with self._lock:
            if self._schema is None:
                self._schema = schema
                return
            expected = self._schema
        if not schema.equals(expected, check_metadata=False):
            msg = f"The buildings of {filename} don't have the same columns as the others. {_schema_difference(expected, schema)}"
            raise ConversionError(msg)


def _write_bulk_files(
    store: _Store,
    folder: str,
    plans: Sequence[BulkFilePlan],
    read_rows: ReadRows,
    bsf_version: str | None,
    max_workers: int | None,
    on_buildings_written: Callable[[int], None] | None,
) -> list[str]:
    schemas = _SameSchema()
    stop = threading.Event()

    def write(plan: BulkFilePlan) -> str:
        path = _join(folder, plan.filename)
        try:
            _write_bulk_file(store, path, plan, read_rows, bsf_version, schemas, stop, on_buildings_written)
        except BaseException:
            stop.set()
            raise
        return path

    return cast(list[str], _run_in_threads(write, plans, max_workers, stop))


def _write_bulk_file(
    store: _Store,
    path: str,
    plan: BulkFilePlan,
    read_rows: ReadRows,
    bsf_version: str | None,
    schemas: _SameSchema,
    stop: threading.Event,
    on_buildings_written: Callable[[int], None] | None,
) -> None:
    temporary = store.temporary_name(path)
    writer: Any = None
    complete = False
    try:
        for row_group in plan.row_groups:
            if stop.is_set():
                raise _StoppedError
            table = _row_group_frame(row_group, read_rows, bsf_version).to_arrow()
            schemas.check(table.schema, plan.filename)
            if writer is None:
                writer = store.open_writer(temporary, table.schema)
            # One call, one row group: without row_group_size pyarrow would split large tables.
            writer.write_table(table, row_group_size=table.num_rows)
            if on_buildings_written is not None:
                on_buildings_written(len(row_group))
        complete = True
    finally:
        if writer is not None:
            writer.close()
            if not complete:
                store.delete_file(temporary)
    if writer is not None:
        store.finish_file(temporary, path)


def _row_group_frame(row_group: Sequence[BulkBuilding], read_rows: ReadRows, bsf_version: str | None) -> pl.DataFrame:
    """Read one row group's buildings, add the two bulk columns and put the rows in order."""
    ids = [building.bldg_id for building in row_group]
    frame = read_rows(ids)
    for column in ("bldg_id", "timestamp"):
        if column not in frame.columns:
            msg = f"The load curve rows have no '{column}' column"
            raise ConversionError(msg)
    returned = set(frame["bldg_id"].unique().to_list())
    if returned != set(ids):
        missing, extra = sorted(set(ids) - returned), sorted(returned - set(ids))
        msg = f"Asked for the rows of {len(ids)} buildings and got other buildings back (missing: {missing[:10]}, not asked for: {extra[:10]})"
        raise ConversionError(msg)

    id_type = frame.schema["bldg_id"]
    old = pl.Series(ids, dtype=id_type)
    pumas = pl.Series([building.puma for building in row_group], dtype=pl.String)
    order = pl.Series(range(len(ids)), dtype=pl.UInt32)
    version = (
        pl.col(BSF_VERSION_COLUMN).cast(pl.String)
        if BSF_VERSION_COLUMN in frame.columns
        else pl.lit(bsf_version, dtype=pl.String)
    )
    kept = [column for column in frame.columns if column not in (PUMA_COLUMN, BSF_VERSION_COLUMN)]
    frame = frame.select(
        *kept,
        pl.col("bldg_id").replace_strict(old, pumas, return_dtype=pl.String).alias(PUMA_COLUMN),
        version.alias(BSF_VERSION_COLUMN),
        pl.col("bldg_id").replace_strict(old, order, return_dtype=pl.UInt32).alias(_ORDER_COLUMN),
    )
    if not _is_in_order(frame):
        frame = frame.sort(_ORDER_COLUMN, "timestamp")
    return frame.drop(_ORDER_COLUMN)


def _is_in_order(frame: pl.DataFrame) -> bool:
    """Whether the rows are already sorted by building, then timestamp. Sorting copies every column, so skip it if so."""
    step = pl.col(_ORDER_COLUMN).cast(pl.Int64).diff()
    in_order = (step > 0) | ((step == 0) & (pl.col("timestamp").diff() >= pl.duration(seconds=0)))
    return bool(frame.select(in_order.fill_null(True).all()).item())


# --- Converting a folder ---


@dataclass(frozen=True)
class _Folder:
    """One file type, state and upgrade to convert. Paths are inside the release folder."""

    file_type: LoadCurveFileType
    state: str
    upgrade: str
    source: str
    target: str
    source_files: tuple[str, ...]
    layout: Layout
    """The layout to write."""


@dataclass(frozen=True)
class _Written:
    bldg_ids: frozenset[int]
    files: int
    rows: int


@dataclass(frozen=True)
class _SourceFile:
    path: str
    bldg_id: int
    rows: int
    schema: Any


def _find_folders(
    store: _Store,
    to: ConvertTo,
    file_types: Sequence[LoadCurveFileType],
    states: set[str] | None,
    upgrades: set[int] | None,
) -> tuple[list[_Folder], list[tuple[_Folder, tuple[str, ...]]]]:
    """The folders to convert, and with `to="both"` the ones that are already stored in both layouts.

    One that is stored in both is returned as the folder a conversion from bulk to per-building
    files would have, with the names of its per-building files.
    """
    folders: list[_Folder] = []
    in_both: list[tuple[_Folder, tuple[str, ...]]] = []
    sources: tuple[Layout, ...] = ("per_building", "bulk") if to == "both" else (_OTHER_LAYOUT[to],)
    for file_type in file_types:
        roots: dict[Layout, str] = {"per_building": file_type, "bulk": f"{file_type}{BULK_FOLDER_SUFFIX}"}
        stored = {source: _partitions(store, roots[source], states, upgrades) for source in sources}
        for partition in sorted({partition for found in stored.values() for partition in found}):
            holding = [source for source in sources if partition in stored[source]]
            source: Layout = "bulk" if len(holding) == len(_OTHER_LAYOUT) else holding[0]
            target = _OTHER_LAYOUT[source]
            folder = _Folder(
                file_type,
                partition[0].removeprefix("state="),
                partition[1].removeprefix("upgrade="),
                _join(roots[source], *partition),
                _join(roots[target], *partition),
                stored[source][partition],
                target,
            )
            if len(holding) == len(_OTHER_LAYOUT):
                in_both.append((folder, stored["per_building"][partition]))
            else:
                folders.append(folder)
    return folders, in_both


def _partitions(
    store: _Store, root: str, states: set[str] | None, upgrades: set[int] | None
) -> dict[tuple[str, str], tuple[str, ...]]:
    """The Parquet files of each state and upgrade under a file type's folder, by (state folder, upgrade folder).

    A state and upgrade folder with no Parquet files is left out.
    """
    found: dict[tuple[str, str], tuple[str, ...]] = {}
    for state_folder in store.subfolders(root):
        state = state_folder.removeprefix("state=")
        if not state_folder.startswith("state=") or (states is not None and state.upper() not in states):
            continue
        for upgrade_folder in store.subfolders(_join(root, state_folder)):
            upgrade = upgrade_folder.removeprefix("upgrade=")
            if not upgrade_folder.startswith("upgrade=") or not upgrade.isdigit():
                continue
            if upgrades is not None and int(upgrade) not in upgrades:
                continue
            names = tuple(
                name
                for name in store.files(_join(root, state_folder, upgrade_folder))
                if name.endswith(".parquet") and not name.startswith(".")
            )
            if names:
                found[state_folder, upgrade_folder] = names
    return found


def _stop_if_targets_hold_data(store: _Store, folders: Sequence[_Folder], wanted: frozenset[int] | None) -> None:
    """Raise if the conversion would overwrite data. Called before anything is written."""
    names_in = {folder.target: set(store.files(folder.target)) for folder in folders}
    occupied = [folder for folder in folders if names_in[folder.target]]
    bulk_targets = [folder for folder in occupied if folder.layout == "bulk"]
    if bulk_targets:
        raise TargetNotEmptyError([store.location(folder.target) for folder in bulk_targets])
    # Per-building files are added next to the ones already there, so only the buildings
    # that would be written matter.
    existing: dict[Location, list[int]] = {}
    for folder in occupied:
        to_write = _bldg_ids_in_bulk(store, folder)
        if wanted is not None:
            to_write &= wanted
        clashes = sorted(
            bldg_id for bldg_id in to_write if _per_building_name(bldg_id, folder.upgrade) in names_in[folder.target]
        )
        if clashes:
            existing[store.location(folder.target)] = clashes
    if existing:
        raise BuildingsExistError(existing)


def _compare_layouts(store: _Store, pair: _Folder, per_building_names: Collection[str]) -> LayoutDifference | None:
    """Check that a folder stored in both layouts holds the same buildings in both. None if it does.

    `pair` is the folder a conversion from bulk to per-building files would have. A building
    has a per-building file if the folder holds a file with the name bsf gives it, which is
    how a reader finds it. The rows are not compared.
    """
    in_bulk = _bldg_ids_in_bulk(store, pair)
    in_files = _bldg_ids_with_a_file(per_building_names, pair.upgrade)
    if in_bulk == in_files:
        return None
    return LayoutDifference(
        file_type=pair.file_type,
        state=pair.state,
        upgrade=pair.upgrade,
        per_building=store.location(pair.target),
        bulk=store.location(pair.source),
        in_both=frozenset(in_files & in_bulk),
        only_in_per_building=frozenset(in_files - in_bulk),
        only_in_bulk=frozenset(in_bulk - in_files),
    )


def _bldg_ids_with_a_file(names: Iterable[str], upgrade: str) -> set[int]:
    """The buildings that have a per-building file of an upgrade, among the file names of a folder.

    A building has one if a file has the name bsf gives it, which is how a reader finds it.
    """
    return {
        int(name[1])
        for name in map(_PER_BUILDING_NAME.fullmatch, names)
        if name is not None and int(name[2]) == int(upgrade)
    }


def _bldg_ids_in_bulk(store: _Store, folder: _Folder) -> set[int]:
    """The buildings a bulk folder holds, read from its `bldg_id` column alone."""
    paths = [_join(folder.source, name) for name in folder.source_files]
    with ThreadPoolExecutor(store.io_threads) as executor:
        return {bldg_id for ids in executor.map(lambda path: _bldg_ids_in_file(store, path), paths) for bldg_id in ids}


def _bsf_versions_in_bulk(store: _Store, folder: _Folder) -> dict[int, str]:
    """The bsf version a bulk folder records for each building. Buildings it records none for are left out."""

    def versions_in(path: str) -> dict[int, str]:
        parquet_file = store.open_parquet(path)
        try:
            if BSF_VERSION_COLUMN not in parquet_file.schema_arrow.names:
                return {}
            table = parquet_file.read(columns=["bldg_id", BSF_VERSION_COLUMN])
        finally:
            parquet_file.close()
        recorded = cast(pl.DataFrame, pl.from_arrow(table)).unique().drop_nulls(BSF_VERSION_COLUMN)
        return dict(zip(recorded["bldg_id"].to_list(), recorded[BSF_VERSION_COLUMN].to_list(), strict=True))

    paths = [_join(folder.source, name) for name in folder.source_files]
    with ThreadPoolExecutor(store.io_threads) as executor:
        return {bldg_id: version for found in executor.map(versions_in, paths) for bldg_id, version in found.items()}


def _bldg_ids_in_file(store: _Store, path: str) -> list[int]:
    parquet_file = store.open_parquet(path)
    try:
        return cast(list[int], parquet_file.read(columns=["bldg_id"]).column("bldg_id").unique().to_pylist())
    finally:
        parquet_file.close()


def _write_as_bulk(
    store: _Store,
    folder: _Folder,
    new: str,
    metadata: "_MetadataPumas",
    bsf_version: str | None,
    versions: dict[int, str] | None,
    rows_per_row_group: int,
    rows_per_file: int,
    max_workers: int | None,
    on_progress: ProgressCallback | None,
) -> _Written:
    paths = [_join(folder.source, name) for name in folder.source_files]
    with ThreadPoolExecutor(store.io_threads) as executor:
        sources = list(executor.map(lambda path: _read_footer(store, path), paths))

    path_of: dict[int, str] = {}
    for source in sources:
        if source.bldg_id in path_of:
            msg = (
                f"Building {source.bldg_id} is in two files: "
                f"{store.location(path_of[source.bldg_id])} and {store.location(source.path)}"
            )
            raise ConversionError(msg)
        path_of[source.bldg_id] = source.path
        if not source.schema.equals(sources[0].schema, check_metadata=False):
            first, other = sources[0].path.rsplit("/", 1)[-1], source.path.rsplit("/", 1)[-1]
            msg = (
                f"{other} doesn't have the same columns as {first}, in {store.location(folder.source)}. "
                f"{_schema_difference(sources[0].schema, source.schema)} "
                "Files with different columns can't share a bulk folder; download these buildings again."
            )
            raise ConversionError(msg)

    pumas = metadata.of_state(folder.state)
    unknown = sorted(path_of.keys() - pumas.keys())
    if unknown:
        raise _not_in_metadata(store.location(folder.source), folder.state, metadata, unknown)

    plans = plan_bulk_files(
        [BulkBuilding(bldg_id, pumas[bldg_id]) for bldg_id in path_of],
        max(source.rows for source in sources),
        rows_per_row_group,
        rows_per_file,
    )
    progress = _Progress(store.location(folder.target), len(path_of), on_progress)
    # One pool for every worker: a per-building file is small, so it is fetched whole, many at a time.
    with ThreadPoolExecutor(store.io_threads, thread_name_prefix="buildstock-fetch-read") as readers:

        def read_rows(ids: Sequence[int]) -> pl.DataFrame:
            tables = list(readers.map(lambda bldg_id: _read_whole_file(store, path_of[bldg_id]), ids))
            frame = cast(pl.DataFrame, pl.from_arrow(pa.concat_tables(tables), rechunk=False))
            if versions:
                # The writer keeps a bsf_version the rows already have. The others get `bsf_version`.
                recorded = [versions.get(bldg_id, bsf_version) for bldg_id in ids]
                version = pl.col("bldg_id").replace_strict(
                    pl.Series(ids, dtype=frame.schema["bldg_id"]), pl.Series(recorded, dtype=pl.String)
                )
                frame = frame.with_columns(version.alias(BSF_VERSION_COLUMN))
            return frame

        written = _write_bulk_files(store, new, plans, read_rows, bsf_version, max_workers, progress.advance)
    return _Written(frozenset(path_of), len(written), sum(source.rows for source in sources))


def _not_in_metadata(
    source: Location, state: str, metadata: "_MetadataPumas", unknown: Sequence[int]
) -> ConversionError:
    return ConversionError(
        f"{len(unknown)} building(s) in {source} are not in the metadata for {state} in {metadata.location}, "
        f"so their PUMA is unknown: {list(unknown[:10])}{' ...' if len(unknown) > 10 else ''}. "
        "If other metadata lists them, pass where it is as metadata= (--metadata)."
    )


def _read_whole_file(store: _Store, path: str) -> Any:
    return pq.ParquetFile(pa.BufferReader(store.read_bytes(path))).read()


def _read_footer(store: _Store, path: str) -> _SourceFile:
    """Read a per-building file's building ID, row count and columns from its footer, without reading its data."""
    metadata = store.read_metadata(path)
    names: list[str] = metadata.schema.names
    if "bldg_id" not in names:
        msg = f"{store.location(path)} has no 'bldg_id' column"
        raise ConversionError(msg)
    if metadata.num_rows == 0:
        msg = f"{store.location(path)} has no rows"
        raise ConversionError(msg)
    index = names.index("bldg_id")
    ids: set[int] = set()
    for row_group in range(metadata.num_row_groups):
        statistics = metadata.row_group(row_group).column(index).statistics
        if statistics is None or not statistics.has_min_max:
            ids = set(_bldg_ids_in_file(store, path))
            break
        ids.update((statistics.min, statistics.max))
    if len(ids) != 1:
        msg = f"{store.location(path)} holds {len(ids)} buildings; a per-building file must hold exactly one"
        raise ConversionError(msg)
    return _SourceFile(path, int(ids.pop()), int(metadata.num_rows), metadata.schema.to_arrow_schema())


def _write_as_per_building(
    store: _Store,
    folder: _Folder,
    new: str,
    wanted: frozenset[int] | None,
    max_workers: int | None,
    on_progress: ProgressCallback | None,
) -> _Written:
    paths = [_join(folder.source, name) for name in folder.source_files]
    with ThreadPoolExecutor(store.io_threads) as executor:
        row_groups = list(executor.map(lambda path: int(store.read_metadata(path).num_row_groups), paths))
    progress = _Progress(store.location(folder.target), sum(row_groups), on_progress)
    lock = threading.Lock()
    written: set[int] = set()
    stop = threading.Event()

    def split(path: str) -> int:
        rows = 0
        bulk_file = store.open_parquet(path)
        try:
            for index in range(bulk_file.num_row_groups):
                if stop.is_set():
                    raise _StoppedError  # noqa: TRY301
                rows += _split_row_group(store, bulk_file, index, path, new, folder.upgrade, wanted, written, lock)
                progress.advance(1)
        except BaseException:
            stop.set()
            raise
        finally:
            bulk_file.close()
        return rows

    rows = sum(_run_in_threads(split, paths, max_workers, stop))
    return _Written(frozenset(written), len(written), rows)


def _split_row_group(
    store: _Store,
    bulk_file: Any,
    index: int,
    path: str,
    new: str,
    upgrade: str,
    wanted: frozenset[int] | None,
    written: set[int],
    lock: threading.Lock,
) -> int:
    """Write one file per building for one row group of a bulk file. Returns the number of rows written."""
    if wanted is not None:
        # Reading one column is cheap. Skip the row group if it has none of the wanted buildings.
        ids_here = set(bulk_file.read_row_group(index, columns=["bldg_id"]).column("bldg_id").unique().to_pylist())
        if not ids_here & wanted:
            return 0
    frame = cast(pl.DataFrame, pl.from_arrow(bulk_file.read_row_group(index)))
    if wanted is not None:
        frame = frame.filter(pl.col("bldg_id").is_in(sorted(wanted)))
    frame = frame.select([column for column in frame.columns if column not in (PUMA_COLUMN, BSF_VERSION_COLUMN)])
    files: list[tuple[str, bytes]] = []
    for building in frame.partition_by("bldg_id", maintain_order=True):
        bldg_id = int(building["bldg_id"][0])
        with lock:
            if bldg_id in written:
                msg = (
                    f"Building {bldg_id} is in more than one row group (found again in {store.location(path)}), "
                    "so this is not a bulk folder bsf wrote"
                )
                raise ConversionError(msg)
            written.add(bldg_id)
        # Written by Polars, like the per-building files bsf downloads.
        data = io.BytesIO()
        building.write_parquet(data)
        files.append((_per_building_name(bldg_id, upgrade), data.getvalue()))
    store.write_files(new, files)
    return frame.height


# --- Helpers ---


class _Progress:
    def __init__(self, folder: Location, total: int, callback: ProgressCallback | None) -> None:
        self._folder, self._total, self._callback = folder, total, callback
        self._done = 0
        self._lock = threading.Lock()

    def advance(self, steps: int) -> None:
        if self._callback is None:
            return
        with self._lock:
            self._done += steps
            self._callback(self._folder, self._done, self._total)


def _run_in_threads(
    work: Callable[[T], Any],
    items: Sequence[T],
    max_workers: int | None,
    stop: threading.Event,
) -> list[Any]:
    """Run `work` on each item in a few threads and return the results in order.

    If any fails, the others are told to stop at their next row group, and the error that
    caused the stop is raised.
    """
    workers = max(1, min(max_workers or DEFAULT_MAX_WORKERS, len(items) or 1))
    with ThreadPoolExecutor(workers, thread_name_prefix="buildstock-fetch-bulk") as executor:
        futures = [executor.submit(work, item) for item in items]
        try:
            wait(futures)
        except BaseException:
            # Reached on Ctrl-C. Don't start the files still waiting, and stop the ones running.
            stop.set()
            for future in futures:
                future.cancel()
            raise
    errors = [error for future in futures if (error := future.exception()) is not None]
    for error in errors:
        if not isinstance(error, _StoppedError):
            raise error
    if errors:
        raise errors[0]
    return [future.result() for future in futures]


def _per_building_name(bldg_id: int, upgrade: str) -> str:
    """The name bsf gives a downloaded load curve file: <building ID>-<upgrade>.parquet."""
    return f"{bldg_id}-{int(upgrade)}.parquet"


def _parse_file_types(file_types: Collection[str] | None) -> list[LoadCurveFileType]:
    if file_types is None:
        return list(LOAD_CURVE_FILE_TYPES)
    unknown = sorted(set(file_types) - set(LOAD_CURVE_FILE_TYPES))
    if unknown:
        msg = f"Only load curves have a bulk layout ({', '.join(LOAD_CURVE_FILE_TYPES)}), not: {', '.join(unknown)}"
        raise ValueError(msg)
    return [file_type for file_type in LOAD_CURVE_FILE_TYPES if file_type in file_types]


def _release_location(data_path: Location, release: str) -> Location:
    """Where the folder of a release is: the folder named `release` inside `data_path`."""
    if not release or release in (".", "..") or "/" in release or "\\" in release:
        msg = f"release must be the name of a folder in {data_path}, not {release!r}"
        raise ValueError(msg)
    text = str(data_path)
    if text.startswith("s3://"):
        inside = text.removeprefix("s3://").strip("/")
        if not inside:
            msg = f"{text} has no bucket name"
            raise ValueError(msg)
        return f"s3://{inside}/{release}"
    if text.startswith("s3:/"):
        # A Path made from an S3 location. `_open_store` says what to pass instead.
        return f"{text}/{release}"
    return Path(data_path) / release


def _metadata_path(data_path: Location, release: str, metadata: Location | None) -> str:
    """Where the PUMAs are read from, as a path inside the data folder with "/" between the parts."""
    if metadata is None:
        return _join(release, METADATA_FOLDER)
    text, base = str(metadata), str(data_path).rstrip("/\\")
    # The full path is taken too, if it is inside the data folder.
    if text.startswith((f"{base}/", f"{base}\\")):
        text = text[len(base) + 1 :]
    parts = [part for part in re.split(r"[/\\]", text) if part]
    if not parts or ".." in parts or text.startswith(("s3:", "/", "\\")) or Path(text).is_absolute():
        msg = f"metadata must be a path inside {data_path}, such as {release}/{METADATA_FOLDER}, not {str(metadata)!r}"
        raise ValueError(msg)
    return "/".join(parts)


class _MetadataPumas:
    """Each building's PUMA, read from metadata one state at a time and kept.

    The metadata is a folder in the layout bsf downloads (`state=XX/upgrade=NN/*.parquet`),
    or one Parquet file that lists the buildings of every state. A building's PUMA doesn't
    depend on the upgrade, so the files of every upgrade of a state are read.
    """

    def __init__(self, store: _Store, path: str) -> None:
        self._store, self._path = store, path
        self._one_file = path.endswith(".parquet")
        self._read: dict[str, dict[int, str | None]] = {}

    @property
    def location(self) -> Location:
        return self._store.location(self._path)

    def of_state(self, state: str) -> dict[int, str | None]:
        """The PUMA of every building the metadata lists for a state.

        Raises:
            ConversionError: If there is no metadata for the state, it has no PUMA column,
                or it gives a building more than one PUMA.
        """
        key = "" if self._one_file else state
        if key not in self._read:
            self._read[key] = self._pumas(state)
        return self._read[key]

    def _pumas(self, state: str) -> dict[int, str | None]:
        paths = [self._path] if self._one_file else self._files_of(state)
        if not paths:
            msg = (
                f"There is no metadata for {state} in {self.location}, so its buildings' PUMAs are unknown, "
                "and the bulk layout is sorted by PUMA. Download the metadata of this state to that folder, "
                "or pass where the metadata is as metadata= (--metadata)."
            )
            raise ConversionError(msg)
        try:
            with ThreadPoolExecutor(self._store.io_threads) as executor:
                frames = [frame for frame in executor.map(self._pumas_in_file, paths) if frame is not None]
        except FileNotFoundError as error:
            msg = f"The metadata file {self.location} was not found"
            raise ConversionError(msg) from error
        if not frames:
            msg = (
                f"The metadata in {self.location} has no file with a 'bldg_id' column and a PUMA column "
                f"({', '.join(PUMA_COLUMNS_IN_METADATA)}), so the buildings' PUMAs are unknown."
            )
            raise ConversionError(msg)
        pumas = pl.concat(frames).unique()
        if pumas["bldg_id"].n_unique() != pumas.height:
            msg = (
                f"The metadata in {self.location} gives some buildings more than one PUMA, so they cannot be "
                "sorted by PUMA. The bulk layout does not cover this release."
            )
            raise ConversionError(msg)
        return dict(zip(pumas["bldg_id"].to_list(), pumas["puma"].to_list(), strict=True))

    def _files_of(self, state: str) -> list[str]:
        folder = _join(self._path, f"state={state}")
        return [
            _join(folder, upgrade_folder, name)
            for upgrade_folder in self._store.subfolders(folder)
            if upgrade_folder.startswith("upgrade=")
            for name in self._store.files(_join(folder, upgrade_folder))
            if name.endswith(".parquet") and not name.startswith(".")
        ]

    def _pumas_in_file(self, path: str) -> pl.DataFrame | None:
        """The `bldg_id` and PUMA columns of one metadata file. None if it doesn't have both."""
        parquet_file = self._store.open_parquet(path)
        try:
            names = parquet_file.schema_arrow.names
            column = next((name for name in PUMA_COLUMNS_IN_METADATA if name in names), None)
            if column is None or "bldg_id" not in names:
                return None
            frame = cast(pl.DataFrame, pl.from_arrow(parquet_file.read(columns=["bldg_id", column])))
        finally:
            parquet_file.close()
        return frame.select(pl.col("bldg_id").cast(pl.Int64), pl.col(column).cast(pl.String).alias("puma"))


def _sort_key(building: BulkBuilding) -> tuple[bool, str, int]:
    return (building.puma is None, building.puma or "", building.bldg_id)


def _split_evenly(items: Sequence[T], most_per_part: int) -> list[Sequence[T]]:
    """Split into as few parts as hold at most `most_per_part` items each, with sizes that differ by at most one."""
    if not items:
        return []
    parts = -(-len(items) // most_per_part)
    size, larger = divmod(len(items), parts)
    result, start = [], 0
    for index in range(parts):
        end = start + size + (1 if index < larger else 0)
        result.append(items[start:end])
        start = end
    return result


def _schema_difference(expected: Any, actual: Any) -> str:
    expected_types = dict(zip(expected.names, expected.types, strict=True))
    actual_types = dict(zip(actual.names, actual.types, strict=True))
    missing = sorted(expected_types.keys() - actual_types.keys())
    added = sorted(actual_types.keys() - expected_types.keys())
    retyped = sorted(
        name for name in expected_types.keys() & actual_types.keys() if expected_types[name] != actual_types[name]
    )
    parts = []
    if missing:
        parts.append(f"Missing columns: {missing[:5]}.")
    if added:
        parts.append(f"Extra columns: {added[:5]}.")
    if retyped:
        parts.append(f"Columns of another type: {retyped[:5]}.")
    return " ".join(parts) or "The columns are in another order."
