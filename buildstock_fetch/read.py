import logging
import warnings
from collections.abc import Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from random import Random
from typing import Literal, cast

import polars as pl
from cloudpathlib import S3Path
from typing_extensions import final, override

from buildstock_fetch.bulk import (
    BULK_FOLDER_SUFFIX,
    LOAD_CURVE_FILE_TYPES,
    PUMA_COLUMN,
    Layout,
    Location,
    _bldg_ids_with_a_file,
    _join,
    _open_store,
    _per_building_name,
    _S3Store,
    _Store,
)
from buildstock_fetch.download_errors import ERROR_LOG_NAME, parse_error_log
from buildstock_fetch.explore import DownloadedData, DownloadedDataInfo, filter_downloads
from buildstock_fetch.layout_choice import (
    BULK_ONLY_COLUMNS,
    Connection,
    Estimate,
    FileLayout,
    LayoutChoice,
    RowGroup,
    building_filter,
    estimate_bulk,
    estimate_per_building,
    file_layout,
    measure_connection,
    per_building_is_much_faster,
    pumas_follow_building_list,
    release_building_list,
    row_group_stats,
    row_groups_to_read,
    split_by_puma,
)
from buildstock_fetch.releases import BuildstockRelease, BuildstockReleases
from buildstock_fetch.types import (
    FileType,
    ReleaseKey,
    UpgradeID,
    USStateCode,
    is_s3_path,
    is_valid_state_code,
    normalize_upgrade_id,
)

logger = logging.getLogger(__name__)

LayoutOption = Literal["auto", "bulk", "per_building"]
"""Which layout of load curves to read. "auto" reads the one estimated to be faster."""

_LAYOUT_NAMES: dict[Layout, str] = {"bulk": "the bulk layout", "per_building": "per-building files"}


class DataNotFoundError(Exception): ...


class PerBuildingFilesFasterWarning(UserWarning):
    """Only the bulk layout is stored, and per-building files would be much faster for the buildings asked for."""


@final
class MissingBuildingsWarning(UserWarning):
    """A read covers buildings that could not be downloaded, so their rows are not in the result."""


class InvalidUpgradeForRelease(ValueError):
    def __init__(self, release: BuildstockRelease, *upgrades: UpgradeID) -> None:
        self.release = release
        self.upgrades = upgrades
        super().__init__()

    @override
    def __str__(self) -> str:
        if len(self.upgrades) == 1:
            return (
                f"Upgrade {self.upgrades[0]} is not valid for release {self.release.key}. "
                f"Valid upgrades: {sorted(self.release.upgrades, key=int)}"
            )
        return (
            f"Upgrades {self.upgrades} are not valid for release {self.release.key}. "
            f"Valid upgrades: {sorted(self.release.upgrades, key=int)}"
        )


@final
class MetadataNotFoundError(DataNotFoundError):
    def __init__(self, release: BuildstockRelease, states: Collection[USStateCode] | None) -> None:
        self.release = release
        self.states = states
        super().__init__()

    @override
    def __str__(self) -> str:
        if self.states:
            return (
                f"No metadata found for release {self.release.key} and states {sorted(self.states)}. "
                "Please download metadata using bsf first."
            )
        return f"No metadata found for release {self.release.key}. Please download metadata using bsf first."


@final
class NoUpgradesFoundError(DataNotFoundError):
    def __init__(self, release: BuildstockRelease) -> None:
        self.release = release
        super().__init__()

    @override
    def __str__(self) -> str:
        return f"No upgrades found on disk for release {self.release.key}"


def _listed_states(states: Sequence[str], at_most: int = 10) -> str:
    """The states separated by commas, cut short when there are many."""
    if len(states) <= at_most:
        return ", ".join(states)
    return f"{', '.join(states[:at_most])} and {len(states) - at_most} more"


def _states_without_text(states_without: Mapping[UpgradeID, Sequence[str]]) -> str:
    """The states that lack each upgrade, as an error message gives them: "upgrade 2: CT; upgrade 4: CT, RI"."""
    return "; ".join(
        f"upgrade {upgrade}: {_listed_states(states)}"
        for upgrade, states in sorted(states_without.items(), key=lambda item: int(item[0]))
        if states
    )


@final
class UpgradeNotFoundError(DataNotFoundError):
    """Raised when an upgrade that was asked for isn't stored for every state of the reader."""

    def __init__(
        self,
        release: BuildstockRelease,
        available_upgrades: Collection[UpgradeID],
        *missing_upgrades: UpgradeID,
        states_without: Mapping[UpgradeID, Collection[str]] | None = None,
    ) -> None:
        """
        Args:
            release: The release that was read.
            available_upgrades: The upgrades that are stored for every state of the reader.
            missing_upgrades: The upgrades asked for that at least one state lacks.
            states_without: For each missing upgrade, the states that lack it, if known.
        """
        self.release = release
        self.available_upgrades = available_upgrades
        self.missing_upgrades = missing_upgrades
        self.states_without = {upgrade: sorted(states) for upgrade, states in (states_without or {}).items()}
        super().__init__()

    @override
    def __str__(self) -> str:
        one = len(self.missing_upgrades) == 1
        if one:
            message = f"Upgrade {self.missing_upgrades[0]} is not found on disk for release {self.release.key}. "
        else:
            message = (
                f"Upgrades {sorted(self.missing_upgrades, key=int)} are not found on disk "
                f"for release {self.release.key}. "
            )
        if one and self.states_without.get(self.missing_upgrades[0]):
            message += f"States without it: {_listed_states(self.states_without[self.missing_upgrades[0]])}. "
        elif not one and (where := _states_without_text(self.states_without)):
            message += f"States without them: {where}. "
        return (
            message + f"Upgrades stored for every state: {sorted(self.available_upgrades, key=int)}. "
            "Please download the data using bsf first."
        )


@final
class FileTypeNotAvailableError(ValueError):
    def __init__(self, release: BuildstockRelease, file_type: FileType) -> None:
        self.release = release
        self.file_type = file_type
        super().__init__()

    @override
    def __str__(self) -> str:
        return (
            f"File type {self.file_type} is not available for release {self.release.key}. "
            f"Available file types are: {sorted(self.release.file_types)}"
        )


@final
class LayoutNotFoundError(DataNotFoundError):
    """The layout asked for with `layout=` isn't stored for a state and upgrade."""

    def __init__(
        self, release: BuildstockRelease, file_type: FileType, state: str, upgrade: UpgradeID, layout: Layout
    ) -> None:
        self.release = release
        self.file_type = file_type
        self.state = state
        self.upgrade = upgrade
        self.layout = layout
        super().__init__()

    @override
    def __str__(self) -> str:
        return (
            f"{self.file_type} for {self.state}, upgrade {self.upgrade} of release {self.release.key} "
            f"is not stored as {_LAYOUT_NAMES[self.layout]}. "
            f'Read it with layout="auto", or write that layout with: '
            f"bsf convert <data folder> {self.release.key} --to {self.layout}"
        )


@dataclass(frozen=True)
class _Partition:
    """The load curves of one state and upgrade, and the folder of each layout they are stored in."""

    state: str
    upgrade: UpgradeID
    bulk: str | None
    per_building: str | None


@dataclass(frozen=True)
class _Listed:
    """What reading a list of buildings of one state and upgrade would take from each layout."""

    expected: int
    """How many of the listed buildings should be stored here: the ones bsf's building list
    puts in this state, or all of them when there is no building list."""
    missing: int
    """How many of those have no per-building file."""
    bulk_files: dict[str, int]
    """The size of each bulk file stored."""
    row_groups: list[RowGroup]
    """The row groups a read of the bulk layout would download."""
    files: dict[str, int]
    """The size of each listed building's per-building file, for the ones that exist."""


def _metadata_filename(variant: Literal["standard", "sb"]) -> str:
    """The name a metadata variant's file has in every state and upgrade folder."""
    return "metadata-sb.parquet" if variant == "sb" else "metadata.parquet"


def _bldg_ids_in_metadata(files: Iterable[DownloadedDataInfo]) -> list[int]:
    """The buildings that some metadata files list, each building once.

    A sample and a mixed upgrade scenario draw from this list with a random seed, so its
    order decides which buildings they pick. Leave the order as Polars returns it. The files
    are read in the order of their paths, so that the list is the same on every run.
    """
    paths = sorted(str(file.file_path) for file in files)
    df = pl.scan_parquet(paths).select("bldg_id").collect()
    return cast(list[int], df["bldg_id"].unique().to_list())


def _as_one(frames: Sequence[pl.LazyFrame]) -> pl.LazyFrame | None:
    """The frames one after the other as one frame. None when there are none."""
    if not frames:
        return None
    return frames[0] if len(frames) == 1 else pl.concat(frames, how="vertical")


@final
class _LoadCurves:
    """Reads the load curves of one release folder from whichever layout is faster.

    Folders are named by their path inside the release folder, with "/" between the parts,
    as in `bulk.py`.
    """

    def __init__(
        self,
        release_directory: Path | S3Path,
        release: BuildstockRelease,
        bytes_per_second: float | None,
        seconds_per_request: float | None,
    ) -> None:
        self._release_directory = release_directory
        self._release = release
        self._bytes_per_second = bytes_per_second
        self._seconds_per_request = seconds_per_request
        self._connection: Connection | None = None
        # The footers of a bulk folder, kept with the files' names and sizes they were read for.
        self._row_groups: dict[str, tuple[dict[str, int], list[RowGroup]]] = {}
        # The buildings of the row groups of a bulk folder that have been looked at, by file and position.
        self._bulk_ids: dict[str, dict[tuple[str, int], frozenset[int]]] = {}
        self._rows_per_building: dict[str, float] = {}
        self._follows_building_list: dict[str, bool] = {}
        self._per_building_samples: dict[str, FileLayout] = {}

    @cached_property
    def _store(self) -> _Store:
        return _open_store(str(self._release_directory))

    @cached_property
    def _building_list(self) -> pl.DataFrame | None:
        return release_building_list(self._release.key)

    def partitions(self, file_type: FileType, states: Collection[str] | None) -> list[_Partition]:
        """Every state and upgrade that has load curves of this type, in either layout."""
        found: dict[tuple[str, UpgradeID], dict[Layout, str]] = {}
        layouts: tuple[tuple[Layout, str], ...] = (
            ("per_building", file_type),
            ("bulk", file_type + BULK_FOLDER_SUFFIX),
        )
        for layout, folder in layouts:
            state_folders = [
                _join(folder, name)
                for name in self._store.subfolders(folder)
                if name.startswith("state=") and (states is None or name.removeprefix("state=") in states)
            ]
            if not state_folders:
                continue
            with ThreadPoolExecutor(min(len(state_folders), self._store.io_threads)) as executor:
                upgrade_folders = list(executor.map(self._store.subfolders, state_folders))
            for state_folder, names in zip(state_folders, upgrade_folders, strict=True):
                state = state_folder.rsplit("/", 1)[-1].removeprefix("state=")
                for name in names:
                    try:
                        upgrade = normalize_upgrade_id(name.removeprefix("upgrade="))
                    except ValueError:
                        continue
                    path = _join(state_folder, name)
                    # An empty folder left on disk holds nothing to read. In S3 a folder only exists through its files.
                    if layout == "bulk" or self._store.has_files(path):
                        found.setdefault((state, upgrade), {})[layout] = path
        return [
            _Partition(state, upgrade, folders.get("bulk"), folders.get("per_building"))
            for (state, upgrade), folders in sorted(found.items(), key=lambda item: (item[0][0], int(item[0][1])))
        ]

    def read(
        self,
        file_type: FileType,
        partitions: Sequence[_Partition],
        bldg_ids: Collection[int] | None,
        columns: Sequence[str] | None,
        layout: LayoutOption,
    ) -> tuple[pl.LazyFrame | None, list[LayoutChoice]]:
        """Read these states and upgrades, each from the layout chosen for it.

        Returns None for the frame when nothing here can hold a row that was asked for.
        """
        if columns is not None and any(column in BULK_ONLY_COLUMNS for column in columns):
            if layout == "per_building":
                msg = f'{" and ".join(BULK_ONLY_COLUMNS)} are only in the bulk layout, so they can\'t be read with layout="per_building"'
                raise ValueError(msg)
            layout = "bulk"
        frames = []
        choices = []
        for partition in partitions:
            if bldg_ids is None:
                frame, choice = self._read_whole(file_type, partition, columns, layout)
            else:
                frame, choice = self._read_listed(file_type, partition, bldg_ids, columns, layout)
            if choice is not None:
                choices.append(choice)
            if frame is not None:
                frames.append(
                    frame.with_columns(
                        pl.lit(partition.state).alias("state"),
                        pl.lit(int(partition.upgrade), dtype=pl.Int64).alias("upgrade"),
                    )
                )
        return _as_one(frames), choices

    def no_rows(self, partition: _Partition, columns: Sequence[str] | None) -> pl.LazyFrame:
        """A frame with the usual columns and no rows, from the files of one state and upgrade."""
        bulk_files = self._bulk_files(partition)
        if bulk_files:
            frame = self._scan_bulk(partition, sorted(bulk_files)[:1], None, columns)
        else:
            frame = self._scan_per_building(partition, None)
        return frame.head(0).with_columns(
            pl.lit(partition.state).alias("state"),
            pl.lit(int(partition.upgrade), dtype=pl.Int64).alias("upgrade"),
        )

    def error_log(self) -> tuple[Location, pl.DataFrame] | None:
        """The release folder's error log and where it is. None when the folder has none."""
        if ERROR_LOG_NAME not in self._store.files(""):
            return None
        return self._store.location(ERROR_LOG_NAME), parse_error_log(self._store.read_bytes(ERROR_LOG_NAME))

    # --- Choosing ---

    def _read_whole(
        self, file_type: FileType, partition: _Partition, columns: Sequence[str] | None, layout: LayoutOption
    ) -> tuple[pl.LazyFrame | None, LayoutChoice | None]:
        """Read every building. That takes the fewest requests in the bulk layout, so it is read when it is there."""
        bulk_files = self._bulk_files(partition)
        chosen: Layout
        if layout != "auto":
            self._check_stored(file_type, partition, layout, bulk_files)
            chosen, reason = layout, f'layout="{layout}" was asked for.'
        elif bulk_files:
            chosen = "bulk"
            reason = "Every building is read." if partition.per_building else "There are no per-building files."
        elif partition.per_building is not None:
            chosen, reason = "per_building", "There is no bulk layout."
        else:
            return None, None
        if chosen == "bulk":
            frame = self._scan_bulk(partition, sorted(bulk_files), None, columns)
            # The two layouts are meant to hold the same buildings. Where they don't, the
            # buildings that only have a per-building file are read from it.
            with_a_file = self._buildings_with_a_file(partition) if layout == "auto" else set()
            if with_a_file:
                only_files = sorted(with_a_file - self._buildings_in_bulk(partition))
                if only_files:
                    frame = pl.concat([frame, self._scan_files_of(partition, only_files)], how="vertical")
                    reason += f" {len(only_files):,} buildings are only stored as per-building files, and are read from those."
        else:
            frame = self._scan_per_building(partition, None)
        return frame, LayoutChoice(file_type, partition.state, partition.upgrade, chosen, reason)

    def _read_listed(
        self,
        file_type: FileType,
        partition: _Partition,
        bldg_ids: Collection[int],
        columns: Sequence[str] | None,
        layout: LayoutOption,
    ) -> tuple[pl.LazyFrame | None, LayoutChoice | None]:
        """Read a list of buildings from the layout that is faster for this list.

        Every listed building that is stored is returned, unless a layout was asked for: then
        only the buildings of that layout are. The two layouts are meant to hold the same
        buildings. Where they don't, a listed building that the layout read doesn't hold is
        read from the other one. bsf's building list is only used to find buildings faster
        and to estimate, never to leave a building out.
        """
        ids = sorted(set(bldg_ids))
        if not ids:
            return None, None
        ids_by_puma, other_ids = split_by_puma(ids, partition.state, self._building_list)
        expected = [bldg_id for puma_ids in ids_by_puma.values() for bldg_id in puma_ids]
        if self._building_list is None:
            expected = ids

        bulk_files = self._bulk_files(partition)
        if layout != "auto":
            self._check_stored(file_type, partition, layout, bulk_files)
        # What each layout would have to read. A layout that isn't stored, or that was ruled out, reads nothing.
        file_of = {_per_building_name(bldg_id, partition.upgrade): bldg_id for bldg_id in ids}
        files: dict[str, int] = {}
        if partition.per_building is not None and layout != "bulk":
            files = self._store.file_sizes(partition.per_building, list(file_of))
        stored: list[RowGroup] = []
        row_groups: list[RowGroup] = []
        by_puma = False
        keep = pl.col("bldg_id").is_in(ids)
        if partition.bulk is not None and bulk_files and layout != "per_building":
            stored = self._bulk_row_groups(partition.bulk, bulk_files)
            by_puma = self._bulk_follows_building_list(partition, stored)
            if not by_puma:
                ids_by_puma, other_ids = {}, ids
            row_groups = row_groups_to_read(stored, ids_by_puma, other_ids, by_puma)
            keep = building_filter(ids_by_puma, other_ids, by_puma)

        present = {file_of[name] for name in files}
        missing = sum(1 for bldg_id in expected if bldg_id not in present)
        listed = _Listed(len(expected), missing, bulk_files, row_groups, files)
        choice = self._choose(file_type, partition, listed, columns, layout)
        if choice.layout == "bulk":
            frames, also_read = self._listed_from_bulk(partition, row_groups, keep, present, columns)
        else:
            if missing:
                logger.info(
                    "%s, %s, upgrade %s: %d of the %d listed buildings have no per-building file and are left out",
                    *(file_type, partition.state, partition.upgrade, missing, len(expected)),
                )
            frames, also_read = self._listed_from_files(partition, ids, present, stored, by_puma, columns)
        if also_read:
            choice = replace(choice, reason=f"{choice.reason} {also_read}")
        return _as_one(frames), choice

    def _listed_from_bulk(
        self,
        partition: _Partition,
        row_groups: Sequence[RowGroup],
        keep: pl.Expr,
        with_a_file: set[int],
        columns: Sequence[str] | None,
    ) -> tuple[list[pl.LazyFrame], str]:
        """Scan the bulk layout for the listed buildings, and per-building files for the ones it doesn't hold.

        Args:
            row_groups: The row groups the read downloads.
            keep: The filter that keeps the listed buildings.
            with_a_file: The listed buildings that have a per-building file. Empty when a
                layout was asked for, because the files are then not looked for.

        Returns the frames to read, and a sentence about the buildings read from their files, if any.
        """
        frames = []
        # Polars is given only the files that hold a row group to read, so it opens no others.
        names = sorted({row_group.file for row_group in row_groups})
        if names:
            frames.append(self._scan_bulk(partition, names, keep, columns))
        if not with_a_file:
            return frames, ""
        # Every listed building the bulk layout holds is in the row groups the read downloads,
        # so their `bldg_id` column says which listed buildings it doesn't hold.
        only_files = sorted(with_a_file - self._buildings_in_bulk(partition, row_groups))
        if not only_files:
            return frames, ""
        frames.append(self._scan_files_of(partition, only_files))
        return frames, f"{len(only_files):,} of them are only stored as per-building files, and are read from those."

    def _listed_from_files(
        self,
        partition: _Partition,
        bldg_ids: Sequence[int],
        with_a_file: set[int],
        stored: Sequence[RowGroup],
        by_puma: bool,
        columns: Sequence[str] | None,
    ) -> tuple[list[pl.LazyFrame], str]:
        """Scan the per-building files of the listed buildings, and the bulk layout for the ones that have none.

        Args:
            stored: The row groups of the bulk layout. Empty when it isn't stored, or when
                per-building files were asked for.
            by_puma: Whether the bulk layout stores buildings by the PUMA of bsf's building list.

        Returns the frames to read, and a sentence about the buildings read from the bulk layout, if any.
        """
        frames = []
        if with_a_file:
            # The files are read by name, so the ones of other buildings are never opened.
            frames.append(self._scan_files_of(partition, sorted(with_a_file)))
        without_a_file = [bldg_id for bldg_id in bldg_ids if bldg_id not in with_a_file]
        if not stored or not without_a_file:
            return frames, ""
        ids_by_puma: dict[str, list[int]] = {}
        other_ids = without_a_file
        if by_puma:
            ids_by_puma, other_ids = split_by_puma(without_a_file, partition.state, self._building_list)
        row_groups = row_groups_to_read(stored, ids_by_puma, other_ids, by_puma)
        only_bulk = set(without_a_file) & self._buildings_in_bulk(partition, row_groups)
        if not only_bulk:
            return frames, ""
        names = sorted({row_group.file for row_group in row_groups})
        frames.append(self._scan_bulk(partition, names, building_filter(ids_by_puma, other_ids, by_puma), columns))
        return frames, (
            f"{len(only_bulk):,} other listed buildings have no per-building file, and are read from the bulk layout."
        )

    def _choose(
        self,
        file_type: FileType,
        partition: _Partition,
        listed: _Listed,
        columns: Sequence[str] | None,
        layout: LayoutOption,
    ) -> LayoutChoice:
        """Choose the layout to read a list of buildings from, by estimating the time each would take."""
        bulk: Estimate | None = None
        per_building: Estimate | None = None
        chosen: Layout
        if layout != "auto":
            chosen, reason = layout, f'layout="{layout}" was asked for.'
        elif not listed.bulk_files:
            chosen, reason = "per_building", "There is no bulk layout."
        elif partition.per_building is None:
            chosen, reason = "bulk", "There are no per-building files."
            bulk, per_building = self._estimates_without_per_building(partition, listed, columns)
            if per_building_is_much_faster(bulk, per_building):
                self._warn_per_building_would_be_faster(file_type, partition, listed.expected, bulk, per_building)
        elif listed.missing or not listed.files:
            # The two folders are meant to hold the same buildings. When they don't, the bulk
            # layout is the one that can be filtered without knowing which files exist.
            chosen = "bulk"
            lacking = f"{listed.missing:,} of the {listed.expected:,}" if listed.missing else "The"
            reason = f"{lacking} listed buildings have no per-building file."
        else:
            connection = self._measured_connection(partition, listed.bulk_files)
            bulk = estimate_bulk(listed.row_groups, columns, connection)
            sample = self._per_building_sample(partition, listed.files)
            per_building = estimate_per_building(list(listed.files.values()), sample, columns, connection)
            chosen = "per_building" if per_building.seconds < bulk.seconds else "bulk"
            reason = f"It has the lower estimate for these {len(listed.files):,} buildings."
        return LayoutChoice(
            file_type, partition.state, partition.upgrade, chosen, reason, listed.expected, bulk, per_building
        )

    def _check_stored(
        self, file_type: FileType, partition: _Partition, layout: Layout, bulk_files: dict[str, int]
    ) -> None:
        stored = bool(bulk_files) if layout == "bulk" else partition.per_building is not None
        if not stored:
            raise LayoutNotFoundError(self._release, file_type, partition.state, partition.upgrade, layout)

    def _estimates_without_per_building(
        self, partition: _Partition, listed: _Listed, columns: Sequence[str] | None
    ) -> tuple[Estimate, Estimate]:
        """Estimate the bulk read, and what the same read would take if there were per-building files.

        A per-building file is taken to be as large as the bulk layout is per building, with
        its columns in the same order. New York's hourly load curves are 1.4 MB per building
        in the bulk layout and 1.5 MB as per-building files.
        """
        assert partition.bulk is not None  # noqa: S101
        connection = self._measured_connection(partition, listed.bulk_files)
        stored = self._bulk_row_groups(partition.bulk, listed.bulk_files)
        rows_per_building = self._bulk_rows_per_building(partition.bulk, stored[0].file)
        buildings_stored = max(1.0, sum(row_group.rows for row_group in stored) / rows_per_building)
        buildings_in_first = max(1.0, stored[0].rows / rows_per_building)
        columns_of_one: dict[str, tuple[int, int]] = {}
        position = 0
        for name, (_, size) in stored[0].columns.items():
            if name not in BULK_ONLY_COLUMNS:
                columns_of_one[name] = (position, round(size / buildings_in_first))
                position += columns_of_one[name][1]
        # A footer describes every column of every row group, so one building's file has about a row group's share.
        footer_bytes = stored[0].footer_bytes // sum(1 for row_group in stored if row_group.file == stored[0].file)
        one_building = FileLayout(position + footer_bytes, footer_bytes, columns_of_one)
        file_size = round(sum(listed.bulk_files.values()) / buildings_stored)
        per_building = estimate_per_building([file_size] * listed.expected, one_building, columns, connection)
        return estimate_bulk(listed.row_groups, columns, connection), per_building

    def _warn_per_building_would_be_faster(
        self, file_type: FileType, partition: _Partition, buildings: int, bulk: Estimate, per_building: Estimate
    ) -> None:
        assert partition.bulk is not None  # noqa: S101
        release = self._release
        chosen = f"--file_type {file_type} --states {partition.state} --upgrade_id {partition.upgrade}"
        fetch = (
            f"bsf --product {release.product} --release_year {release.year} --weather_file {release.weather} "
            f"--release_version {release.version} {chosen} --bldg_ids_file bldg_ids.txt --output_directory"
        )
        # `bsf convert` takes the folder that holds the release folder, then the release folder's name.
        if isinstance(self._store, _S3Store):
            data_folder, _, release_folder = str(self._store.location("")).rpartition("/")
            # bsf downloads to a disk, so the files have to be copied to the bucket afterwards.
            upgrade_folder = f"{file_type}/state={partition.state}/{partition.bulk.rsplit('/', 1)[-1]}"
            download = (
                "or download them from NREL again to a folder on your disk, and copy them to the bucket:\n"
                f"  {fetch} ./data\n"
                f"  aws s3 sync ./data/{release.key}/{upgrade_folder}/ {self._store.location(upgrade_folder)}/"
            )
        else:
            data_folder, release_folder = str(self._release_directory.parent), self._release_directory.name
            download = f"or download them from NREL again:\n  {fetch} {data_folder}"
        message = (
            f"{file_type}, {partition.state}, upgrade {partition.upgrade}: only the bulk layout is stored, "
            f"and per-building files would be much faster for these {buildings:,} buildings. "
            f"Bulk layout: {bulk.describe()}. Per-building files: {per_building.describe()}.\n"
            "To get per-building files for them, save their IDs in a file with one ID per line "
            "(here bldg_ids.txt), then either write them from the bulk layout:\n"
            f"  bsf convert {data_folder} {release_folder} --to per_building {chosen} --bldg_ids_file bldg_ids.txt\n"
            f"{download}"
        )
        warnings.warn(message, PerBuildingFilesFasterWarning, stacklevel=2)

    # --- What is stored ---

    def _bulk_files(self, partition: _Partition) -> dict[str, int]:
        """The size of each bulk file of a state and upgrade. Empty when there is no bulk layout."""
        if partition.bulk is None:
            return {}
        sizes = self._store.file_sizes(partition.bulk)
        return {name: size for name, size in sizes.items() if name.endswith(".parquet")}

    def _bulk_row_groups(self, folder: str, files: dict[str, int]) -> list[RowGroup]:
        """What the footers of a bulk folder say about its row groups. Read once, unless the files change."""
        cached = self._row_groups.get(folder)
        if cached is not None and cached[0] == files:
            return cached[1]
        names = sorted(files)
        with ThreadPoolExecutor(min(len(names), self._store.io_threads)) as executor:
            footers = list(executor.map(lambda name: self._store.read_metadata(_join(folder, name)), names))
        row_groups = [
            row_group
            for name, footer in zip(names, footers, strict=True)
            for row_group in row_group_stats(footer, name)
        ]
        self._row_groups[folder] = (dict(files), row_groups)
        # The files changed, so what was learned from the old ones no longer holds.
        self._follows_building_list.pop(folder, None)
        self._rows_per_building.pop(folder, None)
        self._bulk_ids.pop(folder, None)
        return row_groups

    def _buildings_in_bulk(self, partition: _Partition, row_groups: Sequence[RowGroup] | None = None) -> set[int]:
        """The buildings the bulk layout of a state and upgrade holds: all of them, or those of some row groups.

        They are read from the `bldg_id` column alone, which is small because a building's
        rows are next to each other. Each row group is read once, unless the files change.
        """
        if partition.bulk is None:
            return set()
        folder = partition.bulk
        if row_groups is None:
            bulk_files = self._bulk_files(partition)
            row_groups = self._bulk_row_groups(folder, bulk_files) if bulk_files else []
        known = self._bulk_ids.setdefault(folder, {})
        to_read: dict[str, list[int]] = {}
        for row_group in row_groups:
            if (row_group.file, row_group.index) not in known:
                to_read.setdefault(row_group.file, []).append(row_group.index)

        def read(name: str) -> list[frozenset[int]]:
            with self._store.open_parquet(_join(folder, name)) as bulk_file:
                return [
                    frozenset(
                        bulk_file.read_row_group(index, columns=["bldg_id"]).column("bldg_id").unique().to_pylist()
                    )
                    for index in to_read[name]
                ]

        if to_read:
            with ThreadPoolExecutor(min(len(to_read), self._store.io_threads)) as executor:
                found = list(executor.map(read, to_read))
            for name, buildings_of in zip(to_read, found, strict=True):
                known.update(zip(((name, index) for index in to_read[name]), buildings_of, strict=True))
        return set().union(*(known[row_group.file, row_group.index] for row_group in row_groups))

    def _buildings_with_a_file(self, partition: _Partition) -> set[int]:
        """The buildings of a state and upgrade that have a per-building file. Empty when there are no such files."""
        if partition.per_building is None:
            return set()
        return _bldg_ids_with_a_file(self._store.files(partition.per_building), partition.upgrade)

    def stored_buildings(self, partitions: Sequence[_Partition]) -> pl.DataFrame:
        """The buildings stored for these states and upgrades, and the layouts that hold each. See `BuildStockRead.stored_buildings`."""
        schema = {
            "state": pl.String,
            "upgrade": pl.Int64,
            "bldg_id": pl.Int64,
            "per_building": pl.Boolean,
            "bulk": pl.Boolean,
        }
        if not partitions:
            return pl.DataFrame(schema=schema)
        # Listing a folder of per-building files in S3 takes a request per 1,000 files, one after the other.
        with ThreadPoolExecutor(min(len(partitions), self._store.io_threads)) as executor:
            with_a_file = list(executor.map(self._buildings_with_a_file, partitions))
        frames = []
        for partition, in_files in zip(partitions, with_a_file, strict=True):
            in_bulk = self._buildings_in_bulk(partition)
            frames.append(
                pl.DataFrame({"bldg_id": sorted(in_files | in_bulk)}, schema={"bldg_id": pl.Int64}).select(
                    pl.lit(partition.state).alias("state"),
                    pl.lit(int(partition.upgrade), dtype=pl.Int64).alias("upgrade"),
                    "bldg_id",
                    pl.col("bldg_id").is_in(sorted(in_files)).alias("per_building"),
                    pl.col("bldg_id").is_in(sorted(in_bulk)).alias("bulk"),
                )
            )
        return pl.concat(frames, how="vertical")

    def _bulk_follows_building_list(self, partition: _Partition, stored: Sequence[RowGroup]) -> bool:
        """Whether this bulk folder stores buildings in the PUMA bsf's building list gives them.

        Only then can a listed building be looked for in its PUMA alone. It is checked on
        the first and the last row group, where a folder written with other PUMAs shows.
        """
        assert partition.bulk is not None  # noqa: S101
        folder = partition.bulk
        if folder not in self._follows_building_list:
            follows = self._building_list is not None and all(PUMA_COLUMN in rg.columns for rg in stored)
            if follows:
                for name, index in {(stored[0].file, 0), (stored[-1].file, stored[-1].index)}:
                    with self._store.open_parquet(_join(folder, name)) as bulk_file:
                        rows = bulk_file.read_row_group(index, columns=["bldg_id", PUMA_COLUMN])
                    sample = cast(pl.DataFrame, pl.from_arrow(rows))
                    follows = follows and pumas_follow_building_list(sample, partition.state, self._building_list)
                if not follows:
                    logger.info(
                        "%s does not store buildings by the PUMA of bsf's building list, so it is filtered by building ID alone",
                        self._store.location(folder),
                    )
            self._follows_building_list[folder] = follows
        return self._follows_building_list[folder]

    def _bulk_rows_per_building(self, folder: str, name: str) -> float:
        """How many rows a building has, counted in the first row group of a bulk file."""
        if folder not in self._rows_per_building:
            with self._store.open_parquet(_join(folder, name)) as bulk_file:
                bldg_ids = bulk_file.read_row_group(0, columns=["bldg_id"])
            buildings = len(bldg_ids.column("bldg_id").unique())
            self._rows_per_building[folder] = bldg_ids.num_rows / max(1, buildings)
        return self._rows_per_building[folder]

    def _per_building_sample(self, partition: _Partition, files: dict[str, int]) -> FileLayout:
        """Where the columns are in one per-building file of this state and upgrade. Read once."""
        assert partition.per_building is not None  # noqa: S101
        folder = partition.per_building
        if folder not in self._per_building_samples:
            name = next(iter(files))
            footer = self._store.read_metadata(_join(folder, name))
            self._per_building_samples[folder] = file_layout(footer, files[name])
        return self._per_building_samples[folder]

    def _measured_connection(self, partition: _Partition, bulk_files: dict[str, int]) -> Connection:
        """The download speed and time per request: the ones given, or measured once on a bulk file."""
        if self._connection is None:
            if self._bytes_per_second is not None and self._seconds_per_request is not None:
                self._connection = Connection(self._bytes_per_second, self._seconds_per_request)
            else:
                assert partition.bulk is not None  # noqa: S101
                name = max(bulk_files, key=lambda found: bulk_files[found])
                path = _join(partition.bulk, name)
                measured = measure_connection(
                    lambda start, length: self._store.read_range(path, start, length),
                    bulk_files[name],
                    is_remote=isinstance(self._store, _S3Store),
                )
                self._connection = Connection(
                    measured.bytes_per_second if self._bytes_per_second is None else self._bytes_per_second,
                    measured.seconds_per_request if self._seconds_per_request is None else self._seconds_per_request,
                )
                logger.info(
                    "Measured %.0f MB per second and %.3f seconds per request reading %s",
                    *(measured.bytes_per_second / 1e6, measured.seconds_per_request, self._store.location(path)),
                )
        return self._connection

    # --- Reading ---

    def _scan_bulk(
        self, partition: _Partition, names: Sequence[str], keep: pl.Expr | None, columns: Sequence[str] | None
    ) -> pl.LazyFrame:
        assert partition.bulk is not None  # noqa: S101
        paths = [str(self._store.location(_join(partition.bulk, name))) for name in names]
        frame = pl.scan_parquet(paths, hive_partitioning=False)
        if keep is not None:
            frame = frame.filter(keep)
        # The same columns whichever layout is read: the two the bulk layout adds are left out unless asked for.
        return frame.drop([c for c in BULK_ONLY_COLUMNS if columns is None or c not in columns], strict=False)

    def _scan_files_of(self, partition: _Partition, bldg_ids: Sequence[int]) -> pl.LazyFrame:
        """Scan the per-building files of these buildings, which all have one."""
        names = [_per_building_name(bldg_id, partition.upgrade) for bldg_id in bldg_ids]
        return self._scan_per_building(partition, names).filter(pl.col("bldg_id").is_in(list(bldg_ids)))

    def _scan_per_building(self, partition: _Partition, names: Sequence[str] | None) -> pl.LazyFrame:
        """Scan the named per-building files, or all of them."""
        assert partition.per_building is not None  # noqa: S101
        if names is None:
            folder = str(self._store.location(partition.per_building)).rstrip("/")
            return pl.scan_parquet(f"{folder}/*.parquet", hive_partitioning=False)
        paths = [str(self._store.location(_join(partition.per_building, name))) for name in names]
        return pl.scan_parquet(paths, hive_partitioning=False)


@final
class BuildStockRead:
    """The main interface for reading BuildStock data downloaded with bsf.

    Read metadata and load curves through this class, not by opening the Parquet files
    by path. It finds the files on disk or in S3, checks that the upgrades asked for are
    there, and reads load curves from whichever layout they are stored in.

    Args:
        data_path: Path to the data directory (local path or S3 path).
        release: A BuildStockRelease enum member specifying the release.
        states: Optional State or list of States to filter data.
            If None, auto-detects states present on disk.
        sample_n: Optional number of buildings to sample.
        random: Optional random state for reproducible sampling (Random instance or int seed).
        metadata_variant: Metadata file variant to use. "standard" for metadata.parquet,
            "sb" for metadata-sb.parquet (Switchbox-specific). Defaults to "standard".
        download_mb_per_second: The download speed to assume when choosing between the bulk
            layout and per-building files, in megabytes per second (a 130 Mbps connection
            is about 16). If None, it is measured with a few small downloads the first
            time a choice depends on it.
        seconds_per_request: The time one request takes, to assume for the same choice.
            If None, it is measured the same way.

    Attributes:
        last_layout_choices: For the last load curve read, the layout that was read for
            each state and upgrade, with the reason and the estimates behind it.

    Example:
        >>> from buildstock_fetch.read import BuildStockRead
        >>> bsr = BuildStockRead(
        ...     data_path="./data",
        ...     release="res_2024_tmy_2",
        ...     states="NY",
        ... )
        >>> metadata = bsr.read_metadata(upgrades=["0", "1"])

    """

    def __init__(
        self,
        data_path: Path | S3Path | str,
        release: ReleaseKey | BuildstockRelease,
        states: USStateCode | Collection[USStateCode] | None = None,
        sample_n: int | None = None,
        random: Random | int | None = None,
        metadata_variant: Literal["standard", "sb"] = "standard",
        download_mb_per_second: float | None = None,
        seconds_per_request: float | None = None,
    ) -> None:
        for name, value in (
            ("download_mb_per_second", download_mb_per_second),
            ("seconds_per_request", seconds_per_request),
        ):
            if value is not None and value <= 0:
                msg = f"{name} must be more than 0, got {value}"
                raise ValueError(msg)
        self.data_path = S3Path(cast(str, data_path)) if is_s3_path(data_path) else Path(cast(str, data_path))
        self.release = release if isinstance(release, BuildstockRelease) else BuildstockReleases.load()[release]

        self.states: list[USStateCode] | None
        if states is None:
            self.states = None
        elif is_valid_state_code(states):
            self.states = [states]
        else:
            self.states = list(states)

        if random is None:
            self.random = Random()
        elif isinstance(random, Random):
            self.random = random
        else:
            self.random = Random(random)

        self.sample_n = sample_n
        self.metadata_variant = metadata_variant
        self.last_layout_choices: list[LayoutChoice] = []
        self._load_curves = _LoadCurves(
            self.data_path / self.release.key,
            self.release,
            None if download_mb_per_second is None else download_mb_per_second * 1e6,
            seconds_per_request,
        )

    @cached_property
    def downloaded_metadata(self) -> DownloadedData:
        return DownloadedData(
            filter_downloads(
                self.data_path,
                release_key=(self.release.key,),
                state=self.states,
                file_type="metadata",
            )
        )

    @cached_property
    def sampled_buildings(self) -> frozenset[int] | None:
        if self.sample_n is None:
            return None
        metadata_files = self.downloaded_metadata.filter(file_type="metadata", suffix=".parquet")
        if not metadata_files:
            raise MetadataNotFoundError(self.release, self.states)

        # Select only the chosen metadata variant
        metadata_filename = _metadata_filename(self.metadata_variant)
        metadata_files = DownloadedData(f for f in metadata_files if f.filename == metadata_filename)
        if not metadata_files:
            raise MetadataNotFoundError(self.release, self.states)

        # Get unique states and find minimum upgrade per state
        # This ensures sampling from all states when multiple states are requested
        states = {f.state for f in metadata_files}
        files_to_read = []
        for state in states:
            state_files = [f for f in metadata_files if f.state == state]
            min_upgrade = min(state_files, key=lambda f: int(f.upgrade)).upgrade
            files_to_read.extend([f for f in state_files if f.upgrade == min_upgrade])

        all_building_ids = _bldg_ids_in_metadata(files_to_read)

        if self.sample_n > len(all_building_ids):
            logging.getLogger(__name__).info(
                f"sample_n ({self.sample_n}) exceeds available buildings ({len(all_building_ids)}). "
                + "Returning all buildings without sampling."
            )
            return frozenset(all_building_ids)

        return frozenset(self.random.sample(all_building_ids, self.sample_n))

    def read_metadata(
        self, upgrades: str | Collection[str] | None = None, building_ids: Collection[int] | None = None
    ) -> pl.LazyFrame:
        return self.read_parquets("metadata", upgrades, building_ids)

    def read_load_curve_15min(
        self,
        upgrades: str | Collection[str] | None = None,
        building_ids: Collection[int] | None = None,
        columns: Sequence[str] | None = None,
        layout: LayoutOption = "auto",
    ) -> pl.LazyFrame:
        """Read 15min load curves. See `read_parquets` for the arguments."""
        return self.read_parquets("load_curve_15min", upgrades, building_ids, columns, layout)

    def read_load_curve_hourly(
        self,
        upgrades: str | Collection[str] | None = None,
        building_ids: Collection[int] | None = None,
        columns: Sequence[str] | None = None,
        layout: LayoutOption = "auto",
    ) -> pl.LazyFrame:
        """Read hourly load curves. See `read_parquets` for the arguments."""
        return self.read_parquets("load_curve_hourly", upgrades, building_ids, columns, layout)

    def read_load_curve_daily(
        self,
        upgrades: str | Collection[str] | None = None,
        building_ids: Collection[int] | None = None,
        columns: Sequence[str] | None = None,
        layout: LayoutOption = "auto",
    ) -> pl.LazyFrame:
        """Read daily load curves. See `read_parquets` for the arguments."""
        return self.read_parquets("load_curve_daily", upgrades, building_ids, columns, layout)

    def read_load_curve_monthly(
        self,
        upgrades: str | Collection[str] | None = None,
        building_ids: Collection[int] | None = None,
        columns: Sequence[str] | None = None,
        layout: LayoutOption = "auto",
    ) -> pl.LazyFrame:
        """Read monthly load curves. See `read_parquets` for the arguments."""
        return self.read_parquets("load_curve_monthly", upgrades, building_ids, columns, layout)

    def read_load_curve_annual(
        self, upgrades: str | Collection[str] | None = None, building_ids: Collection[int] | None = None
    ) -> pl.LazyFrame:
        return self.read_parquets("load_curve_annual", upgrades, building_ids)

    def read_parquets(
        self,
        file_type: FileType,
        upgrades: str | Collection[str] | None = None,
        building_ids: Collection[int] | None = None,
        columns: Sequence[str] | None = None,
        layout: LayoutOption = "auto",
    ) -> pl.LazyFrame:
        """Read one file type of the downloaded data as a LazyFrame.

        The 15-minute, hourly, daily and monthly load curves can be stored one file per
        building, in the bulk layout, or both. Where both are stored and buildings are
        listed, each state and upgrade is read from the layout estimated to be faster for
        the listed buildings: see "How the reader chooses a layout" in the usage guide.
        The rows and columns are the same either way. The order of the rows is not.

        A building stored in either layout is returned. The two layouts are meant to hold
        the same buildings; where one lacks a building, it is read from the other. To see
        which buildings are stored, and in which layout, call `stored_buildings`.

        Args:
            file_type: The file type to read, such as "metadata" or "load_curve_hourly".
            upgrades: The upgrade or upgrades to read. Each has to be stored for every
                state of the reader: the `states` it was given, or with none given, the
                states that have files of this type. If a state lacks one,
                UpgradeNotFoundError names the state. If None, every upgrade found on
                disk, for each state that has it. An empty list returns no rows, with
                the usual columns.
            building_ids: Only return these buildings. If None, buildings are not filtered.
                An empty list returns no rows, with the usual columns. With `sample_n`,
                only the buildings that are both in this list and in the sample are returned.
            columns: Only return these columns, in this order. If None, all of them.
                Give them here, not with `.select()` afterwards: the estimate counts the
                columns given here, and counts every column when there are none.
                `in.puma` and `bsf_version` are only in the bulk layout, so asking for
                either reads the bulk layout.
            layout: "auto" reads the layout estimated to be faster. "bulk" or "per_building"
                reads that layout, and raises LayoutNotFoundError where it isn't stored.
                A building that is only stored in the other layout is then left out, and
                so it is when `in.puma` or `bsf_version` is asked for. Only load curves
                have layouts.
        """
        if layout not in ("auto", "bulk", "per_building"):
            msg = f'layout must be "auto", "bulk" or "per_building", got {layout!r}'
            raise ValueError(msg)
        if "metadata" not in self.release.file_types:
            raise FileTypeNotAvailableError(self.release, file_type)

        if file_type in LOAD_CURVE_FILE_TYPES:
            lf = self._read_load_curves(file_type, upgrades, building_ids, columns, layout)
            return lf if columns is None else lf.select(list(columns))
        if layout != "auto":
            msg = f"{file_type} has one layout only, so layout={layout!r} can't be asked for"
            raise ValueError(msg)

        upgrades = self._validate_upgrades(file_type, upgrades)

        # We use different reading strategies based on file type:
        # - Metadata files: Must use diagonal concat because upgrade 0 metadata files have missing
        #   upgrade columns compared to other upgrades, creating schema mismatches which would cause
        #   scan_parquet with globbed files paths to fail. Diagonal concat handles this by filling
        #   missing columns with nulls.
        # - Load curve files: Can use a single glob pattern with hive partitioning since schemas
        #   are consistent across upgrades.

        if file_type == "metadata":
            lf = self._read_metadata_with_diagonal_concat(file_type)
        else:
            lf = pl.scan_parquet(str(self.data_path / self.release.key / file_type) + "/")

        # Apply all filters using Polars (states, upgrades, building_ids, sampled_buildings)
        # Polars automatically infers state/upgrade columns from hive partitioning
        lf = self._apply_filters(lf, upgrades, building_ids)

        return lf if columns is None else lf.select(list(columns))

    def stored_buildings(
        self,
        file_type: FileType,
        upgrades: str | Collection[str] | None = None,
        building_ids: Collection[int] | None = None,
    ) -> pl.DataFrame:
        """The buildings that have load curves of one type stored, for each state and upgrade.

        Use it to check what a read will return before reading, for example whether every
        building of a list has a load curve at an upgrade. A building counts as stored when
        either layout holds it, which is also when `read_parquets` returns it.

        Args:
            file_type: A load curve type that is stored per building: "load_curve_15min",
                "load_curve_hourly", "load_curve_daily" or "load_curve_monthly".
            upgrades: The upgrade or upgrades to look at. If None, every upgrade found on disk.
            building_ids: Only report these buildings. If None, every building stored.
                With `sample_n`, only the buildings that are both in this list and in the sample.

        Returns:
            One row for each state, upgrade and building stored, sorted by those three
            columns, with the columns `state`, `upgrade`, `bldg_id`, `per_building` and
            `bulk`. A building that is stored in neither layout has no row.

        `state` and `upgrade` are as `read_parquets` adds them to load curves. `per_building`
        says whether the building has a per-building file, by the name bsf gives it
        (`<building ID>-<upgrade>.parquet`). `bulk` says whether the bulk layout has rows
        for the building.

        The per-building files are found by listing their folder, and the buildings of the
        bulk layout by reading its `bldg_id` column, which is a small part of the files.
        What was read from the bulk layout is kept, and read again only if its files change.
        """
        if file_type not in LOAD_CURVE_FILE_TYPES:
            msg = f"stored_buildings is for load curves stored per building ({', '.join(LOAD_CURVE_FILE_TYPES)}), not {file_type}"
            raise ValueError(msg)
        partitions = self._load_curves.partitions(file_type, self.states)
        selected_upgrades = self._validate_upgrades(file_type, upgrades, partitions)
        stored = self._load_curves.stored_buildings([
            partition for partition in partitions if partition.upgrade in selected_upgrades
        ])
        listed = self._listed_buildings(building_ids)
        return stored if listed is None else stored.filter(pl.col("bldg_id").is_in(sorted(listed)))

    def stored_upgrades(self, file_type: FileType) -> pl.DataFrame:
        """The upgrades that have files of one type stored, for each state.

        Use it to check, state by state, that the upgrades you need are stored before you
        read them. A read raises UpgradeNotFoundError for an upgrade that one of the
        reader's states lacks, whatever the file type.

        Args:
            file_type: Any file type, such as "metadata" or "load_curve_hourly".

        Returns:
            One row for each state and upgrade stored, sorted by those two columns, with
            the columns `state` and `upgrade`, as `read_parquets` adds them. A state with
            nothing stored has no row. Only the reader's `states` are looked at.

        For the load curves that have two layouts, an upgrade counts when either layout
        holds it. For metadata, it counts when the state has the metadata file that this
        reader reads (see `metadata_variant`). Folders are listed and no file is read.
        """
        upgrades_of = self._upgrades_by_state(file_type)
        rows = sorted((state, int(upgrade)) for state, upgrades in upgrades_of.items() for upgrade in upgrades)
        return pl.DataFrame(rows, schema={"state": pl.String, "upgrade": pl.Int64}, orient="row")

    def _read_load_curves(
        self,
        file_type: FileType,
        upgrades: str | Collection[str] | None,
        building_ids: Collection[int] | None,
        columns: Sequence[str] | None,
        layout: LayoutOption,
    ) -> pl.LazyFrame:
        """Read load curves from the bulk layout or per-building files, whichever is chosen for each state and upgrade."""
        partitions = self._load_curves.partitions(file_type, self.states)
        selected_upgrades = self._validate_upgrades(file_type, upgrades, partitions)
        selected = [partition for partition in partitions if partition.upgrade in selected_upgrades]
        listed = self._listed_buildings(building_ids)
        self._warn_about_missing_buildings(file_type, selected, listed)
        frame, choices = self._load_curves.read(file_type, selected, listed, columns, layout)
        self.last_layout_choices = choices
        for choice in choices:
            logger.info(choice.describe())
        if frame is not None:
            return frame
        # Nothing was asked for that is stored: an empty list of upgrades or buildings, or
        # buildings that aren't here. Return the usual columns with no rows.
        if not partitions:
            raise NoUpgradesFoundError(self.release)
        return self._load_curves.no_rows((selected or partitions)[0], columns)

    def _warn_about_missing_buildings(
        self, file_type: FileType, partitions: Sequence[_Partition], bldg_ids: Collection[int] | None
    ) -> None:
        """Warn when the download's error log lists buildings that this read covers.

        Their rows are not in the data, in either layout: the bulk layout is written from
        what was downloaded. A total over the result is short by those buildings.
        """
        found = self._load_curves.error_log()
        if found is None:
            return
        location, log = found
        read = pl.DataFrame(
            [(partition.state, int(partition.upgrade)) for partition in partitions],
            schema={"state": pl.String, "upgrade": pl.Int64},
            orient="row",
        )
        missing = log.filter(pl.col("file_type") == file_type).join(read, on=["state", "upgrade"], how="semi")
        if bldg_ids is not None:
            missing = missing.filter(pl.col("bldg_id").is_in(list(bldg_ids)))
        if missing.is_empty():
            return
        buildings = missing.select("state", "bldg_id").n_unique()
        why = {
            "not_found": "that NREL does not have",
            "network": "whose download failed and may work if it is run again",
            "processing": "that were downloaded but whose load curve could not be built",
        }
        reasons = []
        for kind, description in why.items():
            count = missing.filter(pl.col("kind") == kind).select("state", "bldg_id").n_unique()
            if count:
                reasons.append(f"{count:,} {description}")
        message = (
            f"{file_type}: {buildings:,} of the buildings this read covers could not be downloaded,"
            f" so their rows are missing ({', '.join(reasons)})."
            f" They are listed in {location}"
        )
        # stacklevel 5 is the line that called read_load_curve_hourly or one of its siblings.
        warnings.warn(message, MissingBuildingsWarning, stacklevel=5)

    def _listed_buildings(self, building_ids: Collection[int] | None) -> set[int] | None:
        """The buildings to read: the ones listed that are also in the sample. None when buildings aren't filtered.

        An empty list of buildings, or a list with no building in the sample, means "no
        rows". Only leaving building_ids out (None) means "don't filter by building".
        """
        building_id_sets = []
        if building_ids is not None:
            building_id_sets.append(set(building_ids))
        if self.sampled_buildings is not None:
            building_id_sets.append(set(self.sampled_buildings))
        return set.intersection(*building_id_sets) if building_id_sets else None

    def _read_metadata_with_diagonal_concat(self, file_type: FileType) -> pl.LazyFrame:
        """Read all metadata files and concat diagonally, then filters will be applied."""
        # Get all metadata files (not filtered by state/upgrade - we'll filter with Polars)
        files = self.downloaded_metadata.filter(file_type=file_type, suffix=".parquet")

        # For metadata files, filter to chosen variant
        if file_type == "metadata":
            metadata_filename = _metadata_filename(self.metadata_variant)
            files = DownloadedData(f for f in files if f.filename == metadata_filename)

        file_paths = [str(file.file_path) for file in files]

        if not file_paths:
            return pl.LazyFrame()

        # Scan each file with hive partitioning and concat diagonally
        # This handles schema mismatches where different upgrades have different columns
        # (e.g., upgrade 0 metadata files have missing upgrade columns)
        lazy_frames = [pl.scan_parquet(file_path, hive_partitioning=True) for file_path in file_paths]
        # Type checker doesn't know concat returns LazyFrame when given LazyFrames
        result = pl.concat(lazy_frames, how="diagonal")
        return cast(pl.LazyFrame, result)

    def _apply_filters(
        self,
        lf: pl.LazyFrame,
        upgrades: frozenset[UpgradeID] | None = None,
        building_ids: Collection[int] | None = None,
    ) -> pl.LazyFrame:
        """Apply all filters (states, upgrades, building_ids, sampled_buildings) using Polars.

        Filter order: Partition filters (state/upgrade) are applied first as they can prune
        entire files/partitions via hive partitioning. Row-level filters (bldg_id) are applied
        after and use predicate pushdown with row group statistics. Polars query optimizer
        collects all predicates automatically, but ordering partition filters first helps
        ensure they're recognized for file pruning.
        """

        # Apply state and upgradepartition filters first - these can prune entire files/partitions
        # See: https://pola.rs/posts/predicate-pushdown-query-optimizer/

        # Apply state filter if states are specified
        if self.states is not None:
            lf = lf.filter(pl.col("state").is_in(self.states))

        # Apply upgrade filter if upgrades are specified.
        # An empty set means "no upgrades", so it is applied too and leaves no rows.
        # Hive partitions treats upgrades as int64
        if upgrades is not None:
            upgrade_values = sorted(int(upgrade) for upgrade in upgrades)
            lf = lf.filter(pl.col("upgrade").is_in(upgrade_values))

        # Apply row-level filters - combine multiple bldg_id filters for efficiency.
        # The filter is applied even when no building is left: see _listed_buildings.
        combined_ids = self._listed_buildings(building_ids)
        if combined_ids is not None:
            lf = lf.filter(pl.col("bldg_id").is_in(sorted(combined_ids)))

        return lf

    def _upgrades_by_state(
        self, file_type: FileType, partitions: Sequence[_Partition] | None = None
    ) -> dict[str, set[UpgradeID]]:
        """The upgrades stored for each state of the reader that has any. See `stored_upgrades`."""
        upgrades_of: dict[str, set[UpgradeID]] = {}
        if file_type == "metadata":
            metadata_filename = _metadata_filename(self.metadata_variant)
            for file in self.downloaded_metadata.filter(file_type=file_type, suffix=".parquet"):
                if file.filename == metadata_filename:
                    upgrades_of.setdefault(file.state, set()).add(file.upgrade)
            return upgrades_of

        if file_type in LOAD_CURVE_FILE_TYPES:
            # A state has an upgrade when either layout holds it.
            if partitions is None:
                partitions = self._load_curves.partitions(file_type, self.states)
            for partition in partitions:
                upgrades_of.setdefault(partition.state, set()).add(partition.upgrade)
            return upgrades_of

        return self._upgrades_by_state_folder(file_type)

    def _upgrades_by_state_folder(self, file_type: FileType) -> dict[str, set[UpgradeID]]:
        """The `upgrade=` folders under each `state=` folder of a file type that has one layout."""
        upgrades_of: dict[str, set[UpgradeID]] = {}
        target_path = self.data_path / self.release.key / file_type
        if not target_path.exists():
            return upgrades_of
        for state_path in target_path.iterdir():
            state = state_path.name.removeprefix("state=")
            if not state_path.name.startswith("state=") or (self.states is not None and state not in self.states):
                continue
            for upgrade_path in state_path.iterdir():
                try:
                    upgrade = normalize_upgrade_id(upgrade_path.name.removeprefix("upgrade="))
                except ValueError:
                    continue
                upgrades_of.setdefault(state, set()).add(upgrade)
        return upgrades_of

    def _validate_upgrades(
        self,
        file_type: FileType,
        upgrades: str | Collection[str] | None = None,
        partitions: Sequence[_Partition] | None = None,
    ) -> frozenset[UpgradeID]:
        """The upgrades a read covers. The rule is the same for every file type.

        An upgrade that is asked for has to be stored for every state of the reader: the
        states it was given, or with none given, the states that have files of this type.
        If a state lacks it, UpgradeNotFoundError names the state. A read of the other
        states alone would leave that state out of the result without saying so.

        With no upgrade asked for, every upgrade stored is covered, for each state that has it.
        """
        if upgrades is None:
            upgrades = None
        elif isinstance(upgrades, str):
            upgrades = [normalize_upgrade_id(upgrades)]
        else:
            upgrades = [normalize_upgrade_id(_) for _ in upgrades]

        # We shouldn't raise an error here - an empty list may be passed intentionally.
        # The empty set it becomes makes _apply_filters return no rows.
        if upgrades is not None and not upgrades:
            logging.getLogger(__name__).info("Empty upgrades list got passed into validate_upgrades")
            return frozenset()

        if upgrades and (invalid_upgrades := [_ for _ in upgrades if _ not in self.release.upgrades]):
            raise InvalidUpgradeForRelease(self.release, *cast(tuple[UpgradeID, ...], tuple(invalid_upgrades)))

        upgrades_of = self._upgrades_by_state(file_type, partitions)
        stored: frozenset[UpgradeID] = frozenset().union(*upgrades_of.values())
        if not stored:
            raise NoUpgradesFoundError(self.release)
        if not upgrades:
            return stored

        states = sorted(upgrades_of) if self.states is None else sorted(self.states)
        asked = cast(list[UpgradeID], upgrades)
        states_without = {
            upgrade: lacking
            for upgrade in asked
            if (lacking := [state for state in states if upgrade not in upgrades_of.get(state, ())])
        }
        if states_without:
            in_every_state = [
                upgrade for upgrade in stored if all(upgrade in upgrades_of.get(state, ()) for state in states)
            ]
            raise UpgradeNotFoundError(self.release, in_every_state, *states_without, states_without=states_without)
        return frozenset(asked)
