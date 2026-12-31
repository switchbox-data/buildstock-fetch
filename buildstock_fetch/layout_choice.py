"""Deciding which layout of load curves is faster to read for a list of buildings.

Load curves can be stored one file per building, or in the bulk layout (see `bulk.py`).
Neither is faster for every read:

- Per-building files cost a few requests per building, however the buildings are spread.
- The bulk layout costs few requests, but a row group is downloaded whole. A list of
  buildings that sit together in a few PUMAs needs a few row groups. The same number of
  buildings scattered across the state needs almost all of them.

So the reader estimates, for the buildings being asked for:

    seconds = bytes to download / download speed + requests / requests at once * seconds per request

once for each layout, and reads the layout with the lower estimate. The bytes and the
requests are worked out from the file footers, with the rules Polars itself follows: which
row groups it skips, which byte ranges it joins into one request, and how it splits a long
range. So no data is downloaded to decide.

The estimate is of the downloading. Polars only decompresses the rows that pass the
filter, which are the same rows in both layouts, so that work doesn't change the choice.
"""

import math
import time
from bisect import bisect_left
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from statistics import median
from typing import Any

import polars as pl

from buildstock_fetch.bulk import BSF_VERSION_COLUMN, PUMA_COLUMN, Layout
from buildstock_fetch.constants import METADATA_DIR
from buildstock_fetch.releases import RELEASES
from buildstock_fetch.types import ReleaseKey

__all__ = [
    "Connection",
    "Estimate",
    "FileLayout",
    "LayoutChoice",
    "RowGroup",
    "building_filter",
    "download_plan",
    "estimate_bulk",
    "estimate_per_building",
    "file_layout",
    "measure_connection",
    "per_building_is_much_faster",
    "pumas_follow_building_list",
    "release_building_list",
    "row_group_stats",
    "row_groups_to_read",
    "split_by_puma",
]

BULK_ONLY_COLUMNS = (PUMA_COLUMN, BSF_VERSION_COLUMN)

# How Polars 1.43 downloads Parquet from S3. Each was read off the requests it made to a
# fake S3 server, for both layouts, with 5 columns and with all of them.
MERGE_GAP_BYTES = 1024 * 1024
"""Two parts of a file that are this close are downloaded in one request, gap included."""
PIECE_BYTES = 8 * 1024 * 1024
"""A longer range is downloaded in requests of about this size."""
FOOTER_FIRST_READ_BYTES = 64 * 1024
"""The end of the first file of a scan that is read to find its footer. A longer footer takes a second request."""
FOOTER_LATER_READ_BYTES = 16 * 1024
"""The same for every other file of the scan. The footer of a per-building file bsf downloads is 42 kB, so it takes two."""
_FOOTER_TAIL_BYTES = 8
"""The length of the footer and the letters "PAR1", which end every Parquet file."""
REQUESTS_AT_ONCE = 10
"""About how many requests are under way at a time. With this, the estimate was within a
tenth of two reads of per-building files from S3: 120 files with 5 columns took 6.8 s, and
60 files with all columns took 10.3 s."""

# Limits on what is measured, so that one odd measurement can't decide a read.
FASTEST_BYTES_PER_SECOND = 400e6
"""Reading the bulk layout from S3 on EC2 reached 300 to 500 MB per second (switchbox-data/buildstock-fetch#199)."""
SHORTEST_SECONDS_PER_REQUEST = 0.0004
"""On a disk, opening a per-building file and reading 5 columns took Polars 0.2 ms, the time of 5 "requests" at 10 at once."""

# Per-building files are worth pointing out when they would take less than half the time
# of the bulk layout and save at least this many seconds (switchbox-data/buildstock-fetch#199).
WARN_WHEN_SECONDS_SAVED = 30.0
WARN_WHEN_SHARE_OF_TIME = 0.5

_SPEED_TEST_PARTS = 8
_SPEED_TEST_PART_BYTES = 1024 * 1024
_REQUEST_TEST_BYTES = 1024
_REQUEST_TESTS = 3


@dataclass(frozen=True)
class Connection:
    """How fast data arrives from where the load curves are stored."""

    bytes_per_second: float
    seconds_per_request: float


@dataclass(frozen=True)
class RowGroup:
    """What a bulk file's footer says about one of its row groups."""

    file: str
    footer_bytes: int
    """The size of the footer of the file this row group is in."""
    rows: int
    puma_min: str | None
    puma_max: str | None
    puma_nulls: int | None
    """How many rows have no PUMA. None when the footer doesn't say."""
    bldg_id_min: int | None
    bldg_id_max: int | None
    columns: Mapping[str, tuple[int, int]]
    """Where each column of this row group is in the file: the byte it starts at, and its compressed size."""
    index: int = 0
    """Its position among the row groups of its file, counted from 0."""


@dataclass(frozen=True)
class FileLayout:
    """Where the columns of a per-building file are, from its footer."""

    size: int
    footer_bytes: int
    columns: Mapping[str, tuple[int, int]]
    """Where each column is in the file: the byte it starts at, and its compressed size."""


@dataclass(frozen=True)
class Estimate:
    """How long downloading one layout is expected to take for a read, and what that is made of."""

    layout: Layout
    files: int
    requests: int
    bytes: int
    seconds: float

    def describe(self) -> str:
        return f"about {_duration(self.seconds)} ({self.files:,} files, {self.requests:,} requests, {self.bytes / 1e6:,.0f} MB)"


@dataclass(frozen=True)
class LayoutChoice:
    """Which layout was read for one file type, state and upgrade, and why."""

    file_type: str
    state: str
    upgrade: str
    layout: Layout
    reason: str
    buildings: int | None = None
    """How many buildings were asked for here. None when the read was not for a list of buildings."""
    bulk: Estimate | None = None
    per_building: Estimate | None = None

    def describe(self) -> str:
        name = "the bulk layout" if self.layout == "bulk" else "per-building files"
        text = f"{self.file_type}, {self.state}, upgrade {int(self.upgrade)}: reading {name}. {self.reason}"
        for label, estimate in (("Bulk layout", self.bulk), ("Per-building files", self.per_building)):
            if estimate is not None:
                text += f" {label}: {estimate.describe()}."
        return text


def row_group_stats(metadata: Any, file: str) -> list[RowGroup]:
    """Read the row groups of one bulk file from its footer (a pyarrow `FileMetaData`)."""
    names: list[str] = metadata.schema.names
    puma_index = names.index(PUMA_COLUMN) if PUMA_COLUMN in names else None
    bldg_id_index = names.index("bldg_id") if "bldg_id" in names else None
    row_groups = []
    for index in range(metadata.num_row_groups):
        row_group = metadata.row_group(index)
        puma_min, puma_max, puma_nulls = _statistics(row_group, puma_index)
        bldg_id_min, bldg_id_max, _ = _statistics(row_group, bldg_id_index)
        row_groups.append(
            RowGroup(
                file=file,
                footer_bytes=metadata.serialized_size,
                rows=row_group.num_rows,
                puma_min=puma_min,
                puma_max=puma_max,
                puma_nulls=puma_nulls,
                bldg_id_min=bldg_id_min,
                bldg_id_max=bldg_id_max,
                columns=_column_positions(row_group, names),
                index=index,
            )
        )
    return row_groups


def file_layout(metadata: Any, size: int) -> FileLayout:
    """Read where the columns of a per-building file are from its footer (a pyarrow `FileMetaData`)."""
    names: list[str] = metadata.schema.names
    columns: dict[str, tuple[int, int]] = {}
    for index in range(metadata.num_row_groups):
        for name, (start, length) in _column_positions(metadata.row_group(index), names).items():
            # bsf writes one row group per building. With more, a column is taken to run from its first part on.
            first, so_far = columns.get(name, (start, 0))
            columns[name] = (min(first, start), so_far + length)
    return FileLayout(size, metadata.serialized_size, columns)


def _column_positions(row_group: Any, names: Sequence[str]) -> dict[str, tuple[int, int]]:
    positions = {}
    for index, name in enumerate(names):
        column = row_group.column(index)
        # A column starts at its dictionary page when it has one, which comes before its data pages.
        starts = [column.data_page_offset]
        if column.has_dictionary_page and column.dictionary_page_offset:
            starts.append(column.dictionary_page_offset)
        positions[name] = (min(starts), column.total_compressed_size)
    return positions


def _statistics(row_group: Any, column: int | None) -> tuple[Any, Any, int | None]:
    """The smallest value, the largest value and the number of nulls of a column, each None when not recorded."""
    if column is None:
        return None, None, None
    statistics = row_group.column(column).statistics
    if statistics is None:
        return None, None, None
    smallest, largest = (statistics.min, statistics.max) if statistics.has_min_max else (None, None)
    return smallest, largest, statistics.null_count if statistics.has_null_count else None


def release_building_list(release: ReleaseKey) -> pl.DataFrame | None:
    """The state and PUMA of every building of a release, from the building list that ships with bsf.

    Returns the columns `bldg_id`, `state` and `puma`, one row per building. A building
    listed in more than one state or PUMA is left out, because where it is isn't known:
    that is the case for the ComStock releases that list a building once per county.
    Returns None when bsf has no building list for the release.
    """
    release_obj = RELEASES[release]
    folder = (
        METADATA_DIR
        / f"product={release_obj.product}"
        / f"release_year={release_obj.year}"
        / f"weather_file={release_obj.weather}"
        / f"release_version={release_obj.version}"
    )
    if not folder.exists():
        return None
    listed = pl.scan_parquet(str(folder / "**" / "*.parquet"), hive_partitioning=True)
    places = listed.select(pl.col("bldg_id").cast(pl.Int64), pl.col("state").cast(pl.String), "puma").unique()
    return places.filter(pl.len().over("bldg_id") == 1).collect()


def split_by_puma(
    bldg_ids: Iterable[int], state: str, building_list: pl.DataFrame | None
) -> tuple[dict[str, list[int]], list[int]]:
    """Split a list of buildings into the ones the building list puts in a PUMA of this state, and the rest.

    Returns the listed buildings of each of the state's PUMAs, sorted, and the other listed
    buildings, sorted: the ones the building list puts in another state, has no PUMA for,
    or doesn't have at all. Without a building list, every building is in the second group.
    """
    ids = pl.DataFrame({"bldg_id": sorted(set(bldg_ids))}, schema={"bldg_id": pl.Int64})
    if building_list is None:
        return {}, ids["bldg_id"].to_list()
    placed = ids.join(building_list, on="bldg_id", how="left")
    here = (pl.col("state") == state) & pl.col("puma").is_not_null()
    by_puma = placed.filter(here).group_by("puma").agg(pl.col("bldg_id").sort()).sort("puma")
    others = placed.filter(here.fill_null(False).not_())["bldg_id"].sort().to_list()
    return dict(zip(by_puma["puma"].to_list(), by_puma["bldg_id"].to_list(), strict=True)), others


def pumas_follow_building_list(stored: pl.DataFrame, state: str, building_list: pl.DataFrame | None) -> bool:
    """Whether buildings in a bulk file have the PUMA that bsf's building list gives them.

    Args:
        stored: The `bldg_id` and `in.puma` of some rows of the bulk file.
        state: The state the bulk file is for.
        building_list: See `release_building_list`.

    bsf writes a building in the PUMA the building list gives it for this state, and
    without a PUMA when the list has none. Only then can buildings be found by PUMA. A bulk
    folder written with other PUMAs, by `write_bulk_load_curves`, has to be filtered by
    building ID alone.
    """
    if building_list is None:
        return False
    expected = building_list.filter(pl.col("state") == state).select("bldg_id", pl.col("puma").alias("expected"))
    compared = (
        stored.select(pl.col("bldg_id").cast(pl.Int64), PUMA_COLUMN).unique().join(expected, on="bldg_id", how="left")
    )
    return bool(compared.select(pl.col(PUMA_COLUMN).eq_missing(pl.col("expected")).all()).item())


def building_filter(
    ids_by_puma: Mapping[str, Sequence[int]], other_ids: Sequence[int], others_have_no_puma: bool = False
) -> pl.Expr:
    """The filter that keeps the listed buildings when reading the bulk layout.

    Args:
        ids_by_puma: The listed buildings whose PUMA is known, by PUMA.
        other_ids: The other listed buildings.
        others_have_no_puma: Whether the other buildings, if stored, are stored without a
            PUMA. True for a bulk folder that follows bsf's building list.

    It is written as "this PUMA and these buildings, or that PUMA and those buildings",
    not as one long list of buildings. Polars decides from a row group's smallest and
    largest values whether to skip it. Building IDs alone are spread over the whole range
    in every PUMA, so almost no row group could be skipped. Tied to their PUMA, most can.
    """
    terms = [(pl.col(PUMA_COLUMN) == puma) & pl.col("bldg_id").is_in(list(ids)) for puma, ids in ids_by_puma.items()]
    if other_ids:
        others = pl.col("bldg_id").is_in(list(other_ids))
        terms.append(pl.col(PUMA_COLUMN).is_null() & others if others_have_no_puma else others)
    if not terms:
        return pl.col("bldg_id").is_in([])
    return _any_of(terms)


def _any_of(terms: Sequence[pl.Expr]) -> pl.Expr:
    """Join with "or", as a balanced tree, so a filter over thousands of PUMAs doesn't nest thousands deep."""
    if len(terms) == 1:
        return terms[0]
    middle = len(terms) // 2
    return _any_of(terms[:middle]) | _any_of(terms[middle:])


def row_groups_to_read(
    row_groups: Iterable[RowGroup],
    ids_by_puma: Mapping[str, Sequence[int]],
    other_ids: Sequence[int],
    others_have_no_puma: bool = False,
) -> list[RowGroup]:
    """The row groups Polars downloads when it reads the bulk layout with `building_filter`.

    Polars skips a row group when the footer shows the filter can't match: for every listed
    PUMA, either the PUMA is outside the row group's range of PUMAs, or none of that PUMA's
    listed buildings is inside its range of building IDs. This applies the same rule. It
    was checked against Polars for one PUMA, several PUMAs and random lists.

    A row group that spans two PUMAs has a wide range of building IDs, so it is usually
    read when either PUMA is listed, whether or not it holds a listed building.
    """
    pumas = list(ids_by_puma)
    kept = []
    for row_group in row_groups:
        others_may_be_here = _any_in_range(other_ids, row_group) and not (
            others_have_no_puma and row_group.puma_nulls == 0
        )
        if others_may_be_here or _may_hold(row_group, pumas, ids_by_puma):
            kept.append(row_group)
    return kept


def _may_hold(row_group: RowGroup, pumas: Sequence[str], ids_by_puma: Mapping[str, Sequence[int]]) -> bool:
    if row_group.puma_min is None or row_group.puma_max is None:
        if row_group.puma_nulls == row_group.rows:
            # No row here has a PUMA, so none is in a listed PUMA.
            return False
        # No statistics: Polars can't rule anything out by PUMA.
        return any(_any_in_range(ids, row_group) for ids in ids_by_puma.values())
    start = bisect_left(pumas, row_group.puma_min)
    for puma in pumas[start:]:
        if puma > row_group.puma_max:
            break
        if _any_in_range(ids_by_puma[puma], row_group):
            return True
    return False


def _any_in_range(sorted_ids: Sequence[int], row_group: RowGroup) -> bool:
    if not sorted_ids:
        return False
    if row_group.bldg_id_min is None or row_group.bldg_id_max is None:
        return True
    position = bisect_left(sorted_ids, row_group.bldg_id_min)
    return position < len(sorted_ids) and sorted_ids[position] <= row_group.bldg_id_max


def download_plan(parts: Iterable[tuple[int, int]]) -> tuple[int, int]:
    """The bytes and the requests it takes Polars to download some parts of one file.

    Args:
        parts: The byte each part starts at, and its size.

    Polars joins parts that are within MERGE_GAP_BYTES of each other into one range, and
    downloads the gap between them too. It splits a range into requests of about PIECE_BYTES.
    """
    ranges: list[list[int]] = []
    for start, size in sorted(parts):
        if ranges and start - ranges[-1][1] <= MERGE_GAP_BYTES:
            ranges[-1][1] = max(ranges[-1][1], start + size)
        else:
            ranges.append([start, start + size])
    sizes = [end - start for start, end in ranges]
    return sum(sizes), sum(max(1, math.ceil(size / PIECE_BYTES)) for size in sizes)


def _opening(footer_bytes: int, first: bool) -> tuple[int, int]:
    """The bytes and the requests it takes Polars to open a file, before it reads any data.

    It asks for the file's size and reads the end of the file. When the footer is longer
    than what it read, it reads again.
    """
    read = FOOTER_FIRST_READ_BYTES if first else FOOTER_LATER_READ_BYTES
    again = footer_bytes + _FOOTER_TAIL_BYTES > read
    return read + (footer_bytes if again else 0), 3 if again else 2


def estimate_bulk(
    row_groups_read: Sequence[RowGroup], columns: Collection[str] | None, connection: Connection
) -> Estimate:
    """Estimate a read of the bulk layout that downloads these row groups.

    Args:
        row_groups_read: The row groups the read downloads. See `row_groups_to_read`.
        columns: The columns the caller selects. None for all of them. The two columns
            the filter needs are always counted.
        connection: The download speed and the time per request.
    """
    wanted = None if columns is None else {*columns, PUMA_COLUMN, "bldg_id"}
    by_file: dict[str, list[RowGroup]] = {}
    for row_group in row_groups_read:
        by_file.setdefault(row_group.file, []).append(row_group)
    size = requests = in_a_row = 0
    for index, row_groups in enumerate(by_file.values()):
        open_bytes, open_requests = _opening(row_groups[0].footer_bytes, first=index == 0)
        size += open_bytes
        requests += open_requests
        in_a_row = max(in_a_row, open_requests + 1)
        # Each row group is downloaded on its own, even when the next one follows it in the file.
        for row_group in row_groups:
            parts = [position for name, position in row_group.columns.items() if wanted is None or name in wanted]
            data_bytes, data_requests = download_plan(parts)
            size += data_bytes
            requests += data_requests
    return Estimate("bulk", len(by_file), requests, size, _seconds(size, requests, in_a_row, connection))


def estimate_per_building(
    file_sizes: Collection[int], sample: FileLayout, columns: Collection[str] | None, connection: Connection
) -> Estimate:
    """Estimate a read of per-building files, one for each building.

    Args:
        file_sizes: The size in bytes of each file to read.
        sample: The footer of one of the files. The others are taken to be laid out
            the same way, each in proportion to its size.
        columns: The columns the caller selects. None for all of them. `bldg_id` is
            always counted, because the read filters on it.
        connection: The download speed and the time per request.
    """
    if not file_sizes:
        return Estimate("per_building", 0, 0, 0, 0.0)
    wanted = None if columns is None else {*columns, "bldg_id"}
    parts = [position for name, position in sample.columns.items() if wanted is None or name in wanted]
    data_bytes, data_requests = download_plan(parts)
    first_bytes, first_requests = _opening(sample.footer_bytes, first=True)
    later_bytes, later_requests = _opening(sample.footer_bytes, first=False)
    later = len(file_sizes) - 1
    share = data_bytes / sample.size if sample.size else 1.0
    size = round(sum(file_sizes) * share) + first_bytes + later * later_bytes
    requests = len(file_sizes) * data_requests + first_requests + later * later_requests
    in_a_row = (later_requests if later else first_requests) + 1
    return Estimate("per_building", len(file_sizes), requests, size, _seconds(size, requests, in_a_row, connection))


def per_building_is_much_faster(bulk: Estimate, per_building: Estimate) -> bool:
    """Whether per-building files would take less than half the time of the bulk layout and save 30 seconds or more."""
    return (
        per_building.seconds < bulk.seconds * WARN_WHEN_SHARE_OF_TIME
        and bulk.seconds - per_building.seconds >= WARN_WHEN_SECONDS_SAVED
    )


def measure_connection(read_range: Callable[[int, int], bytes], file_size: int, is_remote: bool) -> Connection:
    """Time a few small downloads from one file to find the download speed and the time per request.

    Args:
        read_range: Downloads `length` bytes of the file starting at `start`, in one request.
        file_size: The size of the file in bytes.
        is_remote: Whether the file is in S3, not on a disk.

    The time per request is the middle one of three small requests made one after the other.
    The download speed comes from eight requests of up to 1 MiB made at the same time. Eight
    small requests are made first, to open the connections. Both results stay within
    FASTEST_BYTES_PER_SECOND (for S3) and SHORTEST_SECONDS_PER_REQUEST.
    """
    small = min(_REQUEST_TEST_BYTES, file_size)
    # Opening a connection takes several requests' time. Open the ones the speed test will
    # use first, so that neither measurement includes it.
    with ThreadPoolExecutor(_SPEED_TEST_PARTS) as executor:
        list(executor.map(lambda _: read_range(0, small), range(_SPEED_TEST_PARTS)))
    request_times = []
    for _ in range(_REQUEST_TESTS):
        started = time.perf_counter()
        read_range(0, small)
        request_times.append(time.perf_counter() - started)
    seconds_per_request = median(request_times)

    part = min(_SPEED_TEST_PART_BYTES, file_size // _SPEED_TEST_PARTS)
    bytes_per_second = FASTEST_BYTES_PER_SECOND
    if part > 0:
        started = time.perf_counter()
        with ThreadPoolExecutor(_SPEED_TEST_PARTS) as executor:
            downloaded = sum(executor.map(lambda index: len(read_range(index * part, part)), range(_SPEED_TEST_PARTS)))
        # The requests ran side by side, so together they waited for one request's worth of time.
        downloading = time.perf_counter() - started - seconds_per_request
        if downloading > 0:
            bytes_per_second = downloaded / downloading
    if is_remote:
        bytes_per_second = min(bytes_per_second, FASTEST_BYTES_PER_SECOND)
    return Connection(bytes_per_second, max(seconds_per_request, SHORTEST_SECONDS_PER_REQUEST))


def _seconds(size: int, requests: int, in_a_row: int, connection: Connection) -> float:
    """The time to download `size` bytes in `requests` requests, of which `in_a_row` wait for one another.

    Requests run REQUESTS_AT_ONCE at a time. But reading one file takes a few requests that
    each need the answer of the one before, so even one file takes that many requests' time.
    """
    if requests == 0:
        return 0.0
    waiting = max(requests / REQUESTS_AT_ONCE, in_a_row) * connection.seconds_per_request
    return size / connection.bytes_per_second + waiting


def _duration(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds:.2g} s"
    if seconds < 90:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.0f} min"
