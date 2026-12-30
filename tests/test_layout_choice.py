"""Tests for the estimate that chooses between the bulk layout and per-building files.

Everything here is offline and reads no file: the footers are made up. The made-up state
has the shape of New York's hourly load curves: 33,600 buildings of 1.4 MB in 30 PUMAs,
stored in row groups of 64 buildings and files of 4 row groups.
"""

import random
from collections.abc import Sequence

import polars as pl
import pytest

from buildstock_fetch import layout_choice
from buildstock_fetch.bulk import PUMA_COLUMN
from buildstock_fetch.layout_choice import (
    FOOTER_FIRST_READ_BYTES,
    FOOTER_LATER_READ_BYTES,
    MERGE_GAP_BYTES,
    PIECE_BYTES,
    Connection,
    Estimate,
    FileLayout,
    LayoutChoice,
    RowGroup,
    building_filter,
    download_plan,
    estimate_bulk,
    estimate_per_building,
    measure_connection,
    per_building_is_much_faster,
    pumas_follow_building_list,
    release_building_list,
    row_groups_to_read,
    split_by_puma,
)
from tests.test_bulk import puma_by_bldg_id

RELEASE = "res_2024_amy2018_2"
MIB = 1024 * 1024

# The two connections measured for switchbox-data/buildstock-fetch#205: a server next to the
# data, and a laptop far from it.
EC2 = Connection(bytes_per_second=400e6, seconds_per_request=0.015)
LAPTOP = Connection(bytes_per_second=12e6, seconds_per_request=0.09)

PUMAS = 30
BUILDINGS_PER_PUMA = 1120
BUILDINGS_PER_ROW_GROUP = 64
ROW_GROUPS_PER_FILE = 4
COLUMNS = ["timestamp", *[f"out.{index:03d}" for index in range(138)], "bldg_id", PUMA_COLUMN, "bsf_version"]
BYTES_PER_COLUMN_AND_BUILDING = 10_000
FIVE_COLUMNS = ["timestamp", "bldg_id", "out.000", "out.001", "out.002"]


class State:
    """A made-up state in the bulk layout, and the same buildings as per-building files."""

    def __init__(self) -> None:
        rng = random.Random(0)
        ids = rng.sample(range(1, 600_000), PUMAS * BUILDINGS_PER_PUMA)
        self.by_puma = {
            f"G36{puma:06d}": sorted(ids[puma * BUILDINGS_PER_PUMA : (puma + 1) * BUILDINGS_PER_PUMA])
            for puma in range(PUMAS)
        }
        self.buildings = [(puma, bldg_id) for puma, members in self.by_puma.items() for bldg_id in members]
        self.row_groups = []
        for first in range(0, len(self.buildings), BUILDINGS_PER_ROW_GROUP):
            members = self.buildings[first : first + BUILDINGS_PER_ROW_GROUP]
            file, place_in_file = divmod(first // BUILDINGS_PER_ROW_GROUP, ROW_GROUPS_PER_FILE)
            start = 4 + place_in_file * len(COLUMNS) * BYTES_PER_COLUMN_AND_BUILDING * BUILDINGS_PER_ROW_GROUP
            columns = {}
            for name in COLUMNS:
                small = name in ("bldg_id", PUMA_COLUMN, "bsf_version")
                size = 2_000 if small else BYTES_PER_COLUMN_AND_BUILDING * len(members)
                columns[name] = (start, size)
                start += size
            self.row_groups.append(
                RowGroup(
                    file=f"part-{file:05d}.parquet",
                    footer_bytes=100_000,
                    rows=len(members) * 8760,
                    puma_min=members[0][0],
                    puma_max=members[-1][0],
                    puma_nulls=0,
                    bldg_id_min=min(bldg_id for _, bldg_id in members),
                    bldg_id_max=max(bldg_id for _, bldg_id in members),
                    columns=columns,
                )
            )
        columns, start = {}, 4
        for name in COLUMNS[:-2]:
            columns[name] = (start, 80 if name == "bldg_id" else BYTES_PER_COLUMN_AND_BUILDING)
            start += columns[name][1]
        self.per_building_file = FileLayout(size=start + 40_000, footer_bytes=40_000, columns=columns)

    def estimates(
        self, listed: Sequence[tuple[str, int]], columns: list[str] | None, connection: Connection
    ) -> tuple[Estimate, Estimate]:
        """The estimate for each layout of reading these (PUMA, building) pairs."""
        ids_by_puma: dict[str, list[int]] = {}
        for puma, bldg_id in sorted(listed):
            ids_by_puma.setdefault(puma, []).append(bldg_id)
        to_read = row_groups_to_read(self.row_groups, ids_by_puma, [], others_have_no_puma=True)
        sizes = [self.per_building_file.size] * len(listed)
        return (
            estimate_bulk(to_read, columns, connection),
            estimate_per_building(sizes, self.per_building_file, columns, connection),
        )

    def faster(self, listed: Sequence[tuple[str, int]], columns: list[str] | None, connection: Connection) -> str:
        bulk, per_building = self.estimates(listed, columns, connection)
        return "per_building" if per_building.seconds < bulk.seconds else "bulk"

    def one_puma(self, count: int) -> list[tuple[str, int]]:
        return [building for building in self.buildings if building[0] == "G36000007"][:count]

    def scattered(self, count: int) -> list[tuple[str, int]]:
        return random.Random(count).sample(self.buildings, count)


@pytest.fixture(scope="module")
def state() -> State:
    return State()


# --- Which layout the estimate picks ---


@pytest.mark.parametrize("connection", [EC2, LAPTOP], ids=["fast", "slow"])
def test_buildings_that_sit_together_are_read_from_the_bulk_layout(state: State, connection: Connection) -> None:
    listed = state.one_puma(230)

    bulk, per_building = state.estimates(listed, FIVE_COLUMNS, connection)

    assert bulk.files <= 2
    assert bulk.seconds < per_building.seconds / 5


@pytest.mark.parametrize("connection", [EC2, LAPTOP], ids=["fast", "slow"])
@pytest.mark.parametrize("columns", [FIVE_COLUMNS, None], ids=["five-columns", "all-columns"])
def test_a_few_scattered_buildings_are_read_from_per_building_files(
    state: State, connection: Connection, columns: list[str] | None
) -> None:
    listed = state.scattered(50)

    bulk, per_building = state.estimates(listed, columns, connection)

    assert per_building.files == 50
    assert bulk.files > 40  # nearly every one of the 50 is in a file of its own
    assert per_building.seconds < bulk.seconds / 1.5


def test_the_same_number_of_buildings_needs_far_more_of_the_bulk_layout_when_scattered(state: State) -> None:
    together, _ = state.estimates(state.one_puma(230), FIVE_COLUMNS, LAPTOP)
    scattered, _ = state.estimates(state.scattered(230), FIVE_COLUMNS, LAPTOP)

    assert scattered.bytes > 20 * together.bytes
    assert state.faster(state.one_puma(230), FIVE_COLUMNS, LAPTOP) == "bulk"
    assert state.faster(state.scattered(230), FIVE_COLUMNS, LAPTOP) == "per_building"


def test_the_connection_changes_the_choice_for_the_same_list(state: State) -> None:
    """A thousand scattered buildings need nearly every row group. On a fast connection that
    download is quick and the 5,000 requests of per-building files are not. On a slow one
    it is the other way round."""
    listed = state.scattered(1000)

    assert state.faster(listed, FIVE_COLUMNS, EC2) == "bulk"
    assert state.faster(listed, FIVE_COLUMNS, LAPTOP) == "per_building"


@pytest.mark.parametrize("connection", [EC2, LAPTOP], ids=["fast", "slow"])
def test_most_of_a_state_with_few_columns_is_read_from_the_bulk_layout(state: State, connection: Connection) -> None:
    assert state.faster(state.scattered(8000), FIVE_COLUMNS, connection) == "bulk"


def test_more_columns_move_the_switch_to_more_buildings(state: State) -> None:
    listed = state.scattered(3000)

    assert state.faster(listed, FIVE_COLUMNS, LAPTOP) == "bulk"
    assert state.faster(listed, None, LAPTOP) == "per_building"


# --- Which row groups a read downloads ---


def row_group(pumas: tuple[str | None, str | None], bldg_ids: tuple[int, int], puma_nulls: int | None = 0) -> RowGroup:
    return RowGroup("part-00000.parquet", 1_000, 100, pumas[0], pumas[1], puma_nulls, bldg_ids[0], bldg_ids[1], {})


def test_row_group_is_read_only_when_a_listed_building_of_its_puma_is_in_its_range() -> None:
    first = row_group(("A", "A"), (10, 50))
    second = row_group(("A", "A"), (60, 90))
    other_puma = row_group(("B", "B"), (10, 90))

    assert row_groups_to_read([first, second, other_puma], {"A": [20]}, []) == [first]
    assert row_groups_to_read([first, second, other_puma], {"A": [55]}, []) == []
    assert row_groups_to_read([first, second, other_puma], {"A": [20, 70], "B": [5]}, []) == [first, second]
    assert row_groups_to_read([first, second, other_puma], {"B": [10]}, []) == [other_puma]


def test_row_group_that_spans_two_pumas_is_read_for_either() -> None:
    spanning = row_group(("A", "B"), (10, 900))

    assert row_groups_to_read([spanning], {"A": [500]}, []) == [spanning]
    assert row_groups_to_read([spanning], {"B": [500]}, []) == [spanning]
    assert row_groups_to_read([spanning], {"C": [500]}, []) == []


def test_buildings_without_a_puma_are_looked_for_where_no_puma_is_stored() -> None:
    with_pumas = row_group(("A", "B"), (10, 900), puma_nulls=0)
    some_without = row_group(("B", "B"), (10, 900), puma_nulls=24)
    all_without = row_group((None, None), (10, 900), puma_nulls=100)

    stored = [with_pumas, some_without, all_without]
    assert row_groups_to_read(stored, {}, [500], others_have_no_puma=True) == [some_without, all_without]
    # When the folder wasn't written from bsf's building list, such a building may be anywhere.
    assert row_groups_to_read(stored, {}, [500], others_have_no_puma=False) == stored
    # A row group where no building has a PUMA holds none of a listed PUMA.
    assert row_groups_to_read(stored, {"B": [500]}, []) == [with_pumas, some_without]


def test_row_group_without_statistics_is_always_read() -> None:
    unknown = row_group((None, None), (10, 900), puma_nulls=None)

    assert row_groups_to_read([unknown], {"A": [500]}, []) == [unknown]


def test_filter_keeps_the_listed_buildings_and_no_others() -> None:
    frame = pl.DataFrame({
        "bldg_id": [1, 2, 3, 4, 5, 6],
        PUMA_COLUMN: ["A", "A", "B", "B", None, None],
    })

    def kept(keep: pl.Expr) -> list[int]:
        return frame.filter(keep)["bldg_id"].to_list()

    assert kept(building_filter({"A": [1], "B": [4]}, [])) == [1, 4]
    assert kept(building_filter({"A": [1, 3]}, [])) == [1]  # 3 is listed under the wrong PUMA
    assert kept(building_filter({"A": [2]}, [5, 3], others_have_no_puma=True)) == [2, 5]
    assert kept(building_filter({"A": [2]}, [5, 3], others_have_no_puma=False)) == [2, 3, 5]
    assert kept(building_filter({}, [])) == []


def test_filter_for_thousands_of_pumas_can_be_built_and_run() -> None:
    ids_by_puma = {f"P{index:05d}": [index] for index in range(3000)}
    frame = pl.DataFrame({"bldg_id": [7, 8, 2999], PUMA_COLUMN: ["P00007", "P00007", "P02999"]})

    assert frame.filter(building_filter(ids_by_puma, []))["bldg_id"].to_list() == [7, 2999]


# --- Finding buildings in bsf's building list ---


def test_buildings_are_split_by_the_puma_the_building_list_gives_them() -> None:
    building_list = release_building_list(RELEASE)
    assert building_list is not None
    ri = puma_by_bldg_id(RELEASE, "RI")
    ny = puma_by_bldg_id(RELEASE, "NY")
    in_ri, in_ny = sorted(ri)[:20], sorted(ny)[:3]
    not_a_building = max(building_list["bldg_id"]) + 1

    by_puma, others = split_by_puma([*in_ri, *in_ny, not_a_building], "RI", building_list)

    assert by_puma == {
        puma: sorted(bldg_id for bldg_id in in_ri if ri[bldg_id] == puma) for puma in sorted({ri[b] for b in in_ri})
    }
    # Buildings of another state, and ones the list doesn't have, are kept: they are only looked for differently.
    assert others == sorted([*in_ny, not_a_building])


def test_without_a_building_list_no_puma_is_known() -> None:
    assert split_by_puma([3, 1, 2, 2], "RI", None) == ({}, [1, 2, 3])


def test_bulk_file_follows_the_building_list_when_its_pumas_match() -> None:
    building_list = release_building_list(RELEASE)
    ri = puma_by_bldg_id(RELEASE, "RI")
    in_ri = sorted(ri)[:5]
    in_ny = sorted(puma_by_bldg_id(RELEASE, "NY"))[0]

    def stored(pumas: list[str | None], bldg_ids: list[int] = in_ri) -> pl.DataFrame:
        return pl.DataFrame({"bldg_id": bldg_ids, PUMA_COLUMN: pumas}, schema_overrides={PUMA_COLUMN: pl.String})

    assert pumas_follow_building_list(stored([ri[bldg_id] for bldg_id in in_ri]), "RI", building_list)
    # A building of another state has no PUMA in this state's files.
    assert pumas_follow_building_list(stored([None], [in_ny]), "RI", building_list)
    assert not pumas_follow_building_list(stored(["made-up"] * 5), "RI", building_list)
    assert not pumas_follow_building_list(stored([None] * 5), "RI", building_list)
    assert not pumas_follow_building_list(stored([ri[bldg_id] for bldg_id in in_ri]), "RI", None)


# --- Bytes and requests ---


def test_nearby_parts_are_downloaded_in_one_request_gap_included() -> None:
    assert download_plan([(0, 100), (100 + MERGE_GAP_BYTES, 50)]) == (150 + MERGE_GAP_BYTES, 1)
    assert download_plan([(0, 100), (101 + MERGE_GAP_BYTES, 50)]) == (150, 2)
    assert download_plan([(5000, 10), (0, 100)]) == (5010, 1)
    assert download_plan([]) == (0, 0)


def test_a_long_range_is_downloaded_in_pieces() -> None:
    assert download_plan([(0, PIECE_BYTES)]) == (PIECE_BYTES, 1)
    assert download_plan([(0, PIECE_BYTES + 1)]) == (PIECE_BYTES + 1, 2)
    assert download_plan([(0, 4 * MIB), (4 * MIB, 4 * MIB), (8 * MIB, 4 * MIB)]) == (12 * MIB, 2)


def test_per_building_estimate_counts_the_selected_columns_and_the_requests_of_each_file(state: State) -> None:
    file = state.per_building_file
    connection = Connection(bytes_per_second=1e6, seconds_per_request=0.1)

    all_columns = estimate_per_building([file.size] * 100, file, None, connection)
    # Each file: its size, the end of the file, the rest of its 40 kB footer, and its data in one request.
    # For the first file more of the end is read, so its footer takes one request.
    assert all_columns.requests == 100 * 4 - 1
    assert all_columns.bytes == pytest.approx(100 * (file.size + FOOTER_LATER_READ_BYTES), rel=0.02)
    assert all_columns.seconds == pytest.approx(all_columns.bytes / 1e6 + 399 / 10 * 0.1)

    # timestamp and the three columns after it are next to each other; bldg_id is more than 1 MiB further on.
    five = estimate_per_building([file.size] * 100, file, FIVE_COLUMNS, connection)
    assert five.requests == 100 * 5 - 1
    assert five.bytes < all_columns.bytes / 5

    # Columns in the middle are within 1 MiB of bldg_id, so everything between them is downloaded too.
    middle = estimate_per_building([file.size] * 100, file, ["out.060", "out.061"], connection)
    assert middle.requests == 100 * 4 - 1
    assert middle.bytes > all_columns.bytes / 2

    # A footer that fits in the 16 KiB read at the end of a file saves a request per file.
    short_footer = FileLayout(file.size, 10_000, file.columns)
    assert estimate_per_building([file.size] * 100, short_footer, None, connection).requests == 100 * 3


def test_reading_one_file_takes_the_time_of_its_requests_in_a_row(state: State) -> None:
    file = state.per_building_file
    connection = Connection(bytes_per_second=1e12, seconds_per_request=0.1)

    one = estimate_per_building([file.size], file, None, connection)

    # Its size, its footer, its data: each waits for the one before.
    assert one.requests == 3
    assert one.seconds == pytest.approx(0.3, abs=0.01)
    assert estimate_per_building([], file, None, connection).seconds == 0


def test_bulk_estimate_counts_whole_row_groups_for_the_selected_columns(state: State) -> None:
    connection = Connection(bytes_per_second=1e6, seconds_per_request=0.1)
    one_row_group = state.row_groups[:1]
    whole = sum(size for _, size in one_row_group[0].columns.values())

    all_columns = estimate_bulk(one_row_group, None, connection)
    five = estimate_bulk(one_row_group, FIVE_COLUMNS, connection)

    assert all_columns.files == 1
    assert all_columns.bytes == pytest.approx(whole + FOOTER_FIRST_READ_BYTES + 100_000)
    # Its size, the end of the file, the footer, and the row group in pieces of 8 MiB.
    assert all_columns.requests == 3 + -(-whole // PIECE_BYTES)
    assert five.bytes < all_columns.bytes / 20
    assert estimate_bulk([], None, connection) == Estimate("bulk", 0, 0, 0, 0.0)


def test_bulk_estimate_counts_the_two_columns_the_filter_reads(state: State) -> None:
    connection = Connection(bytes_per_second=1e6, seconds_per_request=0.1)
    one_row_group = state.row_groups[:1]
    columns = one_row_group[0].columns

    only_timestamp = estimate_bulk(one_row_group, ["timestamp"], connection)

    # bldg_id and in.puma are next to each other, far from timestamp: one more request, and their bytes.
    filter_bytes = columns["bldg_id"][1] + columns[PUMA_COLUMN][1]
    assert only_timestamp.bytes == columns["timestamp"][1] + filter_bytes + FOOTER_FIRST_READ_BYTES + 100_000
    assert only_timestamp.requests == 3 + 2


def test_estimates_are_described_with_what_they_are_made_of() -> None:
    bulk = Estimate("bulk", files=2, requests=20, bytes=14_000_000, seconds=1.5)
    per_building = Estimate("per_building", files=230, requests=1150, bytes=33_000_000, seconds=13.1)
    choice = LayoutChoice(
        "load_curve_hourly",
        "NY",
        "0",
        "bulk",
        "It has the lower estimate for these 230 buildings.",
        230,
        bulk,
        per_building,
    )

    assert choice.describe() == (
        "load_curve_hourly, NY, upgrade 0: reading the bulk layout. "
        "It has the lower estimate for these 230 buildings. "
        "Bulk layout: about 2 s (2 files, 20 requests, 14 MB). "
        "Per-building files: about 13 s (230 files, 1,150 requests, 33 MB)."
    )


# --- The warning, and measuring the connection ---


def test_per_building_files_are_much_faster_at_half_the_time_and_30_seconds_saved() -> None:
    def seconds(bulk: float, per_building: float) -> bool:
        return per_building_is_much_faster(
            Estimate("bulk", 1, 1, 1, bulk), Estimate("per_building", 1, 1, 1, per_building)
        )

    assert seconds(bulk=100, per_building=40)
    assert not seconds(bulk=100, per_building=60)  # not half the time
    assert not seconds(bulk=40, per_building=11)  # under 30 seconds saved
    assert seconds(bulk=40, per_building=9)
    assert not seconds(bulk=10, per_building=100)


def test_measuring_reads_a_few_small_parts_of_the_file() -> None:
    asked: list[tuple[int, int]] = []

    def read_range(start: int, length: int) -> bytes:
        asked.append((start, length))
        return b"x" * length

    connection = measure_connection(read_range, file_size=100 * MIB, is_remote=True)

    assert sum(length for _, length in asked) <= 9 * MIB
    assert max(start + length for start, length in asked) <= 100 * MIB
    # An instant answer is not believed: the result stays within what Polars has been seen to do.
    assert connection.bytes_per_second == layout_choice.FASTEST_BYTES_PER_SECOND
    assert connection.seconds_per_request == layout_choice.SHORTEST_SECONDS_PER_REQUEST


def test_measuring_a_small_file_stays_inside_it() -> None:
    asked: list[tuple[int, int]] = []

    def read_range(start: int, length: int) -> bytes:
        asked.append((start, length))
        return b"x" * length

    measure_connection(read_range, file_size=500, is_remote=False)

    assert asked
    assert all(start + length <= 500 for start, length in asked)


def test_measured_speed_follows_how_long_the_downloads_take(monkeypatch: pytest.MonkeyPatch) -> None:
    """A clock that the downloads move forward: 0.1 s per request, and 1 s per MiB."""
    now = [0.0]
    monkeypatch.setattr(layout_choice.time, "perf_counter", lambda: now[0])
    # One thread, so the pretend clock adds the downloads up in a known order.
    monkeypatch.setattr(layout_choice, "_SPEED_TEST_PARTS", 1)

    def read_range(start: int, length: int) -> bytes:
        now[0] += 0.1 + length / MIB
        return b"x" * length

    connection = measure_connection(read_range, file_size=100 * MIB, is_remote=True)

    assert connection.seconds_per_request == pytest.approx(0.1, rel=0.02)
    assert connection.bytes_per_second == pytest.approx(MIB, rel=0.02)
