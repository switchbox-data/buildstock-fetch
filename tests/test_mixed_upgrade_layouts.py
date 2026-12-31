"""Tests for MixedUpgradeScenario on load curves stored in either layout, on disk and in S3.

The load curves are made up: a few hourly rows for each of 20 real Rhode Island buildings,
at baseline (upgrade 0) and at upgrade 2. A building's values differ between the two
upgrades, so a test can tell which upgrade a row was read from. The tests need no network:
the S3 ones run against the fake S3 server of conftest.py.

Before a read, the scenario checks that every one of its states has baseline and the
upgrade stored. The tests of that check use a second state, Connecticut.

The second half of the file is about buildings that have a load curve at baseline and none
at the upgrade: they are left out of the scenario before upgrades are assigned.

The last tests are about which buildings a scenario holds when no sample is asked for: the
ones in the baseline metadata of every state of the scenario.
"""

import logging
import shutil
from collections.abc import Collection
from pathlib import Path
from typing import Any, Literal

import polars as pl
import pytest

from buildstock_fetch.bulk import convert_load_curves
from buildstock_fetch.mixed_upgrade import (
    BaselineMetadataNotFoundError,
    MixedUpgradeScenario,
    NoCompleteBuildingsError,
    ScenarioDataNotFoundError,
)
from tests.test_bulk import (
    RELEASE,
    ROWS,
    SMALL_SIZES,
    STATE,
    building_frame,
    puma_by_bldg_id,
    write_metadata,
    write_per_building,
)

BUILDINGS = 20
OTHER_STATE = "CT"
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


def write_data(
    data_path: Path, bldg_ids: list[int], stored: Stored, without: Collection[int] = (), state: str = STATE
) -> Path:
    """Write the metadata of the buildings of a state and their hourly load curves at both upgrades.

    Args:
        stored: The layout or layouts the load curves are stored in.
        without: Buildings that get no load curve at upgrade 2, in either layout.
    """
    release_dir = data_path / RELEASE
    for upgrade in (0, UPGRADE):
        folder = release_dir / "load_curve_hourly" / f"state={state}" / f"upgrade={upgrade:02d}"
        folder.mkdir(parents=True)
        for bldg_id in bldg_ids:
            if upgrade == 0 or bldg_id not in without:
                load_curve(bldg_id, upgrade).write_parquet(folder / f"{bldg_id}-{upgrade}.parquet")
        write_metadata(release_dir, bldg_ids, state=state, upgrade=f"{upgrade:02d}")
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


def scenario(data_path: Path | str, **options: Any) -> MixedUpgradeScenario:
    """The scenario over a data folder. The same buildings adopt in the same years every time.

    Args:
        options: Arguments of MixedUpgradeScenario to add or to change, such as `load_curve_type`.
    """
    arguments: dict[str, Any] = {"states": STATE, "random": 42, "scenario": SCENARIO} | options
    return MixedUpgradeScenario(data_path, "test", RELEASE, **arguments)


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


def buildings_by_year(rows: pl.DataFrame) -> dict[int, set[int]]:
    """The buildings that have rows in each year of a read."""
    by_year = rows.group_by("year").agg(pl.col("bldg_id").unique()).sort("year")
    return {year: set(buildings) for year, buildings in by_year.iter_rows()}


def assignment(rows: pl.DataFrame) -> dict[int, dict[int, int]]:
    """The upgrade each building is on in each year of a read, in the shape of `materialized_scenario`."""
    found: dict[int, dict[int, int]] = {}
    for year, bldg_id, upgrade in rows.select("year", "bldg_id", "upgrade_id").unique().iter_rows():
        assert bldg_id not in found.setdefault(year, {}), "a building is on two upgrades in one year"
        found[year][bldg_id] = upgrade
    return found


def add_weights(data_path: Path, weight_of: dict[int, float]) -> None:
    """Give every metadata file a `weight` column, which NREL's metadata has and the made-up one lacks."""
    for path in sorted((data_path / RELEASE / "metadata").rglob("*.parquet")):
        metadata = pl.read_parquet(path, hive_partitioning=False)
        weights = pl.col("bldg_id").replace_strict(weight_of, return_dtype=pl.Float64).alias("weight")
        metadata.with_columns(weights).write_parquet(path)


def weight_by_state(metadata: pl.DataFrame) -> dict[tuple[int, str], float]:
    """The sum of `weight` for each year and state of a metadata read."""
    sums = metadata.group_by("year", "state").agg(pl.col("weight").sum())
    return {(year, state): weight for year, state, weight in sums.iter_rows()}


def logged(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    """What bsf logged. Other libraries are left out: a download test that ran earlier can log a late asyncio error here."""
    return [record for record in caplog.records if record.name.startswith("buildstock_fetch")]


@pytest.fixture(scope="module")
def bldg_ids() -> list[int]:
    return sorted(puma_by_bldg_id(RELEASE, STATE))[:BUILDINGS]


@pytest.fixture(scope="module")
def ct_bldg_ids() -> list[int]:
    """Ten Connecticut buildings, for scenarios over two states."""
    return sorted(puma_by_bldg_id(RELEASE, OTHER_STATE))[:10]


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
    assert not logged(caplog)


@pytest.mark.parametrize("in_s3", [False, True], ids=["on-disk", "in-s3"])
@pytest.mark.parametrize("stored", list(FOLDERS))
def test_with_no_load_curve_type_a_building_missing_at_its_upgrade_is_kept_and_reported_in_every_layout(
    stored: Stored,
    in_s3: bool,
    tmp_path: Path,
    bldg_ids: list[int],
    request: pytest.FixtureRequest,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """`load_curve_type=None` is what every scenario did before buildings could be left out.

    The warning used to come from the names of per-building files, so nothing was reported
    for an upgrade that had a bulk folder.
    """
    missing = adopter_in_year_1(tmp_path, bldg_ids)
    data_path: Path | str = write_data(tmp_path / "data", bldg_ids, stored, without=[missing])
    if in_s3:
        data_path = upload(request.getfixturevalue("s3"), request.getfixturevalue("bucket"), tmp_path / "data")
    mus = scenario(data_path, load_curve_type=None)

    with caplog.at_level(logging.WARNING, logger="buildstock_fetch"):
        rows = mus.read_load_curve_hourly().select(COLUMNS).collect()

    # The building is on the upgrade in years 1 and 2, and is reported for each.
    assert [record.getMessage() for record in logged(caplog)] == [
        f"load_curve_hourly: 1 of the {adopters} buildings on upgrade 2 in year_idx {year} have no load curve "
        f"stored at that upgrade, so their rows are missing (example IDs: [{missing}])"
        for year, adopters in ((1, 10), (2, 20))
    ]
    # It is in the scenario, and its rows are missing in those two years.
    assert mus.scenario_bldgs == mus.sampled_bldgs == frozenset(bldg_ids)
    assert buildings_by_year(rows) == {0: set(bldg_ids), 1: set(bldg_ids) - {missing}, 2: set(bldg_ids) - {missing}}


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
    assert not logged(caplog)


# --- One read of each upgrade for all the years ---


def record_reads(mus: MixedUpgradeScenario, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, list[int]]]:
    """Record every read the scenario makes from now on: the file type, the upgrade and the buildings, sorted."""
    _ = mus.materialized_scenario  # Finding the scenario's buildings reads the baseline metadata. That isn't counted.
    reads: list[tuple[str, str, list[int]]] = []
    read_parquets = mus.baseline_reader.read_parquets

    def recording(file_type: str, upgrades: str, building_ids: list[int]) -> pl.LazyFrame:
        reads.append((file_type, upgrades, sorted(building_ids)))
        return read_parquets(file_type, upgrades=upgrades, building_ids=building_ids)  # type: ignore[arg-type]

    monkeypatch.setattr(mus.baseline_reader, "read_parquets", recording)
    return reads


def buildings_on(mus: MixedUpgradeScenario, upgrade: int, year: int) -> list[int]:
    """The buildings the scenario has on an upgrade in a year, sorted."""
    return sorted(bldg_id for bldg_id, on in mus.materialized_scenario[year].items() if on == upgrade)


@pytest.mark.parametrize("stored", list(FOLDERS))
def test_each_upgrade_is_read_once_for_all_the_years(
    stored: Stored, tmp_path: Path, bldg_ids: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A building is on an upgrade for several years, and its load curve is read once for all of them.

    bsf 1.7.1 read an upgrade again for each year: five reads here, of 60 load curves, where 35 are stored.
    """
    mus = scenario(write_data(tmp_path / "data", bldg_ids, stored))
    reads = record_reads(mus, monkeypatch)

    rows = mus.read_load_curve_hourly().select(COLUMNS).collect().sort(COLUMNS)

    # Every building is on the upgrade by year 2, and 15 of the 20 are at baseline in year 0.
    at_baseline = buildings_on(mus, 0, year=0)
    assert len(at_baseline) == 15
    assert reads == [("load_curve_hourly", "2", sorted(bldg_ids)), ("load_curve_hourly", "0", at_baseline)]
    # The rows are the same in every layout: a building's load curve at its upgrade, once for each year.
    assert rows.equals(expected_rows(mus))

    reads.clear()
    metadata = mus.read_metadata().collect()
    assert reads == [("metadata", "2", sorted(bldg_ids)), ("metadata", "0", at_baseline)]
    assert assignment(metadata) == mus.materialized_scenario


@pytest.mark.parametrize("years", [[1], [2], [0, 2], [2, 0]], ids=str)
def test_only_the_years_asked_for_are_read(
    years: list[int], tmp_path: Path, bldg_ids: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An upgrade is read for the buildings on it in one of the years asked for, and not read if there are none."""
    mus = scenario(write_data(tmp_path / "data", bldg_ids, "both"))
    reads = record_reads(mus, monkeypatch)

    rows = mus.read_load_curve_hourly(years=years).select(COLUMNS).collect().sort(COLUMNS)

    assert rows.equals(expected_rows(mus).filter(pl.col("year").is_in(years)))
    # Adoption only grows: the last year has the most buildings on the upgrade, and the first the most at baseline.
    expected = [
        ("load_curve_hourly", "2", buildings_on(mus, UPGRADE, year=max(years))),
        ("load_curve_hourly", "0", buildings_on(mus, 0, year=min(years))),
    ]
    assert reads == [read for read in expected if read[2]]
    assert len(reads) == (1 if years == [2] else 2)


def test_reading_several_years_gives_the_columns_of_reading_one(tmp_path: Path, bldg_ids: list[int]) -> None:
    """The scenario's year takes the place of the `year` column of NREL's load curves, which is the calendar year."""
    mus = scenario(write_data(tmp_path / "data", bldg_ids, "per_building"))
    stored = mus.baseline_reader.read_load_curve_hourly("0").collect_schema()
    assert stored["year"] == pl.Int32

    several_years = mus.read_load_curve_hourly().collect_schema()

    assert several_years.names() == [*stored.names(), "upgrade_id"]
    assert several_years == mus.read_load_curve_hourly(years=[0]).collect_schema()
    assert mus.read_load_curve_hourly().select("year").unique().collect()["year"].sort().to_list() == [0, 1, 2]
    assert mus.read_metadata().collect_schema() == mus.read_metadata(years=[0]).collect_schema()


def test_two_upgrades_are_each_read_once(tmp_path: Path, bldg_ids: list[int], monkeypatch: pytest.MonkeyPatch) -> None:
    """With two upgrades, the buildings that adopt one of them later are not the ones that follow the first adopters."""
    data_path = write_data(tmp_path / "data", bldg_ids, "per_building")
    release_dir = data_path / RELEASE
    folder = release_dir / "load_curve_hourly" / f"state={STATE}" / "upgrade=01"
    folder.mkdir()
    for bldg_id in bldg_ids:
        load_curve(bldg_id, 1).write_parquet(folder / f"{bldg_id}-1.parquet")
    write_metadata(release_dir, bldg_ids, upgrade="01")
    # Of the 20 buildings: 2, 4 and 4 are on upgrade 1 in the three years, and 4, 4 and 10 on upgrade 2.
    mus = scenario(data_path, scenario={1: [0.1, 0.2, 0.2], UPGRADE: [0.2, 0.2, 0.5]})
    reads = record_reads(mus, monkeypatch)

    rows = mus.read_load_curve_hourly().select(COLUMNS).collect().sort(COLUMNS)

    assert rows.equals(expected_rows(mus))
    assert assignment(rows) == mus.materialized_scenario
    assert [(upgrade, len(buildings)) for _, upgrade, buildings in reads] == [("1", 4), ("2", 10), ("0", 14)]
    assert reads == [
        ("load_curve_hourly", "1", buildings_on(mus, 1, year=2)),
        ("load_curve_hourly", "2", buildings_on(mus, UPGRADE, year=2)),
        ("load_curve_hourly", "0", buildings_on(mus, 0, year=0)),
    ]


# --- Every state of the scenario has to have every upgrade stored ---


def write_data_of_two_states(data_path: Path, bldg_ids: list[int], ct_bldg_ids: list[int]) -> Path:
    """Metadata and per-building hourly load curves at both upgrades, for Rhode Island and Connecticut."""
    write_data(data_path, bldg_ids, "per_building")
    return write_data(data_path, ct_bldg_ids, "per_building", state=OTHER_STATE)


@pytest.mark.parametrize("in_s3", [False, True], ids=["on-disk", "in-s3"])
@pytest.mark.parametrize("stored", list(FOLDERS))
def test_load_curve_read_names_the_state_that_lacks_the_upgrade(
    stored: Stored,
    in_s3: bool,
    tmp_path: Path,
    bldg_ids: list[int],
    ct_bldg_ids: list[int],
    request: pytest.FixtureRequest,
) -> None:
    """Rhode Island has the upgrade's load curves and Connecticut doesn't, in whichever layout they are stored.

    bsf 1.7.1 counted an upgrade as stored when any state had it. The check passed, and
    the read then failed with an UpgradeNotFoundError that named no state.
    """
    data_path: Path | str = write_data_of_two_states(tmp_path / "data", bldg_ids, ct_bldg_ids)
    release_dir = tmp_path / "data" / RELEASE
    shutil.rmtree(release_dir / "load_curve_hourly" / f"state={OTHER_STATE}" / f"upgrade={UPGRADE:02d}")
    if stored != "per_building":
        convert_load_curves(tmp_path / "data", RELEASE, "bulk", **SMALL_SIZES)
    if stored == "bulk":
        shutil.rmtree(release_dir / "load_curve_hourly")
    if in_s3:
        data_path = upload(request.getfixturevalue("s3"), request.getfixturevalue("bucket"), tmp_path / "data")
    mus = scenario(data_path, states=[STATE, OTHER_STATE])

    with pytest.raises(ScenarioDataNotFoundError) as raised:
        mus.read_load_curve_hourly()

    assert raised.value.file_type == "load_curve_hourly"
    assert raised.value.missing_upgrades == {"2"}
    assert raised.value.states_without == {"2": [OTHER_STATE]}
    assert str(raised.value) == (
        "Missing load_curve_hourly data for upgrades: ['2']. States without it: upgrade 2: CT. "
        "Please download the required upgrades using bsf."
    )
    # The metadata is stored for both states, so it is still read, with every building in every year.
    everything = set(bldg_ids + ct_bldg_ids)
    assert buildings_by_year(mus.read_metadata().collect()) == dict.fromkeys(range(3), everything)
    # Each state alone: Rhode Island reads, and Connecticut lacks the upgrade.
    assert scenario(data_path).read_load_curve_hourly().select("bldg_id").collect().height == 3 * BUILDINGS * ROWS
    with pytest.raises(ScenarioDataNotFoundError, match="upgrade 2: CT"):
        scenario(data_path, states=OTHER_STATE).read_load_curve_hourly()


@pytest.mark.parametrize("in_s3", [False, True], ids=["on-disk", "in-s3"])
def test_metadata_read_names_the_state_that_lacks_the_upgrade(
    in_s3: bool, tmp_path: Path, bldg_ids: list[int], ct_bldg_ids: list[int], request: pytest.FixtureRequest
) -> None:
    """Connecticut has no metadata at the upgrade.

    bsf 1.7.1 read the metadata without an error. The Connecticut buildings then had no
    rows in the years they were on the upgrade: 27, 24 and 20 of the 30 buildings were read.
    """
    data_path: Path | str = write_data_of_two_states(tmp_path / "data", bldg_ids, ct_bldg_ids)
    shutil.rmtree(tmp_path / "data" / RELEASE / "metadata" / f"state={OTHER_STATE}" / f"upgrade={UPGRADE:02d}")
    if in_s3:
        data_path = upload(request.getfixturevalue("s3"), request.getfixturevalue("bucket"), tmp_path / "data")
    mus = scenario(data_path, states=[STATE, OTHER_STATE])

    with pytest.raises(ScenarioDataNotFoundError) as raised:
        mus.read_metadata()

    assert raised.value.states_without == {"2": [OTHER_STATE]}
    assert "Missing metadata data for upgrades: ['2']. States without it: upgrade 2: CT." in str(raised.value)
    with pytest.raises(ScenarioDataNotFoundError, match="upgrade 2: CT"):
        mus.export_scenario_to_cairo(tmp_path / "scenario.csv")
    assert not (tmp_path / "scenario.csv").exists()
    # Rhode Island alone has everything.
    alone = scenario(data_path).read_metadata().collect()
    assert buildings_by_year(alone) == {year: set(bldg_ids) for year in range(3)}


def test_metadata_of_the_other_version_does_not_count(tmp_path: Path, bldg_ids: list[int]) -> None:
    """The scenario reads `metadata.parquet`, so an upgrade that only has `metadata-sb.parquet` is missing."""
    data_path = write_data(tmp_path / "data", bldg_ids, "per_building")
    folder = data_path / RELEASE / "metadata" / f"state={STATE}" / f"upgrade={UPGRADE:02d}"
    (folder / "metadata.parquet").rename(folder / "metadata-sb.parquet")

    with pytest.raises(ScenarioDataNotFoundError, match="upgrade 2: RI"):
        scenario(data_path).read_metadata()


def test_state_with_buildings_and_no_load_curves_lacks_every_upgrade(
    tmp_path: Path, bldg_ids: list[int], ct_bldg_ids: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    """Connecticut has metadata, so it has buildings in the scenario, and no hourly load curves at all."""
    data_path = write_data_of_two_states(tmp_path / "data", bldg_ids, ct_bldg_ids)
    shutil.rmtree(data_path / RELEASE / "load_curve_hourly" / f"state={OTHER_STATE}")
    mus = scenario(data_path, states=[STATE, OTHER_STATE])

    with caplog.at_level(logging.WARNING, logger="buildstock_fetch"):
        with pytest.raises(ScenarioDataNotFoundError) as raised:
            mus.read_load_curve_hourly()
        metadata = mus.read_metadata().collect()

    assert raised.value.missing_upgrades == {"0", "2"}
    assert raised.value.states_without == {"0": [OTHER_STATE], "2": [OTHER_STATE]}
    assert "States without it: upgrade 0: CT; upgrade 2: CT." in str(raised.value)
    # No building is left out for load curves that can't be read for the scenario.
    assert mus.incomplete_buildings().is_empty()
    assert buildings_by_year(metadata) == {year: set(bldg_ids + ct_bldg_ids) for year in range(3)}
    assert not logged(caplog)


def test_state_given_to_the_scenario_with_no_baseline_metadata_is_an_error(
    tmp_path: Path, bldg_ids: list[int], ct_bldg_ids: list[int]
) -> None:
    """A state that the scenario is given has to have buildings to draw from. The error names the state."""
    data_path = write_data(tmp_path / "data", bldg_ids, "per_building")

    with pytest.raises(BaselineMetadataNotFoundError) as raised:
        scenario(data_path, states=[STATE, OTHER_STATE])

    assert raised.value.states == [OTHER_STATE]
    assert str(raised.value) == (
        "No baseline (upgrade 0) metadata found for CT. Please download baseline data using bsf."
    )
    # The same with a sample, and when the state has metadata at the upgrade only.
    write_metadata(data_path / RELEASE, ct_bldg_ids, state=OTHER_STATE, upgrade=f"{UPGRADE:02d}")
    with pytest.raises(BaselineMetadataNotFoundError, match="for CT"):
        scenario(data_path, states=[STATE, OTHER_STATE], sample_n=5)
    # With no states given, the scenario covers the states that have baseline metadata.
    assert scenario(tmp_path / "data", states=None).sampled_bldgs == set(bldg_ids)


def test_missing_data_error_lists_at_most_ten_states() -> None:
    states = ["AL", "AR", "AZ", "CA", "CO", "CT", "DE", "FL", "GA", "IA", "ID", "IL"]

    many = ScenarioDataNotFoundError("metadata", {"2"}, {"2": reversed(states)})  # type: ignore[dict-item]
    unnamed = ScenarioDataNotFoundError("metadata", {"2", "0"})

    assert str(many) == (
        "Missing metadata data for upgrades: ['2']. "
        "States without it: upgrade 2: AL, AR, AZ, CA, CO, CT, DE, FL, GA, IA and 2 more. "
        "Please download the required upgrades using bsf."
    )
    assert str(unnamed) == (
        "Missing metadata data for upgrades: ['0', '2']. Please download the required upgrades using bsf."
    )


# --- Buildings with a load curve at baseline and none at the upgrade ---


def left_out_warning(missing: int, download: str) -> str:
    """The warning for one building of the 20 that has no hourly load curve at upgrade 2."""
    return (
        "load_curve_hourly: 1 of the 20 buildings sampled for the scenario (5.0%) have no load curve stored at"
        " upgrade 0 or at an upgrade the scenario uses. They are left out of every year, so that each year holds"
        " the same buildings.\n"
        f"  RI, upgrade 2: 1 building (example IDs: [{missing}])\n"
        "In the metadata, the weights of the buildings that remain are multiplied by a factor for each state,"
        " so that they still add up to the homes the state's sampled buildings stood for: RI by 1.0526.\n"
        f"{download}\n"
        "A building that NREL has no load curve for stays left out after that.\n"
        "incomplete_buildings() lists them. To keep them in the scenario, with no rows in the years they have"
        " no load curve, pass load_curve_type=None."
    )


BSF = (
    "bsf --product resstock --release_year 2024 --weather_file amy2018 --release_version 2"
    ' --states "RI" --file_type load_curve_hourly --upgrade_id "2" --sample 0 --output_directory'
)


@pytest.mark.parametrize("in_s3", [False, True], ids=["on-disk", "in-s3"])
@pytest.mark.parametrize("stored", list(FOLDERS))
def test_building_with_no_load_curve_at_the_upgrade_is_left_out_of_every_year_and_every_read(
    stored: Stored,
    in_s3: bool,
    tmp_path: Path,
    bldg_ids: list[int],
    request: pytest.FixtureRequest,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Before, the building had rows in year 0 and none from the year it adopted the upgrade."""
    missing = adopter_in_year_1(tmp_path, bldg_ids)
    write_data(tmp_path / "data", bldg_ids, stored, without=[missing])
    add_weights(tmp_path / "data", dict.fromkeys(bldg_ids, 250.0))
    data_path: Path | str = tmp_path / "data"
    if in_s3:
        data_path = upload(request.getfixturevalue("s3"), request.getfixturevalue("bucket"), tmp_path / "data")
    mus = scenario(data_path)
    kept = set(bldg_ids) - {missing}

    with caplog.at_level(logging.WARNING, logger="buildstock_fetch"):
        hourly = mus.read_load_curve_hourly().select(COLUMNS).collect().sort(COLUMNS)
        metadata = mus.read_metadata().collect()
        mus.export_scenario_to_cairo(tmp_path / "scenario.csv")
        one_year_at_a_time = [
            mus.read_load_curve_hourly(years=[year]).select(COLUMNS).collect().sort(COLUMNS) for year in range(3)
        ]

    # Every read holds the same 19 buildings in every year, on the upgrades of the plan.
    plan = mus.materialized_scenario
    assert buildings_by_year(hourly) == buildings_by_year(metadata) == dict.fromkeys(range(3), kept)
    assert assignment(hourly) == assignment(metadata) == plan
    assert hourly.equals(expected_rows(mus))
    # The building is left out before upgrades are assigned, so the shares hold for the 19 that remain.
    assert all(set(upgrade_of) == kept for upgrade_of in plan.values())
    assert {year: sum(upgrade == UPGRADE for upgrade in plan[year].values()) for year in plan} == {0: 4, 1: 9, 2: 19}
    assert mus.sampled_bldgs == frozenset(bldg_ids)
    assert mus.scenario_bldgs == kept
    exported = pl.read_csv(tmp_path / "scenario.csv").sort("bldg_id")
    assert exported["bldg_id"].to_list() == sorted(kept)
    for year in range(3):
        assert dict(zip(exported["bldg_id"], exported[f"year_{year}"], strict=True)) == plan[year]
        # Asking for one year gives the buildings and upgrades that year has in a read of all years.
        assert one_year_at_a_time[year].equals(hourly.filter(pl.col("year") == year))
    # One warning for all of it: the building is not reported again for each year it would have been missing.
    if in_s3:
        folder = f"{RELEASE}/load_curve_hourly"
        download = (
            "To get the missing load curves, download them to a folder on your disk and copy them to the bucket:\n"
            f"  {BSF} ./data\n"
            f"  aws s3 sync ./data/{folder}/ {data_path}/{folder}/"
        )
    else:
        download = (
            "To get the missing load curves, run the download again."
            " Per-building files that are already there are left alone:\n"
            f"  {BSF} {data_path}"
        )
    assert [record.getMessage() for record in logged(caplog)] == [left_out_warning(missing, download)]
    assert {record.levelno for record in logged(caplog)} == {logging.WARNING}


def test_with_nothing_missing_the_scenario_is_the_one_from_before_buildings_could_be_left_out(
    tmp_path: Path, bldg_ids: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    data_path = write_data(tmp_path / "data", bldg_ids, "both")
    weight_of = {bldg_id: 200.0 + index for index, bldg_id in enumerate(bldg_ids)}
    add_weights(data_path, weight_of)
    mus, as_before = scenario(data_path), scenario(data_path, load_curve_type=None)

    with caplog.at_level(logging.WARNING, logger="buildstock_fetch"):
        hourly = mus.read_load_curve_hourly().select(COLUMNS).collect().sort(COLUMNS)
        metadata = mus.read_metadata().collect()

    # The buildings in the order they were shuffled into, which decides who adopts and when.
    # This is what bsf gave for this data and seed at commit 3a7f592, before this change.
    shuffled = [635, 4502, 4694, 5009, 7476, 4288, 8281, 373, 2071, 958]
    shuffled += [5867, 7352, 5894, 3644, 2443, 993, 4393, 2994, 134, 7435]
    assert list(mus.materialized_scenario[0]) == shuffled
    assert mus.materialized_scenario == {
        year: {bldg_id: UPGRADE if position < adopters else 0 for position, bldg_id in enumerate(shuffled)}
        for year, adopters in enumerate((5, 10, 20))
    }
    assert mus.materialized_scenario == as_before.materialized_scenario
    assert mus.scenario_bldgs is mus.sampled_bldgs
    assert hourly.equals(expected_rows(mus))
    assert hourly.height == 3 * BUILDINGS * ROWS
    # The metadata is what a scenario with no load curve type reads, row for row, and no weight is changed.
    assert metadata.equals(as_before.read_metadata().collect())
    assert dict(metadata.select("bldg_id", "weight").unique().iter_rows()) == weight_of
    assert mus.incomplete_buildings().is_empty()
    assert mus.weight_factors().rows() == [(STATE, 20, 0, 0.0, 1.0)]
    assert not logged(caplog)


def test_weights_are_scaled_up_in_the_state_that_lost_buildings_and_in_no_other(
    tmp_path: Path, bldg_ids: list[int], ct_bldg_ids: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    """The weights of a state add up to the homes its buildings stood for before any was left out."""
    missing = bldg_ids[3:6]
    data_path = write_data(tmp_path / "data", bldg_ids, "per_building", without=missing)
    write_data(data_path, ct_bldg_ids, "per_building", state=OTHER_STATE)
    weight_of = {bldg_id: 200.0 + index for index, bldg_id in enumerate(bldg_ids)}
    weight_of |= {bldg_id: 900.0 + index for index, bldg_id in enumerate(ct_bldg_ids)}
    add_weights(data_path, weight_of)
    both_states: dict[str, Any] = {"states": [STATE, OTHER_STATE]}
    mus = scenario(data_path, **both_states)

    metadata = mus.read_metadata().collect()

    ri_before = sum(weight_of[bldg_id] for bldg_id in bldg_ids)
    ri_after = sum(weight_of[bldg_id] for bldg_id in bldg_ids if bldg_id not in missing)
    ct_before = sum(weight_of[bldg_id] for bldg_id in ct_bldg_ids)
    kept = set(bldg_ids + ct_bldg_ids) - set(missing)
    assert buildings_by_year(metadata) == dict.fromkeys(range(3), kept)
    assert weight_by_state(metadata) == pytest.approx({
        (year, state): before for year in range(3) for state, before in ((STATE, ri_before), (OTHER_STATE, ct_before))
    })
    # Connecticut lost no building, so its weights are the ones in the files, to the last digit.
    weights = dict(metadata.filter(pl.col("year") == 0).select("bldg_id", "weight").iter_rows())
    assert {bldg_id: weights[bldg_id] for bldg_id in ct_bldg_ids} == {b: weight_of[b] for b in ct_bldg_ids}
    factor = ri_before / ri_after
    assert factor > 1.17
    assert {b: weights[b] for b in bldg_ids if b not in missing} == pytest.approx({
        b: weight_of[b] * factor for b in bldg_ids if b not in missing
    })
    assert mus.weight_factors().rows() == [
        (OTHER_STATE, 10, 0, 0.0, 1.0),
        (STATE, 20, 3, 0.15, pytest.approx(factor)),
    ]
    assert f"RI by {factor:.4f}" in caplog.text
    assert "CT by" not in caplog.text
    # The metadata that is saved is the metadata that is read.
    mus.save_metadata_parquet(tmp_path / "saved")
    saved = pl.read_parquet(tmp_path / "saved" / "mixed_upgrade" / "test" / "year=1" / "metadata.parquet")
    assert weight_by_state(saved) == pytest.approx({(1, STATE): ri_before, (1, OTHER_STATE): ct_before})

    # With no load curve type, every building is in the scenario with the weight in the files.
    as_before = scenario(data_path, load_curve_type=None, **both_states).read_metadata().collect()
    assert buildings_by_year(as_before) == {year: set(bldg_ids + ct_bldg_ids) for year in range(3)}
    assert dict(as_before.select("bldg_id", "weight").unique().iter_rows()) == weight_of


def test_buildings_are_left_out_without_a_weight_column(
    tmp_path: Path, bldg_ids: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    data_path = write_data(tmp_path / "data", bldg_ids, "per_building", without=bldg_ids[:2])
    mus = scenario(data_path)

    with caplog.at_level(logging.WARNING, logger="buildstock_fetch"):
        metadata = mus.read_metadata().collect()

    assert buildings_by_year(metadata) == {year: set(bldg_ids[2:]) for year in range(3)}
    assert "weight" not in metadata.columns
    assert mus.weight_factors().rows() == [(STATE, 20, 2, 0.1, None)]
    assert "The metadata has no weight column, so no weight is changed." in caplog.text


def test_warning_about_buildings_left_out_is_logged_once_for_a_scenario(
    tmp_path: Path, bldg_ids: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    """It is logged when the scenario's buildings are first needed, by whichever call needs them first."""
    missing = adopter_in_year_1(tmp_path, bldg_ids)
    data_path = write_data(tmp_path / "data", bldg_ids, "per_building", without=[missing])
    add_weights(data_path, dict.fromkeys(bldg_ids, 250.0))

    with caplog.at_level(logging.WARNING, logger="buildstock_fetch"):
        mus = scenario(data_path)
        # Nothing is looked up when the scenario is made.
        assert not logged(caplog)
        assert mus.incomplete_buildings().rows() == [(STATE, missing, [UPGRADE])]
        assert not logged(caplog)
        assert len(mus.materialized_scenario[0]) == BUILDINGS - 1
        assert len(logged(caplog)) == 1
        for year in range(3):
            mus.read_metadata(years=[year]).collect()
            mus.read_load_curve_hourly(years=[year]).collect()
        mus.weight_factors()
        mus.export_scenario_to_cairo(tmp_path / "scenario.csv")
        mus.save_hourly_load_parquet(tmp_path / "saved")

    assert len(logged(caplog)) == 1
    # The saved load curves are those of the 19 buildings, in every year.
    for year in range(3):
        saved = {path.name.split("-")[0] for path in (tmp_path / f"saved/mixed_upgrade/test/year={year}").iterdir()}
        assert saved == {str(bldg_id) for bldg_id in bldg_ids if bldg_id != missing}


def test_incomplete_buildings_for_the_load_curve_type_of_the_scenario_and_for_another(
    tmp_path: Path, bldg_ids: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    """A scenario is built for one load curve type. Another type can be checked, and read with its gaps."""
    no_hourly = bldg_ids[4]
    data_path = write_data(tmp_path / "data", bldg_ids, "per_building", without=[no_hourly])
    # The 15-minute load curves have other gaps: at baseline, at the upgrade, and at both.
    at_baseline, at_upgrade, at_both = bldg_ids[0], bldg_ids[1], bldg_ids[2]
    write_per_building(
        data_path / RELEASE, [b for b in bldg_ids if b not in (at_baseline, at_both)], "load_curve_15min"
    )
    write_per_building(
        data_path / RELEASE, [b for b in bldg_ids if b not in (at_upgrade, at_both)], "load_curve_15min", upgrade="02"
    )
    mus = scenario(data_path)

    assert mus.load_curve_type == "load_curve_hourly"
    assert mus.incomplete_buildings().rows() == [(STATE, no_hourly, [UPGRADE])]
    assert mus.incomplete_buildings("load_curve_hourly").equals(mus.incomplete_buildings())
    assert mus.incomplete_buildings("load_curve_15min").rows() == [
        (STATE, at_baseline, [0]),
        (STATE, at_upgrade, [UPGRADE]),
        (STATE, at_both, [0, UPGRADE]),
    ]
    assert mus.incomplete_buildings("load_curve_15min").schema == {
        "state": pl.String,
        "bldg_id": pl.Int64,
        "missing_upgrades": pl.List(pl.Int64),
    }
    # No daily load curves are stored, so there is nothing to check a building against.
    assert mus.incomplete_buildings("load_curve_daily").is_empty()
    with pytest.raises(ValueError, match=r"incomplete_buildings is for load_curve_15min, .*, not metadata"):
        mus.incomplete_buildings("metadata")

    # The scenario holds the buildings that are complete for hourly load curves, whatever is read.
    kept = set(bldg_ids) - {no_hourly}
    assert mus.scenario_bldgs == kept
    with caplog.at_level(logging.WARNING, logger="buildstock_fetch"):
        caplog.clear()
        rows = mus.read_load_curve_15min().select("year", "bldg_id", "upgrade_id").unique().collect()
    plan = mus.materialized_scenario
    # A read of 15-minute load curves lacks a building in the years it is on an upgrade it has no curve at.
    assert buildings_by_year(rows) == {
        year: {
            bldg_id
            for bldg_id, upgrade in plan[year].items()
            if bldg_id != at_both and bldg_id != (at_upgrade if upgrade == UPGRADE else at_baseline)
        }
        for year in range(3)
    }
    # Those gaps are reported year by year, as before.
    assert logged(caplog)
    assert all("have no load curve stored at that upgrade" in record.getMessage() for record in logged(caplog))

    # A scenario for 15-minute load curves leaves the three buildings out, and keeps the one with no hourly curve.
    assert scenario(data_path, load_curve_type="load_curve_15min").scenario_bldgs == set(bldg_ids) - {
        at_baseline,
        at_upgrade,
        at_both,
    }


def test_load_curve_type_has_to_be_one_that_is_stored_per_building(tmp_path: Path, bldg_ids: list[int]) -> None:
    write_metadata(tmp_path / RELEASE, bldg_ids)

    with pytest.raises(ValueError, match=r"load_curve_type must be one of load_curve_15min, .*, got 'metadata'"):
        scenario(tmp_path, load_curve_type="metadata")
    with pytest.raises(ValueError, match="Give a file_type"):
        scenario(tmp_path, load_curve_type=None).incomplete_buildings()


def test_sample_is_drawn_first_and_incomplete_buildings_are_then_taken_out_of_it(
    tmp_path: Path, bldg_ids: list[int]
) -> None:
    """Most buildings are incomplete here, as in a state that was downloaded in part."""
    complete = bldg_ids[::3]
    data_path = write_data(tmp_path / "data", bldg_ids, "bulk", without=set(bldg_ids) - set(complete))
    mus = scenario(data_path, sample_n=12)
    as_before = scenario(data_path, sample_n=12, load_curve_type=None)

    # The same 12 buildings are sampled, and the ones in the scenario are the complete ones among them.
    assert len(mus.sampled_bldgs) == 12
    assert mus.sampled_bldgs == as_before.sampled_bldgs
    assert mus.scenario_bldgs == mus.sampled_bldgs & set(complete)
    assert 0 < len(mus.scenario_bldgs) < 12
    # The shares of the scenario are shares of the buildings that are in it.
    total = len(mus.scenario_bldgs)
    rows = mus.read_load_curve_hourly().select(COLUMNS).collect().sort(COLUMNS)
    assert rows.equals(expected_rows(mus))
    adopters = rows.filter(pl.col("upgrade_id") == UPGRADE).group_by("year").agg(pl.col("bldg_id").n_unique())
    assert dict(adopters.iter_rows()) == {
        year: int(share * total) for year, share in enumerate(SCENARIO[UPGRADE]) if int(share * total)
    }
    left_out = mus.weight_factors().row(0, named=True)
    assert (left_out["buildings"], left_out["left_out"]) == (12, 12 - total)


def test_no_building_is_left_out_for_an_upgrade_that_has_no_load_curves(
    tmp_path: Path, bldg_ids: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    """Reading hourly load curves raises then. The metadata and the plan can still be read, for every building."""
    # Only the metadata is stored.
    for upgrade in ("00", "02"):
        write_metadata(tmp_path / "metadata_only" / RELEASE, bldg_ids, upgrade=upgrade)
    # The hourly load curves are stored at baseline and not at the upgrade.
    data_path = write_data(tmp_path / "data", bldg_ids, "per_building")
    shutil.rmtree(data_path / RELEASE / "load_curve_hourly" / f"state={STATE}" / f"upgrade={UPGRADE:02d}")

    with caplog.at_level(logging.WARNING, logger="buildstock_fetch"):
        for folder in (tmp_path / "metadata_only", data_path):
            mus = scenario(folder)
            assert mus.incomplete_buildings().is_empty()
            assert mus.scenario_bldgs == frozenset(bldg_ids)
            metadata = mus.read_metadata().collect()
            assert buildings_by_year(metadata) == {year: set(bldg_ids) for year in range(3)}
            assert assignment(metadata) == mus.materialized_scenario
            with pytest.raises(ScenarioDataNotFoundError, match="Missing load_curve_hourly data for upgrades"):
                mus.read_load_curve_hourly()

    assert not logged(caplog)


def test_no_building_is_left_out_for_an_upgrade_that_only_some_states_have_load_curves_at(
    tmp_path: Path, bldg_ids: list[int], ct_bldg_ids: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    """Hourly load curves can't be read for the scenario then, in any state, so only baseline is checked."""
    no_upgrade, no_baseline = bldg_ids[0], bldg_ids[1]
    data_path = write_data(tmp_path / "data", bldg_ids, "per_building", without=[no_upgrade])
    hourly = data_path / RELEASE / "load_curve_hourly"
    (hourly / f"state={STATE}" / "upgrade=00" / f"{no_baseline}-0.parquet").unlink()
    write_data(data_path, ct_bldg_ids, "per_building", state=OTHER_STATE)
    shutil.rmtree(hourly / f"state={OTHER_STATE}" / f"upgrade={UPGRADE:02d}")
    mus = scenario(data_path, states=[STATE, OTHER_STATE])

    with caplog.at_level(logging.WARNING, logger="buildstock_fetch"):
        metadata = mus.read_metadata().collect()

    # The building with no load curve at baseline is left out. The one with none at the upgrade stays.
    assert mus.incomplete_buildings().rows() == [(STATE, no_baseline, [0])]
    assert buildings_by_year(metadata) == dict.fromkeys(range(3), set(bldg_ids + ct_bldg_ids) - {no_baseline})
    assert len(logged(caplog)) == 1
    with pytest.raises(ScenarioDataNotFoundError, match="upgrade 2: CT"):
        mus.read_load_curve_hourly()


def test_state_with_no_complete_building_is_an_error(
    tmp_path: Path, bldg_ids: list[int], ct_bldg_ids: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    """Reweighting can't make up for a state that has no building left."""
    # Rhode Island has one building at the upgrade, and that building has no load curve at baseline.
    only_at_upgrade = bldg_ids[0]
    data_path = write_data(tmp_path / "data", bldg_ids, "per_building", without=bldg_ids[1:])
    baseline = data_path / RELEASE / "load_curve_hourly" / f"state={STATE}" / "upgrade=00"
    (baseline / f"{only_at_upgrade}-0.parquet").unlink()
    write_data(data_path, ct_bldg_ids, "per_building", state=OTHER_STATE)
    both_states: dict[str, Any] = {"states": [STATE, OTHER_STATE]}
    mus = scenario(data_path, **both_states)

    with caplog.at_level(logging.WARNING, logger="buildstock_fetch"):
        for use in (lambda: mus.materialized_scenario, lambda: mus.read_metadata(), lambda: mus.weight_factors()):
            with pytest.raises(NoCompleteBuildingsError) as raised:
                use()

    assert str(raised.value) == (
        "load_curve_hourly: no building of RI (20 buildings) has a load curve stored at upgrade 0 and at every"
        " upgrade the scenario uses, so no building is left to stand for the homes of that state.\n"
        "To get the missing load curves, run the download again."
        " Per-building files that are already there are left alone:\n"
        "  bsf --product resstock --release_year 2024 --weather_file amy2018 --release_version 2"
        f' --states "RI" --file_type load_curve_hourly --upgrade_id "0 2" --sample 0 --output_directory {data_path}\n'
        "A building that NREL has no load curve for stays left out after that.\n"
        "To keep every building, and get no rows for a building in the years it has no load curve,"
        " pass load_curve_type=None."
    )
    # The error says it all, so no warning is logged. The buildings can still be listed.
    assert not logged(caplog)
    incomplete = mus.incomplete_buildings()
    assert incomplete["state"].unique().to_list() == [STATE]
    assert incomplete.height == BUILDINGS
    assert incomplete.row(0) == (STATE, only_at_upgrade, [0])
    # With no load curve type, every building of both states is in the scenario.
    assert scenario(data_path, load_curve_type=None, **both_states).scenario_bldgs == set(bldg_ids + ct_bldg_ids)


def write_two_states(data_path: Path, bldg_ids: list[int], ct_bldg_ids: list[int]) -> Path:
    """Write the metadata of both states at both upgrades, and nothing else."""
    for upgrade in ("00", f"{UPGRADE:02d}"):
        write_metadata(data_path / RELEASE, bldg_ids, upgrade=upgrade)
        write_metadata(data_path / RELEASE, ct_bldg_ids, state=OTHER_STATE, upgrade=upgrade)
    return data_path


def test_scenario_over_two_states_with_no_sample_holds_the_buildings_of_both(
    tmp_path: Path, bldg_ids: list[int], ct_bldg_ids: list[int]
) -> None:
    """With no `sample_n`, the scenario read the baseline metadata of one state only (issue 224)."""
    data_path = write_two_states(tmp_path / "data", bldg_ids, ct_bldg_ids)
    everything = set(bldg_ids + ct_bldg_ids)

    mus = scenario(data_path, states=[STATE, OTHER_STATE])
    metadata = mus.read_metadata().collect()

    assert mus.sampled_bldgs == everything
    assert mus.scenario_bldgs == everything
    assert set(metadata["state"].unique()) == {STATE, OTHER_STATE}
    assert buildings_by_year(metadata) == dict.fromkeys(range(3), everything)
    assert assignment(metadata) == mus.materialized_scenario
    # A sample that is larger than the two states holds the same buildings.
    assert scenario(data_path, states=[STATE, OTHER_STATE], sample_n=100).sampled_bldgs == everything
    # With no states named, the scenario is over every state that is stored.
    assert scenario(data_path, states=None).sampled_bldgs == everything
    # A scenario over one of the two states holds that state's buildings only.
    assert scenario(data_path).sampled_bldgs == set(bldg_ids)
    assert scenario(data_path, states=OTHER_STATE).sampled_bldgs == set(ct_bldg_ids)


def test_buildings_are_read_once_from_the_standard_metadata_when_a_state_has_both_versions(
    tmp_path: Path, bldg_ids: list[int], ct_bldg_ids: list[int]
) -> None:
    """A state's folder can hold `metadata.parquet` and `metadata-sb.parquet`. The scenario reads the first.

    Every read of the scenario is of `metadata.parquet`, so its buildings are the ones listed
    there, also where the other version lists fewer of them.
    """
    alone = write_two_states(tmp_path / "alone", bldg_ids, ct_bldg_ids)
    data_path = write_two_states(tmp_path / "data", bldg_ids, ct_bldg_ids)
    # The other version lists the buildings in another order, and lacks one building of Rhode Island.
    for upgrade in ("00", f"{UPGRADE:02d}"):
        for state, ids in ((STATE, bldg_ids[:-1]), (OTHER_STATE, ct_bldg_ids)):
            write_metadata(data_path / RELEASE, ids[::-1], state=state, upgrade=upgrade, name="metadata-sb.parquet")
    folder = data_path / RELEASE / "metadata" / f"state={STATE}" / "upgrade=00"
    assert sorted(path.name for path in folder.iterdir()) == ["metadata-sb.parquet", "metadata.parquet"]

    for states in (STATE, OTHER_STATE, [STATE, OTHER_STATE]):
        mus = scenario(data_path, states=states)
        metadata = mus.read_metadata().collect()

        expected = set(mus.baseline_reader.read_metadata(upgrades="0").collect()["bldg_id"])
        assert len(expected) == {STATE: 20, OTHER_STATE: 10}.get(str(states), 30)
        assert mus.sampled_bldgs == expected
        # The same buildings adopt in the same years as with the standard version alone.
        only_standard = scenario(alone, states=states).materialized_scenario
        assert mus.materialized_scenario == only_standard
        assert list(mus.materialized_scenario[0]) == list(only_standard[0])
        # Every building has one row for each year.
        assert metadata.height == 3 * len(expected)
        assert buildings_by_year(metadata) == dict.fromkeys(range(3), expected)
        # A sample that is larger than the states holds the same buildings.
        assert scenario(data_path, states=states, sample_n=100).sampled_bldgs == expected


def test_scenario_with_no_standard_baseline_metadata_is_an_error(tmp_path: Path, bldg_ids: list[int]) -> None:
    """The scenario reads `metadata.parquet`, so the other version alone is not enough to build one."""
    for upgrade in ("00", f"{UPGRADE:02d}"):
        write_metadata(tmp_path / RELEASE, bldg_ids, upgrade=upgrade, name="metadata-sb.parquet")

    with pytest.raises(BaselineMetadataNotFoundError):
        scenario(tmp_path)
