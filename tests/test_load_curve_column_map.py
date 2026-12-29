"""Tests for load curve column map CSVs and aggregation rules."""

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from buildstock_fetch.building_ import Building
from buildstock_fetch.constants import LOAD_CURVE_COLUMN_AGGREGATION
from buildstock_fetch.loadcurves import LoadCurve, _load_aggregation_rules, _write_load_curve_aggregate
from buildstock_fetch.releases import RELEASES
from buildstock_fetch.types import ReleaseKey, normalize_upgrade_id

VALID_AGGREGATE_FUNCTIONS = {"sum", "mean", "first"}

ALL_COLUMN_MAP_CSVS = sorted(LOAD_CURVE_COLUMN_AGGREGATION.glob("*.csv"))
ALL_RELEASE_CSVS = [p for p in ALL_COLUMN_MAP_CSVS if not p.name[0].isdigit()]


# ---------------------------------------------------------------------------
# CSV structure tests — run against every column map file
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("csv_path", ALL_COLUMN_MAP_CSVS, ids=lambda p: p.name)
def test_csv_has_required_columns(csv_path: Path):
    df = pl.read_csv(csv_path)
    assert "name" in df.columns
    assert "Aggregate_function" in df.columns


@pytest.mark.parametrize("csv_path", ALL_COLUMN_MAP_CSVS, ids=lambda p: p.name)
def test_csv_no_empty_aggregate_functions(csv_path: Path):
    df = pl.read_csv(csv_path)
    empty = df.filter(pl.col("Aggregate_function").str.strip_chars() == "")
    assert empty.is_empty(), f"Rows with empty Aggregate_function:\n{empty}"


@pytest.mark.parametrize("csv_path", ALL_COLUMN_MAP_CSVS, ids=lambda p: p.name)
def test_csv_only_valid_aggregate_functions(csv_path: Path):
    df = pl.read_csv(csv_path)
    invalid = df.filter(~pl.col("Aggregate_function").is_in(list(VALID_AGGREGATE_FUNCTIONS)))
    assert invalid.is_empty(), f"Invalid aggregate functions:\n{invalid}"


@pytest.mark.parametrize("csv_path", ALL_COLUMN_MAP_CSVS, ids=lambda p: p.name)
def test_csv_no_duplicate_column_names(csv_path: Path):
    df = pl.read_csv(csv_path)
    duplicates = df.filter(pl.col("name").is_duplicated())
    assert duplicates.is_empty(), f"Duplicate column names:\n{duplicates}"


@pytest.mark.parametrize("csv_path", ALL_COLUMN_MAP_CSVS, ids=lambda p: p.name)
def test_energy_consumption_columns_are_sum(csv_path: Path):
    df = pl.read_csv(csv_path)
    energy_cols = df.filter(pl.col("name").str.contains("energy_consumption"))
    wrong = energy_cols.filter(pl.col("Aggregate_function") != "sum")
    assert wrong.is_empty(), f"Energy consumption columns not using sum:\n{wrong}"


@pytest.mark.parametrize("csv_path", ALL_COLUMN_MAP_CSVS, ids=lambda p: p.name)
def test_energy_delivered_columns_are_sum(csv_path: Path):
    df = pl.read_csv(csv_path)
    delivered_cols = df.filter(pl.col("name").str.contains("energy_delivered"))
    if delivered_cols.is_empty():
        pytest.skip("No energy_delivered columns in this file")
    wrong = delivered_cols.filter(pl.col("Aggregate_function") != "sum")
    assert wrong.is_empty(), f"energy_delivered columns not using sum:\n{wrong}"


@pytest.mark.parametrize("csv_path", ALL_COLUMN_MAP_CSVS, ids=lambda p: p.name)
def test_temperature_columns_are_mean(csv_path: Path):
    df = pl.read_csv(csv_path)
    temp_cols = df.filter(pl.col("name").str.contains("temperature") | pl.col("name").str.contains("_temp"))
    if temp_cols.is_empty():
        pytest.skip("No temperature columns in this file")
    wrong = temp_cols.filter(pl.col("Aggregate_function") != "mean")
    assert wrong.is_empty(), f"Temperature columns not using mean:\n{wrong}"


@pytest.mark.parametrize("csv_path", ALL_COLUMN_MAP_CSVS, ids=lambda p: p.name)
def test_bldg_id_is_first(csv_path: Path):
    df = pl.read_csv(csv_path)
    bldg_rows = df.filter(pl.col("name") == "bldg_id")
    if bldg_rows.is_empty():
        pytest.skip("No bldg_id column in this file")
    assert bldg_rows["Aggregate_function"][0] == "first"


# ---------------------------------------------------------------------------
# 2025-specific CSV tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "csv_name",
    [
        "2025_resstock_load_curve_columns.csv",
        "res_2025_amy2012_1.csv",
        "res_2025_amy2018_1.csv",
    ],
)
def test_2025_csv_exists(csv_name: str):
    assert (LOAD_CURVE_COLUMN_AGGREGATION / csv_name).exists()


@pytest.mark.parametrize(
    "csv_name",
    ["2025_resstock_load_curve_columns.csv", "res_2025_amy2012_1.csv"],
)
def test_2025_csv_has_expected_new_columns(csv_name: str):
    """Columns present in 2025 schema but not in 2024 should be present."""
    df = pl.read_csv(LOAD_CURVE_COLUMN_AGGREGATION / csv_name)
    names = set(df["name"].to_list())
    expected_new = {
        "out.emissions.electricity.total.aer_midcase_avg..co2e_kg",
        "component_load__cooling__ceilings__kbtu",
        "out.schedules.electric_vehicle_charging",
    }
    for col in expected_new:
        assert col in names, f"Expected 2025 column '{col}' missing from {csv_name}"


def test_2025_amy2018_csv_has_expected_columns():
    """res_2025_amy2018_1.csv should contain the columns derived from its parquets."""
    df = pl.read_csv(LOAD_CURVE_COLUMN_AGGREGATION / "res_2025_amy2018_1.csv")
    names = set(df["name"].to_list())
    expected = {
        "bldg_id",
        "timestamp",
        "in.sqft",
        "out.electricity.cooling.energy_consumption..kwh",
        "out.emissions.electricity.total.aer_midcase_avg..co2e_kg",
        "out.schedules.electric_vehicle_charging",
        "out.indoor_temperature.conditioned_space..c",
        "out.outdoor_air_drybulb_temp..c",
    }
    for col in expected:
        assert col in names, f"Expected column '{col}' missing from res_2025_amy2018_1.csv"


def test_2025_amy2018_csv_uses_plain_sqft():
    """res_2025_amy2018_1.csv should use 'in.sqft', not 'in.sqft..ft2'."""
    df = pl.read_csv(LOAD_CURVE_COLUMN_AGGREGATION / "res_2025_amy2018_1.csv")
    names = set(df["name"].to_list())
    assert "in.sqft" in names
    assert "in.sqft..ft2" not in names


def test_2025_amy2018_sqft_is_first():
    df = pl.read_csv(LOAD_CURVE_COLUMN_AGGREGATION / "res_2025_amy2018_1.csv")
    row = df.filter(pl.col("name") == "in.sqft")
    assert row["Aggregate_function"][0] == "first"


# ---------------------------------------------------------------------------
# loadcurves.py aggregation rules loading (per-release path)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("release", ["res_2025_amy2012_1", "res_2025_amy2018_1"])
def test_load_aggregation_rules_2025(release: str):
    rules = _load_aggregation_rules(release)
    assert len(rules) > 0


@pytest.mark.parametrize("release", ["res_2025_amy2012_1", "res_2025_amy2018_1"])
def test_load_aggregation_rules_2025_is_cached(release: str):
    rules_first = _load_aggregation_rules(release)
    rules_second = _load_aggregation_rules(release)
    assert rules_first is rules_second


def test_load_aggregation_rules_res_2025_amy2012_1():
    rules = _load_aggregation_rules("res_2025_amy2012_1")
    assert len(rules) > 0


def test_load_aggregation_rules_res_2025_amy2012_1_is_cached():
    rules_first = _load_aggregation_rules("res_2025_amy2012_1")
    rules_second = _load_aggregation_rules("res_2025_amy2012_1")
    assert rules_first is rules_second


# ---------------------------------------------------------------------------
# The downloader's aggregation, run on a 15-minute load curve file
# ---------------------------------------------------------------------------


def _aggregate_one_hour(tmp_path: Path, release: ReleaseKey, load_curve_type: LoadCurve) -> pl.DataFrame:
    """Write one hour of 15-minute data where every value is 1, and aggregate it as the downloader does."""
    columns = pl.read_csv(LOAD_CURVE_COLUMN_AGGREGATION / f"{release}.csv")["name"].to_list()
    start = datetime(2025, 1, 1, 0, 15)
    data: dict[str, list[datetime] | list[int] | list[float]] = {
        "timestamp": [start + timedelta(minutes=15 * i) for i in range(4)]
    }
    for column in columns:
        if column != "timestamp":
            data[column] = [1] * 4 if column == "bldg_id" else [1.0] * 4
    source = tmp_path / "load_curve_15min.parquet"
    pl.DataFrame(data).write_parquet(source)
    building = Building(1, release, normalize_upgrade_id("0"), "NY", None)
    target = tmp_path / f"{load_curve_type}.parquet"
    _write_load_curve_aggregate(target, source, load_curve_type, building)
    return pl.read_parquet(target)


def _first_column_with_rule(release: ReleaseKey, rule: str) -> str:
    rules = pl.read_csv(LOAD_CURVE_COLUMN_AGGREGATION / f"{release}.csv")
    return rules.filter(pl.col("Aggregate_function") == rule, pl.col("name") != "bldg_id")["name"][0]


def test_aggregate_load_curve_2025_writes_one_row_per_hour(tmp_path: Path):
    """The four 15-minute rows of one hour become one row, stamped with the start of that hour."""
    result = _aggregate_one_hour(tmp_path, "res_2025_amy2012_1", "load_curve_hourly")

    assert result.height == 1
    assert result["timestamp"][0] == datetime(2025, 1, 1, 0, 0)
    assert (result["year"][0], result["month"][0], result["day"][0], result["hour"][0]) == (2025, 1, 1, 0)


def test_aggregate_load_curve_2025_sum_columns_are_summed(tmp_path: Path):
    """Sum columns should add up across 15-min intervals: four values of 1.0 give 4.0."""
    result = _aggregate_one_hour(tmp_path, "res_2025_amy2012_1", "load_curve_hourly")

    assert result[_first_column_with_rule("res_2025_amy2012_1", "sum")][0] == pytest.approx(4.0)


def test_aggregate_load_curve_2025_mean_columns_are_averaged(tmp_path: Path):
    """Mean columns should be averaged, not summed, across 15-min intervals."""
    result = _aggregate_one_hour(tmp_path, "res_2025_amy2012_1", "load_curve_hourly")

    assert result[_first_column_with_rule("res_2025_amy2012_1", "mean")][0] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# res_2025_amy2018_1 per-release aggregation (loadcurves.py path)
# ---------------------------------------------------------------------------


def _make_amy2018_load_curve_df() -> pl.DataFrame:
    """Build a synthetic 15-min load curve DataFrame matching res_2025_amy2018_1 columns."""
    csv_cols = pl.read_csv(LOAD_CURVE_COLUMN_AGGREGATION / "res_2025_amy2018_1.csv")["name"].to_list()
    n = 4
    base = datetime(2025, 1, 1, 0, 15)
    timestamps = [base + timedelta(minutes=15 * i) for i in range(n)]
    data: dict[str, list] = {"timestamp": timestamps}
    for col in csv_cols:
        if col == "timestamp":
            continue
        elif col == "bldg_id":
            data[col] = [1] * n
        else:
            data[col] = [1.0] * n
    return pl.DataFrame(data)


def test_amy2018_aggregation_rules_produce_correct_expressions():
    """Rules loaded from res_2025_amy2018_1.csv should produce one expression per non-timestamp column."""
    csv = pl.read_csv(LOAD_CURVE_COLUMN_AGGREGATION / "res_2025_amy2018_1.csv")
    rules = _load_aggregation_rules("res_2025_amy2018_1")
    # One expression per column except timestamp (handled separately in the aggregation loop)
    non_timestamp_cols = [r for r in csv["name"].to_list() if r != "timestamp"]
    assert len(rules) == len(non_timestamp_cols)


def test_amy2018_per_release_sum_columns_are_summed():
    """Sum columns should total across 4 x 15-min rows using the per-release rules."""
    rules = _load_aggregation_rules("res_2025_amy2018_1")
    df = _make_amy2018_load_curve_df()

    lf = df.lazy()
    lf = lf.with_columns((pl.col("timestamp").cast(pl.Datetime) - timedelta(minutes=15)).alias("timestamp"))
    lf = lf.with_columns(pl.col("timestamp").dt.truncate("1h").alias("_bucket"))
    result = lf.group_by("_bucket").agg(rules).collect()

    # All 4 rows fall in the same hour -> energy sum should be 4.0
    energy_col = next(
        c for c in result.columns if c.startswith("out.electricity.") and c not in ("_bucket", "timestamp")
    )
    assert result[energy_col][0] == pytest.approx(4.0)


def test_amy2018_per_release_mean_columns_are_averaged():
    """Mean columns should be averaged across 4 x 15-min rows using the per-release rules."""
    rules = _load_aggregation_rules("res_2025_amy2018_1")
    df = _make_amy2018_load_curve_df()

    lf = df.lazy()
    lf = lf.with_columns((pl.col("timestamp").cast(pl.Datetime) - timedelta(minutes=15)).alias("timestamp"))
    lf = lf.with_columns(pl.col("timestamp").dt.truncate("1h").alias("_bucket"))
    result = lf.group_by("_bucket").agg(rules).collect()

    temp_col = next(c for c in result.columns if "temperature" in c)
    assert result[temp_col][0] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Every release that offers a curve built from the 15-minute file has a column map
# ---------------------------------------------------------------------------


def test_every_release_that_offers_aggregated_load_curves_has_a_column_map():
    # Without a map every building is downloaded and then fails, so the request must not be accepted.
    aggregated = {"load_curve_hourly", "load_curve_daily", "load_curve_monthly"}
    without_a_map = [
        release
        for release in sorted(RELEASES.keys)
        if aggregated & RELEASES[release].file_types and not (LOAD_CURVE_COLUMN_AGGREGATION / f"{release}.csv").exists()
    ]
    assert without_a_map == []


@pytest.mark.parametrize("release", sorted(_.stem for _ in ALL_RELEASE_CSVS))
def test_every_column_map_builds_its_aggregation_rules(release: ReleaseKey):
    names = pl.read_csv(LOAD_CURVE_COLUMN_AGGREGATION / f"{release}.csv")["name"].to_list()
    assert "bldg_id" in names
    assert len(_load_aggregation_rules(release)) == len(names) - names.count("timestamp")
