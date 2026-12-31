# Mixed Upgrade Scenarios

This guide demonstrates how to use `BuildStockRead` and `MixedUpgradeScenario` to model building upgrade adoption over time.

## Overview

The mixed upgrade scenario functionality allows you to:

- Model heterogeneous upgrade mixes where buildings adopt different upgrades
- Simulate multi-year adoption trajectories
- Ensure monotonic adoption (buildings can only move from baseline to upgraded, never backwards)
- Read and analyze data across different upgrade scenarios and time periods

## Quick Start

### 1. Define a Scenario

Use the `uniform_adoption` helper to create a scenario where buildings progressively adopt upgrades over time:

```python
from buildstock_fetch.scenarios import uniform_adoption

# Define a scenario with 2 upgrades over 3 years
# 60% of adopters choose upgrade 4, 40% choose upgrade 8
# Total adoption grows from 10% to 30% to 50% over 3 years
scenario = uniform_adoption(
    upgrade_ids=[4, 8],
    weights={4: 0.6, 8: 0.4},
    adoption_trajectory=[0.1, 0.3, 0.5],
)

# This creates:
# {4: [0.06, 0.18, 0.30], 8: [0.04, 0.12, 0.20]}
# Year 0: 6% upgrade 4, 4% upgrade 8, 90% baseline
# Year 1: 18% upgrade 4, 12% upgrade 8, 70% baseline
# Year 2: 30% upgrade 4, 20% upgrade 8, 50% baseline
```

### 2. Create a Mixed Upgrade Scenario

```python
from buildstock_fetch.mixed_upgrade import MixedUpgradeScenario

mus = MixedUpgradeScenario(
    data_path="./data",                  # Path to downloaded data
    release="res_2024_tmy3_2",           # BuildStock release
    states="NY",                         # State(s) to analyze
    sample_n=1000,                       # Sample 1000 buildings (optional)
    random=42,                           # Random seed for reproducibility
    scenario=scenario,                   # Adoption scenario
)
```

### 3. Read and Analyze Data

```python
# Read metadata for all years
metadata = mus.read_metadata().collect()
print(metadata.head())

# Read metadata for specific years only
metadata_years_0_1 = mus.read_metadata(years=[0, 1]).collect()

# Read 15-minute load curves
load_curves = mus.read_load_curve_15min().collect()

# Export scenario to CAIRO-compatible CSV format
mus.export_scenario_to_cairo("./scenario.csv")
```

## Reading BuildStock Data with BuildStockRead

`BuildStockRead` is the main interface for reading what `bsf` downloads, and `MixedUpgradeScenario` reads through it. Before using `MixedUpgradeScenario`, you can use `BuildStockRead` to explore individual releases:

Load curves can be stored one file per building, in the bulk layout, or both. `BuildStockRead` and `MixedUpgradeScenario` read whichever is faster for the buildings asked for: see [Reading either layout](usage.md#reading-either-layout).

```python
from buildstock_fetch.read import BuildStockRead

# Initialize reader for a specific release and state
bsr = BuildStockRead(
    data_path="./data",
    release="res_2024_tmy3_2",
    states="NY",
    sample_n=500,
    random=42,
)

# Read baseline metadata (upgrade 0)
baseline = bsr.read_metadata(upgrades="0").collect()

# Read specific upgrade
upgrade_4 = bsr.read_metadata(upgrades="4").collect()

# Read load curves for a specific upgrade
load_curves = bsr.read_load_curve_15min(upgrades="4").collect()

# Filter by building IDs
specific_buildings = bsr.read_metadata(
    upgrades="0",
    building_ids=[123456, 234567, 345678]
).collect()
```

## Advanced Scenario Configuration

### Custom Adoption Trajectories

You can manually define scenarios with custom adoption patterns:

```python
# Complex scenario with 3 upgrades
scenario = {
    4: [0.05, 0.15, 0.25, 0.35],   # Upgrade 4: grows from 5% to 35%
    8: [0.03, 0.10, 0.18, 0.25],   # Upgrade 8: grows from 3% to 25%
    12: [0.02, 0.05, 0.07, 0.10],  # Upgrade 12: grows from 2% to 10%
}

mus = MixedUpgradeScenario(
    data_path="./data",
    release="res_2024_tmy3_2",
    states=["NY", "CA"],            # Multiple states
    scenario=scenario,
)
```

### Multiple States

Analyze adoption across multiple states:

```python
mus = MixedUpgradeScenario(
    data_path="./data",
    release="res_2024_tmy3_2",
    states=["NY", "CA", "TX"],      # Analyze 3 states
    sample_n=2000,                   # Sample across all states
    scenario=scenario,
)

metadata = mus.read_metadata().collect()

# Group by state to see state-specific adoption
state_summary = metadata.group_by(["in.state", "year", "upgrade_id"]).agg(
    pl.count("bldg_id").alias("count")
)
print(state_summary)
```

### Accessing Materialized Allocations

Get the exact building-to-upgrade mapping for each year:

```python
# Get materialized scenario (cached property)
materialized = mus.materialized_scenario

# materialized is a dict: {year_idx: {bldg_id: upgrade_id}}
# Example:
# {
#   0: {405821: 0, 612547: 4, 789234: 0, ...},
#   1: {405821: 0, 612547: 4, 789234: 8, ...},
#   2: {405821: 4, 612547: 4, 789234: 8, ...}
# }

# Check which upgrade a specific building has in year 1
building_id = 612547
year_1_upgrade = materialized[1][building_id]
print(f"Building {building_id} has upgrade {year_1_upgrade} in year 1")
```

## Reading Different Data Types

`MixedUpgradeScenario` supports multiple temporal resolutions:

```python
# 15-minute resolution
load_15min = mus.read_load_curve_15min(years=[0, 1, 2]).collect()

# Hourly resolution
load_hourly = mus.read_load_curve_hourly().collect()

# Daily resolution
load_daily = mus.read_load_curve_daily().collect()

# Annual totals
load_annual = mus.read_load_curve_annual().collect()

# All methods return Polars LazyFrames - call .collect() to execute
```

### Reading several years

A read returns a copy of each building's rows for every year asked for, with the upgrade the building is on in that year in `upgrade_id` and the year in `year`. Most buildings are on the same upgrade for several years, so each upgrade is read from storage once, for the buildings that are on it in any of the years, and the rows are then repeated for each year. A scenario of one upgrade over three years makes two reads: one of the upgrade and one of baseline.

So ask for the years you need in one call. A call for each year reads the same load curves again every time:

```python
# One read of each upgrade
load_hourly = mus.read_load_curve_hourly(years=[0, 1, 2])

# Three reads of each upgrade
by_year = [mus.read_load_curve_hourly(years=[year]) for year in [0, 1, 2]]
```

Two things to know about the result:

- The rows are in no particular order. Sort them if you need one.
- The result is as large as before: every building's load curve, once for each year. Aggregate before you collect where you can, as in `.group_by("year", "upgrade_id").agg(...)`. To collect all the rows of several years, `collect(engine="streaming")` needs the least memory.

## Exporting for CAIRO

Export your scenario to a CSV format compatible with CAIRO (or other analysis tools):

```python
mus.export_scenario_to_cairo("./my_scenario.csv")
```

Output format:
```
bldg_id,year_0,year_1,year_2
405821,0,0,0
612547,0,4,4
789234,0,0,8
```

Each row is a building, each column is a year, and values are upgrade IDs.

## Data Requirements

Before running mixed upgrade scenarios, ensure you have downloaded the required data:

```bash
# Download metadata and load curves for all required upgrades
bsf \
  --product resstock \
  --release_year 2024 \
  --weather_file tmy3 \
  --release_version 2 \
  --states "NY CA" \
  --file_type "metadata load_curve_15min" \
  --upgrade_id "0 4 8" \
  --output_directory ./data \
  --sample 100
```

Before a read, `MixedUpgradeScenario` checks that baseline and every upgrade of the scenario is stored for every state of the scenario. If one is missing, it raises a `ScenarioDataNotFoundError` that names the upgrades and the states that lack them:

```
Missing load_curve_hourly data for upgrades: ['2']. States without it: upgrade 2: CT. Please download the required upgrades using bsf.
```

The states of the scenario are the ones you gave it, or with none given, the ones that have baseline metadata. A state you gave it that has no baseline metadata raises `BaselineMetadataNotFoundError`, which names the state, when the scenario is built.

The check is made for the file type that is read, so a scenario can read its metadata while a state lacks load curves. A state that has buildings in the scenario and no load curves of the type at all lacks every upgrade. The error has the same information as attributes: `file_type`, `missing_upgrades` and `states_without`, which gives the states for each missing upgrade.

Load curves can be stored one file per building, in the bulk layout, or both: see [Bulk layout for load curves](usage.md#bulk-layout-for-load-curves). The scenario reads either, and an upgrade or a building counts as stored when either layout holds it.

### Buildings with incomplete load curves

A building can have a load curve at baseline and none at an upgrade, for example when NREL has no load curve for it at that upgrade, or when only part of a state was downloaded. If such a building stayed in the scenario, it would have rows in the years it is at baseline and none from the year it adopts the upgrade. The buildings would differ from year to year, so totals could not be compared across years, and the weights would still count the homes of a building whose load is missing.

So a scenario leaves these buildings out of every year. It works as follows:

- **A scenario is built for one load curve type.** `load_curve_type` sets it when the scenario is made: `"load_curve_15min"`, `"load_curve_hourly"`, `"load_curve_daily"` or `"load_curve_monthly"`. It is hourly unless you say otherwise.
- **A building is in the scenario only if it has a load curve of that type stored at upgrade 0 and at every upgrade of the scenario.** The other buildings are incomplete, and are left out before upgrades are assigned. At that point nobody knows which upgrade a building will get, which is why it needs a load curve at all of them.
- **Every read holds the same buildings.** The metadata, each load curve type, `materialized_scenario`, the CAIRO export and the saved files all come from the one set of buildings and the one assignment of upgrades. Asking for some years returns the same buildings as asking for all of them.
- **The adoption shares are shares of the buildings that remain.** With `sample_n`, the sample is drawn first and the incomplete buildings are then taken out of it, so a scenario can hold fewer than `sample_n` buildings.
- **When no building is incomplete, nothing changes.** With the same seed, the same buildings adopt in the same years as in earlier versions of `bsf`, and no weight is changed.

Take 20 Rhode Island buildings and a scenario in which a quarter of them adopt upgrade 2 in year 0, half by year 1 and all by year 2. Building 373 has an hourly load curve at baseline and none at upgrade 2:

```python
mus = MixedUpgradeScenario(
    data_path="./data",
    scenario_name="example",
    release="res_2024_amy2018_2",
    states="RI",
    random=42,
    scenario={2: [0.25, 0.5, 1.0]},
)
hourly = mus.read_load_curve_hourly().collect()
```

The scenario holds 19 buildings in each of the three years, and 4, 9 and 19 of them are on upgrade 2. Had building 373 stayed in, it would have adopted the upgrade in year 1, with rows in year 0 and none in years 1 and 2.

#### Weights

Each building stands for a number of homes, its `weight` in the metadata. Leaving a building out would lose its homes, so `read_metadata` multiplies the `weight` of the buildings that remain by a factor. The metadata that `save_metadata_parquet` writes has the same weights.

The factor is worked out for each state: the sum of `weight` over the state's sampled buildings, divided by the same sum over the ones that are in the scenario. A state that lost many buildings therefore does not change the weights of another state. In the example every building has a weight of 252.3, so the 20 buildings stand for 5,046 homes. The factor is 5,046 / 4,793.7 = 1.0526, each of the 19 buildings gets a weight of 265.58, and together they still stand for 5,046 homes.

"Before" means the buildings that were sampled. `bsf` does not scale weights up for `sample_n`, here or anywhere else. If the metadata has no `weight` column, nothing is changed.

`weight_factors` returns what was done in each state:

```python
mus.weight_factors()
```

```
┌───────┬───────────┬──────────┬────────────────┬───────────────┐
│ state ┆ buildings ┆ left_out ┆ share_left_out ┆ weight_factor │
╞═══════╪═══════════╪══════════╪════════════════╪═══════════════╡
│ RI    ┆ 20        ┆ 1        ┆ 0.05           ┆ 1.052632      │
└───────┴───────────┴──────────┴────────────────┴───────────────┘
```

A large factor means that few buildings stand for the whole state. Check `share_left_out` before you rely on the results of a state that was downloaded in part.

#### The warning

The first time a scenario needs its buildings, it asks `BuildStockRead.stored_buildings` which ones are stored at each upgrade. If any is incomplete, it logs one warning for the scenario:

```
load_curve_hourly: 1 of the 20 buildings sampled for the scenario (5.0%) have no load curve stored at upgrade 0 or at an upgrade the scenario uses. They are left out of every year, so that each year holds the same buildings.
  RI, upgrade 2: 1 building (example IDs: [373])
In the metadata, the weights of the buildings that remain are multiplied by a factor for each state, so that they still add up to the homes the state's sampled buildings stood for: RI by 1.0526.
To get the missing load curves, run the download again. Per-building files that are already there are left alone:
  bsf --product resstock --release_year 2024 --weather_file amy2018 --release_version 2 --states "RI" --file_type load_curve_hourly --upgrade_id "2" --sample 0 --output_directory data
A building that NREL has no load curve for stays left out after that.
incomplete_buildings() lists them. To keep them in the scenario, with no rows in the years they have no load curve, pass load_curve_type=None.
```

The command downloads every building of the states and upgrades named, and skips the per-building files that are already in the folder: see [Running a download again](usage.md#running-a-download-again). Two cases need more care:

- **The data is in S3.** `bsf` downloads to a disk, so the warning gives a second command that copies the files to the bucket.
- **Only the bulk layout is stored.** A download does not look at the bulk layout, so the command would download every building again. Save the IDs from `incomplete_buildings()` in a file and add `--bldg_ids_file` to download those buildings alone. The scenario reads a building from whichever layout holds it.

If no building of a state is complete, reweighting cannot make up for it, and the scenario raises `NoCompleteBuildingsError` with the same download command.

#### Listing the incomplete buildings

`incomplete_buildings` returns one row for each sampled building that is incomplete, with the upgrades at which it has no load curve:

```python
mus.incomplete_buildings()
```

```
┌───────┬─────────┬──────────────────┐
│ state ┆ bldg_id ┆ missing_upgrades │
╞═══════╪═════════╪══════════════════╡
│ RI    ┆ 373     ┆ [2]              │
└───────┴─────────┴──────────────────┘
```

`mus.sampled_bldgs` holds the buildings that were sampled, and `mus.scenario_bldgs` the ones in the scenario.

#### Other load curve types

A scenario built for hourly load curves can still read the other types, and returns its own buildings for them. If the 15-minute load curves have gaps that the hourly ones don't, a read of 15-minute load curves lacks those buildings in the years they are on an upgrade they have no load curve at. For each such year and upgrade the scenario logs a warning with some of their IDs:

```
load_curve_15min: 1 of the 10 buildings on upgrade 2 in year_idx 1 have no load curve stored at that upgrade, so their rows are missing (example IDs: [373])
```

To check another type before reading it, pass it to `incomplete_buildings`, for example `mus.incomplete_buildings("load_curve_15min")`. To leave out the buildings that are incomplete for 15-minute load curves, build the scenario with `load_curve_type="load_curve_15min"`.

#### What a building is checked against

A building is checked against the upgrades at which its state has at least one load curve of the type stored. If a state has no load curves of the type at an upgrade, no building is left out for that upgrade. Reading that load curve type then raises a `ScenarioDataNotFoundError` that names the state, and the metadata and the CAIRO export still work for every building. The same holds when the scenario covers several states and an upgrade is stored for only some of them.

With `sample_n`, only the sampled buildings are looked at.

#### Keeping every building

`load_curve_type=None` leaves no building out and changes no weight:

```python
mus = MixedUpgradeScenario(..., load_curve_type=None)
```

A building then has no rows in the years it is on an upgrade it has no load curve at, and the warning above is logged for each such year and upgrade.

## Performance Tips

1. **Sampling**: Use `sample_n` to work with a representative subset of buildings
2. **Lazy Evaluation**: `read_*` methods return LazyFrames - only call `.collect()` when you need results
3. **Specific Years**: Read only needed years: `read_metadata(years=[0, 1])` instead of all years, in one call and not one call for each year
4. **State Filtering**: Download and analyze only relevant states

## Example: Complete Analysis Workflow

```python
from buildstock_fetch.mixed_upgrade import MixedUpgradeScenario
from buildstock_fetch.scenarios import uniform_adoption
import polars as pl

# 1. Define adoption scenario
scenario = uniform_adoption(
    upgrade_ids=[4, 8],
    weights={4: 0.7, 8: 0.3},
    adoption_trajectory=[0.1, 0.2, 0.3, 0.4, 0.5],
)

# 2. Initialize scenario reader
mus = MixedUpgradeScenario(
    data_path="./data",
    release="res_2024_tmy3_2",
    states=["NY", "CA"],
    sample_n=5000,
    random=42,
    scenario=scenario,
)

# 3. Read and analyze metadata
metadata = mus.read_metadata().collect()

# 4. Compute adoption statistics by year
adoption_stats = metadata.group_by(["year", "upgrade_id"]).agg([
    pl.count("bldg_id").alias("building_count"),
    pl.col("bldg_id").count().truediv(pl.len()).alias("fraction"),
])

print("Adoption over time:")
print(adoption_stats.sort(["year", "upgrade_id"]))

# 5. Analyze energy consumption by upgrade and year
load_annual = mus.read_load_curve_annual().collect()

energy_by_upgrade = load_annual.group_by(["year", "upgrade_id"]).agg([
    pl.col("out.electricity.total.energy_consumption").sum().alias("total_electricity_kwh"),
    pl.col("out.natural_gas.total.energy_consumption").sum().alias("total_gas_therm"),
])

print("\nEnergy consumption by upgrade scenario:")
print(energy_by_upgrade.sort(["year", "upgrade_id"]))

# 6. Export scenario for CAIRO
mus.export_scenario_to_cairo("./scenario.csv")

print("\nScenario exported to scenario.csv")
```

## See Also

- [BuildStock Fetch Usage Guide](usage.md) - General usage and data downloading
- [API Reference](modules.md) - Complete API documentation
- [NREL End-Use Load Profiles](https://www.nrel.gov/buildings/end-use-load-profiles) - Data source information
