# BuildStock Fetch

A Python CLI tool for downloading building energy simulation data from the National Renewable Energy Laboratory (NREL) ResStock and ComStock projects.

## Table of Contents

- [Background](#background)
- [Key Features](#key-features)
- [Data source](#data-source)
- [Available datasets](#available-datasets)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Examples](#usage-examples)
- [Command Line Interface](#command-line-interface)
- [When downloads fail](#when-downloads-fail)
- [Reading downloaded data](#reading-downloaded-data)
- [Bulk layout for load curves](#bulk-layout-for-load-curves)

## Background

NREL's ResStock and ComStock projects, collectively known as BuildStock, offer a statistically representative snapshot of buildings across the United States. These realistic-but-not-real buildings are then loaded into building energy modeling (BEM) software EnergyPlus, in order to estimate their weather-dependent energy consumption and water use by simulating heating, cooling, lighting, ventilation, and other energy flows.

The simulations output [end-use load profiles](https://www.nrel.gov/buildings/end-use-load-profiles), which NREL releases as open data. But it's also possible to do your own Buildstock simulations using the same building and weather file that NREL uses.

**BuildStock Fetch** is a python library that makes it easy to download NREL's [end-use load profiles](https://www.nrel.gov/buildings/end-use-load-profiles), as well as the [hpxml](https://hpxml-guide.readthedocs.io/en/latest/), weather, and other input files needed to run your simulations using [OCHRE](https://ochre-nrel.readthedocs.io/en/latest/Introduction.html) a lightweight BEM library also developed by NREL.

## Key Features

- **Comprehensive Data Access**: Download physical building characteristics, load and occupancy schedules, simulated load curves, and weather files.
- **Flexible Selection**: Choose specific states, upgrade scenarios, and building types.
- **Organized Output**: Structured file organization by release version, state, and building type.
- **One Way to Read It Back**: `BuildStockRead` reads the downloaded metadata and load curves, from disk or S3, without you needing to know how the files are laid out.

## Data source

BuildStock Fetch (`bsf`) makes it easier to download the files available on [NREL's public aws s3 buckets](https://data.openei.org/s3_viewer?bucket=oedi-data-lake&prefix=nrel-pds-building-stock%2Fend-use-load-profiles-for-us-building-stock%2F).

Besides weather files, all the data that `bsf` allows you to download is on **building units**, either residential dwellings or commercial establishments.

### Buildstock Releases

These units are grouped into **Buildstock releases**, which are defined by:

- **Product**: either ResStock (for residential buildings) or ComStock (for commercial buildings).

- **Release Year**: The year of release. NREL's first release was in 2021, and each subsequent year has seen its own set of new releases.

- **Weather File**: Building energy simulations require weather files, which represent temperature, moisture, solar radiation, and other environmental condition. NREL has usef three different weather files for ComStock and ResStock: `tmy3`, `amy2012`, and `amy2018`.
  - `tmy3` stands for Typical Meteorological Year 3. This is a synthetic weather dataset that represent a "typical" annual weather conditions and were built using historical weather data from 1991-2005.
  - `amy2012` stands for Actual Meteorological Year 2012, and represents actual weather data from 2012.
  - `amy2018` stands for Actual Meteorological Year 2018, and represents actual weather data from 2018.

- **Release Version**: Most releases have only one version, which is version 1. NREL will occasionally correct or update a release, these releases will have versions 1.1 or 2.

- **Upgrades**: that main value of ResStock and ComStock is the ability to run "what if?" scenarios, where building shells and equipment are altered in order to compare the resulting simulated load curve to the current baseline building stock. Each release has its own distinct list of numbered upgrade scenarios, representing various building envelope and equipment upgrades, including weatherization packages, efficient electrical appliances, and so on.

## Available datasets

`bsf` makes it easier to download three kinds of files:

- **Building Unit Metadata**: The metadata table offers information each building unit for each upgrade within each release. This information includes the building unit's `bldg_id`, overall physical characteristics (square footage, number of rooms, etc.), the building envelope, all energy consuming devices, air infilation levels, approximate physical location, income range, and so on. These building units are synthetic, drawn from a stastistical distribution of the US building stock assembled from dozens of surveys and other datasets.

- **End Use Load Profiles**: NREL maps these synthetic buildings to geometric models in EnergyPlus, and runs physics simulations with particular weather files in order to generate energy consumption load curves for every appliances in every building unit in a given release. NREL then publishes these simulation outputs under the [End Use Load Profiles](https://www.nrel.gov/buildings/end-use-load-profiles) data product. These datasets provide detailed simulation input parameters and load outputs, such as fuel consumption by usage type (e.g. space heating/cooling, water heating, lights, etc.), and building conditions (e.g. indoor temperature and humidity, hot water temperature, etc.). NREL publishes these profiles at 15-min time granularity for each building unit in a particular release, as well as yearly aggregates. Load are often needed at the hourly or monthly level for anaysis, so `bsf` plans to offer these pre-aggregated datasets in the future to save you time.

- **Building Simulation Input Data**: NREL also makes available the input files they use to run these simulations, which are the building metadata in [HPXML format](https://hpxml.nrel.gov/), equipment and occupancy schedule files, and weather files. You can use these input files to run your own simulations of Buildstock building units, either in EnergyPlus (via [buildstock-batch](https://buildstockbatch.readthedocs.io/en/stable/)) or in [OCHRE](https://www.nrel.gov/grid/ochre), a new building energy simulation tool developed by NREL. OCHRE is meant to be lighter-weight alternative to other numerical simulation softwares such as EnergyPlus or TRNSYS. OCHRE requires as input a building HPXML file that provides information on the building envelope and HVAC and water heating equipment, the schedule files that provide load profiles for non-controllable appliance use such as lights or dishwasher and occupancy levels, and weather files. Each building HPXML file has a corresponding weather station ID based on its location, and `bsf` can fetch this for you too.

## Installation

### Prerequisites

- Python 3.9 or higher
- `pip` or `uv` package manager

### Install from Source

BuildStock Fetch is not yet available as a published library on PyPI. In the meantime, the library can be installed directly from the GitHub repository using:

```bash
pip3 install git+https://github.com/switchbox-data/buildstock-fetch.git@main
```

## Quick Start

To download data with BuildStock Fetch, you must specify the following variables: product type, release year, weather file type, release version, upgrade scenarios, state, types of files to download, and output directory. Once these inputs have been specified, BuildStock Fetch will first resolved the individual `bldg_ids` correspond to this  selection, and then download the requested files pertaining to each building unit to the specified output directory.

### Interactive Mode

The easiest way to get started is using the interactive CLI:

```bash
bsf
```

This will guide you through:

1. Selecting product type (ResStock/ComStock)
2. Choosing release year
3. Choosing the weather file type
4. Choosing the release version
5. Selecting the upgrade scenarios (you can choose multiple)
6. Selecting the state (you can choose multiple)
7. Selecting the file types to download (you can choose multiple)
8. Specifying the output directory for the downloaded files.

The interactive CLI mode only shows valid release options and file types, based on what's currently available on NREL's s3 bucket.

#### Downloading a sample

Once all the inputs have been collected, BuildStock Fetch will ask whether to download all files for the release, or just a sample. Each release has around 10,000 to 30,000 building units associated with it. If the user wishes to download just a small sample, they can specify the number of files to download for each state-upgrade version pair.

You can also specify the sample size via `--sample` command-line argument. Use `0` to download all files.

#### Downloading specific buildings

If you already know which buildings you want, pass them with `--bldg_ids_file`, and BuildStock Fetch will skip every other building in the selected states and upgrades. The file can be:

- a CSV or Parquet file with a `bldg_id` column (other columns are ignored), or
- a text file with one building ID per line (blank lines and lines starting with `#` are skipped).

```bash
bsf \
  --product resstock \
  --release_year 2025 \
  --weather_file amy2018 \
  --release_version 1 \
  --states "CA" \
  --file_type "load_curve_15min" \
  --upgrade_id "19" \
  --output_directory ./data \
  --bldg_ids_file my_buildings.csv \
  --sample 0
```

BuildStock Fetch warns you about any IDs it can't find in the selected release, states, and upgrades. `--sample` is applied after the filter, so `--sample 0` downloads every listed building, and `--sample 10` downloads up to 10 of them per state-upgrade pair. Without `--sample`, you'll be asked whether to download all of the matching buildings or a sample.

### Direct Command Line

You can also use specify the buildstock release, file types, and geography in one go, using direct command line arguments:

```bash
bsf \
  --product resstock \
  --release_year 2022 \
  --weather_file tmy3 \
  --release_version 1 \
  --states "CA NY" \
  --file_type "metadata load_curve_15min" \
  --upgrade_id "0 1" \
  --output_directory ./data \
  --sample 0
```

`bsf` will warn you if you've specified an invalid buildstock release, state, file type, upgrade, or output directory.

You can provide only some of the arguments, in which case the app will launch in interactive mode, and ask for parameters you did not provide yet.

### Specifying the number of concurrent downloads

By default, `bsf` will limit the number of concurrent downloads to 15. You may increase or decrease that number by providing `--tasks <number>` command-line argument (i.e. `--tasks: 5` will limit concurrent downloads to 5 files at a time)

### Output Structure

The `--output_directory` option specifies the top directory where the files will be downloaded. From there, the files will be organized as:

```
output_directory/
└── release_name/
    └── file_type/
        └── state/
            └── bldgid1_file
            └── bldgid2_file
            └── ...
```

To read the metadata and load curves back, use `BuildStockRead` rather than these paths: see [Reading downloaded data](#reading-downloaded-data).

A release folder can also hold `download_errors.csv`, the list of load curves that could not be downloaded: see [When downloads fail](#when-downloads-fail).

## Usage Examples

### Example 1: Download Metadata for California

```bash
bsf \
  --product resstock \
  --release_year 2022 \
  --weather_file tmy3 \
  --release_version 1 \
  --states CA \
  --file_type metadata \
  --upgrade_id 0 \
  --output_directory ./california_data
```

### Example 2: Download Sample Building Files

```bash
bsf \
  --product comstock \
  --release_year 2024 \
  --weather_file amy2018 \
  --release_version 1 \
  --states "CA TX NY" \
  --file_type "hpxml schedule" \
  --upgrade_id "0 1 2" \
  --output_directory ./sample_buildings
```

**Output Structure:**

```
sample_buildings/
└── com_2024_amy2018_1/
    ├── hpxml/
    │   ├── CA/
    │   │   ├── bldg_id1_up_0.xml
    │   │   ├── bldg_id1_up_1.xml
    │   │   ├── bldg_id1_up_2.xml
    │   │   ├── bldg_id2_up_0.xml
    │   │   ├── ...
    │   ├── TX/
    │   │   ├── bldg_id1_up_0.xml
    │   │   ├── bldg_id1_up_1.xml
    │   │   ├── ...
    │   └── NY/
    │   │   ├── bldg_id1_up_0.xml
    │   │   ├── bldg_id1_up_1.xml
    │   │   ├── ...
    └── schedule/
        ├── CA/
        │   ├── bldg_id1_up_0_schedule.csv
        │   ├── bldg_id1_up_1_schedule.csv
        │   ├── bldg_id1_up_2_schedule.csv
        │   ├── bldg_id2_up_0_schedule.csv
        │   ├── ...
        ├── ...
```

### Example 3: Download Load Curves for Analysis

```bash
bsf \
  --product resstock \
  --release_year 2022 \
  --weather_file tmy3 \
  --release_version 1 \
  --states "CA MA NY" \
  --file_type "load_curve_15min" \
  --upgrade_id "0 1" \
  --output_directory ./load_analysis
```

## Command Line Interface

### Interactive Mode

When run without arguments, BuildStock Fetch launches an interactive interface:

```
BuildStock Fetch Interactive CLI
Welcome to the BuildStock Fetch CLI!
This tool allows you to fetch data from the NREL BuildStock API.
Please select the release information and file type you would like to fetch:

Select product type: [resstock, comstock]
Select release year: [2021, 2022, 2023, 2024, ...]
Select weather file: [tmy3, amy2012, amy2018]
Select release version: [1, 1.1, 2]
Select upgrade ids: [0, 1, 2, 3, 4, 5, 6, 7, ...]
Select states: [AL, AZ, AR, CA, ...]
Select file type: [hpxml, schedule, metadata, load_curve_15min, ...]
Select output directory: ./data
```

### Command Line Options

| Option | Short | Description | Example |
|--------|-------|-------------|---------|
| `--product` | `-p` | Product type (resstock/comstock) | `--product resstock` |
| `--release_year` | `-y` | Release year | `--release_year 2022` |
| `--weather_file` | `-w` | Weather file type | `--weather_file tmy3` |
| `--release_version` | `-r` | Release version | `--release_version 1` |
| `--states` | `-st` | States (space-separated) | `--states "CA NY TX"` |
| `--file_type` | `-f` | File types (space-separated) | `--file_type "metadata hpxml"` |
| `--upgrade_id` | `-u` | Upgrade IDs (space-separated) | `--upgrade_id "0 1 2"` |
| `--output_directory` | `-o` | Output directory | `--output_directory ./data` |
| `--sample` | `-sm` | Number of buildings to download for each state and upgrade. `0` downloads all of them. Without it, `bsf` asks | `--sample 10` |
| `--bldg_ids_file` | `-b` | Only download the building IDs in this file (CSV, Parquet or text) | `--bldg_ids_file my_buildings.csv` |
| `--tasks` | `-t` | Number of files to download at the same time, 1 to 100. Default 15 | `--tasks 5` |
| `--connections` | | Number of HTTP connections to keep open. Default: same as `--tasks` | `--connections 10` |
| `--processing_tasks` | | Number of downloaded files to process at the same time. Default: number of CPUs | `--processing_tasks 4` |
| `--redownload` | | Download every load curve again. Without it, load curves that are already in the output directory are left alone: see [Running a download again](#running-a-download-again) | `--redownload` |
| `--loglevel` | | How much to log: `critical`, `error`, `warning`, `info` or `debug`. Default `error` | `--loglevel warning` |
| `--logmem` | | Log memory use every 10 seconds | `--logmem` |
| `--version` | | Print the version and exit | `--version` |

You can also run

```bash
bsf --help
```

to see these options

### Available File Types

- **`hpxml`**: Building energy model files in HPXML format
- **`schedule`**: Occupancy and equipment schedules
- **`metadata`**: Building characteristics and metadata
- **`load_curve_15min`**: 15-minute resolution load profiles
- **`load_curve_hourly`**: Hourly resolution load profiles
- **`load_curve_daily`**: Daily resolution load profiles
- **`load_curve_monthly`**: Monthly resolution load profiles
- **`load_curve_annual`**: Annual resolution load profiles

### Python API

You can also download from Python. `fetch_bldg_data` is the function the `bsf` command itself calls, so both give the same files for the same request.

```python
from buildstock_fetch.main import fetch_bldg_ids, fetch_bldg_data
from pathlib import Path

# Get building IDs for a specific state
bldg_ids = fetch_bldg_ids(
    product="resstock",
    release_year="2022",
    weather_file="tmy3",
    release_version="1",
    state="CA",
    upgrade_id="0"
)

# Download data for the first 10 buildings
downloaded_paths, failed_downloads = fetch_bldg_data(
    bldg_ids=bldg_ids[:10],
    file_type=("metadata", "load_curve_15min"),
    output_dir=Path("./data")
)
```

#### Options of `fetch_bldg_data`

| Argument | Default | Description |
|----------|---------|-------------|
| `bldg_ids` | required | The buildings to download: what `fetch_bldg_ids` returns. They can span several states, upgrades and releases. |
| `file_type` | required | The file types to download for each building, such as `("metadata", "load_curve_hourly")`. See [Available File Types](#available-file-types); `weather` and `trip_schedules` are accepted too. |
| `output_dir` | required | Folder to write to. Files go under `<release>/<file type>/state=<state>/upgrade=<upgrade>/`; trip schedules have no `upgrade` folder. |
| `max_tasks` | `15` | Number of files to download at the same time. Same as `--tasks`. |
| `max_workers` | none | The older name for `max_tasks`. Pass one or the other. |
| `max_connections` | same as `max_tasks` | Number of HTTP connections to keep open. Same as `--connections`. |
| `max_processing_tasks` | number of CPUs | Number of downloaded files to process at the same time. Same as `--processing_tasks`. |
| `redownload` | `False` | Download every load curve again. Same as `--redownload`: see [Running a download again](#running-a-download-again). |
| `weather_states` | none | No longer needed, and ignored. Weather files are downloaded for every state the release has them for. |

`max_tasks`, `max_connections`, `max_processing_tasks` and `redownload` must be passed by name.

#### What `fetch_bldg_data` returns

Two lists:

1. The path of every file written.
2. The path of every file that was attempted and could not be written. The reason for each is logged. A failed download does not raise an error, so check this list.

Weather files and trip schedules exist for a few states only. Where a release does not have them for a state, nothing is attempted: a warning is logged, and the file is in neither list.

The two lists come as a `FetchResult`, which unpacks as above (`paths, failed = fetch_bldg_data(...)`) and has more detail as attributes:

| Attribute | What it holds |
|-----------|---------------|
| `failures` | One entry per file in the second list: its `path`, its `file_type`, the `reason` and, for load curves, the `building` and the `kind` (`"not_found"`, `"network"` or `"processing"`: see [Three kinds of failure](#three-kinds-of-failure)). |
| `not_found_failures` | The load curves NREL does not have. No download can get them. |
| `network_failures` | The load curves whose download failed. Running the same request again may get them. |
| `processing_failures` | The load curves that were downloaded but could not be built. Running the same request again gives the same error. |
| `ok` | `True` when nothing is missing except files NREL does not have. |
| `already_there` | The load curves that were not downloaded because a complete copy was already there. |
| `error_logs` | The path of each [error log](#the-error-log) that has rows. |

A request that cannot be right raises a `ValueError` before anything is downloaded: an unknown file type, a file type the release does not offer, or a building that is not in its release and state.

The `bsf` command prints the same lists as counts. Its exit code is described under [The exit code](#the-exit-code).

#### In a notebook

`fetch_bldg_data` works in a Jupyter notebook as it does in a script. Interrupting the cell stops the download.

## When downloads fail

A download of a whole state asks NREL for tens of thousands of files, and some of those requests fail. `bsf` writes every file it can, tells you which ones it couldn't, and downloads only those when you run the same request again.

This section is about load curves (`load_curve_15min`, `load_curve_hourly`, `load_curve_daily` and `load_curve_monthly`), which are downloaded one building at a time. The other file types are downloaded as before: a failure is retried, listed in the summary, and ends `bsf` with exit code 1.

### Three kinds of failure

| Kind | What happened | What `bsf` does |
|------|---------------|-----------------|
| `not_found` | NREL does not have the building's file. Its server answers 404. | Asks once and moves on. Asking again cannot help. |
| `network` | The download failed: a dropped connection, a timeout, a server error, or a file that arrives damaged. | Tries the building up to 9 times, waiting longer between tries. If it still fails, tries it once more after every other building has finished, because a bad connection has often recovered by then. |
| `processing` | The file was downloaded whole, and `bsf` could not build the load curve from it. | Writes the other load curves of the building and does not download it again: the same file would give the same error. |

A file counts as damaged when it cannot be read as Parquet or does not hold a whole year of rows: 8,760 rows for an hourly load curve, and 35,040 for a 15-minute one. The two 2022 ResStock releases with 2012 weather (`res_2022_amy2012_1` and `res_2022_amy2012_1.1`) include 29 February, so theirs have 8,784 and 35,136.

A network failure is worth running the download again for. A processing failure is not: it points to a problem in the file or in `bsf`, and the `error` column of the log says what it was.

Before it finishes, `bsf` compares the files you asked for with the files that are there. A file that is missing for any reason is reported, whether or not a download of it failed.

### The error log

The load curves that are missing are listed in `download_errors.csv` in the release folder, for example `data/res_2024_amy2018_2/download_errors.csv`. It has one row per missing file:

| Column | Meaning |
|--------|---------|
| `bldg_id`, `release`, `state`, `upgrade`, `file_type` | The file that is missing. |
| `kind` | `not_found`, `network` or `processing`. |
| `error` | The last error for this file. |
| `time` | When it last failed, in UTC. |
| `bsf_version` | The version of `bsf` that tried to download it. |

```
bldg_id,release,state,upgrade,file_type,kind,error,time,bsf_version
135603,res_2024_amy2018_2,NY,0,load_curve_hourly,not_found,HTTPStatusError: Client error '404 Not Found' for url ...,2026-12-29T18:04:11+00:00,1.7.1
318905,res_2024_amy2018_2,NY,0,load_curve_hourly,network,ReadTimeout: ,2026-12-29T18:11:52+00:00,1.6.7
```

The log says what is missing now, not what has ever failed. Each download replaces the rows of the files it asked for: a file that arrived is taken out, and a file that is still missing gets its latest error. Rows of files that the download did not ask for, such as another state's, are kept. When nothing is missing, the log is deleted.

The log is in the release folder and not in a data folder such as `load_curve_hourly/state=NY/upgrade=00/`, because Polars refuses to scan a folder that also holds a file of another type. If you copy a release folder to S3, copy the log with it, so that [the reader can warn about the missing buildings](#missing-buildings-when-reading).

### The exit code

| What is missing after the download | Exit code of `bsf` |
|------------------------------------|--------------------|
| Nothing | 0 |
| Only files NREL does not have | 0, with a warning that counts them |
| At least one file with a network or processing failure | 1 |

A script that runs `bsf` can therefore stop on exit code 1. It does not stop for buildings that no download can get. Running the same command again gets the files with a network failure. If it still exits with code 1 and the summary says files "were downloaded but could not be built", running it again will not help.

`fetch_bldg_data` never raises for a failed download. Check `ok` on what it returns:

```python
result = fetch_bldg_data(bldg_ids, ("load_curve_hourly",), "./data")
if not result.ok:
    raise RuntimeError(
        f"{len(result.network_failures)} files failed to download and"
        f" {len(result.processing_failures)} could not be built"
    )
```

### Running a download again

Run the same command, or the same `fetch_bldg_data` call, again. Load curves that are already in the output directory are left alone, and only the missing ones are downloaded. A building that lacks one of the load curve types you asked for is downloaded again, and only the types it lacks are written.

Buildings NREL does not have are asked for again, once each. That costs one short request per building.

To download every load curve again, including the ones that are there, add `--redownload` (or `redownload=True`).

A load curve file gets its name only when it is complete. It is written in a scratch folder in the release folder (`.incomplete/`), checked, and then renamed. So a run that is killed halfway leaves no damaged file in the data folders, and the next run does not mistake a half-written file for a finished one. The scratch folder is removed at the end of a download that finishes.

### Missing buildings are not filled in

`bsf` does not put zeros or averages in place of a building it could not download. Each building stands for a few hundred homes, so whether to leave a missing building out, reweight the others or do something else is a choice for whoever does the analysis. The error log gives the list of buildings to decide about.

`MixedUpgradeScenario` is the exception: it leaves out the buildings that lack a load curve at an upgrade it uses, and scales up the weights of the others. See [Buildings with incomplete load curves](mixed_upgrades.md#buildings-with-incomplete-load-curves).

### Missing buildings when reading

When `BuildStockRead` reads load curves, it checks the error log. If the log lists buildings that the read covers (the same load curve type, state and upgrade, and in the building list or sample if there is one), it warns (`MissingBuildingsWarning`) and says how many:

```
load_curve_hourly: 12 of the buildings this read covers could not be downloaded, so their rows are missing (9 that NREL does not have, 3 whose download failed and may work if it is run again). They are listed in data/res_2024_amy2018_2/download_errors.csv
```

The read still returns the rows of every other building. The warning is the same for both [layouts](#bulk-layout-for-load-curves), because the bulk layout is written from what was downloaded. A sum or an average over the result leaves those buildings out.

The warning comes from the error log, so it only covers buildings a download reported. To check the folder itself, for example after files were copied or deleted, ask [which buildings are stored](#which-buildings-are-stored).

## Reading downloaded data

`BuildStockRead` is the main interface for reading what `bsf` downloads. Use it for metadata and load curves, instead of opening the Parquet files by path with Polars, pandas or DuckDB.

```python
from buildstock_fetch.read import BuildStockRead

# The folder given to bsf as --output_directory, on disk or in S3, and the release that was downloaded
bsr = BuildStockRead("./data", "res_2024_amy2018_2", states="NY")

metadata = bsr.read_metadata(upgrades="0").collect()
curves = bsr.read_load_curve_hourly(
    upgrades=["0", "4"],
    building_ids=[101, 105, 230],
    columns=["bldg_id", "timestamp", "out.electricity.total.energy_consumption"],
).collect()
```

Every read returns a Polars `LazyFrame`, so nothing is read until you call `.collect()`.

| Method | Reads |
|--------|-------|
| `read_metadata` | Building characteristics |
| `read_load_curve_15min`, `read_load_curve_hourly`, `read_load_curve_daily`, `read_load_curve_monthly` | Load curves, from per-building files or the [bulk layout](#bulk-layout-for-load-curves) |
| `read_load_curve_annual` | Annual load curves |
| `read_parquets` | Any of the above, with the file type given as an argument |
| `stored_buildings` | No data: it lists [which buildings have load curves stored](#which-buildings-are-stored), and in which layout |
| `stored_upgrades` | No data: it lists [which upgrades each state has stored](#which-upgrades-are-stored), for any file type |

Reading through `BuildStockRead` matters because where and how the files are stored is `bsf`'s business, and it changes:

- **Load curves have two layouts.** A folder can hold one file per building, the bulk layout, or both. `BuildStockRead` finds both and reads the one that is faster for the buildings you ask for: see [Reading either layout](#reading-either-layout). Code that opens `load_curve_hourly/state=NY/upgrade=00/*.parquet` itself sees only one of them, and finds no files in a folder that is stored in the bulk layout only.
- **The same rows and columns come back whichever layout is read**, with `state` and `upgrade` added as columns.
- **A building stored in either layout is returned.** Where the two layouts hold different buildings, each building is read from a layout that holds it: see [When the layouts hold different buildings](#when-the-layouts-hold-different-buildings).
- **Buildings that could not be downloaded are warned about.** A read that covers them says how many are missing: see [Missing buildings when reading](#missing-buildings-when-reading).
- **Upgrades are checked.** Asking for an upgrade that the release doesn't have, or that isn't downloaded for every state you named, raises an error that names the upgrade and lists the ones that are there. The error names the states that lack it. With no upgrade asked for, every upgrade that is downloaded is read, for each state that has it. See [Which upgrades are stored](#which-upgrades-are-stored).
- **Metadata of upgrade 0 has fewer columns than the other upgrades.** `read_metadata` puts them in one table and leaves the missing values empty.
- **The same code reads a folder on your disk and a folder in S3.**
- **`sample_n` and `random` pick a sample of buildings once**, and every read of that reader returns those buildings.

HPXML files, schedules and weather files are not tables, and `BuildStockRead` does not read them. Open those by their path: see [Output Structure](#output-structure).

To combine several upgrades into adoption scenarios over time, use `MixedUpgradeScenario`, which reads through `BuildStockRead`: see [Mixed Upgrade Scenarios](mixed_upgrades.md).

## Bulk layout for load curves

`bsf` downloads load curves as one Parquet file per building. That is slow to read when you need many buildings, most of all from S3, because every file costs at least one request. The bulk layout holds the same rows in a few large files, sorted by PUMA, in a folder of its own next to the per-building one:

```
data/res_2024_amy2018_2/
├── load_curve_hourly/state=RI/upgrade=00/         one file per building
│   ├── 100-0.parquet
│   └── ...
└── load_curve_hourly_bulk/state=RI/upgrade=00/    the bulk layout
    ├── part-00000.parquet
    ├── ...
    └── part-00007.parquet
```

In the bulk layout:

- Buildings are sorted by `in.puma`, then `bldg_id`, and each building's rows by `timestamp`. A reader that filters on `in.puma` can skip the row groups it doesn't need.
- Buildings are split evenly into files, and each file evenly into row groups. A building is never split across two row groups.
- A row group holds at most 560,640 rows and a file at most 2,242,560. For hourly data that is 64 buildings per row group and 256 per file; for 15-minute data, 16 and 64.
- Two columns are added at the end: `in.puma`, and `bsf_version`, the version of `bsf` that downloaded the building. `bsf_version` is empty when the version isn't known.

It covers the four load curve types that `bsf` writes one file per building: `load_curve_15min`, `load_curve_hourly`, `load_curve_daily` and `load_curve_monthly`.

A download still writes per-building files. For now, the bulk layout is made by converting a folder you already have. `BuildStockRead` reads either layout, and where both are stored it reads the one that is faster for the buildings you ask for: see [Reading either layout](#reading-either-layout).

### Converting a folder

`bsf convert` takes two arguments: the data folder, on disk or in S3, and the name of a release folder inside it. It writes the other layout next to what that release folder holds. The files it reads are left as they are.

```bash
# Per-building files to the bulk layout, for every load curve type, state and upgrade of the release
bsf convert ./data res_2024_amy2018_2

# Only New York's hourly curves, recording which bsf version downloaded them
bsf convert ./data res_2024_amy2018_2 --file_type load_curve_hourly --states NY --bsf_version 1.6.7

# The bulk layout back to per-building files, for the buildings listed in a file
bsf convert ./data res_2024_amy2018_2 --to per_building --bldg_ids_file my_buildings.csv

# Whichever layout is missing: per-building files where only the bulk layout is stored, and the other way round
bsf convert ./data res_2024_amy2018_2 --to both

# A release folder in S3: read from the bucket and written back to it
bsf convert s3://my-bucket/data res_2024_amy2018_2 --states NY
```

The release folder can have any name. It doesn't have to be a release `bsf` downloads.

Writing the bulk layout needs each building's PUMA, and reads it from the release's own metadata: `<release>/metadata/state=XX/upgrade=NN/*.parquet`, the layout `bsf` downloads. If a state to convert has no metadata there, the conversion stops before it writes anything. To read the PUMAs from somewhere else, pass `--metadata` with a path inside the data folder: a metadata folder in that layout, or one Parquet file with a `bldg_id` column and a PUMA column.

```bash
# A copy of a release that has no metadata of its own: take the PUMAs from the original's
bsf convert ./data my_copy --metadata res_2024_amy2018_2/metadata
```

`--to` says which layout to write:

| `--to` | Reads | Writes |
|--------|-------|--------|
| `bulk` (the default) | Per-building files | The bulk layout |
| `per_building` | The bulk layout | Per-building files, one per building |
| `both` | Whichever of the two is stored | The other one |

`--to both` decides for each load curve type, state and upgrade on its own, so one run can write the bulk layout for one state and per-building files for another.

Where both layouts are already stored, it checks that the two hold the same buildings: every building in the bulk files has a per-building file, and the other way round. If they do, it writes nothing. If they don't, it completes both, so that each holds every building of either:

1. The buildings that only the bulk layout has get a per-building file, written from the bulk files.
2. If some buildings have a per-building file only, the bulk folder is written again from the per-building files, which now hold every building. The new folder takes the place of the old one without `--replace`, because nothing is lost: it holds every building the old one did.

The summary lists the folders it completed, with the number of buildings each layout was missing. Three things to know about this:

- The check compares which buildings are there, not their rows. A building counts as having a per-building file when the folder holds a file with the name `bsf` gives it, `<bldg_id>-<upgrade>.parquet`.
- When the bulk folder is written again, a building that was in both layouts gets the rows of its per-building file. It keeps the `bsf_version` the old bulk folder recorded for it; a building that is new to the bulk folder gets the one you pass as `--bsf_version`, or none.
- Writing the bulk folder again needs the PUMA of every building, so the metadata has to list them all. If it doesn't, the conversion stops before it writes anything.

| Option | Description |
|--------|-------------|
| `--to` | The layout to write: `bulk` (the default), `per_building` or `both` |
| `--file_type`, `-f` | Load curve types to convert (space-separated). Default: all found |
| `--states`, `-st` | States to convert (space-separated). Default: all found |
| `--upgrade_id`, `-u` | Upgrade IDs to convert (space-separated). Default: all found |
| `--metadata` | When writing the bulk layout: where each building's PUMA is read from, as a path inside the data folder. Default: the release's own `metadata` folder |
| `--bsf_version` | When writing the bulk layout: the `bsf` version that downloaded the files. The files don't record it, so the column stays empty unless you pass it. Not with `--to per_building` |
| `--bldg_ids_file`, `-b` | With `--to per_building`: only write these buildings. Same file formats as for a download |
| `--rows_per_row_group` | When writing the bulk layout: the most rows in a row group. Default 560,640 |
| `--rows_per_file` | When writing the bulk layout: the most rows in a file. Default 2,242,560 |
| `--replace` | When writing the bulk layout: delete what a target folder already holds, and write the converted data in its place. When writing per-building files: overwrite the files of the buildings being converted |
| `--workers` | Number of files to work on at the same time. Default 4 |

The same conversion from Python:

```python
from buildstock_fetch.bulk import convert_load_curves

conversion = convert_load_curves(
    "./data",
    "res_2024_amy2018_2",
    to="bulk",
    file_types=["load_curve_hourly"],
    states=["NY"],
    bsf_version="1.6.7",
)
for folder in conversion.folders:
    print(folder.layout, folder.target, folder.buildings, folder.files)
```

For S3, pass the data folder as a string: `convert_load_curves("s3://my-bucket/data", "res_2024_amy2018_2")`.

### Converting in S3

Give `bsf convert` an `s3://` location and it reads the files from the bucket and writes the converted ones back to it. Nothing is stored on your disk, so you don't need to download the folder first or upload it afterwards.

- **Credentials and region** come from your usual AWS settings: the same environment variables, profile or instance role that the `aws` command uses. The conversion needs to list, read, write and delete objects under the release folder.
- **Run it close to the bucket.** Every file is read over the network, and a state has thousands of per-building files. From a machine in the bucket's AWS region, such as an EC2 instance, that is fast and has no transfer cost. From a laptop, the whole state travels down and up again over your own connection.
- **The last step is not instant in S3.** The converted files are first written under a temporary name in the same bucket (`.bsf-convert-...` inside the release folder) and then copied to their place, because S3 cannot rename a folder. That copy happens inside S3, without the data passing through your machine, and is short next to the conversion itself. If the process is killed during the copy, the target folder holds only some of the files: run the same command again with `--replace`. Up to that step, a conversion that fails leaves the bucket as it was. A process that is killed outright can also leave unfinished uploads behind, which don't show up as files; a bucket lifecycle rule for incomplete multipart uploads removes them.
- **`--replace` when writing the bulk layout** deletes the files of the old bulk folder before it copies the new ones in. In a bucket with versioning turned on, S3 keeps the old files as earlier versions.
- **A converted file can be at most 5 GB,** the most S3 copies in one step. Files at the default sizes are far below that (about 350 MB for hourly data). The conversion checks this before it changes the target.

### What to know before converting

- **Existing data is never overwritten by accident.** The conversion checks before it writes anything, and stops if it would overwrite data:
    - *To bulk:* it stops if the bulk folder already holds data. With `--replace`, the new folder takes the place of the old one.
    - *To per-building:* files are added next to the ones already there, so you can convert one list of buildings now and another later. It stops only if a building it would write already has a file. With `--replace`, those buildings' files are overwritten; other buildings' files are never touched.
    - *To both:* a folder stored in one layout is written in the other as above. A folder stored in both layouts with different buildings is the one case where a bulk folder is written again without `--replace`: the new one holds every building the old one did, and those that only had a per-building file.
- **A conversion that fails or is interrupted leaves the target as it was.** Everything is first written under a temporary name (`.bsf-convert-...` inside the release folder) and moved into place when it is complete. If the process is killed outright, that temporary folder can be left behind; it is safe to delete. For the one exception in S3, see [Converting in S3](#converting-in-s3).
- **Space.** The source files stay, so the conversion needs room for a second copy of what it converts, on the disk or in the bucket that holds the release folder.
- **Memory and time.** Each worker holds one row group in memory and needs about 1.5 GB at the default sizes. Converting Rhode Island's hourly curves on disk (1,911 buildings, 2.9 GB) on a 10-core laptop took 13 seconds and peaked at 6.6 GB with the default 4 workers, and 31 seconds and 2.1 GB with `--workers 1`.
- **PUMAs come from the release's metadata,** or from the metadata you name with `--metadata`. A building's PUMA doesn't depend on the upgrade, so the metadata of any upgrade of its state will do. A state with no metadata stops the conversion before anything is written, and so does a building that the metadata of its state doesn't list. Writing per-building files needs none of this, because the PUMA is already in the bulk files.
- **Going back to per-building files drops `in.puma` and `bsf_version`,** so the files have the same columns as the ones `bsf` downloads and can share a folder with them.
- **All files of a folder must have the same columns.** If they don't, for example because they were downloaded with different `bsf` versions, the conversion stops and names the columns that differ.
- **ComStock releases that list a building once per county** (`com_2024_amy2018_2` and the 2025 releases) are not covered, because their metadata gives such a building more than one PUMA.

### Reading either layout

`BuildStockRead` finds load curves in both folders. You don't say which layout to read:

```python
from buildstock_fetch.read import BuildStockRead

bsr = BuildStockRead("s3://my-bucket/data", "res_2024_amy2018_2", states="NY")
curves = bsr.read_load_curve_hourly(
    upgrades="0",
    building_ids=my_buildings,
    columns=["bldg_id", "timestamp", "out.electricity.total.energy_consumption"],
)
```

The rows and the columns are the same whichever layout is read, and `state` and `upgrade` are added as before. `in.puma` and `bsf_version` are left out unless you name them in `columns`, which reads the bulk layout. The order of the rows is not the same: sort if it matters.

Which layout is read is decided for each state and upgrade:

| What is stored | No building list | A building list, or `sample_n` |
|----------------|------------------|--------------------------------|
| Per-building files only | Per-building files | The listed buildings' files, by name |
| Bulk layout only | Bulk layout | Bulk layout, and a [warning](#when-per-building-files-are-missing) if per-building files would be much faster |
| Both | Bulk layout | Whichever has the lower estimate |

An upgrade counts as available when either layout holds it, and so does a building.

Give the columns you need as `columns=`, not with `.select()` afterwards. The estimate counts the columns given there, and counts every column when there are none, which makes the bulk layout look far more expensive than it is.

#### How the reader chooses a layout

Neither layout is faster for every read. Per-building files cost a few requests per building, however the buildings are spread. The bulk layout costs few requests, but a row group is downloaded whole, with the 63 buildings you didn't ask for. So what matters is where the listed buildings sit in the files. For each layout the reader estimates

```
seconds = bytes to download ÷ download speed  +  requests ÷ 10 × seconds per request
```

and reads the layout with the lower estimate. About 10 requests are under way at a time, hence the ÷ 10.

- **Bulk layout.** The reader looks up the PUMA of every listed building in the building list that ships with `bsf`, and filters "this PUMA and these buildings, or that PUMA and those buildings". From the footers of the bulk files it works out which row groups that filter leaves, with the rule Polars itself uses to skip row groups. The bytes are those row groups' selected columns; the requests are a few per file and per row group.
- **Per-building files.** The reader asks S3 for the size of each listed building's file. The bytes are the selected columns of those files; the requests are four or five per file: its size, its footer in two reads, and its data.

No data is downloaded to decide. The footers are read once per reader and kept. Polars only decompresses the rows that pass the filter, which are the same rows in both layouts, so the estimate counts downloading only.

For example, take 230 of New York's 33,790 buildings and five columns, read from a laptop at 12 MB per second and 90 ms per request:

| The 230 buildings are | Bulk layout | Per-building files | Read |
|-----------------------|-------------|--------------------|------|
| All in one PUMA | 2 files, 5 row groups, 13 MB: about 1 s | 230 files, 22 MB: about 12 s | Bulk layout |
| Scattered across the state | 115 files, 201 row groups, 529 MB: about 51 s | 230 files, 22 MB: about 12 s | Per-building files |

For a list scattered across New York, the estimate changes over to the bulk layout at about these sizes:

| Connection | A few columns | All 142 columns |
|------------|---------------|-----------------|
| EC2 in the bucket's region (400 MB per second, 15 ms per request) | 450 buildings | 13,500 buildings |
| Laptop (12 MB per second, 90 ms per request) | 2,400 buildings | 25,500 buildings |

These numbers come from the estimate, for a made-up state with the size and layout of New York's hourly load curves. What has been checked against real reads:

- The row groups, the requests and the bytes the estimate counts match what Polars does, for both layouts. The tests check this.
- For per-building files read from S3 on a laptop, the estimate was within a quarter of the real time for reads of 60 to 120 files, and it was 0.6 s under on a read of 12 files that took 1.3 s.
- Reads of the bulk layout from S3 have not been timed against the estimate yet.

On a disk both layouts read in well under a second for a few hundred buildings, and the estimate, which counts downloading, is not a good guide to the small differences there.

The reader logs each choice at `INFO` level, with both estimates, and keeps the choices of the last read in `bsr.last_layout_choices`:

```
load_curve_hourly, NY, upgrade 0: reading the bulk layout. It has the lower estimate for these 230 buildings. Bulk layout: about 1 s (2 files, 16 requests, 13 MB). Per-building files: about 12 s (230 files, 1,149 requests, 22 MB).
```

Two things the choice relies on:

- **The two folders hold the same buildings.** If a listed building that the building list puts in the state has no per-building file, the bulk layout is read. Every listed building that is stored in the layout that is read is returned; the building list is only used to find buildings faster.
- **A bulk folder stores each building under the PUMA the building list gives it.** `bsf convert` takes the PUMA from the release's metadata, which is where the building list got it, so the two agree for data downloaded from NREL. For a folder written with other PUMAs by `write_bulk_load_curves`, the reader notices and filters by building ID alone, which skips far fewer row groups.

#### Settings

| Argument | Where | What it does |
|----------|-------|--------------|
| `layout` | `read_load_curve_*`, `read_parquets` | `"auto"` (the default) chooses. `"bulk"` or `"per_building"` reads that layout, and raises `LayoutNotFoundError` where it isn't stored |
| `columns` | `read_load_curve_*`, `read_parquets` | The columns to return, in this order. They are what the estimate counts |
| `download_mb_per_second` | `BuildStockRead(...)` | The download speed to assume, in megabytes per second. A 130 Mbps connection is about 16 |
| `seconds_per_request` | `BuildStockRead(...)` | The time one request takes |

When you don't give the last two, the reader measures them the first time a choice depends on them, from one bulk file: it opens eight connections, makes three small requests one after the other, then eight downloads of 1 MB at the same time. That takes one to two seconds from a laptop and is done once per reader. Give them when you already know your connection, or to see what the reader would choose elsewhere:

```python
on_ec2 = BuildStockRead(data_path, release, states="NY", download_mb_per_second=400, seconds_per_request=0.015)
```

The first read of a state and upgrade from S3 also reads the footers of its bulk files and asks for the sizes of the listed per-building files. From a laptop that took 1 to 2 seconds for 170 buildings.

#### When per-building files are missing

When only the bulk layout is stored, the reader still estimates what per-building files would take. If they would take less than half the time and save at least 30 seconds, it warns (`PerBuildingFilesFasterWarning`), reads the bulk layout anyway, and prints two commands that get per-building files for the listed buildings:

```
load_curve_hourly, NY, upgrade 0: only the bulk layout is stored, and per-building files would be much faster for these 230 buildings. Bulk layout: about 51 s (115 files, 747 requests, 529 MB). Per-building files: about 12 s (230 files, 1,149 requests, 22 MB).
To get per-building files for them, save their IDs in a file with one ID per line (here bldg_ids.txt), then either write them from the bulk layout:
  bsf convert s3://my-bucket/data res_2024_amy2018_2 --to per_building --file_type load_curve_hourly --states NY --upgrade_id 0 --bldg_ids_file bldg_ids.txt
or download them from NREL again to a folder on your disk, and copy them to the bucket:
  bsf --product resstock --release_year 2024 --weather_file amy2018 --release_version 2 --file_type load_curve_hourly --states NY --upgrade_id 0 --bldg_ids_file bldg_ids.txt --output_directory ./data
  aws s3 sync ./data/res_2024_amy2018_2/load_curve_hourly/state=NY/upgrade=00/ s3://my-bucket/data/res_2024_amy2018_2/load_curve_hourly/state=NY/upgrade=00/
```

Nothing is downloaded or converted for you. A list of buildings can also be given to `bsf convert` as a CSV or Parquet file with a `bldg_id` column. The two thresholds keep the warning for reads where it pays: half the time rules out near ties, where the estimate isn't precise enough to tell, and 30 seconds rules out short reads, where converting would take longer than it saves.

#### When the layouts hold different buildings

The two layouts of a state and upgrade are meant to hold the same buildings. They stop doing so when buildings are downloaded after a conversion, because a download writes per-building files and leaves the bulk folder as it was, or when files of one layout are deleted.

A read still returns every building that either layout holds. It reads the layout from the table above, and takes the buildings that layout doesn't hold from the other one:

- **The bulk layout is read, and a building only has a per-building file:** its rows are read from that file.
- **Per-building files are read, and a listed building only is in the bulk layout:** its rows are read from the bulk layout.

`last_layout_choices` and the log say when this happened, for example "1 of them are only stored as per-building files, and are read from those."

To find out, the reader looks at the `bldg_id` column of the row groups it is about to download, which adds about one small request per row group. A read with no building list looks at the whole bulk folder and lists the folder of per-building files. This only happens where both layouts are stored, and what the reader learns about a bulk folder it keeps for its later reads.

There are two exceptions, where a building that is only stored in the other layout is left out:

- **A layout was asked for.** `layout="bulk"` or `layout="per_building"` reads that layout only.
- **`in.puma` or `bsf_version` was asked for.** These columns are only in the bulk layout, so only the bulk layout is read.

To make both layouts hold every building again, run `bsf convert <data folder> <release> --to both`.

### Which upgrades are stored

`stored_upgrades` lists the upgrades each state has stored for one file type. It lists folders and reads no file. Use it to check, state by state, that the upgrades you need are there before you read them:

```python
bsr = BuildStockRead("s3://my-bucket/data", "res_2024_amy2018_2", states=["RI", "CT"])
bsr.stored_upgrades("load_curve_hourly")
```

```
┌───────┬─────────┐
│ state ┆ upgrade │
╞═══════╪═════════╡
│ CT    ┆ 0       │
│ RI    ┆ 0       │
│ RI    ┆ 2       │
└───────┴─────────┘
```

It returns a Polars `DataFrame` with one row for each state and upgrade stored. A state with nothing stored has no row. It takes any file type:

| File type | When a state has an upgrade |
|-----------|-----------------------------|
| 15-minute, hourly, daily and monthly load curves | Either layout holds it |
| Metadata | The state has the metadata file this reader reads, `metadata.parquet` or `metadata-sb.parquet` |
| Any other, such as annual load curves | The upgrade's folder is there |

A read follows one rule for every file type:

- **An upgrade you ask for has to be stored for every state of the reader.** Those are the `states` you gave it, or with none given, the states that have files of the type. If a state lacks the upgrade, the read raises `UpgradeNotFoundError` and names the state. Here, `bsr.read_load_curve_hourly(upgrades="2")` fails with "Upgrade 2 is not found on disk for release res_2024_amy2018_2. States without it: CT." Reading the other states alone would leave Connecticut out of the result without saying so.
- **With no upgrade asked for, everything stored is read**, each state with the upgrades it has. Here that is the three rows of the table.

The error has the states as an attribute too: `states_without` gives, for each missing upgrade, the states that lack it.

### Which buildings are stored

`stored_buildings` lists the buildings that have load curves stored, without reading the load curves. Use it to check a folder before a long read, for example whether every building of your list has a load curve at the upgrade you need:

```python
bsr = BuildStockRead("s3://my-bucket/data", "res_2024_amy2018_2", states="RI")
stored = bsr.stored_buildings("load_curve_hourly", upgrades=["0", "2"])
```

```
┌───────┬─────────┬─────────┬──────────────┬───────┐
│ state ┆ upgrade ┆ bldg_id ┆ per_building ┆ bulk  │
╞═══════╪═════════╪═════════╪══════════════╪═══════╡
│ RI    ┆ 0       ┆ 373     ┆ true         ┆ true  │
│ RI    ┆ 0       ┆ 590     ┆ true         ┆ false │
│ …     ┆ …       ┆ …       ┆ …            ┆ …     │
│ RI    ┆ 2       ┆ 373     ┆ false        ┆ true  │
└───────┴─────────┴─────────┴──────────────┴───────┘
```

It returns a Polars `DataFrame` with one row for each state, upgrade and building stored. A building that neither layout holds has no row.

| Column | Meaning |
|--------|---------|
| `state`, `upgrade` | As a read adds them to load curves |
| `bldg_id` | The building |
| `per_building` | Whether the building has a per-building file, by the name `bsf` gives it (`<building ID>-<upgrade>.parquet`) |
| `bulk` | Whether the bulk layout has rows for the building |

A building with a row is one that a read returns, with the two exceptions [above](#when-the-layouts-hold-different-buildings). The arguments work as they do for a read: `upgrades` and `building_ids` narrow the list, the reader's `states` and `sample_n` apply, and an upgrade that isn't stored raises an error. It covers the load curve types that have layouts: 15-minute, hourly, daily and monthly.

To list the buildings of your list that are missing at an upgrade:

```python
have = set(bsr.stored_buildings("load_curve_hourly", upgrades="2", building_ids=my_buildings)["bldg_id"])
missing = sorted(set(my_buildings) - have)
```

The per-building files are found by listing their folder. The buildings of the bulk layout are read from its `bldg_id` column, which is small: 88 KB of the 2.6 GB of Rhode Island's hourly curves at upgrade 0 (1,911 buildings). On disk the call took 0.08 seconds for that folder.
