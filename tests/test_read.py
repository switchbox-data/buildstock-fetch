from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
import pytest

from buildstock_fetch.main_new import download_and_process_all, list_buildings
from buildstock_fetch.read import BuildStockRead, FileTypeNotAvailableError, NoUpgradesFoundError
from buildstock_fetch.types import normalize_upgrade_id
from tests.test_bulk import write_per_building


@pytest.fixture
def target_folder():
    with TemporaryDirectory() as td:
        yield Path(td)


@pytest.mark.asyncio
@pytest.mark.vcr
@pytest.mark.network
async def test_read_metadata_single_upgrade(target_folder: Path):
    buildings = list_buildings("res_2022_tmy3_1", "NY", normalize_upgrade_id("0"), 1)
    _ = await download_and_process_all(target_folder, buildings, ["metadata"])
    bsr = BuildStockRead(
        data_path=target_folder,
        release="res_2022_tmy3_1",
        states="NY",
    )
    metadata = bsr.read_metadata(upgrades="0")
    assert isinstance(metadata, pl.LazyFrame)
    df = metadata.collect()
    assert "bldg_id" in df.columns
    assert df.height > 0


@pytest.mark.asyncio
@pytest.mark.vcr
@pytest.mark.network
async def test_read_metadata_multiple_upgrades(target_folder: Path):
    """Test reading metadata for multiple upgrades."""
    buildings = [
        *list_buildings("res_2022_tmy3_1", "NY", normalize_upgrade_id("0"), 1),
        *list_buildings("res_2022_tmy3_1", "NY", normalize_upgrade_id("1"), 1),
    ]
    _ = await download_and_process_all(target_folder, buildings, ["metadata"])

    bsr = BuildStockRead(
        data_path=target_folder,
        release="res_2022_tmy3_1",
        states="NY",
    )

    metadata = bsr.read_metadata(upgrades=["0", "1"])

    df = metadata.collect()

    # Should have records from both upgrades
    assert 0 in df["upgrade"].to_list()
    assert 1 in df["upgrade"].to_list()


@pytest.mark.asyncio
@pytest.mark.vcr
@pytest.mark.network
async def test_read_metadata_auto_detect_upgrades(target_folder: Path):
    """Test reading metadata with auto-detected upgrades."""

    buildings = list_buildings("res_2022_tmy3_1", "NY", normalize_upgrade_id("0"), 1)
    _ = await download_and_process_all(target_folder, buildings, ["metadata"])

    bsr = BuildStockRead(
        data_path=target_folder,
        release="res_2022_tmy3_1",
        states="NY",
    )

    # Call without specifying upgrades - should auto-detect
    metadata = bsr.read_metadata()
    df = metadata.collect()
    assert df.height > 0


@pytest.mark.asyncio
@pytest.mark.vcr
@pytest.mark.network
async def test_read_load_curve_15min(target_folder: Path):
    """Test reading 15-minute load curve data."""
    buildings = list_buildings("res_2024_tmy3_2", "NY", normalize_upgrade_id("0"), 1)
    _ = await download_and_process_all(target_folder, buildings, ["load_curve_15min"])

    bsr = BuildStockRead(
        data_path=target_folder,
        release="res_2024_tmy3_2",
        states="NY",
    )

    load_curve = bsr.read_load_curve_15min(upgrades="0")
    assert isinstance(load_curve, pl.LazyFrame)

    df = load_curve.collect()
    assert df.height > 0
    assert "timestamp" in df.columns
    assert "bldg_id" in df.columns


@pytest.mark.asyncio
@pytest.mark.vcr
@pytest.mark.network
async def test_read_load_curve_hourly(target_folder: Path):
    """Test reading hourly load curve data."""
    buildings = list_buildings("res_2024_tmy3_2", "NY", normalize_upgrade_id("0"), 1)
    _ = await download_and_process_all(target_folder, buildings, ["load_curve_hourly"])

    bsr = BuildStockRead(
        data_path=target_folder,
        release="res_2024_tmy3_2",
        states="NY",
    )

    load_curve = bsr.read_load_curve_hourly(upgrades="0")
    assert isinstance(load_curve, pl.LazyFrame)

    df = load_curve.collect()
    assert df.height > 0
    assert "timestamp" in df.columns


@pytest.mark.asyncio
@pytest.mark.vcr
@pytest.mark.network
async def test_read_load_curve_daily(target_folder: Path):
    """Test reading daily load curve data."""
    buildings = list_buildings("res_2024_tmy3_2", "NY", normalize_upgrade_id("0"), 1)
    _ = await download_and_process_all(target_folder, buildings, ["load_curve_daily"])
    bsr = BuildStockRead(
        data_path=target_folder,
        release="res_2024_tmy3_2",
        states="NY",
    )

    load_curve = bsr.read_load_curve_daily(upgrades="0")
    assert isinstance(load_curve, pl.LazyFrame)

    df = load_curve.collect()

    assert df.height > 0

    assert "timestamp" in df.columns


@pytest.mark.asyncio
@pytest.mark.vcr
@pytest.mark.network
async def test_read_load_curve_annual(target_folder: Path):
    """Test reading annual load curve data."""
    buildings = list_buildings("res_2024_tmy3_2", "NY", normalize_upgrade_id("0"), 1)
    _ = await download_and_process_all(target_folder, buildings, ["load_curve_annual"])
    bsr = BuildStockRead(
        data_path=target_folder,
        release="res_2024_tmy3_2",
        states="NY",
    )

    load_curve = bsr.read_load_curve_annual(upgrades="0")
    assert isinstance(load_curve, pl.LazyFrame)

    df = load_curve.collect()
    assert df.height > 0
    assert "bldg_id" in df.columns


@pytest.mark.asyncio
@pytest.mark.vcr
@pytest.mark.network
async def test_read_load_curve_not_available_for_release(target_folder: Path):
    """Test that LoadCurveNotFoundError is raised for unavailable data type in release."""
    buildings = list_buildings("res_2024_tmy3_2", "NY", normalize_upgrade_id("0"), 1)
    _ = await download_and_process_all(target_folder, buildings, ["load_curve_annual"])
    bsr = BuildStockRead(
        data_path=target_folder,
        release="res_2024_tmy3_2",
        states="NY",
    )
    # RES_2024_TMY3_2 should have load_curve_15min available, but not on disk
    with pytest.raises((FileTypeNotAvailableError, NoUpgradesFoundError)):
        _ = bsr.read_load_curve_15min(upgrades="0")


@pytest.mark.asyncio
@pytest.mark.vcr
@pytest.mark.network
async def test_sampling_with_seed(target_folder: Path):
    """Test that sampling with seed is reproducible."""
    buildings = list_buildings("res_2024_tmy3_2", "NY", normalize_upgrade_id("0"), 200)
    _ = await download_and_process_all(target_folder, buildings, ["metadata"])

    bsr1 = BuildStockRead(
        data_path=target_folder,
        release="res_2024_tmy3_2",
        states="NY",
        sample_n=100,
        random=42,
    )
    bsr2 = BuildStockRead(
        data_path=target_folder,
        release="res_2024_tmy3_2",
        states="NY",
        sample_n=100,
        random=42,
    )

    # Should have same sampled buildings
    assert bsr1.sampled_buildings == bsr2.sampled_buildings


# --- Filtering by building. These tests are offline: they read made-up files. ---

RELEASE = "res_2024_amy2018_2"
BLDG_IDS = list(range(101, 121))


@pytest.fixture
def downloaded(tmp_path: Path) -> Path:
    """A data folder with metadata and hourly load curves for twenty NY buildings, upgrade 0."""
    release_dir = tmp_path / RELEASE
    write_per_building(release_dir, BLDG_IDS, state="NY")
    metadata_dir = release_dir / "metadata" / "state=NY" / "upgrade=00"
    metadata_dir.mkdir(parents=True)
    pl.DataFrame({
        "bldg_id": pl.Series(BLDG_IDS, dtype=pl.Int64),
        "in.county": ["G3600010"] * len(BLDG_IDS),
    }).write_parquet(metadata_dir / "metadata.parquet")
    return tmp_path


def buildings_read(frame: pl.LazyFrame) -> list[int]:
    return sorted(frame.select("bldg_id").unique().collect()["bldg_id"].to_list())


@pytest.mark.parametrize("file_type", ["metadata", "load_curve_hourly"])
def test_no_building_list_reads_every_building(downloaded: Path, file_type: str) -> None:
    bsr = BuildStockRead(data_path=downloaded, release=RELEASE, states="NY")

    assert buildings_read(bsr.read_parquets(file_type, upgrades="0")) == BLDG_IDS
    assert buildings_read(bsr.read_parquets(file_type, upgrades="0", building_ids=None)) == BLDG_IDS


@pytest.mark.parametrize("file_type", ["metadata", "load_curve_hourly"])
def test_empty_building_list_reads_no_rows_but_keeps_the_columns(downloaded: Path, file_type: str) -> None:
    bsr = BuildStockRead(data_path=downloaded, release=RELEASE, states="NY")
    everything = bsr.read_parquets(file_type, upgrades="0").collect()

    nothing = bsr.read_parquets(file_type, upgrades="0", building_ids=[]).collect()

    assert everything.height > 0
    assert nothing.height == 0
    assert nothing.schema == everything.schema


def test_empty_building_list_through_the_named_readers(downloaded: Path) -> None:
    bsr = BuildStockRead(data_path=downloaded, release=RELEASE, states="NY")

    assert bsr.read_load_curve_hourly(upgrades="0", building_ids=[]).collect().height == 0
    assert bsr.read_metadata(upgrades="0", building_ids=[]).collect().height == 0
    # Any empty collection counts, not only a list.
    assert bsr.read_load_curve_hourly(upgrades="0", building_ids=set()).collect().height == 0


@pytest.mark.parametrize("file_type", ["metadata", "load_curve_hourly"])
def test_building_list_reads_only_those_buildings(downloaded: Path, file_type: str) -> None:
    bsr = BuildStockRead(data_path=downloaded, release=RELEASE, states="NY")

    assert buildings_read(bsr.read_parquets(file_type, upgrades="0", building_ids=[105, 101, 999])) == [101, 105]
    assert buildings_read(bsr.read_parquets(file_type, upgrades="0", building_ids=[999])) == []


@pytest.mark.parametrize("file_type", ["metadata", "load_curve_hourly"])
def test_building_list_outside_the_sample_reads_no_rows(downloaded: Path, file_type: str) -> None:
    bsr = BuildStockRead(data_path=downloaded, release=RELEASE, states="NY", sample_n=5, random=1)
    sample = sorted(bsr.sampled_buildings or [])
    outside = sorted(set(BLDG_IDS) - set(sample))
    assert len(sample) == 5

    everything = bsr.read_parquets(file_type, upgrades="0").collect()
    nothing = bsr.read_parquets(file_type, upgrades="0", building_ids=outside).collect()

    assert buildings_read(everything.lazy()) == sample
    assert nothing.height == 0
    assert nothing.schema == everything.schema


def test_sample_and_building_list_read_the_buildings_in_both(downloaded: Path) -> None:
    bsr = BuildStockRead(data_path=downloaded, release=RELEASE, states="NY", sample_n=5, random=1)
    sample = sorted(bsr.sampled_buildings or [])
    outside = sorted(set(BLDG_IDS) - set(sample))

    partly_in_sample = [sample[0], sample[1], outside[0]]

    assert buildings_read(bsr.read_load_curve_hourly(upgrades="0", building_ids=partly_in_sample)) == sample[:2]
    assert buildings_read(bsr.read_load_curve_hourly(upgrades="0", building_ids=[])) == []


# --- Filtering by upgrade ---


@pytest.fixture
def downloaded_two_upgrades(downloaded: Path) -> Path:
    """The same data folder with upgrade 1 added, for metadata and hourly load curves."""
    release_dir = downloaded / RELEASE
    write_per_building(release_dir, BLDG_IDS, state="NY", upgrade="01")
    metadata_dir = release_dir / "metadata" / "state=NY" / "upgrade=01"
    metadata_dir.mkdir(parents=True)
    pl.DataFrame({
        "bldg_id": pl.Series(BLDG_IDS, dtype=pl.Int64),
        "in.county": ["G3600010"] * len(BLDG_IDS),
    }).write_parquet(metadata_dir / "metadata.parquet")
    return downloaded


def upgrades_read(frame: pl.LazyFrame) -> list[int]:
    return sorted(frame.select("upgrade").unique().collect()["upgrade"].to_list())


@pytest.mark.parametrize("file_type", ["metadata", "load_curve_hourly"])
def test_no_upgrades_given_reads_every_upgrade_on_disk(downloaded_two_upgrades: Path, file_type: str) -> None:
    bsr = BuildStockRead(data_path=downloaded_two_upgrades, release=RELEASE, states="NY")

    assert upgrades_read(bsr.read_parquets(file_type)) == [0, 1]
    assert upgrades_read(bsr.read_parquets(file_type, upgrades=None)) == [0, 1]


@pytest.mark.parametrize("file_type", ["metadata", "load_curve_hourly"])
def test_empty_upgrades_list_reads_no_rows_but_keeps_the_columns(downloaded_two_upgrades: Path, file_type: str) -> None:
    bsr = BuildStockRead(data_path=downloaded_two_upgrades, release=RELEASE, states="NY")
    everything = bsr.read_parquets(file_type).collect()

    nothing = bsr.read_parquets(file_type, upgrades=[]).collect()

    assert everything.height > 0
    assert nothing.height == 0
    assert nothing.schema == everything.schema


def test_empty_upgrades_list_through_the_named_readers(downloaded_two_upgrades: Path) -> None:
    bsr = BuildStockRead(data_path=downloaded_two_upgrades, release=RELEASE, states="NY")

    assert bsr.read_load_curve_hourly(upgrades=[]).collect().height == 0
    assert bsr.read_metadata(upgrades=[]).collect().height == 0
    # An empty upgrades list wins over a building list that would match.
    assert bsr.read_load_curve_hourly(upgrades=[], building_ids=[101]).collect().height == 0


@pytest.mark.parametrize("file_type", ["metadata", "load_curve_hourly"])
def test_upgrades_given_reads_only_those_upgrades(downloaded_two_upgrades: Path, file_type: str) -> None:
    bsr = BuildStockRead(data_path=downloaded_two_upgrades, release=RELEASE, states="NY")

    assert upgrades_read(bsr.read_parquets(file_type, upgrades="1")) == [1]
    assert upgrades_read(bsr.read_parquets(file_type, upgrades=["0"])) == [0]
    assert upgrades_read(bsr.read_parquets(file_type, upgrades=["0", "1"])) == [0, 1]
