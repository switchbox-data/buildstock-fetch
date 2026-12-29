"""The Python API: list the buildings of a release, and download their data."""

import asyncio
import json
import threading
import warnings
from collections.abc import Collection, Coroutine
from importlib.resources import files
from pathlib import Path
from typing import Any, TypeVar

import polars as pl

from buildstock_fetch.types import (
    FileType,
    ReleaseKey,
    ReleaseYear,
    ResCom,
    UpgradeID,
    USStateCode,
    Weather,
    is_valid_file_type,
    is_valid_release_key,
    is_valid_state_code,
    normalize_upgrade_id,
)

from .building import BuildingID
from .building_ import Building, UnavailableFileTypeError
from .constants import METADATA_DIR
from .exception import InvalidProductError, InvalidReleaseNameError
from .main_new import DEFAULT_MAX_TASKS, download_and_process_all, list_buildings
from .releases import RELEASES
from .shared import DownloadResult, FailedDownload

T = TypeVar("T")


class FetchResult(tuple[list[Path], list[str]]):
    """What `fetch_bldg_data` returns: two lists, with the detail behind them as attributes.

    It unpacks as before, `paths, failed = fetch_bldg_data(...)`: the path of every file
    written, and the path of every file that was attempted and could not be written.

    Attributes:
        failures: One entry per file in the second list, with the reason, the building,
            and for load curves the kind: "not_found" when NREL does not have the file,
            "network" when the download failed, and "processing" when the file was
            downloaded and the curve could not be built from it. The missing load curves
            here are the rows of the error log.
        already_there: The load curves that were not downloaded because a complete copy
            was already there.
        error_logs: The error log of each release that has load curves missing.
    """

    failures: list[FailedDownload]
    already_there: list[Path]
    error_logs: list[Path]

    def __new__(cls, result: DownloadResult | None = None) -> "FetchResult":
        result = result or DownloadResult()
        self = super().__new__(cls, (result.paths, [str(failure.path) for failure in result.failed]))
        self.failures = result.failed
        self.already_there = result.already_there
        self.error_logs = result.error_logs
        return self

    @property
    def ok(self) -> bool:
        """Whether nothing is missing except files NREL does not have, which no download can get.

        The `bsf` command exits with code 1 when this is False.
        """
        return len(self.not_found_failures) == len(self.failures)

    @property
    def not_found_failures(self) -> list[FailedDownload]:
        """The load curves NREL does not have."""
        return [failure for failure in self.failures if failure.kind == "not_found"]

    @property
    def network_failures(self) -> list[FailedDownload]:
        """The load curves whose download failed. Running the same request again may get them."""
        return [failure for failure in self.failures if failure.kind == "network"]

    @property
    def processing_failures(self) -> list[FailedDownload]:
        """The load curves that could not be built from a file that was downloaded whole.

        Running the same request again gives the same error.
        """
        return [failure for failure in self.failures if failure.kind == "processing"]


def _validate_release_name(release_name: str) -> bool:
    """Validate the release name.

    Args:
        release_name: The release name to validate.

    Returns:
        True if the release name is valid, False otherwise.
    """
    # Read the valid release names from the JSON file
    releases_file = files("buildstock_fetch").joinpath("data").joinpath("buildstock_releases.json")
    releases_data = json.loads(Path(str(releases_file)).read_text(encoding="utf-8"))

    # Get the top-level keys as valid release names
    valid_release_names = list(releases_data.keys())
    return release_name in valid_release_names


def fetch_bldg_ids(
    product: ResCom, release_year: ReleaseYear, weather_file: Weather, release_version: str, state: str, upgrade_id: str
) -> list[BuildingID]:
    """Fetch a list of Building ID's

    Provided a state, returns a list of building ID's for that state.

    Args:
        product: The product type (e.g., 'resstock', 'comstock')
        release_year: The release year (e.g., '2021', '2022')
        weather_file: The weather file type (e.g., 'tmy3')
        release_version: The release version number (e.g., '1')
        state: The state to fetch building ID's for.
        upgrade_id: The upgrade to give each building ID (e.g., '0' for the baseline). Every
            building of a release is in every upgrade, so this does not change which
            buildings are returned.

    Returns:
        A list of building ID's for the given state.
    """

    if product == "resstock":
        product_str = "res"
    elif product == "comstock":
        product_str = "com"
    else:
        raise InvalidProductError(product)

    release_name = f"{product_str}_{release_year}_{weather_file}_{release_version}"
    if not _validate_release_name(release_name):
        raise InvalidReleaseNameError(release_name)

    # Read the specific partition that matches our criteria
    partition_path = (
        METADATA_DIR
        / f"product={product}"
        / f"release_year={release_year}"
        / f"weather_file={weather_file}"
        / f"release_version={release_version}"
        / f"state={state}"
    )

    # Check if the partition exists
    if not partition_path.exists():
        return []

    # Read the parquet files in the specific partition
    df = pl.read_parquet(str(partition_path))

    # No need to filter since we're already reading the specific partition
    filtered_df = df

    # Convert the filtered data to BuildingID objects
    building_ids = []
    for row in filtered_df.iter_rows(named=True):
        building_id = BuildingID(
            bldg_id=int(row["bldg_id"]),
            release_number=release_version,
            release_year=release_year,
            res_com=product,
            weather=weather_file,
            upgrade_id=upgrade_id,
            state=state,
        )
        building_ids.append(building_id)

    return building_ids


def fetch_bldg_data(
    bldg_ids: Collection[BuildingID | Building],
    file_type: Collection[str],
    output_dir: Path | str,
    max_workers: int | None = None,
    weather_states: list[str] | None = None,
    *,
    max_tasks: int | None = None,
    max_connections: int | None = None,
    max_processing_tasks: int | None = None,
    redownload: bool = False,
) -> FetchResult:
    """Download data for a list of buildings.

    This is the one way to download. The `bsf` command collects its inputs and calls this
    function, so both give the same files for the same request. It can be called from a
    notebook, where an event loop is already running.

    Args:
        bldg_ids: The buildings to download, as `BuildingID` objects (what `fetch_bldg_ids`
            returns) or `Building` objects. They may span several states, upgrades and releases.
        file_type: The file types to download for each building, for example
            `("metadata", "load_curve_hourly")`. One of `metadata`, `load_curve_15min`,
            `load_curve_hourly`, `load_curve_daily`, `load_curve_monthly`, `load_curve_annual`,
            `hpxml`, `schedule`, `weather` and `trip_schedules`. A single name is accepted too.
        output_dir: Folder to write to. Files go under
            `<release>/<file type>/state=<state>/upgrade=<upgrade>/`.
        max_workers: The older name for `max_tasks`. Pass one or the other.
        weather_states: No longer needed, and ignored. Weather files are downloaded for every
            state the release has them for.
        max_tasks: How many files to download at the same time. Defaults to 15.
        max_connections: How many HTTP connections to keep open. Defaults to `max_tasks`.
        max_processing_tasks: How many downloaded files to process at the same time.
            Defaults to the number of CPUs.
        redownload: Download every load curve again. By default a load curve that is
            already there, complete, is left alone, so running the same request again
            downloads only what is missing. The other file types are always downloaded.

    Returns:
        Two lists, as a `FetchResult`. The first holds the path of every file written.
        The second holds the path of every file that was attempted and could not be
        written; the reason for each is logged. A failed download does not raise.

        The result's `failures` attribute says of each load curve that failed whether it
        was not found (NREL does not have the file), a network failure (running the
        request again may get it) or a processing failure (the file was downloaded and the
        curve could not be built). `ok` is True when nothing but not-found failures remain.
        Load curves that are missing are also written to the error log of their release
        folder, `<output_dir>/<release>/download_errors.csv`, one row per file.

        Weather files and trip schedules exist for a few states only. Where a release does
        not have them for a state, nothing is attempted: a warning is logged, and the
        file is in neither list.

    Raises:
        ValueError: If a file type is not one of those above or the release does not offer
            it, if a `BuildingID` names a building that is not in its release and state, or
            if `max_workers` and `max_tasks` are both given and differ.
    """
    file_types = _parse_file_types(file_type)
    if max_workers is not None and max_tasks is not None and max_workers != max_tasks:
        msg = f"max_workers ({max_workers}) is the older name for max_tasks ({max_tasks}): pass only one of them"
        raise ValueError(msg)
    if weather_states is not None:
        warnings.warn(
            "weather_states is no longer needed and is ignored: weather files are downloaded"
            " for every state the release has them for",
            DeprecationWarning,
            stacklevel=2,
        )

    buildings = _to_buildings(bldg_ids)
    checked_releases: set[ReleaseKey] = set()
    for building in buildings:
        if building.release in checked_releases:
            continue
        checked_releases.add(building.release)
        not_offered = sorted(file_types - RELEASES[building.release].file_types)
        if not_offered:
            raise UnavailableFileTypeError(building, not_offered[0])
    if not buildings:
        return FetchResult()

    result = _run(
        download_and_process_all(
            Path(output_dir),
            buildings,
            file_types,
            max_tasks=max_tasks or max_workers or DEFAULT_MAX_TASKS,
            max_connections=max_connections,
            max_processing_tasks=max_processing_tasks,
            redownload=redownload,
        )
    )
    return FetchResult(result)


def _parse_file_types(file_type: Collection[str]) -> set[FileType]:
    names = [file_type] if isinstance(file_type, str) else list(file_type)
    file_types: set[FileType] = set()
    for name in names:
        if not is_valid_file_type(name):
            msg = f"Unknown file type: {name!r}"
            raise ValueError(msg)
        file_types.add(name)
    return file_types


def _to_buildings(bldg_ids: Collection[BuildingID | Building]) -> list[Building]:
    """Turn the older `BuildingID` objects into the `Building` objects the downloader takes.

    A `Building` carries its county, which a `BuildingID` does not, and some ComStock
    releases store their files by county. The counties are read once per release, state
    and upgrade, not once per building. In those releases one building ID can sit in
    several counties; it becomes one `Building` per county, as in the `bsf` command.
    """
    buildings: list[Building] = []
    unknown: list[BuildingID] = []
    known: dict[tuple[ReleaseKey, USStateCode, UpgradeID], dict[int, list[Building]]] = {}
    for bldg_id in bldg_ids:
        if isinstance(bldg_id, Building):
            buildings.append(bldg_id)
            continue
        release = bldg_id.get_release_name()
        if not is_valid_release_key(release):
            raise InvalidReleaseNameError(release)
        if not is_valid_state_code(bldg_id.state):
            msg = f"Unknown state: {bldg_id.state!r}"
            raise ValueError(msg)
        key = (release, bldg_id.state, normalize_upgrade_id(bldg_id.upgrade_id))
        if key not in known:
            known[key] = {}
            for building in list_buildings(*key):
                known[key].setdefault(building.id, []).append(building)
        if bldg_id.bldg_id in known[key]:
            buildings.extend(known[key][bldg_id.bldg_id])
        else:
            unknown.append(bldg_id)
    if unknown:
        examples = ", ".join(f"{_.bldg_id} ({_.get_release_name()}, {_.state})" for _ in unknown[:10])
        msg = f"{len(unknown)} building(s) are not in their release and state: {examples}"
        raise ValueError(msg)
    return list(dict.fromkeys(buildings))


def _run(coroutine: Coroutine[Any, Any, T]) -> T:
    """Run the async downloader to completion from ordinary, non-async code."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    # An event loop is already running in this thread, as in a Jupyter notebook, and
    # asyncio.run refuses to start a second one there. A new thread has none.
    return _run_in_new_thread(coroutine)


def _run_in_new_thread(coroutine: Coroutine[Any, Any, T]) -> T:
    values: list[T] = []
    errors: list[BaseException] = []
    started = threading.Event()
    finished = threading.Event()
    loop: asyncio.AbstractEventLoop | None = None
    task: asyncio.Task[Any] | None = None

    async def main() -> T:
        nonlocal loop, task
        loop, task = asyncio.get_running_loop(), asyncio.current_task()
        started.set()
        return await coroutine

    def target() -> None:
        try:
            values.append(asyncio.run(main()))
        except BaseException as error:
            # Handed to the calling thread, which raises it.
            errors.append(error)
        finally:
            finished.set()

    threading.Thread(target=target, name="buildstock-fetch-download", daemon=True).start()
    # Wait on an event, not on Thread.join: on Python 3.12, once a KeyboardInterrupt has
    # interrupted a join, later joins return at once although the thread is still running.
    try:
        # Wait in short steps, so that interrupting the notebook cell reaches this thread promptly.
        while not finished.wait(0.1):
            pass
    except KeyboardInterrupt:
        # Stop the download too, and wait until it has stopped. Otherwise it would carry on in the background.
        if started.wait(5) and loop is not None and task is not None:
            loop.call_soon_threadsafe(task.cancel)
        finished.wait()
        raise
    if errors:
        raise errors[0]
    return values[0]
