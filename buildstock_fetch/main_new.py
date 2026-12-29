import asyncio
import os
from collections.abc import Collection
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import aioboto3
import httpx
import polars as pl
from aiobotocore.config import AioConfig
from botocore import UNSIGNED  # pyright: ignore[reportAny]
from httpx import AsyncClient

from buildstock_fetch.annualcurves import download_and_process_annual_results
from buildstock_fetch.building_ import Building
from buildstock_fetch.constants import METADATA_DIR
from buildstock_fetch.download_errors import update_error_log
from buildstock_fetch.energymodels import ENERGY_MODEL_FILE_TYPE, download_and_process_energy_models_batch
from buildstock_fetch.metadata import download_and_process_metadata_batch
from buildstock_fetch.releases import RELEASES, BuildstockRelease
from buildstock_fetch.shared import DownloadResult
from buildstock_fetch.tripschedules import download_and_process_trip_schedules_batch
from buildstock_fetch.types import (
    FileType,
    ReleaseKey,
    UpgradeID,
    USStateCode,
)
from buildstock_fetch.weather import download_and_process_weather_batch

from .loadcurves import LoadCurve, download_and_process_load_curves_batch

DEFAULT_MAX_TASKS = 15
"""How many files to download at the same time, unless the caller says otherwise."""


@dataclass(frozen=True)
class AppConfig:
    client: AsyncClient
    executor: ProcessPoolExecutor
    download_path: Path


async def download_and_process_all(
    target_folder: Path,
    buildings: Collection[Building],
    file_types: Collection[FileType],
    max_tasks: int = DEFAULT_MAX_TASKS,
    max_connections: int | None = None,
    max_processing_tasks: int | None = None,
    redownload: bool = False,
) -> DownloadResult:
    """Download the requested file types for the buildings and write them under `target_folder`.

    This is the one downloader. `fetch_bldg_data` runs it for Python callers, and the `bsf`
    command reaches it through `fetch_bldg_data`.

    Args:
        target_folder: Folder to write to. Files go under `<release>/<file type>/state=<state>/`.
        buildings: The buildings to download.
        file_types: The file types to download for each building.
        max_tasks: How many files to download at the same time.
        max_connections: How many HTTP connections to keep open. Defaults to `max_tasks`.
        max_processing_tasks: How many downloaded files to process at the same time.
            Defaults to the number of CPUs.
        redownload: Download every load curve again. By default a load curve that is
            already there, complete, is left alone, so running the same request again
            downloads only what is missing. The other file types are always downloaded.

    Returns:
        The files written, the load curves that were already there, and the files that
        were attempted and could not be written. A failed download does not raise: it is
        logged and listed in the result. Load curves that are missing are also listed in
        the error log of their release folder: see `download_errors`.
    """
    result = DownloadResult()
    max_connections = max_connections or max_tasks
    max_processing_tasks = max_processing_tasks or os.cpu_count() or 2
    semaphore = asyncio.Semaphore(max_tasks)
    processing_semaphore = asyncio.Semaphore(max_processing_tasks)
    file_types_ = set(file_types)
    limits = httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_connections)
    timeout = httpx.Timeout(60)
    s3_session = aioboto3.Session()
    s3_client_ = s3_session.client("s3", config=AioConfig(signature_version=UNSIGNED))  # pyright: ignore[reportUnknownMemberType]
    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client, s3_client_ as s3_client:
        if "metadata" in file_types_:
            result.extend(await download_and_process_metadata_batch(target_folder, client, buildings))
        curves: set[LoadCurve] = {"load_curve_15min", "load_curve_hourly", "load_curve_daily", "load_curve_monthly"}
        if curves & file_types_:
            load_curves = await download_and_process_load_curves_batch(
                target_folder,
                client,
                curves & file_types_,
                list(buildings),
                semaphore,
                processing_semaphore,
                redownload,
            )
            load_curves.error_logs = _update_error_logs(target_folder, buildings, curves & file_types_, load_curves)
            result.extend(load_curves)
        if "load_curve_annual" in file_types_:
            result.extend(await download_and_process_annual_results(target_folder, client, buildings))
        energy_models: set[ENERGY_MODEL_FILE_TYPE] = {"hpxml", "schedule"}
        if energy_models & file_types_:
            result.extend(
                await download_and_process_energy_models_batch(
                    target_folder,
                    client,
                    energy_models & file_types_,
                    buildings,
                    semaphore,
                    processing_semaphore,
                )
            )
        if "trip_schedules" in file_types_:
            result.extend(
                await download_and_process_trip_schedules_batch(
                    target_folder,
                    s3_client,
                    buildings,
                    semaphore,
                    processing_semaphore,
                )
            )
        if "weather" in file_types_:
            result.extend(await download_and_process_weather_batch(target_folder, client, buildings, semaphore))
    return result.without_duplicates()


def _update_error_logs(
    target_folder: Path, buildings: Collection[Building], curves: Collection[LoadCurve], result: DownloadResult
) -> list[Path]:
    """Bring the error log of each release up to date, and return the logs that have rows."""
    logs: list[Path] = []
    for release in sorted({building.release for building in buildings}):
        asked_for = [(building, curve) for building in buildings if building.release == release for curve in curves]
        # The log lists what is missing. A file that failed to download again while its
        # earlier copy is still there (possible with `redownload`) is not missing.
        missing = [
            failure
            for failure in result.failed
            if failure.building is not None and failure.building.release == release and not failure.path.exists()
        ]
        log = update_error_log(target_folder / release, asked_for, missing)
        if log is not None:
            logs.append(log)
    return logs


def list_buildings(
    release: ReleaseKey,
    state: USStateCode,
    upgrade: UpgradeID,
    limit: int | None = None,
) -> list[Building]:
    """Helper function to get a list of Building objects

    Similar to `list_building_ids` but returns `Building` objects instead of list of ints.
    """
    release_obj = RELEASES[release]
    partition_path = (
        METADATA_DIR
        / f"product={release_obj.product}"
        / f"release_year={release_obj.year}"
        / f"weather_file={release_obj.weather}"
        / f"release_version={release_obj.version}"
        / f"state={state}"
    )

    if not partition_path.exists():
        return []

    df = pl.scan_parquet(partition_path)
    if limit:
        df = df.limit(limit)

    schema = df.collect_schema()

    lst: list[tuple[int, str]] | list[tuple[int, None]]

    if "county" in schema:
        lst = cast(list[tuple[int, str]], df.select(["bldg_id", "county"]).collect().rows())
    else:
        lst = [(cast(int, _[0]), None) for _ in df.select("bldg_id").collect().rows()]

    return [Building(id_, release, upgrade, state, county) for id_, county in lst]


def list_building_ids(release: BuildstockRelease, state: USStateCode, limit: int | None = None) -> list[int]:
    """Get a list of building ids which exist for the specified release in the specified state"""

    partition_path = (
        METADATA_DIR
        / f"product={release.product}"
        / f"release_year={release.year}"
        / f"weather_file={release.weather}"
        / f"release_version={release.version}"
        / f"state={state}"
    )

    if not partition_path.exists():
        return []

    df = pl.scan_parquet(partition_path)
    if limit:
        df = df.limit(limit)
    return df.collect()["bldg_id"].to_list()
