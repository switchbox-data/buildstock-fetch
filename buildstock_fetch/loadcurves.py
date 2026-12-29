"""Download 15-minute load curves, one file per building, and write the curves built from them.

A download ends with every file that could be written in place, and a list of the ones
that could not. Each failure is one of three kinds (`shared.FailureKind`). NREL not having
a building's file (a 404) is a not-found failure: it is asked for once. A download that fails for any
other reason is a network failure: it is retried, and once more after every other building
has finished, because a bad connection has often recovered by then. A file that was
downloaded whole and whose curve could not be built is a processing failure: it is not
downloaded again, because the same file would give the same error.

A file gets its name only when it is complete. It is written in a scratch folder beside
the data folders, checked for a whole year of rows, and then renamed. So a file that is
there is whole, and a later download can skip it.
"""

import asyncio
import contextlib
import logging
import os
import random
import shutil
from collections.abc import Collection, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Literal, cast
from urllib.parse import urljoin

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import tenacity
from httpx import AsyncClient

from .building_ import Building
from .constants import LOAD_CURVE_COLUMN_AGGREGATION, OEDI_WEB_URL
from .shared import (
    DamagedFileError,
    DownloadAndProcessProgress,
    DownloadResult,
    FailedDownload,
    describe_error,
    download,
    estimate_download_size,
    failure_kind,
)
from .types import ReleaseKey

logger = logging.getLogger(__name__)

AGGREGATION_RULES_CACHE: dict[ReleaseKey, list[pl.Expr]] = {}

LoadCurveAggregate = Literal[
    "load_curve_hourly",
    "load_curve_daily",
    "load_curve_monthly",
]
LoadCurve = Literal[LoadCurveAggregate, "load_curve_15min"]

_TIME_BUCKET = {
    "load_curve_hourly": "1h",
    "load_curve_daily": "1d",
    "load_curve_monthly": "1mo",
}

LEAP_YEAR_RELEASES: frozenset[ReleaseKey] = frozenset({"res_2022_amy2012_1", "res_2022_amy2012_1.1"})
"""The releases whose load curves cover 366 days.

Every other release covers 365, including the two 2025 releases that use 2012 weather
(`res_2025_amy2012_1`, `com_2025_amy2012_2`). Checked against one building of every release
on NREL's server in December 2026.
"""

SCRATCH_FOLDER = ".incomplete"
"""The folder of a release folder where a file is written before it is complete.

It is not inside the data folders, because Polars refuses to scan a folder that also
holds a file of another type, and a run that is killed can leave a file here.
"""


_FOOTER_THREADS = 16


def expected_rows(release: ReleaseKey, curve: LoadCurve) -> int:
    """How many rows a building's load curve has when it is complete: 8,760 for an hourly curve of 365 days."""
    days = 366 if release in LEAP_YEAR_RELEASES else 365
    match curve:
        case "load_curve_15min":
            return days * 24 * 4
        case "load_curve_hourly":
            return days * 24
        case "load_curve_daily":
            return days
        case "load_curve_monthly":
            return 12


def rows_in(path: Path) -> int | None:
    """How many rows a Parquet file holds. None when it isn't there or can't be read."""
    try:
        return cast(int, pq.read_metadata(path).num_rows)
    except (OSError, pa.ArrowException):
        return None


def _check_rows(path: Path, building: Building, curve: LoadCurve, what: str) -> None:
    rows = rows_in(path)
    expected = expected_rows(building.release, curve)
    if rows is None:
        msg = f"{what} cannot be read as a Parquet file"
        raise DamagedFileError(msg)
    if rows != expected:
        msg = f"{what} has {rows:,} rows, and a complete one has {expected:,}"
        raise DamagedFileError(msg)


def _scratch_path(target_folder: Path, building: Building, curve: LoadCurve) -> Path:
    release, *rest = building.file_path(curve).parts
    return target_folder / release / SCRATCH_FOLDER / Path(*rest)


def _is_worth_retrying(error: BaseException) -> bool:
    """A network failure. A 404 is not one: NREL does not have the file."""
    return failure_kind(error) == "network"


async def download_and_process_load_curves_batch(
    target_folder: Path,
    client: AsyncClient,
    curves: Collection[LoadCurve],
    buildings: Sequence[Building],
    semaphore: asyncio.Semaphore | None,
    processing_semaphore: asyncio.Semaphore | None,
    redownload: bool = False,
) -> DownloadResult:
    """Download the load curves of these buildings that are not already there.

    Args:
        target_folder: The output directory. Files go under `<release>/<curve>/state=<state>/upgrade=<upgrade>/`.
        client: The HTTP client to download with.
        curves: The load curve types to write for each building.
        buildings: The buildings to download.
        semaphore: Limits how many buildings are downloaded at the same time.
        processing_semaphore: Limits how many curves are built at the same time.
        redownload: Download every file again, including the ones that are already there.

    Returns:
        The files written, the files that were already there, and the files that are still
        missing, each with the kind of failure. Nothing here raises for a failed download.
    """
    semaphore = semaphore or asyncio.Semaphore(200)
    processing_semaphore = processing_semaphore or asyncio.Semaphore(1)
    wanted = sorted(set(curves))
    # Some ComStock releases list a building once for each county it is in. Its load curve
    # is one file whichever county is named, so it is downloaded once.
    buildings = list({building.load_curve_15min_path: building for building in reversed(buildings)}.values())[::-1]
    if not buildings or not wanted:
        return DownloadResult()

    result = DownloadResult()
    to_download: dict[Building, list[LoadCurve]] = {building: list(wanted) for building in buildings}
    if not redownload:
        to_download = await asyncio.to_thread(_not_yet_complete, target_folder, to_download)
        result.already_there = [
            target_folder / building.file_path(curve)
            for building in buildings
            for curve in wanted
            if curve not in to_download.get(building, ())
        ]
        if result.already_there:
            logger.info(
                "%d of %d load curve files are already there and are not downloaded again",
                *(len(result.already_there), len(buildings) * len(wanted)),
            )

    if to_download:
        sample_size = min(len(to_download), 100)
        sample_download_size = await estimate_download_size(
            client,
            [
                urljoin(OEDI_WEB_URL, building.load_curve_15min_path)
                for building in random.Random(0).sample(list(to_download), sample_size)
            ],
        )
        size_per_building = sample_download_size / sample_size

        first = await _download_pass(
            *(target_folder, client, to_download, semaphore, processing_semaphore),
            progress=DownloadAndProcessProgress(
                size_per_building * len(to_download), len(to_download), "Downloading and processing load curves"
            ),
            retry=True,
        )
        result.paths.extend(first.paths)

        # The last pass. A building whose download kept failing is tried once more now that
        # the others have finished. A building NREL does not have is not. Nor is a building
        # that was downloaded and whose curve could not be built: the same file would give
        # the same error.
        again: dict[Building, list[LoadCurve]] = {}
        for failure in first.failed:
            if failure.kind == "network" and failure.building is not None:
                again.setdefault(failure.building, []).append(cast(LoadCurve, failure.file_type))
            else:
                result.failed.append(failure)
        if again:
            logger.info("Trying %d buildings once more", len(again))
            last = await _download_pass(
                *(target_folder, client, again, semaphore, processing_semaphore),
                progress=DownloadAndProcessProgress(
                    size_per_building * len(again), len(again), "Trying failed load curves once more"
                ),
                retry=False,
            )
            result.extend(last)

    await asyncio.to_thread(_compare_with_request, target_folder, to_download, result)
    await asyncio.to_thread(_remove_empty_scratch_folders, target_folder, buildings)
    return result


def _not_yet_complete(
    target_folder: Path, requested: dict[Building, list[LoadCurve]]
) -> dict[Building, list[LoadCurve]]:
    """The curves of each building that have to be downloaded: the ones with no complete file."""
    files = [(building, curve) for building, curves in requested.items() for curve in curves]

    def is_complete(file: tuple[Building, LoadCurve]) -> bool:
        building, curve = file
        return rows_in(target_folder / building.file_path(curve)) == expected_rows(building.release, curve)

    # Reading a footer mostly waits for the disk, so threads help.
    with ThreadPoolExecutor(_FOOTER_THREADS) as executor:
        complete = list(executor.map(is_complete, files))
    missing: dict[Building, list[LoadCurve]] = {}
    for (building, curve), is_there in zip(files, complete, strict=True):
        if not is_there:
            missing.setdefault(building, []).append(curve)
    return missing


def _compare_with_request(
    target_folder: Path, downloaded: dict[Building, list[LoadCurve]], result: DownloadResult
) -> None:
    """Compare the files that were to be downloaded with the files that are there now.

    Every file should either be there or have a failure that says why not. This catches a
    file that is missing for any other reason, and lists it as a failure too.
    """
    there: dict[Path, set[str]] = {}
    explained = {failure.path for failure in result.failed}
    for building, curves in downloaded.items():
        for curve in curves:
            path = target_folder / building.file_path(curve)
            if path.parent not in there:
                there[path.parent] = set(os.listdir(path.parent)) if path.parent.is_dir() else set()
            if path.name in there[path.parent] or path in explained:
                continue
            logger.error("%s was asked for and is not there, though no download of it failed", path)
            reason = "the file is not there, though no error was recorded"
            result.failed.append(FailedDownload(curve, path, reason, "processing", building))
    written = [path for path in result.paths if path.name in there.get(path.parent, ())]
    result.paths[:] = written


def _remove_empty_scratch_folders(target_folder: Path, buildings: Sequence[Building]) -> None:
    for release in {building.release for building in buildings}:
        scratch = target_folder / release / SCRATCH_FOLDER
        if not scratch.is_dir():
            continue
        for folder, _, _ in os.walk(scratch, topdown=False):
            # A folder that still holds a file is left: another download may be writing it.
            with contextlib.suppress(OSError):
                os.rmdir(folder)


async def _download_pass(
    target_folder: Path,
    client: AsyncClient,
    to_download: dict[Building, list[LoadCurve]],
    semaphore: asyncio.Semaphore,
    processing_semaphore: asyncio.Semaphore,
    progress: DownloadAndProcessProgress,
    retry: bool,
) -> DownloadResult:
    """Download each building's 15-minute file and write its curves. With `retry`, a network failure is retried."""
    result = DownloadResult()
    with progress.live():
        tasks = [
            _download_and_process_load_curves_for_building_logged(
                target_folder, client, curves, building, progress, semaphore, processing_semaphore, retry
            )
            for building, curves in to_download.items()
        ]
        result.extend(*await asyncio.gather(*tasks))
    return result


async def _download_and_process_load_curves_for_building_logged(
    target_folder: Path,
    client: AsyncClient,
    curves: Collection[LoadCurve],
    building: Building,
    progress: DownloadAndProcessProgress,
    semaphore: asyncio.Semaphore,
    processing_semaphore: asyncio.Semaphore,
    retry: bool = True,
) -> DownloadResult:
    attempt = _download_and_process_load_curves_for_building if retry else _download_and_process_load_curves_once
    try:
        result = await attempt(target_folder, client, curves, building, progress, semaphore, processing_semaphore)
    except Exception as e:
        kind = failure_kind(e)
        reason = describe_error(e)
        if kind == "not_found":
            logger.warning("NREL does not have the load curves of building %s: %s", building, reason)
        else:
            logger.error("Error while processing building %s: %s", building, reason)  # noqa: TRY400
        progress.on_building_finished()
        failed = [
            FailedDownload(curve, target_folder / building.file_path(curve), reason, kind, building)
            for curve in sorted(set(curves))
        ]
        return DownloadResult(failed=failed)
    else:
        return result


async def _download_and_process_load_curves_once(
    target_folder: Path,
    client: AsyncClient,
    curves: Collection[LoadCurve],
    building: Building,
    progress: DownloadAndProcessProgress,
    semaphore: asyncio.Semaphore,
    processing_semaphore: asyncio.Semaphore,
) -> DownloadResult:
    url = urljoin(OEDI_WEB_URL, building.load_curve_15min_path)
    aggregates = sorted(set(curves))
    async with semaphore, download(client, url, progress) as f:
        file_path = Path(cast(str, f.name))
        # A download that was cut short or garbled is a network failure: it is downloaded again.
        await asyncio.to_thread(_check_rows, file_path, building, "load_curve_15min", "The file NREL sent")

        tasks = [
            asyncio.create_task(
                _async_process_load_curve_aggregate(target_folder, file_path, aggregate, building, processing_semaphore)
            )
            for aggregate in aggregates
        ]
        for task in tasks:
            progress.on_processing_started()
            task.add_done_callback(lambda _: progress.on_processing_finished())
        # Wait for every curve even if one fails: the others are still written from the same
        # download, and the downloaded file must stay until all of them have read it.
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        progress.on_building_finished()

    result = DownloadResult()
    for aggregate, outcome in zip(aggregates, outcomes, strict=True):
        if isinstance(outcome, BaseException):
            logger.error("Error while processing %s for building %s: %s", aggregate, building, outcome)
            result.failed.append(
                FailedDownload(
                    aggregate,
                    target_folder / building.file_path(aggregate),
                    describe_error(outcome),
                    # The file was downloaded and checked, so whatever went wrong happened while building the curve.
                    "processing",
                    building,
                )
            )
        else:
            result.paths.append(outcome)
    return result


@tenacity.retry(
    retry=tenacity.retry_if_exception(_is_worth_retrying),
    wait=tenacity.wait_exponential(2),
    stop=tenacity.stop_after_attempt(9),
    after=lambda e: logger.info("Retrying %s", e),
)
async def _download_and_process_load_curves_for_building(
    target_folder: Path,
    client: AsyncClient,
    curves: Collection[LoadCurve],
    building: Building,
    progress: DownloadAndProcessProgress,
    semaphore: asyncio.Semaphore,
    processing_semaphore: asyncio.Semaphore,
) -> DownloadResult:
    """One building, retried while its download fails with a network failure."""
    return await _download_and_process_load_curves_once(
        target_folder, client, curves, building, progress, semaphore, processing_semaphore
    )


async def _async_process_load_curve_aggregate(
    target_folder: Path,
    file_path: Path,
    aggregate: LoadCurve,
    building: Building,
    semaphore: asyncio.Semaphore,
) -> Path:
    async with semaphore:
        return await asyncio.to_thread(_process_load_curve_aggregate, target_folder, file_path, aggregate, building)


def _process_load_curve_aggregate(
    target_folder: Path, file_path: Path, aggregate: LoadCurve, building: Building
) -> Path:
    """Write one curve of one building under a scratch name, check it, and give it its name."""
    target_path = target_folder / building.file_path(aggregate)
    scratch_path = _scratch_path(target_folder, building, aggregate)
    scratch_path.parent.mkdir(exist_ok=True, parents=True)
    try:
        _write_load_curve_aggregate(scratch_path, file_path, aggregate, building)
        _check_rows(scratch_path, building, aggregate, f"The {aggregate} file written")
        target_path.parent.mkdir(exist_ok=True, parents=True)
        # One step: the file is either there whole or not there.
        os.replace(scratch_path, target_path)
    finally:
        scratch_path.unlink(missing_ok=True)
    return target_path


def _write_load_curve_aggregate(target_path: Path, file_path: Path, aggregate: LoadCurve, building: Building) -> None:
    if aggregate == "load_curve_15min":
        _ = shutil.copyfile(file_path, target_path)
        return
    aggregation_rules = _load_aggregation_rules(building.release)

    bucket = _TIME_BUCKET[aggregate]

    # We want to subtract 15 minutes because the original load curve provides information
    # for the previous 15 minutes for each timestamp. For example, the first timestamp is 00:00:15,
    # and the columns correspond to consumption from 00:00:00 to 00:00:15. When aggregating,
    # we want the 00:00:00 timestamp to correspond to the consumption from 00:00:00 to whenever the
    # next timestamp is.
    lf = pl.scan_parquet(file_path).with_columns(
        (pl.col("timestamp").cast(pl.Datetime) - timedelta(minutes=15)).alias("timestamp")
    )

    lf = lf.with_columns(pl.col("timestamp").dt.truncate(bucket).alias("_bucket_ts"))

    lf = lf.group_by("_bucket_ts").agg(aggregation_rules).rename({"_bucket_ts": "timestamp"}).sort("timestamp")

    match aggregate:
        case "load_curve_hourly":
            lf = lf.with_columns([
                pl.col("timestamp").dt.year().alias("year"),
                pl.col("timestamp").dt.month().alias("month"),
                pl.col("timestamp").dt.day().alias("day"),
                pl.col("timestamp").dt.hour().alias("hour"),
            ])
        case "load_curve_daily":
            lf = lf.with_columns([
                pl.col("timestamp").dt.year().alias("year"),
                pl.col("timestamp").dt.month().alias("month"),
                pl.col("timestamp").dt.day().alias("day"),
            ])
        case "load_curve_monthly":
            lf = lf.with_columns([
                pl.col("timestamp").dt.year().alias("year"),
                pl.col("timestamp").dt.month().alias("month"),
            ])

    lf.sink_parquet(target_path)


def _load_aggregation_rules(release: ReleaseKey) -> list[pl.Expr]:
    if release in AGGREGATION_RULES_CACHE:
        return AGGREGATION_RULES_CACHE[release]
    filename = LOAD_CURVE_COLUMN_AGGREGATION.joinpath(f"{release}.csv")
    if not filename.exists():
        msg = f"Missing load_curve_map for release: {release}"
        raise ValueError(msg)
    aggregation_rules = pl.read_csv(filename)
    rules_dict = cast(
        dict[str, str], dict(zip(aggregation_rules["name"], aggregation_rules["Aggregate_function"], strict=True))
    )
    result: list[pl.Expr] = []
    for column, rule in rules_dict.items():
        if column == "timestamp":
            continue
        match rule:
            case "sum":
                result.append(pl.col(column).sum())
            case "mean":
                result.append(pl.col(column).mean())
            case "first":
                result.append(pl.col(column).first())
            case rule:
                msg = f"Unknown aggregation function: {rule}"
                raise ValueError(msg)
    AGGREGATION_RULES_CACHE[release] = result
    return result
