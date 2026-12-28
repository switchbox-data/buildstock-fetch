import asyncio
import logging
from asyncio import create_task
from collections.abc import Collection
from contextlib import AsyncExitStack
from pathlib import Path
from typing import cast

import aiofiles
import polars as pl
from aiofiles.threadpool.binary import AsyncBufferedIOBase
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeRemainingColumn
from types_aiobotocore_s3.client import S3Client

from .building_ import Building
from .shared import DownloadAndProcessProgress, DownloadResult, FailedDownload, describe_error, groupby_sorted
from .types import ReleaseKey, USStateCode


async def download_and_process_trip_schedules_batch(
    target_folder: Path,
    client: S3Client,
    buildings: Collection[Building],
    semaphore: asyncio.Semaphore | None = None,
    processing_semaphore: asyncio.Semaphore | None = None,
) -> DownloadResult:
    semaphore = semaphore or asyncio.Semaphore(200)
    processing_semaphore = processing_semaphore or asyncio.Semaphore(1)
    grouped = cast(
        dict[ReleaseKey, dict[USStateCode, list[Building]]],
        {
            release: {
                state: list(state_group) for state, state_group in groupby_sorted(release_group, lambda _: _.state)
            }
            for release, release_group in groupby_sorted(buildings, lambda _: _.release)
        },
    )
    locating_parquet_files_progress = Progress(
        SpinnerColumn(), TextColumn("Locating parquet files"), BarColumn(), TimeRemainingColumn(), transient=True
    )
    locating_parquet_files_progress_task = locating_parquet_files_progress.add_task(
        "Locating parquet files", total=sum(len(_) for _ in grouped.values())
    )
    release_states = [(release, state) for release, release_group in grouped.items() for state in release_group]
    locating_parquet_files_tasks = [
        create_task(_locate_parquet_files(client, release, state, semaphore)) for release, state in release_states
    ]
    for task in locating_parquet_files_tasks:
        task.add_done_callback(lambda _: locating_parquet_files_progress.advance(locating_parquet_files_progress_task))
    with locating_parquet_files_progress:
        located = await asyncio.gather(*locating_parquet_files_tasks, return_exceptions=True)

    result = DownloadResult()
    parquet_files: list[tuple[ReleaseKey, USStateCode, list[tuple[str, int]]]] = []
    for (release, state), outcome in zip(release_states, located, strict=True):
        if isinstance(outcome, BaseException):
            logging.getLogger(__name__).error(
                "Error while locating trip schedules for %s %s: %s", release, state, outcome
            )
            result.failed.extend(_failed(target_folder, grouped[release][state], describe_error(outcome)))
            continue
        if not outcome[2]:
            logging.getLogger(__name__).warning(
                "Trip schedules are not available for %s in %s: skipped %d buildings",
                release,
                state,
                len(grouped[release][state]),
            )
        parquet_files.append(outcome)
    total_download_size = sum(size for _, _, files in parquet_files for _, size in files)
    total_processes = sum(1 for _, _, files in parquet_files if files)
    progress = DownloadAndProcessProgress(
        total_download_size,
        total_processes,
        "Downloading and processing trip schedules",
    )

    tasks = [
        _download_and_process_logged(
            target_folder,
            client,
            [k for k, _ in s3_keys],
            grouped[release][state],
            progress,
            semaphore,
            processing_semaphore,
        )
        for release, state, s3_keys in parquet_files
        if s3_keys
    ]
    with progress.live():
        result.extend(*await asyncio.gather(*tasks))
    return result


def _failed(target_folder: Path, buildings: Collection[Building], reason: str) -> list[FailedDownload]:
    expected = sorted({target_folder / building.file_path("trip_schedules") for building in buildings})
    return [FailedDownload("trip_schedules", path, reason) for path in expected]


async def _download_and_process_logged(
    target_folder: Path,
    client: S3Client,
    s3_keys: list[str],
    buildings: Collection[Building],
    progress: DownloadAndProcessProgress,
    semaphore: asyncio.Semaphore,
    processing_semaphore: asyncio.Semaphore,
) -> DownloadResult:
    try:
        path = await _download_and_process(
            target_folder, client, s3_keys, buildings, progress, semaphore, processing_semaphore
        )
    except Exception as e:
        logging.getLogger(__name__).exception("Error", exc_info=e.with_traceback(None))
        return DownloadResult(failed=_failed(target_folder, buildings, describe_error(e)))
    else:
        return DownloadResult(paths=[path])


async def _download_and_process(
    target_folder: Path,
    client: S3Client,
    s3_keys: list[str],
    buildings: Collection[Building],
    progress: DownloadAndProcessProgress,
    semaphore: asyncio.Semaphore,
    processing_semaphore: asyncio.Semaphore,
) -> Path:
    async with AsyncExitStack() as stack:
        tempfiles: list[AsyncBufferedIOBase] = []
        for _ in s3_keys:
            f = await stack.enter_async_context(aiofiles.tempfile.NamedTemporaryFile("wb", delete_on_close=False))
            tempfiles.append(f)

        download_tasks = [
            _download(client, s3_key, buffer, progress, semaphore)
            for s3_key, buffer in zip(s3_keys, tempfiles, strict=True)
        ]
        _ = await asyncio.gather(*download_tasks)

        progress.on_processing_started()

        paths = [Path(cast(str, f.name)) for f in tempfiles]
        processing_result = await _async_process(target_folder, paths, buildings, processing_semaphore)
        progress.on_processing_finished()
    return processing_result


async def _async_process(
    target_folder: Path,
    parquet_filenames: Collection[Path],
    buildings: Collection[Building],
    semaphore: asyncio.Semaphore,
) -> Path:
    async with semaphore:
        return await asyncio.to_thread(_process, target_folder, parquet_filenames, buildings)


def _process(
    target_folder: Path,
    parquet_filenames: Collection[Path],
    buildings: Collection[Building],
) -> Path:
    lf = pl.concat([pl.scan_parquet(fn) for fn in parquet_filenames])
    lf = lf.filter(pl.col("bldg_id").is_in({str(_.id) for _ in buildings}))

    # derive output filename
    expected_output_filenames = {_.file_path("trip_schedules") for _ in buildings}
    if len(expected_output_filenames) != 1:
        raise RuntimeError()
    output_filename = target_folder / next(iter(expected_output_filenames))

    if output_filename.exists():
        old_lf = pl.scan_parquet(output_filename)
        combined = pl.concat([old_lf, lf]).unique(subset=["bldg_id"])
        tmp_f = Path(str(output_filename) + ".tmp")
        combined.sink_parquet(tmp_f)
        _ = tmp_f.rename(output_filename)
    else:
        output_filename.parent.mkdir(parents=True, exist_ok=True)
        lf.sink_parquet(output_filename)
    return output_filename


async def _download(
    client: S3Client,
    s3_key: str,
    buffer: AsyncBufferedIOBase,
    progress: DownloadAndProcessProgress,
    semaphore: asyncio.Semaphore,
) -> None:
    async with semaphore:
        resp = await client.get_object(Bucket="buildstock-fetch", Key=s3_key)
        body = resp["Body"]
        async for chunk in body.iter_chunks():
            if not chunk:
                continue
            written = await buffer.write(chunk)
            progress.on_chunk_downloaded(written)
        await buffer.close()


async def _locate_parquet_files(
    client: S3Client,
    release: ReleaseKey,
    state: USStateCode,
    semaphore: asyncio.Semaphore,
) -> tuple[ReleaseKey, USStateCode, list[tuple[str, int]]]:
    result: list[tuple[str, int]] = []
    paginator = client.get_paginator("list_objects_v2")
    async with semaphore:
        async for page in paginator.paginate(
            Bucket="buildstock-fetch", Prefix=f"ev_demand/trip_schedules/release={release}/state={state}"
        ):
            for obj in page.get("Contents", []):
                if (key := obj.get("Key", "")).endswith(".parquet"):
                    result.append((key, obj.get("Size", 0)))
    return (release, state, result)
