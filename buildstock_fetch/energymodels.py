import asyncio
import logging
import random
import shutil
import tempfile
import zipfile
from collections.abc import Collection
from pathlib import Path
from typing import Literal, cast
from urllib.parse import urljoin

import httpx
import tenacity
from httpx import AsyncClient

from .building_ import Building
from .constants import OEDI_WEB_URL
from .shared import (
    DownloadAndProcessProgress,
    DownloadResult,
    FailedDownload,
    describe_error,
    download,
    estimate_download_size,
)

ENERGY_MODEL_FILE_TYPE = Literal["hpxml", "schedule"]


async def download_and_process_energy_models_batch(
    target_folder: Path,
    client: AsyncClient,
    file_types: Collection[ENERGY_MODEL_FILE_TYPE],
    buildings: Collection[Building],
    semaphore: asyncio.Semaphore | None = None,
    processing_semaphore: asyncio.Semaphore | None = None,
) -> DownloadResult:
    semaphore = semaphore or asyncio.Semaphore(200)
    processing_semaphore = processing_semaphore or asyncio.Semaphore(1)
    if not buildings:
        return DownloadResult()
    sample_size = min(len(buildings), 100)
    sample_download_size = await estimate_download_size(
        client,
        [
            urljoin(OEDI_WEB_URL, building.energy_models_path)
            for building in random.sample(list(buildings), sample_size)
        ],
    )
    estimated_download_size = (sample_download_size / sample_size) * len(buildings)
    progress = DownloadAndProcessProgress(
        estimated_download_size,
        len(buildings),
        "Downloading and processing energy models",
    )
    tasks = [
        _download_and_process_energy_models_for_building_logged(
            target_folder,
            client,
            file_types,
            building,
            progress,
            semaphore,
            processing_semaphore,
        )
        for building in buildings
    ]
    result = DownloadResult()
    with progress.live():
        result.extend(*await asyncio.gather(*tasks))
    return result


async def _download_and_process_energy_models_for_building_logged(
    target_folder: Path,
    client: AsyncClient,
    file_types: Collection[ENERGY_MODEL_FILE_TYPE],
    building: Building,
    progress: DownloadAndProcessProgress,
    semaphore: asyncio.Semaphore,
    processing_semaphore: asyncio.Semaphore,
) -> DownloadResult:
    requested = sorted(set(file_types))
    try:
        paths = await _download_and_process_energy_models_for_building(
            target_folder,
            client,
            file_types,
            building,
            progress,
            semaphore,
            processing_semaphore,
        )
    except Exception as e:
        logging.getLogger(__name__).exception(
            "Error while processing building %s", building, exc_info=e.with_traceback(None)
        )
        reason = describe_error(e)
        return DownloadResult(
            failed=[FailedDownload(_, target_folder / building.file_path(_), reason) for _ in requested]
        )
    # The archive downloaded, but it may not hold every file asked for.
    written = set(paths)
    missing = [
        FailedDownload(file_type, expected, "not found in the downloaded archive")
        for file_type in requested
        if (expected := target_folder / building.file_path(file_type)) not in written
    ]
    return DownloadResult(paths=paths, failed=missing)


@tenacity.retry(
    retry=tenacity.retry_if_exception_type(httpx.HTTPError),
    wait=tenacity.wait_exponential(2),
    stop=tenacity.stop_after_attempt(9),
    after=lambda e: logging.getLogger(__name__).info("Retrying %s", e),
)
async def _download_and_process_energy_models_for_building(
    target_folder: Path,
    client: AsyncClient,
    file_types: Collection[ENERGY_MODEL_FILE_TYPE],
    building: Building,
    progress: DownloadAndProcessProgress,
    semaphore: asyncio.Semaphore,
    processing_semaphore: asyncio.Semaphore,
) -> list[Path]:
    url = urljoin(OEDI_WEB_URL, building.energy_models_path)
    async with semaphore, download(client, url, progress) as f:
        progress.on_processing_started()
        file_path = Path(cast(str, f.name))
        result = await _async_process_energy_models(
            file_path,
            target_folder,
            file_types,
            building,
            processing_semaphore,
        )
        progress.on_processing_finished()
        progress.on_building_finished()
        return result


async def _async_process_energy_models(
    zip_file_path: Path,
    target_folder: Path,
    file_types: Collection[ENERGY_MODEL_FILE_TYPE],
    building: Building,
    semaphore: asyncio.Semaphore,
) -> list[Path]:
    async with semaphore:
        return await asyncio.to_thread(_process_energy_models, zip_file_path, target_folder, file_types, building)


def _process_energy_models(
    zip_file_path: Path,
    target_folder: Path,
    file_types: Collection[ENERGY_MODEL_FILE_TYPE],
    building: Building,
) -> list[Path]:
    result: list[Path] = []
    with zipfile.ZipFile(zip_file_path, "r") as zip_ref, tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        zip_file_contents = zip_ref.namelist()
        if "hpxml" in file_types:
            xml_file = next((_ for _ in zip_file_contents if _.endswith(".xml")), None)
            if not xml_file:
                logging.getLogger(__name__).error("HPXML not found for building %r", building)
            else:
                _ = zip_ref.extract(xml_file, td)
                from_path = td / xml_file
                target_file = target_folder / building.file_path("hpxml")
                target_file.parent.mkdir(exist_ok=True, parents=True)
                _ = shutil.move(from_path, target_file)
                result.append(target_file)

        if "schedule" in file_types:
            csv_file = next((_ for _ in zip_file_contents if _.endswith(".csv")), None)
            if not csv_file:
                logging.getLogger(__name__).error("Schedule not found for building %r", building)
            else:
                from_path = td / csv_file
                target_file = target_folder / building.file_path("schedule")
                target_file.parent.mkdir(exist_ok=True, parents=True)
                _ = zip_ref.extract(csv_file, td)
                _ = shutil.move(from_path, target_file)
                result.append(target_file)
    return result
