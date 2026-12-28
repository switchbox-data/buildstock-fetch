import asyncio
import logging
import random
import shutil
from collections import Counter
from collections.abc import Collection
from pathlib import Path
from typing import cast
from urllib.parse import urljoin

import httpx
import tenacity
from httpx import AsyncClient

from buildstock_fetch.releases import RELEASES
from buildstock_fetch.shared import (
    DownloadAndProcessProgress,
    DownloadResult,
    FailedDownload,
    describe_error,
    download,
    estimate_download_size,
    groupby_sorted,
)

from .building_ import Building
from .constants import OEDI_WEB_URL
from .types import ReleaseKey, USStateCode


async def download_and_process_weather_batch(
    target_folder: Path,
    client: AsyncClient,
    buildings: Collection[Building],
    semaphore: asyncio.Semaphore | None = None,
) -> DownloadResult:
    semaphore = semaphore or asyncio.Semaphore(200)
    weather_paths: dict[Building, str] = {}
    unavailable: Counter[tuple[ReleaseKey, USStateCode]] = Counter()
    for building in buildings:
        in_weather_state = building.state in RELEASES[building.release].weather_map_available_states
        weather_path = building.weather_path if in_weather_state else None
        if weather_path is None:
            unavailable[building.release, building.state] += 1
        else:
            weather_paths[building] = weather_path
    for (release, state), count in sorted(unavailable.items()):
        logging.getLogger(__name__).warning(
            "Weather files are not available for %s in %s: skipped %d buildings", release, state, count
        )

    grouped = [
        (urljoin(OEDI_WEB_URL, p), {b.file_path("weather") for b in buildings_at_station})
        for p, buildings_at_station in groupby_sorted(weather_paths, lambda _: weather_paths[_])
    ]
    if not grouped:
        return DownloadResult()
    urls = [url for url, _ in grouped]
    sample_size = min(len(urls), 100)
    sample = random.sample(urls, sample_size)
    sample_download_size = await estimate_download_size(client, sample)
    estimated_download_size = (sample_download_size / len(sample)) * len(urls)

    progress = DownloadAndProcessProgress(estimated_download_size, len(urls), "Downloading weather files")

    tasks = [
        _download_and_process_logged(target_folder, client, url, paths, progress, semaphore) for url, paths in grouped
    ]

    result = DownloadResult()
    with progress.live():
        result.extend(*await asyncio.gather(*tasks))
    return result


async def _download_and_process_logged(
    target_folder: Path,
    client: AsyncClient,
    url: str,
    copy_to_paths: Collection[Path],
    progress: DownloadAndProcessProgress,
    semaphore: asyncio.Semaphore,
) -> DownloadResult:
    try:
        paths = await _download_and_process(target_folder, client, url, copy_to_paths, progress, semaphore)
    except Exception as e:
        logging.getLogger(__name__).exception("Error while processing url %s", url, exc_info=e.with_traceback(None))
        reason = describe_error(e)
        return DownloadResult(
            failed=[FailedDownload("weather", target_folder / path, reason) for path in sorted(copy_to_paths)]
        )
    else:
        return DownloadResult(paths=paths)


# The retry has to wrap the function that raises. On the logging wrapper above it never fired,
# because that wrapper catches every error first.
@tenacity.retry(
    retry=tenacity.retry_if_exception_type(httpx.HTTPError),
    wait=tenacity.wait_exponential(2),
    stop=tenacity.stop_after_attempt(9),
    after=lambda e: logging.getLogger(__name__).warning("Retrying %s", e),
)
async def _download_and_process(
    target_folder: Path,
    client: AsyncClient,
    url: str,
    copy_to_paths: Collection[Path],
    progress: DownloadAndProcessProgress,
    semaphore: asyncio.Semaphore,
) -> list[Path]:
    result: list[Path] = []
    async with semaphore, download(client, url, progress) as f:
        file_path = Path(cast(str, f.name))
        progress.on_processing_started()
        for path in copy_to_paths:
            path = target_folder / path
            path.parent.mkdir(exist_ok=True, parents=True)
            result.append(Path(shutil.copy2(file_path, path)))
        progress.on_processing_finished()
    progress.on_building_finished()
    return result
