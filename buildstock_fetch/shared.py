import asyncio
import logging
from collections.abc import AsyncGenerator, Callable, Collection, Iterable, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path
from typing import Literal, TypeVar, cast, final

import aiofiles
import httpx
import tenacity
from aiofiles.threadpool.binary import AsyncBufferedReader
from httpx import AsyncClient
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    DownloadColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from useful_types import SupportsRichComparisonT

from .building_ import Building
from .types import FileType

FailureKind = Literal["not_found", "network", "processing"]
"""Why a load curve could not be written, which decides whether asking again can help.

"not_found": NREL does not have the file (it answered 404). It is asked for once and never
retried. "network": the download failed, through a dropped connection, a timeout, a server
error or a file that arrived damaged. These are retried, and running the request again may
get them. "processing": the file was downloaded whole and the curve could not be built from
it. Downloading it again would give the same error, so it is not retried.
"""


class DamagedFileError(Exception):
    """A file that cannot be read as Parquet, or that does not hold a whole year of rows."""


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


@dataclass(frozen=True)
class FailedDownload:
    """A file that a download tried to write and could not."""

    file_type: FileType
    path: Path
    """Where the file would have been written."""
    reason: str
    kind: FailureKind | None = None
    """Set for load curves. None for the other file types, whose failures are not sorted into kinds."""
    building: Building | None = None
    """The building the file belongs to, for the file types that have one file per building."""
    time: datetime = field(default_factory=_now, compare=False)
    """When it failed, in UTC."""


@dataclass
class DownloadResult:
    """What a download wrote, and what it tried to write and could not.

    A file that a release does not have at all for a state (weather and trip schedules exist
    for a few states only) is neither: nothing is attempted, and a warning is logged instead.
    """

    paths: list[Path] = field(default_factory=list)
    failed: list[FailedDownload] = field(default_factory=list)
    already_there: list[Path] = field(default_factory=list)
    """The files that were asked for and not downloaded, because a complete copy was already there."""
    error_logs: list[Path] = field(default_factory=list)
    """The error log of each release that has files missing: see `download_errors`."""

    def extend(self, *others: "DownloadResult") -> None:
        for other in others:
            self.paths.extend(other.paths)
            self.failed.extend(other.failed)
            self.already_there.extend(other.already_there)
            self.error_logs.extend(other.error_logs)

    def without_duplicates(self) -> "DownloadResult":
        """The same result with each path and failure listed once, in the order first seen."""
        return DownloadResult(
            list(dict.fromkeys(self.paths)),
            list(dict.fromkeys(self.failed)),
            list(dict.fromkeys(self.already_there)),
            list(dict.fromkeys(self.error_logs)),
        )


def _last_error(error: BaseException) -> BaseException:
    """The error itself, or the last error behind an exhausted retry."""
    if isinstance(error, tenacity.RetryError):
        cause = error.last_attempt.exception()
        if cause is not None:
            return cause
    return error


def describe_error(error: BaseException) -> str:
    """One line saying what went wrong, naming the last error behind an exhausted retry."""
    error = _last_error(error)
    return f"{type(error).__name__}: {error}"


def is_not_found(error: BaseException) -> bool:
    """Whether the server answered 404: it does not have the file, and asking again cannot help."""
    error = _last_error(error)
    return isinstance(error, httpx.HTTPStatusError) and error.response.status_code == httpx.codes.NOT_FOUND


def failure_kind(error: BaseException) -> FailureKind:
    """The kind of failure an error from downloading a file is."""
    error = _last_error(error)
    if is_not_found(error):
        return "not_found"
    if isinstance(error, httpx.HTTPError | DamagedFileError):
        return "network"
    return "processing"


@final
class DownloadAndProcessProgress:
    def __init__(self, estimated_download_size: float, num_files: int, task_description: str) -> None:
        self._total_progress = Progress(
            SpinnerColumn(),
            TextColumn(task_description),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            MofNCompleteColumn(),
        )
        self._total_progress_task = self._total_progress.add_task("Downloading and processing load curves")
        self._total_progress.update(self._total_progress_task, total=num_files)
        self._download_progress = Progress(
            TextColumn("Downloading files"),
            BarColumn(),
            DownloadColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            TransferSpeedColumn(),
        )
        self._download_progress_task = self._download_progress.add_task("Downloading files")
        self._download_progress.update(self._download_progress_task, total=estimated_download_size)
        self._processing_progress = Progress(
            TextColumn("Processing files"),
            BarColumn(),
            MofNCompleteColumn(),
            transient=True,
            refresh_per_second=50,
        )
        self._processing_progress_task = self._processing_progress.add_task("Processing")
        self._processing_progress.update(self._processing_progress_task, total=0)
        self._processing_total = 0
        self._processed = 0

    def on_chunk_downloaded(self, chunk_size: int) -> None:
        self._download_progress.advance(self._download_progress_task, chunk_size)

    def on_processing_started(self) -> None:
        self._processing_total += 1
        self._processing_progress.update(self._processing_progress_task, total=self._processing_total)

    def on_processing_finished(self) -> None:
        self._processed += 1
        if self._processed == self._processing_total:
            self._processing_progress.update(
                self._download_progress_task, completed=self._processed, total=self._processing_total
            )
            self._processing_total = 0
            self._processed = 0
        else:
            self._processing_progress.update(self._download_progress_task, completed=self._processed)

    def on_building_finished(self) -> None:
        self._total_progress.advance(self._total_progress_task)

    def live(self) -> Live:
        group = Group(
            self._total_progress,
            Panel(Group(self._download_progress, self._processing_progress)),
        )
        return Live(group)


async def estimate_download_size(client: AsyncClient, urls: Collection[str]) -> float:
    progress = Progress(
        SpinnerColumn(),
        TextColumn("Estimating download size"),
        BarColumn(),
        TimeRemainingColumn(),
        transient=True,
    )
    task = progress.add_task("Estimating download size", total=len(urls))
    tasks = [_estimate_average_download_size_single_file(client, url) for url in sorted(urls)]
    results: list[int] = []
    with progress:
        for future in asyncio.as_completed(tasks):
            try:
                value = await future
                results.append(value)
            except Exception as error:
                if is_not_found(error):
                    # The download itself reports a file the server does not have.
                    logging.getLogger(__name__).info("Not counted in the download size: %s", describe_error(error))
                else:
                    logging.getLogger(__name__).exception("An error occured while estimating download size")
            progress.advance(task)
    return sum(results)


async def _estimate_average_download_size_single_file(client: AsyncClient, url: str) -> int:
    response = await client.head(url)
    _ = response.raise_for_status()
    return int(cast(str, response.headers.get("content-length")))


@asynccontextmanager
async def download(
    client: AsyncClient, url: str, progress: DownloadAndProcessProgress
) -> AsyncGenerator[AsyncBufferedReader]:
    async with aiofiles.tempfile.NamedTemporaryFile(delete_on_close=False) as f:
        async with client.stream("GET", url) as stream:
            _ = stream.raise_for_status()
            async for data in stream.aiter_bytes(8192):
                written = await f.write(data)
                progress.on_chunk_downloaded(written)
        await f.close()
        yield f


T = TypeVar("T", covariant=True)


def groupby_sorted(
    iterable: Iterable[T], key: Callable[[T], SupportsRichComparisonT]
) -> Iterator[tuple[SupportsRichComparisonT, Iterator[T]]]:
    return groupby(sorted(iterable, key=key), key=key)
