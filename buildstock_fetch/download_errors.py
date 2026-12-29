"""The error log of a download: the load curves that were asked for and are not there.

Each release folder has one, `<output directory>/<release>/download_errors.csv`, with one row
per missing file. It sits beside the data folders and not inside them, because Polars
refuses to scan a folder that also holds a file of another type.

The log says what is missing now. Each download replaces the rows of the files it asked
for: a file that arrived is taken out, and one that is still missing gets its latest error.
Rows of files the download did not ask for are kept. When nothing is missing, the log is
deleted.
"""

import io
import os
from collections.abc import Collection, Iterable
from pathlib import Path

import polars as pl

from buildstock_fetch import __version__

from .building_ import Building
from .shared import FailedDownload
from .types import FileType

__all__ = [
    "ERROR_LOG_NAME",
    "ERROR_LOG_SCHEMA",
    "error_log_path",
    "parse_error_log",
    "read_error_log",
    "update_error_log",
]

ERROR_LOG_NAME = "download_errors.csv"

ERROR_LOG_SCHEMA: dict[str, type[pl.DataType]] = {
    "bldg_id": pl.Int64,
    "release": pl.String,
    "state": pl.String,
    "upgrade": pl.Int64,
    "file_type": pl.String,
    # "not_found" (NREL does not have the file), "network" (the download failed) or
    # "processing" (the curve could not be built from the downloaded file): see `shared.FailureKind`.
    "kind": pl.String,
    "error": pl.String,
    # When the file last failed, in UTC, as ISO 8601.
    "time": pl.String,
    # The bsf version that tried to download it.
    "bsf_version": pl.String,
}

_KEY = ["bldg_id", "state", "upgrade", "file_type"]


def error_log_path(release_folder: Path) -> Path:
    return release_folder / ERROR_LOG_NAME


def parse_error_log(content: bytes) -> pl.DataFrame:
    """The rows of an error log, from the bytes of its file."""
    return pl.read_csv(io.BytesIO(content), schema_overrides=ERROR_LOG_SCHEMA).select(list(ERROR_LOG_SCHEMA))


def read_error_log(release_folder: Path) -> pl.DataFrame:
    """The rows of a release folder's error log. No rows when it has none."""
    path = error_log_path(release_folder)
    if not path.exists():
        return pl.DataFrame(schema=ERROR_LOG_SCHEMA)
    return parse_error_log(path.read_bytes())


def update_error_log(
    release_folder: Path,
    asked_for: Iterable[tuple[Building, FileType]],
    failures: Collection[FailedDownload],
) -> Path | None:
    """Bring a release folder's error log up to date after a download.

    Args:
        release_folder: The folder of one release, `<output directory>/<release>`.
        asked_for: Every building and file type the download asked for, whether it was
            downloaded, was already there, or failed. Their old rows are dropped.
        failures: The files among them that are still missing. Each gets a row. A failure
            that names no building is left out.

    Returns:
        The path of the log, or None when nothing is missing and there is no log.
    """
    asked = pl.DataFrame(
        [(building.id, building.state, int(building.upgrade), file_type) for building, file_type in asked_for],
        schema={name: ERROR_LOG_SCHEMA[name] for name in _KEY},
        orient="row",
    )
    missing = pl.DataFrame(
        [
            (
                failure.building.id,
                failure.building.release,
                failure.building.state,
                int(failure.building.upgrade),
                failure.file_type,
                failure.kind,
                # One line per row, so the file can be read by eye and with grep.
                " ".join(failure.reason.split()),
                failure.time.isoformat(),
                __version__,
            )
            for failure in failures
            if failure.building is not None
        ],
        schema=ERROR_LOG_SCHEMA,
        orient="row",
    )
    kept = read_error_log(release_folder).join(asked, on=_KEY, how="anti")
    log = pl.concat([kept, missing]).unique(_KEY, keep="last").sort("file_type", "state", "upgrade", "bldg_id")

    path = error_log_path(release_folder)
    if log.is_empty():
        path.unlink(missing_ok=True)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written under another name and renamed, so a run that is killed here leaves the old log whole.
    temporary = path.with_name(path.name + ".tmp")
    log.write_csv(temporary)
    os.replace(temporary, path)
    return path
