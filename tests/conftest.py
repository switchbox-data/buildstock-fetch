"""Shared pytest fixtures for all test modules."""

import contextlib
import functools
import io
import logging
import uuid
from collections.abc import Collection, Iterator
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx
import polars as pl
import pytest
import tenacity

from buildstock_fetch import annualcurves, energymodels, loadcurves, metadata, weather
from buildstock_fetch.building_ import Building
from buildstock_fetch.constants import LOAD_CURVE_COLUMN_AGGREGATION, OEDI_WEB_URL
from buildstock_fetch.main import fetch_bldg_data, fetch_bldg_ids
from buildstock_fetch.types import ReleaseKey


@contextlib.contextmanager
def fake_s3() -> Iterator[Any]:
    """Run a fake S3 server and give a client for it.

    pyarrow, botocore and Polars are pointed at the server through the environment, and cloudpathlib
    through its default client. Both are put back when the server stops.
    """
    moto_server = pytest.importorskip("moto.server", reason="the S3 tests need moto: install the 'test' extra")
    import botocore.session
    from cloudpathlib import S3Client

    # cloudpathlib keeps one default client for the whole process, and that client keeps the endpoint
    # that was in the environment when it was made. A new server has a new port, so cloudpathlib gets
    # a new default client for it, and the one from before is put back afterwards. Without this, the
    # first fake server of a test run is the only one cloudpathlib ever talks to.
    cloudpathlib_client_before = S3Client.get_default_client()
    logging.getLogger("werkzeug").setLevel(logging.WARNING)  # it logs every request otherwise
    server = moto_server.ThreadedMotoServer(port=0, verbose=False)
    server.start()
    host, port = server.get_host_and_port()
    environment = pytest.MonkeyPatch()
    environment.setenv("AWS_ENDPOINT_URL", f"http://{host}:{port}")
    environment.setenv("AWS_ACCESS_KEY_ID", "testing")
    environment.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    environment.setenv("AWS_DEFAULT_REGION", "us-east-1")
    environment.setenv("AWS_EC2_METADATA_DISABLED", "true")
    # Polars only talks to a server without TLS when told it may.
    environment.setenv("AWS_ALLOW_HTTP", "true")
    for name in ("AWS_PROFILE", "AWS_SESSION_TOKEN", "AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE"):
        environment.delenv(name, raising=False)
    S3Client().set_as_default_client()
    try:
        yield botocore.session.get_session().create_client("s3")
    finally:
        cloudpathlib_client_before.set_as_default_client()
        environment.undo()
        server.stop()


@pytest.fixture(scope="module")
def s3() -> Iterator[Any]:
    """A fake S3 server for the tests of one module, and a client for it."""
    with fake_s3() as client:
        yield client


@pytest.fixture
def bucket(s3: Any) -> str:
    name = f"bsf-test-{uuid.uuid4().hex[:12]}"
    s3.create_bucket(Bucket=name)
    # With versioning on, every write gives the object a new version ID. That is how the
    # tests tell an object that was written again from one that was left alone.
    s3.put_bucket_versioning(Bucket=name, VersioningConfiguration={"Status": "Enabled"})
    return name


class FakeOEDI:
    """Stands in for NREL's OEDI file server, so download tests run without a network.

    `files` maps a path under `OEDI_WEB_URL` to its content. A path that was not added answers 404.
    """

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.requests: list[tuple[str, str]] = []
        self._failures_left: dict[str, int] = {}
        self._cut_short_left: dict[str, int] = {}

    def add(self, path: str, content: bytes) -> None:
        self.files[path] = content

    def add_parquet(self, path: str, frame: pl.DataFrame) -> None:
        buffer = io.BytesIO()
        frame.write_parquet(buffer)
        self.add(path, buffer.getvalue())

    def fail(self, path: str, times: int) -> None:
        """Answer the next `times` downloads of `path` with a server error."""
        self._failures_left[path] = times

    def cut_short(self, path: str, times: int) -> None:
        """Answer the next `times` downloads of `path` with the first half of the file, as a damaged download."""
        self._cut_short_left[path] = times

    def count(self, method: str, path: str) -> int:
        return self.requests.count((method, path))

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if not url.startswith(OEDI_WEB_URL):
            return httpx.Response(404)
        path = url.removeprefix(OEDI_WEB_URL)
        self.requests.append((request.method, path))
        if request.method == "GET" and self._failures_left.get(path, 0) > 0:
            self._failures_left[path] -= 1
            return httpx.Response(503)
        if path not in self.files:
            return httpx.Response(404)
        if request.method == "GET" and self._cut_short_left.get(path, 0) > 0:
            self._cut_short_left[path] -= 1
            return httpx.Response(200, content=self.files[path][: len(self.files[path]) // 2])
        return httpx.Response(200, content=self.files[path])


@pytest.fixture
def fake_oedi(monkeypatch: pytest.MonkeyPatch) -> FakeOEDI:
    """Route the downloader's HTTP requests to a `FakeOEDI`, and retry without waiting."""
    server = FakeOEDI()
    client_with_fake_server = functools.partial(httpx.AsyncClient, transport=httpx.MockTransport(server.handler))
    monkeypatch.setattr(httpx, "AsyncClient", client_with_fake_server)
    for retried in (
        metadata._download_and_process_metadata,
        annualcurves._download_and_process_annual_results,
        loadcurves._download_and_process_load_curves_for_building,
        energymodels._download_and_process_energy_models_for_building,
        weather._download_and_process,
    ):
        monkeypatch.setattr(retried.retry, "wait", tenacity.wait_none())
    monkeypatch.setattr(loadcurves, "expected_rows", rows_in_a_fake_load_curve)
    return server


FAKE_LOAD_CURVE_HOURS = 2


def rows_in_a_fake_load_curve(release: ReleaseKey, curve: loadcurves.LoadCurve) -> int:
    """The downloader checks every load curve for a whole year of rows. The made-up ones are two hours long."""
    rows = {"load_curve_15min": FAKE_LOAD_CURVE_HOURS * 4, "load_curve_hourly": FAKE_LOAD_CURVE_HOURS}
    return rows.get(curve, 1)


def fake_metadata_and_annual_results(buildings: Collection[Building]) -> pl.DataFrame:
    """A small file shaped like NREL's metadata and annual results, with two buildings nobody asked for."""
    ids = [building.id for building in buildings] + [9_999_998, 9_999_999]
    return pl.DataFrame({
        "bldg_id": ids,
        "upgrade": [0] * len(ids),
        "weight": [252.3] * len(ids),
        "in.sqft": [float(1000 + id_ % 7) for id_ in ids],
        "out.electricity.total.energy_consumption": [float(id_ % 11) for id_ in ids],
    })


def fake_load_curve_15min(release: ReleaseKey, bldg_id: int, hours: int = FAKE_LOAD_CURVE_HOURS) -> pl.DataFrame:
    """A 15-minute load curve with every column the release's aggregation rules name."""
    columns = pl.read_csv(LOAD_CURVE_COLUMN_AGGREGATION / f"{release}.csv")["name"].to_list()
    rows = hours * 4
    start = datetime(2018, 1, 1, 0, 15)
    data: dict[str, list[datetime] | list[int] | list[float]] = {
        "timestamp": [start + timedelta(minutes=15 * i) for i in range(rows)]
    }
    for column in columns:
        if column == "timestamp":
            continue
        data[column] = [bldg_id] * rows if column == "bldg_id" else [float(i + 1) for i in range(rows)]
    return pl.DataFrame(data)


@pytest.fixture(scope="session")
def vcr_config():
    return {"record_mode": "new_episodes"}


@pytest.fixture(scope="function")
def cleanup_downloads():
    """Fixture to provide a temporary directory for test downloads.

    This fixture:
    1. Creates a temporary directory for test data
    2. Yields the path to the test
    3. Automatically cleans up the temporary directory after the test completes

    This ensures each test starts with a clean slate and doesn't interfere with
    any work-in-progress data in the working directory.
    """
    with TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture(scope="module")
def integration_test_data():
    """Download shared test data for integration tests.

    Downloads metadata, hourly and 15min load curves for:
    - 10 buildings (5 from NY, 5 from AL)
    - Release: res_2024_tmy3_2
    - Upgrades: 0, 4, 8

    Data is stored in tests/data/ and outputs go to tests/outputs/.
    This data is NOT cleaned up automatically to allow inspection and reuse.
    """
    # Create directories
    test_data_dir = Path("tests/data")
    test_outputs_dir = Path("tests/outputs")
    test_data_dir.mkdir(parents=True, exist_ok=True)
    test_outputs_dir.mkdir(parents=True, exist_ok=True)

    # Check if data already exists by looking for expected directories
    expected_metadata_dir = test_data_dir / "res_2024_tmy3_2" / "metadata"
    expected_load_curve_dir = test_data_dir / "res_2024_tmy3_2" / "load_curve_15min"
    expected_hourly_load_curve_dir = test_data_dir / "res_2024_tmy3_2" / "load_curve_hourly"
    data_exists = (
        expected_metadata_dir.exists() and expected_load_curve_dir.exists() and expected_hourly_load_curve_dir.exists()
    )

    # Fetch building IDs for NY and AL
    ny_bldg_ids_upgrade0 = fetch_bldg_ids(
        product="resstock",
        release_year="2024",
        weather_file="tmy3",
        release_version="2",
        state="NY",
        upgrade_id="0",
    )
    al_bldg_ids_upgrade0 = fetch_bldg_ids(
        product="resstock",
        release_year="2024",
        weather_file="tmy3",
        release_version="2",
        state="AL",
        upgrade_id="0",
    )

    # Select first 5 from each state
    ny_bldgs = ny_bldg_ids_upgrade0[:5]
    al_bldgs = al_bldg_ids_upgrade0[:5]

    if not data_exists:
        # Create building IDs for all upgrade combinations
        bldg_ids_to_download = []
        for upgrade in ["0", "4", "8"]:
            for bldg in ny_bldgs:
                bldg_ids_to_download.append(
                    type(bldg)(
                        bldg_id=bldg.bldg_id,
                        release_number="2",
                        release_year="2024",
                        res_com="resstock",
                        weather="tmy3",
                        upgrade_id=upgrade,
                        state="NY",
                    )
                )
            for bldg in al_bldgs:
                bldg_ids_to_download.append(
                    type(bldg)(
                        bldg_id=bldg.bldg_id,
                        release_number="2",
                        release_year="2024",
                        res_com="resstock",
                        weather="tmy3",
                        upgrade_id=upgrade,
                        state="AL",
                    )
                )

        # Download metadata and load curves
        fetch_bldg_data(
            bldg_ids=bldg_ids_to_download,
            file_type=("metadata", "load_curve_hourly", "load_curve_15min"),
            output_dir=test_data_dir,
            max_workers=5,
        )

    # Return building info for tests to use
    yield {
        "ny_bldg_ids": [b.bldg_id for b in ny_bldgs],
        "al_bldg_ids": [b.bldg_id for b in al_bldgs],
        "data_path": test_data_dir,
        "outputs_path": test_outputs_dir,
    }
