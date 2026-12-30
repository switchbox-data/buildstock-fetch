"""Tests for converting load curves that are in S3.

They run against a fake S3 server that moto starts on this machine, so they need no AWS
account and no network. The per-building files are the made-up ones of test_bulk.py.
"""

import io
import uuid
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from buildstock_fetch import bulk
from buildstock_fetch.bulk import (
    BuildingsExistError,
    BulkBuilding,
    ConversionError,
    TargetNotEmptyError,
    convert_load_curves,
    write_bulk_load_curves,
)
from buildstock_fetch.cli.main import app
from tests.test_bulk import (
    BUILDINGS,
    RELEASE,
    ROWS,
    SMALL_SIZES,
    STATE,
    building_frame,
    puma_by_bldg_id,
    write_metadata,
    write_per_building,
)

# The fake S3 server (the `s3` and `bucket` fixtures) is in conftest.py.
pytest.importorskip("moto.server", reason="the S3 tests need moto: install the 'test' extra")

PER_BUILDING = f"load_curve_hourly/state={STATE}/upgrade=00"
BULK = f"load_curve_hourly_bulk/state={STATE}/upgrade=00"
METADATA = f"metadata/state={STATE}/upgrade=00/metadata.parquet"


@pytest.fixture(scope="module")
def bldg_ids() -> list[int]:
    return sorted(puma_by_bldg_id(RELEASE, STATE))[:BUILDINGS]


@pytest.fixture(scope="module")
def local_release(tmp_path_factory: pytest.TempPathFactory, bldg_ids: list[int]) -> Path:
    """The per-building files on disk, and the bulk layout made from them on disk, to compare with."""
    folder = tmp_path_factory.mktemp("local") / RELEASE
    write_per_building(folder, bldg_ids)
    write_metadata(folder, bldg_ids)
    convert_load_curves(folder.parent, RELEASE, "bulk", **SMALL_SIZES)
    return folder


@pytest.fixture
def release_url(s3: Any, bucket: str, local_release: Path) -> str:
    """A release folder in S3 that holds hourly per-building files and metadata for fifty RI buildings."""
    for path in sorted((local_release / PER_BUILDING).iterdir()):
        s3.put_object(Bucket=bucket, Key=f"data/{RELEASE}/{PER_BUILDING}/{path.name}", Body=path.read_bytes())
    s3.put_object(Bucket=bucket, Key=f"data/{RELEASE}/{METADATA}", Body=(local_release / METADATA).read_bytes())
    return f"s3://{bucket}/data/{RELEASE}"


@pytest.fixture
def bulk_url(release_url: str) -> str:
    """The same release folder after converting to the bulk layout. Returns the bulk folder."""
    convert_load_curves(*data_and_release(release_url), "bulk", **SMALL_SIZES)
    return f"{release_url}/{BULK}"


def data_and_release(release_url: str) -> tuple[str, str]:
    """The two arguments the conversion takes for a release folder: the folder it is in, and its name."""
    data_url, _, release = release_url.rpartition("/")
    return data_url, release


def objects(s3: Any, bucket: str, prefix: str = "") -> dict[str, str]:
    """Every key under a prefix, with the version ID that changes when the object is written again."""
    found: dict[str, str] = {}
    for page in s3.get_paginator("list_object_versions").paginate(Bucket=bucket, Prefix=prefix):
        # A deleted object has a delete marker as its latest version, and is not listed under "Versions".
        deleted = {marker["Key"] for marker in page.get("DeleteMarkers", []) if marker["IsLatest"]}
        found |= {
            entry["Key"]: entry["VersionId"]
            for entry in page.get("Versions", [])
            if entry["IsLatest"] and entry["Key"] not in deleted
        }
    return found


def names(s3: Any, bucket: str, folder: str) -> list[str]:
    prefix = f"data/{RELEASE}/{folder}/"
    return sorted(key[len(prefix) :] for key in objects(s3, bucket, prefix))


def read_object(s3: Any, bucket: str, key: str) -> pl.DataFrame:
    return pl.read_parquet(io.BytesIO(s3.get_object(Bucket=bucket, Key=key)["Body"].read()))


def read_s3_folder(s3: Any, bucket: str, folder: str) -> dict[str, pl.DataFrame]:
    prefix = f"data/{RELEASE}/{folder}/"
    return {key[len(prefix) :]: read_object(s3, bucket, key) for key in sorted(objects(s3, bucket, prefix))}


def read_local_folder(folder: Path) -> dict[str, pl.DataFrame]:
    return {path.name: pl.read_parquet(path, hive_partitioning=False) for path in sorted(folder.glob("*.parquet"))}


# --- Per-building files to the bulk layout ---


def test_bulk_in_s3_holds_what_a_conversion_on_disk_writes(
    s3: Any, bucket: str, release_url: str, local_release: Path, bldg_ids: list[int]
) -> None:
    before = objects(s3, bucket)

    conversion = convert_load_curves(*data_and_release(release_url), "bulk", **SMALL_SIZES)

    [folder] = conversion.folders
    assert folder.source == f"{release_url}/{PER_BUILDING}"
    assert folder.target == f"{release_url}/{BULK}"
    assert (folder.buildings, folder.files, folder.rows) == (len(bldg_ids), 3, len(bldg_ids) * ROWS)
    on_disk = read_local_folder(local_release / BULK)
    in_s3 = read_s3_folder(s3, bucket, BULK)
    assert list(in_s3) == list(on_disk) == ["part-00000.parquet", "part-00001.parquet", "part-00002.parquet"]
    for name, frame in in_s3.items():
        assert frame.equals(on_disk[name])
        assert frame.schema == on_disk[name].schema
    # The source objects were not written again, and nothing else was added.
    after = objects(s3, bucket)
    assert {key: after[key] for key in before} == before
    assert set(after) - set(before) == {f"data/{RELEASE}/{BULK}/{name}" for name in in_s3}


def test_bulk_in_s3_has_the_same_row_groups_as_on_disk(
    s3: Any, bucket: str, bulk_url: str, local_release: Path
) -> None:
    for path in sorted((local_release / BULK).iterdir()):
        data = s3.get_object(Bucket=bucket, Key=f"data/{RELEASE}/{BULK}/{path.name}")["Body"].read()
        in_s3, on_disk = pq.ParquetFile(io.BytesIO(data)).metadata, pq.ParquetFile(path).metadata
        assert [in_s3.row_group(index).num_rows for index in range(in_s3.num_row_groups)] == [
            on_disk.row_group(index).num_rows for index in range(on_disk.num_row_groups)
        ]
        assert in_s3.row_group(0).column(0).compression == "ZSTD"


def test_no_temporary_or_folder_objects_are_left_in_the_bucket(s3: Any, bucket: str, bulk_url: str) -> None:
    keys = list(objects(s3, bucket))

    assert not [key for key in keys if ".bsf-convert-" in key]
    assert not [key for key in keys if key.endswith("/")]
    assert all(key.endswith(".parquet") for key in keys)


def test_progress_reports_the_s3_folder(release_url: str, bldg_ids: list[int]) -> None:
    seen: list[tuple[Any, int, int]] = []

    convert_load_curves(
        *data_and_release(release_url), "bulk", on_progress=lambda *step: seen.append(step), **SMALL_SIZES
    )

    assert {folder for folder, _, _ in seen} == {f"{release_url}/{BULK}"}
    assert max(done for _, done, _ in seen) == len(bldg_ids)
    assert {total for _, _, total in seen} == {len(bldg_ids)}


def test_a_release_in_s3_without_metadata_takes_it_from_where_it_is_pointed(
    s3: Any, bucket: str, release_url: str, local_release: Path
) -> None:
    # A copy that has load curves only, next to the release it was copied from, which has the metadata.
    for path in sorted((local_release / PER_BUILDING).iterdir())[:4]:
        s3.put_object(Bucket=bucket, Key=f"data/my-copy/{PER_BUILDING}/{path.name}", Body=path.read_bytes())
    before = objects(s3, bucket)

    with pytest.raises(ConversionError, match=f"There is no metadata for RI in s3://{bucket}/data/my-copy/metadata"):
        convert_load_curves(f"s3://{bucket}/data", "my-copy", "bulk")
    assert objects(s3, bucket) == before

    # A slash at the end of the data folder changes nothing. The metadata is a folder, or one file.
    conversion = convert_load_curves(f"s3://{bucket}/data/", "my-copy", "bulk", metadata=f"{RELEASE}/metadata")
    one_file = convert_load_curves(
        f"s3://{bucket}/data", "my-copy", "bulk", metadata=f"{release_url}/{METADATA}", replace=True
    )

    assert conversion.folders[0].target == f"s3://{bucket}/data/my-copy/{BULK}"
    assert conversion.folders[0].buildings == one_file.folders[0].buildings == 4


def test_both_in_s3_completes_layouts_that_hold_different_buildings(
    s3: Any, bucket: str, release_url: str, bulk_url: str, bldg_ids: list[int]
) -> None:
    # One building is in the bulk layout only, and another has a per-building file only.
    one_more = sorted(puma_by_bldg_id(RELEASE, STATE))[BUILDINGS]
    s3.delete_object(Bucket=bucket, Key=f"data/{RELEASE}/{PER_BUILDING}/{bldg_ids[0]}-0.parquet")
    file = io.BytesIO()
    building_frame(one_more).write_parquet(file)
    s3.put_object(Bucket=bucket, Key=f"data/{RELEASE}/{PER_BUILDING}/{one_more}-0.parquet", Body=file.getvalue())
    metadata = io.BytesIO()
    pl.DataFrame({
        "bldg_id": [*bldg_ids, one_more],
        "in.puma": [puma_by_bldg_id(RELEASE, STATE)[bldg_id] for bldg_id in [*bldg_ids, one_more]],
    }).write_parquet(metadata)
    s3.put_object(Bucket=bucket, Key=f"data/{RELEASE}/{METADATA}", Body=metadata.getvalue())

    conversion = convert_load_curves(*data_and_release(release_url), "both", **SMALL_SIZES)

    (difference,) = conversion.differences
    assert (difference.per_building, difference.bulk) == (f"{release_url}/{PER_BUILDING}", bulk_url)
    assert (difference.only_in_bulk, difference.only_in_per_building) == ({bldg_ids[0]}, {one_more})
    assert [(folder.layout, folder.buildings) for folder in conversion.folders] == [("per_building", 1), ("bulk", 51)]
    assert len(names(s3, bucket, PER_BUILDING)) == 51
    in_bulk = {
        bldg_id
        for name in names(s3, bucket, BULK)
        for bldg_id in read_object(s3, bucket, f"data/{RELEASE}/{BULK}/{name}")["bldg_id"].unique().to_list()
    }
    assert in_bulk == {*bldg_ids, one_more}
    assert convert_load_curves(*data_and_release(release_url), "both").differences == []


def test_both_in_s3_writes_the_layout_that_is_missing(
    s3: Any, bucket: str, release_url: str, bldg_ids: list[int]
) -> None:
    to_bulk = convert_load_curves(*data_and_release(release_url), "both", **SMALL_SIZES)
    again = convert_load_curves(*data_and_release(release_url), "both")
    for key in objects(s3, bucket, f"data/{RELEASE}/{PER_BUILDING}/"):
        s3.delete_object(Bucket=bucket, Key=key)
    to_per_building = convert_load_curves(*data_and_release(release_url), "both")

    assert [folder.layout for folder in to_bulk.folders] == ["bulk"]
    assert again.folders == []
    assert again.already_in_both == [f"{release_url}/{PER_BUILDING}"]
    assert [folder.layout for folder in to_per_building.folders] == ["per_building"]
    assert len(names(s3, bucket, PER_BUILDING)) == len(bldg_ids)


def test_a_release_at_the_top_of_a_bucket(s3: Any, local_release: Path) -> None:
    bucket = f"bsf-test-{uuid.uuid4().hex[:12]}"
    s3.create_bucket(Bucket=bucket)
    for path in sorted((local_release / PER_BUILDING).iterdir())[:4]:
        s3.put_object(Bucket=bucket, Key=f"{RELEASE}/{PER_BUILDING}/{path.name}", Body=path.read_bytes())
    s3.put_object(Bucket=bucket, Key=f"{RELEASE}/{METADATA}", Body=(local_release / METADATA).read_bytes())

    conversion = convert_load_curves(f"s3://{bucket}", RELEASE, "bulk")

    assert conversion.folders[0].target == f"s3://{bucket}/{RELEASE}/{BULK}"
    assert sorted(objects(s3, bucket, f"{RELEASE}/load_curve_hourly_bulk/")) == [f"{RELEASE}/{BULK}/part-00000.parquet"]


def test_empty_folder_objects_that_other_tools_create_are_not_taken_for_files(
    s3: Any, bucket: str, release_url: str, bldg_ids: list[int]
) -> None:
    # The S3 console's "Create folder" button writes an empty object whose key ends in "/".
    for folder in ("load_curve_hourly", PER_BUILDING, "load_curve_hourly_bulk", BULK):
        s3.put_object(Bucket=bucket, Key=f"data/{RELEASE}/{folder}/", Body=b"")

    conversion = convert_load_curves(*data_and_release(release_url), "bulk", **SMALL_SIZES)

    assert conversion.folders[0].buildings == len(bldg_ids)


# --- Back to per-building files ---


def test_round_trip_in_s3_gives_back_exactly_the_files_it_started_from(
    s3: Any, bucket: str, release_url: str, bulk_url: str, local_release: Path, bldg_ids: list[int]
) -> None:
    started_from = read_local_folder(local_release / PER_BUILDING)
    s3.delete_objects(
        Bucket=bucket,
        Delete={"Objects": [{"Key": key} for key in objects(s3, bucket, f"data/{RELEASE}/{PER_BUILDING}/")]},
    )

    conversion = convert_load_curves(*data_and_release(release_url), "per_building")

    assert conversion.folders[0].target == f"{release_url}/{PER_BUILDING}"
    assert (conversion.folders[0].buildings, conversion.folders[0].files) == (len(bldg_ids), len(bldg_ids))
    back = read_s3_folder(s3, bucket, PER_BUILDING)
    assert list(back) == list(started_from)
    for name, frame in back.items():
        assert frame.equals(started_from[name])
        assert frame.schema == started_from[name].schema
    assert not [key for key in objects(s3, bucket) if ".bsf-convert-" in key or key.endswith("/")]


def test_per_building_files_are_added_next_to_the_ones_already_in_s3(
    s3: Any, bucket: str, release_url: str, bulk_url: str, bldg_ids: list[int]
) -> None:
    kept, converted = bldg_ids[:3], bldg_ids[3:6]
    prefix = f"data/{RELEASE}/{PER_BUILDING}/"
    s3.delete_objects(
        Bucket=bucket,
        Delete={"Objects": [{"Key": f"{prefix}{bldg_id}-0.parquet"} for bldg_id in bldg_ids[3:]]},
    )
    before = objects(s3, bucket, prefix)

    conversion = convert_load_curves(*data_and_release(release_url), "per_building", bldg_ids=[*converted, 999_999_999])

    assert conversion.bldg_ids_not_found == {999_999_999}
    assert names(s3, bucket, PER_BUILDING) == sorted(f"{bldg_id}-0.parquet" for bldg_id in kept + converted)
    after = objects(s3, bucket, prefix)
    assert {key: after[key] for key in before} == before
    for bldg_id in converted:
        assert read_object(s3, bucket, f"{prefix}{bldg_id}-0.parquet").equals(building_frame(bldg_id))


def test_stops_before_writing_when_a_building_already_has_an_object(
    s3: Any, bucket: str, release_url: str, bulk_url: str, bldg_ids: list[int]
) -> None:
    before = objects(s3, bucket)

    with pytest.raises(BuildingsExistError) as stopped:
        convert_load_curves(*data_and_release(release_url), "per_building", bldg_ids=bldg_ids[:2])

    assert stopped.value.existing == {f"{release_url}/{PER_BUILDING}": sorted(bldg_ids[:2])}
    assert objects(s3, bucket) == before


def test_replace_overwrites_only_the_objects_of_the_buildings_converted(
    s3: Any, bucket: str, release_url: str, bulk_url: str, bldg_ids: list[int]
) -> None:
    prefix = f"data/{RELEASE}/{PER_BUILDING}/"
    changed = f"{prefix}{bldg_ids[0]}-0.parquet"
    data = io.BytesIO()
    building_frame(bldg_ids[0]).with_columns(pl.col("out.electricity.total.energy_consumption") * 2).write_parquet(data)
    s3.put_object(Bucket=bucket, Key=changed, Body=data.getvalue())
    before = objects(s3, bucket, prefix)

    convert_load_curves(*data_and_release(release_url), "per_building", bldg_ids=bldg_ids[:2], replace=True)

    after = objects(s3, bucket, prefix)
    rewritten = {f"{prefix}{bldg_id}-0.parquet" for bldg_id in bldg_ids[:2]}
    assert {key for key in after if after[key] != before[key]} == rewritten
    assert read_object(s3, bucket, changed).equals(building_frame(bldg_ids[0]))


# --- A target that already holds data, and failures ---


def test_stops_before_writing_when_the_bulk_folder_in_s3_holds_data(
    s3: Any, bucket: str, release_url: str, bulk_url: str
) -> None:
    before = objects(s3, bucket)

    with pytest.raises(TargetNotEmptyError) as stopped:
        convert_load_curves(*data_and_release(release_url), "bulk", **SMALL_SIZES)

    assert stopped.value.targets == [bulk_url]
    assert objects(s3, bucket) == before


def test_replace_leaves_no_file_of_the_old_bulk_folder(s3: Any, bucket: str, release_url: str, bulk_url: str) -> None:
    # The old folder had three files. With larger files the new one has a single file.
    assert names(s3, bucket, BULK) == ["part-00000.parquet", "part-00001.parquet", "part-00002.parquet"]

    convert_load_curves(*data_and_release(release_url), "bulk", replace=True)

    assert names(s3, bucket, BULK) == ["part-00000.parquet"]
    assert read_object(s3, bucket, f"data/{RELEASE}/{BULK}/part-00000.parquet").height == BUILDINGS * ROWS


def test_a_failure_while_writing_leaves_the_bucket_as_it_was(
    s3: Any, bucket: str, release_url: str, bulk_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = objects(s3, bucket)
    real, calls = bulk._row_group_frame, []

    def fail_on_the_third(*args: Any) -> pl.DataFrame:
        calls.append(1)
        if len(calls) == 3:
            msg = "connection lost"
            raise RuntimeError(msg)
        return real(*args)

    monkeypatch.setattr(bulk, "_row_group_frame", fail_on_the_third)

    with pytest.raises(RuntimeError, match="connection lost"):
        convert_load_curves(*data_and_release(release_url), "bulk", replace=True, max_workers=1, **SMALL_SIZES)

    assert objects(s3, bucket) == before


def test_a_failure_while_writing_per_building_objects_changes_nothing(
    s3: Any, bucket: str, release_url: str, bulk_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = objects(s3, bucket)
    real, calls = bulk._split_row_group, []

    def fail_on_the_third(*args: Any) -> int:
        calls.append(1)
        if len(calls) == 3:
            msg = "connection lost"
            raise RuntimeError(msg)
        return real(*args)

    monkeypatch.setattr(bulk, "_split_row_group", fail_on_the_third)

    with pytest.raises(RuntimeError, match="connection lost"):
        convert_load_curves(*data_and_release(release_url), "per_building", replace=True, max_workers=1)

    assert objects(s3, bucket) == before


def test_a_bucket_that_does_not_exist_is_a_conversion_error(s3: Any) -> None:
    with pytest.raises(ConversionError, match="A request to S3 failed"):
        convert_load_curves("s3://bsf-test-no-such-bucket", RELEASE, "bulk")


def test_nothing_to_convert_in_s3_is_an_error(bucket: str) -> None:
    with pytest.raises(ConversionError, match="No per-building load curves"):
        convert_load_curves(f"s3://{bucket}", RELEASE, "bulk")


def test_an_s3_location_given_as_a_path_is_refused() -> None:
    # Path("s3://bucket/key") drops a slash, so the location can no longer be told from a folder on disk.
    with pytest.raises(ValueError, match="as a string starting with s3://"):
        convert_load_curves(Path("s3://some-bucket/data"), RELEASE, "bulk")


def test_an_s3_location_needs_a_bucket() -> None:
    with pytest.raises(ValueError, match="has no bucket name"):
        convert_load_curves("s3://", RELEASE, "bulk")


# --- The store itself, the writer and the command ---


def test_folders_with_more_objects_than_one_s3_request_returns(s3: Any, bucket: str) -> None:
    # S3 lists and deletes at most 1,000 objects per request.
    for index in range(1005):
        s3.put_object(Bucket=bucket, Key=f"release/folder/{index:04d}.parquet", Body=b"x")
    s3.put_object(Bucket=bucket, Key="release/other/kept.parquet", Body=b"x")
    store = bulk._S3Store(f"s3://{bucket}/release")
    # The fake server accepts a larger delete request than S3 does, so check the size of each request.
    delete, deleted_per_request = store._client.delete_objects, []

    def counting_delete(**request: Any) -> Any:
        deleted_per_request.append(len(request["Delete"]["Objects"]))
        return delete(**request)

    store._client.delete_objects = counting_delete

    assert len(store.files("folder")) == 1005
    assert store.subfolders("") == ["folder", "other"]
    store.remove_folder("folder")

    assert list(objects(s3, bucket)) == ["release/other/kept.parquet"]
    assert deleted_per_request == [1000, 5]


def test_a_file_too_large_for_s3_to_copy_stops_before_the_target_changes(
    s3: Any, bucket: str, release_url: str, bulk_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = objects(s3, bucket)
    monkeypatch.setattr(bulk, "_S3_COPY_LIMIT", 1000)  # bytes; the real limit is 5 GB

    with pytest.raises(ConversionError, match="larger than 5 GB"):
        convert_load_curves(*data_and_release(release_url), "bulk", replace=True, **SMALL_SIZES)

    assert objects(s3, bucket) == before


def test_writer_writes_straight_to_s3(s3: Any, bucket: str) -> None:
    rows = {bldg_id: building_frame(bldg_id) for bldg_id in (3, 1, 2)}

    written = write_bulk_load_curves(
        f"s3://{bucket}/somewhere/else",
        [BulkBuilding(1, "G44000102"), BulkBuilding(2, "G44000101"), BulkBuilding(3, None)],
        lambda ids: pl.concat([rows[bldg_id] for bldg_id in ids]),
        ROWS,
        bsf_version="1.6.7",
    )

    assert written == [f"s3://{bucket}/somewhere/else/part-00000.parquet"]
    assert list(objects(s3, bucket)) == ["somewhere/else/part-00000.parquet"]
    frame = read_object(s3, bucket, "somewhere/else/part-00000.parquet")
    assert frame["bldg_id"].unique(maintain_order=True).to_list() == [2, 1, 3]
    assert frame["bsf_version"].unique().to_list() == ["1.6.7"]


def test_bsf_convert_takes_an_s3_location(s3: Any, bucket: str, release_url: str, bldg_ids: list[int]) -> None:
    runner = CliRunner()

    convert = ["convert", *data_and_release(release_url)]

    to_bulk = runner.invoke(app, [*convert, "--rows_per_row_group", "192", "--rows_per_file", "480"])
    again = runner.invoke(app, convert)
    back = runner.invoke(app, [*convert, "--to", "per_building", "--replace"])

    assert to_bulk.exit_code == 0, to_bulk.output
    assert f"{release_url}/{BULK}" in to_bulk.output.replace("\n", "")
    assert again.exit_code == 1
    assert "already hold data" in again.output
    assert back.exit_code == 0, back.output
    assert len(names(s3, bucket, PER_BUILDING)) == len(bldg_ids)
    assert len(names(s3, bucket, BULK)) == 3


def test_bsf_convert_says_why_when_s3_cannot_be_reached(s3: Any) -> None:
    result = CliRunner().invoke(app, ["convert", "s3://bsf-test-no-such-bucket", RELEASE])

    assert result.exit_code == 1
    assert "A request to S3 failed" in result.output
    assert "Traceback" not in result.output
