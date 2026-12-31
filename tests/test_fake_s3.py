"""Tests of the fake S3 server the other tests read and write through (`fake_s3` in conftest.py)."""

from cloudpathlib import S3Client, S3Path

from tests.conftest import fake_s3

BUCKET = "bsf-test-fake-s3"


def test_cloudpathlib_reads_from_each_new_fake_server() -> None:
    # Each test module starts its own fake server, on its own port. cloudpathlib has to follow it to
    # the new port, or every module after the first one fails with "Connection refused".
    client_before = S3Client.get_default_client()
    for content in (b"first server", b"second server"):
        with fake_s3() as s3:
            s3.create_bucket(Bucket=BUCKET)
            s3.put_object(Bucket=BUCKET, Key="file.txt", Body=content)
            assert S3Path(f"s3://{BUCKET}/file.txt").read_bytes() == content
    assert S3Client.get_default_client() is client_before
