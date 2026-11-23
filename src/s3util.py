"""Unsigned (no AWS account) access to the public judgment buckets."""
import os
import boto3
from botocore import UNSIGNED
from botocore.config import Config

SC_BUCKET = "indian-supreme-court-judgments"
HC_BUCKET = "indian-high-court-judgments"


def client():
    return boto3.client(
        "s3",
        config=Config(signature_version=UNSIGNED, retries={"max_attempts": 10, "mode": "adaptive"}),
        region_name="ap-south-1",
    )


def list_keys(bucket, prefix, delimiter=None):
    """Yield (key, size) for objects, or prefixes when a delimiter is given."""
    s3 = client()
    kw = {"Bucket": bucket, "Prefix": prefix}
    if delimiter:
        kw["Delimiter"] = delimiter
    while True:
        r = s3.list_objects_v2(**kw)
        if delimiter:
            for p in r.get("CommonPrefixes", []):
                yield p["Prefix"], None
        for o in r.get("Contents", []):
            yield o["Key"], o["Size"]
        if not r.get("IsTruncated"):
            break
        kw["ContinuationToken"] = r["NextContinuationToken"]


def download(bucket, key, dest):
    """Download to dest unless an identically sized file already exists."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    s3 = client()
    size = s3.head_object(Bucket=bucket, Key=key)["ContentLength"]
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        return dest
    tmp = dest + ".part"
    s3.download_file(bucket, key, tmp)
    os.replace(tmp, dest)
    return dest
