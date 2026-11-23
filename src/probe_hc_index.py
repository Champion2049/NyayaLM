from s3util import HC_BUCKET, client, list_keys

s3 = client()
pre = "data/pdf/year=2024/court=7_26/"
print([k for k, _ in list_keys(HC_BUCKET, pre, "/")])
r = s3.list_objects_v2(Bucket=HC_BUCKET, Prefix=pre + "bench=dhcdb/", MaxKeys=3)
print([(o["Key"], o["Size"]) for o in r.get("Contents", [])])
k = "data/pdf/year=2024/court=7_26/bench=dhcdb/DLHC010887372009_1_2024-12-19.pdf"
print(s3.head_object(Bucket=HC_BUCKET, Key=k)["ContentLength"])
