# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Setup and data ingestion
# MAGIC
# MAGIC **Cloud-Based Parallel Data Processing Service** (SICT 4313)
# MAGIC
# MAGIC This notebook prepares the cloud storage and loads the dataset:
# MAGIC 1. Creates a Unity Catalog **Volume** (`workspace.default.cloud_project`) used as the project's cloud storage.
# MAGIC 2. Downloads the **NYC TLC Yellow Taxi trip records for the full year 2023** (12 Parquet files, ~38 million trips)
# MAGIC    and the taxi-zone lookup table (CSV), and also saves the zone table as JSON, so all three required formats are present.
# MAGIC 3. Unifies the 12 monthly files into one schema and writes the **bronze** dataset (Parquet) to the Volume.
# MAGIC
# MAGIC Source: NYC Taxi & Limousine Commission open data (public, no login needed).

# COMMAND ----------

import os, json, time, urllib.request
from pyspark.sql import functions as F

CATALOG, SCHEMA, VOLUME = "workspace", "default", "cloud_project"
BASE = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
YEAR = 2023
TLC = "https://d37ci6vzurychx.cloudfront.net"

spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME} "
          "COMMENT 'Cloud storage for the SICT 4313 parallel data processing project'")
for d in ["raw/yellow", "raw/lookup", "uploads", "bronze", "silver", "results", "history", "code"]:
    os.makedirs(f"{BASE}/{d}", exist_ok=True)
print("Cloud storage ready:", BASE)
display(dbutils.fs.ls(BASE))

# COMMAND ----------

# MAGIC %md ## Download the raw files (Parquet + CSV) into the Volume

# COMMAND ----------

def download(url, dest, retries=3):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return os.path.getsize(dest), 0.0
    for attempt in range(retries):
        try:
            t = time.time()
            tmp = f"/tmp/{os.path.basename(dest)}"
            urllib.request.urlretrieve(url, tmp)
            with open(tmp, "rb") as src, open(dest, "wb") as dst:  # copy into the Volume
                while chunk := src.read(16 * 1024 * 1024):
                    dst.write(chunk)
            os.remove(tmp)
            return os.path.getsize(dest), round(time.time() - t, 1)
        except Exception as e:
            print("retry", attempt + 1, url, e)
            time.sleep(5)
    raise RuntimeError(f"could not download {url}")

rows = []
for m in range(1, 13):
    name = f"yellow_tripdata_{YEAR}-{m:02d}.parquet"
    size, sec = download(f"{TLC}/trip-data/{name}", f"{BASE}/raw/yellow/{name}")
    rows.append((name, round(size / 1e6, 1), sec))
    print(f"{name}: {size/1e6:.1f} MB ({sec}s)")

size, sec = download(f"{TLC}/misc/taxi_zone_lookup.csv", f"{BASE}/raw/lookup/taxi_zone_lookup.csv")
rows.append(("taxi_zone_lookup.csv", round(size / 1e6, 3), sec))
display(spark.createDataFrame(rows, ["file", "size_mb", "download_seconds"]))

# COMMAND ----------

# MAGIC %md ## Zone lookup: CSV -> JSON (third input format)

# COMMAND ----------

zones = (spark.read.option("header", True).option("inferSchema", True)
         .csv(f"{BASE}/raw/lookup/taxi_zone_lookup.csv"))
zones.coalesce(1).write.mode("overwrite").json(f"{BASE}/raw/lookup/taxi_zone_lookup_json")
display(zones.limit(10))
print("zones:", zones.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Unify the monthly files -> bronze
# MAGIC The monthly files do not share exactly the same schema (e.g. `airport_fee` vs `Airport_fee`, and
# MAGIC integer vs double types), so each file is read alone, column names are lower-cased and every column
# MAGIC is cast to one common schema before the union.

# COMMAND ----------

TARGET = {
    "vendorid": "int", "tpep_pickup_datetime": "timestamp", "tpep_dropoff_datetime": "timestamp",
    "passenger_count": "double", "trip_distance": "double", "ratecodeid": "double",
    "store_and_fwd_flag": "string", "pulocationid": "int", "dolocationid": "int",
    "payment_type": "int", "fare_amount": "double", "extra": "double", "mta_tax": "double",
    "tip_amount": "double", "tolls_amount": "double", "improvement_surcharge": "double",
    "total_amount": "double", "congestion_surcharge": "double", "airport_fee": "double",
}

parts = []
for m in range(1, 13):
    path = f"{BASE}/raw/yellow/yellow_tripdata_{YEAR}-{m:02d}.parquet"
    d = spark.read.parquet(path)
    d = d.toDF(*[c.lower() for c in d.columns])
    d = d.select(*[(F.col(c).cast(t) if c in d.columns else F.lit(None).cast(t)).alias(c)
                   for c, t in TARGET.items()])
    parts.append(d.withColumn("source_month", F.lit(m)))

bronze = parts[0]
for d in parts[1:]:
    bronze = bronze.unionByName(d)

(bronze.write.mode("overwrite").partitionBy("source_month")
       .parquet(f"{BASE}/bronze/yellow_{YEAR}"))

b = spark.read.parquet(f"{BASE}/bronze/yellow_{YEAR}")
print("bronze rows:", b.count())
display(b.groupBy("source_month").count().orderBy("source_month"))

# COMMAND ----------

json.dump({"dataset": f"NYC TLC Yellow Taxi {YEAR}", "bronze_path": f"{BASE}/bronze/yellow_{YEAR}",
           "rows": b.count(), "created": time.strftime("%Y-%m-%d %H:%M:%S")},
          open(f"{BASE}/history/ingest_summary.json", "w"), indent=2)
print(open(f"{BASE}/history/ingest_summary.json").read())

# COMMAND ----------

# MAGIC %md ## Keep a copy of the project's Spark scripts in the cloud storage (used by jobs)

# COMMAND ----------

import shutil
here = os.getcwd()
for d in [os.path.join(os.path.dirname(here), "src"), os.path.join(here, "src")]:
    if os.path.exists(os.path.join(d, "spark_tasks.py")):
        for f in ("spark_tasks.py", "standalone_cluster.py"):
            shutil.copy(os.path.join(d, f), f"{BASE}/code/{f}")
        print("copied scripts from", d)
        break
else:
    print("src folder not found next to the notebooks; working dir:", here, os.listdir(os.path.dirname(here)))
print(os.listdir(f"{BASE}/code"))
