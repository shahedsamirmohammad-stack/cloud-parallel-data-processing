# Databricks notebook source
# MAGIC %md
# MAGIC # 00 - Environment check
# MAGIC Checks what this Databricks workspace offers: Spark version, CPU cores, Java, sample datasets, internet access, catalogs.

# COMMAND ----------

import os, sys, platform, subprocess, shutil
print("Python:", sys.version)
print("Platform:", platform.platform())
print("CPU cores (os.cpu_count):", os.cpu_count())
try:
    print("Spark version:", spark.version)
except Exception as e:
    print("spark error:", e)
print("java on PATH:", shutil.which("java"))
print("JAVA_HOME:", os.environ.get("JAVA_HOME"))
try:
    out = subprocess.run(["bash", "-lc", "nproc; free -g; df -h /tmp | tail -1"], capture_output=True, text=True, timeout=30)
    print(out.stdout, out.stderr)
except Exception as e:
    print("subprocess error:", e)

# COMMAND ----------

# Catalogs and schemas we can use
display(spark.sql("SHOW CATALOGS"))

# COMMAND ----------

display(spark.sql("SELECT current_catalog(), current_schema(), current_user()"))

# COMMAND ----------

# Sample datasets reachable?
for p in ["/databricks-datasets/nyctaxi/", "/databricks-datasets/"]:
    try:
        print(p, "->", [f.name for f in dbutils.fs.ls(p)][:20])
    except Exception as e:
        print(p, "ERROR:", str(e)[:300])

# COMMAND ----------

try:
    display(spark.sql("SHOW TABLES IN samples.nyctaxi"))
    print(spark.table("samples.nyctaxi.trips").count())
except Exception as e:
    print("samples error:", str(e)[:300])

# COMMAND ----------

# Internet egress test (public NYC TLC open data)
import urllib.request
for url in ["https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-01.parquet",
            "https://pypi.org/simple/pyspark/"]:
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=20) as r:
            print(url, r.status, r.headers.get("Content-Length"))
    except Exception as e:
        print(url, "ERROR:", str(e)[:200])
