# Databricks notebook source
# MAGIC %md
# MAGIC # 05 - Job runner (called by the web interface)
# MAGIC
# MAGIC The web interface starts this notebook as a **Databricks Job** through the Jobs API and passes
# MAGIC its parameters. Databricks keeps the job status (queued, running, succeeded, failed) with start and end
# MAGIC times; this notebook also writes its own record to `history/runs.jsonl` and the results to
# MAGIC `results/<run_id>/`.
# MAGIC
# MAGIC * `task = profile` - data measures for **any uploaded file** (CSV, JSON or Parquet). With `prep`
# MAGIC   (a comma-separated list chosen in the web interface) it also prepares the file, saves the prepared
# MAGIC   table as `prepared.csv` and measures it again. Without `prep` it works exactly as before.
# MAGIC * `task = agg | kmeans | regression | fpgrowth | features | all` - Spark tasks on the prepared
# MAGIC   taxi data, on a standalone cluster with the chosen number of workers

# COMMAND ----------

dbutils.widgets.text("task", "profile")
dbutils.widgets.text("input_path", "")
dbutils.widgets.text("workers", "4")
dbutils.widgets.text("run_label", "")
dbutils.widgets.text("prep", "")  # e.g. "remove_duplicates,fill_missing" - empty = measures only
TASK = dbutils.widgets.get("task").strip()
INPUT = dbutils.widgets.get("input_path").strip()
WORKERS = int(dbutils.widgets.get("workers") or 4)
LABEL = dbutils.widgets.get("run_label").strip()
PREP_TEXT = dbutils.widgets.get("prep").strip()


# COMMAND ----------

import os, sys, json, glob, shutil, time
from datetime import datetime, timezone

BASE = "/Volumes/workspace/default/cloud_project"
YEAR = 2023

def find_src():
    """The project's Python scripts: next to the notebooks (workspace files) or the Volume copy."""
    here = os.getcwd()
    for d in [os.path.join(os.path.dirname(here), "src"), os.path.join(here, "src"), f"{BASE}/code"]:
        if os.path.exists(os.path.join(d, "spark_tasks.py")):
            return d
    raise FileNotFoundError("spark_tasks.py not found - run notebook 01 first")

SRC = find_src()
CODE = "/tmp/cp_code"
os.makedirs(CODE, exist_ok=True)
for f in ("spark_tasks.py", "standalone_cluster.py"):
    shutil.copy(os.path.join(SRC, f), CODE)
sys.path.insert(0, CODE)
import importlib, standalone_cluster as cluster
importlib.reload(cluster)
print("code from:", SRC)

def local_copy_of_silver():
    """Copy the prepared data from the cloud Volume to the machine's local disk once,
    so that every worker reads it at the same speed."""
    dst = "/tmp/cp_data/silver"
    src = f"{BASE}/silver/yellow_{YEAR}"
    if not os.path.exists(os.path.join(dst, "_SUCCESS")):
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst)
    size = sum(os.path.getsize(p) for p in glob.glob(dst + "/*.parquet")) / 1e9
    print(f"silver data on local disk: {dst} ({size:.2f} GB)")
    return dst

def append_jsonl(path, rec):
    old = open(path).read() if os.path.exists(path) else ""
    with open(path, "w") as f:
        f.write(old + json.dumps(rec, default=str) + "\n")

def save_history(rec):
    """Add one record to history/runs.jsonl. Cloud Volumes do not support appending to a file,
    so the file is read and written again in full."""
    os.makedirs(f"{BASE}/history", exist_ok=True)
    append_jsonl(f"{BASE}/history/runs.jsonl", rec)

# COMMAND ----------

from pyspark.sql import functions as F
run_id = LABEL or datetime.now(timezone.utc).strftime("job_%Y%m%d_%H%M%S")
started = datetime.now(timezone.utc).isoformat()
out = f"{BASE}/results/{run_id}"
os.makedirs(out, exist_ok=True)
save_history({"run_id": run_id, "task": TASK, "input": INPUT, "workers": WORKERS, "status": "running",
              "started_utc": started, **({"prep": PREP_TEXT} if PREP_TEXT else {})})

def read_any(path):
    ext = path.lower().rsplit(".", 1)[-1]
    if ext == "csv":
        return spark.read.option("header", True).option("inferSchema", True).csv(path)
    if ext in ("json", "jsonl"):
        return spark.read.option("multiLine", ext == "json").json(path)
    return spark.read.parquet(path)

def measures(df):
    """Rows, columns, missing values, duplicates, distinct values and statistics of number columns."""
    n = df.count()
    cols = df.columns
    miss = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in cols]).first().asDict()
    distinct = df.select([F.approx_count_distinct(c).alias(c) for c in cols]).first().asDict()
    dups = n - df.dropDuplicates().count()
    numeric = [f.name for f in df.schema.fields if f.dataType.typeName() in
               ("integer", "long", "double", "float", "decimal", "short")]
    stats = df.select(numeric).summary("mean", "stddev", "min", "50%", "max").toPandas() if numeric else None
    res = {"rows": n, "columns": len(cols), "duplicate_rows": dups,
           "missing": {k: int(v or 0) for k, v in miss.items()},
           "distinct_approx": {k: int(v) for k, v in distinct.items()},
           "numeric_summary": stats.to_dict(orient="records") if stats is not None else []}
    return res

def profile(path):
    res = measures(read_any(path))
    json.dump(res, open(f"{out}/profile.json", "w"), indent=2, default=str)
    return res

def load_prepare_module():
    """src/prepare_upload.py, from the same place as the other scripts or from the Volume copy."""
    for d in (SRC, f"{BASE}/code"):
        if os.path.exists(os.path.join(d, "prepare_upload.py")):
            shutil.copy(os.path.join(d, "prepare_upload.py"), CODE)
            import prepare_upload
            return importlib.reload(prepare_upload)
    raise FileNotFoundError("prepare_upload.py not found - upload src/prepare_upload.py first")

def write_one_csv(df, dest):
    """Spark writes a folder of part files; keep one CSV file at dest."""
    tmp = dest + "_parts"
    df.coalesce(1).write.mode("overwrite").option("header", True).csv(tmp)
    parts = sorted(glob.glob(f"{tmp}/part-*.csv"))
    if parts:
        shutil.copyfile(parts[0], dest)
    else:  # no rows left: keep the header only
        open(dest, "w").write(",".join(df.columns) + "\n")
    shutil.rmtree(tmp, ignore_errors=True)

def prepare_file(path, before):
    """Run the chosen preparation steps, save prepared.csv and measure it again."""
    prep = load_prepare_module()
    ops, ignored = prep.parse_ops(PREP_TEXT)
    prepared, steps = prep.prepare(read_any(path), ops)
    write_one_csv(prepared, f"{out}/prepared.csv")
    after = measures(spark.read.option("header", True).option("inferSchema", True).csv(f"{out}/prepared.csv"))
    json.dump(after, open(f"{out}/profile_prepared.json", "w"), indent=2, default=str)
    summary = {"operations": ops, "ignored": ignored, "rows_before": before["rows"], "rows_after": after["rows"],
               "prepared_file": f"results/{run_id}/prepared.csv", "steps": steps}
    json.dump(summary, open(f"{out}/prep.json", "w"), indent=2, default=str)
    return summary


# COMMAND ----------

status, error, result = "completed", None, None
try:
    if TASK == "profile":
        result = profile(INPUT)
        if PREP_TEXT:
            p = prepare_file(INPUT, result)
            result = {**result, "preparation": {k: p[k] for k in ("operations", "rows_before", "rows_after")}}
    else:
        cluster.ensure_env()
        data = INPUT if INPUT.endswith("/silver") else local_copy_of_silver()
        cluster.stop_cluster()
        cluster.start_cluster(WORKERS, worker_memory="2500m")
        r = cluster.submit(f"{CODE}/spark_tasks.py",
                           ["--input", data, "--output", f"/tmp/cp_out/{run_id}", "--task", TASK, "--run-id", run_id],
                           n_executors=WORKERS, executor_memory="2g", driver_memory="4g", timeout=5400)
        cluster.stop_cluster()
        if os.path.exists(f"/tmp/cp_out/{run_id}"):
            shutil.copytree(f"/tmp/cp_out/{run_id}", out, dirs_exist_ok=True)
        result = (r["metrics"] or {}).get("tasks")
        if r["returncode"] != 0 or not result or any(t["status"] != "completed" for t in result):
            status, error = "failed", r["stderr_tail"][-1500:]
except Exception as e:
    status, error = "failed", f"{type(e).__name__}: {e}"

rec = {"run_id": run_id, "task": TASK, "input": INPUT, "workers": WORKERS, "status": status,
       **({"prep": PREP_TEXT} if PREP_TEXT else {}),
       "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
       "error": error, "result": result}
save_history(rec)
json.dump(rec, open(f"{out}/run.json", "w"), indent=2, default=str)
print(json.dumps(rec, indent=1, default=str)[:4000])
dbutils.notebook.exit(json.dumps({"run_id": run_id, "status": status, "results": out}))
