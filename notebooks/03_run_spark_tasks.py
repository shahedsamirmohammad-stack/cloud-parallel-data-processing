# Databricks notebook source
# MAGIC %md
# MAGIC # 03 - Run the Spark analysis tasks
# MAGIC
# MAGIC Starts a **Spark standalone cluster** (1 master + N workers, one core each) on the Databricks
# MAGIC compute, then submits `src/spark_tasks.py` with `spark-submit`:
# MAGIC
# MAGIC | Task | Type | Method |
# MAGIC |---|---|---|
# MAGIC | `regression` | supervised | Linear Regression + Random Forest predicting the fare |
# MAGIC | `kmeans` | unsupervised | K-Means clustering of trips (k chosen by silhouette) |
# MAGIC | `fpgrowth` | pattern mining | FP-Growth association rules on trip "baskets" |
# MAGIC | `agg` | time aggregation | hourly / daily / monthly / per-zone statistics |
# MAGIC | `features` | feature analysis | Pearson correlation matrix |
# MAGIC
# MAGIC Every run is recorded in `history/runs.jsonl` (status, start and end time, duration, error)
# MAGIC and the results are saved to `results/<run_id>/` in the cloud Volume.

# COMMAND ----------

dbutils.widgets.text("workers", "4")
dbutils.widgets.text("tasks", "all")
WORKERS = int(dbutils.widgets.get("workers"))
TASKS = dbutils.widgets.get("tasks")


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

cluster.ensure_env()
data = local_copy_of_silver()
cluster.stop_cluster()
cluster.start_cluster(WORKERS, worker_memory="2500m")
print("alive workers:", cluster.alive_workers())


# COMMAND ----------

run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
out_local = f"/tmp/cp_out/{run_id}"
task_list = ["agg", "features", "regression", "kmeans", "fpgrowth"] if TASKS == "all" else TASKS.split(",")
all_metrics = []
# One spark-submit per task: each task gets its own history record (status, start, end, error),
# so a slow or failed task never hides the results of the others.
for task in task_list:
    tid = f"{run_id}_{task}"
    started = datetime.now(timezone.utc).isoformat()
    save_history({"run_id": tid, "tasks": task, "workers": WORKERS, "status": "running",
                  "started_utc": started})
    r = cluster.submit(f"{CODE}/spark_tasks.py",
                       ["--input", data, "--output", out_local, "--task", task, "--run-id", tid,
                        "--choose-k"],
                       n_executors=WORKERS, executor_memory="2g", driver_memory="4g", timeout=3600)
    tm = (r["metrics"] or {}).get("tasks") or []
    ok = r["returncode"] == 0 and len(tm) > 0 and all(t["status"] == "completed" for t in tm)
    all_metrics += tm
    if os.path.exists(out_local):
        shutil.copytree(out_local, f"{BASE}/results/{run_id}", dirs_exist_ok=True)
    save_history({"run_id": tid, "tasks": task, "workers": WORKERS,
                  "status": "completed" if ok else "failed", "started_utc": started,
                  "finished_utc": datetime.now(timezone.utc).isoformat(),
                  "wall_seconds": r["wall_seconds"], "task_metrics": tm,
                  "error": None if ok else (tm[0]["error"] if tm and tm[0].get("error")
                                            else r["stderr_tail"][-1500:])})
    print(f"{task:<11} {'completed' if ok else 'FAILED'} | wall time {r['wall_seconds']} s", flush=True)
    if not ok:
        print(r["stdout_tail"][-1500:]); print(r["stderr_tail"][-1500:])
cluster.stop_cluster()
r = {"metrics": {"tasks": all_metrics}}


# COMMAND ----------

import pandas as pd
rows = [{"task": t["task"], "status": t["status"], "seconds": t["seconds"], "executors": t["executors"]}
        for t in (r["metrics"] or {}).get("tasks", [])]
display(pd.DataFrame(rows))
for t in (r["metrics"] or {}).get("tasks", []):
    print("=" * 30, t["task"]); print(json.dumps(t["result"], indent=1, default=str)[:3000])


# COMMAND ----------

# MAGIC %md ### Saved results


# COMMAND ----------

for p in sorted(glob.glob(f"{BASE}/results/{run_id}/*")):
    print(p)
