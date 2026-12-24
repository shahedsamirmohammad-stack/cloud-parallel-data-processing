# Databricks notebook source
# MAGIC %md
# MAGIC # 04 - Performance evaluation: 1, 2, 4 and 8 workers
# MAGIC
# MAGIC Two tasks are timed on a Spark standalone cluster with **1, 2, 4 and 8 workers**
# MAGIC (one core and the same memory per worker), **3 runs each** after one warm-up run:
# MAGIC
# MAGIC * `agg` - time aggregation over the full year of trips (scan + shuffle heavy)
# MAGIC * `kmeans` - K-Means training (iterative, compute heavy)
# MAGIC
# MAGIC Speedup `S(n) = T(1) / T(n)` and efficiency `E(n) = S(n) / n` are computed from the average time.
# MAGIC The benchmark runs compute everything but do not save result tables (`--benchmark`),
# MAGIC so only the processing is timed.
# MAGIC
# MAGIC Every worker gets the same resources (1 core, 1 GB executor) so that 8 workers still fit in the
# MAGIC machine's memory. The benchmark uses a fixed 25% random sample of the year (about 9.3 million trips),
# MAGIC the same sample for every run, so a full test of 32 runs finishes within the platform's time limits.

# COMMAND ----------

dbutils.widgets.text("workers_list", "1,2,4,8")
dbutils.widgets.text("runs", "3")
dbutils.widgets.text("sample_frac", "0.25")
dbutils.widgets.text("kmeans_iter", "10")
WORKERS_LIST = [int(x) for x in dbutils.widgets.get("workers_list").split(",")]
RUNS = int(dbutils.widgets.get("runs"))
FRAC = dbutils.widgets.get("sample_frac")
KITER = dbutils.widgets.get("kmeans_iter")
TASKS = ["agg", "kmeans"]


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
print("CPU cores on this machine:", os.cpu_count())
PERF = f"{BASE}/results/performance"
os.makedirs(PERF, exist_ok=True)
raw_file = f"{PERF}/raw_runs.jsonl"


# COMMAND ----------

def bench(task, n, run_no):
    r = cluster.submit(f"{CODE}/spark_tasks.py",
                       ["--input", data, "--output", "/tmp/cp_out/bench", "--task", task, "--benchmark",
                        "--sample-frac", FRAC, "--kmeans-iter", KITER, "--run-id", f"bench_{task}_{n}_{run_no}"],
                       n_executors=n, executor_memory="1g", driver_memory="3g", timeout=7200)
    t = r["metrics"]["tasks"][0] if r["metrics"] else {}
    rec = {"task": task, "workers": n, "run": run_no, "task_seconds": t.get("seconds"),
           "wall_seconds": r["wall_seconds"], "executors_seen": t.get("executors"),
           "status": t.get("status", "failed"), "time_utc": datetime.now(timezone.utc).isoformat()}
    append_jsonl(raw_file, rec)
    print(rec, flush=True)
    if rec["status"] != "completed":
        print(r["stderr_tail"][-2000:])
    return rec

results = []
for n in WORKERS_LIST:
    cluster.stop_cluster()
    cluster.start_cluster(n, worker_memory="1200m")
    print(f"--- {n} worker(s) alive:", cluster.alive_workers(), flush=True)
    for task in TASKS:
        bench(task, n, 0)                      # warm-up (not counted)
        for i in range(1, RUNS + 1):
            results.append(bench(task, n, i))
cluster.stop_cluster()


# COMMAND ----------

import pandas as pd
df = pd.DataFrame(results)
df = df[df.status == "completed"]
summary = (df.groupby(["task", "workers"])["task_seconds"].agg(["mean", "std", "min", "max", "count"])
             .reset_index().rename(columns={"mean": "avg_seconds"}))
t1 = summary[summary.workers == 1].set_index("task")["avg_seconds"]
summary["speedup"] = summary.apply(lambda r: t1[r.task] / r.avg_seconds, axis=1)
summary["efficiency"] = summary.speedup / summary.workers
summary = summary.round(3)
summary.to_csv(f"{PERF}/performance_summary.csv", index=False)
df.to_csv(f"{PERF}/performance_runs.csv", index=False)
display(summary)


# COMMAND ----------

import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for task, g in summary.groupby("task"):
    ax[0].errorbar(g.workers, g.avg_seconds, yerr=g["std"].fillna(0), marker="o", capsize=4, label=task)
    ax[1].plot(g.workers, g.speedup, marker="o", label=task)
    ax[2].plot(g.workers, g.efficiency, marker="o", label=task)
ax[1].plot(WORKERS_LIST, WORKERS_LIST, "k--", lw=1, label="ideal")
ax[2].axhline(1.0, color="k", ls="--", lw=1, label="ideal")
for a, t, y in zip(ax, ["Average execution time", "Speedup  T1/Tn", "Efficiency  S/n"],
                   ["seconds", "speedup", "efficiency"]):
    a.set_title(t); a.set_xlabel("workers"); a.set_ylabel(y); a.set_xticks(WORKERS_LIST); a.grid(alpha=.3); a.legend()
plt.tight_layout()
plt.savefig("/tmp/performance.png", dpi=150)
shutil.copy("/tmp/performance.png", f"{PERF}/performance.png")
plt.show()
