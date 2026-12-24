# Databricks notebook source
# MAGIC %md
# MAGIC # 06 - Scaling diagnostics: how many CPU cores can the workers really use?
# MAGIC
# MAGIC Notebook 04 showed that the `agg` and `kmeans` tasks stop getting faster after 2 workers.
# MAGIC This notebook checks why, in two steps:
# MAGIC
# MAGIC 1. Read the CPU limit that the container gives this machine (Linux cgroup quota), next to the
# MAGIC    number of cores the operating system reports.
# MAGIC 2. Time a pure CPU job with no data reading and almost no shuffle on 1, 2, 4 and 8 workers
# MAGIC    (3 runs each after one warm-up). The job and its 32 partitions are the same for every
# MAGIC    worker count, so any lack of speedup here comes from the hardware, not from Spark's data path.
# MAGIC
# MAGIC Run notebook 04 first, or at least its first three cells, so that the Spark environment exists.

# COMMAND ----------

import os, sys, json, shutil, subprocess
from datetime import datetime, timezone

BASE = "/Volumes/workspace/default/cloud_project"
PERF = f"{BASE}/results/performance"
os.makedirs(PERF, exist_ok=True)

def find_src():
    here = os.getcwd()
    for d in [os.path.join(os.path.dirname(here), "src"), os.path.join(here, "src"), f"{BASE}/code"]:
        if os.path.exists(os.path.join(d, "standalone_cluster.py")):
            return d
    raise FileNotFoundError("standalone_cluster.py not found - run notebook 01 first")

CODE = "/tmp/cp_code"
os.makedirs(CODE, exist_ok=True)
SRC = find_src()
for f in ("spark_tasks.py", "standalone_cluster.py"):
    shutil.copy(os.path.join(SRC, f), CODE)
sys.path.insert(0, CODE)
import importlib, standalone_cluster as cluster
importlib.reload(cluster)
cluster.ensure_env()

# COMMAND ----------

def read(p):
    return open(p).read().strip() if os.path.exists(p) else None

cpu = {"os_cpu_count": os.cpu_count(),
       "affinity_cores": len(os.sched_getaffinity(0)),
       "nproc": subprocess.run(["nproc"], capture_output=True, text=True).stdout.strip(),
       "cgroup_v2_cpu_max": read("/sys/fs/cgroup/cpu.max"),
       "cgroup_v1_quota_us": read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
       "cgroup_v1_period_us": read("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
       "cgroup_v2_cpu_stat": read("/sys/fs/cgroup/cpu.stat"),
       "mem_total_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)}
q = cpu["cgroup_v2_cpu_max"]
if q and q.split()[0] != "max":
    cpu["cores_allowed_by_quota"] = round(int(q.split()[0]) / int(q.split()[1]), 2)
elif cpu["cgroup_v1_quota_us"] and int(cpu["cgroup_v1_quota_us"]) > 0:
    cpu["cores_allowed_by_quota"] = round(int(cpu["cgroup_v1_quota_us"]) / int(cpu["cgroup_v1_period_us"]), 2)
else:
    cpu["cores_allowed_by_quota"] = "no quota found"
for k, v in cpu.items():
    print(f"{k:24s} {v}")
with open(f"{PERF}/machine_cpu.json", "w") as f:
    json.dump(cpu, f, indent=2)

# COMMAND ----------

CPU_JOB = '''
import time, json
from pyspark.sql import SparkSession, functions as F
spark = SparkSession.builder.appName("cpu_scaling_check").getOrCreate()
t = time.time()
spark.range(0, 1200000000, 1, 32).select(F.sum(F.sqrt(F.col("id")) * F.sin(F.col("id")))).collect()
seconds = round(time.time() - t, 2)
try:
    executors = int(spark.sparkContext._jsc.sc().getExecutorMemoryStatus().size()) - 1
except Exception:
    executors = None
print("METRICS_JSON=" + json.dumps({"tasks": [{"task": "cpu", "seconds": seconds,
                                                "status": "completed", "executors": executors}]}), flush=True)
'''
with open(f"{CODE}/cpu_job.py", "w") as f:
    f.write(CPU_JOB)

cpu_file = f"{PERF}/cpu_runs.jsonl"
if os.path.exists(cpu_file):
    os.remove(cpu_file)

def append_jsonl(path, rec):
    old = open(path).read() if os.path.exists(path) else ""
    with open(path, "w") as f:
        f.write(old + json.dumps(rec) + "\n")

rows = []
for n in [1, 2, 4, 8]:
    cluster.stop_cluster()
    cluster.start_cluster(n, worker_memory="1200m")
    for i in range(0, 4):                     # run 0 is the warm-up
        r = cluster.submit(f"{CODE}/cpu_job.py", [], n_executors=n, executor_memory="1g",
                           driver_memory="2g", timeout=1800)
        t = r["metrics"]["tasks"][0] if r["metrics"] else {}
        rec = {"task": "cpu", "workers": n, "run": i, "task_seconds": t.get("seconds"),
               "wall_seconds": r["wall_seconds"], "executors_seen": t.get("executors"),
               "status": t.get("status", "failed"), "time_utc": datetime.now(timezone.utc).isoformat()}
        append_jsonl(cpu_file, rec)
        print(rec, flush=True)
        if rec["status"] != "completed":
            print(r["stderr_tail"][-2000:])
        rows.append(rec)
cluster.stop_cluster()

# COMMAND ----------

import pandas as pd
d = pd.DataFrame(rows)
d = d[(d.run > 0) & (d.status == "completed")]
s = d.groupby("workers")["task_seconds"].agg(["mean", "std"]).reset_index().rename(columns={"mean": "avg_seconds"})
s["speedup"] = s.avg_seconds.iloc[0] / s.avg_seconds
s["efficiency"] = s.speedup / s.workers
s = s.round(3)
s.to_csv(f"{PERF}/cpu_scaling_summary.csv", index=False)
display(s)
