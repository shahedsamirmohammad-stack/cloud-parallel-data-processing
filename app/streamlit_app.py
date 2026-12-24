"""Cloud-Based Parallel Data Processing Service - web interface.

Runs on Streamlit Community Cloud. It talks to Databricks (Free Edition) through its REST APIs:
  * Files API  - upload CSV / JSON / Parquet files into the Unity Catalog Volume (cloud storage)
  * Jobs API   - start the "cloud_project_runner" job (notebook 05) and read its status
  * Files API  - read the run history (history/runs.jsonl) and the saved results

The Databricks address, token and job id are read from Streamlit secrets:
  DATABRICKS_HOST, DATABRICKS_TOKEN, DATABRICKS_JOB_ID
"""
import io
import json
import time
from datetime import datetime, timezone

import pandas as pd
import requests
import streamlit as st

VOLUME = "/Volumes/workspace/default/cloud_project"
MAX_MB = 200
ALLOWED = ("csv", "json", "jsonl", "parquet")
SPARK_TASKS = ["agg", "kmeans", "regression", "fpgrowth", "features", "all"]

st.set_page_config(page_title="Cloud Parallel Data Processing", page_icon="☁️", layout="wide")


# ---------------------------------------------------------------- Databricks client
def _cfg():
    try:
        host = st.secrets["DATABRICKS_HOST"].rstrip("/")
        token = st.secrets["DATABRICKS_TOKEN"]
        job_id = int(st.secrets["DATABRICKS_JOB_ID"])
    except Exception:
        st.error("The app is not configured yet (Databricks secrets are missing).")
        st.stop()
    return host, {"Authorization": f"Bearer {token}"}, job_id


HOST, HEADERS, JOB_ID = _cfg()


def api(method, path, **kw):
    headers = kw.pop("headers", HEADERS)
    r = requests.request(method, f"{HOST}{path}", headers=headers, timeout=60, **kw)
    if r.status_code >= 400:
        raise RuntimeError(f"{method} {path} -> {r.status_code}: {r.text[:300]}")
    return r


def files_put(volume_path, data: bytes):
    api("PUT", f"/api/2.0/fs/files{volume_path}", params={"overwrite": "true"},
        data=data, headers={**HEADERS, "Content-Type": "application/octet-stream"})


def files_get(volume_path):
    try:
        return api("GET", f"/api/2.0/fs/files{volume_path}").content
    except RuntimeError:
        return None


def files_list(volume_dir):
    try:
        r = api("GET", f"/api/2.0/fs/directories{volume_dir}").json()
        return r.get("contents", [])
    except RuntimeError:
        return []


def run_job(params):
    return api("POST", "/api/2.1/jobs/run-now",
               json={"job_id": JOB_ID, "notebook_params": params}).json()["run_id"]


def job_runs(limit=25):
    r = api("GET", "/api/2.1/jobs/runs/list",
            params={"job_id": JOB_ID, "limit": limit, "expand_tasks": "false"}).json()
    return r.get("runs", [])


def ms_to_str(ms):
    if not ms:
        return ""
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def run_row(r):
    state = r.get("state", {})
    params = (r.get("overriding_parameters") or {}).get("notebook_params") or {}
    dur = (r["end_time"] - r["start_time"]) / 1000 if r.get("end_time") and r.get("start_time") else None
    return {
        "run_id": r["run_id"],
        "task": params.get("task", ""),
        "workers": params.get("workers", ""),
        "status": state.get("result_state") or state.get("life_cycle_state"),
        "start": ms_to_str(r.get("start_time")),
        "end": ms_to_str(r.get("end_time")),
        "duration_s": round(dur, 1) if dur else None,
        "message": (state.get("state_message") or "")[:120],
    }


# ---------------------------------------------------------------- UI
st.title("☁️ Cloud-Based Parallel Data Processing Service")
st.caption("Apache Spark on Databricks · NYC Yellow Taxi trips 2023 (38.3M rows) · SICT 4313 Cloud and Distributed Systems")

tab_upload, tab_jobs, tab_history, tab_results, tab_perf = st.tabs(
    ["1. Upload data", "2. Run a Spark job", "3. Jobs and history", "4. Results", "5. Performance"])

# 1 --- upload
with tab_upload:
    st.subheader("Upload a dataset to cloud storage")
    st.write(f"Accepted formats: CSV, JSON, Parquet (up to {MAX_MB} MB). "
             "The file is stored in the Databricks Unity Catalog Volume.")
    up = st.file_uploader("Choose a file", type=list(ALLOWED))
    if up is not None:
        size_mb = up.size / 1e6
        if size_mb > MAX_MB:
            st.error(f"The file is {size_mb:.0f} MB; the limit is {MAX_MB} MB.")
        elif st.button("Upload to cloud storage", type="primary"):
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in up.name)
            dest = f"{VOLUME}/uploads/{stamp}_{safe}"
            with st.spinner("Uploading..."):
                files_put(dest, up.getvalue())
            st.success(f"Stored at `{dest}`")
            st.session_state["last_upload"] = dest
    st.divider()
    st.write("Files in cloud storage (`uploads/`):")
    rows = [{"file": f["name"], "size_MB": round(f.get("file_size", 0) / 1e6, 2),
             "modified": ms_to_str(f.get("last_modified"))}
            for f in files_list(f"{VOLUME}/uploads") if not f.get("is_directory")]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# 2 --- run
with tab_jobs:
    st.subheader("Start a Spark job")
    kind = st.radio("Job type", ["Data measures for an uploaded file", "Spark analysis on the taxi data"])
    if kind.startswith("Data measures"):
        uploads = [f"{VOLUME}/uploads/{f['name']}" for f in files_list(f"{VOLUME}/uploads")
                   if not f.get("is_directory")]
        default = uploads.index(st.session_state["last_upload"]) if st.session_state.get("last_upload") in uploads else 0
        path = st.selectbox("File", uploads, index=default if uploads else None)
        params = {"task": "profile", "input_path": path or "", "workers": "1"}
    else:
        task = st.selectbox("Task", SPARK_TASKS, index=0,
                            help="agg = time aggregation, kmeans = clustering, regression = fare prediction, "
                                 "fpgrowth = association rules, features = correlation, all = every task")
        workers = st.select_slider("Number of Spark workers", options=[1, 2, 4, 8], value=4)
        params = {"task": task, "input_path": "", "workers": str(workers)}
    if st.button("Run on Databricks", type="primary", disabled=kind.startswith("Data") and not params["input_path"]):
        rid = run_job(params)
        st.success(f"Job started: run {rid}. Follow it in **Jobs and history**.")

# 3 --- jobs/history
with tab_history:
    st.subheader("Job monitoring")
    if st.button("Refresh"):
        st.rerun()
    runs = job_runs()
    if runs:
        df = pd.DataFrame([run_row(r) for r in runs])
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No job runs yet.")
    st.subheader("Execution history (history/runs.jsonl)")
    raw = files_get(f"{VOLUME}/history/runs.jsonl")
    if raw:
        recs = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
        hist = pd.DataFrame(recs)
        keep = [c for c in ["run_id", "task", "tasks", "workers", "status", "started_utc",
                            "finished_utc", "wall_seconds", "error"] if c in hist.columns]
        st.dataframe(hist[keep].iloc[::-1], use_container_width=True, hide_index=True)
    else:
        st.info("No history file yet.")

# 4 --- results
with tab_results:
    st.subheader("Saved results")
    st.write("Data measures of the full 2023 taxi dataset (before and after preparation):")
    m = files_get(f"{VOLUME}/results/profiling/measures_summary.json")
    if m:
        st.json(json.loads(m), expanded=False)
    runs_dirs = sorted([f["name"] for f in files_list(f"{VOLUME}/results") if f.get("is_directory")],
                       reverse=True)
    sel = st.selectbox("Result folder", runs_dirs)
    if sel:
        for f in files_list(f"{VOLUME}/results/{sel}"):
            name = f["name"]
            if f.get("is_directory"):
                csvs = [g for g in files_list(f"{VOLUME}/results/{sel}/{name}") if g["name"].endswith(".csv")]
                if csvs:
                    st.markdown(f"**{name}**")
                    data = files_get(f"{VOLUME}/results/{sel}/{name}/{csvs[0]['name']}")
                    st.dataframe(pd.read_csv(io.BytesIO(data)).head(200), use_container_width=True)
            elif name.endswith(".json"):
                st.markdown(f"**{name}**")
                st.json(json.loads(files_get(f"{VOLUME}/results/{sel}/{name}")), expanded=False)
            elif name.endswith(".csv"):
                st.markdown(f"**{name}**")
                st.dataframe(pd.read_csv(io.BytesIO(files_get(f"{VOLUME}/results/{sel}/{name}"))).head(200),
                             use_container_width=True)

# 5 --- performance
with tab_perf:
    st.subheader("Performance evaluation: 1, 2, 4 and 8 workers (3 runs each)")
    p = files_get(f"{VOLUME}/results/performance/performance_summary.csv")
    if p:
        perf = pd.read_csv(io.BytesIO(p))
        st.dataframe(perf, use_container_width=True, hide_index=True)
        for task in perf["task"].unique():
            sub = perf[perf["task"] == task].set_index("workers")
            c1, c2, c3 = st.columns(3)
            c1.markdown(f"**{task}: average time (s)**"); c1.line_chart(sub["avg_seconds"])
            c2.markdown(f"**{task}: speedup**"); c2.line_chart(sub["speedup"])
            c3.markdown(f"**{task}: efficiency**"); c3.line_chart(sub["efficiency"])
    else:
        st.info("The performance results are not ready yet.")
