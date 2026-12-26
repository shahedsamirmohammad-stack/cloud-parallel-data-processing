"""Data layer of the web app: every read and write that goes to Databricks is in this file.

Live mode   - the Databricks host, token and job id are in Streamlit secrets and the token works. It uses
              the Files API (cloud storage in the Unity Catalog Volume) and the Jobs API.
Saved mode  - the secrets are missing, the token is rejected (for example expired) or Databricks
              cannot be reached. The app then
              shows the results we saved for the report (folder demo_data/), and it cannot
              upload files or start jobs. The page says so in a banner.

Reads are cached for a short time (st.cache_data), so switching pages does not call
Databricks again and again. The Refresh button clears the cache.
"""
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

VOLUME = "/Volumes/workspace/default/cloud_project"
DEMO = Path(__file__).parent / "demo_data"


class DatabricksError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _secrets():
    try:
        return (st.secrets["DATABRICKS_HOST"].rstrip("/"), st.secrets["DATABRICKS_TOKEN"],
                int(st.secrets["DATABRICKS_JOB_ID"]))
    except Exception:
        return None


CFG = _secrets()


def _api(method, path, **kw):
    host, token, _ = CFG
    headers = {"Authorization": f"Bearer {token}", **kw.pop("headers", {})}
    try:
        r = requests.request(method, f"{host}{path}", headers=headers, timeout=60, **kw)
    except requests.RequestException as e:
        raise DatabricksError(None, f"Databricks could not be reached ({type(e).__name__}).")
    if r.status_code in (401, 403):
        connection.clear()  # the token stopped working: check again on the next page load
    if r.status_code >= 400:
        raise DatabricksError(r.status_code, f"Databricks answered {r.status_code} for {path}.")
    return r


@st.cache_data(ttl=60, show_spinner=False)
def connection():
    """'ok', 'no_secrets', 'denied' (token expired or rejected) or 'unreachable'. Checked once a minute."""
    if CFG is None:
        return "no_secrets"
    try:
        _api("GET", "/api/2.1/jobs/get", params={"job_id": CFG[2]})
        return "ok"
    except DatabricksError as e:
        return "denied" if e.status in (401, 403) else "unreachable"


def live():
    return connection() == "ok"


# ------------------------------------------------------------------ cloud storage (Files API)
@st.cache_data(ttl=30, show_spinner=False)
def list_dir(folder):
    """Entries of a Volume folder: [{name, is_directory, file_size, last_modified}]."""
    if not live():
        return json.loads((DEMO / "listing.json").read_text()).get(folder, [])
    try:
        return _api("GET", f"/api/2.0/fs/directories{VOLUME}/{folder}").json().get("contents", [])
    except DatabricksError as e:
        if e.status == 404:  # folder not created yet
            return []
        raise


@st.cache_data(ttl=30, show_spinner=False)
def read_file(path):
    """Bytes of a file in the Volume (path relative to the Volume), or None."""
    if not live():
        f = DEMO / path
        return f.read_bytes() if f.exists() else None
    try:
        return _api("GET", f"/api/2.0/fs/files{VOLUME}/{path}").content
    except DatabricksError as e:
        if e.status == 404:  # file not written yet
            return None
        raise


def read_csv(path):
    raw = read_file(path)
    return pd.read_csv(io.BytesIO(raw)) if raw else None


def read_json(path):
    raw = read_file(path)
    return json.loads(raw) if raw else None


def first_csv_in(folder):
    """Spark writes a table as a folder with one part-*.csv file inside; return that table."""
    for f in list_dir(folder):
        if f["name"].endswith(".csv"):
            return read_csv(f"{folder}/{f['name']}")
    return None


def upload(name, data: bytes):
    """Store an uploaded file under uploads/ and return its path in the Volume."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in name)
    dest = f"uploads/{stamp}_{safe}"
    _api("PUT", f"/api/2.0/fs/files{VOLUME}/{dest}", params={"overwrite": "true"}, data=data,
         headers={"Content-Type": "application/octet-stream"})
    list_dir.clear()
    return dest


# ------------------------------------------------------------------ jobs (Jobs API)
def start_job(task, input_path, workers, prep=None):
    """Start the cloud_project_runner job (notebook 05) and return the run id.
    prep: preparation steps for an uploaded file; sent only when some are chosen."""
    params = {"task": task, "input_path": input_path, "workers": str(workers)}
    if prep:
        params["prep"] = ",".join(prep)
    r = _api("POST", "/api/2.1/jobs/run-now", json={"job_id": CFG[2], "notebook_params": params})
    job_runs.clear()
    return r.json()["run_id"]


@st.cache_data(ttl=10, show_spinner=False)
def job_runs(limit=25):
    """Latest runs of the job, one dict per run, newest first."""
    if not live():
        return json.loads((DEMO / "job_runs.json").read_text())
    runs = _api("GET", "/api/2.1/jobs/runs/list",
                params={"job_id": CFG[2], "limit": limit}).json().get("runs", [])
    out = []
    for r in runs:
        state = r.get("state", {})
        params = (r.get("overriding_parameters") or {}).get("notebook_params") or {}
        start, end = r.get("start_time"), r.get("end_time")
        out.append({"run_id": r["run_id"], "task": params.get("task", ""),
                    "workers": params.get("workers", ""), "prep": params.get("prep", ""),
                    "state": state.get("result_state") or state.get("life_cycle_state", ""),
                    "start_ms": start, "seconds": (end - start) / 1000 if start and end else None,
                    "message": (state.get("state_message") or "")[:160]})
    return out


def history():
    """Run history written by the job itself (history/runs.jsonl, one JSON document per line)."""
    raw = read_file("history/runs.jsonl")
    if not raw:
        return pd.DataFrame()
    return pd.DataFrame([json.loads(line) for line in raw.decode().splitlines() if line.strip()])


def refresh():
    st.cache_data.clear()
