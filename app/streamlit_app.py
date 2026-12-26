"""Cloud-Based Parallel Data Processing Service - web interface (version 2).

Five pages that follow the order of the work: Upload -> Run -> Monitor -> Results -> Performance.
All Databricks calls are in data.py. Only the page that is open is loaded, and reads are cached.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import data

st.set_page_config(page_title="Parallel Data Processing · SICT 4313", layout="wide")
st.markdown(f"<style>{(Path(__file__).parent / 'style.css').read_text()}</style>", unsafe_allow_html=True)

GITHUB = "https://github.com/shahedsamirmohammad-stack/cloud-parallel-data-processing"
MAX_MB = 200
TASKS = {  # code used by the Spark program -> what the user reads
    "agg": ("Time aggregation", "Trips, revenue and fares by hour, day, month and pickup zone."),
    "features": ("Correlation", "How distance, time, fare and tip move together."),
    "regression": ("Fare prediction (supervised)", "Linear Regression and Random Forest predict the fare."),
    "kmeans": ("Trip clusters (unsupervised)", "K-Means groups similar trips; k is chosen by silhouette."),
    "fpgrowth": ("Association rules", "FP-Growth finds trip features that often appear together."),
    "all": ("All five tasks", "Runs every task above, one after the other."),
}
TASK_NAMES = {**{k: v[0] for k, v in TASKS.items()}, "profile": "Data measures"}
SERIES = {"agg": "#1F5FA6", "kmeans": "#C2410C"}  # checked for colour-blind separation
PAGES = ["Upload", "Run a job", "Monitor", "Results", "Performance"]
PREP_OPS = {  # same codes and order as src/prepare_upload.py, which runs them on Databricks
    "trim_text": ("Trim text", "Spaces around text are removed; empty text counts as missing."),
    "fill_missing": ("Fill missing values", "Number columns get their median, text columns get \"unknown\"."),
    "drop_missing": ("Drop rows with missing values", "Rows that still have an empty cell are removed."),
    "remove_duplicates": ("Remove duplicate rows", "Rows that are exact copies of another row are removed."),
    "remove_outliers": ("Remove outliers", "Rows with a number far outside the usual range (IQR rule) are removed."),
}


# ------------------------------------------------------------------ small helpers
def html(s):
    st.markdown(s, unsafe_allow_html=True)


def badge(state):
    s = (state or "").upper()
    kind = "ok" if s in ("SUCCESS", "COMPLETED") else "bad" if s in ("FAILED", "INTERNAL_ERROR", "CANCELED", "TIMEDOUT") else "run"
    word = {"SUCCESS": "Succeeded", "COMPLETED": "Succeeded", "FAILED": "Failed", "RUNNING": "Running",
            "PENDING": "Waiting", "QUEUED": "Waiting", "TERMINATING": "Finishing"}.get(s, s.title() or "Unknown")
    return f'<span class="badge {kind}">{word}</span>'


def when(ms_or_iso):
    if not ms_or_iso:
        return "—"
    t = (datetime.fromtimestamp(ms_or_iso / 1000, tz=timezone.utc) if isinstance(ms_or_iso, (int, float))
         else datetime.fromisoformat(str(ms_or_iso)))
    return t.strftime("%d %b %Y, %H:%M UTC")


def duration(sec):
    if sec is None or pd.isna(sec):
        return "—"
    sec = float(sec)
    return f"{sec:.0f} s" if sec < 90 else f"{sec / 60:.1f} min"


def nice(name):
    """Folder and file names from the Volume, written for people."""
    labels = {"agg": "Time aggregation", "features": "Correlation", "regression": "Fare prediction",
              "kmeans": "Trip clusters", "fpgrowth": "Association rules", "_metrics": "Task times and main results",
              "cluster_profile": "Profile of each cluster", "k_search": "Silhouette for each k",
              "association_rules": "Strongest rules", "frequent_itemsets": "Frequent item sets",
              "correlation_matrix": "Correlation matrix", "sample_predictions": "Sample predictions",
              "hourly": "By hour", "daily": "By day", "monthly": "By month", "dow_hour": "By weekday and hour",
              "pickup_zones": "By pickup zone", "profiling": "Data measures", "performance": "Performance test"}
    if name in labels:
        return labels[name]
    if name.startswith("run_") and len(name) >= 19:
        try:
            return "Full run · " + datetime.strptime(name[4:19], "%Y%m%d_%H%M%S").strftime("%d %b %Y, %H:%M")
        except ValueError:
            pass
    return name.replace("_", " ").capitalize()


# ------------------------------------------------------------------ header
html("""<div class="app-head">
  <div class="eyebrow">SICT 4313 · Cloud and Distributed Systems</div>
  <h1>Parallel data processing on Databricks</h1>
  <p>Upload a dataset to cloud storage, process it with Apache Spark, and follow every run.
  Tested on all New York yellow-taxi trips of 2023.</p></div>""")
LIVE = data.live()
BANNER = {
    "no_secrets": "Not connected to Databricks right now.",
    "denied": "Databricks refused the app's access key (it may have expired).",
    "unreachable": "Databricks could not be reached just now.",
}.get(data.connection())
if BANNER:
    html(f'<div class="banner">{BANNER} The pages show the results we saved for the report, '
         'and uploading or starting jobs is switched off.</div>')


def job_name(task, prep):
    name = TASK_NAMES.get(task, task or "—")
    return f"{name} + preparation" if prep else name


def show_measures(prof, key):
    """Cards and tables for one profile.json (data measures of a file)."""
    html('<div class="kpis">' + "".join(
        f'<div class="kpi"><div class="v">{v:,}</div><div class="l">{l}</div></div>' for v, l in
        [(prof.get("rows", 0), "rows"), (prof.get("columns", 0), "columns"),
         (sum((prof.get("missing") or {}).values()), "missing cells"),
         (prof.get("duplicate_rows", 0), "duplicate rows")]) + "</div>")
    cols = pd.DataFrame({"Missing values": prof.get("missing", {}),
                         "Distinct values (approx.)": prof.get("distinct_approx", {})})
    st.dataframe(cols.rename_axis("Column").reset_index(), hide_index=True, width="stretch")
    if prof.get("numeric_summary"):
        st.dataframe(pd.DataFrame(prof["numeric_summary"]), hide_index=True, width="stretch")
    st.download_button("Download the measures (JSON)", json.dumps(prof, indent=2), file_name=f"{key}.json",
                       mime="application/json", key=f"dl_{key}")


def step_note(s):
    if s.get("cells_filled") is not None:
        return f"{s['cells_filled']:,} empty cells filled"
    if s.get("bounds") is not None:
        return f"checked {len(s['bounds'])} number column(s)" if s["bounds"] else "no number column with spread"
    if s.get("text_columns") is not None:
        return f"{s['text_columns']} text column(s)"
    return ""


def show_error(e):
    st.error(f"{e} Nothing was changed. Press Refresh on the Monitor page or try again in a minute.")


try:
    perf = data.read_csv("results/performance/performance_summary.csv")
except data.DatabricksError as e:
    perf = None
    show_error(e)
best = perf.loc[perf.speedup.idxmax()] if perf is not None and len(perf) else None
html(f"""<div class="kpis">
  <div class="kpi"><div class="v">38.3 M</div><div class="l">taxi trips in 2023</div></div>
  <div class="kpi"><div class="v">37.0 M</div><div class="l">trips after cleaning</div></div>
  <div class="kpi"><div class="v">5</div><div class="l">Spark tasks, incl. ML</div></div>
  <div class="kpi warn"><div class="v">{f"{best.speedup:.2f}×" if best is not None else "—"}</div>
  <div class="l">best speedup ({int(best.workers) if best is not None else "—"} workers)</div></div></div>""")

page = st.segmented_control("Page", PAGES, default=PAGES[0], key="page", label_visibility="collapsed") or PAGES[0]

try:  # any Databricks error is shown as a message instead of breaking the page


    # ------------------------------------------------------------------ 1 upload
    if page == "Upload":
        st.subheader("Upload a dataset")
        html(f'<p class="lead">CSV, JSON or Parquet, up to {MAX_MB} MB. The file is stored in the '
             'Databricks Unity Catalog Volume, in the folder <span class="mono">uploads/</span>.</p>')
        left, right = st.columns([5, 6], gap="large")
        with left:
            up = st.file_uploader("Choose a file", type=["csv", "json", "jsonl", "parquet"])
            if up is not None:
                if up.size > MAX_MB * 1e6:
                    st.error(f"This file is {up.size / 1e6:.0f} MB. The limit is {MAX_MB} MB.")
                elif st.button("Upload to cloud storage", type="primary", disabled=not LIVE):
                    with st.spinner("Uploading"):
                        dest = data.upload(up.name, up.getvalue())
                    st.session_state["last_upload"] = dest
                    st.success("Uploaded. You can now run data measures on it in **Run a job**.")
        with right:
            files = [f for f in data.list_dir("uploads") if not f.get("is_directory")]
            st.markdown(f"**In cloud storage** · {len(files)} file{'s' if len(files) != 1 else ''}")
            if files:
                st.dataframe(pd.DataFrame([{"File": f["name"], "Size (MB)": f.get("file_size", 0) / 1e6,
                                            "Uploaded": when(f.get("last_modified"))} for f in files]),
                             hide_index=True, width="stretch",
                             column_config={"Size (MB)": st.column_config.NumberColumn(format="%.2f")})
            else:
                st.caption("No files yet.")

    # ------------------------------------------------------------------ 2 run
    elif page == "Run a job":
        st.subheader("Run a job on Databricks")
        html('<p class="lead">The job <span class="mono">cloud_project_runner</span> starts a Spark cluster '
             'with the number of workers you choose and saves the results and a history record in the cloud.</p>')
        kind = st.radio("What do you want to run?", ["Data measures of an uploaded file", "Spark analysis of the taxi data"],
                        horizontal=True)
        if kind.startswith("Data"):
            uploads = [f"uploads/{f['name']}" for f in data.list_dir("uploads") if not f.get("is_directory")]
            last = st.session_state.get("last_upload")
            path = st.selectbox("File", uploads, index=uploads.index(last) if last in uploads else 0,
                                format_func=lambda p: p.split("/", 1)[1], placeholder="Upload a file first")
            prep = st.multiselect("Preparation steps (optional)", list(PREP_OPS), format_func=lambda k: PREP_OPS[k][0],
                                  placeholder="None: measure the file only")
            for k in [k for k in PREP_OPS if k in prep]:
                st.caption(f"**{PREP_OPS[k][0]}:** {PREP_OPS[k][1]}")
            task, workers, input_path = "profile", 1, f"{data.VOLUME}/{path}" if path else ""
            summary = "Rows, columns, missing values, duplicates, distinct values and statistics of every number column."
            if prep:
                summary += (" Then the chosen steps run in the order shown, the prepared file is saved as "
                            "<span class='mono'>prepared.csv</span>, and it is measured again.")
        else:
            c1, c2 = st.columns([3, 2], gap="large")
            task = c1.selectbox("Task", list(TASKS), format_func=lambda k: TASKS[k][0])
            c1.caption(TASKS[task][1])
            workers = c2.segmented_control("Spark workers", [1, 2, 4, 8], default=2) or 2
            timed = perf[perf.task == task] if perf is not None else None
            if timed is not None and len(timed):
                fastest = int(timed.loc[timed.avg_seconds.idxmin(), "workers"])
                c2.caption(f"In our timing test this task was fastest with {fastest} worker{'s' if fastest > 1 else ''}.")
            prep, input_path, summary = [], "", f"{TASKS[task][0]} on 37 million trips with {workers} worker{'s' if workers > 1 else ''}."
        html(f'<div class="note">{summary}</div>')
        if st.button("Start the job", type="primary", disabled=(not LIVE) or (task == "profile" and not input_path)):
            rid = data.start_job(task, input_path, workers, [k for k in PREP_OPS if k in prep])
            st.success(f"Started. Run {rid} now appears in **Monitor**.")

    # ------------------------------------------------------------------ 3 monitor
    elif page == "Monitor":
        top = st.columns([6, 1])
        top[0].subheader("Monitor jobs")
        if top[1].button("Refresh", width="stretch"):
            data.refresh()
            st.rerun()
        html('<p class="lead">Live state from the Databricks Jobs API. A run is waiting, running, '
             'succeeded or failed; failed runs show the error.</p>')
        runs = data.job_runs()
        if runs:
            rows = "".join(
                f"<tr><td>{badge(r['state'])}</td><td><b>{job_name(r['task'], r.get('prep'))}</b>"
                f"<div class='sub'>{r['workers'] or '—'} worker(s) · run <span class='mono'>{r['run_id']}</span></div>"
                f"{'<div class=sub>' + r['message'] + '</div>' if r['message'] else ''}</td>"
                f"<td class='hide-sm'>{when(r['start_ms'])}</td><td>{duration(r['seconds'])}</td></tr>"
                for r in runs)
            html(f"<table class='runs'><tr><th>State</th><th>Job</th><th class='hide-sm'>Started</th>"
                 f"<th>Time</th></tr>{rows}</table>")
        else:
            st.info("No job runs yet.")

        st.subheader("Run history")
        html('<p class="lead">Written by the job itself to <span class="mono">history/runs.jsonl</span> in cloud storage, '
             'one JSON record per run, so it survives even when the Jobs API forgets old runs.</p>')
        hist = data.history()
        if len(hist):
            hist = hist.iloc[::-1]
            start = pd.to_datetime(hist.get("started_utc"), utc=True, errors="coerce")
            end = pd.to_datetime(hist.get("finished_utc"), utc=True, errors="coerce")
            view = pd.DataFrame({"Run": hist.get("run_id"),
                                 "Task": [job_name(t, p if isinstance(p, str) else "") for t, p in
                                          zip(hist.get("task", pd.Series(dtype=str)),
                                              hist.get("prep", pd.Series([""] * len(hist), index=hist.index)))],
                                 "Workers": hist.get("workers").astype(str), "Status": hist.get("status"),
                                 "Started (UTC)": start.dt.strftime("%d %b %H:%M"),
                                 "Time": [duration(s) for s in (end - start).dt.total_seconds()],
                                 "Error": hist.get("error")})
            st.dataframe(view, hide_index=True, width="stretch")
        else:
            st.caption("No history yet.")

    # ------------------------------------------------------------------ 4 results
    elif page == "Results":
        st.subheader("Data measures of the 2023 taxi data")
        m = data.read_json("results/profiling/measures_summary.json")
        if m:
            cards = [(f"{m['rows'] / 1e6:.1f} M", "rows before cleaning"), (str(m["columns"]), "columns"),
                     (f"{m['missing_total'] / 1e6:.2f} M", "missing cells"), (f"{m['duplicate_rows']:,}", "duplicate trips"),
                     (f"{m['fare_iqr_outliers'] / 1e6:.2f} M", "fare outliers (IQR)"),
                     (f"{m['rows_after_preparation'] / 1e6:.1f} M", "rows after cleaning"),
                     (f"{100 * m['rows_removed'] / m['rows']:.2f} %", "rows removed"),
                     ("5", "preparation steps")]
            html('<div class="kpis">' + "".join(f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>'
                                                 for v, l in cards) + "</div>")
            with st.expander("All measures as saved (JSON)"):
                st.json(m)

        st.subheader("Results of a run")
        folders = sorted([f["name"] for f in data.list_dir("results") if f.get("is_directory")
                          and f["name"] not in ("profiling", "performance")], reverse=True)
        sel = st.selectbox("Run", folders, format_func=nice)
        if sel:
            listing = data.list_dir(f"results/{sel}")
            parts = [f["name"] for f in listing if f.get("is_directory")]
            names = {f["name"]: f for f in listing}
            prep = data.read_json(f"results/{sel}/prep.json") if "prep.json" in names else None
            if "profile.json" in names:  # data measures of an uploaded file
                if prep:
                    st.markdown("**Before preparation**")
                show_measures(data.read_json(f"results/{sel}/profile.json") or {}, f"{sel}_profile")
            if prep:
                st.markdown("**Data preparation**")
                removed = prep["rows_before"] - prep["rows_after"]
                html('<div class="kpis">' + "".join(
                    f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in
                    [(f"{prep['rows_before']:,}", "rows before"), (f"{prep['rows_after']:,}", "rows after"),
                     (f"{removed:,}", "rows removed"), (str(len(prep["steps"])), "steps")]) + "</div>")
                st.dataframe(pd.DataFrame([{"Step": PREP_OPS.get(s["operation"], (s["operation"],))[0],
                                            "Rows before": s["rows_before"], "Rows after": s["rows_after"],
                                            "Removed": s["rows_removed"], "What changed": step_note(s)}
                                           for s in prep["steps"]]), hide_index=True, width="stretch")
                f = names.get("prepared.csv")
                if f and (f.get("file_size") or 0) <= 50e6:
                    st.download_button("Download the prepared file (CSV)", data.read_file(f"results/{sel}/prepared.csv") or b"",
                                       file_name=f"{sel}_prepared.csv", mime="text/csv", type="primary", key="dl_prepared")
                elif f:
                    st.caption(f"The prepared file is larger than 50 MB, so it is not offered here. It is in cloud storage "
                               f"at <span class='mono'>{prep['prepared_file']}</span>.", unsafe_allow_html=True)
                after = data.read_json(f"results/{sel}/profile_prepared.json")
                if after:
                    st.markdown("**After preparation**")
                    show_measures(after, f"{sel}_profile_prepared")
            metrics_file = next((f["name"] for f in data.list_dir(f"results/{sel}/_metrics")), None)
            if metrics_file:
                raw = data.read_file(f"results/{sel}/_metrics/{metrics_file}") or b""
                recs = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
                st.dataframe(pd.DataFrame([{"Task": TASK_NAMES.get(r["task"], r["task"]), "Status": r["status"],
                                            "Time": duration(r.get("seconds")),
                                            "Main result": ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in (r.get("result") or {}).items())
                                            if isinstance(r.get("result"), dict) else str(r.get("result") or "")}
                                           for r in recs]), hide_index=True, width="stretch")
            for part in [p for p in parts if p != "_metrics"]:
                with st.expander(nice(part), expanded=part == parts[0]):
                    for t in [f["name"] for f in data.list_dir(f"results/{sel}/{part}") if f.get("is_directory")]:
                        df = data.first_csv_in(f"results/{sel}/{part}/{t}")
                        if df is not None:
                            st.markdown(f"**{nice(t)}**")
                            st.dataframe(df.head(200).rename(columns=lambda c: c.replace("_", " ").capitalize()),
                                         hide_index=True, width="stretch")
                            st.download_button("Download CSV", df.to_csv(index=False).encode(),
                                               file_name=f"{sel}_{t}.csv", mime="text/csv", key=f"dl_{part}_{t}")

    # ------------------------------------------------------------------ 5 performance
    elif page == "Performance":
        st.subheader("Speedup with 1, 2, 4 and 8 workers")
        if perf is None:
            st.info("The performance results are not ready yet.")
        else:
            html(f'<div class="note"><b>Best result: {best.speedup:.2f}× faster with {int(best.workers)} workers '
                 f'({TASK_NAMES.get(best.task, best.task)}).</b> With more workers both tasks got slower, because the '
                 'free Databricks machine gives about two cores of real parallel work. Each point is the mean of 3 runs '
                 'after one warm-up run.</div>')
            metric = st.segmented_control("Show", ["Speedup", "Time", "Efficiency"], default="Speedup") or "Speedup"
            col = {"Speedup": "speedup", "Time": "avg_seconds", "Efficiency": "efficiency"}[metric]
            p = perf.assign(Task=perf.task.map(lambda t: TASK_NAMES.get(t, t)))
            base = alt.Chart(p).encode(
                x=alt.X("workers:O", title="Workers", axis=alt.Axis(labelAngle=0)),
                y=alt.Y(f"{col}:Q", title={"speedup": "Speedup (×)", "avg_seconds": "Mean time (s)",
                                            "efficiency": "Efficiency"}[col]),
                color=alt.Color("Task:N", scale=alt.Scale(domain=[TASK_NAMES[t] for t in SERIES],
                                                          range=list(SERIES.values())), legend=alt.Legend(orient="top", title=None)),
                tooltip=["Task", "workers", alt.Tooltip(f"{col}:Q", format=".2f")])
            layers = [base.mark_line(strokeWidth=2), base.mark_point(filled=True, size=70)]
            if col != "avg_seconds":
                ideal = pd.DataFrame({"workers": [1, 2, 4, 8]}).assign(v=lambda d: d.workers if col == "speedup" else 1)
                layers.insert(0, alt.Chart(ideal).mark_line(strokeDash=[4, 4], color="#9AA1AB")
                              .encode(x="workers:O", y="v:Q"))
            st.altair_chart(alt.layer(*layers).properties(height=320), width="stretch")
            if col != "avg_seconds":
                st.caption("Dashed line: ideal scaling.")
            table = p[["Task", "workers", "avg_seconds", "std", "speedup", "efficiency"]].rename(columns={
                "workers": "Workers", "avg_seconds": "Mean time (s)", "std": "Std. dev. (s)",
                "speedup": "Speedup", "efficiency": "Efficiency"})
            st.dataframe(table, hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.2f")
                                        for c in ["Mean time (s)", "Std. dev. (s)", "Speedup", "Efficiency"]})
            cpu = data.read_csv("results/performance/cpu_scaling_summary.csv")
            if cpu is not None and {"workers", "speedup"} <= set(cpu.columns):
                st.markdown("**Pure-CPU check (no data read).** Even without reading data, 2 workers were "
                            f"{cpu.loc[cpu.workers == 2, 'speedup'].iloc[0]:.2f}× faster and more workers added nothing.")
                st.dataframe(cpu.rename(columns=lambda c: c.replace("_", " ").capitalize()), hide_index=True,
                             width="stretch")
except data.DatabricksError as e:
    show_error(e)

html(f'<div class="footer">Spark 4.0 on Databricks Free Edition · data: NYC TLC yellow-taxi trips 2023 · '
     f'<a href="{GITHUB}">source code on GitHub</a></div>')
