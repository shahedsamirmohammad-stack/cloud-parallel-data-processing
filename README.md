# Cloud-Based Parallel Data Processing Service

Course project for **SICT 4313 Cloud and Distributed Systems** (Islamic University of Gaza).

A cloud service that stores datasets in cloud storage and processes them in parallel with
**Apache Spark** on **Databricks Free Edition**, with a public web interface built in **Streamlit**.

## What it does

| Part | Where |
|---|---|
| Web interface: upload, run a job, monitor, results (with downloads), performance | `app/streamlit_app.py` (pages), `app/data.py` (Files API and Jobs API), `app/style.css` |
| Data ingestion: NYC Yellow Taxi trips, full year 2023 (38.3M rows) | `notebooks/01_setup_and_ingest.py` |
| Data measures (8) and preparation operations (5) | `notebooks/02_profile_and_prepare.py` |
| Spark tasks: regression (supervised), K-Means (unsupervised), FP-Growth, time aggregation, correlation | `src/spark_tasks.py`, `notebooks/03_run_spark_tasks.py` |
| Spark standalone cluster with 1, 2, 4 or 8 workers | `src/standalone_cluster.py` |
| Performance evaluation (3 runs per worker count, speedup, efficiency) | `notebooks/04_performance_evaluation.py` |
| Pure-CPU scaling check that explains the performance results | `notebooks/06_scaling_diagnostics.py` |
| Job runner started by the web interface (Databricks Jobs API) | `notebooks/05_job_runner.py` |
| Measures and chosen preparation steps for an uploaded file (trim text, fill missing, drop missing, remove duplicates, remove outliers) | `src/prepare_upload.py`, called by notebook `05` |

## Architecture

```
Browser ──> Streamlit Community Cloud (app/streamlit_app.py + app/data.py)
              │  Files API: upload / read results / read history
              │  Jobs API:  run-now, runs/list (status, start, end)
              ▼
        Databricks Free Edition (serverless)
              ├── Unity Catalog Volume /Volumes/workspace/default/cloud_project
              │     raw/ uploads/ bronze/ silver/ results/ history/ code/
              └── Job "cloud_project_runner" -> notebook 05
                    └── Spark standalone: 1 master + N workers (1 core each) -> spark_tasks.py
```

## Run it

1. Import the `notebooks/` and `src/` folders into a Databricks workspace.
2. Run notebooks `01`, `02`, then `03` (Spark tasks), `04` (performance) and `06` (CPU check).
3. Create a job that runs notebook `05` with parameters `task`, `input_path`, `workers`, `run_label` and `prep` (empty = measures only).
4. Deploy `app/streamlit_app.py` on Streamlit Community Cloud (the theme is in `.streamlit/config.toml`
   at the repository root) and set these secrets:
   `DATABRICKS_HOST`, `DATABRICKS_TOKEN`, `DATABRICKS_JOB_ID`.
   Without working secrets (for example after the token expires) the app shows the saved results
   in `app/demo_data/` under a banner, and uploading and starting jobs are switched off.

## Results

The benchmark tables are in `results/` and the charts are in `figures/`.

![Performance](figures/fig3_performance.png)

## Data

NYC Taxi and Limousine Commission (TLC) Trip Record Data, Yellow Taxi, January to December 2023.
