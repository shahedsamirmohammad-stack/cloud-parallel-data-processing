"""
Spark analysis tasks for the Cloud-Based Parallel Data Processing Service.

Runs on the project's Spark standalone cluster (spark-submit) and reads the
prepared ("silver") NYC yellow-taxi data written by the preparation notebook.

Tasks
  agg        time aggregation (hourly / daily / monthly / per-zone statistics)
  regression supervised learning: predict fare_amount (Linear Regression + Random Forest)
  kmeans     unsupervised learning: K-Means clustering of trips
  fpgrowth   frequent pattern mining (FP-Growth) on trip "baskets"
  features   feature analysis: Pearson correlation matrix
  all        run all of the above

Every run writes its results under <output>/<task>/ and appends one JSON line
with timings to <output>/_metrics/<run_id>.json, so the web UI and the
performance notebook can read them.
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone

from pyspark.sql import SparkSession, functions as F

FEATURES = ["trip_distance", "trip_minutes", "passenger_count", "pickup_hour",
            "pickup_dow", "avg_speed_mph"]


def log(msg):
    print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {msg}", flush=True)


def write_df(df, path, fmt="parquet"):
    w = df.coalesce(1).write.mode("overwrite")
    if fmt == "csv":
        w.option("header", True).csv(path)
    else:
        w.parquet(path)


# ---------------------------------------------------------------- tasks
def task_agg(spark, df, out, save=True):
    """Time aggregation: the same work is used in the performance test."""
    hourly = (df.groupBy("pickup_hour")
                .agg(F.count("*").alias("trips"),
                     F.round(F.avg("fare_amount"), 2).alias("avg_fare"),
                     F.round(F.avg("trip_distance"), 2).alias("avg_distance"),
                     F.round(F.avg("trip_minutes"), 2).alias("avg_minutes"),
                     F.round(F.avg("tip_pct"), 2).alias("avg_tip_pct"))
                .orderBy("pickup_hour"))
    daily = (df.groupBy(F.to_date("pickup_ts").alias("day"))
               .agg(F.count("*").alias("trips"),
                    F.round(F.sum("total_amount"), 2).alias("revenue"),
                    F.round(F.avg("trip_distance"), 2).alias("avg_distance"))
               .orderBy("day"))
    monthly = (df.groupBy("pickup_month")
                 .agg(F.count("*").alias("trips"),
                      F.round(F.sum("total_amount"), 2).alias("revenue"),
                      F.round(F.avg("fare_amount"), 2).alias("avg_fare"),
                      F.round(F.percentile_approx("trip_minutes", 0.5), 2).alias("median_minutes"))
                 .orderBy("pickup_month"))
    dow_hour = (df.groupBy("pickup_dow", "pickup_hour")
                  .agg(F.count("*").alias("trips"),
                       F.round(F.avg("avg_speed_mph"), 2).alias("avg_speed_mph")))
    zones = (df.groupBy("PULocationID")
               .agg(F.count("*").alias("trips"),
                    F.round(F.avg("fare_amount"), 2).alias("avg_fare"),
                    F.round(F.avg("tip_pct"), 2).alias("avg_tip_pct"))
               .orderBy(F.desc("trips")))
    results = {"hourly": hourly, "daily": daily, "monthly": monthly,
               "dow_hour": dow_hour, "pickup_zones": zones}
    counts = {}
    for name, r in results.items():
        if save:
            write_df(r, f"{out}/agg/{name}", "csv")
            counts[name] = None
        else:
            counts[name] = r.count()  # forces the full computation
    return {"tables": list(results.keys()), "rows": counts}


def _assemble(df, cols):
    from pyspark.ml.feature import VectorAssembler, StandardScaler
    va = VectorAssembler(inputCols=cols, outputCol="raw_features", handleInvalid="skip")
    sc = StandardScaler(inputCol="raw_features", outputCol="features",
                        withMean=True, withStd=True)
    return va, sc


def task_kmeans(spark, df, out, k=5, max_iter=20, choose_k=False, save=True, seed=42,
                fit_rows=3_000_000):
    from pyspark.ml import Pipeline
    from pyspark.ml.clustering import KMeans
    from pyspark.ml.evaluation import ClusteringEvaluator

    cols = ["trip_distance", "trip_minutes", "fare_amount", "pickup_hour", "avg_speed_mph"]
    va, sc = _assemble(df, cols)
    prep = Pipeline(stages=[va, sc]).fit(df)
    full = prep.transform(df).select(*cols, "features")
    n = df.count()
    # Train on a bounded random sample (enough for stable centroids, and it fits in the
    # executors' memory); every trip of the full dataset is then assigned to a cluster.
    frac = min(1.0, fit_rows / max(n, 1))
    data = (full.sample(fraction=frac, seed=seed) if frac < 1.0 else full).cache()
    n_fit = data.count()
    info = {"rows": n, "fit_rows": n_fit}

    if choose_k:  # elbow / silhouette on a sample to justify k
        sample = data.sample(fraction=min(1.0, 500000 / max(n_fit, 1)), seed=seed).cache()
        scores = []
        for kk in range(3, 9):
            m = KMeans(k=kk, maxIter=max_iter, seed=seed).fit(sample)
            sil = ClusteringEvaluator().evaluate(m.transform(sample))
            scores.append({"k": kk, "silhouette": round(sil, 4),
                           "wssse": round(m.summary.trainingCost, 1)})
            log(f"k={kk} silhouette={sil:.4f}")
        best = max(scores, key=lambda s: s["silhouette"])
        k = best["k"]
        info["k_search"] = scores
        if save:
            write_df(spark.createDataFrame(scores), f"{out}/kmeans/k_search", "csv")
        sample.unpersist()

    model = KMeans(k=k, maxIter=max_iter, seed=seed).fit(data)
    info.update({"k": k, "iterations": model.summary.numIter,
                 "wssse_fit_sample": round(model.summary.trainingCost, 1)})
    if save:
        pred = model.transform(full)          # label every trip of the year
        sil = ClusteringEvaluator().evaluate(
            model.transform(data.sample(fraction=min(1.0, 500000 / max(n_fit, 1)), seed=seed)))
        info["silhouette"] = round(sil, 4)
        profile = (pred.groupBy("prediction")
                       .agg(F.count("*").alias("trips"),
                            *[F.round(F.avg(c), 2).alias(f"avg_{c}") for c in cols])
                       .orderBy("prediction"))
        write_df(profile, f"{out}/kmeans/cluster_profile", "csv")
        info["cluster_sizes_full"] = {int(r["prediction"]): int(r["trips"]) for r in profile.collect()}
    else:
        info["cluster_sizes_fit"] = model.summary.clusterSizes
    data.unpersist()
    return info


def task_regression(spark, df, out, save=True, seed=42, rf_rows=2_000_000):
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.regression import LinearRegression, RandomForestRegressor
    from pyspark.ml.evaluation import RegressionEvaluator

    cols = ["trip_distance", "trip_minutes", "passenger_count", "pickup_hour",
            "pickup_dow", "is_airport", "rate_code"]
    data = df.select(*cols, "fare_amount")
    train, test = data.randomSplit([0.8, 0.2], seed=seed)
    va = VectorAssembler(inputCols=cols, outputCol="features", handleInvalid="skip")
    ev = {m: RegressionEvaluator(labelCol="fare_amount", metricName=m) for m in ("rmse", "mae", "r2")}

    info = {"features": cols, "label": "fare_amount"}
    lr = Pipeline(stages=[va, LinearRegression(labelCol="fare_amount", regParam=0.01)]).fit(train)
    p = lr.transform(test)
    info["linear_regression"] = {m: round(e.evaluate(p), 4) for m, e in ev.items()}
    info["linear_regression"]["coefficients"] = dict(
        zip(cols, [round(c, 4) for c in lr.stages[-1].coefficients]))
    log(f"LR {info['linear_regression']}")

    # Random forest on a fixed-size sample of the training set (keeps the run short)
    n_train = train.count()
    frac = min(1.0, rf_rows / max(n_train, 1))
    rf_train = train.sample(fraction=frac, seed=seed)
    rf = Pipeline(stages=[va, RandomForestRegressor(labelCol="fare_amount", numTrees=40,
                                                     maxDepth=8, seed=seed)]).fit(rf_train)
    p2 = rf.transform(test)
    info["random_forest"] = {m: round(e.evaluate(p2), 4) for m, e in ev.items()}
    info["random_forest"]["feature_importance"] = dict(
        zip(cols, [round(float(x), 4) for x in rf.stages[-1].featureImportances.toArray()]))
    info["train_rows"], info["rf_train_rows_approx"] = n_train, int(n_train * frac)
    log(f"RF {info['random_forest']}")
    if save:
        sample_pred = (p2.select("fare_amount", F.round("prediction", 2).alias("rf_prediction"),
                                 *cols).limit(1000))
        write_df(sample_pred, f"{out}/regression/sample_predictions", "csv")
    return info


def task_fpgrowth(spark, df, out, min_support=0.05, min_conf=0.5, sample_rows=3_000_000,
                  save=True, seed=42):
    from pyspark.ml.fpm import FPGrowth
    n = df.count()
    s = df.sample(fraction=min(1.0, sample_rows / max(n, 1)), seed=seed)
    items = s.select(F.array_distinct(F.array(
        F.concat(F.lit("time="), F.col("time_band")),
        F.concat(F.lit("dist="), F.col("dist_band")),
        F.concat(F.lit("pay="), F.col("payment_name")),
        F.concat(F.lit("tip="), F.when(F.col("tip_pct") >= 15, "high")
                 .when(F.col("tip_pct") > 0, "low").otherwise("none")),
        F.concat(F.lit("pax="), F.when(F.col("passenger_count") > 1, "group").otherwise("single")),
        F.concat(F.lit("airport="), F.when(F.col("is_airport") == 1, "yes").otherwise("no")),
        F.concat(F.lit("day="), F.when(F.col("pickup_dow").isin(1, 7), "weekend").otherwise("weekday")),
    )).alias("items"))
    model = FPGrowth(itemsCol="items", minSupport=min_support, minConfidence=min_conf).fit(items)
    freq = model.freqItemsets.withColumn("items", F.concat_ws(", ", "items")) \
                            .orderBy(F.desc("freq"))
    rules = (model.associationRules
             .withColumn("antecedent", F.concat_ws(", ", "antecedent"))
             .withColumn("consequent", F.concat_ws(", ", "consequent"))
             .select("antecedent", "consequent",
                     F.round("confidence", 3).alias("confidence"),
                     F.round("lift", 3).alias("lift"),
                     F.round("support", 4).alias("support"))
             .orderBy(F.desc("lift")))
    n_sets, n_rules = freq.count(), rules.count()
    if save:
        write_df(freq, f"{out}/fpgrowth/frequent_itemsets", "csv")
        write_df(rules, f"{out}/fpgrowth/association_rules", "csv")
    top = [r.asDict() for r in rules.limit(5).collect()]
    return {"transactions": s.count(), "itemsets": n_sets, "rules": n_rules, "top_rules": top}


def task_features(spark, df, out, save=True):
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.stat import Correlation
    cols = FEATURES + ["fare_amount", "tip_amount", "total_amount"]
    vec = VectorAssembler(inputCols=cols, outputCol="v", handleInvalid="skip").transform(df).select("v")
    m = Correlation.corr(vec, "v", "pearson").head()[0].toArray()
    rows = [[c] + [round(float(x), 4) for x in m[i]] for i, c in enumerate(cols)]
    corr_df = spark.createDataFrame(rows, ["feature"] + cols)
    if save:
        write_df(corr_df, f"{out}/features/correlation_matrix", "csv")
    strongest = sorted(((cols[i], cols[j], round(float(m[i][j]), 3))
                        for i in range(len(cols)) for j in range(i + 1, len(cols))),
                       key=lambda t: -abs(t[2]))[:5]
    return {"columns": cols, "strongest_pairs": strongest}


TASKS = {"agg": task_agg, "kmeans": task_kmeans, "regression": task_regression,
         "fpgrowth": task_fpgrowth, "features": task_features}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--task", default="all")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--benchmark", action="store_true",
                    help="performance mode: compute but do not save result tables")
    ap.add_argument("--kmeans-k", type=int, default=5)
    ap.add_argument("--kmeans-iter", type=int, default=20)
    ap.add_argument("--choose-k", action="store_true")
    ap.add_argument("--sample-frac", type=float, default=1.0)
    args = ap.parse_args()

    run_id = args.run_id or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    spark = SparkSession.builder.appName(f"cloud-project-{args.task}-{run_id}").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    sc = spark.sparkContext
    workers = sc._jsc.sc().getExecutorMemoryStatus().size() - 1  # minus the driver

    t0 = time.time()
    df = spark.read.parquet(args.input)
    if args.sample_frac < 1.0:
        df = df.sample(fraction=args.sample_frac, seed=7)

    tasks = list(TASKS) if args.task == "all" else args.task.split(",")
    metrics = []
    for name in tasks:
        log(f"start task {name}")
        t = time.time()
        status, err, result = "completed", None, None
        try:
            kw = {"save": not args.benchmark}
            if name == "kmeans":
                kw.update(k=args.kmeans_k, max_iter=args.kmeans_iter, choose_k=args.choose_k)
            result = TASKS[name](spark, df, args.output, **kw)
        except Exception as e:  # keep going, record the error for the UI history
            status, err = "failed", f"{type(e).__name__}: {str(e)[:500]}"
            log(f"task {name} failed: {err}")
        rec = {"run_id": run_id, "task": name, "status": status, "error": err,
               "seconds": round(time.time() - t, 2), "executors": workers,
               "default_parallelism": sc.defaultParallelism,
               "benchmark": args.benchmark, "result": result,
               "finished_utc": datetime.now(timezone.utc).isoformat()}
        metrics.append(rec)
        log(f"done task {name} in {rec['seconds']}s ({status})")
        os.makedirs(f"{args.output}/_metrics", exist_ok=True)
        with open(f"{args.output}/_metrics/{run_id}.json", "w") as f:   # rewritten after every task
            for m in metrics:
                f.write(json.dumps(m, default=str) + "\n")
        print("TASK_JSON=" + json.dumps(rec, default=str), flush=True)

    total = round(time.time() - t0, 2)
    print("METRICS_JSON=" + json.dumps({"run_id": run_id, "total_seconds": total,
                                         "tasks": metrics}, default=str), flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
