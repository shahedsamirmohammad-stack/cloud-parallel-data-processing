# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - Data profiling (measures) and data preparation
# MAGIC
# MAGIC Runs on Databricks serverless Spark and reads the **bronze** data from the cloud Volume.
# MAGIC
# MAGIC **Data measures (8):** row/column count, missing values per column, duplicate rows,
# MAGIC descriptive statistics (mean, std, min, max), percentiles/median, distinct counts (cardinality),
# MAGIC categorical distributions, and invalid/outlier counts.
# MAGIC
# MAGIC **Data preparation (5 operations):** remove duplicates, handle missing values, filter invalid
# MAGIC and outlier records, feature engineering (duration, speed, time features, bands), and encoding
# MAGIC of categorical codes. The cleaned **silver** dataset is written back to the Volume.

# COMMAND ----------

import json, os, time
from pyspark.sql import functions as F

BASE = "/Volumes/workspace/default/cloud_project"
YEAR = 2023
OUT = f"{BASE}/results/profiling"
raw = spark.read.parquet(f"{BASE}/bronze/yellow_{YEAR}")
NUM = ["passenger_count", "trip_distance", "fare_amount", "tip_amount", "tolls_amount",
       "total_amount", "congestion_surcharge", "airport_fee"]
measures = {}

def save(df, name):
    df.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{OUT}/{name}")
    return df

# COMMAND ----------

# MAGIC %md ### Measure 1 - size of the dataset

# COMMAND ----------

n_rows, n_cols = raw.count(), len(raw.columns)
measures["rows"], measures["columns"] = n_rows, n_cols
print(f"rows = {n_rows:,}   columns = {n_cols}")

# COMMAND ----------

# MAGIC %md ### Measure 2 - missing values per column

# COMMAND ----------

missing = raw.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in raw.columns])
m = missing.first().asDict()
missing_df = spark.createDataFrame([(c, int(v), round(100 * v / n_rows, 3)) for c, v in m.items()],
                                   ["column", "missing", "missing_pct"]).orderBy(F.desc("missing"))
display(save(missing_df, "missing_values"))
measures["missing_total"] = int(sum(m.values()))

# COMMAND ----------

# MAGIC %md ### Measure 3 - duplicate rows

# COMMAND ----------

key = ["vendorid", "tpep_pickup_datetime", "tpep_dropoff_datetime", "pulocationid",
       "dolocationid", "trip_distance", "total_amount"]
dups = n_rows - raw.dropDuplicates(key).count()
measures["duplicate_rows"] = dups
print(f"duplicate trips: {dups:,} ({100*dups/n_rows:.3f}%)")

# COMMAND ----------

# MAGIC %md ### Measures 4 and 5 - descriptive statistics and percentiles

# COMMAND ----------

stats = raw.select(NUM).summary("count", "mean", "stddev", "min", "25%", "50%", "75%", "max")
display(save(stats, "descriptive_statistics"))

# COMMAND ----------

# MAGIC %md ### Measure 6 - distinct values (cardinality)

# COMMAND ----------

card = raw.select([F.approx_count_distinct(c).alias(c) for c in
                   ["vendorid", "pulocationid", "dolocationid", "payment_type", "ratecodeid",
                    "passenger_count", "store_and_fwd_flag"]])
display(save(card, "distinct_counts"))

# COMMAND ----------

# MAGIC %md ### Measure 7 - categorical distributions

# COMMAND ----------

pay = raw.groupBy("payment_type").count().withColumn("pct", F.round(100 * F.col("count") / n_rows, 2)).orderBy("payment_type")
rate = raw.groupBy("ratecodeid").count().withColumn("pct", F.round(100 * F.col("count") / n_rows, 2)).orderBy("ratecodeid")
display(save(pay, "dist_payment_type"))
display(save(rate, "dist_ratecode"))

# COMMAND ----------

# MAGIC %md ### Measure 8 - invalid values and outliers

# COMMAND ----------

dur = (F.unix_timestamp("tpep_dropoff_datetime") - F.unix_timestamp("tpep_pickup_datetime")) / 60
checks = {
    "negative_or_zero_fare": F.col("fare_amount") <= 0,
    "zero_distance": F.col("trip_distance") <= 0,
    "distance_over_100_miles": F.col("trip_distance") > 100,
    "duration_not_positive": dur <= 0,
    "duration_over_3h": dur > 180,
    "pickup_outside_year": F.year("tpep_pickup_datetime") != YEAR,
    "passengers_zero_or_over_6": (F.col("passenger_count") == 0) | (F.col("passenger_count") > 6),
    "negative_tip": F.col("tip_amount") < 0,
}
inv = raw.select([F.sum(cond.cast("int")).alias(k) for k, cond in checks.items()]).first().asDict()
inv_df = spark.createDataFrame([(k, int(v), round(100 * v / n_rows, 3)) for k, v in inv.items()],
                               ["check", "rows", "pct"])
display(save(inv_df, "invalid_values"))
q1, q3 = raw.approxQuantile("fare_amount", [0.25, 0.75], 0.001)
iqr_out = raw.filter((F.col("fare_amount") < q1 - 1.5 * (q3 - q1)) | (F.col("fare_amount") > q3 + 1.5 * (q3 - q1))).count()
measures["invalid"] = {k: int(v) for k, v in inv.items()}
measures["fare_iqr_outliers"] = iqr_out
print(f"fare IQR outliers: {iqr_out:,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Data preparation
# MAGIC 1. **Remove duplicates** on the trip key.
# MAGIC 2. **Missing values:** `passenger_count` -> median (1), `ratecodeid` -> 1 (standard), surcharges -> 0.
# MAGIC 3. **Filter invalid / outlier rows:** fare > 0 and < 500, 0 < distance <= 100 miles,
# MAGIC    1 min <= duration <= 3 h, pickup inside 2023, speed < 80 mph.
# MAGIC 4. **Feature engineering:** trip minutes, average speed, hour / day of week / month, tip %, time band,
# MAGIC    distance band, airport flag.
# MAGIC 5. **Encoding:** payment type code -> name, rate code -> integer.

# COMMAND ----------

PAY = {1: "card", 2: "cash", 3: "no_charge", 4: "dispute", 5: "unknown", 6: "voided", 0: "flex"}
pay_map = F.create_map([F.lit(x) for kv in PAY.items() for x in kv])

prep = (raw.dropDuplicates(key)                                                   # 1
        .fillna({"passenger_count": 1.0, "ratecodeid": 1.0,                       # 2
                 "congestion_surcharge": 0.0, "airport_fee": 0.0})
        .withColumn("trip_minutes", F.round(dur, 2))
        .filter((F.col("fare_amount") > 0) & (F.col("fare_amount") < 500)         # 3
                & (F.col("trip_distance") > 0) & (F.col("trip_distance") <= 100)
                & (F.col("trip_minutes") >= 1) & (F.col("trip_minutes") <= 180)
                & (F.year("tpep_pickup_datetime") == YEAR)
                & (F.col("passenger_count") <= 6) & (F.col("tip_amount") >= 0))
        .withColumn("avg_speed_mph", F.round(F.col("trip_distance") / (F.col("trip_minutes") / 60), 2))
        .filter(F.col("avg_speed_mph") < 80)
        .withColumn("pickup_ts", F.col("tpep_pickup_datetime"))                    # 4
        .withColumn("pickup_hour", F.hour("pickup_ts"))
        .withColumn("pickup_dow", F.dayofweek("pickup_ts"))
        .withColumn("pickup_month", F.month("pickup_ts"))
        .withColumn("tip_pct", F.round(100 * F.col("tip_amount") / F.col("fare_amount"), 2))
        .withColumn("time_band", F.when(F.col("pickup_hour") < 6, "night")
                    .when(F.col("pickup_hour") < 12, "morning")
                    .when(F.col("pickup_hour") < 18, "afternoon").otherwise("evening"))
        .withColumn("dist_band", F.when(F.col("trip_distance") < 1, "short")
                    .when(F.col("trip_distance") < 5, "medium").otherwise("long"))
        .withColumn("is_airport", ((F.col("airport_fee") > 0) | F.col("ratecodeid").isin(2, 3)).cast("int"))
        .withColumn("payment_name", F.coalesce(pay_map[F.col("payment_type")], F.lit("unknown")))  # 5
        .withColumn("rate_code", F.col("ratecodeid").cast("int"))
        .withColumn("passenger_count", F.col("passenger_count").cast("int"))
        .select("pickup_ts", "pickup_month", "pickup_hour", "pickup_dow", F.col("pulocationid").alias("PULocationID"),
                F.col("dolocationid").alias("DOLocationID"), "passenger_count", "trip_distance",
                "trip_minutes", "avg_speed_mph", "fare_amount", "tip_amount", "tip_pct",
                "total_amount", "payment_name", "rate_code", "is_airport", "time_band", "dist_band"))

(prep.repartition(48).write.mode("overwrite").parquet(f"{BASE}/silver/yellow_{YEAR}"))
silver = spark.read.parquet(f"{BASE}/silver/yellow_{YEAR}")
n_clean = silver.count()
measures["rows_after_preparation"] = n_clean
measures["rows_removed"] = n_rows - n_clean
print(f"before: {n_rows:,}  after: {n_clean:,}  removed: {n_rows-n_clean:,} ({100*(n_rows-n_clean)/n_rows:.2f}%)")
display(silver.limit(10))

# COMMAND ----------

# small sample (CSV) for the web UI and the report
os.makedirs(OUT, exist_ok=True)
silver.sample(fraction=min(1.0, 50000 / n_clean), seed=1).coalesce(1).write.mode("overwrite") \
      .option("header", True).csv(f"{BASE}/silver/sample_csv")
json.dump(measures, open(f"{OUT}/measures_summary.json", "w"), indent=2, default=str)
print(json.dumps(measures, indent=2, default=str))
