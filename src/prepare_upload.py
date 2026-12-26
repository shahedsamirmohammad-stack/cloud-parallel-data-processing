"""
Data preparation for an uploaded file (any CSV, JSON or Parquet table).

The web interface lets the user pick some of these operations. Notebook 05 reads the file,
measures it, runs the chosen operations in the fixed order below, saves the prepared table
as one CSV file and measures it again, so the user sees the effect of every step.

    trim_text          trim spaces in text columns; an empty text becomes a missing value
    fill_missing       number column -> its median, text column -> "unknown"
    drop_missing       drop rows that still have a missing value
    remove_duplicates  drop rows that are exact copies of another row (after filling, so rows that
                       became equal are caught too)
    remove_outliers    drop rows with a number outside [Q1 - 1.5 IQR, Q3 + 1.5 IQR] in any number column

The functions take and return Spark DataFrames, so they work for any file size and any
number of workers. They avoid RDDs and caching, which serverless Databricks does not allow.
"""
from pyspark.sql import functions as F

OPERATIONS = {  # code -> label, in the order they always run
    "trim_text": "Trim text and turn empty text into missing",
    "fill_missing": "Fill missing values (median / \"unknown\")",
    "drop_missing": "Drop rows that still have missing values",
    "remove_duplicates": "Remove duplicate rows",
    "remove_outliers": "Remove outlier rows (IQR rule)",
}
NUMERIC = ("byte", "short", "integer", "long", "float", "double", "decimal")
INTEGRAL = ("byte", "short", "integer", "long")


def parse_ops(text):
    """'fill_missing, remove_duplicates' -> (['remove_duplicates', 'fill_missing'], ignored)."""
    asked = [p.strip() for p in (text or "").split(",") if p.strip()]
    ops = [op for op in OPERATIONS if op in asked]
    ignored = [p for p in asked if p not in OPERATIONS]
    return ops, ignored


def _cols(df, kinds):
    return [f.name for f in df.schema.fields if f.dataType.typeName() in kinds]


def _null_counts(df, cols):
    if not cols:
        return {}
    row = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in cols]).first().asDict()
    return {c: int(v or 0) for c, v in row.items()}


def trim_text(df):
    text = _cols(df, ("string",))
    for c in text:
        t = F.trim(F.col(c))
        df = df.withColumn(c, F.when(t == "", None).otherwise(t))
    return df, {"text_columns": len(text)}


def remove_duplicates(df):
    return df.dropDuplicates(), {}


def fill_missing(df):
    numeric, text = _cols(df, NUMERIC), _cols(df, ("string",))
    nulls = _null_counts(df, numeric + text)
    values = {}
    num_missing = [c for c in numeric if nulls[c]]
    if num_missing:
        medians = df.approxQuantile(num_missing, [0.5], 0.001)
        types = {f.name: f.dataType.typeName() for f in df.schema.fields}
        for c, m in zip(num_missing, medians):
            if m:  # an all-missing column has no median and stays as it is
                values[c] = int(round(m[0])) if types[c] in INTEGRAL else float(m[0])
    for c in text:
        if nulls[c]:
            values[c] = "unknown"
    if values:
        df = df.fillna(values)
    return df, {"cells_filled": sum(nulls[c] for c in values), "filled_with": values}


def drop_missing(df):
    return df.dropna(how="any"), {}


def remove_outliers(df, k=1.5):
    numeric = _cols(df, NUMERIC)
    if not numeric:
        return df, {"bounds": {}}
    quart = df.approxQuantile(numeric, [0.25, 0.75], 0.001)
    keep, bounds = F.lit(True), {}
    for c, q in zip(numeric, quart):
        if len(q) < 2 or q[1] - q[0] == 0:  # no spread: every value would look like an outlier
            continue
        lo, hi = q[0] - k * (q[1] - q[0]), q[1] + k * (q[1] - q[0])
        bounds[c] = [round(lo, 4), round(hi, 4)]
        keep = keep & (F.col(c).isNull() | F.col(c).between(lo, hi))
    return df.filter(keep), {"bounds": bounds}


STEPS = {"trim_text": trim_text, "remove_duplicates": remove_duplicates, "fill_missing": fill_missing,
         "drop_missing": drop_missing, "remove_outliers": remove_outliers}


def prepare(df, ops):
    """Run the chosen operations in the fixed order. Returns (prepared df, one record per step)."""
    steps, rows = [], df.count()
    for op in [o for o in OPERATIONS if o in ops]:
        df, detail = STEPS[op](df)
        after = df.count()
        steps.append({"operation": op, "label": OPERATIONS[op], "rows_before": rows, "rows_after": after,
                      "rows_removed": rows - after, **detail})
        rows = after
    return df, steps
