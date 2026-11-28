"""
Final data-quality audit and exploratory summaries for the
Helsinki winter cycling research dataset.

Expected input:
    resources/data/processed/
    winter_cycling_complete_dataset_interpolated_car_ownership.csv

Reports are written to:
    resources/data/processed/quality_audit/

The script does not modify the input dataset.

Required packages:
    pandas
    numpy

Optional:
    matplotlib (not required; this script produces tables and a text report)

Important:
    - Incomplete daily cyclist counts are not converted to zero.
    - Observed, interpolated, backcast and extrapolated car-ownership
      values are reported separately.
    - The script does not infer causal effects.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[4]

PROCESSED_DIR = ROOT / "resources" / "data" / "processed"

INPUT_FILE = (
    PROCESSED_DIR
    / "winter_cycling_complete_dataset_interpolated_car_ownership.csv"
)

REPORT_DIR = PROCESSED_DIR / "quality_audit"

# Leave as None for automatic detection. If automatic detection does not
# find the right variable, enter its exact column name here after checking
# the printed list of candidate columns.
TARGET_COLUMN = None

DATE_COLUMN = "date"
COUNTER_COLUMN = "counter"

# Core car-ownership variables created by the preceding processing scripts.
CAR_COUNT_COLUMNS = [
    "local_total_households",
    "local_households_with_any_car",
    "local_households_without_car",
]

CAR_SHARE_COLUMNS = [
    "local_car_owning_household_share_pct",
    "local_car_free_household_share_pct",
    "local_one_car_household_share_pct",
    "local_two_plus_car_household_share_pct",
]

CAR_STATUS_COLUMNS = [
    "car_ownership_data_observed",
    "car_ownership_interpolated",
    "car_ownership_backcast",
    "car_ownership_extrapolated",
    "car_ownership_value_source",
    "car_ownership_data_available",
]

CORE_WEATHER_COLUMNS = [
    "mean_temperature_c",
    "precipitation_mm",
    "snow_depth_cm",
]

WEATHER_COLUMNS = [
    "mean_temperature_c",
    "min_temperature_c",
    "max_temperature_c",
    "precipitation_mm",
    "snow_depth_cm",
    "estimated_snowfall_mm_we",
    "estimated_rainfall_mm",
]

INCOME_CANDIDATES = [
    "own_median_income_eur",
    "adjacent_mean_income_eur",
    "adjacent_median_income_eur",
    "local_mean_income_eur",
    "local_median_income_eur",
]

POPULATION_CANDIDATES = [
    "own_population",
    "adjacent_population",
    "local_population",
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def write_csv(dataframe: pd.DataFrame, filename: str) -> None:
    """Save a report CSV using Excel-friendly UTF-8 encoding."""
    path = REPORT_DIR / filename
    dataframe.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Saved: {path}")


def parse_boolean(series: pd.Series) -> pd.Series:
    """Convert common string/numeric boolean encodings to nullable booleans."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean")

    mapping = {
        "true": True,
        "1": True,
        "yes": True,
        "y": True,
        "false": False,
        "0": False,
        "no": False,
        "n": False,
    }
    values = series.astype("string").str.strip().str.lower().map(mapping)
    return values.astype("boolean")


def detect_target_column(columns) -> str | None:
    """Detect a likely daily cyclist-count variable without guessing silently."""
    if TARGET_COLUMN:
        if TARGET_COLUMN not in columns:
            raise ValueError(
                f"TARGET_COLUMN='{TARGET_COLUMN}' is not in the dataset. "
                f"Available columns: {list(columns)}"
            )
        return TARGET_COLUMN

    exact_candidates = [
        "daily_cyclist_count",
        "daily_cyclists",
        "cyclist_count_daily",
        "daily_count",
        "cyclist_count",
        "cycling_count",
        "cyclists_count",
        "cyclists",
        "count",
    ]

    lower_to_original = {str(col).lower(): col for col in columns}

    for candidate in exact_candidates:
        if candidate in lower_to_original:
            return lower_to_original[candidate]

    possible = []
    for col in columns:
        name = str(col).lower()
        if any(token in name for token in ["cyclist", "cycling", "bicycle", "bike"]):
            if any(token in name for token in ["count", "daily", "total", "number"]):
                possible.append(col)

    if len(possible) == 1:
        return possible[0]

    if len(possible) > 1:
        print("\nMultiple possible cyclist-count columns were found:")
        for col in possible:
            print(f"  - {col}")
        print("Set TARGET_COLUMN near the top of the script to the correct column.")

    return None


def missingness_table(data: pd.DataFrame) -> pd.DataFrame:
    total = len(data)
    result = pd.DataFrame({
        "column": data.columns,
        "dtype": [str(data[col].dtype) for col in data.columns],
        "missing_rows": [int(data[col].isna().sum()) for col in data.columns],
        "missing_pct": [
            float(data[col].isna().mean() * 100) if total else np.nan
            for col in data.columns
        ],
        "unique_nonmissing": [int(data[col].nunique(dropna=True)) for col in data.columns],
    })
    return result.sort_values(
        ["missing_pct", "column"], ascending=[False, True]
    ).reset_index(drop=True)


def grouped_missingness(data: pd.DataFrame, group_col: str, columns: list[str]) -> pd.DataFrame:
    records = []
    available = [col for col in columns if col in data.columns]

    if group_col not in data.columns or not available:
        return pd.DataFrame(
            columns=[group_col, "column", "rows", "missing_rows", "missing_pct"]
        )

    for group_value, group in data.groupby(group_col, dropna=False):
        for col in available:
            records.append({
                group_col: group_value,
                "column": col,
                "rows": len(group),
                "missing_rows": int(group[col].isna().sum()),
                "missing_pct": float(group[col].isna().mean() * 100),
            })

    return pd.DataFrame(records)


def add_check(checks: list[dict], name: str, count: int, detail: str) -> None:
    checks.append({
        "check": name,
        "affected_rows_or_groups": int(count),
        "detail": detail,
    })


# ============================================================
# LOAD DATA
# ============================================================

print("\n============================================================")
print("HELSINKI WINTER CYCLING DATASET: FINAL QUALITY AUDIT")
print("============================================================")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found:\n{INPUT_FILE}\n\n"
        "Check that the final interpolated/extrapolated dataset exists "
        "in resources/data/processed/."
    )

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print(f"\nLoading: {INPUT_FILE}")
df = pd.read_csv(
    INPUT_FILE,
    encoding="utf-8-sig",
    low_memory=False,
)

if df.empty:
    raise ValueError("The input dataset is empty.")

for required in [DATE_COLUMN, COUNTER_COLUMN]:
    if required not in df.columns:
        raise ValueError(
            f"Required column '{required}' not found. "
            f"Available columns: {df.columns.tolist()}"
        )

original_rows = len(df)
df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
invalid_dates = int(df[DATE_COLUMN].isna().sum())

if invalid_dates:
    warnings.warn(f"Found {invalid_dates} invalid or missing dates.")

df["_audit_year"] = df[DATE_COLUMN].dt.year
df["_audit_month"] = df[DATE_COLUMN].dt.month

# Use a local working copy and coerce known numerical columns carefully.
TARGET_COLUMN_DETECTED = detect_target_column(df.columns)

print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns) - 2:,} (excluding temporary audit fields)")
print(f"Counters: {df[COUNTER_COLUMN].nunique(dropna=True):,}")
print(f"Date range: {df[DATE_COLUMN].min()} to {df[DATE_COLUMN].max()}")
print(f"Cyclist count column: {TARGET_COLUMN_DETECTED or 'NOT AUTOMATICALLY IDENTIFIED'}")


# ============================================================
# DATASET OVERVIEW
# ============================================================

overview = [
    ("input_file", str(INPUT_FILE)),
    ("rows", len(df)),
    ("columns_in_input", len(df.columns) - 3),
    ("unique_counters", df[COUNTER_COLUMN].nunique(dropna=True)),
    ("date_min", df[DATE_COLUMN].min()),
    ("date_max", df[DATE_COLUMN].max()),
    ("invalid_or_missing_dates", invalid_dates),
    ("duplicate_date_counter_rows", int(df.duplicated([DATE_COLUMN, COUNTER_COLUMN], keep=False).sum())),
    ("cyclist_count_column", TARGET_COLUMN_DETECTED or "Not detected"),
]

if TARGET_COLUMN_DETECTED:
    df[TARGET_COLUMN_DETECTED] = pd.to_numeric(
        df[TARGET_COLUMN_DETECTED], errors="coerce"
    )
    overview.extend([
        ("cyclist_count_missing_rows", int(df[TARGET_COLUMN_DETECTED].isna().sum())),
        ("cyclist_count_zero_rows", int((df[TARGET_COLUMN_DETECTED] == 0).sum())),
        ("cyclist_count_negative_rows", int((df[TARGET_COLUMN_DETECTED] < 0).sum())),
        ("cyclist_count_mean", float(df[TARGET_COLUMN_DETECTED].mean())),
        ("cyclist_count_median", float(df[TARGET_COLUMN_DETECTED].median())),
    ])

write_csv(pd.DataFrame(overview, columns=["metric", "value"]), "dataset_overview.csv")


# ============================================================
# MISSINGNESS REPORTS
# ============================================================

print("\nCreating missingness reports...")

# Exclude temporary audit fields.
original_columns = [
    col for col in df.columns
    if not str(col).startswith("_audit_")
]

write_csv(
    missingness_table(df[original_columns]),
    "column_missingness.csv",
)

important_columns = []
for col in (
    ([TARGET_COLUMN_DETECTED] if TARGET_COLUMN_DETECTED else [])
    + ["is_complete", "weather_data_available", "core_weather_complete"]
    + WEATHER_COLUMNS
    + INCOME_CANDIDATES
    + POPULATION_CANDIDATES
    + CAR_COUNT_COLUMNS
    + CAR_SHARE_COLUMNS
):
    if col in df.columns and col not in important_columns:
        important_columns.append(col)

write_csv(
    grouped_missingness(df, "_audit_year", important_columns),
    "missingness_by_year.csv",
)

write_csv(
    grouped_missingness(df, COUNTER_COLUMN, important_columns),
    "missingness_by_counter.csv",
)


# ============================================================
# DUPLICATE AND DAILY COMPLETENESS CHECKS
# ============================================================

print("\nChecking duplicate and daily completeness records...")

checks = []

duplicate_mask = df.duplicated(
    subset=[DATE_COLUMN, COUNTER_COLUMN], keep=False
)
add_check(
    checks,
    "duplicate_date_counter_rows",
    int(duplicate_mask.sum()),
    "Rows belonging to duplicate date-counter combinations; expected 0.",
)

missing_key_rows = int(
    df[[DATE_COLUMN, COUNTER_COLUMN]].isna().any(axis=1).sum()
)
add_check(
    checks,
    "rows_with_missing_date_or_counter",
    missing_key_rows,
    "Rows missing a date or counter identifier; expected 0.",
)

if "is_complete" in df.columns:
    complete_flag = parse_boolean(df["is_complete"])
    add_check(
        checks,
        "incomplete_cycling_rows",
        int((complete_flag == False).sum()),
        "Rows where is_complete is false. These cyclist counts should remain missing, not zero.",
    )
    add_check(
        checks,
        "unknown_cycling_completeness_flag_rows",
        int(complete_flag.isna().sum()),
        "Rows where is_complete cannot be interpreted as true/false.",
    )

# Expected number of unique counter-date pairs is recorded per date.
daily_counter_coverage = (
    df.groupby(DATE_COLUMN, dropna=False)[COUNTER_COLUMN]
    .nunique()
    .rename("counters_with_rows")
    .reset_index()
)
write_csv(daily_counter_coverage, "counter_coverage_by_date.csv")


# ============================================================
# NUMERIC SUMMARIES
# ============================================================

print("\nCreating numerical summaries...")

numeric_df = df[original_columns].select_dtypes(include=[np.number])
if not numeric_df.empty:
    numeric_summary = numeric_df.describe(
        percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    ).T.reset_index(names="variable")
    numeric_summary["missing_rows"] = [
        int(df[col].isna().sum()) for col in numeric_df.columns
    ]
    write_csv(numeric_summary, "numeric_summary.csv")
else:
    write_csv(pd.DataFrame(), "numeric_summary.csv")


# ============================================================
# CYCLING COUNT CHECKS AND DESCRIPTIVES
# ============================================================

if TARGET_COLUMN_DETECTED:
    target = TARGET_COLUMN_DETECTED
    print(f"\nSummarising cycling counts using '{target}'...")

    if "is_complete" in df.columns:
        complete_flag = parse_boolean(df["is_complete"])
        usable_counts = df.loc[complete_flag == True].copy()
    else:
        usable_counts = df.copy()

    usable_counts = usable_counts.dropna(subset=[target])

    if not usable_counts.empty:
        counter_summary = (
            usable_counts.groupby(COUNTER_COLUMN)[target]
            .agg(
                observations="count",
                mean="mean",
                median="median",
                std="std",
                minimum="min",
                p25=lambda x: x.quantile(0.25),
                p75=lambda x: x.quantile(0.75),
                maximum="max",
            )
            .reset_index()
        )
        write_csv(counter_summary, "cycling_count_summary_by_counter.csv")

        annual_summary = (
            usable_counts.groupby("_audit_year")[target]
            .agg(
                observations="count",
                mean="mean",
                median="median",
                std="std",
                minimum="min",
                maximum="max",
            )
            .reset_index()
            .rename(columns={"_audit_year": "year"})
        )
        write_csv(annual_summary, "cycling_count_summary_by_year.csv")

        monthly_summary = (
            usable_counts.groupby("_audit_month")[target]
            .agg(
                observations="count",
                mean="mean",
                median="median",
                std="std",
            )
            .reset_index()
            .rename(columns={"_audit_month": "month"})
        )
        write_csv(monthly_summary, "cycling_count_summary_by_month.csv")

        counter_month_summary = (
            usable_counts.groupby([COUNTER_COLUMN, "_audit_month"])[target]
            .agg(
                observations="count",
                mean="mean",
                median="median",
                std="std",
            )
            .reset_index()
            .rename(columns={"_audit_month": "month"})
        )
        write_csv(counter_month_summary, "cycling_count_by_counter_and_month.csv")

        # Associations are descriptive, unadjusted correlations only.
        correlation_variables = [
            col for col in WEATHER_COLUMNS + INCOME_CANDIDATES + POPULATION_CANDIDATES
            if col in usable_counts.columns
        ]
        correlation_records = []
        for col in correlation_variables:
            x = pd.to_numeric(usable_counts[col], errors="coerce")
            valid = usable_counts[target].notna() & x.notna()
            if valid.sum() >= 3:
                correlation_records.append({
                    "variable": col,
                    "n": int(valid.sum()),
                    "pearson_correlation": usable_counts.loc[valid, target].corr(x[valid], method="pearson"),
                    "spearman_correlation": usable_counts.loc[valid, target].corr(x[valid], method="spearman"),
                    "interpretation": "Unadjusted descriptive association; not a causal effect.",
                })
        write_csv(
            pd.DataFrame(correlation_records),
            "unadjusted_cycling_weather_socioeconomic_correlations.csv",
        )
    else:
        print("No usable cyclist-count rows were available after completeness filtering.")
else:
    print(
        "\nCyclist-count descriptive summaries were skipped because the daily "
        "cyclist-count column could not be identified."
    )
    print("Set TARGET_COLUMN near the top of the script to enable these summaries.")


# ============================================================
# WEATHER COVERAGE
# ============================================================

print("\nChecking weather coverage...")

weather_summary_records = []
for col in WEATHER_COLUMNS:
    if col in df.columns:
        weather_summary_records.append({
            "variable": col,
            "rows": len(df),
            "available_rows": int(df[col].notna().sum()),
            "missing_rows": int(df[col].isna().sum()),
            "available_pct": float(df[col].notna().mean() * 100),
        })

write_csv(
    pd.DataFrame(weather_summary_records),
    "weather_variable_coverage.csv",
)

if "weather_data_available" in df.columns:
    weather_flag = parse_boolean(df["weather_data_available"])
    add_check(
        checks,
        "rows_without_matching_weather_date",
        int((weather_flag == False).sum()),
        "Rows where the date did not match an FMI daily weather record.",
    )

if "core_weather_complete" in df.columns:
    core_flag = parse_boolean(df["core_weather_complete"])
    add_check(
        checks,
        "rows_without_complete_core_weather",
        int((core_flag == False).sum()),
        "Rows missing at least one core weather variable.",
    )


# ============================================================
# SOCIOECONOMIC COVERAGE
# ============================================================

print("\nChecking income and population coverage...")

socioeconomic_columns = [
    col for col in INCOME_CANDIDATES + POPULATION_CANDIDATES
    if col in df.columns
]

write_csv(
    grouped_missingness(df, "_audit_year", socioeconomic_columns),
    "socioeconomic_coverage_by_year.csv",
)


# ============================================================
# CAR OWNERSHIP COVERAGE AND CONSISTENCY
# ============================================================

print("\nChecking car-ownership status and consistency...")

car_columns_present = [
    col for col in CAR_COUNT_COLUMNS + CAR_SHARE_COLUMNS + CAR_STATUS_COLUMNS
    if col in df.columns
]

write_csv(
    grouped_missingness(df, "_audit_year", car_columns_present),
    "car_ownership_missingness_by_year.csv",
)

# Report one record per counter-year to avoid counting every daily repetition.
car_status_cols = [
    col for col in CAR_STATUS_COLUMNS
    if col in df.columns
]

if car_status_cols:
    annual_car = (
        df[[COUNTER_COLUMN, "_audit_year"] + car_status_cols]
        .drop_duplicates([COUNTER_COLUMN, "_audit_year"])
        .copy()
    )

    for col in [
        "car_ownership_data_observed",
        "car_ownership_interpolated",
        "car_ownership_backcast",
        "car_ownership_extrapolated",
        "car_ownership_data_available",
    ]:
        if col in annual_car.columns:
            annual_car[col] = parse_boolean(annual_car[col])

    if "car_ownership_value_source" in annual_car.columns:
        status_report = (
            annual_car.groupby(["_audit_year", "car_ownership_value_source"], dropna=False)
            .size()
            .rename("counter_years")
            .reset_index()
            .rename(columns={"_audit_year": "year"})
        )
    else:
        flag_cols = [
            col for col in [
                "car_ownership_data_observed",
                "car_ownership_interpolated",
                "car_ownership_backcast",
                "car_ownership_extrapolated",
            ]
            if col in annual_car.columns
        ]
        status_report = annual_car.groupby("_audit_year")[flag_cols].sum().reset_index()
        status_report = status_report.rename(columns={"_audit_year": "year"})

    write_csv(status_report, "car_ownership_status_by_year.csv")

# Validate count identities and percentage ranges at daily-row level.
if all(col in df.columns for col in CAR_COUNT_COLUMNS):
    total = pd.to_numeric(df["local_total_households"], errors="coerce")
    owning = pd.to_numeric(df["local_households_with_any_car"], errors="coerce")
    car_free = pd.to_numeric(df["local_households_without_car"], errors="coerce")

    identity_valid = total.notna() & owning.notna() & car_free.notna()
    identity_error = (total - owning - car_free).abs()
    identity_failures = int((identity_valid & (identity_error > 1e-5)).sum())
    add_check(
        checks,
        "car_household_count_identity_failures",
        identity_failures,
        "Checks total households = car-owning households + car-free households; expected 0.",
    )

    impossible = identity_valid & (
        (owning < -1e-8)
        | (car_free < -1e-8)
        | (total < -1e-8)
        | (owning > total + 1e-5)
        | (car_free > total + 1e-5)
    )
    add_check(
        checks,
        "implausible_car_household_counts",
        int(impossible.sum()),
        "Checks non-negative household counts and owning/free households not exceeding total.",
    )

for col in CAR_SHARE_COLUMNS:
    if col in df.columns:
        values = pd.to_numeric(df[col], errors="coerce")
        invalid = values.notna() & ((values < 0) | (values > 100))
        add_check(
            checks,
            f"{col}_outside_0_100",
            int(invalid.sum()),
            "Percentage values should be between 0 and 100.",
        )

# The observed source availability flag should not be mistaken for an
# availability flag after interpolation/extrapolation.
if "car_ownership_data_available" in df.columns:
    source_flag = parse_boolean(df["car_ownership_data_available"])
    add_check(
        checks,
        "car_ownership_source_unavailable_rows",
        int((source_flag == False).sum()),
        "Rows without original source observations; interpolated/backcast/extrapolated estimates may still exist.",
    )


# ============================================================
# PLAUSIBILITY CHECKS FOR WEATHER, POPULATION AND COUNTS
# ============================================================

print("\nChecking implausible numeric values...")

nonnegative_columns = [
    "precipitation_mm",
    "snow_depth_cm",
    "estimated_snowfall_mm_we",
    "estimated_rainfall_mm",
    "own_population",
    "adjacent_population",
    "local_population",
    "local_total_households",
    "local_households_with_any_car",
    "local_households_without_car",
]

if TARGET_COLUMN_DETECTED:
    nonnegative_columns.append(TARGET_COLUMN_DETECTED)

for col in nonnegative_columns:
    if col in df.columns:
        values = pd.to_numeric(df[col], errors="coerce")
        negatives = values.notna() & (values < 0)
        add_check(
            checks,
            f"{col}_negative_values",
            int(negatives.sum()),
            "Negative values are generally not expected for this variable.",
        )


# ============================================================
# SAVE CHECKS AND TEXT SUMMARY
# ============================================================

checks_df = pd.DataFrame(checks)
write_csv(checks_df, "data_quality_checks.csv")

summary_lines = [
    "HELSINKI WINTER CYCLING DATASET: FINAL AUDIT SUMMARY",
    "=" * 60,
    f"Input file: {INPUT_FILE}",
    f"Rows: {len(df):,}",
    f"Columns in input: {len(original_columns):,}",
    f"Unique counters: {df[COUNTER_COLUMN].nunique(dropna=True):,}",
    f"Date range: {df[DATE_COLUMN].min()} to {df[DATE_COLUMN].max()}",
    f"Detected cyclist-count column: {TARGET_COLUMN_DETECTED or 'Not detected'}",
    "",
    "KEY COUNTS",
    "----------",
    f"Duplicate date-counter rows: {int(df.duplicated([DATE_COLUMN, COUNTER_COLUMN], keep=False).sum()):,}",
    f"Invalid/missing dates: {invalid_dates:,}",
]

if "is_complete" in df.columns:
    flag = parse_boolean(df["is_complete"])
    summary_lines.append(f"Incomplete cycling rows (is_complete=False): {int((flag == False).sum()):,}")

if TARGET_COLUMN_DETECTED:
    summary_lines.extend([
        f"Missing cyclist-count rows: {int(df[TARGET_COLUMN_DETECTED].isna().sum()):,}",
        f"Zero cyclist-count rows: {int((df[TARGET_COLUMN_DETECTED] == 0).sum()):,}",
    ])

summary_lines.extend([
    "",
    "QUALITY CHECKS",
    "--------------",
    checks_df.to_string(index=False) if not checks_df.empty else "No checks were run.",
    "",
    "INTERPRETATION NOTES",
    "--------------------",
    "1. Missing cyclist counts on incomplete days must not be replaced with zero.",
    "2. Car-ownership values must be interpreted using their observed/interpolated/backcast/extrapolated status.",
    "3. Weather and socioeconomic correlations in this audit are descriptive, unadjusted associations only.",
    "4. A successful audit does not establish causal effects or validate the assumptions behind estimates.",
])

summary_path = REPORT_DIR / "audit_summary.txt"
summary_path.write_text("\n".join(summary_lines), encoding="utf-8")
print(f"Saved: {summary_path}")


# ============================================================
# COMPLETION
# ============================================================

print("\n============================================================")
print("AUDIT COMPLETED")
print("============================================================")
print(f"Input rows preserved: {original_rows:,}")
print(f"Reports folder: {REPORT_DIR}")
print("\nReview audit_summary.txt first, then the CSV reports.")

if not TARGET_COLUMN_DETECTED:
    print(
        "\nACTION REQUIRED: Set TARGET_COLUMN to the correct daily cyclist-count "
        "column near the top of this script to generate cycling descriptive summaries."
    )
