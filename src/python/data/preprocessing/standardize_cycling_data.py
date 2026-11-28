
"""
Prepare Helsinki bicycle-count data for winter cycling analysis.

Input:
    resources/data/raw/cyclist_counts/Helsingin_pyorailijamaarat-2.xlsx

Outputs:
    src/python/data/interim/daily_winter_cycling.csv
    src/python/data/interim/winter_completeness_by_counter.csv
    src/python/data/interim/winter_completeness_by_counter_and_season.csv

The script converts hourly cyclist counts into daily totals and retains
December, January, February and March.
"""

from pathlib import Path
import re
import unicodedata

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

# Script location:
# src/python/data/preprocessing/standardize_cycling_data.py

ROOT = Path(__file__).resolve().parents[4]

INPUT_FILE = (
    ROOT / "resources" / "data" / "raw"
    / "cyclist_counts"
    / "Helsingin_pyorailijamaarat-2.xlsx"
)

OUTPUT_DIR = (
    ROOT / "resources" / "data" / "interim"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)




# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def normalise_header(value):
    """Standardise header spelling, accents and whitespace."""

    value = unicodedata.normalize("NFKD", str(value))

    value = "".join(
        character
        for character in value
        if not unicodedata.combining(character)
    )

    value = value.strip().casefold()
    value = re.sub(r"[\s-]+", "_", value)

    return value


def find_column(columns, alternatives, required=False):
    """Find a source column using alternative possible names."""

    alternatives = {
        normalise_header(name)
        for name in alternatives
    }

    matches = [
        column
        for column in columns
        if normalise_header(column) in alternatives
    ]

    if len(matches) > 1:
        raise ValueError(
            f"Multiple columns match the same field: {matches}"
        )

    if not matches and required:
        raise ValueError(
            f"Required column not found. Available columns: "
            f"{list(columns)}"
        )

    return matches[0] if matches else None


# ============================================================
# 3. LOAD ORIGINAL EXCEL DATA
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Excel file not found: {INPUT_FILE}"
    )

df = pd.read_excel(INPUT_FILE, sheet_name=0)

if df.empty:
    raise ValueError("The Excel worksheet is empty.")

print("Original data loaded.")
print("Rows:", len(df))
print("Columns:", len(df.columns))


# ============================================================
# 4. STANDARDISE METADATA COLUMN NAMES
# ============================================================

timestamp_source = find_column(
    df.columns,
    ["Päivämäärä_aika", "Paivamaara_aika", "timestamp"],
    required=True
)

date_source = find_column(
    df.columns,
    ["Päivämäärä", "Paivamaara", "date"]
)

time_source = find_column(
    df.columns,
    ["Aika", "time"]
)

rename_columns = {
    timestamp_source: "timestamp"
}

if date_source is not None:
    rename_columns[date_source] = "date"

if time_source is not None:
    rename_columns[time_source] = "time"

df = df.rename(columns=rename_columns)

# Remove accidental whitespace from column names.
df.columns = [
    column.strip() if isinstance(column, str) else column
    for column in df.columns
]

if df.columns.duplicated().any():
    raise ValueError("Duplicate column names found after cleaning.")


# ============================================================
# 5. CONVERT TIMESTAMP TO DATETIME
# ============================================================

if pd.api.types.is_numeric_dtype(df["timestamp"]):

    # Excel date serial number conversion.
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        unit="D",
        origin="1899-12-30",
        errors="coerce"
    )

else:

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
        dayfirst=True
    )

if df["timestamp"].isna().any():
    raise ValueError("Invalid or missing timestamps found.")

df = df.sort_values("timestamp").reset_index(drop=True)

# There should be one row per hourly timestamp.
if df["timestamp"].duplicated().any():
    raise ValueError("Duplicate hourly timestamps found.")

# Timestamps should be on the exact hour.
off_hour = (
    df["timestamp"].dt.minute.ne(0)
    | df["timestamp"].dt.second.ne(0)
    | df["timestamp"].dt.microsecond.ne(0)
)

if off_hour.any():
    raise ValueError("Timestamps not aligned to hourly intervals.")


# ============================================================
# 6. IDENTIFY BICYCLE COUNTER COLUMNS
# ============================================================

metadata_columns = {"timestamp", "date", "time"}

counter_columns = [
    column
    for column in df.columns
    if column not in metadata_columns
]

if not counter_columns:
    raise ValueError("No bicycle counter columns found.")

print("\nNumber of bicycle counters:", len(counter_columns))

print("\nCounter locations:")
for counter in counter_columns:
    print(counter)


# ============================================================
# 7. CONVERT COUNTER VALUES TO NUMERIC
# ============================================================

for counter in counter_columns:

    values = df[counter].replace(
        r"^\s*$",
        pd.NA,
        regex=True
    )

    numeric_values = pd.to_numeric(
        values,
        errors="coerce"
    )

    invalid = values.notna() & numeric_values.isna()

    if invalid.any():
        raise ValueError(
            f"Non-numeric values found in counter: {counter}"
        )

    df[counter] = numeric_values

# Negative cyclist counts are not valid observations.
if (df[counter_columns] < 0).any().any():
    raise ValueError("Negative cyclist counts found.")


# ============================================================
# 8. CHECK SOURCE TIMESTAMP COVERAGE
# ============================================================

# Count the distinct hourly timestamps available on each date.
source_hours = (
    df.groupby(df["timestamp"].dt.normalize())["timestamp"]
    .nunique()
)

source_hours.index.name = "date"
source_hours.name = "expected_hours"

# Check for entire missing calendar dates.
calendar_dates = pd.date_range(
    start=df["timestamp"].min().normalize(),
    end=df["timestamp"].max().normalize(),
    freq="D"
)

missing_dates = calendar_dates.difference(source_hours.index)

if len(missing_dates) > 0:
    raise ValueError(
        f"Entire dates are missing: {missing_dates.tolist()[:20]}"
    )

# Check for gaps in the hourly source timeline.
timestamps = df["timestamp"].sort_values().reset_index(drop=True)

timestamp_gaps = pd.DataFrame({
    "previous_timestamp": timestamps.shift(1),
    "timestamp": timestamps
})

timestamp_gaps["gap_hours"] = (
    timestamp_gaps["timestamp"]
    - timestamp_gaps["previous_timestamp"]
).dt.total_seconds() / 3600

unusual_gaps = timestamp_gaps[
    timestamp_gaps["gap_hours"].notna()
    & timestamp_gaps["gap_hours"].ne(1)
]

print("\nSource timestamps per date:")
print(source_hours.value_counts().sort_index())

if not unusual_gaps.empty:
    print("\nNon-1-hour timestamp intervals:")
    print(unusual_gaps.to_string(index=False))


# ============================================================
# 9. CONVERT WIDE DATA TO LONG FORMAT
# ============================================================

df_long = df.melt(
    id_vars=["timestamp"],
    value_vars=counter_columns,
    var_name="counter",
    value_name="cyclist_count"
)
df_long["counter"] = df_long["counter"].astype(str).str.strip()

df_long["date"] = df_long["timestamp"].dt.normalize()


# ============================================================
# 10. AGGREGATE HOURLY COUNTS INTO DAILY COUNTS
# ============================================================

daily = (
    df_long
    .groupby(["date", "counter"], as_index=False)
    .agg(
        cyclist_count=(
            "cyclist_count",
            lambda values: values.sum(min_count=1)
        ),
        recorded_hours=(
            "cyclist_count",
            "count"
        )
    )
)

# Attach expected number of hourly observations for each date.
daily = daily.merge(
    source_hours.reset_index(),
    on="date",
    how="left",
    validate="many_to_one"
)

daily["recorded_hours"] = daily["recorded_hours"].astype(int)
daily["expected_hours"] = daily["expected_hours"].astype(int)

# A daily observation is complete only when every available
# hourly timestamp has a non-missing count for that counter.
daily["is_complete"] = (
    daily["recorded_hours"] == daily["expected_hours"]
)

# Incomplete daily totals must not be treated as full daily counts.
daily.loc[
    ~daily["is_complete"],
    "cyclist_count"
] = float("nan")


# ============================================================
# 11. FILTER WINTER MONTHS
# December, January, February and March
# ============================================================

daily = daily[
    daily["date"].dt.month.isin([12, 1, 2, 3])
].copy()


# ============================================================
# 12. CREATE WINTER SEASON IDENTIFIER
# ============================================================

# December 2024 and January-March 2025 belong to winter 2024-2025.

winter_start_year = (
    daily["date"].dt.year
    - (daily["date"].dt.month != 12).astype(int)
)

daily["winter_season"] = (
    winter_start_year.astype(str)
    + "-"
    + (winter_start_year + 1).astype(str)
)


# ============================================================
# 13. ADD CALENDAR FEATURES
# ============================================================

daily["month"] = daily["date"].dt.month

daily["day_of_week"] = (
    daily["date"].dt.day_of_week
)

daily["is_weekend"] = (
    daily["day_of_week"] >= 5
).astype(int)


# ============================================================
# 14. ORGANISE FINAL COLUMN ORDER
# ============================================================

daily = daily[
    [
        "date",
        "counter",
        "cyclist_count",
        "recorded_hours",
        "expected_hours",
        "is_complete",
        "winter_season",
        "month",
        "day_of_week",
        "is_weekend"
    ]
].sort_values(
    ["date", "counter"]
).reset_index(drop=True)


# ============================================================
# 15. SAVE DAILY WINTER CYCLING DATA
# ============================================================

output_file = OUTPUT_DIR / "daily_winter_cycling.csv"

daily.to_csv(
    output_file,
    index=False,
    encoding="utf-8"
)


# ============================================================
# 16. COMPLETENESS REPORT BY COUNTER
# ============================================================

counter_quality = (
    daily.groupby("counter")
    .agg(
        total_winter_days=("date", "size"),
        complete_days=("is_complete", "sum"),
        completeness_pct=("is_complete", "mean")
    )
    .reset_index()
)

counter_quality["incomplete_days"] = (
    counter_quality["total_winter_days"]
    - counter_quality["complete_days"]
)

counter_quality["completeness_pct"] = (
    counter_quality["completeness_pct"] * 100
).round(2)

counter_quality = counter_quality[
    [
        "counter",
        "total_winter_days",
        "complete_days",
        "incomplete_days",
        "completeness_pct"
    ]
].sort_values("completeness_pct")

counter_report_file = (
    OUTPUT_DIR / "winter_completeness_by_counter.csv"
)

counter_quality.to_csv(
    counter_report_file,
    index=False,
    encoding="utf-8"
)


# ============================================================
# 17. COMPLETENESS REPORT BY COUNTER AND WINTER SEASON
# ============================================================

winter_quality = (
    daily.pivot_table(
        index="counter",
        columns="winter_season",
        values="is_complete",
        aggfunc="mean"
    )
    * 100
).round(2)

winter_report_file = (
    OUTPUT_DIR / "winter_completeness_by_counter_and_season.csv"
)

winter_quality.to_csv(
    winter_report_file,
    encoding="utf-8"
)


# ============================================================
# 18. FINAL DATA QUALITY REPORT
# ============================================================

print("\n========== WINTER CYCLING DATA REPORT ==========")

print("\nSource date range:")
print(
    df["timestamp"].min(),
    "to",
    df["timestamp"].max()
)

print("\nSource hourly observations:")
print(len(df))

print("\nNumber of locations:")
print(daily["counter"].nunique())

print("\nDaily dataset dimensions:")
print(daily.shape)

print("\nWinter seasons:")
print(sorted(daily["winter_season"].unique()))

print("\nComplete daily observations:")
print(int(daily["is_complete"].sum()))

print("\nIncomplete daily observations:")
print(int((~daily["is_complete"]).sum()))

print("\nMissing daily cyclist counts:")
print(int(daily["cyclist_count"].isna().sum()))

print("\nOverall completeness:")
print(f"{daily['is_complete'].mean() * 100:.2f}%")

print("\nCompleteness by counter:")
print(
    counter_quality.to_string(index=False)
)

print("\nCompleteness by counter and winter season:")
print(
    winter_quality.to_string()
)

print("\nSaved files:")
print(output_file)
print(counter_report_file)
print(winter_report_file)

print("\n================================================")
