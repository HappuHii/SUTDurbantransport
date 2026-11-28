
"""
Merge daily winter cycling, socioeconomic and FMI weather data.

Input files:
    resources/data/interim/daily_winter_cycling_socioeconomic.csv
    resources/data/interim/fmi_daily_weather.csv

Output file:
    resources/data/processed/winter_cycling_complete_dataset.csv

Snowfall and rainfall estimation:
    Mean daily temperature <= 0°C:
        Precipitation is classified as estimated snowfall.

    Mean daily temperature > 0°C:
        Precipitation is classified as estimated rainfall.

Important:
    Snowfall and rainfall are estimates, not directly measured
    precipitation phases.
"""

from pathlib import Path

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[4]

INTERIM_DIR = ROOT / "resources" / "data" / "interim"
PROCESSED_DIR = ROOT / "resources" / "data" / "processed"

CYCLING_INPUT = (
    INTERIM_DIR / "daily_winter_cycling_socioeconomic.csv"
)

WEATHER_INPUT = (
    INTERIM_DIR / "fmi_daily_weather.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR / "winter_cycling_complete_dataset.csv"
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def require_columns(dataframe, required_columns, dataset_name):
    """
    Check that a dataframe contains all required columns.
    """

    missing = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing columns: {missing}\n"
            f"Available columns: {dataframe.columns.tolist()}"
        )


def standardize_date_column(dataframe, dataset_name):
    """
    Convert the date column into pandas datetime format
    and remove any time component.
    """

    if "date" not in dataframe.columns:
        raise ValueError(
            f"{dataset_name} does not contain a 'date' column."
        )

    dataframe["date"] = pd.to_datetime(
        dataframe["date"],
        errors="coerce"
    ).dt.normalize()

    invalid_dates = dataframe["date"].isna().sum()

    if invalid_dates > 0:
        raise ValueError(
            f"{dataset_name} contains {invalid_dates} "
            "invalid or missing dates."
        )

    return dataframe


# ============================================================
# LOAD CYCLING AND SOCIOECONOMIC DATA
# ============================================================

print("\nLoading cycling and socioeconomic data...")

if not CYCLING_INPUT.exists():
    raise FileNotFoundError(
        f"Cycling input file not found: {CYCLING_INPUT}"
    )

cycling = pd.read_csv(
    CYCLING_INPUT,
    encoding="utf-8-sig"
)

cycling = standardize_date_column(
    cycling,
    "Cycling dataset"
)

require_columns(
    cycling,
    [
        "date",
        "counter"
    ],
    "Cycling dataset"
)

original_cycling_rows = len(cycling)

print(f"Cycling observations: {original_cycling_rows:,}")
print(f"Counters: {cycling['counter'].nunique():,}")


# ============================================================
# LOAD FMI DAILY WEATHER DATA
# ============================================================

print("\nLoading FMI daily weather data...")

if not WEATHER_INPUT.exists():
    raise FileNotFoundError(
        f"Weather input file not found: {WEATHER_INPUT}\n"
        "Run standardize_weather_data.py first."
    )

weather = pd.read_csv(
    WEATHER_INPUT,
    encoding="utf-8-sig"
)

weather = standardize_date_column(
    weather,
    "Weather dataset"
)

# These columns are required to estimate precipitation type
# and merge the core weather variables.
require_columns(
    weather,
    [
        "date",
        "mean_temperature_c",
        "min_temperature_c",
        "max_temperature_c",
        "precipitation_mm",
        "snow_depth_cm"
    ],
    "Weather dataset"
)

print(f"Weather observations: {len(weather):,}")

print(
    "Weather date range:",
    weather["date"].min().date(),
    "to",
    weather["date"].max().date()
)


# ============================================================
# CONVERT WEATHER MEASUREMENTS TO NUMERIC
# ============================================================

numeric_weather_columns = [
    "mean_temperature_c",
    "min_temperature_c",
    "max_temperature_c",
    "precipitation_mm",
    "snow_depth_cm",
    "temperature_range_c"
]

for column in numeric_weather_columns:

    if column in weather.columns:

        weather[column] = pd.to_numeric(
            weather[column],
            errors="coerce"
        )


# ============================================================
# ESTIMATE SNOWFALL AND RAINFALL
# ============================================================

# Research assumption:
#
# Mean daily temperature <= 0°C:
#     All measured precipitation is classified as snowfall.
#
# Mean daily temperature > 0°C:
#     All measured precipitation is classified as rainfall.
#
# Snowfall is expressed in millimetres water equivalent (mm WE).
#
# These are estimates, not directly measured precipitation
# phases. The classification does not distinguish mixed
# precipitation, freezing rain or snowfall above 0°C.

print("\nEstimating snowfall and rainfall...")

valid_weather = (
    weather["mean_temperature_c"].notna()
    & weather["precipitation_mm"].notna()
)

# Initialise as missing. Missing temperature or precipitation
# must not be interpreted as zero precipitation.

weather["estimated_snowfall_mm_we"] = float("nan")
weather["estimated_rainfall_mm"] = float("nan")

# Mean temperature at or below 0°C: estimate snowfall.

snow_conditions = (
    valid_weather
    & (weather["mean_temperature_c"] <= 0)
)

weather.loc[
    snow_conditions,
    "estimated_snowfall_mm_we"
] = weather.loc[
    snow_conditions,
    "precipitation_mm"
]

weather.loc[
    snow_conditions,
    "estimated_rainfall_mm"
] = 0.0

# Mean temperature above 0°C: estimate rainfall.

rain_conditions = (
    valid_weather
    & (weather["mean_temperature_c"] > 0)
)

weather.loc[
    rain_conditions,
    "estimated_rainfall_mm"
] = weather.loc[
    rain_conditions,
    "precipitation_mm"
]

weather.loc[
    rain_conditions,
    "estimated_snowfall_mm_we"
] = 0.0

print(
    "Estimated snowfall observations:",
    weather["estimated_snowfall_mm_we"].notna().sum()
)

print(
    "Estimated rainfall observations:",
    weather["estimated_rainfall_mm"].notna().sum()
)


# ============================================================
# CHECK WEATHER DATA UNIQUENESS
# ============================================================

# The weather dataset should contain one observation per date.
# This is necessary for a many-to-one merge with cycling data.

duplicate_weather_dates = weather[
    weather["date"].duplicated(keep=False)
]

if not duplicate_weather_dates.empty:

    duplicate_examples = (
        duplicate_weather_dates["date"]
        .dt.strftime("%Y-%m-%d")
        .unique()[:10]
    )

    raise ValueError(
        "Weather dataset contains multiple observations "
        "for the same date. The merge cannot safely continue.\n"
        f"Example duplicate dates: {duplicate_examples.tolist()}"
    )

print("Weather date uniqueness check passed.")


# ============================================================
# PREPARE WEATHER COLUMNS FOR MERGING
# ============================================================

# Retain all available weather variables, including station
# information and FMI indicator columns, if present.

weather_columns = [
    column
    for column in weather.columns
    if column != "date"
]

weather_for_merge = weather[
    ["date"] + weather_columns
].copy()

# Avoid silently creating duplicate columns or suffixes.
overlapping_columns = (
    set(cycling.columns)
    & set(weather_columns)
)

if overlapping_columns:

    raise ValueError(
        "Cycling and weather datasets contain overlapping "
        "column names other than 'date': "
        f"{sorted(overlapping_columns)}\n"
        "Rename the conflicting columns before merging."
    )


# ============================================================
# MERGE CYCLING AND WEATHER DATA
# ============================================================

print("\nMerging cycling and weather data by date...")

merged = cycling.merge(
    weather_for_merge,
    on="date",
    how="left",
    validate="many_to_one",
    indicator="_weather_merge_status"
)

# Identify dates for which a weather observation was found.

merged["weather_data_available"] = (
    merged["_weather_merge_status"] == "both"
)

merged = merged.drop(
    columns=["_weather_merge_status"]
)

# Core weather completeness requires all three of the
# following variables to be present:
# mean temperature, precipitation and snow depth.

core_weather_columns = [
    "mean_temperature_c",
    "precipitation_mm",
    "snow_depth_cm"
]

merged["core_weather_complete"] = (
    merged[core_weather_columns]
    .notna()
    .all(axis=1)
)


# ============================================================
# VALIDATE MERGE
# ============================================================

print("\nValidating merged dataset...")

if len(merged) != original_cycling_rows:

    raise RuntimeError(
        "The merge changed the number of cycling observations. "
        f"Before: {original_cycling_rows:,}; "
        f"after: {len(merged):,}."
    )

if merged.duplicated(
    subset=["date", "counter"]
).any():

    raise RuntimeError(
        "Duplicate date-counter combinations were found "
        "after merging."
    )

print("Merge validation passed.")
print(f"Final observations: {len(merged):,}")
print(f"Final columns: {len(merged.columns):,}")
print(f"Unique counters: {merged['counter'].nunique():,}")


# ============================================================
# REPORT WEATHER COVERAGE
# ============================================================

print("\nWeather data coverage:")

weather_available = merged["weather_data_available"].sum()

core_weather_complete = merged["core_weather_complete"].sum()

print(
    f"Rows with a matching weather date: "
    f"{weather_available:,} "
    f"({weather_available / len(merged) * 100:.1f}%)"
)

print(
    f"Rows with complete core weather data: "
    f"{core_weather_complete:,} "
    f"({core_weather_complete / len(merged) * 100:.1f}%)"
)

print(
    f"Rows without matching weather data: "
    f"{(~merged['weather_data_available']).sum():,}"
)

print("\nWeather coverage by year:")

coverage_by_year = (
    merged
    .groupby(merged["date"].dt.year)
    .agg(
        cycling_rows=("date", "size"),
        weather_available=("weather_data_available", "sum"),
        core_weather_complete=("core_weather_complete", "sum")
    )
)

coverage_by_year["weather_coverage_pct"] = (
    coverage_by_year["weather_available"]
    / coverage_by_year["cycling_rows"]
    * 100
)

print(
    coverage_by_year.round(1).to_string()
)


# ============================================================
# REPORT MISSING WEATHER VALUES
# ============================================================

weather_columns_to_check = [
    "mean_temperature_c",
    "min_temperature_c",
    "max_temperature_c",
    "precipitation_mm",
    "snow_depth_cm",
    "estimated_snowfall_mm_we",
    "estimated_rainfall_mm"
]

print("\nMissing weather values:")

for column in weather_columns_to_check:

    if column in merged.columns:

        missing_count = merged[column].isna().sum()

        missing_percentage = (
            missing_count / len(merged) * 100
        )

        print(
            f"{column}: "
            f"{missing_count:,} "
            f"({missing_percentage:.1f}%)"
        )


# ============================================================
# SAVE FINAL DATASET
# ============================================================

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

merged.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nFinal dataset successfully saved.")

print(f"Output file: {OUTPUT_FILE}")
print(f"Rows: {len(merged):,}")
print(f"Columns: {len(merged.columns):,}")

print("\nProcessing completed successfully.")
