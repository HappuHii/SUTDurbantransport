
"""
Merge daily weather with cycling and socioeconomic data.

Inputs:
    resources/data/interim/
        daily_winter_cycling_socioeconomic.csv

        fmi_daily_weather.csv

Output:
    resources/data/processed/
        winter_cycling_complete_dataset.csv

Matching:
    Calendar date

Weather source:
    Helsinki Kaisaniemi, FMI

Important:
    All cycling observations are retained.
    Missing weather dates remain missing.
    No interpolation is performed.
"""

from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[4]

INTERIM_DIR = (
    ROOT / "resources" / "data" / "interim"
)

PROCESSED_DIR = (
    ROOT / "resources" / "data" / "processed"
)

CYCLING_FILE = (
    INTERIM_DIR / "daily_winter_cycling_socioeconomic.csv"
)

WEATHER_FILE = (
    INTERIM_DIR / "fmi_daily_weather.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR / "winter_cycling_complete_dataset.csv"
)

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. HELPER FUNCTION
# ============================================================

def require_columns(df, columns, dataset_name):

    missing = [
        column
        for column in columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing columns: {missing}"
        )


# ============================================================
# 3. LOAD CYCLING AND SOCIOECONOMIC DATA
# ============================================================

print("\nLoading cycling and socioeconomic data...")

if not CYCLING_FILE.exists():
    raise FileNotFoundError(CYCLING_FILE)

cycling = pd.read_csv(
    CYCLING_FILE,
    encoding="utf-8",
    dtype={"counter": str},
    parse_dates=["date"]
)

require_columns(
    cycling,
    [
        "date",
        "year",
        "counter",
        "cyclist_count",
        "is_complete",
        "local_mean_income_eur",
        "local_population",
        "local_population_density",
        "local_car_owning_household_share_pct"
    ],
    "Cycling socioeconomic dataset"
)

cycling["date"] = pd.to_datetime(
    cycling["date"]
).dt.normalize()

if cycling.duplicated(["date", "counter"]).any():
    raise ValueError(
        "Duplicate date/counter observations found."
    )

print("Cycling observations:", len(cycling))
print("Counters:", cycling["counter"].nunique())


# ============================================================
# 4. LOAD WEATHER DATA
# ============================================================

print("\nLoading FMI daily weather data...")

if not WEATHER_FILE.exists():
    raise FileNotFoundError(
        f"Weather dataset not found: {WEATHER_FILE}"
    )

weather = pd.read_csv(
    WEATHER_FILE,
    encoding="utf-8",
    parse_dates=["date"]
)

require_columns(
    weather,
    [
        "date",
        "mean_temperature_c",
        "min_temperature_c",
        "max_temperature_c",
        "precipitation_mm",
        "snow_depth_cm",
        "estimated_snowfall_mm_we",
        "estimated_rainfall_mm"
    ],
    "Weather dataset"
)

weather["date"] = pd.to_datetime(
    weather["date"]
).dt.normalize()

# Weather data must contain one observation per date.
if weather["date"].duplicated().any():

    duplicates = weather[
        weather["date"].duplicated(keep=False)
    ]

    raise ValueError(
        "Duplicate daily weather dates found:\n"
        + duplicates.to_string(index=False)
    )

# Convert weather variables to numeric.
weather_columns = [
    "mean_temperature_c",
    "min_temperature_c",
    "max_temperature_c",
    "precipitation_mm",
    "snow_depth_cm",
    "estimated_snowfall_mm_we",
    "estimated_rainfall_mm",
    "temperature_range_c"
]

for column in weather_columns:

    if column in weather.columns:

        weather[column] = pd.to_numeric(
            weather[column],
            errors="coerce"
        )

print("Weather observations:", len(weather))
print(
    "Weather date range:",
    weather["date"].min(),
    "to",
    weather["date"].max()
)


# ============================================================
# 5. SELECT WEATHER VARIABLES
# ============================================================

weather_columns_to_merge = [
    "date",
    "station",
    "observation_time_local",
    "mean_temperature_c",
    "min_temperature_c",
    "max_temperature_c",
    "temperature_range_c",
    "precipitation_mm",
    "snow_depth_cm",
    "estimated_snowfall_mm_we",
    "estimated_rainfall_mm",
    "no_precipitation",
    "precipitation_trace",
    "no_snow",
    "snow_nearby_but_not_at_station"
]

weather_columns_to_merge = [
    column
    for column in weather_columns_to_merge
    if column in weather.columns
]

weather = weather[
    weather_columns_to_merge
].copy()


# ============================================================
# 6. MERGE WEATHER WITH CYCLING DATA
# ============================================================

print("\nMerging weather and cycling data...")

merged = cycling.merge(
    weather,
    on="date",
    how="left",
    validate="many_to_one",
    indicator=True
)

merged["weather_data_available"] = (
    merged["_merge"] == "both"
)

merged = merged.drop(columns="_merge")


# ============================================================
# 7. CHECK WEATHER COVERAGE
# ============================================================

print("\nChecking weather coverage...")

merged["weather_data_available"] = (
    merged["weather_data_available"].astype(bool)
)

weather_missing = merged[
    ~merged["weather_data_available"]
]

print(
    "Observations with weather:",
    merged["weather_data_available"].sum()
)

print(
    "Observations without weather:",
    len(weather_missing)
)

if not weather_missing.empty:

    print("\nDates without weather:")
    print(
        weather_missing["date"]
        .drop_duplicates()
        .sort_values()
        .to_list()[:30]
    )


# ============================================================
# 8. CHECK INDIVIDUAL WEATHER VARIABLES
# ============================================================

print("\nMissing weather variables:")

weather_check_columns = [
    "mean_temperature_c",
    "min_temperature_c",
    "max_temperature_c",
    "precipitation_mm",
    "snow_depth_cm",
    "estimated_snowfall_mm_we",
    "estimated_rainfall_mm"
]

available_check_columns = [
    column
    for column in weather_check_columns
    if column in merged.columns
]

print(
    merged[available_check_columns]
    .isna()
    .sum()
)


# ============================================================
# 9. DEFINE ANALYSIS AVAILABILITY FLAGS
# ============================================================

# A complete weather record requires the main weather
# variables to be present. Individual variables remain
# separately available for more flexible analysis.

core_weather_variables = [
    "mean_temperature_c",
    "precipitation_mm",
    "snow_depth_cm"
]

merged["core_weather_complete"] = (
    merged[core_weather_variables]
    .notna()
    .all(axis=1)
)


# ============================================================
# 10. VALIDATE FINAL DATASET
# ============================================================

if len(merged) != len(cycling):
    raise ValueError(
        "Cycling row count changed during weather merge."
    )

if merged.duplicated(["date", "counter"]).any():
    raise ValueError(
        "Duplicate date/counter records found after merging."
    )

# We expect the first three months of 2014 to be missing
# weather because the uploaded weather dataset starts
# on 1 December 2014.

print("\nWeather availability by year:")

coverage = (
    merged.groupby("year")
    .agg(
        observations=("counter", "size"),
        weather_available=("weather_data_available", "sum"),
        weather_complete=("core_weather_complete", "sum")
    )
)

coverage["weather_coverage_pct"] = (
    coverage["weather_available"]
    / coverage["observations"]
    * 100
)

print(coverage.round(2).to_string())


# ============================================================
# 11. SAVE FINAL INTEGRATED DATASET
# ============================================================

merged = merged.sort_values(
    ["date", "counter"]
).reset_index(drop=True)

merged.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8"
)


# ============================================================
# 12. FINAL DATA QUALITY REPORT
# ============================================================

print("\n========== FINAL WINTER CYCLING DATA REPORT ==========")

print("\nFinal dataset dimensions:")
print(merged.shape)

print("\nCycling counters:")
print(merged["counter"].nunique())

print("\nDate range:")
print(
    merged["date"].min(),
    "to",
    merged["date"].max()
)

print("\nWeather data available:")
print(merged["weather_data_available"].sum())

print("\nComplete core weather observations:")
print(merged["core_weather_complete"].sum())

print("\nMissing temperature:")
print(merged["mean_temperature_c"].isna().sum())

print("\nMissing precipitation:")
print(merged["precipitation_mm"].isna().sum())

print("\nMissing snow depth:")
print(merged["snow_depth_cm"].isna().sum())

print("\nMissing cyclist counts:")
print(merged["cyclist_count"].isna().sum())

print("\nMissing income:")
print(merged["local_mean_income_eur"].isna().sum())

print("\nMissing population:")
print(merged["local_population"].isna().sum())

print("\nMissing car ownership:")
print(
    merged[
        "local_car_owning_household_share_pct"
    ].isna().sum()
)

print("\nSaved final dataset:")
print(OUTPUT_FILE)

print("\n======================================================")
