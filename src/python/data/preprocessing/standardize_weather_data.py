
"""
Standardise Helsinki daily weather observations from FMI.

Input:
    resources/data/raw/weather/Helsinki_weather_data_from_2014.csv

Output:
    resources/data/interim/fmi_daily_weather.csv
"""

from pathlib import Path
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[4]

INPUT_FILE = (
    ROOT / "resources" / "data" / "raw"
    / "weather"
    / "Helsinki_weather_data_from_2014.csv"
)

OUTPUT_DIR = ROOT / "resources" / "data" / "interim"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "fmi_daily_weather.csv"


# ============================================================
# 2. HELPER FUNCTION
# ============================================================

def convert_to_numeric(series):
    """Convert Finnish CSV numeric values to numbers.

    A dash represents a missing observation.
    """

    series = (
        series.astype("string")
        .str.strip()
        .replace({"-": pd.NA, "": pd.NA})
    )

    return pd.to_numeric(series, errors="coerce")


# ============================================================
# 3. LOAD ORIGINAL WEATHER DATA
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Weather file not found: {INPUT_FILE}"
    )

df = pd.read_csv(
    INPUT_FILE,
    encoding="utf-8-sig",
    dtype=str
)

df.columns = df.columns.str.strip()

print("Weather data loaded.")
print("Original dimensions:", df.shape)


# ============================================================
# 4. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Havaintoasema",
    "Vuosi",
    "Kuukausi",
    "Päivä",
    "Aika [Paikallinen aika]",
    "Sademäärä [mm]",
    "Lumensyvyys [cm]",
    "Ilman keskilämpötila [°C]",
    "Ylin lämpötila [°C]",
    "Alin lämpötila [°C]"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing expected weather columns: {missing_columns}"
    )


# ============================================================
# 5. CREATE DATE COLUMN
# ============================================================

df["date"] = pd.to_datetime(
    {
        "year": pd.to_numeric(df["Vuosi"], errors="coerce"),
        "month": pd.to_numeric(df["Kuukausi"], errors="coerce"),
        "day": pd.to_numeric(df["Päivä"], errors="coerce")
    },
    errors="coerce"
)

if df["date"].isna().any():
    raise ValueError("Invalid dates found in weather data.")

if df["date"].duplicated().any():
    raise ValueError("Duplicate daily weather observations found.")


# ============================================================
# 6. STANDARDISE COLUMN NAMES
# ============================================================

weather = pd.DataFrame()

weather["date"] = df["date"]

weather["station"] = df["Havaintoasema"].str.strip()

weather["observation_time_local"] = (
    df["Aika [Paikallinen aika]"].str.strip()
)


# ============================================================
# 7. CONVERT WEATHER VARIABLES TO NUMERIC
# ============================================================

precipitation_raw = convert_to_numeric(
    df["Sademäärä [mm]"]
)

snow_depth_raw = convert_to_numeric(
    df["Lumensyvyys [cm]"]
)

weather["mean_temperature_c"] = convert_to_numeric(
    df["Ilman keskilämpötila [°C]"]
)

weather["max_temperature_c"] = convert_to_numeric(
    df["Ylin lämpötila [°C]"]
)

weather["min_temperature_c"] = convert_to_numeric(
    df["Alin lämpötila [°C]"]
)


# ============================================================
# 8. HANDLE PRECIPITATION VALUES
# ============================================================

# FMI convention:
# -1 = no precipitation
#  0 = precipitation below 0.1 mm
# "-" = missing observation

weather["precipitation_mm"] = precipitation_raw.mask(
    precipitation_raw == -1,
    0
)

# Preserve information about the original observation codes.
weather["no_precipitation"] = (
    precipitation_raw.eq(-1)
    .astype("boolean")
    .where(precipitation_raw.notna())
)

weather["precipitation_trace"] = (
    precipitation_raw.eq(0)
    .astype("boolean")
    .where(precipitation_raw.notna())
)


# ============================================================
# 9. HANDLE SNOW DEPTH VALUES
# ============================================================

# FMI convention:
# -1 = no snow
#  0 = no snow at the station, but snow in surrounding open areas
#  >0 = measured snow depth in centimetres
# "-" = missing observation

weather["snow_depth_cm"] = snow_depth_raw.mask(
    snow_depth_raw == -1,
    0
)

weather["no_snow"] = (
    snow_depth_raw.eq(-1)
    .astype("boolean")
    .where(snow_depth_raw.notna())
)

weather["snow_nearby_but_not_at_station"] = (
    snow_depth_raw.eq(0)
    .astype("boolean")
    .where(snow_depth_raw.notna())
)


# ============================================================
# 10. TEMPERATURE RANGE
# ============================================================

weather["temperature_range_c"] = (
    weather["max_temperature_c"]
    - weather["min_temperature_c"]
)


# ============================================================
# 11. REMOVE UNUSED FULLY MISSING VARIABLES
# ============================================================

# The original ground minimum temperature column contains
# no observations in this particular file.

if "Maanpintaminimi [°C]" in df.columns:

    ground_minimum = convert_to_numeric(
        df["Maanpintaminimi [°C]"]
    )

    if ground_minimum.notna().any():
        weather["ground_minimum_temperature_c"] = (
            ground_minimum
        )


# ============================================================
# 12. SORT AND ORGANISE DATA
# ============================================================

weather = weather.sort_values("date").reset_index(drop=True)


# ============================================================
# 13. CHECK DATE COVERAGE
# ============================================================

expected_dates = pd.date_range(
    start=weather["date"].min(),
    end=weather["date"].max(),
    freq="D"
)

missing_dates = expected_dates.difference(
    pd.DatetimeIndex(weather["date"])
)

print("\nDate coverage:")
print("Start:", weather["date"].min())
print("End:", weather["date"].max())
print("Number of observations:", len(weather))
print("Missing calendar dates:", len(missing_dates))

if len(missing_dates) > 0:
    print("Missing dates:", missing_dates.tolist())


# ============================================================
# 14. SAVE CLEANED WEATHER DATA
# ============================================================

weather.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8"
)


# ============================================================
# ESTIMATE SNOWFALL AND RAINFALL FROM TEMPERATURE
# ============================================================

# Assumption:
# Mean daily temperature <= 0°C:
#     All precipitation is classified as estimated snowfall.
#
# Mean daily temperature > 0°C:
#     All precipitation is classified as estimated rainfall.
#
# These are proxies, not directly measured precipitation phases.

valid_weather = (
    weather["precipitation_mm"].notna()
    & weather["mean_temperature_c"].notna()
)

# Initialise as missing when weather information is incomplete
weather["estimated_snowfall_mm_we"] = pd.Series(
    pd.NA, index=weather.index, dtype="Float64"
)

weather["estimated_rainfall_mm"] = pd.Series(
    pd.NA, index=weather.index, dtype="Float64"
)

# Temperature at or below zero: estimate snowfall
snow_conditions = (
    valid_weather
    & (weather["mean_temperature_c"] <= 0)
)

weather.loc[
    snow_conditions,
    "estimated_snowfall_mm_we"
] = weather.loc[snow_conditions, "precipitation_mm"]

weather.loc[
    snow_conditions,
    "estimated_rainfall_mm"
] = 0.0

# Temperature above zero: estimate rainfall
rain_conditions = (
    valid_weather
    & (weather["mean_temperature_c"] > 0)
)

weather.loc[
    rain_conditions,
    "estimated_rainfall_mm"
] = weather.loc[rain_conditions, "precipitation_mm"]

weather.loc[
    rain_conditions,
    "estimated_snowfall_mm_we"
] = 0.0


# ============================================================
# 15. DATA QUALITY REPORT
# ============================================================

print("\n========== WEATHER DATA QUALITY REPORT ==========")

print("\nWeather station:")
print(weather["station"].unique())

print("\nDataset dimensions:")
print(weather.shape)

print("\nMissing observations:")
print(
    weather[
        [
            "precipitation_mm",
            "snow_depth_cm",
            "mean_temperature_c",
            "max_temperature_c",
            "min_temperature_c"
        ]
    ].isna().sum()
)

print("\nWeather variable averages:")
print(
    weather[
        [
            "precipitation_mm",
            "snow_depth_cm",
            "mean_temperature_c",
            "max_temperature_c",
            "min_temperature_c"
        ]
    ].describe().round(2)
)

print("\nWinter month observations:")
print(
    weather[
        weather["date"].dt.month.isin([12, 1, 2, 3])
    ].shape[0]
)

print("\nOriginal precipitation codes:")
print(precipitation_raw.value_counts().head(10))

print("\nOriginal snow depth codes:")
print(snow_depth_raw.value_counts().head(10))

print("\nSaved to:")
print(OUTPUT_FILE)

print("\n=================================================")
