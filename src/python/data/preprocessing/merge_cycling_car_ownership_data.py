
"""
Merge daily winter cycling, income, population and car ownership.

Inputs:
    resources/data/interim/
        daily_winter_cycling_income_population.csv

        counter_neighborhood_car_ownership_by_year.csv

Output:
    resources/data/interim/
        daily_winter_cycling_socioeconomic.csv

Car ownership is available for:
    2015, 2017, 2020, 2022

No interpolation is performed for missing years.
"""

from pathlib import Path
import re
import unicodedata

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[4]

INTERIM_DIR = (
    ROOT / "resources" / "data" / "interim"
)

BASE_FILE = (
    INTERIM_DIR / "daily_winter_cycling_income_population.csv"
)

CAR_FILE = (
    INTERIM_DIR / "counter_neighborhood_car_ownership_by_year.csv"
)

OUTPUT_FILE = (
    INTERIM_DIR / "daily_winter_cycling_socioeconomic.csv"
)

INTERIM_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_CAR_YEARS = [2015, 2017, 2020, 2022]


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def normalise_counter(value):
    """Standardise counter identifiers for matching."""

    value = str(value).strip().casefold()

    # Repair common encoding issues.
    for _ in range(2):
        if "Ã" not in value and "Â" not in value:
            break

        try:
            value = value.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            break

    value = unicodedata.normalize("NFKD", value)

    value = "".join(
        character
        for character in value
        if not unicodedata.combining(character)
    )

    return re.sub(r"[^a-z0-9]", "", value)


def require_columns(df, columns, dataset_name):
    """Validate required columns."""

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
# 3. LOAD BASE DATASET
# ============================================================

print("\nLoading cycling, income and population data...")

if not BASE_FILE.exists():
    raise FileNotFoundError(BASE_FILE)

base = pd.read_csv(
    BASE_FILE,
    encoding="utf-8",
    dtype={
        "counter": str,
        "own_postal_code": str
    },
    parse_dates=["date"]
)

require_columns(
    base,
    [
        "date",
        "year",
        "winter_season",
        "counter",
        "cyclist_count",
        "own_postal_code",
        "own_median_income_eur",
        "local_mean_income_eur",
        "local_population",
        "local_population_density",
        "is_complete"
    ],
    "Cycling and socioeconomic dataset"
)

base["counter_key"] = base["counter"].apply(
    normalise_counter
)

base["year"] = pd.to_numeric(
    base["year"],
    errors="raise"
).astype(int)

if base.duplicated(["date", "counter_key"]).any():
    raise ValueError(
        "Duplicate date/counter observations found."
    )

print("Base observations:", len(base))
print("Counters:", base["counter"].nunique())


# ============================================================
# 4. LOAD NEIGHBOURHOOD CAR OWNERSHIP
# ============================================================

print("\nLoading neighbourhood car-ownership data...")

if not CAR_FILE.exists():
    raise FileNotFoundError(CAR_FILE)

car = pd.read_csv(
    CAR_FILE,
    encoding="utf-8",
    dtype={"counter": str}
)

require_columns(
    car,
    [
        "counter",
        "year",
        "own_statistical_area_code",
        "own_car_owning_household_share_pct",
        "adjacent_car_owning_household_share_pct",
        "local_car_owning_household_share_pct",
        "local_car_free_household_share_pct",
        "local_total_households",
        "local_total_persons"
    ],
    "Neighbourhood car-ownership dataset"
)

car["counter_key"] = car["counter"].apply(
    normalise_counter
)

car["year"] = pd.to_numeric(
    car["year"],
    errors="raise"
).astype(int)

if car.duplicated(["counter_key", "year"]).any():
    raise ValueError(
        "Duplicate counter/year car-ownership observations found."
    )

actual_years = sorted(car["year"].unique())

if actual_years != EXPECTED_CAR_YEARS:
    raise ValueError(
        f"Unexpected car ownership years: {actual_years}"
    )

print("Car-ownership observations:", len(car))
print("Car-ownership years:", actual_years)


# ============================================================
# 5. VALIDATE COUNTER IDENTIFIERS
# ============================================================

print("\nChecking counter identifiers...")

base_counters = set(base["counter_key"].unique())
car_counters = set(car["counter_key"].unique())

missing_counters = base_counters - car_counters

if missing_counters:
    raise ValueError(
        "Counters missing from car-ownership data: "
        f"{missing_counters}"
    )

if base_counters != car_counters:
    raise ValueError(
        "Counter identifiers do not match exactly."
    )

print("All 21 counters matched.")


# ============================================================
# 6. SELECT CAR OWNERSHIP VARIABLES
# ============================================================

car_columns = [
    "counter_key",
    "year",
    "own_statistical_area_code",
    "own_statistical_area_name",

    "own_total_households",
    "own_total_persons",
    "own_households_with_any_car",
    "own_households_without_car",
    "own_car_owning_household_share_pct",
    "own_car_free_household_share_pct",

    "adjacent_total_households",
    "adjacent_total_persons",
    "adjacent_households_with_any_car",
    "adjacent_households_without_car",
    "adjacent_car_owning_household_share_pct",
    "adjacent_car_free_household_share_pct",

    "local_total_households",
    "local_total_persons",
    "local_households_with_any_car",
    "local_households_without_car",
    "local_car_owning_household_share_pct",
    "local_car_free_household_share_pct",

    "local_one_car_household_share_pct",
    "local_two_plus_car_household_share_pct",
    "local_under18_household_share_pct",

    "adjacent_statistical_area_count",
    "local_statistical_area_count"
]

car_columns = [
    column
    for column in car_columns
    if column in car.columns
]

car_for_merge = car[car_columns].copy()


# ============================================================
# 7. MERGE CAR OWNERSHIP
# ============================================================

print("\nMerging car ownership with daily cycling data...")

merged = base.merge(
    car_for_merge,
    on=["counter_key", "year"],
    how="left",
    validate="many_to_one",
    indicator=True
)

merged["car_ownership_data_available"] = (
    merged["_merge"] == "both"
)

merged = merged.drop(columns="_merge")


# ============================================================
# 8. VALIDATE AVAILABLE OBSERVATION YEARS
# ============================================================

print("\nChecking car-ownership coverage...")

available_years = set(EXPECTED_CAR_YEARS)

expected_car_observations = (
    merged["year"].isin(available_years)
)

missing_expected = merged[
    expected_car_observations
    & ~merged["car_ownership_data_available"]
]

if not missing_expected.empty:
    raise ValueError(
        "Some observations in car-ownership years "
        "could not be matched."
    )

# Outside the four source years, car ownership remains missing.
print(
    "Years without car-ownership data:",
    sorted(
        set(merged["year"].unique())
        - available_years
    )
)


# ============================================================
# 9. REORDER FINAL COLUMNS
# ============================================================

preferred_columns = [
    "date",
    "year",
    "winter_season",
    "counter",
    "own_postal_code",
    "cyclist_count",

    # Cycling data quality
    "recorded_hours",
    "expected_hours",
    "is_complete",

    # Calendar variables
    "month",
    "day_of_week",
    "is_weekend",

    # Income
    "own_median_income_eur",
    "adjacent_mean_income_eur",
    "adjacent_median_income_eur",
    "local_mean_income_eur",
    "local_median_income_eur",

    # Population
    "own_population",
    "adjacent_population",
    "local_population",
    "own_population_density",
    "adjacent_population_density",
    "local_population_density",

    # Car ownership
    "own_statistical_area_code",
    "own_statistical_area_name",
    "local_total_households",
    "local_total_persons",
    "local_households_with_any_car",
    "local_households_without_car",
    "local_car_owning_household_share_pct",
    "local_car_free_household_share_pct",
    "local_one_car_household_share_pct",
    "local_two_plus_car_household_share_pct",

    # Availability indicators
    "income_data_available",
    "population_data_available",
    "car_ownership_data_available"
]

final_columns = [
    column
    for column in preferred_columns
    if column in merged.columns
]

merged = merged[final_columns].copy()

merged = merged.sort_values(
    ["date", "counter"]
).reset_index(drop=True)


# ============================================================
# 10. VALIDATE FINAL DATASET
# ============================================================

if len(merged) != len(base):
    raise ValueError(
        "Number of rows changed during the merge."
    )

if merged.duplicated(["date", "counter"]).any():
    raise ValueError(
        "Duplicate date/counter observations after merging."
    )

if (
    merged.loc[
        expected_car_observations,
        "car_ownership_data_available"
    ].isna().any()
):
    raise ValueError(
        "Unexpected missing car-ownership availability flags."
    )


# ============================================================
# 11. SAVE INTEGRATED DATASET
# ============================================================

merged.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8"
)


# ============================================================
# 12. DATA QUALITY REPORT
# ============================================================

print("\n========== SOCIOECONOMIC DATA INTEGRATION REPORT ==========")

print("\nFinal dataset dimensions:")
print(merged.shape)

print("\nCounters:")
print(merged["counter"].nunique())

print("\nDate range:")
print(
    merged["date"].min(),
    "to",
    merged["date"].max()
)

print("\nCar-ownership data availability:")
print(
    merged["car_ownership_data_available"].value_counts()
)

print("\nIncome availability:")
print(
    merged["income_data_available"].value_counts()
)

print("\nPopulation availability:")
print(
    merged["population_data_available"].value_counts()
)

print("\nCar ownership coverage by year:")

coverage = (
    merged.groupby("year")
    .agg(
        observations=("counter", "size"),
        car_ownership_available=(
            "car_ownership_data_available",
            "sum"
        )
    )
)

coverage["coverage_pct"] = (
    coverage["car_ownership_available"]
    / coverage["observations"]
    * 100
)

print(coverage.round(2).to_string())

print("\nLocal car-ownership rate summary:")

print(
    merged["local_car_owning_household_share_pct"]
    .describe()
    .round(2)
)

print("\nExample observations:")
print(merged.head(10).to_string(index=False))

print("\nSaved integrated dataset:")
print(OUTPUT_FILE)

print("\n===========================================================")
