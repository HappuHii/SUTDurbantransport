
"""
Merge daily winter cycling, neighbourhood income and population data.

Inputs:
    resources/data/interim/daily_winter_cycling_income.csv

    resources/data/interim/
        counter_neighborhood_population_by_year.csv

Output:
    resources/data/interim/
        daily_winter_cycling_income_population.csv

Matching:
    Bicycle counter + calendar year

Population variables:
    own_population
    adjacent_population
    local_population
    own_area_km2
    adjacent_area_km2
    local_area_km2
    own_population_density
    adjacent_population_density
    local_population_density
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

CYCLING_INCOME_FILE = (
    INTERIM_DIR / "daily_winter_cycling_income.csv"
)

POPULATION_FILE = (
    INTERIM_DIR / "counter_neighborhood_population_by_year.csv"
)

OUTPUT_FILE = (
    INTERIM_DIR / "daily_winter_cycling_income_population.csv"
)

INTERIM_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def repair_encoding(value):
    """Repair common UTF-8/Windows-1252 encoding errors."""

    if not isinstance(value, str):
        return value

    for _ in range(2):

        if "Ã" not in value and "Â" not in value:
            break

        try:
            repaired = value.encode("cp1252").decode("utf-8")

            if repaired == value:
                break

            value = repaired

        except (UnicodeEncodeError, UnicodeDecodeError):
            break

    return value


def normalise_counter(value):
    """
    Generate a consistent matching key for counter names.

    Handles:
        Finnish characters
        Accents
        Common encoding errors
        Different punctuation
        Extra whitespace
    """

    value = repair_encoding(str(value))
    value = value.strip().casefold()

    value = unicodedata.normalize("NFKD", value)

    value = "".join(
        character
        for character in value
        if not unicodedata.combining(character)
    )

    value = re.sub(r"[^a-z0-9]", "", value)

    return value


def normalise_postal_code(value):
    """Preserve Finnish postal codes as five-character strings."""

    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    if value.isdigit() and len(value) <= 5:
        return value.zfill(5)

    return None


def require_columns(df, columns, dataset_name):
    """Check that required columns exist."""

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
# 3. LOAD CYCLING + INCOME DATA
# ============================================================

print("\nLoading cycling and income dataset...")

if not CYCLING_INCOME_FILE.exists():
    raise FileNotFoundError(CYCLING_INCOME_FILE)

cycling = pd.read_csv(
    CYCLING_INCOME_FILE,
    encoding="utf-8",
    dtype={
        "counter": str,
        "own_postal_code": str
    },
    parse_dates=["date"]
)

require_columns(
    cycling,
    [
        "date",
        "year",
        "counter",
        "own_postal_code",
        "cyclist_count",
        "own_median_income_eur",
        "adjacent_mean_income_eur",
        "local_mean_income_eur",
        "income_data_available"
    ],
    "Cycling-income dataset"
)

cycling["counter"] = (
    cycling["counter"]
    .str.strip()
    .apply(repair_encoding)
)

cycling["counter_key"] = (
    cycling["counter"].apply(normalise_counter)
)

cycling["year"] = pd.to_numeric(
    cycling["year"],
    errors="raise"
).astype(int)

cycling["own_postal_code"] = (
    cycling["own_postal_code"]
    .apply(normalise_postal_code)
)

print("Cycling observations:", len(cycling))
print("Counters:", cycling["counter"].nunique())

print(
    "Date range:",
    cycling["date"].min(),
    "to",
    cycling["date"].max()
)


# ============================================================
# 4. LOAD NEIGHBOURHOOD POPULATION DATA
# ============================================================

print("\nLoading neighbourhood population data...")

if not POPULATION_FILE.exists():
    raise FileNotFoundError(POPULATION_FILE)

population = pd.read_csv(
    POPULATION_FILE,
    encoding="utf-8",
    dtype={
        "counter": str,
        "own_postal_code": str
    }
)

require_columns(
    population,
    [
        "counter",
        "year",
        "own_postal_code",
        "own_population",
        "adjacent_population",
        "local_population",
        "own_area_km2",
        "adjacent_area_km2",
        "local_area_km2",
        "own_population_density",
        "adjacent_population_density",
        "local_population_density"
    ],
    "Neighbourhood population dataset"
)

population["counter"] = (
    population["counter"]
    .str.strip()
    .apply(repair_encoding)
)

population["counter_key"] = (
    population["counter"].apply(normalise_counter)
)

population["year"] = pd.to_numeric(
    population["year"],
    errors="raise"
).astype(int)

population["own_postal_code"] = (
    population["own_postal_code"]
    .apply(normalise_postal_code)
)

population_variables = [
    "own_population",
    "adjacent_population",
    "local_population",
    "own_area_km2",
    "adjacent_area_km2",
    "local_area_km2",
    "own_population_density",
    "adjacent_population_density",
    "local_population_density"
]

for column in population_variables:

    population[column] = pd.to_numeric(
        population[column],
        errors="coerce"
    )

print("Population observations:", len(population))
print("Population counters:", population["counter"].nunique())
print("Population years:", sorted(population["year"].unique()))


# ============================================================
# 5. VALIDATE COUNTER MATCHING
# ============================================================

cycling_counters = set(
    cycling["counter_key"].unique()
)

population_counters = set(
    population["counter_key"].unique()
)

unmatched_counters = (
    cycling_counters - population_counters
)

if unmatched_counters:
    raise ValueError(
        "Some cycling counters have no matching population records.\n"
        f"Unmatched counter keys: {unmatched_counters}"
    )

if population.duplicated(
    ["counter_key", "year"]
).any():
    raise ValueError(
        "Duplicate counter/year observations in population data."
    )

print("\nAll cycling counters have matching population records.")



# ============================================================
# 6. VALIDATE POSTAL-CODE CONSISTENCY
# ============================================================

print("\nChecking postal-code consistency...")

def create_postal_mapping(df, dataset_name):

    # Keep only the relevant identifiers.
    result = df[
        ["counter_key", "counter", "own_postal_code"]
    ].copy()

    # Standardise postal codes.
    result["own_postal_code"] = (
        result["own_postal_code"]
        .astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
    )

    # Check that every counter has exactly one postal code.
    postal_counts = (
        result.groupby("counter_key")["own_postal_code"]
        .nunique()
    )

    conflicting_counters = postal_counts[
        postal_counts != 1
    ].index

    if len(conflicting_counters) > 0:

        details = result[
            result["counter_key"].isin(conflicting_counters)
        ].drop_duplicates().sort_values("counter_key")

        raise ValueError(
            f"Multiple or missing postal-code assignments "
            f"in {dataset_name}:\n"
            f"{details.to_string(index=False)}"
        )

    # Reduce the dataset to one row per counter.
    result = result.drop_duplicates(
        subset=["counter_key"]
    )

    return result


# Create one postal-code record per counter.
cycling_postal = create_postal_mapping(
    cycling,
    "cycling dataset"
)

population_postal = create_postal_mapping(
    population,
    "population dataset"
)

# Compare postal-code assignments.
postal_check = cycling_postal.merge(
    population_postal,
    on="counter_key",
    how="outer",
    suffixes=("_cycling", "_population"),
    validate="one_to_one",
    indicator=True
)

# Ensure every counter exists in both datasets.
unmatched_postal = postal_check[
    postal_check["_merge"] != "both"
]

if not unmatched_postal.empty:
    raise ValueError(
        "Counter postal-code records do not match:\n"
        + unmatched_postal.to_string(index=False)
    )

# Identify actual postal-code disagreements.
postal_mismatches = postal_check[
    postal_check["own_postal_code_cycling"]
    != postal_check["own_postal_code_population"]
]

if not postal_mismatches.empty:
    raise ValueError(
        "Postal-code assignments differ:\n"
        + postal_mismatches.to_string(index=False)
    )

print("Postal-code assignments verified.")
print("Counters checked:", len(postal_check))


# ============================================================
# 7. PREPARE POPULATION DATA FOR MERGING
# ============================================================

population_merge_columns = [
    "counter_key",
    "year",
    "own_population",
    "adjacent_population",
    "local_population",
    "adjacent_postal_code_count",
    "local_postal_code_count",
    "adjacent_population_complete",
    "local_population_complete",
    "own_area_km2",
    "adjacent_area_km2",
    "local_area_km2",
    "own_population_density",
    "adjacent_population_density",
    "local_population_density"
]

population_merge_columns = [
    column
    for column in population_merge_columns
    if column in population.columns
]

population_for_merge = population[
    population_merge_columns
].copy()


# ============================================================
# 8. MERGE CYCLING, INCOME AND POPULATION
# ============================================================

print("\nMerging population into cycling-income dataset...")

merged = cycling.merge(
    population_for_merge,
    on=["counter_key", "year"],
    how="left",
    validate="many_to_one",
    indicator=True
)

merged["population_data_available"] = (
    merged["_merge"] == "both"
)

merged = merged.drop(columns="_merge")


# ============================================================
# 9. CHECK HISTORICAL POPULATION COVERAGE
# ============================================================

missing_population_years = sorted(
    merged.loc[
        ~merged["population_data_available"],
        "year"
    ].unique()
)

print("\nYears without population data:")
print(missing_population_years)

# Population data currently covers 2014-2024.
# Later cycling years remain in the dataset with missing
# population variables.


# ============================================================
# 10. VALIDATE FINAL MERGE
# ============================================================

if len(merged) != len(cycling):
    raise ValueError(
        "Row count changed during population merge."
    )

if merged.duplicated(["date", "counter_key"]).any():
    raise ValueError(
        "Duplicate date/counter records found after merging."
    )

if (
    merged["population_data_available"].sum() == 0
):
    raise ValueError(
        "No population observations were matched."
    )

# Population should be available for every observation
# within the available 2014-2024 period.
historical_period = merged["year"].between(2014, 2024)

if not merged.loc[
    historical_period,
    "population_data_available"
].all():

    raise ValueError(
        "Some 2014-2024 cycling observations have no "
        "matching population data."
    )


# ============================================================
# 11. ORGANISE FINAL COLUMNS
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

    # Income variables
    "own_median_income_eur",
    "adjacent_mean_income_eur",
    "adjacent_median_income_eur",
    "local_mean_income_eur",
    "local_median_income_eur",

    # Population variables
    "own_population",
    "adjacent_population",
    "local_population",

    # Geographical areas
    "own_area_km2",
    "adjacent_area_km2",
    "local_area_km2",

    # Population density
    "own_population_density",
    "adjacent_population_density",
    "local_population_density",

    # Additional metadata
    "adjacent_postal_code_count",
    "local_postal_code_count",
    "adjacent_population_complete",
    "local_population_complete",
    "income_data_available",
    "population_data_available"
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
# 12. SAVE FINAL DATASET
# ============================================================

merged.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8"
)


# ============================================================
# 13. DATA QUALITY REPORT
# ============================================================

print("\n========== CYCLING + INCOME + POPULATION REPORT ==========")

print("\nFinal dataset dimensions:")
print(merged.shape)

print("\nUnique cycling counters:")
print(merged["counter"].nunique())

print("\nDate range:")
print(
    merged["date"].min(),
    "to",
    merged["date"].max()
)

print("\nWinter seasons:")
print(sorted(merged["winter_season"].unique()))

print("\nPopulation data availability:")
print(
    merged["population_data_available"]
    .value_counts()
)

print("\nIncome data availability:")
print(
    merged["income_data_available"]
    .value_counts()
)

print("\nMissing local population:")
print(merged["local_population"].isna().sum())

print("\nMissing local population density:")
print(merged["local_population_density"].isna().sum())

print("\nMissing local income:")
print(merged["local_mean_income_eur"].isna().sum())

print("\nPopulation summary:")

print(
    merged[
        [
            "own_population",
            "adjacent_population",
            "local_population",
            "local_population_density"
        ]
    ].describe().round(2)
)

print("\nData coverage by year:")

coverage = (
    merged.groupby("year")
    .agg(
        observations=("counter", "size"),
        population_available=(
            "population_data_available",
            "sum"
        ),
        income_available=(
            "income_data_available",
            "sum"
        )
    )
)

coverage["population_coverage_pct"] = (
    coverage["population_available"]
    / coverage["observations"]
    * 100
)

coverage["income_coverage_pct"] = (
    coverage["income_available"]
    / coverage["observations"]
    * 100
)

print(coverage.round(2).to_string())

print("\nExample observations:")
print(merged.head(10).to_string(index=False))

print("\nSaved integrated dataset:")
print(OUTPUT_FILE)

print("\n==========================================================")
