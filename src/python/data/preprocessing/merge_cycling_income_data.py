
"""
Merge daily winter cycling observations with neighbourhood income.

Inputs:
    resources/data/interim/daily_winter_cycling.csv

    resources/data/interim/
        counter_neighborhood_income_by_year.csv

Output:
    resources/data/interim/daily_winter_cycling_income.csv

Matching:
    Bicycle counter + calendar year

Income variables:
    own_median_income_eur
    adjacent_mean_income_eur
    adjacent_median_income_eur
    local_mean_income_eur
    local_median_income_eur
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

CYCLING_FILE = (
    INTERIM_DIR / "daily_winter_cycling.csv"
)

INCOME_FILE = (
    INTERIM_DIR / "counter_neighborhood_income_by_year.csv"
)

OUTPUT_FILE = (
    INTERIM_DIR / "daily_winter_cycling_income.csv"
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
    Create a consistent counter matching key.

    Handles:
        Finnish characters
        Different accents
        Extra whitespace
        Slashes and hyphens
        Common encoding errors
    """

    value = repair_encoding(str(value))
    value = value.strip().casefold()

    # Convert accented characters to ASCII equivalents.
    value = unicodedata.normalize("NFKD", value)

    value = "".join(
        character
        for character in value
        if not unicodedata.combining(character)
    )

    # Remove punctuation and whitespace.
    value = re.sub(r"[^a-z0-9]", "", value)

    return value


def require_columns(df, required_columns, dataset_name):
    """Check that all expected columns exist."""

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing required columns: {missing}"
        )


# ============================================================
# 3. LOAD CYCLING DATA
# ============================================================

print("\nLoading daily winter cycling data...")

if not CYCLING_FILE.exists():
    raise FileNotFoundError(CYCLING_FILE)

cycling = pd.read_csv(
    CYCLING_FILE,
    encoding="utf-8",
    dtype={"counter": str}
)

require_columns(
    cycling,
    [
        "date",
        "counter",
        "cyclist_count",
        "winter_season",
        "is_complete"
    ],
    "Cycling dataset"
)

cycling["date"] = pd.to_datetime(
    cycling["date"],
    errors="raise"
)

cycling["counter"] = (
    cycling["counter"]
    .astype(str)
    .str.strip()
    .apply(repair_encoding)
)

cycling["cyclist_count"] = pd.to_numeric(
    cycling["cyclist_count"],
    errors="coerce"
)

# Extract calendar year for income matching.
cycling["year"] = cycling["date"].dt.year.astype(int)

# Create matching key.
cycling["counter_key"] = cycling["counter"].apply(
    normalise_counter
)

if cycling["counter_key"].eq("").any():
    raise ValueError("Empty counter identifiers found.")

if cycling.duplicated(["date", "counter_key"]).any():
    raise ValueError(
        "Duplicate date/counter observations found in cycling data."
    )

# Confirm winter-only observations.
winter_months = [12, 1, 2, 3]

if not cycling["date"].dt.month.isin(winter_months).all():
    raise ValueError(
        "Cycling data contains observations outside "
        "December, January, February and March."
    )

print("Cycling observations:", len(cycling))
print("Unique counters:", cycling["counter"].nunique())
print("Date range:", cycling["date"].min(), "to", cycling["date"].max())


# ============================================================
# 4. LOAD NEIGHBOURHOOD INCOME DATA
# ============================================================

print("\nLoading neighbourhood income data...")

if not INCOME_FILE.exists():
    raise FileNotFoundError(INCOME_FILE)

income = pd.read_csv(
    INCOME_FILE,
    encoding="utf-8",
    dtype={
        "counter": str,
        "own_postal_code": str,
        "adjacent_postal_codes": str
    }
)

require_columns(
    income,
    [
        "counter",
        "year",
        "own_postal_code",
        "own_median_income_eur",
        "adjacent_mean_income_eur",
        "adjacent_median_income_eur",
        "local_mean_income_eur",
        "local_median_income_eur"
    ],
    "Neighbourhood income dataset"
)

income["counter"] = (
    income["counter"]
    .astype(str)
    .str.strip()
    .apply(repair_encoding)
)

income["year"] = pd.to_numeric(
    income["year"],
    errors="raise"
).astype(int)

income["counter_key"] = income["counter"].apply(
    normalise_counter
)

income["own_postal_code"] = (
    income["own_postal_code"]
    .astype(str)
    .str.zfill(5)
)

# Convert income variables to numeric.
income_columns = [
    "own_median_income_eur",
    "adjacent_mean_income_eur",
    "adjacent_median_income_eur",
    "local_mean_income_eur",
    "local_median_income_eur"
]

for column in income_columns:

    income[column] = pd.to_numeric(
        income[column],
        errors="coerce"
    )

if income.duplicated(["counter_key", "year"]).any():
    raise ValueError(
        "Duplicate counter/year records in income dataset."
    )

print("Income observations:", len(income))
print("Income years:", sorted(income["year"].unique()))
print("Income counters:", income["counter"].nunique())


# ============================================================
# 5. VALIDATE COUNTER IDENTIFIERS
# ============================================================

cycling_counters = set(
    cycling["counter_key"].unique()
)

income_counters = set(
    income["counter_key"].unique()
)

missing_income_counters = (
    cycling_counters - income_counters
)

extra_income_counters = (
    income_counters - cycling_counters
)

if missing_income_counters:

    raise ValueError(
        "Some cycling counters have no matching income records.\n"
        f"Unmatched counter keys: {missing_income_counters}\n"
        f"Cycling names: {sorted(cycling['counter'].unique())}\n"
        f"Income names: {sorted(income['counter'].unique())}"
    )

if extra_income_counters:

    print(
        "\nWarning: Income records exist for counters "
        "not found in cycling data:",
        extra_income_counters
    )

print("\nAll cycling counters have matching income records.")


# ============================================================
# 6. SELECT INCOME VARIABLES FOR MERGING
# ============================================================

income_merge_columns = [
    "counter_key",
    "year",
    "own_postal_code",
    "own_median_income_eur",
    "adjacent_postal_codes",
    "adjacent_postal_code_count",
    "adjacent_income_available_count",
    "adjacent_mean_income_eur",
    "adjacent_median_income_eur",
    "local_mean_income_eur",
    "local_median_income_eur",
    "local_income_available_count",
    "local_postal_code_count"
]

# Only include columns that are available.
income_merge_columns = [
    column
    for column in income_merge_columns
    if column in income.columns
]

income_for_merge = income[
    income_merge_columns
].copy()


# ============================================================
# 7. MERGE CYCLING AND INCOME DATA
# ============================================================

print("\nMerging cycling and income datasets...")

merged = cycling.merge(
    income_for_merge,
    on=["counter_key", "year"],
    how="left",
    validate="many_to_one",
    indicator=True
)

# Identify whether an income record was found.
merged["income_data_available"] = (
    merged["_merge"] == "both"
)

merged = merged.drop(columns="_merge")


# ============================================================
# 8. HANDLE YEARS WITHOUT INCOME DATA
# ============================================================

# Current Paavo dataset covers 2014-2024.
# Cycling observations outside this period remain in the dataset,
# with income values set to missing.

unmatched_years = sorted(
    merged.loc[
        ~merged["income_data_available"],
        "year"
    ].unique()
)

print("\nYears without corresponding income observations:")
print(unmatched_years)


# ============================================================
# 9. REORDER FINAL DATASET
# ============================================================

preferred_columns = [
    "date",
    "year",
    "winter_season",
    "counter",
    "own_postal_code",
    "cyclist_count",
    "recorded_hours",
    "expected_hours",
    "is_complete",
    "month",
    "day_of_week",
    "is_weekend",
    "own_median_income_eur",
    "adjacent_postal_codes",
    "adjacent_postal_code_count",
    "adjacent_income_available_count",
    "adjacent_mean_income_eur",
    "adjacent_median_income_eur",
    "local_mean_income_eur",
    "local_median_income_eur",
    "local_income_available_count",
    "local_postal_code_count",
    "income_data_available"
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

if len(merged) != len(cycling):
    raise ValueError(
        "The number of rows changed during merging. "
        "This may indicate duplicate income records."
    )

if merged.duplicated(["date", "counter"]).any():
    raise ValueError(
        "Duplicate date/counter observations found after merging."
    )

if merged["income_data_available"].sum() == 0:
    raise ValueError(
        "No income observations were successfully matched."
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

print("\n========== CYCLING + INCOME MERGE REPORT ==========")

print("\nFinal dataset dimensions:")
print(merged.shape)

print("\nUnique counters:")
print(merged["counter"].nunique())

print("\nDate range:")
print(merged["date"].min(), "to", merged["date"].max())

print("\nWinter seasons:")
print(sorted(merged["winter_season"].unique()))

print("\nIncome availability:")
print(
    merged["income_data_available"]
    .value_counts()
)

print("\nObservations with missing income:")
print(
    merged["local_mean_income_eur"].isna().sum()
)

print("\nCycling observations with complete daily counts:")
print(merged["is_complete"].sum())

print("\nIncome coverage by year:")

income_coverage = (
    merged.groupby("year")
    .agg(
        observations=("counter", "size"),
        income_available=("income_data_available", "sum"),
        income_coverage_pct=(
            "income_data_available",
            lambda x: x.mean() * 100
        )
    )
)

print(income_coverage.round(2).to_string())

print("\nIncome variable summary:")

print(
    merged[
        [
            "own_median_income_eur",
            "adjacent_mean_income_eur",
            "local_mean_income_eur"
        ]
    ].describe().round(2)
)

print("\nExample observations:")
print(merged.head(10).to_string(index=False))

print("\nSaved integrated dataset:")
print(OUTPUT_FILE)

print("\n===================================================")
