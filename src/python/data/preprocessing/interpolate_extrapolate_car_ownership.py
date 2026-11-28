"""Interpolate and extrapolate Helsinki car-ownership data.

Input:
    resources/data/processed/winter_cycling_complete_dataset.csv

Outputs:
    resources/data/processed/winter_cycling_complete_dataset_interpolated_car_ownership.csv
    resources/data/processed/car_ownership_growth_rates_by_counter.csv

Important geographical limitation:
    The supplied car-ownership workbook contains 2013 records for
    Espoo and Kauniainen, but no Helsinki records. Therefore, 2014
    CANNOT be interpolated between Helsinki 2013 and 2015 values.

    Instead, this script backcasts 2014 from Helsinki's 2015-2022
    compound annual growth rate (CAGR), calculated separately for
    each cycling counter's local area. The same area-specific rates
    are used to forecast 2023 and 2024.

Annual treatment:
    2015, 2017, 2020, 2022: observed
    2016, 2018, 2019, 2021: linear interpolation
    2014: backward extrapolation (backcast)
    2023, 2024: forward extrapolation
    2025, 2026: missing

Observed values are retained. The original car_ownership_data_available
flag is retained as a source-availability indicator and is NOT changed
by estimation.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[4]
PROCESSED_DIR = ROOT / "resources" / "data" / "processed"

INPUT_FILE = PROCESSED_DIR / "winter_cycling_complete_dataset.csv"
OUTPUT_FILE = (
    PROCESSED_DIR
    / "winter_cycling_complete_dataset_interpolated_car_ownership.csv"
)
GROWTH_REPORT_FILE = (
    PROCESSED_DIR / "car_ownership_growth_rates_by_counter.csv"
)

BACKCAST_YEARS = [2014]
FORECAST_YEARS = [2023, 2024]

COUNT_COLUMNS = [
    "local_total_households",
    "local_households_with_any_car",
]

SHARE_COLUMNS = [
    "local_one_car_household_share_pct",
    "local_two_plus_car_household_share_pct",
]

CATEGORY_COUNT_COLUMNS = [
    "local_one_car_households_estimated",
    "local_two_plus_car_households_estimated",
]

INTERPOLATION_COLUMNS = COUNT_COLUMNS + CATEGORY_COUNT_COLUMNS


# ============================================================
# HELPERS
# ============================================================

def parse_boolean(series: pd.Series) -> pd.Series:
    """Read booleans safely from CSV values such as True/False or 1/0."""
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes", "y"])
    )


def calculate_growth_parameters(values: pd.Series):
    """Calculate CAGR between the first and last actual observations.

    If the first value is zero, use average absolute annual change
    instead, since CAGR is undefined for a zero starting value.
    """
    values = values.dropna().sort_index()
    if len(values) < 2:
        return None

    first_year = int(values.index[0])
    last_year = int(values.index[-1])
    first_value = float(values.iloc[0])
    last_value = float(values.iloc[-1])
    elapsed_years = last_year - first_year

    if elapsed_years <= 0:
        return None

    if first_value > 0 and last_value >= 0:
        rate = (last_value / first_value) ** (1 / elapsed_years) - 1
        return {
            "first_year": first_year,
            "last_year": last_year,
            "base_year": last_year,
            "base_value": last_value,
            "annual_growth_rate": rate,
            "annual_absolute_change": np.nan,
            "method": "CAGR",
        }

    if first_value == 0 and last_value == 0:
        return {
            "first_year": first_year,
            "last_year": last_year,
            "base_year": last_year,
            "base_value": last_value,
            "annual_growth_rate": 0.0,
            "annual_absolute_change": 0.0,
            "method": "Zero growth",
        }

    annual_change = (last_value - first_value) / elapsed_years
    return {
        "first_year": first_year,
        "last_year": last_year,
        "base_year": last_year,
        "base_value": last_value,
        "annual_growth_rate": np.nan,
        "annual_absolute_change": annual_change,
        "method": "Average absolute annual change",
    }


def forecast_value(parameters, target_year: int) -> float:
    """Backcast or forecast from the last observed value.

    Negative year offsets are allowed, so the same rate can be used
    to backcast 2014 from the first observed Helsinki year (2015).
    """
    if parameters is None:
        return np.nan

    year_offset = target_year - parameters["base_year"]
    base_value = parameters["base_value"]

    if parameters["method"] == "CAGR":
        factor = 1 + parameters["annual_growth_rate"]
        if factor <= 0:
            return np.nan
        result = base_value * (factor ** year_offset)
        return max(0.0, float(result))

    if parameters["method"] == "Zero growth":
        return max(0.0, float(base_value))

    if parameters["method"] == "Average absolute annual change":
        result = (
            base_value
            + parameters["annual_absolute_change"] * year_offset
        )
        return max(0.0, float(result))

    return np.nan


# ============================================================
# LOAD DAILY DATA
# ============================================================

print("\nLoading integrated cycling dataset...")
if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig", low_memory=False)

required_columns = ["date", "counter", *COUNT_COLUMNS, *SHARE_COLUMNS]
missing = [c for c in required_columns if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

if "car_ownership_data_available" not in df.columns:
    raise ValueError(
        "The input file has no car_ownership_data_available column. "
        "Use the original merged dataset with the source availability flag."
    )

original_rows = len(df)
df["date"] = pd.to_datetime(df["date"], errors="coerce")
if df["date"].isna().any():
    raise ValueError("Invalid or missing dates in the date column.")

df["calendar_year"] = df["date"].dt.year
for col in COUNT_COLUMNS + SHARE_COLUMNS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["_source_available"] = parse_boolean(df["car_ownership_data_available"])

print(f"Daily observations: {len(df):,}")
print(f"Counters: {df['counter'].nunique():,}")


# ============================================================
# VALIDATE ANNUAL VALUES AND CREATE COUNTER-YEAR DATA
# ============================================================

print("\nChecking annual consistency...")
grouped = df.groupby(["counter", "calendar_year"])
for col in COUNT_COLUMNS + SHARE_COLUMNS:
    n_unique = grouped[col].nunique(dropna=True)
    if (n_unique > 1).any():
        raise ValueError(
            f"Inconsistent {col} values within a counter and calendar year."
        )

annual = (
    df.groupby(["counter", "calendar_year"], as_index=False)
    .agg(
        {
            **{col: "first" for col in COUNT_COLUMNS + SHARE_COLUMNS},
            "_source_available": "max",
        }
    )
)
annual["car_ownership_data_observed"] = annual["_source_available"].astype(bool)
annual = annual.drop(columns=["_source_available"])

# A source-observed row must contain both core count measures.
invalid_observed = (
    annual["car_ownership_data_observed"]
    & annual[COUNT_COLUMNS].isna().any(axis=1)
)
if invalid_observed.any():
    raise ValueError("Rows marked observed have missing core household counts.")

observed_years = sorted(
    annual.loc[annual["car_ownership_data_observed"], "calendar_year"].unique()
)
print("Actual observed Helsinki years:", observed_years)
expected_years = {2015, 2017, 2020, 2022}
if set(observed_years) != expected_years:
    raise ValueError(
        "The observed Helsinki years differ from the expected years "
        f"{sorted(expected_years)}. Found: {observed_years}. "
        "Check source availability before estimating."
    )

# Derive approximate one-car and two-plus-car household counts
# from the source percentages at observed years.
annual["local_one_car_households_estimated"] = np.where(
    annual["car_ownership_data_observed"],
    annual["local_total_households"]
    * annual["local_one_car_household_share_pct"] / 100,
    np.nan,
)
annual["local_two_plus_car_households_estimated"] = np.where(
    annual["car_ownership_data_observed"],
    annual["local_total_households"]
    * annual["local_two_plus_car_household_share_pct"] / 100,
    np.nan,
)


# ============================================================
# INTERPOLATE INTERNAL GAPS, THEN BACKCAST 2014 AND FORECAST 2023-24
# ============================================================

print("\nInterpolating and extrapolating car ownership...")
results = []
growth_reports = []

for counter, group in annual.groupby("counter", sort=False):
    group = group.sort_values("calendar_year").set_index("calendar_year").copy()
    original_observed = group["car_ownership_data_observed"].copy()

    actual_years = group.index[original_observed]
    first_observed_year = int(actual_years.min())
    last_observed_year = int(actual_years.max())

    # Linear interpolation only within the actual observation range.
    group[INTERPOLATION_COLUMNS] = group[INTERPOLATION_COLUMNS].interpolate(
        method="index", limit_area="inside"
    )

    # Calculate the area-specific average annual growth rate from
    # original observations only (not interpolated estimates).
    parameters_by_column = {}
    for col in INTERPOLATION_COLUMNS:
        actual_values = group.loc[original_observed, col].dropna()
        params = calculate_growth_parameters(actual_values)
        parameters_by_column[col] = params

        growth_reports.append(
            {
                "counter": counter,
                "variable": col,
                "first_observed_year": params["first_year"] if params else np.nan,
                "last_observed_year": params["last_year"] if params else np.nan,
                "average_annual_growth_rate_pct": (
                    params["annual_growth_rate"] * 100
                    if params and pd.notna(params["annual_growth_rate"])
                    else np.nan
                ),
                "average_annual_absolute_change": (
                    params["annual_absolute_change"] if params else np.nan
                ),
                "method": params["method"] if params else "Not calculable",
            }
        )

    # Backcast 2014 and forward forecast 2023-2024.
    for target_year in BACKCAST_YEARS + FORECAST_YEARS:
        if target_year not in group.index:
            continue
        if bool(group.at[target_year, "car_ownership_data_observed"]):
            continue

        # Only backcast before the first observation or forecast
        # after the last observation. Internal gaps were interpolated.
        outside_observation_period = (
            target_year < first_observed_year
            or target_year > last_observed_year
        )
        if not outside_observation_period:
            continue

        for col, params in parameters_by_column.items():
            if pd.isna(group.at[target_year, col]):
                group.at[target_year, col] = forecast_value(params, target_year)

    # Set estimation status flags.
    core_available = group[COUNT_COLUMNS].notna().all(axis=1)

    group["car_ownership_interpolated"] = (
        ~original_observed
        & core_available
        & (group.index > first_observed_year)
        & (group.index < last_observed_year)
    )
    group["car_ownership_backcast"] = (
        ~original_observed
        & core_available
        & group.index.isin(BACKCAST_YEARS)
    )
    group["car_ownership_extrapolated"] = (
        ~original_observed
        & core_available
        & group.index.isin(FORECAST_YEARS)
    )

    # Keep household counts non-negative and internally consistent.
    group["local_total_households"] = group["local_total_households"].clip(lower=0)
    group["local_households_with_any_car"] = (
        group["local_households_with_any_car"].clip(lower=0)
    )
    group["local_households_with_any_car"] = np.minimum(
        group["local_households_with_any_car"],
        group["local_total_households"],
    )
    group["local_households_without_car"] = (
        group["local_total_households"]
        - group["local_households_with_any_car"]
    )

    # For estimated years, scale the one-car and two-plus-car estimates
    # proportionally so their sum matches the estimated car-owning total.
    estimated_mask = (
        group["car_ownership_interpolated"]
        | group["car_ownership_backcast"]
        | group["car_ownership_extrapolated"]
    )
    category_sum = (
        group["local_one_car_households_estimated"]
        + group["local_two_plus_car_households_estimated"]
    )
    adjustable = (
        estimated_mask
        & category_sum.notna()
        & (category_sum > 0)
        & group["local_households_with_any_car"].notna()
    )
    factors = (
        group.loc[adjustable, "local_households_with_any_car"]
        / category_sum.loc[adjustable]
    )
    group.loc[adjustable, "local_one_car_households_estimated"] *= factors
    group.loc[adjustable, "local_two_plus_car_households_estimated"] *= factors

    # Recalculate overall shares from the updated counts.
    total = group["local_total_households"]
    group["local_car_owning_household_share_pct"] = np.where(
        total > 0,
        group["local_households_with_any_car"] / total * 100,
        np.nan,
    )
    group["local_car_free_household_share_pct"] = np.where(
        total > 0,
        group["local_households_without_car"] / total * 100,
        np.nan,
    )

    # Keep observed category shares intact; derive shares for estimates.
    group.loc[estimated_mask, "local_one_car_household_share_pct"] = np.where(
        total.loc[estimated_mask] > 0,
        group.loc[estimated_mask, "local_one_car_households_estimated"]
        / total.loc[estimated_mask] * 100,
        np.nan,
    )
    group.loc[estimated_mask, "local_two_plus_car_household_share_pct"] = np.where(
        total.loc[estimated_mask] > 0,
        group.loc[estimated_mask, "local_two_plus_car_households_estimated"]
        / total.loc[estimated_mask] * 100,
        np.nan,
    )

    group["car_ownership_value_source"] = np.select(
        [
            original_observed,
            group["car_ownership_interpolated"],
            group["car_ownership_backcast"],
            group["car_ownership_extrapolated"],
        ],
        ["observed", "interpolated", "backcast", "extrapolated"],
        default="unavailable",
    )

    results.append(group.reset_index())

annual_final = pd.concat(results, ignore_index=True)
growth_report = pd.DataFrame(growth_reports)


# ============================================================
# VALIDATE ANNUAL ESTIMATES
# ============================================================

print("\nValidating annual estimates...")

for col in COUNT_COLUMNS + ["local_households_without_car"] + CATEGORY_COUNT_COLUMNS:
    if (annual_final[col].dropna() < -1e-8).any():
        raise ValueError(f"Negative household estimates found in {col}.")

identity_error = (
    annual_final["local_total_households"]
    - annual_final["local_households_with_any_car"]
    - annual_final["local_households_without_car"]
).abs()
if (identity_error.dropna() > 1e-6).any():
    raise ValueError("Household count identity validation failed.")

estimated_mask = (
    annual_final["car_ownership_interpolated"]
    | annual_final["car_ownership_backcast"]
    | annual_final["car_ownership_extrapolated"]
)
category_sum = (
    annual_final["local_one_car_households_estimated"]
    + annual_final["local_two_plus_car_households_estimated"]
)
category_error = (
    category_sum - annual_final["local_households_with_any_car"]
).abs()
if (
    estimated_mask
    & category_sum.notna()
    & (category_error > 1e-6)
).any():
    raise ValueError(
        "Estimated one-car and two-plus-car households do not sum "
        "to estimated car-owning households."
    )

print("Annual estimate validation passed.")


# ============================================================
# MERGE ANNUAL VALUES BACK TO DAILY DATA
# ============================================================

print("\nMerging annual values into daily cycling observations...")

OUTPUT_COLUMNS = [
    *COUNT_COLUMNS,
    "local_households_without_car",
    *SHARE_COLUMNS,
    "local_car_owning_household_share_pct",
    "local_car_free_household_share_pct",
    *CATEGORY_COUNT_COLUMNS,
    "car_ownership_data_observed",
    "car_ownership_interpolated",
    "car_ownership_backcast",
    "car_ownership_extrapolated",
    "car_ownership_value_source",
]

annual_values = annual_final[
    ["counter", "calendar_year", *OUTPUT_COLUMNS]
].copy()

df = df.drop(
    columns=[col for col in OUTPUT_COLUMNS if col in df.columns],
    errors="ignore",
)
df = df.merge(
    annual_values,
    on=["counter", "calendar_year"],
    how="left",
    validate="many_to_one",
)

if len(df) != original_rows:
    raise RuntimeError("Daily row count changed during the merge.")
if df.duplicated(subset=["date", "counter"]).any():
    raise RuntimeError("Duplicate date-counter rows found after merging.")


# ============================================================
# COVERAGE REPORT
# ============================================================

print("\nCar ownership status by year:")
status = df[
    [
        "counter",
        "calendar_year",
        "car_ownership_data_observed",
        "car_ownership_interpolated",
        "car_ownership_backcast",
        "car_ownership_extrapolated",
    ]
].drop_duplicates(subset=["counter", "calendar_year"])

coverage = status.groupby("calendar_year").agg(
    counters=("counter", "nunique"),
    observed=("car_ownership_data_observed", "sum"),
    interpolated=("car_ownership_interpolated", "sum"),
    backcast=("car_ownership_backcast", "sum"),
    extrapolated=("car_ownership_extrapolated", "sum"),
)
coverage["unavailable"] = (
    coverage["counters"]
    - coverage["observed"]
    - coverage["interpolated"]
    - coverage["backcast"]
    - coverage["extrapolated"]
)
print(coverage.to_string())


# ============================================================
# SAVE OUTPUTS
# ============================================================

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
df = df.drop(columns=["calendar_year"], errors="ignore")

df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
growth_report.to_csv(GROWTH_REPORT_FILE, index=False, encoding="utf-8-sig")

print("\nProcessing completed successfully.")
print(f"Final dataset: {OUTPUT_FILE}")
print(f"Growth-rate report: {GROWTH_REPORT_FILE}")
print(f"Daily observations: {len(df):,}")
print(f"Final columns: {len(df.columns):,}")
