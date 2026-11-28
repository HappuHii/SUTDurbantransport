
"""
Interpolate and extrapolate annual car ownership data.

Input:
    resources/data/processed/winter_cycling_complete_dataset.csv

Outputs:
    resources/data/processed/
        winter_cycling_complete_dataset_interpolated_car_ownership.csv

    resources/data/processed/
        car_ownership_growth_rates_by_counter.csv

Method:
    1. Preserve original observed Helsinki values.
    2. Linearly interpolate missing years between observations.
    3. Extrapolate 2023 and 2024 using each counter area's
       compound annual growth rate (CAGR).
    4. Derive car-free households from total minus car-owning
       households.
    5. Estimate one-car and two-plus-car household counts.

No extrapolation is performed for 2025 or 2026.

Important:
    Growth rates are calculated separately for each counter's
    local neighbourhood, not across all Helsinki counters.

    The one-car and two-plus-car household amounts are estimates
    derived from the available household shares.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[4]

PROCESSED_DIR = ROOT / "resources" / "data" / "processed"

INPUT_FILE = (
    PROCESSED_DIR
    / "winter_cycling_complete_dataset.csv"
)

OUTPUT_FILE = (
    PROCESSED_DIR
    / "winter_cycling_complete_dataset_interpolated_car_ownership.csv"
)

GROWTH_REPORT_FILE = (
    PROCESSED_DIR
    / "car_ownership_growth_rates_by_counter.csv"
)


# ============================================================
# SETTINGS
# ============================================================

FORECAST_YEARS = [2023, 2024]

COUNT_COLUMNS = [
    "local_total_households",
    "local_households_with_any_car",
]

SHARE_COLUMNS = [
    "local_one_car_household_share_pct",
    "local_two_plus_car_household_share_pct",
]

# These output variables are calculated from source shares.
CATEGORY_COUNT_COLUMNS = [
    "local_one_car_households_estimated",
    "local_two_plus_car_households_estimated",
]

INTERPOLATION_COLUMNS = (
    COUNT_COLUMNS + CATEGORY_COUNT_COLUMNS
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def parse_boolean(series):
    """Convert common CSV boolean representations to True/False."""

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes", "y"])
    )


def calculate_growth_parameters(series):
    """
    Calculate the average annual growth rate from the first
    to the last actual observation.

    Uses CAGR when the starting value is positive.

    If the starting value is zero and the ending value is
    positive, falls back to average annual absolute change.
    """

    values = series.dropna().sort_index()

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

        annual_rate = (
            (last_value / first_value)
            ** (1 / elapsed_years)
            - 1
        )

        return {
            "base_year": last_year,
            "base_value": last_value,
            "annual_growth_rate": annual_rate,
            "annual_absolute_change": None,
            "method": "CAGR",
            "first_year": first_year,
            "last_year": last_year,
        }

    if first_value == 0 and last_value == 0:

        return {
            "base_year": last_year,
            "base_value": last_value,
            "annual_growth_rate": 0.0,
            "annual_absolute_change": 0.0,
            "method": "Zero growth",
            "first_year": first_year,
            "last_year": last_year,
        }

    # Fallback for a zero starting value with positive growth.
    annual_change = (
        last_value - first_value
    ) / elapsed_years

    return {
        "base_year": last_year,
        "base_value": last_value,
        "annual_growth_rate": np.nan,
        "annual_absolute_change": annual_change,
        "method": "Average absolute annual change",
        "first_year": first_year,
        "last_year": last_year,
    }


def forecast_value(parameters, target_year):
    """Forecast a value using calculated growth parameters."""

    if parameters is None:
        return np.nan

    years_ahead = (
        target_year - parameters["base_year"]
    )

    if years_ahead <= 0:
        return parameters["base_value"]

    if parameters["method"] == "CAGR":

        return (
            parameters["base_value"]
            * (1 + parameters["annual_growth_rate"])
            ** years_ahead
        )

    if parameters["method"] == "Zero growth":
        return parameters["base_value"]

    if parameters["method"] == "Average absolute annual change":

        forecast = (
            parameters["base_value"]
            + parameters["annual_absolute_change"]
            * years_ahead
        )

        return max(0.0, forecast)

    return np.nan


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading integrated cycling dataset...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(
    INPUT_FILE,
    encoding="utf-8-sig",
    low_memory=False
)

required_columns = [
    "date",
    "counter",
    *COUNT_COLUMNS,
    *SHARE_COLUMNS,
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if "car_ownership_data_available" in df.columns:

    df["_source_available"] = parse_boolean(
        df["car_ownership_data_available"]
    )

else:

    print(
        "WARNING: car_ownership_data_available is missing. "
        "Observed years will be identified from the original "
        "household count values."
    )

    df["_source_available"] = (
        df[COUNT_COLUMNS]
        .notna()
        .all(axis=1)
    )

original_rows = len(df)

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

if df["date"].isna().any():
    raise ValueError(
        "Invalid dates found in the cycling dataset."
    )

df["calendar_year"] = df["date"].dt.year

numeric_columns = COUNT_COLUMNS + SHARE_COLUMNS

for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

print(f"Daily observations: {len(df):,}")
print(f"Counters: {df['counter'].nunique():,}")


# ============================================================
# CHECK ANNUAL CONSISTENCY
# ============================================================

print("\nChecking annual consistency...")

grouped = df.groupby(
    ["counter", "calendar_year"]
)

for column in numeric_columns:

    unique_values = grouped[column].nunique(
        dropna=True
    )

    if (unique_values > 1).any():

        raise ValueError(
            f"Inconsistent annual values found in {column}."
        )

print("Annual consistency check passed.")


# ============================================================
# CREATE ANNUAL DATASET
# ============================================================

annual = (
    df.groupby(
        ["counter", "calendar_year"],
        as_index=False
    )
    .agg(
        {
            **{
                column: "first"
                for column in numeric_columns
            },
            "_source_available": "max",
        }
    )
)

annual["car_ownership_data_observed"] = (
    annual["_source_available"].astype(bool)
)

annual = annual.drop(
    columns=["_source_available"]
)

# The observed source data must have valid core counts.
invalid_observed = (
    annual["car_ownership_data_observed"]
    & annual[COUNT_COLUMNS].isna().any(axis=1)
)

if invalid_observed.any():

    raise ValueError(
        "Some rows marked as observed have missing household "
        "counts. Check the original car ownership data."
    )

observed_years = sorted(
    annual.loc[
        annual["car_ownership_data_observed"],
        "calendar_year"
    ].unique()
)

print("\nActual observed years:")
print(observed_years)


# ============================================================
# CREATE ESTIMATED ONE-CAR AND TWO-PLUS-CAR COUNTS
# ============================================================

# The integrated dataset contains shares for these categories,
# rather than their separate household counts.
#
# We therefore estimate their counts as:
# total households * category share / 100.

annual["local_one_car_households_estimated"] = np.where(
    annual["car_ownership_data_observed"],
    annual["local_total_households"]
    * annual["local_one_car_household_share_pct"] / 100,
    np.nan
)

annual["local_two_plus_car_households_estimated"] = np.where(
    annual["car_ownership_data_observed"],
    annual["local_total_households"]
    * annual["local_two_plus_car_household_share_pct"] / 100,
    np.nan
)


# ============================================================
# INTERPOLATE INTERNAL MISSING YEARS
# ============================================================

print("\nInterpolating missing years...")

interpolated_groups = []
growth_reports = []

for counter, group in annual.groupby(
    "counter",
    sort=False
):

    group = (
        group
        .sort_values("calendar_year")
        .set_index("calendar_year")
        .copy()
    )

    observed_mask = group["car_ownership_data_observed"]

    original_observed = observed_mask.copy()

    # Only interpolate between actual observations.
    # The index ensures that the actual calendar-year gaps
    # are accounted for.

    group[INTERPOLATION_COLUMNS] = (
        group[INTERPOLATION_COLUMNS]
        .interpolate(
            method="index",
            limit_area="inside"
        )
    )

    # Identify the first and last original observations.
    actual_years = group.index[observed_mask]

    if len(actual_years) < 2:

        raise ValueError(
            f"Counter {counter} has fewer than two "
            "observed car ownership years."
        )

    first_observed_year = int(actual_years.min())
    last_observed_year = int(actual_years.max())

    # --------------------------------------------------------
    # CALCULATE AREA-SPECIFIC GROWTH RATES
    # --------------------------------------------------------

    parameters_by_column = {}

    for column in INTERPOLATION_COLUMNS:

        actual_values = group.loc[
            original_observed,
            column
        ].dropna()

        parameters = calculate_growth_parameters(
            actual_values
        )

        parameters_by_column[column] = parameters

        growth_rate_pct = (
            parameters["annual_growth_rate"] * 100
            if parameters is not None
            and pd.notna(parameters["annual_growth_rate"])
            else np.nan
        )

        growth_reports.append(
            {
                "counter": counter,
                "variable": column,
                "first_observed_year": (
                    parameters["first_year"]
                    if parameters else np.nan
                ),
                "last_observed_year": (
                    parameters["last_year"]
                    if parameters else np.nan
                ),
                "average_annual_growth_rate_pct": growth_rate_pct,
                "average_annual_absolute_change": (
                    parameters["annual_absolute_change"]
                    if parameters else np.nan
                ),
                "method": (
                    parameters["method"]
                    if parameters else "Not calculable"
                ),
            }
        )

    # --------------------------------------------------------
    # EXTRAPOLATE 2023 AND 2024
    # --------------------------------------------------------

    for target_year in FORECAST_YEARS:

        if target_year not in group.index:
            continue

        # Do not overwrite actual observations.
        if bool(group.at[
            target_year,
            "car_ownership_data_observed"
        ]):
            continue

        # Only forecast years after the last actual observation.
        if target_year <= last_observed_year:
            continue

        for column in INTERPOLATION_COLUMNS:

            parameters = parameters_by_column[column]

            if parameters is None:
                continue

            if pd.notna(group.at[target_year, column]):
                continue

            group.at[target_year, column] = forecast_value(
                parameters,
                target_year
            )

    # --------------------------------------------------------
    # IDENTIFY INTERPOLATED AND EXTRAPOLATED YEARS
    # --------------------------------------------------------

    core_values_available = (
        group[
            [
                "local_total_households",
                "local_households_with_any_car",
            ]
        ]
        .notna()
        .all(axis=1)
    )

    group["car_ownership_interpolated"] = (
        ~original_observed
        & core_values_available
        & (group.index > first_observed_year)
        & (group.index < last_observed_year)
    )

    group["car_ownership_extrapolated"] = (
        ~original_observed
        & core_values_available
        & group.index.isin(FORECAST_YEARS)
        & (group.index > last_observed_year)
    )

    # --------------------------------------------------------
    # ENSURE COUNTS ARE NON-NEGATIVE AND CONSISTENT
    # --------------------------------------------------------

    group["local_total_households"] = (
        group["local_total_households"].clip(lower=0)
    )

    group["local_households_with_any_car"] = (
        group["local_households_with_any_car"].clip(lower=0)
    )

    # Car-owning households cannot exceed total households.

    group["local_households_with_any_car"] = np.minimum(
        group["local_households_with_any_car"],
        group["local_total_households"]
    )

    # Derive car-free households to preserve the identity:
    # total households = car-owning + car-free.

    group["local_households_without_car"] = (
        group["local_total_households"]
        - group["local_households_with_any_car"]
    )

    # --------------------------------------------------------
    # SCALE CATEGORY COUNTS TO MATCH TOTAL CAR-OWNING COUNT
    # --------------------------------------------------------

    # For interpolated and extrapolated values, scale the
    # one-car and two-plus-car estimates proportionally so
    # their sum equals the estimated car-owning household count.

    non_observed = ~original_observed

    category_sum = (
        group["local_one_car_households_estimated"]
        + group["local_two_plus_car_households_estimated"]
    )

    adjustable = (
        non_observed
        & category_sum.notna()
        & (category_sum > 0)
        & group["local_households_with_any_car"].notna()
    )

    scaling_factor = (
        group.loc[adjustable, "local_households_with_any_car"]
        / category_sum.loc[adjustable]
    )

    group.loc[
        adjustable,
        "local_one_car_households_estimated"
    ] *= scaling_factor

    group.loc[
        adjustable,
        "local_two_plus_car_households_estimated"
    ] *= scaling_factor

    # --------------------------------------------------------
    # RECALCULATE PERCENTAGES
    # --------------------------------------------------------

    total = group["local_total_households"]

    group["local_car_owning_household_share_pct"] = np.where(
        total > 0,
        group["local_households_with_any_car"] / total * 100,
        np.nan
    )

    group["local_car_free_household_share_pct"] = np.where(
        total > 0,
        group["local_households_without_car"] / total * 100,
        np.nan
    )

    # Retain the original category percentages for actual years.
    # Calculate them from estimated counts for unobserved years.

    one_car_share = (
        group["local_one_car_households_estimated"] / total * 100
    )

    two_plus_share = (
        group["local_two_plus_car_households_estimated"]
        / total * 100
    )

    group.loc[
        non_observed,
        "local_one_car_household_share_pct"
    ] = one_car_share.loc[non_observed]

    group.loc[
        non_observed,
        "local_two_plus_car_household_share_pct"
    ] = two_plus_share.loc[non_observed]

    # --------------------------------------------------------
    # VALUE SOURCE
    # --------------------------------------------------------

    group["car_ownership_value_source"] = np.select(
        [
            original_observed,
            group["car_ownership_interpolated"],
            group["car_ownership_extrapolated"],
        ],
        [
            "observed",
            "interpolated",
            "extrapolated",
        ],
        default="unavailable"
    )

    interpolated_groups.append(
        group.reset_index()
    )


# ============================================================
# COMBINE ANNUAL RESULTS
# ============================================================

annual_final = pd.concat(
    interpolated_groups,
    ignore_index=True
)

growth_report = pd.DataFrame(growth_reports)


# ============================================================
# VALIDATE RESULTS
# ============================================================

print("\nValidating final annual values...")

count_columns_to_check = (
    COUNT_COLUMNS
    + ["local_households_without_car"]
    + CATEGORY_COUNT_COLUMNS
)

for column in count_columns_to_check:

    negative = (
        annual_final[column].dropna() < -0.000001
    )

    if negative.any():

        raise ValueError(
            f"Negative household estimates found in {column}."
        )

# Check total households identity.

identity_difference = (
    annual_final["local_total_households"]
    - annual_final["local_households_with_any_car"]
    - annual_final["local_households_without_car"]
).abs()

if (
    identity_difference.dropna() > 0.000001
).any():

    raise ValueError(
        "Household count identity validation failed."
    )

# Check category estimates against car-owning household counts
# for interpolated and extrapolated years.

estimated_years = (
    annual_final["car_ownership_interpolated"]
    | annual_final["car_ownership_extrapolated"]
)

category_sum = (
    annual_final["local_one_car_households_estimated"]
    + annual_final["local_two_plus_car_households_estimated"]
)

category_difference = (
    category_sum
    - annual_final["local_households_with_any_car"]
).abs()

category_check = (
    estimated_years
    & category_sum.notna()
    & (category_difference > 0.000001)
)

if category_check.any():

    raise ValueError(
        "One-car and two-plus-car estimates do not sum "
        "to car-owning households for some estimated years."
    )

print("Household count validation passed.")


# ============================================================
# MERGE ANNUAL VALUES BACK TO DAILY DATA
# ============================================================

print("\nMerging annual estimates into daily dataset...")

OUTPUT_COLUMNS = [
    *COUNT_COLUMNS,
    "local_households_without_car",
    *SHARE_COLUMNS,
    "local_car_owning_household_share_pct",
    "local_car_free_household_share_pct",
    *CATEGORY_COUNT_COLUMNS,
    "car_ownership_data_observed",
    "car_ownership_interpolated",
    "car_ownership_extrapolated",
    "car_ownership_value_source",
]

annual_values = annual_final[
    [
        "counter",
        "calendar_year",
        *OUTPUT_COLUMNS,
    ]
].copy()

# Drop old derived columns before merging, allowing the
# script to be rerun safely against the original master file.

df = df.drop(
    columns=[
        column
        for column in OUTPUT_COLUMNS
        if column in df.columns
    ]
)

df = df.merge(
    annual_values,
    on=["counter", "calendar_year"],
    how="left",
    validate="many_to_one"
)


# ============================================================
# FINAL DAILY DATA VALIDATION
# ============================================================

if len(df) != original_rows:

    raise RuntimeError(
        "Daily observation count changed during processing."
    )

if df.duplicated(
    subset=["date", "counter"]
).any():

    raise RuntimeError(
        "Duplicate date-counter observations found."
    )

print("Daily dataset validation passed.")


# ============================================================
# COVERAGE REPORT
# ============================================================

print("\nCar ownership status by year:")

status = (
    df[
        [
            "counter",
            "calendar_year",
            "car_ownership_data_observed",
            "car_ownership_interpolated",
            "car_ownership_extrapolated",
        ]
    ]
    .drop_duplicates(
        subset=["counter", "calendar_year"]
    )
)

coverage = (
    status.groupby("calendar_year")
    .agg(
        counters=("counter", "nunique"),
        observed=("car_ownership_data_observed", "sum"),
        interpolated=("car_ownership_interpolated", "sum"),
        extrapolated=("car_ownership_extrapolated", "sum"),
    )
)

coverage["unavailable"] = (
    coverage["counters"]
    - coverage["observed"]
    - coverage["interpolated"]
    - coverage["extrapolated"]
)

print(coverage.to_string())


# ============================================================
# GROWTH RATE REPORT
# ============================================================

print("\nAverage annual growth rates by counter area:")

rate_columns = [
    "counter",
    "variable",
    "average_annual_growth_rate_pct",
    "average_annual_absolute_change",
    "method",
]

print(
    growth_report[rate_columns].round(3).to_string(
        index=False
    )
)


# ============================================================
# SAVE OUTPUTS
# ============================================================

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Remove internal processing columns.

df = df.drop(
    columns=[
        "calendar_year",
        "_source_available",
    ],
    errors="ignore"
)

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

growth_report.to_csv(
    GROWTH_REPORT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nProcessing completed successfully.")

print(f"Final dataset: {OUTPUT_FILE}")
print(f"Growth rate report: {GROWTH_REPORT_FILE}")

print(f"Daily observations: {len(df):,}")
print(f"Final columns: {len(df.columns):,}")
