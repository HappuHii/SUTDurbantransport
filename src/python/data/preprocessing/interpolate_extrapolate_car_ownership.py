"""Interpolate and extrapolate Helsinki car-ownership data.

Input:
    resources/data/processed/winter_cycling_complete_dataset.csv

Outputs:
    resources/data/processed/winter_cycling_complete_dataset_interpolated_car_ownership.csv
    resources/data/processed/car_ownership_growth_rates_by_counter.csv

2013 Helsinki car-ownership values are aggregated to each counter's
    local neighbourhood using the existing counter-to-statistical-area
    neighbourhood mapping. These values are used as the left endpoint
    to linearly interpolate 2014 between 2013 and 2015.

    The 2023 and 2024 values continue to use each counter area's
    compound annual growth rate (CAGR) calculated from observed
    Helsinki values from 2015 to 2022.

Annual treatment:
    2013, 2015, 2017, 2020, 2022: observed
    2014, 2016, 2018, 2019, 2021: linear interpolation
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
INTERIM_DIR = ROOT / "resources" / "data" / "interim"
PROCESSED_DIR = ROOT / "resources" / "data" / "processed"

INPUT_FILE = PROCESSED_DIR / "winter_cycling_complete_dataset.csv"
CAR_OWNERSHIP_SOURCE_FILE = (
    INTERIM_DIR / "helsinki_car_ownership_by_statistical_area.csv"
)
COUNTER_NEIGHBOURHOODS_FILE = (
    INTERIM_DIR / "counter_statistical_area_neighborhoods.csv"
)
OUTPUT_FILE = (
    PROCESSED_DIR
    / "winter_cycling_complete_dataset_interpolated_car_ownership.csv"
)
GROWTH_REPORT_FILE = (
    PROCESSED_DIR / "car_ownership_growth_rates_by_counter.csv"
)

BACKCAST_YEARS = []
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


def clean_area_code(value) -> str:
    """Standardise statistical-area codes for joining source and mapping files."""
    if pd.isna(value):
        return ""
    code = str(value).strip()
    if code.endswith(".0"):
        code = code[:-2]
    return code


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

# Add 2013 neighbourhood observations as the left endpoint for 2014
# interpolation. The daily cycling dataset starts in 2014, so 2013 must
# be aggregated from the standardised source using the existing
# counter-to-statistical-area neighbourhood mapping.
print("\nLoading 2013 Helsinki car-ownership observations...")
if not CAR_OWNERSHIP_SOURCE_FILE.exists():
    raise FileNotFoundError(
        f"Standardised car-ownership source not found: {CAR_OWNERSHIP_SOURCE_FILE}. "
        "Run standardize_car_ownership_data.py first."
    )
if not COUNTER_NEIGHBOURHOODS_FILE.exists():
    raise FileNotFoundError(
        f"Counter neighbourhood mapping not found: {COUNTER_NEIGHBOURHOODS_FILE}. "
        "Use the existing counter statistical-area neighbourhood mapping."
    )

car_source = pd.read_csv(
    CAR_OWNERSHIP_SOURCE_FILE,
    encoding="utf-8-sig",
    low_memory=False,
)
required_source_columns = [
    "statistical_area_code",
    "year",
    "total_households",
    "households_with_1_car",
    "households_with_2plus_cars",
]
missing_source_columns = [
    column for column in required_source_columns
    if column not in car_source.columns
]
if missing_source_columns:
    raise ValueError(
        "Standardised car-ownership file is missing columns: "
        f"{missing_source_columns}"
    )

car_source["year"] = pd.to_numeric(car_source["year"], errors="coerce")
car_2013 = car_source.loc[car_source["year"] == 2013].copy()
if car_2013.empty:
    raise ValueError("No Helsinki statistical-area car-ownership records for 2013 were found.")

car_2013["statistical_area_code"] = car_2013["statistical_area_code"].map(clean_area_code)
for column in ["total_households", "households_with_1_car", "households_with_2plus_cars"]:
    car_2013[column] = pd.to_numeric(car_2013[column], errors="coerce")
if car_2013[required_source_columns[2:]].isna().any().any():
    raise ValueError("Missing or non-numeric household values in the 2013 Helsinki source data.")
if car_2013["statistical_area_code"].duplicated().any():
    raise ValueError("Duplicate Helsinki statistical-area codes found in the 2013 source data.")
if len(car_2013) != 34:
    raise ValueError(f"Expected 34 Helsinki statistical areas in 2013; found {len(car_2013)}.")

neighbourhoods = pd.read_csv(
    COUNTER_NEIGHBOURHOODS_FILE,
    encoding="utf-8-sig",
    dtype=str,
)
if "counter" not in neighbourhoods.columns:
    raise ValueError("Counter neighbourhood mapping must contain a 'counter' column.")
if "local_statistical_area_codes" not in neighbourhoods.columns:
    raise ValueError(
        "Counter neighbourhood mapping must contain "
        "'local_statistical_area_codes'."
    )

neighbourhoods["counter"] = neighbourhoods["counter"].astype(str).str.strip()
# The existing mapping stores each counter's own and adjacent
# statistical-area codes in one semicolon-separated field.
# Split and explode that field so each area can be matched to 2013 data.
neighbourhoods["_area_code"] = (
    neighbourhoods["local_statistical_area_codes"]
    .fillna("")
    .astype(str)
    .str.split(";")
)
neighbourhoods = neighbourhoods.explode("_area_code")
neighbourhoods["_area_code"] = neighbourhoods["_area_code"].map(clean_area_code)
neighbourhoods = neighbourhoods[neighbourhoods["_area_code"] != ""].copy()
car_2013 = car_2013.rename(columns={
    "households_with_1_car": "local_one_car_households_estimated",
    "households_with_2plus_cars": "local_two_plus_car_households_estimated",
})

local_2013 = neighbourhoods[["counter", "_area_code"]].merge(
    car_2013[[
        "statistical_area_code",
        "total_households",
        "local_one_car_households_estimated",
        "local_two_plus_car_households_estimated",
    ]],
    left_on="_area_code",
    right_on="statistical_area_code",
    how="left",
    validate="many_to_one",
)
if local_2013["total_households"].isna().any():
    missing_areas = sorted(local_2013.loc[
        local_2013["total_households"].isna(), "_area_code"
    ].dropna().unique().tolist())
    raise ValueError(
        "Some counter neighbourhood statistical areas have no 2013 source data: "
        f"{missing_areas}"
    )

local_2013 = (
    local_2013.groupby("counter", as_index=False)[
        [
            "total_households",
            "local_one_car_households_estimated",
            "local_two_plus_car_households_estimated",
        ]
    ].sum()
)
local_2013 = local_2013.rename(
    columns={"total_households": "local_total_households"}
)
local_2013["local_households_with_any_car"] = (
    local_2013["local_one_car_households_estimated"]
    + local_2013["local_two_plus_car_households_estimated"]
)
local_2013["local_one_car_household_share_pct"] = (
    local_2013["local_one_car_households_estimated"]
    / local_2013["local_total_households"] * 100
)
local_2013["local_two_plus_car_household_share_pct"] = (
    local_2013["local_two_plus_car_households_estimated"]
    / local_2013["local_total_households"] * 100
)
local_2013["car_ownership_data_observed"] = True
local_2013["calendar_year"] = 2013

# Match counter names without being affected by Finnish diacritics
# (for example, Eteläesplanadi and Etelaesplanadi), while retaining
# the counter labels from the integrated cycling dataset.
import unicodedata

def normalise_counter_name(value):
    value = unicodedata.normalize("NFKD", str(value))
    value = "".join(char for char in value if not unicodedata.combining(char))
    return value.strip().casefold()

annual_counter_names = annual[["counter"]].drop_duplicates().copy()
annual_counter_names["_counter_key"] = annual_counter_names["counter"].map(
    normalise_counter_name
)
local_2013["_counter_key"] = local_2013["counter"].map(normalise_counter_name)

base_counters = set(annual_counter_names["_counter_key"])
anchor_counters = set(local_2013["_counter_key"])
if base_counters != anchor_counters:
    raise ValueError(
        "Counter names in the 2013 neighbourhood data do not match the "
        f"integrated dataset. Missing 2013 counters: "
        f"{sorted(base_counters - anchor_counters)}; "
        f"additional 2013 counters: {sorted(anchor_counters - base_counters)}"
    )
if local_2013["_counter_key"].duplicated().any() or len(local_2013) != df["counter"].nunique():
    raise ValueError("Expected exactly one 2013 neighbourhood record for every cycling counter.")

local_2013 = local_2013.drop(columns=["counter"]).merge(
    annual_counter_names,
    on="_counter_key",
    how="left",
    validate="one_to_one",
).drop(columns=["_counter_key"])

local_2013 = local_2013[
    [
        "counter",
        "calendar_year",
        *COUNT_COLUMNS,
        *SHARE_COLUMNS,
        "car_ownership_data_observed",
    ]
]
annual = pd.concat([annual, local_2013], ignore_index=True)
print(f"Added 2013 neighbourhood observations for {len(local_2013)} counters.")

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
# INTERPOLATE INTERNAL GAPS, INCLUDING 2014 FROM 2013-2015, THEN FORECAST 2023-24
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
        actual_values = group.loc[
            original_observed & (group.index >= 2015), col
        ].dropna()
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

    # 2014 is now an internal gap between observed 2013 and 2015 values.
    # Only 2023-2024 require forward extrapolation.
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
