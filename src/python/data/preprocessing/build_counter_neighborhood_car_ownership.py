
"""
Build neighbourhood car-ownership indicators for Helsinki bicycle counters.

Geographical reference:
    Helsinki statistical-area boundaries 2024

Spatial method:
    Counter's own statistical area + directly adjacent areas

Observation years:
    2015, 2017, 2020, 2022

Inputs:
    resources/data/interim/
        counter_statistical_area_neighborhoods.csv

    resources/data/interim/
        helsinki_car_ownership_by_statistical_area.csv

Outputs:
    resources/data/interim/
        counter_neighborhood_car_ownership_long.csv

    resources/data/interim/
        counter_neighborhood_car_ownership_by_year.csv
"""

from pathlib import Path
import unicodedata
import re

import pandas as pd


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[4]

INTERIM_DIR = (
    ROOT / "resources" / "data" / "interim"
)

NEIGHBORHOOD_FILE = (
    INTERIM_DIR / "counter_statistical_area_neighborhoods.csv"
)

CAR_OWNERSHIP_FILE = (
    INTERIM_DIR / "helsinki_car_ownership_by_statistical_area.csv"
)

LONG_OUTPUT = (
    INTERIM_DIR / "counter_neighborhood_car_ownership_long.csv"
)

SUMMARY_OUTPUT = (
    INTERIM_DIR / "counter_neighborhood_car_ownership_by_year.csv"
)

EXPECTED_YEARS = [2015, 2017, 2020, 2022]

INTERIM_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def normalise_counter(value):
    """Create consistent counter identifiers."""

    value = str(value).strip().casefold()

    value = unicodedata.normalize("NFKD", value)

    value = "".join(
        character
        for character in value
        if not unicodedata.combining(character)
    )

    value = re.sub(r"[^a-z0-9]", "", value)

    return value


def normalise_area_code(value):
    """Convert statistical-area codes to three-digit strings."""

    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    if value.isdigit():
        return value.zfill(3)

    return None


def require_columns(df, columns, dataset_name):
    """Check required columns."""

    missing = [
        column
        for column in columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing columns: {missing}"
        )


def calculate_percentage(numerator, denominator):
    """Calculate a percentage safely."""

    if pd.isna(numerator) or pd.isna(denominator):
        return float("nan")

    if denominator <= 0:
        return float("nan")

    return numerator / denominator * 100


def get_aggregate(records, area_codes, variable):
    """Sum an area-level count across a specified group."""

    values = []

    for code in area_codes:

        record = records.get(code)

        if record is None:
            return float("nan")

        value = record.get(variable)

        if pd.isna(value):
            return float("nan")

        values.append(value)

    return sum(values)


def calculate_group_metrics(records, area_codes, prefix):
    """
    Aggregate household counts and calculate derived
    car-ownership indicators.

    Percentages are calculated after summing the underlying
    household counts, never by averaging area percentages.
    """

    total_households = get_aggregate(
        records,
        area_codes,
        "total_households"
    )

    total_persons = get_aggregate(
        records,
        area_codes,
        "total_persons"
    )

    households_with_under18_children = get_aggregate(
        records,
        area_codes,
        "households_with_under18_children"
    )

    households_with_1_car = get_aggregate(
        records,
        area_codes,
        "households_with_1_car"
    )

    households_with_2plus_cars = get_aggregate(
        records,
        area_codes,
        "households_with_2plus_cars"
    )

    households_with_any_car = get_aggregate(
        records,
        area_codes,
        "households_with_any_car"
    )

    households_without_car = get_aggregate(
        records,
        area_codes,
        "households_without_car"
    )

    # Verify the aggregate household counts.
    if pd.notna(total_households):

        if total_households > 0:

            if (
                pd.notna(households_with_any_car)
                and households_with_any_car > total_households
            ):
                raise ValueError(
                    f"Car-owning households exceed total "
                    f"households for {prefix}."
                )

    return {

        f"{prefix}_total_households": total_households,

        f"{prefix}_total_persons": total_persons,

        f"{prefix}_households_with_under18_children": (
            households_with_under18_children
        ),

        f"{prefix}_households_with_1_car": (
            households_with_1_car
        ),

        f"{prefix}_households_with_2plus_cars": (
            households_with_2plus_cars
        ),

        f"{prefix}_households_with_any_car": (
            households_with_any_car
        ),

        f"{prefix}_households_without_car": (
            households_without_car
        ),

        f"{prefix}_car_owning_household_share_pct": (
            calculate_percentage(
                households_with_any_car,
                total_households
            )
        ),

        f"{prefix}_car_free_household_share_pct": (
            calculate_percentage(
                households_without_car,
                total_households
            )
        ),

        f"{prefix}_one_car_household_share_pct": (
            calculate_percentage(
                households_with_1_car,
                total_households
            )
        ),

        f"{prefix}_two_plus_car_household_share_pct": (
            calculate_percentage(
                households_with_2plus_cars,
                total_households
            )
        ),

        f"{prefix}_under18_household_share_pct": (
            calculate_percentage(
                households_with_under18_children,
                total_households
            )
        )
    }


# ============================================================
# 3. LOAD COUNTER NEIGHBOURHOOD DEFINITIONS
# ============================================================

print("\nLoading counter neighbourhood definitions...")

if not NEIGHBORHOOD_FILE.exists():
    raise FileNotFoundError(NEIGHBORHOOD_FILE)

neighborhoods = pd.read_csv(
    NEIGHBORHOOD_FILE,
    dtype={
        "counter": str,
        "own_statistical_area_code": str
    },
    encoding="utf-8"
)

require_columns(
    neighborhoods,
    [
        "counter",
        "own_statistical_area_code",
        "adjacent_statistical_area_codes"
    ],
    "Counter neighbourhood dataset"
)

neighborhoods["counter_key"] = (
    neighborhoods["counter"]
    .apply(normalise_counter)
)

neighborhoods["own_statistical_area_code"] = (
    neighborhoods["own_statistical_area_code"]
    .apply(normalise_area_code)
)

if neighborhoods["counter_key"].duplicated().any():
    raise ValueError(
        "Duplicate counter neighbourhood definitions found."
    )

print("Number of counters:", len(neighborhoods))


# ============================================================
# 4. LOAD CAR OWNERSHIP DATA
# ============================================================

print("\nLoading car-ownership data...")

if not CAR_OWNERSHIP_FILE.exists():
    raise FileNotFoundError(CAR_OWNERSHIP_FILE)

car = pd.read_csv(
    CAR_OWNERSHIP_FILE,
    dtype={
        "statistical_area_code": str
    },
    encoding="utf-8"
)

require_columns(
    car,
    [
        "statistical_area_code",
        "statistical_area_name",
        "year",
        "total_households",
        "total_persons",
        "households_with_under18_children",
        "households_with_1_car",
        "households_with_2plus_cars",
        "households_with_any_car",
        "households_without_car"
    ],
    "Car ownership dataset"
)

car["statistical_area_code"] = (
    car["statistical_area_code"]
    .apply(normalise_area_code)
)

car["year"] = pd.to_numeric(
    car["year"],
    errors="raise"
).astype(int)

if sorted(car["year"].unique()) != EXPECTED_YEARS:
    raise ValueError(
        f"Unexpected car-ownership years: "
        f"{sorted(car['year'].unique())}"
    )

count_columns = [
    "total_households",
    "total_persons",
    "households_with_under18_children",
    "households_with_1_car",
    "households_with_2plus_cars",
    "households_with_any_car",
    "households_without_car"
]

for column in count_columns:

    car[column] = pd.to_numeric(
        car[column],
        errors="coerce"
    )

if car.duplicated(
    ["statistical_area_code", "year"]
).any():
    raise ValueError(
        "Duplicate statistical-area/year records found."
    )

print("Car ownership observations:", len(car))
print("Statistical areas:", car["statistical_area_code"].nunique())
print("Years:", sorted(car["year"].unique()))


# ============================================================
# 5. CREATE STATISTICAL-AREA LOOKUP
# ============================================================

print("\nPreparing statistical-area lookup...")

area_lookup = {}

area_name_lookup = {}

for _, row in car.iterrows():

    code = row["statistical_area_code"]
    year = row["year"]

    if code is None:
        raise ValueError("Missing statistical-area code.")

    if (code, year) not in area_lookup:
        area_lookup[(code, year)] = {}

    area_lookup[(code, year)] = {
        column: row[column]
        for column in count_columns
    }

    area_name_lookup[code] = (
        row["statistical_area_name"]
    )

available_area_codes = set(
    car["statistical_area_code"].unique()
)


# ============================================================
# 6. VALIDATE NEIGHBOURHOOD AREA CODES
# ============================================================

print("\nValidating neighbourhood statistical areas...")

all_required_codes = set()

for _, row in neighborhoods.iterrows():

    own_code = row["own_statistical_area_code"]

    adjacent_codes = [
        normalise_area_code(code)
        for code in str(
            row["adjacent_statistical_area_codes"]
        ).split(";")
        if code.strip()
        and str(code).strip().lower() != "nan"
    ]

    if own_code in adjacent_codes:
        raise ValueError(
            f"Own area {own_code} appears among its neighbours "
            f"for counter {row['counter']}."
        )

    if len(adjacent_codes) != len(set(adjacent_codes)):
        raise ValueError(
            f"Duplicate adjacent areas for counter {row['counter']}."
        )

    all_required_codes.add(own_code)
    all_required_codes.update(adjacent_codes)

missing_codes = (
    all_required_codes - available_area_codes
)

if missing_codes:
    raise ValueError(
        "Statistical areas missing from car ownership dataset: "
        f"{sorted(missing_codes)}"
    )

print("All neighbourhood area codes have car-ownership data.")


# ============================================================
# 7. BUILD LONG-FORM DATASET
# ============================================================

print("\nBuilding long-form car-ownership data...")

long_records = []

for _, neighborhood in neighborhoods.iterrows():

    counter = neighborhood["counter"]

    own_code = neighborhood["own_statistical_area_code"]

    adjacent_codes = [
        normalise_area_code(code)
        for code in str(
            neighborhood["adjacent_statistical_area_codes"]
        ).split(";")
        if code.strip()
        and str(code).strip().lower() != "nan"
    ]

    local_codes = [own_code] + adjacent_codes

    for year in EXPECTED_YEARS:

        for code in local_codes:

            area_data = area_lookup.get(
                (code, year)
            )

            if area_data is None:
                raise ValueError(
                    f"Missing data for area {code}, year {year}."
                )

            record = {

                "counter": counter,

                "year": year,

                "own_statistical_area_code": own_code,

                "statistical_area_code_included": code,

                "statistical_area_name": area_name_lookup[code],

                "area_role": (
                    "own"
                    if code == own_code
                    else "adjacent"
                )
            }

            record.update(area_data)

            long_records.append(record)


car_long = pd.DataFrame(long_records)

car_long = car_long.sort_values(
    [
        "counter",
        "year",
        "area_role",
        "statistical_area_code_included"
    ]
).reset_index(drop=True)


# ============================================================
# 8. BUILD COUNTER-LEVEL NEIGHBOURHOOD SUMMARY
# ============================================================

print("\nCalculating neighbourhood car ownership...")

summary_records = []

for _, neighborhood in neighborhoods.iterrows():

    counter = neighborhood["counter"]

    own_code = neighborhood["own_statistical_area_code"]

    adjacent_codes = [
        normalise_area_code(code)
        for code in str(
            neighborhood["adjacent_statistical_area_codes"]
        ).split(";")
        if code.strip()
        and str(code).strip().lower() != "nan"
    ]

    local_codes = [own_code] + adjacent_codes

    for year in EXPECTED_YEARS:

        year_records = {
            code: area_lookup[(code, year)]
            for code in local_codes
        }

        # Calculate own-area indicators.
        own_metrics = calculate_group_metrics(
            year_records,
            [own_code],
            "own"
        )

        # Calculate adjacent-area indicators.
        adjacent_metrics = calculate_group_metrics(
            year_records,
            adjacent_codes,
            "adjacent"
        )

        # Calculate combined local-neighbourhood indicators.
        local_metrics = calculate_group_metrics(
            year_records,
            local_codes,
            "local"
        )

        record = {

            "counter": counter,

            "year": year,

            "own_statistical_area_code": own_code,

            "own_statistical_area_name": (
                area_name_lookup[own_code]
            ),

            "adjacent_statistical_area_codes": ";".join(
                adjacent_codes
            ),

            "adjacent_statistical_area_count": len(
                adjacent_codes
            ),

            "local_statistical_area_count": len(
                local_codes
            )
        }

        record.update(own_metrics)
        record.update(adjacent_metrics)
        record.update(local_metrics)

        summary_records.append(record)


car_summary = pd.DataFrame(
    summary_records
)

car_summary = car_summary.sort_values(
    ["counter", "year"]
).reset_index(drop=True)


# ============================================================
# 9. VALIDATE AGGREGATED RESULTS
# ============================================================

print("\nValidating aggregated car-ownership data...")

expected_rows = len(neighborhoods) * len(EXPECTED_YEARS)

if len(car_summary) != expected_rows:
    raise ValueError(
        f"Expected {expected_rows} counter/year observations, "
        f"received {len(car_summary)}."
    )

if car_summary.duplicated(["counter", "year"]).any():
    raise ValueError(
        "Duplicate counter/year observations found."
    )

# Verify car-owning and car-free households add up correctly.
check = (
    car_summary["local_households_with_any_car"]
    + car_summary["local_households_without_car"]
)

if not (
    check == car_summary["local_total_households"]
).all():
    raise ValueError(
        "Local car-owning and car-free households do not "
        "sum to total households."
    )

# Verify rates sum to 100%.
rate_sum = (
    car_summary["local_car_owning_household_share_pct"]
    + car_summary["local_car_free_household_share_pct"]
)

if not (
    (rate_sum - 100).abs() < 1e-8
).all():
    raise ValueError(
        "Local car ownership and car-free rates do not sum to 100%."
    )

if car_summary.isna().any().any():
    raise ValueError(
        "Missing values found in aggregated car-ownership results."
    )


# ============================================================
# 10. SAVE OUTPUT DATASETS
# ============================================================

car_long.to_csv(
    LONG_OUTPUT,
    index=False,
    encoding="utf-8"
)

car_summary.to_csv(
    SUMMARY_OUTPUT,
    index=False,
    encoding="utf-8"
)


# ============================================================
# 11. DATA QUALITY REPORT
# ============================================================

print("\n========== NEIGHBOURHOOD CAR OWNERSHIP REPORT ==========")

print("\nNumber of counters:")
print(car_summary["counter"].nunique())

print("\nObservation years:")
print(EXPECTED_YEARS)

print("\nSummary dataset dimensions:")
print(car_summary.shape)

print("\nLong dataset dimensions:")
print(car_long.shape)

print("\nMissing values:")
print(car_summary.isna().sum().sum())

print("\nLocal car-ownership rate (%):")

print(
    car_summary[
        "local_car_owning_household_share_pct"
    ].describe().round(2)
)

print("\nLocal car-free household rate (%):")

print(
    car_summary[
        "local_car_free_household_share_pct"
    ].describe().round(2)
)

print("\n2022 car ownership by counter:")

print(
    car_summary[
        car_summary["year"] == 2022
    ][
        [
            "counter",
            "own_statistical_area_name",
            "local_total_households",
            "local_car_owning_household_share_pct",
            "local_car_free_household_share_pct"
        ]
    ]
    .sort_values(
        "local_car_owning_household_share_pct"
    )
    .to_string(index=False)
)

print("\nSaved files:")
print(LONG_OUTPUT)
print(SUMMARY_OUTPUT)

print("\n=========================================================")
