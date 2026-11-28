
"""
Build neighbourhood income data for each Helsinki bicycle counter.

Method:
    1. Identify the counter's own postal-code area.
    2. Find postal-code polygons sharing a boundary with it.
    3. Include the counter's own area and its first-order neighbours.
    4. Retrieve income for every area and year.
    5. Calculate own-area, adjacent-area and combined income indicators.

Inputs:
    resources/data/interim/counter_postal_code_mapping.csv
    resources/data/interim/pks_postal_code_areas_00.gpkg
    resources/data/interim/paavo_median_income_by_postal_code.csv

Outputs:
    resources/data/interim/counter_postal_code_neighborhoods.csv
    resources/data/interim/counter_neighborhood_income_long.csv
    resources/data/interim/counter_neighborhood_income_by_year.csv
"""

from pathlib import Path

import geopandas as gpd
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[4]

INTERIM_DIR = ROOT / "resources" / "data" / "interim"

COUNTER_MAPPING_FILE = (
    INTERIM_DIR / "counter_postal_code_mapping.csv"
)

POSTAL_AREA_FILE = (
    INTERIM_DIR / "pks_postal_code_areas_00.gpkg"
)

INCOME_FILE = (
    INTERIM_DIR / "paavo_median_income_by_postal_code.csv"
)

NEIGHBORHOOD_FILE = (
    INTERIM_DIR / "counter_postal_code_neighborhoods.csv"
)

LONG_INCOME_FILE = (
    INTERIM_DIR / "counter_neighborhood_income_long.csv"
)

SUMMARY_FILE = (
    INTERIM_DIR / "counter_neighborhood_income_by_year.csv"
)

INTERIM_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CRS = "EPSG:3879"

# Minimum shared boundary length in metres.
# This excludes areas that touch at a single corner.
MIN_SHARED_BOUNDARY_M = 0.1


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def normalise_postal_code(value):
    """Convert postal-code values into five-character strings."""

    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    if value.isdigit() and len(value) <= 5:
        return value.zfill(5)

    return value


def repair_encoding(value):
    """Repair common UTF-8/Windows-1252 mojibake."""

    if not isinstance(value, str):
        return value

    if "Ã" in value or "Â" in value:

        try:
            return value.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return value

    return value


def safe_mean(values):
    """Calculate a mean without treating missing values as zero."""

    values = pd.Series(values, dtype="float64").dropna()

    if values.empty:
        return float("nan")

    return values.mean()


# ============================================================
# 3. LOAD COUNTER-TO-POSTAL-CODE MAPPING
# ============================================================

print("\nLoading counter-to-postal-code mapping...")

if not COUNTER_MAPPING_FILE.exists():
    raise FileNotFoundError(COUNTER_MAPPING_FILE)

mapping = pd.read_csv(
    COUNTER_MAPPING_FILE,
    dtype={
        "piste": str,
        "postal_code": str
    },
    encoding="utf-8"
)

mapping["piste"] = (
    mapping["piste"]
    .str.strip()
    .apply(repair_encoding)
)

mapping["postal_code"] = (
    mapping["postal_code"]
    .apply(normalise_postal_code)
)

if mapping["piste"].duplicated().any():
    raise ValueError("Duplicate counter identifiers found.")

if mapping["postal_code"].isna().any():
    raise ValueError(
        "Some counters do not have a postal-code assignment."
    )

if not mapping["postal_code"].str.startswith("00").all():
    raise ValueError(
        "A counter has a postal code outside the 00xxx scope."
    )

print("Number of counters:", len(mapping))


# ============================================================
# 4. LOAD POSTAL-CODE POLYGONS
# ============================================================

print("\nLoading postal-code polygons...")

if not POSTAL_AREA_FILE.exists():
    raise FileNotFoundError(POSTAL_AREA_FILE)

postal_areas = gpd.read_file(
    POSTAL_AREA_FILE,
    layer="postal_areas_00"
)

if postal_areas.crs is None:
    raise ValueError(
        "Postal-code polygons have no coordinate reference system."
    )

if "postal_code" not in postal_areas.columns:
    raise ValueError(
        "The polygon GeoPackage does not contain "
        "a 'postal_code' column."
    )

postal_areas["postal_code"] = (
    postal_areas["postal_code"]
    .apply(normalise_postal_code)
)

postal_areas = postal_areas[
    postal_areas["postal_code"].notna()
    & postal_areas["postal_code"].str.startswith("00")
].copy()

postal_areas = postal_areas.to_crs(TARGET_CRS)

# Dissolve in case a postal code has multiple polygon features.
postal_areas = postal_areas.dissolve(
    by="postal_code",
    as_index=False
)

print("Number of postal-code areas:", len(postal_areas))
print("Coordinate reference system:", postal_areas.crs)


# ============================================================
# 5. CHECK THAT ALL COUNTER POSTAL CODES EXIST
# ============================================================

available_codes = set(postal_areas["postal_code"])

missing_codes = (
    set(mapping["postal_code"])
    - available_codes
)

if missing_codes:
    raise ValueError(
        "The following counter postal codes are missing "
        f"from the polygon dataset: {missing_codes}"
    )


# ============================================================
# 6. BUILD POSTAL-CODE ADJACENCY MATRIX
# ============================================================

print("\nCalculating postal-code adjacency...")

postal_areas = postal_areas.sort_values(
    "postal_code"
).reset_index(drop=True)

adjacency = {}

for _, area in postal_areas.iterrows():

    own_code = area["postal_code"]
    own_boundary = area.geometry.boundary

    adjacent_codes = []

    for _, other_area in postal_areas.iterrows():

        other_code = other_area["postal_code"]

        if own_code == other_code:
            continue

        # Calculate the length of the shared boundary.
        shared_boundary = (
            own_boundary
            .intersection(other_area.geometry.boundary)
            .length
        )

        if shared_boundary > MIN_SHARED_BOUNDARY_M:
            adjacent_codes.append(other_code)

    adjacency[own_code] = sorted(adjacent_codes)

print("Adjacency calculated.")


# ============================================================
# 7. CREATE COUNTER NEIGHBOURHOOD MAPPING
# ============================================================

print("\nBuilding counter neighbourhoods...")

neighborhood_records = []

for _, counter in mapping.iterrows():

    counter_id = counter["piste"]
    own_code = counter["postal_code"]

    adjacent_codes = adjacency.get(own_code, [])

    local_codes = sorted(
        set([own_code] + adjacent_codes)
    )

    neighborhood_records.append({

        "counter": counter_id,

        "own_postal_code": own_code,

        "adjacent_postal_codes": ";".join(
            adjacent_codes
        ),

        "local_postal_codes": ";".join(
            local_codes
        ),

        "adjacent_postal_code_count": len(
            adjacent_codes
        ),

        "local_postal_code_count": len(
            local_codes
        )
    })


neighborhoods = pd.DataFrame(
    neighborhood_records
)

neighborhoods.to_csv(
    NEIGHBORHOOD_FILE,
    index=False,
    encoding="utf-8"
)

print("Neighbourhood mapping created.")


# ============================================================
# 8. LOAD MEDIAN INCOME DATA
# ============================================================

print("\nLoading median income data...")

if not INCOME_FILE.exists():
    raise FileNotFoundError(INCOME_FILE)

income = pd.read_csv(
    INCOME_FILE,
    dtype={"postal_code": str}
)

income["postal_code"] = (
    income["postal_code"]
    .apply(normalise_postal_code)
)

income["year"] = pd.to_numeric(
    income["year"],
    errors="raise"
).astype(int)

income["median_disposable_income_eur"] = pd.to_numeric(
    income["median_disposable_income_eur"],
    errors="coerce"
)

income = income[
    income["postal_code"].str.startswith("00")
].copy()

if income.duplicated(["postal_code", "year"]).any():
    raise ValueError(
        "Duplicate postal-code/year income observations found."
    )

income_lookup = (
    income.set_index(
        ["postal_code", "year"]
    )["median_disposable_income_eur"]
    .to_dict()
)

years = sorted(income["year"].unique())

print("Income years:", years)
print("Postal-code areas with income:", income["postal_code"].nunique())


# ============================================================
# 9. CREATE LONG-FORM NEIGHBOURHOOD INCOME DATA
# ============================================================

print("\nBuilding long-form neighbourhood income dataset...")

long_records = []

for _, neighborhood in neighborhoods.iterrows():

    counter_id = neighborhood["counter"]

    own_code = neighborhood["own_postal_code"]

    adjacent_codes = (
        neighborhood["adjacent_postal_codes"].split(";")
        if neighborhood["adjacent_postal_codes"]
        else []
    )

    for year in years:

        # Include the counter's own area and each adjacent area.
        for postal_code in [own_code] + adjacent_codes:

            area_income = income_lookup.get(
                (postal_code, year),
                float("nan")
            )

            long_records.append({

                "counter": counter_id,

                "year": year,

                "own_postal_code": own_code,

                "postal_code_included": postal_code,

                "area_role": (
                    "own"
                    if postal_code == own_code
                    else "adjacent"
                ),

                "median_disposable_income_eur": area_income,

                "income_available": pd.notna(area_income)
            })


long_income = pd.DataFrame(long_records)

long_income = long_income.sort_values(
    ["counter", "year", "area_role", "postal_code_included"]
).reset_index(drop=True)

long_income.to_csv(
    LONG_INCOME_FILE,
    index=False,
    encoding="utf-8"
)


# ============================================================
# 10. CALCULATE INCOME INDICATORS PER COUNTER AND YEAR
# ============================================================

print("\nCalculating neighbourhood income indicators...")

summary_records = []

for _, neighborhood in neighborhoods.iterrows():

    counter_id = neighborhood["counter"]

    own_code = neighborhood["own_postal_code"]

    adjacent_codes = (
        neighborhood["adjacent_postal_codes"].split(";")
        if neighborhood["adjacent_postal_codes"]
        else []
    )

    local_codes = [own_code] + adjacent_codes

    for year in years:

        own_income = income_lookup.get(
            (own_code, year),
            float("nan")
        )

        adjacent_values = [
            income_lookup.get(
                (code, year),
                float("nan")
            )
            for code in adjacent_codes
        ]

        local_values = [
            income_lookup.get(
                (code, year),
                float("nan")
            )
            for code in local_codes
        ]

        valid_adjacent = [
            value
            for value in adjacent_values
            if pd.notna(value)
        ]

        valid_local = [
            value
            for value in local_values
            if pd.notna(value)
        ]

        summary_records.append({

            "counter": counter_id,

            "year": year,

            "own_postal_code": own_code,

            "own_median_income_eur": own_income,

            "adjacent_postal_codes": ";".join(
                adjacent_codes
            ),

            "adjacent_postal_code_count": len(
                adjacent_codes
            ),

            "adjacent_income_available_count": len(
                valid_adjacent
            ),

            "adjacent_mean_income_eur": safe_mean(
                adjacent_values
            ),

            "adjacent_median_income_eur": (
                pd.Series(valid_adjacent).median()
                if valid_adjacent else float("nan")
            ),

            "local_mean_income_eur": safe_mean(
                local_values
            ),

            "local_median_income_eur": (
                pd.Series(valid_local).median()
                if valid_local else float("nan")
            ),

            "local_income_available_count": len(
                valid_local
            ),

            "local_postal_code_count": len(
                local_codes
            )
        })


summary = pd.DataFrame(summary_records)

summary = summary.sort_values(
    ["counter", "year"]
).reset_index(drop=True)

summary.to_csv(
    SUMMARY_FILE,
    index=False,
    encoding="utf-8"
)


# ============================================================
# 11. VALIDATION
# ============================================================

if neighborhoods["counter"].nunique() != len(mapping):
    raise ValueError(
        "Neighbourhood mapping does not contain "
        "exactly one record per counter."
    )

if summary.duplicated(["counter", "year"]).any():
    raise ValueError(
        "Duplicate counter/year income observations found."
    )

if not summary["own_postal_code"].str.startswith("00").all():
    raise ValueError(
        "Unexpected postal-code prefix found."
    )


# ============================================================
# 12. DATA QUALITY REPORT
# ============================================================

print("\n========== COUNTER NEIGHBOURHOOD REPORT ==========")

print("\nNumber of counters:")
print(neighborhoods["counter"].nunique())

print("\nNeighbourhood mapping:")
print(
    neighborhoods[
        [
            "counter",
            "own_postal_code",
            "adjacent_postal_codes",
            "adjacent_postal_code_count"
        ]
    ].to_string(index=False)
)

print("\nIncome dataset dimensions:")
print(summary.shape)

print("\nIncome years:")
print(years)

print("\nMissing own-area income observations:")
print(summary["own_median_income_eur"].isna().sum())

print("\nMissing adjacent-area mean income observations:")
print(summary["adjacent_mean_income_eur"].isna().sum())

print("\nMissing local-area mean income observations:")
print(summary["local_mean_income_eur"].isna().sum())

print("\nExample income records:")
print(summary.head(15).to_string(index=False))

print("\nSaved files:")
print(NEIGHBORHOOD_FILE)
print(LONG_INCOME_FILE)
print(SUMMARY_FILE)

print("\n===================================================")
