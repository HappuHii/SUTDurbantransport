
"""
Build neighbourhood population data for Helsinki bicycle counters.

Population source:
    Statistics Finland Paavo table 12ey

Population measure:
    Inhabitants, total (HE)

Geographical method:
    Counter's own postal-code area + directly adjacent areas

Period:
    2014-2024

Inputs:
    resources/data/raw/population/
        Helsinki_zipcode_population_14to24.csv

    resources/data/interim/
        counter_postal_code_neighborhoods.csv

    resources/data/interim/
        pks_postal_code_areas_00.gpkg

Outputs:
    resources/data/interim/
        paavo_population_by_postal_code.csv

        counter_neighborhood_population_long.csv

        counter_neighborhood_population_by_year.csv
"""

from pathlib import Path
import re

import geopandas as gpd
import pandas as pd

from shapely.ops import unary_union


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[4]

INTERIM_DIR = (
    ROOT / "resources" / "data" / "interim"
)

POPULATION_FILE = (
    ROOT / "resources" / "data" / "raw"
    / "population"
    / "Helsinki_zipcode_population_14to24.csv"
)

NEIGHBORHOOD_FILE = (
    INTERIM_DIR / "counter_postal_code_neighborhoods.csv"
)

POSTAL_AREA_FILE = (
    INTERIM_DIR / "pks_postal_code_areas_00.gpkg"
)

POPULATION_OUTPUT = (
    INTERIM_DIR / "paavo_population_by_postal_code.csv"
)

LONG_OUTPUT = (
    INTERIM_DIR / "counter_neighborhood_population_long.csv"
)

SUMMARY_OUTPUT = (
    INTERIM_DIR / "counter_neighborhood_population_by_year.csv"
)

INTERIM_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CRS = "EPSG:3879"

START_YEAR = 2014
END_YEAR = 2024


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def normalise_postal_code(value):
    """Convert postal codes into five-character strings."""

    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    if value.isdigit() and len(value) <= 5:
        return value.zfill(5)

    return None


def safe_sum(values, expected_count):
    """
    Sum values only if every expected observation is available.

    This prevents incomplete neighbourhood totals from
    being mistaken for complete population counts.
    """

    values = [
        value
        for value in values
        if pd.notna(value)
    ]

    if expected_count == 0:
        return 0.0

    if len(values) != expected_count:
        return float("nan")

    return sum(values)


def calculate_density(population, area_km2):
    """Calculate inhabitants per square kilometre."""

    if pd.isna(population) or pd.isna(area_km2):
        return float("nan")

    if area_km2 <= 0:
        return float("nan")

    return population / area_km2


# ============================================================
# 3. LOAD ORIGINAL POPULATION DATA
# ============================================================

print("\nLoading Statistics Finland population data...")

if not POPULATION_FILE.exists():
    raise FileNotFoundError(POPULATION_FILE)

# The first row contains the table title.
# The second row contains the actual column headings.
population_raw = pd.read_csv(
    POPULATION_FILE,
    header=1,
    dtype=str,
    encoding="utf-8-sig"
)

population_raw.columns = (
    population_raw.columns.astype(str).str.strip()
)

print("Original population dimensions:", population_raw.shape)

print("\nOriginal columns:")
print(population_raw.columns.tolist())


# ============================================================
# 4. VALIDATE POPULATION DATA
# ============================================================

required_columns = [
    "Postal code area",
    "Information"
]

missing_columns = [
    column
    for column in required_columns
    if column not in population_raw.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required population columns: {missing_columns}"
    )

# Keep only total population.
population_raw = population_raw[
    population_raw["Information"].str.strip()
    == "Inhabitants, total (HE)"
].copy()

if population_raw.empty:
    raise ValueError(
        "No total population observations found."
    )


# ============================================================
# 5. EXTRACT POSTAL CODES AND AREA NAMES
# ============================================================

postal_information = (
    population_raw["Postal code area"]
    .astype(str)
    .str.strip()
    .str.extract(
        r"^(\d{5})\s*(.*)$"
    )
)

population_raw["postal_code"] = (
    postal_information[0]
)

population_raw["postal_area_name"] = (
    postal_information[1].str.strip()
)

if population_raw["postal_code"].isna().any():
    raise ValueError(
        "Could not extract some postal codes from population data."
    )

# Keep only postal areas beginning with 00.
population_raw = population_raw[
    population_raw["postal_code"].str.startswith("00")
].copy()

if population_raw["postal_code"].duplicated().any():
    raise ValueError(
        "Duplicate postal-code population records found."
    )


# ============================================================
# 6. CONVERT POPULATION DATA INTO LONG FORMAT
# ============================================================

year_columns = [
    str(year)
    for year in range(START_YEAR, END_YEAR + 1)
]

missing_year_columns = [
    year
    for year in year_columns
    if year not in population_raw.columns
]

if missing_year_columns:
    raise ValueError(
        f"Missing population years: {missing_year_columns}"
    )

population = population_raw.melt(
    id_vars=[
        "postal_code",
        "postal_area_name"
    ],
    value_vars=year_columns,
    var_name="year",
    value_name="population"
)

population["year"] = pd.to_numeric(
    population["year"],
    errors="raise"
).astype(int)

population["population"] = pd.to_numeric(
    population["population"],
    errors="coerce"
)

if (population["population"].dropna() < 0).any():
    raise ValueError(
        "Negative population values found."
    )

if population.duplicated(
    ["postal_code", "year"]
).any():
    raise ValueError(
        "Duplicate postal-code/year observations found."
    )

# Save standardised postal-code population data.
population.to_csv(
    POPULATION_OUTPUT,
    index=False,
    encoding="utf-8"
)

print("\nStandardised population data:")
print("Postal-code areas:", population["postal_code"].nunique())
print("Years:", sorted(population["year"].unique()))
print("Observations:", len(population))


# ============================================================
# 7. LOAD COUNTER NEIGHBOURHOOD DEFINITIONS
# ============================================================

print("\nLoading counter neighbourhood definitions...")

if not NEIGHBORHOOD_FILE.exists():
    raise FileNotFoundError(NEIGHBORHOOD_FILE)

neighborhoods = pd.read_csv(
    NEIGHBORHOOD_FILE,
    dtype={
        "counter": str,
        "own_postal_code": str
    },
    encoding="utf-8"
)

required_neighborhood_columns = [
    "counter",
    "own_postal_code",
    "adjacent_postal_codes"
]

missing_columns = [
    column
    for column in required_neighborhood_columns
    if column not in neighborhoods.columns
]

if missing_columns:
    raise ValueError(
        f"Missing neighbourhood columns: {missing_columns}"
    )

neighborhoods["own_postal_code"] = (
    neighborhoods["own_postal_code"]
    .apply(normalise_postal_code)
)

if neighborhoods["counter"].duplicated().any():
    raise ValueError(
        "Duplicate counter neighbourhood definitions found."
    )

print("Number of counters:", len(neighborhoods))


# ============================================================
# 8. LOAD POSTAL-CODE POLYGONS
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
        "Postal-code polygons have no CRS."
    )

if "postal_code" not in postal_areas.columns:
    raise ValueError(
        "Postal-code polygons do not contain 'postal_code'."
    )

postal_areas["postal_code"] = (
    postal_areas["postal_code"]
    .apply(normalise_postal_code)
)

postal_areas = postal_areas[
    postal_areas["postal_code"].notna()
    & postal_areas["postal_code"].str.startswith("00")
].copy()

# Transform into the metric coordinate system.
postal_areas = postal_areas.to_crs(TARGET_CRS)

# Dissolve any multiple features belonging to the same area.
postal_areas = postal_areas.dissolve(
    by="postal_code",
    as_index=False
)

postal_areas = postal_areas[
    postal_areas.geometry.notna()
    & ~postal_areas.geometry.is_empty
].copy()

# Repair geometries if necessary.
invalid = ~postal_areas.geometry.is_valid

if invalid.any():
    postal_areas.loc[
        invalid,
        "geometry"
    ] = postal_areas.loc[
        invalid,
        "geometry"
    ].make_valid()

# Calculate actual area in square kilometres.
postal_areas["area_km2"] = (
    postal_areas.geometry.area / 1_000_000
)

if (postal_areas["area_km2"] <= 0).any():
    raise ValueError(
        "Zero or negative postal-area geometry detected."
    )

# Create lookup dictionaries.
geometry_lookup = dict(
    zip(
        postal_areas["postal_code"],
        postal_areas.geometry
    )
)

area_lookup = dict(
    zip(
        postal_areas["postal_code"],
        postal_areas["area_km2"]
    )
)

print("Postal-code polygons:", len(postal_areas))
print("Coordinate reference system:", postal_areas.crs)


# ============================================================
# 9. CREATE POPULATION LOOKUP
# ============================================================

population_lookup = (
    population.set_index(
        ["postal_code", "year"]
    )["population"]
    .to_dict()
)

available_population_codes = set(
    population["postal_code"].unique()
)

available_geometry_codes = set(
    postal_areas["postal_code"].unique()
)

# Check that all neighbourhood postal codes exist.
all_required_codes = set()

for _, row in neighborhoods.iterrows():

    own_code = row["own_postal_code"]

    adjacent_codes = [
        normalise_postal_code(code)
        for code in str(
            row["adjacent_postal_codes"]
        ).split(";")
        if code.strip() and str(code).strip().lower() != "nan"
    ]

    all_required_codes.add(own_code)
    all_required_codes.update(adjacent_codes)

missing_population_codes = (
    all_required_codes - available_population_codes
)

missing_geometry_codes = (
    all_required_codes - available_geometry_codes
)

if missing_population_codes:
    raise ValueError(
        f"Postal codes missing from population data: "
        f"{sorted(missing_population_codes)}"
    )

if missing_geometry_codes:
    raise ValueError(
        f"Postal codes missing from polygon data: "
        f"{sorted(missing_geometry_codes)}"
    )


# ============================================================
# 10. CALCULATE NEIGHBOURHOOD POPULATION AND AREA
# ============================================================

print("\nCalculating neighbourhood population and area...")

long_records = []
summary_records = []

years = sorted(population["year"].unique())

for _, neighborhood in neighborhoods.iterrows():

    counter = neighborhood["counter"]

    own_code = neighborhood["own_postal_code"]

    adjacent_codes = [
        normalise_postal_code(code)
        for code in str(
            neighborhood["adjacent_postal_codes"]
        ).split(";")
        if code.strip() and str(code).strip().lower() != "nan"
    ]

    # Own area + first-order neighbours.
    local_codes = [own_code] + adjacent_codes

    # Retrieve geometries.
    own_geometry = geometry_lookup[own_code]

    adjacent_geometries = [
        geometry_lookup[code]
        for code in adjacent_codes
    ]

    local_geometries = [
        own_geometry
    ] + adjacent_geometries

    # Calculate geographical areas.
    own_area_km2 = own_geometry.area / 1_000_000

    if adjacent_geometries:

        adjacent_union = unary_union(
            adjacent_geometries
        )

        adjacent_area_km2 = (
            adjacent_union.area / 1_000_000
        )

    else:
        adjacent_area_km2 = 0.0

    # Union avoids double-counting overlapping polygon areas.
    local_union = unary_union(
        local_geometries
    )

    local_area_km2 = (
        local_union.area / 1_000_000
    )

    for year in years:

        own_population = population_lookup.get(
            (own_code, year),
            float("nan")
        )

        adjacent_values = [
            population_lookup.get(
                (code, year),
                float("nan")
            )
            for code in adjacent_codes
        ]

        local_values = [
            own_population
        ] + adjacent_values

        adjacent_population = safe_sum(
            adjacent_values,
            len(adjacent_codes)
        )

        local_population = safe_sum(
            local_values,
            len(local_codes)
        )

        # Long-form records preserve each area's contribution.
        for code in local_codes:

            value = population_lookup.get(
                (code, year),
                float("nan")
            )

            long_records.append({

                "counter": counter,

                "year": year,

                "own_postal_code": own_code,

                "postal_code_included": code,

                "area_role": (
                    "own"
                    if code == own_code
                    else "adjacent"
                ),

                "population": value,

                "area_km2": area_lookup[code]
            })

        # Summary record: one row per counter and year.
        summary_records.append({

            "counter": counter,

            "year": year,

            "own_postal_code": own_code,

            "own_population": own_population,

            "adjacent_population": adjacent_population,

            "local_population": local_population,

            "adjacent_postal_code_count": len(
                adjacent_codes
            ),

            "local_postal_code_count": len(
                local_codes
            ),

            "adjacent_population_complete": (
                pd.notna(adjacent_population)
            ),

            "local_population_complete": (
                pd.notna(local_population)
            ),

            "own_area_km2": own_area_km2,

            "adjacent_area_km2": adjacent_area_km2,

            "local_area_km2": local_area_km2,

            "own_population_density": calculate_density(
                own_population,
                own_area_km2
            ),

            "adjacent_population_density": calculate_density(
                adjacent_population,
                adjacent_area_km2
            ),

            "local_population_density": calculate_density(
                local_population,
                local_area_km2
            )
        })


# ============================================================
# 11. CREATE OUTPUT DATAFRAMES
# ============================================================

population_long = pd.DataFrame(long_records)

population_summary = pd.DataFrame(summary_records)

population_long = population_long.sort_values(
    ["counter", "year", "area_role", "postal_code_included"]
).reset_index(drop=True)

population_summary = population_summary.sort_values(
    ["counter", "year"]
).reset_index(drop=True)


# ============================================================
# 12. VALIDATE RESULTS
# ============================================================

expected_rows = len(neighborhoods) * len(years)

if len(population_summary) != expected_rows:
    raise ValueError(
        f"Expected {expected_rows} summary rows, "
        f"received {len(population_summary)}."
    )

if population_summary.duplicated(
    ["counter", "year"]
).any():
    raise ValueError(
        "Duplicate counter/year population records found."
    )

if not population_summary["local_population_complete"].all():
    raise ValueError(
        "Some local population totals are incomplete."
    )

if not population_summary["local_population_density"].notna().all():
    raise ValueError(
        "Some local population densities could not be calculated."
    )

if (population_summary["local_population"] < 0).any():
    raise ValueError(
        "Negative local population values found."
    )


# ============================================================
# 13. SAVE OUTPUTS
# ============================================================

population_long.to_csv(
    LONG_OUTPUT,
    index=False,
    encoding="utf-8"
)

population_summary.to_csv(
    SUMMARY_OUTPUT,
    index=False,
    encoding="utf-8"
)


# ============================================================
# 14. DATA QUALITY REPORT
# ============================================================

print("\n========== NEIGHBOURHOOD POPULATION REPORT ==========")

print("\nNumber of counters:")
print(population_summary["counter"].nunique())

print("\nYears:")
print(years)

print("\nSummary dataset dimensions:")
print(population_summary.shape)

print("\nLong dataset dimensions:")
print(population_long.shape)

print("\nMissing own population:")
print(population_summary["own_population"].isna().sum())

print("\nMissing adjacent population:")
print(population_summary["adjacent_population"].isna().sum())

print("\nMissing local population:")
print(population_summary["local_population"].isna().sum())

print("\nPopulation summary:")
print(
    population_summary[
        [
            "own_population",
            "adjacent_population",
            "local_population",
            "local_population_density"
        ]
    ].describe().round(2)
)

print("\nExample observations:")
print(
    population_summary.head(15).to_string(index=False)
)

print("\nSaved files:")
print(POPULATION_OUTPUT)
print(LONG_OUTPUT)
print(SUMMARY_OUTPUT)

print("\n=====================================================")
