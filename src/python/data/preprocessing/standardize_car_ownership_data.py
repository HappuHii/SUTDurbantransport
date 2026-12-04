
"""
Standardise Helsinki household car-ownership data.

Source:
    Helsinki metropolitan area car-ownership dataset

Input:
    resources/data/raw/car_ownership/
        asuntokunnat_autonomistajuus_hki_espoo_vantaa.xlsx

Output:
    resources/data/interim/
        helsinki_car_ownership_by_statistical_area.csv

Helsinki observation years:
    2015, 2017, 2020, 2022
"""

from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[4]

INPUT_FILE = (
    ROOT / "resources" / "data" / "raw"
    / "car_ownership"
    / "asuntokunnat_autonomistajuus_hki_espoo_vantaa.xlsx"
)

OUTPUT_DIR = ROOT / "resources" / "data" / "interim"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    OUTPUT_DIR / "helsinki_car_ownership_by_statistical_area.csv"
)


# ============================================================
# 2. SETTINGS
# ============================================================

HELSINKI = "HELSINKI"

EXPECTED_YEARS = [2013, 2015, 2017, 2020, 2022]

REQUIRED_COLUMNS = [
    "KOKOTUN",
    "KUNTAKOODI",
    "SUUR",
    "TUNNUS",
    "VUOSI",
    "KUNTA",
    "ALUE",
    "ALUEJAKO",
    "AK_YHT",
    "HENK_YHT",
    "AK_18V",
    "AUTOJA_1",
    "AUTOJA_2"
]


# ============================================================
# 3. LOAD EXCEL DATA
# ============================================================

print("\nLoading car-ownership Excel data...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_excel(
    INPUT_FILE,
    sheet_name="Taul1",
    dtype={
        "KOKOTUN": "string",
        "KUNTAKOODI": "string"
    }
)

df.columns = df.columns.astype(str).str.strip()

print("Original dimensions:", df.shape)


# ============================================================
# 4. VALIDATE COLUMNS
# ============================================================

missing_columns = [
    col for col in REQUIRED_COLUMNS
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing: {missing_columns}"
    )


# ============================================================
# 5. FILTER HELSINKI
# ============================================================

print("\nFiltering Helsinki observations...")

df["KUNTA"] = (
    df["KUNTA"]
    .astype("string")
    .str.strip()
    .str.upper()
)

helsinki = df[
    df["KUNTA"] == HELSINKI
].copy()

if helsinki.empty:
    raise ValueError("No Helsinki observations found.")


# ============================================================
# 6. FILTER STATISTICAL AREAS
# ============================================================

helsinki["ALUEJAKO"] = (
    helsinki["ALUEJAKO"]
    .astype("string")
    .str.strip()
    .str.casefold()
)

helsinki = helsinki[
    helsinki["ALUEJAKO"] == "tilastoalue"
].copy()


# ============================================================
# 7. FILTER AVAILABLE YEARS
# ============================================================

helsinki["VUOSI"] = pd.to_numeric(
    helsinki["VUOSI"],
    errors="raise"
).astype(int)

helsinki = helsinki[
    helsinki["VUOSI"].isin(EXPECTED_YEARS)
].copy()

actual_years = sorted(
    helsinki["VUOSI"].unique().tolist()
)

if actual_years != EXPECTED_YEARS:
    raise ValueError(
        f"Unexpected Helsinki observation years: {actual_years}"
    )


# ============================================================
# 8. STANDARDISE IDENTIFIERS
# ============================================================

helsinki["KOKOTUN"] = (
    helsinki["KOKOTUN"]
    .astype("string")
    .str.strip()
    .str.replace(r"\.0$", "", regex=True)
    .str.zfill(10)
)

helsinki["KUNTAKOODI"] = (
    helsinki["KUNTAKOODI"]
    .astype("string")
    .str.strip()
    .str.zfill(3)
)

helsinki["ALUE"] = (
    helsinki["ALUE"]
    .astype("string")
    .str.strip()
)

helsinki["statistical_area_name"] = (
    helsinki["ALUE"].str.title()
)

helsinki = helsinki.rename(
    columns={
        "KOKOTUN": "area_code",
        "KUNTAKOODI": "municipality_code",
        "SUUR": "major_district_id",
        "TUNNUS": "statistical_area_code",
        "VUOSI": "year",
        "KUNTA": "municipality",
        "ALUEJAKO": "area_division",
        "AK_YHT": "total_households",
        "HENK_YHT": "total_persons",
        "AK_18V": "households_with_under18_children",
        "AUTOJA_1": "households_with_1_car",
        "AUTOJA_2": "households_with_2plus_cars"
    }
)


# ============================================================
# 9. CONVERT NUMERIC VARIABLES
# ============================================================

numeric_columns = [
    "major_district_id",
    "statistical_area_code",
    "total_households",
    "total_persons",
    "households_with_under18_children",
    "households_with_1_car",
    "households_with_2plus_cars"
]

for column in numeric_columns:

    helsinki[column] = pd.to_numeric(
        helsinki[column],
        errors="coerce"
    )


# ============================================================
# 10. VALIDATE KEY CAR-OWNERSHIP COUNTS
# ============================================================

key_columns = [
    "total_households",
    "households_with_1_car",
    "households_with_2plus_cars"
]

if helsinki[key_columns].isna().any().any():
    raise ValueError(
        "Missing or suppressed values found in key "
        "Helsinki car-ownership variables. "
        "Inspect the source before calculating rates."
    )

if (helsinki[key_columns] < 0).any().any():
    raise ValueError(
        "Negative car-ownership counts found."
    )

if (helsinki["total_households"] <= 0).any():
    raise ValueError(
        "Zero or negative household totals found."
    )

# Households with cars cannot exceed all households.
helsinki["households_with_any_car"] = (
    helsinki["households_with_1_car"]
    + helsinki["households_with_2plus_cars"]
)

if (
    helsinki["households_with_any_car"]
    > helsinki["total_households"]
).any():

    raise ValueError(
        "Car-owning households exceed total households."
    )


# ============================================================
# 11. CALCULATE CAR-OWNERSHIP INDICATORS
# ============================================================

helsinki["households_without_car"] = (
    helsinki["total_households"]
    - helsinki["households_with_any_car"]
)

helsinki["car_owning_household_share_pct"] = (
    helsinki["households_with_any_car"]
    / helsinki["total_households"]
    * 100
)

helsinki["car_free_household_share_pct"] = (
    helsinki["households_without_car"]
    / helsinki["total_households"]
    * 100
)

helsinki["one_car_household_share_pct"] = (
    helsinki["households_with_1_car"]
    / helsinki["total_households"]
    * 100
)

helsinki["two_plus_car_household_share_pct"] = (
    helsinki["households_with_2plus_cars"]
    / helsinki["total_households"]
    * 100
)

helsinki["under18_household_share_pct"] = (
    helsinki["households_with_under18_children"]
    / helsinki["total_households"]
    * 100
)


# ============================================================
# 12. VALIDATE AREA COVERAGE
# ============================================================

print("\nChecking statistical-area coverage...")

if helsinki.duplicated(
    ["area_code", "year"]
).any():
    raise ValueError(
        "Duplicate statistical-area/year observations found."
    )

areas_per_year = (
    helsinki.groupby("year")["area_code"]
    .nunique()
)

print("\nStatistical areas per year:")
print(areas_per_year)

if not (areas_per_year == 34).all():
    raise ValueError(
        "Expected 34 Helsinki statistical areas in every year."
    )

area_sets = {
    year: set(
        helsinki.loc[
            helsinki["year"] == year,
            "area_code"
        ]
    )
    for year in EXPECTED_YEARS
}

reference_areas = area_sets[EXPECTED_YEARS[0]]

for year in EXPECTED_YEARS[1:]:

    if area_sets[year] != reference_areas:
        raise ValueError(
            f"Statistical-area codes changed between "
            f"{EXPECTED_YEARS[0]} and {year}."
        )


# ============================================================
# 13. SELECT OUTPUT COLUMNS
# ============================================================

output_columns = [
    "area_code",
    "municipality_code",
    "major_district_id",
    "statistical_area_code",
    "year",
    "municipality",
    "statistical_area_name",
    "area_division",
    "total_households",
    "total_persons",
    "households_with_under18_children",
    "households_with_1_car",
    "households_with_2plus_cars",
    "households_with_any_car",
    "households_without_car",
    "car_owning_household_share_pct",
    "car_free_household_share_pct",
    "one_car_household_share_pct",
    "two_plus_car_household_share_pct",
    "under18_household_share_pct"
]

car_ownership = helsinki[
    output_columns
].copy()

car_ownership = car_ownership.sort_values(
    ["statistical_area_code", "year"]
).reset_index(drop=True)


# ============================================================
# 14. SAVE CLEANED DATASET
# ============================================================

car_ownership.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8"
)


# ============================================================
# 15. DATA QUALITY REPORT
# ============================================================

print("\n========== CAR OWNERSHIP DATA REPORT ==========")

print("\nDataset dimensions:")
print(car_ownership.shape)

print("\nMunicipality:")
print(car_ownership["municipality"].unique())

print("\nAvailable years:")
print(sorted(car_ownership["year"].unique()))

print("\nNumber of statistical areas:")
print(car_ownership["area_code"].nunique())

print("\nMissing values:")
print(car_ownership.isna().sum())

print("\nCar ownership summary (%):")

print(
    car_ownership[
        [
            "car_owning_household_share_pct",
            "car_free_household_share_pct",
            "one_car_household_share_pct",
            "two_plus_car_household_share_pct"
        ]
    ].describe().round(2)
)

print("\n2022 car ownership by statistical area:")

print(
    car_ownership[
        car_ownership["year"] == 2022
    ][
        [
            "statistical_area_name",
            "total_households",
            "households_with_any_car",
            "households_without_car",
            "car_owning_household_share_pct",
            "car_free_household_share_pct"
        ]
    ].sort_values(
        "car_owning_household_share_pct"
    ).to_string(index=False)
)

print("\nSaved to:")
print(OUTPUT_FILE)

print("\n===============================================")
