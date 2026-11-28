
"""
Standardise Helsinki bicycle counter coordinates.

Source coordinate system:
    ETRS-GK25FIN (EPSG:3879)

Input:
    resources/data/raw/locations/

Outputs:
    resources/data/interim/cycling_counter_locations.csv
    resources/data/interim/cycling_counter_locations.gpkg
"""

from pathlib import Path

import pandas as pd
import geopandas as gpd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[4]

INPUT_DIR = (
    ROOT / "resources" / "data" / "raw" / "locations"
)

OUTPUT_DIR = (
    ROOT / "resources" / "data" / "interim"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Project root:", ROOT)
print("Input directory:", INPUT_DIR)

def repair_encoding(value):
    if "Ã" in value or "Â" in value:
        try:
            return value.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return value
    return value

# ============================================================
# 2. FIND INPUT CSV
# ============================================================

expected_file = (
    INPUT_DIR / "pyoralaskentapisteiden_sijainnit.csv"
)

if expected_file.exists():

    INPUT_FILE = expected_file

else:

    # Also accept filenames containing suffixes such as (2).
    matching_files = list(
        INPUT_DIR.glob("pyoralaskentapisteiden_sijainnit*.csv")
    )

    if len(matching_files) == 1:

        INPUT_FILE = matching_files[0]

    elif len(matching_files) > 1:

        raise FileNotFoundError(
            "Multiple location CSV files found. "
            "Keep only one in the locations folder or "
            "rename the intended file."
        )

    else:

        raise FileNotFoundError(
            f"No bicycle location CSV found in:\n{INPUT_DIR}\n\n"
            f"Files currently in directory:\n"
            f"{list(INPUT_DIR.glob('*'))}"
        )

print("\nInput file:", INPUT_FILE)


# ============================================================
# 3. READ CSV
# ============================================================

locations = pd.read_csv(
    INPUT_FILE,
    sep=";",
    decimal=",",
    encoding="cp1252"
)

locations.columns = locations.columns.str.strip()

print("\nOriginal data:")
print(locations.head())


# ============================================================
# 4. VALIDATE COLUMNS
# ============================================================

required_columns = ["piste", "x", "y"]

missing_columns = [
    column
    for column in required_columns
    if column not in locations.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

locations["piste"] = (
    locations["piste"]
    .astype(str)
    .str.strip()
    .apply(repair_encoding)
)

locations["x"] = pd.to_numeric(
    locations["x"],
    errors="coerce"
)

locations["y"] = pd.to_numeric(
    locations["y"],
    errors="coerce"
)

if locations[["x", "y"]].isna().any().any():
    raise ValueError("Invalid or missing coordinates found.")

if locations["piste"].duplicated().any():
    raise ValueError("Duplicate measurement-point names found.")


# ============================================================
# 5. CREATE GEOGRAPHIC POINTS
# ============================================================

# ETRS-GK25FIN = EPSG:3879

counter_locations = gpd.GeoDataFrame(
    locations,
    geometry=gpd.points_from_xy(
        locations["x"],
        locations["y"]
    ),
    crs="EPSG:3879"
)

print("\nCoordinate reference system:")
print(counter_locations.crs)


# ============================================================
# 6. CREATE WGS84 COORDINATES
# ============================================================

# Preserve original ETRS-GK25 coordinates.
# Add longitude and latitude for easier mapping.

locations_wgs84 = counter_locations.to_crs(
    "EPSG:4326"
)

counter_locations["longitude"] = (
    locations_wgs84.geometry.x
)

counter_locations["latitude"] = (
    locations_wgs84.geometry.y
)


# ============================================================
# 7. SAVE STANDARDISED CSV
# ============================================================

csv_output = (
    OUTPUT_DIR / "cycling_counter_locations.csv"
)

counter_locations.drop(
    columns="geometry"
).to_csv(
    csv_output,
    index=False,
    encoding="utf-8"
)


# ============================================================
# 8. SAVE GEOPACKAGE
# ============================================================

gpkg_output = (
    OUTPUT_DIR / "cycling_counter_locations.gpkg"
)

counter_locations.to_file(
    gpkg_output,
    layer="cycling_counters",
    driver="GPKG"
)





# ============================================================
# 9. DATA QUALITY REPORT
# ============================================================

print("\n========== COUNTER LOCATION REPORT ==========")

print("\nNumber of measurement locations:")
print(len(counter_locations))

print("\nCoordinate system:")
print(counter_locations.crs)

print("\nUnique measurement points:")
print(counter_locations["piste"].nunique())

print("\nCoordinate ranges:")
print(
    counter_locations[
        ["x", "y", "longitude", "latitude"]
    ].describe().round(6)
)

print("\nMeasurement locations:")
print(
    counter_locations[
        ["piste", "longitude", "latitude"]
    ].to_string(index=False)
)

print("\nSaved CSV:")
print(csv_output)

print("\nSaved GeoPackage:")
print(gpkg_output)

print("\n=============================================")
