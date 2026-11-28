
"""
Match Helsinki bicycle counters to statistical areas.

Boundary reference:
    Helsinki district boundaries 2024

GeoPackage layer:
    Piirijako_peruspiiri

Coordinate reference system:
    ETRS-GK25 / EPSG:3879

Inputs:
    resources/data/raw/car_ownership_boundaries/
        Helsinki_district_boundaries2024.gpkg

    resources/data/interim/
        cycling_counter_locations.csv

    resources/data/interim/
        helsinki_car_ownership_by_statistical_area.csv

Outputs:
    resources/data/interim/
        counter_statistical_area_mapping.csv

        counter_statistical_area_neighborhoods.csv

        counter_statistical_area_mapping.gpkg

        counter_statistical_area_match_review.csv

        helsinki_statistical_areas_2024.gpkg
"""

from pathlib import Path

import geopandas as gpd
import pandas as pd


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[4]

BOUNDARY_FILE = (
    ROOT / "resources" / "data" / "raw"
    / "car_ownership_boundaries"
    / "Helsinki_district_boundaries2024.gpkg"
)

COUNTER_FILE = (
    ROOT / "resources" / "data" / "interim"
    / "cycling_counter_locations.csv"
)

CAR_OWNERSHIP_FILE = (
    ROOT / "resources" / "data" / "interim"
    / "helsinki_car_ownership_by_statistical_area.csv"
)

OUTPUT_DIR = (
    ROOT / "resources" / "data" / "interim"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LAYER_NAME = "Piirijako_peruspiiri"

TARGET_CRS = "EPSG:3879"

MUNICIPALITY_CODE = "091"

# Minimum shared boundary length in metres.
# This excludes areas touching at a single point.
MIN_SHARED_BOUNDARY_M = 0.1

OUTPUT_MAPPING = (
    OUTPUT_DIR / "counter_statistical_area_mapping.csv"
)

OUTPUT_NEIGHBORHOODS = (
    OUTPUT_DIR / "counter_statistical_area_neighborhoods.csv"
)

OUTPUT_REVIEW = (
    OUTPUT_DIR / "counter_statistical_area_match_review.csv"
)

OUTPUT_POINTS_GPKG = (
    OUTPUT_DIR / "counter_statistical_area_mapping.gpkg"
)

OUTPUT_AREAS_GPKG = (
    OUTPUT_DIR / "helsinki_statistical_areas_2024.gpkg"
)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def normalise_area_code(value):
    """Convert statistical-area identifiers to three-digit strings."""

    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    if value.isdigit():
        return value.zfill(3)

    return None


def remove_existing_file(filepath):
    """Remove an existing output file before recreating it."""

    if filepath.exists():
        filepath.unlink()


def validate_file(filepath, description):
    """Check that an input file exists."""

    if not filepath.exists():
        raise FileNotFoundError(
            f"{description} not found:\n{filepath}"
        )


def create_candidate_mapping(joined):
    """Collect unique statistical-area candidates per counter."""

    result = {}

    for counter, group in joined.groupby("piste"):

        codes = sorted({
            code
            for code in group["statistical_area_code"]
            if pd.notna(code)
        })

        result[str(counter)] = codes

    return result


# ============================================================
# 3. CHECK INPUT FILES
# ============================================================

print("\nChecking input files...")

validate_file(BOUNDARY_FILE, "Boundary GeoPackage")
validate_file(COUNTER_FILE, "Counter locations")
validate_file(CAR_OWNERSHIP_FILE, "Car ownership dataset")

print("All input files found.")


# ============================================================
# 4. LOAD BICYCLE COUNTER LOCATIONS
# ============================================================

print("\nLoading bicycle counter locations...")

counter_df = pd.read_csv(
    COUNTER_FILE,
    dtype={"piste": str},
    encoding="utf-8"
)

counter_df.columns = counter_df.columns.str.strip()

required_counter_columns = [
    "piste",
    "x",
    "y"
]

missing_counter_columns = [
    col for col in required_counter_columns
    if col not in counter_df.columns
]

if missing_counter_columns:
    raise ValueError(
        f"Missing counter columns: {missing_counter_columns}"
    )

counter_df["piste"] = (
    counter_df["piste"]
    .astype(str)
    .str.strip()
)

counter_df["x"] = pd.to_numeric(
    counter_df["x"],
    errors="coerce"
)

counter_df["y"] = pd.to_numeric(
    counter_df["y"],
    errors="coerce"
)

if counter_df[["piste", "x", "y"]].isna().any().any():
    raise ValueError(
        "Missing or invalid counter identifiers or coordinates."
    )

if counter_df["piste"].duplicated().any():
    raise ValueError(
        "Duplicate bicycle counter identifiers found."
    )

counters = gpd.GeoDataFrame(
    counter_df,
    geometry=gpd.points_from_xy(
        counter_df["x"],
        counter_df["y"]
    ),
    crs=TARGET_CRS
)

print("Number of counters:", len(counters))
print("Counter CRS:", counters.crs)


# ============================================================
# 5. LOAD 2024 STATISTICAL AREA POLYGONS
# ============================================================

print("\nLoading 2024 statistical-area boundaries...")

available_layers = gpd.list_layers(BOUNDARY_FILE)

if LAYER_NAME not in available_layers["name"].tolist():
    raise ValueError(
        f"Layer '{LAYER_NAME}' not found.\n"
        f"Available layers:\n{available_layers}"
    )

areas = gpd.read_file(
    BOUNDARY_FILE,
    layer=LAYER_NAME
)

if areas.empty:
    raise ValueError(
        "Statistical-area layer is empty."
    )

print("Loaded polygons:", len(areas))
print("Available fields:", areas.columns.tolist())


# ============================================================
# 6. VALIDATE AND STANDARDISE AREA ATTRIBUTES
# ============================================================

required_area_columns = [
    "KUNTA",
    "TUNNUS",
    "NIMI_FI",
    "KOKOTUNNUS"
]

missing_area_columns = [
    col for col in required_area_columns
    if col not in areas.columns
]

if missing_area_columns:
    raise ValueError(
        f"Missing statistical-area attributes: "
        f"{missing_area_columns}"
    )

# Keep Helsinki only.
areas["KUNTA"] = (
    areas["KUNTA"]
    .astype(str)
    .str.strip()
    .str.zfill(3)
)

areas = areas[
    areas["KUNTA"] == MUNICIPALITY_CODE
].copy()

if areas.empty:
    raise ValueError(
        "No Helsinki statistical areas found."
    )

# Standardise identifiers.
areas["statistical_area_code"] = (
    areas["TUNNUS"]
    .apply(normalise_area_code)
)

areas["statistical_area_name"] = (
    areas["NIMI_FI"]
    .astype(str)
    .str.strip()
)

areas["full_area_code"] = (
    areas["KOKOTUNNUS"]
    .astype(str)
    .str.strip()
)

if areas["statistical_area_code"].isna().any():
    raise ValueError(
        "Invalid statistical-area codes found."
    )

if areas["statistical_area_code"].duplicated().any():
    raise ValueError(
        "Duplicate statistical-area codes found."
    )

print("Helsinki statistical areas:", len(areas))

if len(areas) != 34:
    raise ValueError(
        f"Expected 34 statistical areas, found {len(areas)}."
    )


# ============================================================
# 7. ASSIGN COORDINATE REFERENCE SYSTEM
# ============================================================

# The official Helsinki boundary documentation identifies
# the source coordinates as ETRS-GK25 / EPSG:3879.
#
# The GeoPackage may not expose an EPSG authority code even
# though its coordinate definition is equivalent.

areas = areas.set_crs(
    TARGET_CRS,
    allow_override=True
)

counters = counters.set_crs(
    TARGET_CRS,
    allow_override=True
)

print("\nAnalysis CRS:")
print(areas.crs)


# ============================================================
# 8. VALIDATE POLYGON GEOMETRIES
# ============================================================

areas = areas[
    areas.geometry.notna()
    & ~areas.geometry.is_empty
].copy()

invalid = ~areas.geometry.is_valid

print(
    "\nInvalid statistical-area polygons:",
    int(invalid.sum())
)

if invalid.any():

    areas.loc[
        invalid,
        "geometry"
    ] = areas.loc[
        invalid,
        "geometry"
    ].make_valid()

if not areas.geometry.is_valid.all():
    raise ValueError(
        "Invalid polygons remain after geometry repair."
    )


# ============================================================
# 9. VALIDATE CODES AGAINST CAR OWNERSHIP DATA
# ============================================================

print("\nValidating statistical-area identifiers...")

car_ownership = pd.read_csv(
    CAR_OWNERSHIP_FILE,
    dtype={"statistical_area_code": str},
    encoding="utf-8"
)

if "statistical_area_code" not in car_ownership.columns:
    raise ValueError(
        "Car ownership data is missing statistical_area_code."
    )

car_codes = set(
    car_ownership["statistical_area_code"]
    .apply(normalise_area_code)
)

boundary_codes = set(
    areas["statistical_area_code"]
)

missing_in_boundaries = car_codes - boundary_codes
missing_in_car_data = boundary_codes - car_codes

if missing_in_boundaries:
    raise ValueError(
        "Car ownership area codes missing from boundaries: "
        f"{sorted(missing_in_boundaries)}"
    )

if missing_in_car_data:
    raise ValueError(
        "Boundary area codes missing from car ownership data: "
        f"{sorted(missing_in_car_data)}"
    )

print("All 34 statistical-area identifiers match.")


# ============================================================
# 10. PERFORM POINT-IN-POLYGON MATCHING
# ============================================================

print("\nMatching counters to statistical areas...")

polygons = areas[
    [
        "statistical_area_code",
        "statistical_area_name",
        "full_area_code",
        "geometry"
    ]
].copy()

counter_points = counters[
    ["piste", "geometry"]
].copy()

# First, check which polygon contains each point.
within_join = gpd.sjoin(
    counter_points,
    polygons,
    how="left",
    predicate="within"
)

within_candidates = create_candidate_mapping(
    within_join
)

# A second check identifies points lying exactly on boundaries.
intersects_join = gpd.sjoin(
    counter_points,
    polygons,
    how="left",
    predicate="intersects"
)

intersects_candidates = create_candidate_mapping(
    intersects_join
)

# Calculate nearest candidate only for manual review.
nearest_candidates = {}
nearest_distances = {}

try:

    nearest_join = gpd.sjoin_nearest(
        counter_points,
        polygons,
        how="left",
        distance_col="nearest_distance_m"
    )

    nearest_candidates = create_candidate_mapping(
        nearest_join
    )

    nearest_distances = (
        nearest_join.groupby("piste")["nearest_distance_m"]
        .min()
        .to_dict()
    )

except Exception as error:

    print(
        "Warning: nearest-area calculation failed:",
        error
    )


# ============================================================
# 11. BUILD ONE MATCH RECORD PER COUNTER
# ============================================================

records = []

for _, counter in counters.iterrows():

    counter_id = str(counter["piste"])

    within_codes = within_candidates.get(
        counter_id, []
    )

    intersects_codes = intersects_candidates.get(
        counter_id, []
    )

    nearest_codes = nearest_candidates.get(
        counter_id, []
    )

    selected_code = None
    match_method = None

    if len(within_codes) == 1:

        selected_code = within_codes[0]
        match_method = "within"

    elif len(within_codes) > 1:

        match_method = "ambiguous_within"

    elif len(intersects_codes) == 1:

        selected_code = intersects_codes[0]
        match_method = "boundary_intersection"

    elif len(intersects_codes) > 1:

        match_method = "ambiguous_boundary"

    elif len(nearest_codes) == 1:

        match_method = "nearest_candidate_review"

    elif len(nearest_codes) > 1:

        match_method = "multiple_nearest_candidates"

    else:

        match_method = "no_candidate_found"

    records.append({

        "piste": counter_id,

        "statistical_area_code": selected_code,

        "statistical_area_name": (
            areas.loc[
                areas["statistical_area_code"] == selected_code,
                "statistical_area_name"
            ].iloc[0]
            if selected_code is not None
            else None
        ),

        "full_area_code": (
            areas.loc[
                areas["statistical_area_code"] == selected_code,
                "full_area_code"
            ].iloc[0]
            if selected_code is not None
            else None
        ),

        "match_method": match_method,

        "candidate_area_codes": ";".join(
            within_codes if within_codes else intersects_codes
        ),

        "nearest_area_candidate": ";".join(
            nearest_codes
        ),

        "nearest_distance_m": nearest_distances.get(
            counter_id,
            None
        ),

        "requires_manual_review": (
            match_method not in {
                "within",
                "boundary_intersection"
            }
        )
    })


mapping = pd.DataFrame(records)


# ============================================================
# 12. CALCULATE ADJACENT STATISTICAL AREAS
# ============================================================

print("\nCalculating adjacent statistical areas...")

areas = areas.sort_values(
    "statistical_area_code"
).reset_index(drop=True)

adjacency = {}

for _, area in areas.iterrows():

    own_code = area["statistical_area_code"]

    own_boundary = area.geometry.boundary

    adjacent = []

    for _, other in areas.iterrows():

        other_code = other["statistical_area_code"]

        if own_code == other_code:
            continue

        shared_boundary = (
            own_boundary
            .intersection(other.geometry.boundary)
            .length
        )

        if shared_boundary > MIN_SHARED_BOUNDARY_M:

            adjacent.append(other_code)

    adjacency[own_code] = sorted(adjacent)


# ============================================================
# 13. CREATE COUNTER NEIGHBOURHOOD MAPPING
# ============================================================

neighborhood_records = []

for _, row in mapping.iterrows():

    own_code = row["statistical_area_code"]

    if pd.isna(own_code):
        adjacent_codes = []
    else:
        adjacent_codes = adjacency.get(
            own_code, []
        )

    adjacent_areas = areas[
        areas["statistical_area_code"].isin(
            adjacent_codes
        )
    ]

    local_codes = sorted(
        set(
            ([own_code] if pd.notna(own_code) else [])
            + adjacent_codes
        )
    )

    local_areas = areas[
        areas["statistical_area_code"].isin(local_codes)
    ]

    neighborhood_records.append({

        "counter": row["piste"],

        "own_statistical_area_code": own_code,

        "own_statistical_area_name": (
            row["statistical_area_name"]
        ),

        "adjacent_statistical_area_codes": ";".join(
            adjacent_codes
        ),

        "adjacent_statistical_area_names": ";".join(
            adjacent_areas["statistical_area_name"].tolist()
        ),

        "adjacent_statistical_area_count": len(
            adjacent_codes
        ),

        "local_statistical_area_codes": ";".join(
            local_codes
        ),

        "local_statistical_area_names": ";".join(
            local_areas["statistical_area_name"].tolist()
        ),

        "local_statistical_area_count": len(
            local_codes
        )
    })


neighborhoods = pd.DataFrame(
    neighborhood_records
)


# ============================================================
# 14. VALIDATE MATCHES
# ============================================================

if len(mapping) != len(counters):
    raise ValueError(
        "Mapping does not contain one row per counter."
    )

if mapping["piste"].duplicated().any():
    raise ValueError(
        "Duplicate counters in statistical-area mapping."
    )

matched = mapping[
    mapping["statistical_area_code"].notna()
]

unmatched = mapping[
    mapping["requires_manual_review"]
]

print("\nNumber of counters:", len(counters))
print("Successfully matched:", len(matched))
print("Requiring manual review:", len(unmatched))

if len(matched) != len(counters):
    print("\nWarning: Not all counters were matched.")

if len(unmatched) > 0:
    print(
        "\nReview the unmatched or ambiguous records "
        "before using their car ownership information."
    )


# ============================================================
# 15. SAVE CSV OUTPUTS
# ============================================================

mapping = mapping.merge(
    counters.drop(columns="geometry")[
        ["piste", "x", "y"]
    ],
    on="piste",
    how="left",
    validate="one_to_one"
)

mapping.to_csv(
    OUTPUT_MAPPING,
    index=False,
    encoding="utf-8"
)

neighborhoods.to_csv(
    OUTPUT_NEIGHBORHOODS,
    index=False,
    encoding="utf-8"
)

mapping[
    mapping["requires_manual_review"]
].to_csv(
    OUTPUT_REVIEW,
    index=False,
    encoding="utf-8"
)


# ============================================================
# 16. SAVE COUNTER POINTS AS GEOPACKAGE
# ============================================================

mapping_geodata = counters.merge(
    mapping,
    on=["piste", "x", "y"],
    how="left",
    validate="one_to_one"
)

remove_existing_file(OUTPUT_POINTS_GPKG)

mapping_geodata.to_file(
    OUTPUT_POINTS_GPKG,
    layer="counter_statistical_areas",
    driver="GPKG"
)


# ============================================================
# 17. SAVE STATISTICAL AREA POLYGONS
# ============================================================

remove_existing_file(OUTPUT_AREAS_GPKG)

areas.to_file(
    OUTPUT_AREAS_GPKG,
    layer="statistical_areas_2024",
    driver="GPKG"
)


# ============================================================
# 18. FINAL REPORT
# ============================================================

print("\n========== STATISTICAL AREA MATCHING REPORT ==========")

print("\nBoundary dataset:")
print(BOUNDARY_FILE)

print("\nBoundary layer:")
print(LAYER_NAME)

print("\nCoordinate reference system:")
print(areas.crs)

print("\nStatistical areas:")
print(len(areas))

print("\nBicycle counters:")
print(len(counters))

print("\nSuccessfully matched:")
print(len(matched))

print("\nUnmatched or ambiguous:")
print(len(unmatched))

print("\nMatching methods:")
print(mapping["match_method"].value_counts())

print("\nCounter-to-statistical-area mapping:")

print(
    mapping[
        [
            "piste",
            "statistical_area_code",
            "statistical_area_name",
            "match_method"
        ]
    ].to_string(index=False)
)

print("\nCounter neighbourhoods:")

print(
    neighborhoods[
        [
            "counter",
            "own_statistical_area_name",
            "adjacent_statistical_area_count",
            "adjacent_statistical_area_names"
        ]
    ].to_string(index=False)
)

print("\nCounters requiring review:")

print(
    mapping[
        mapping["requires_manual_review"]
    ].to_string(index=False)
)

print("\nOutput files:")

print(OUTPUT_MAPPING)
print(OUTPUT_NEIGHBORHOODS)
print(OUTPUT_REVIEW)
print(OUTPUT_POINTS_GPKG)
print(OUTPUT_AREAS_GPKG)

print("\n=======================================================")
