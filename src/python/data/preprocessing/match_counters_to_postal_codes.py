
"""
Match Helsinki bicycle counting locations to postal-code areas.

Inputs:
    resources/data/interim/cycling_counter_locations.csv
    resources/data/raw/zipcodes/PKS_postinumeroalueet_2023_shp/

Coordinate reference system:
    ETRS-GK25FIN (EPSG:3879)

Outputs:
    resources/data/interim/counter_postal_code_mapping.csv
    resources/data/interim/counter_postal_code_mapping.gpkg
    resources/data/interim/counter_postal_code_match_review.csv
    resources/data/interim/pks_postal_code_areas_00.gpkg
"""

from pathlib import Path
import re

import pandas as pd
import geopandas as gpd


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[4]

COUNTER_FILE = (
    ROOT / "resources" / "data" / "interim"
    / "cycling_counter_locations.csv"
)

ZIPCODE_SOURCE = (
    ROOT / "resources" / "data" / "raw"
    / "zipcodes" / "PKS_postinumeroalueet_2023_shp"
)

OUTPUT_DIR = (
    ROOT / "resources" / "data" / "interim"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COUNTER_CRS = "EPSG:3879"

# Leave as None for automatic detection.
# Set to the actual shapefile field name if necessary.
POSTAL_CODE_FIELD = "Posno"

OUTPUT_MAPPING = (
    OUTPUT_DIR / "counter_postal_code_mapping.csv"
)

OUTPUT_GEOPACKAGE = (
    OUTPUT_DIR / "counter_postal_code_mapping.gpkg"
)

OUTPUT_REVIEW = (
    OUTPUT_DIR / "counter_postal_code_match_review.csv"
)

OUTPUT_POSTAL_AREAS = (
    OUTPUT_DIR / "pks_postal_code_areas_00.gpkg"
)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def find_shapefile(source):
    """Find the intended postal-code shapefile."""

    if source.is_file() and source.suffix.lower() == ".shp":
        return source

    if not source.exists():
        raise FileNotFoundError(
            f"Postal-code folder not found: {source}"
        )

    candidates = list(source.rglob("*.shp"))

    preferred = [
        file for file in candidates
        if "PKS_postinumeroalueet_2023".casefold()
        in file.stem.casefold()
    ]

    if len(preferred) == 1:
        return preferred[0]

    if len(preferred) > 1:
        raise ValueError(
            f"Multiple matching postal-code shapefiles found: "
            f"{preferred}"
        )

    if len(candidates) == 1:
        return candidates[0]

    raise FileNotFoundError(
        "Could not uniquely identify the postal-code shapefile.\n"
        f"Shapefiles found: {candidates}"
    )


def normalise_postal_code(value):
    """
    Convert postal-code values to five-character strings.

    Handles:
        00100
        100
        100.0
        Text containing a five-digit postal code.
    """

    if pd.isna(value):
        return None

    text = str(value).strip()

    if text.lower() in {"", "nan", "none"}:
        return None

    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]

    if re.fullmatch(r"\d{1,5}", text):
        return text.zfill(5)

    match = re.search(r"(?<!\d)(\d{5})(?!\d)", text)

    if match:
        return match.group(1)

    return None


def detect_postal_code_field(gdf):
    """Identify the postal-code attribute in the shapefile."""

    if POSTAL_CODE_FIELD is not None:

        if POSTAL_CODE_FIELD not in gdf.columns:
            raise ValueError(
                f"Configured postal-code field "
                f"'{POSTAL_CODE_FIELD}' does not exist."
            )

        return POSTAL_CODE_FIELD

    candidates = []

    for column in gdf.columns:

        if column == gdf.geometry.name:
            continue

        converted = gdf[column].map(normalise_postal_code)

        non_missing = gdf[column].notna().sum()

        if non_missing == 0:
            continue

        valid_rate = converted.notna().sum() / non_missing

        if valid_rate < 0.80:
            continue

        name = column.casefold().replace("_", "")

        # Prefer fields whose names explicitly describe postal codes.
        if any(
            token in name
            for token in [
                "postinumero",
                "postinro",
                "postalcode",
                "postcode",
                "zipcode"
            ]
        ):
            name_score = 100

        elif "posti" in name or "postal" in name:
            name_score = 50

        else:
            name_score = 0

        candidates.append({
            "column": column,
            "valid_rate": valid_rate,
            "name_score": name_score
        })

    if not candidates:
        raise ValueError(
            "Could not automatically identify a postal-code field.\n"
            f"Available shapefile columns: {list(gdf.columns)}"
        )

    named_candidates = [
        item for item in candidates
        if item["name_score"] > 0
    ]

    if named_candidates:
        candidates = named_candidates

    candidates.sort(
        key=lambda item: (
            item["name_score"],
            item["valid_rate"]
        ),
        reverse=True
    )

    if len(candidates) > 1:

        first = candidates[0]
        second = candidates[1]

        if (
            first["name_score"] == second["name_score"]
            and abs(first["valid_rate"] - second["valid_rate"]) < 0.001
        ):
            raise ValueError(
                "Ambiguous postal-code fields detected.\n"
                f"Candidates: {candidates}\n"
                "Set POSTAL_CODE_FIELD manually near the top "
                "of this script."
            )

    print("\nPostal-code field candidates:")

    for candidate in candidates:
        print(candidate)

    return candidates[0]["column"]


def create_candidate_map(joined):
    """Create a dictionary of unique postal-code candidates."""

    result = {}

    for counter_id, group in joined.groupby("piste"):

        codes = sorted({
            code
            for code in group["postal_code"]
            if pd.notna(code)
        })

        result[str(counter_id)] = codes

    return result


def read_counter_locations(filepath):
    """Load standardised counter coordinates."""

    if not filepath.exists():
        raise FileNotFoundError(
            f"Counter location CSV not found: {filepath}"
        )

    df = pd.read_csv(
        filepath,
        dtype={"piste": str},
        encoding="utf-8"
    )

    required = {"piste", "x", "y"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"Counter CSV must contain {required}. "
            f"Found: {list(df.columns)}"
        )

    df["piste"] = df["piste"].str.strip()
    df["x"] = pd.to_numeric(df["x"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")

    if df[["piste", "x", "y"]].isna().any().any():
        raise ValueError(
            "Missing or invalid counter IDs or coordinates."
        )

    if df["piste"].duplicated().any():
        raise ValueError(
            "Duplicate bicycle counter IDs found."
        )

    return gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["x"], df["y"]),
        crs=COUNTER_CRS
    )


# ============================================================
# 3. LOAD BICYCLE COUNTER LOCATIONS
# ============================================================

print("\nLoading bicycle counter locations...")

counters = read_counter_locations(COUNTER_FILE)

print("Number of counters:", len(counters))
print("Counter CRS:", counters.crs)

print("\nCounter identifiers:")
print(counters["piste"].tolist())


# ============================================================
# 4. LOAD POSTAL-CODE POLYGONS
# ============================================================

print("\nLocating postal-code shapefile...")

SHAPEFILE = find_shapefile(ZIPCODE_SOURCE)

print("Shapefile:", SHAPEFILE)

postal_areas = gpd.read_file(SHAPEFILE)

if postal_areas.empty:
    raise ValueError("Postal-code shapefile contains no features.")

if postal_areas.crs is None:
    raise ValueError(
        "The postal-code shapefile has no CRS information. "
        "Check that its .prj file is present."
    )

print("\nPostal-code polygon information:")
print("Number of polygons:", len(postal_areas))
print("Original CRS:", postal_areas.crs)
print("Available attributes:", list(postal_areas.columns))


# ============================================================
# 5. DETECT POSTAL-CODE ATTRIBUTE
# ============================================================

postal_field = detect_postal_code_field(postal_areas)

print("\nSelected postal-code field:", postal_field)

postal_areas["postal_code"] = (
    postal_areas[postal_field]
    .map(normalise_postal_code)
)

# Remove records without valid postal codes.
postal_areas = postal_areas[
    postal_areas["postal_code"].notna()
].copy()

if postal_areas.empty:
    raise ValueError(
        "No valid postal-code polygons were found."
    )

print("Valid postal-code polygons:", len(postal_areas))
print(
    "Unique postal codes:",
    postal_areas["postal_code"].nunique()
)


# ============================================================
# 6. VALIDATE GEOMETRIES
# ============================================================

postal_areas = postal_areas[
    postal_areas.geometry.notna()
    & ~postal_areas.geometry.is_empty
].copy()

invalid_geometries = ~postal_areas.geometry.is_valid

print(
    "\nInvalid polygon geometries:",
    int(invalid_geometries.sum())
)

if invalid_geometries.any():
    postal_areas.loc[
        invalid_geometries,
        "geometry"
    ] = postal_areas.loc[
        invalid_geometries,
        "geometry"
    ].make_valid()


# ============================================================
# 7. TRANSFORM BOTH DATASETS TO COMMON CRS
# ============================================================

# Use a projected CRS in metres for accurate spatial matching
# and nearest-polygon distance calculations.

postal_areas = postal_areas.to_crs(COUNTER_CRS)
counters = counters.to_crs(COUNTER_CRS)

print("\nAnalysis CRS:", postal_areas.crs)

if postal_areas.crs.to_epsg() != 3879:
    raise ValueError(
        "Postal areas could not be transformed to EPSG:3879."
    )


# ============================================================
# 8. EXPORT POSTAL AREAS STARTING WITH 00
# ============================================================

postal_areas_00 = postal_areas[
    postal_areas["postal_code"].str.startswith("00")
].copy()

postal_areas_00.to_file(
    OUTPUT_POSTAL_AREAS,
    layer="postal_areas_00",
    driver="GPKG"
)

print(
    "\nPostal areas beginning with 00:",
    postal_areas_00["postal_code"].nunique()
)


# ============================================================
# 9. PERFORM POINT-IN-POLYGON SPATIAL JOIN
# ============================================================

polygon_features = postal_areas[
    ["postal_code", "geometry"]
].copy()

counter_features = counters[
    ["piste", "geometry"]
].copy()

print("\nMatching counters to postal-code polygons...")


# First attempt: point strictly inside a polygon.
within_join = gpd.sjoin(
    counter_features,
    polygon_features,
    how="left",
    predicate="within"
)

within_candidates = create_candidate_map(within_join)


# Second attempt: point intersects a polygon boundary.
intersects_join = gpd.sjoin(
    counter_features,
    polygon_features,
    how="left",
    predicate="intersects"
)

intersects_candidates = create_candidate_map(intersects_join)


# Third attempt: identify nearest polygon for unmatched points.
# This is only a suggestion for manual review, not an automatic match.

try:

    nearest_join = gpd.sjoin_nearest(
        counter_features,
        polygon_features,
        how="left",
        distance_col="nearest_distance_m"
    )

    nearest_candidates = create_candidate_map(nearest_join)

    nearest_distances = (
        nearest_join.groupby("piste")["nearest_distance_m"]
        .min()
        .to_dict()
    )

except Exception as error:

    print(
        "\nWarning: Nearest-polygon calculation unavailable:",
        error
    )

    nearest_candidates = {}
    nearest_distances = {}


# ============================================================
# 10. CREATE ONE MATCH RECORD PER COUNTER
# ============================================================

records = []

for _, counter in counters.iterrows():

    counter_id = str(counter["piste"])

    within_codes = within_candidates.get(counter_id, [])
    intersects_codes = intersects_candidates.get(
        counter_id, []
    )
    nearest_codes = nearest_candidates.get(counter_id, [])

    postal_code = None
    match_method = None

    nearest_distance = nearest_distances.get(
        counter_id,
        None
    )

    # Priority 1: unique point-in-polygon match.
    if len(within_codes) == 1:

        postal_code = within_codes[0]
        match_method = "within"

    elif len(within_codes) > 1:

        match_method = "ambiguous_within"

    # Priority 2: unique boundary intersection.
    elif len(intersects_codes) == 1:

        postal_code = intersects_codes[0]
        match_method = "boundary_intersection"

    elif len(intersects_codes) > 1:

        match_method = "ambiguous_boundary"

    # Priority 3: nearest candidate, requiring manual review.
    elif len(nearest_codes) == 1:

        match_method = "nearest_candidate_review"

    elif len(nearest_codes) > 1:

        match_method = "multiple_nearest_candidates"

    else:

        match_method = "no_candidate_found"

    selected_candidates = (
        within_codes
        if within_codes
        else intersects_codes
    )

    records.append({
        "piste": counter_id,
        "postal_code": postal_code,
        "match_method": match_method,
        "candidate_postal_codes": ";".join(
            selected_candidates
        ),
        "nearest_postal_code_candidate": ";".join(
            nearest_codes
        ),
        "nearest_distance_m": nearest_distance,
        "requires_manual_review": (
            match_method not in {
                "within",
                "boundary_intersection"
            }
        )
    })


mapping = pd.DataFrame(records)


# ============================================================
# 11. VALIDATE MATCH RESULTS
# ============================================================

if len(mapping) != len(counters):
    raise ValueError(
        "The mapping does not contain exactly one row per counter."
    )

if mapping["piste"].duplicated().any():
    raise ValueError(
        "Duplicate counter identifiers in mapping."
    )

matched = mapping[
    mapping["postal_code"].notna()
]

unmatched = mapping[
    mapping["requires_manual_review"]
]

unexpected_prefix = matched[
    ~matched["postal_code"].str.startswith("00")
]


# ============================================================
# 12. SAVE MAPPING CSV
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


# ============================================================
# 13. SAVE REVIEW CSV
# ============================================================

mapping[
    mapping["requires_manual_review"]
].to_csv(
    OUTPUT_REVIEW,
    index=False,
    encoding="utf-8"
)


# ============================================================
# 14. SAVE GEOPACKAGE WITH COUNTER POINTS
# ============================================================

mapping_geodata = counters.merge(
    mapping,
    on=["piste", "x", "y"],
    how="left",
    validate="one_to_one"
)

mapping_geodata.to_file(
    OUTPUT_GEOPACKAGE,
    layer="counter_postal_code_mapping",
    driver="GPKG"
)


# ============================================================
# 15. FINAL REPORT
# ============================================================

print("\n========== POSTAL-CODE MATCHING REPORT ==========")

print("\nPostal-code source:")
print(SHAPEFILE)

print("\nPostal-code attribute:")
print(postal_field)

print("\nPostal polygon CRS:")
print(postal_areas.crs)

print("\nNumber of bicycle counters:")
print(len(counters))

print("\nSuccessfully matched counters:")
print(len(matched))

print("\nUnmatched or ambiguous counters:")
print(len(unmatched))

print("\nMatching methods:")
print(mapping["match_method"].value_counts())

print("\nFinal counter-to-postal-code mapping:")
print(
    mapping[
        [
            "piste",
            "postal_code",
            "match_method",
            "nearest_postal_code_candidate",
            "nearest_distance_m"
        ]
    ].to_string(index=False)
)

print("\nMatches outside the 00xxx prefix:")
print(
    unexpected_prefix[
        ["piste", "postal_code"]
    ].to_string(index=False)
)

print("\nCounters requiring manual review:")
print(
    mapping[
        mapping["requires_manual_review"]
    ].to_string(index=False)
)

print("\nOutput files:")
print(OUTPUT_MAPPING)
print(OUTPUT_GEOPACKAGE)
print(OUTPUT_REVIEW)
print(OUTPUT_POSTAL_AREAS)

print("\n=================================================")
