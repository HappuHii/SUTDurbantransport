
"""
Download median disposable income for Helsinki postal-code areas
from Statistics Finland's Paavo database.

Source:
    Paavo table 12f1, 2026 release

Variable:
    hr_mtu - Median income of inhabitants (HR)

Postal codes:
    00xxx only

Years:
    2014-2024

Raw output:
    resources/data/raw/income/paavo_table_metadata.json
    resources/data/raw/income/paavo_median_income_2014_2024.json

Processed output:
    resources/data/interim/paavo_median_income_by_postal_code.csv
    resources/data/interim/paavo_excluded_zero_income_areas.csv
"""

from pathlib import Path
from itertools import product
import json
import re

import pandas as pd
import requests


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[4]

RAW_DIR = (
    ROOT / "resources" / "data" / "raw" / "income"
)

INTERIM_DIR = (
    ROOT / "resources" / "data" / "interim"
)

RAW_DIR.mkdir(parents=True, exist_ok=True)
INTERIM_DIR.mkdir(parents=True, exist_ok=True)

METADATA_FILE = (
    RAW_DIR / "paavo_table_metadata.json"
)

RAW_DATA_FILE = (
    RAW_DIR / "paavo_median_income_2014_2024.json"
)

OUTPUT_FILE = (
    INTERIM_DIR / "paavo_median_income_by_postal_code.csv"
)

EXCLUDED_FILE = (
    INTERIM_DIR / "paavo_excluded_zero_income_areas.csv"
)


# ============================================================
# 2. STATISTICS FINLAND API SETTINGS
# ============================================================

API_URL = (
    "https://pxdata.stat.fi/PxWeb/api/v1/en/"
    "Postinumeroalueittainen_avoin_tieto/"
    "2026/"
    "12f1_ja2026.px"
)

START_YEAR = 2014
END_YEAR = 2024

POSTAL_CODE_PREFIX = "00"

INCOME_LABEL = "Median income of inhabitants (HR)"
EXPECTED_INCOME_CODE = "hr_mtu"

TIMEOUT = 120


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def normalise_text(value):
    """Normalise text for comparisons."""

    return str(value).strip().casefold()


def save_json(data, filepath):
    """Save API response as JSON."""

    with open(filepath, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )


def extract_variables(metadata):
    """Extract dimensions from PxWeb metadata."""

    if isinstance(metadata, dict):

        variables = metadata.get("variables")

        if isinstance(variables, list):
            return variables

    if isinstance(metadata, list):
        return metadata

    raise ValueError(
        "Unexpected PxWeb metadata structure. "
        "Expected a dictionary containing 'variables'."
    )


def get_dimension(variables, search_terms):
    """Find a dimension by its English label or API code."""

    if isinstance(search_terms, str):
        search_terms = [search_terms]

    search_terms = [
        normalise_text(term)
        for term in search_terms
    ]

    for variable in variables:

        label = normalise_text(
            variable.get("text", "")
        )

        code = normalise_text(
            variable.get("code", "")
        )

        if any(
            term in label or term in code
            for term in search_terms
        ):
            return variable

    available = [
        {
            "code": variable.get("code"),
            "text": variable.get("text")
        }
        for variable in variables
    ]

    raise ValueError(
        f"Could not identify dimension {search_terms}. "
        f"Available dimensions: {available}"
    )


def get_category_mapping(variable):
    """Return category codes and readable labels."""

    codes = variable.get("values", [])
    labels = variable.get("valueTexts", [])

    if len(codes) != len(labels):
        raise ValueError(
            f"Category code/label mismatch in "
            f"{variable.get('text')}."
        )

    return dict(zip(codes, labels))


def parse_jsonstat2(data):
    """Convert a dense JSON-stat2 response to pandas."""

    if not isinstance(data, dict):
        raise ValueError("Invalid JSON-stat2 response.")

    dimension_ids = data.get("id")
    dimension_sizes = data.get("size")
    dimensions = data.get("dimension")
    values = data.get("value")

    if not all([
        isinstance(dimension_ids, list),
        isinstance(dimension_sizes, list),
        isinstance(dimensions, dict),
        isinstance(values, list)
    ]):
        raise ValueError(
            "Unexpected JSON-stat2 response structure."
        )

    expected_length = 1

    for size in dimension_sizes:
        expected_length *= size

    if len(values) != expected_length:
        raise ValueError(
            f"Expected {expected_length} values, "
            f"received {len(values)}."
        )

    axes = {}

    for dimension_id in dimension_ids:

        category = dimensions[dimension_id]["category"]

        index = category["index"]
        labels = category.get("label", {})

        if isinstance(index, dict):
            ordered_codes = sorted(
                index,
                key=lambda code: index[code]
            )
        elif isinstance(index, list):
            ordered_codes = index
        else:
            raise ValueError(
                f"Invalid category index: {dimension_id}"
            )

        axes[dimension_id] = {
            "codes": ordered_codes,
            "labels": labels
        }

    records = []

    for coordinates in product(
        *[range(size) for size in dimension_sizes]
    ):

        # Find the value's position in the flat data array.
        flat_index = 0

        for coordinate, size in zip(
            coordinates,
            dimension_sizes
        ):
            flat_index = flat_index * size + coordinate

        record = {
            "raw_value": values[flat_index]
        }

        for dimension_id, coordinate in zip(
            dimension_ids,
            coordinates
        ):

            category_code = (
                axes[dimension_id]["codes"][coordinate]
            )

            category_label = (
                axes[dimension_id]["labels"].get(
                    category_code,
                    category_code
                )
            )

            record[dimension_id] = category_code

            record[f"{dimension_id}_label"] = category_label

        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# 4. CONNECT TO STATISTICS FINLAND
# ============================================================

print("Connecting to Statistics Finland...")
print("API:", API_URL)

session = requests.Session()

session.headers.update({
    "User-Agent": "Helsinki-Winter-Cycling-Research/1.0",
    "Accept": "application/json"
})


# ============================================================
# 5. RETRIEVE TABLE METADATA
# ============================================================

metadata_response = session.get(
    API_URL,
    timeout=30
)

if not metadata_response.ok:
    print("HTTP status:", metadata_response.status_code)
    print("API error:", metadata_response.text[:3000])

metadata_response.raise_for_status()

metadata = metadata_response.json()

save_json(metadata, METADATA_FILE)

print("\nTable metadata retrieved successfully.")

variables = extract_variables(metadata)

print("\nAvailable dimensions:")

for variable in variables:
    print(
        variable.get("code"),
        "-",
        variable.get("text")
    )


# ============================================================
# 6. IDENTIFY TABLE DIMENSIONS
# ============================================================

postal_dimension = get_dimension(
    variables,
    ["postal code area", "postal code", "postinumeroalue"]
)

information_dimension = get_dimension(
    variables,
    ["information", "tiedot"]
)

year_dimension = get_dimension(
    variables,
    ["year", "vuosi"]
)

print("\nIdentified dimensions:")
print("Postal code:", postal_dimension["code"])
print("Information:", information_dimension["code"])
print("Year:", year_dimension["code"])

information_labels = get_category_mapping(
    information_dimension
)


# ============================================================
# 7. IDENTIFY MEDIAN INCOME VARIABLE
# ============================================================

matching_codes = [
    code
    for code, label in information_labels.items()
    if normalise_text(label)
    == normalise_text(INCOME_LABEL)
]

if EXPECTED_INCOME_CODE in information_labels:

    median_income_code = EXPECTED_INCOME_CODE

elif len(matching_codes) == 1:

    median_income_code = matching_codes[0]

else:

    raise ValueError(
        "Could not uniquely identify median income.\n"
        f"Expected code: {EXPECTED_INCOME_CODE}\n"
        f"Matching labels: {matching_codes}\n"
        f"Available values: {information_labels}"
    )

print("\nSelected income variable:")
print(median_income_code)
print(information_labels[median_income_code])


# ============================================================
# 8. SELECT HELSINKI POSTAL CODES (00XXX)
# ============================================================

# All postal codes are kept as strings.
# This preserves leading zeros.

postal_codes = [
    str(code)
    for code in postal_dimension["values"]
    if re.fullmatch(r"00\d{3}", str(code))
]

if not postal_codes:
    raise ValueError(
        "No postal codes beginning with 00 were found."
    )

print("\nPostal-code selection:")
print("Prefix:", POSTAL_CODE_PREFIX)
print("Number of selected postal codes:", len(postal_codes))
print("First 20 postal codes:", postal_codes[:20])


# ============================================================
# 9. SELECT YEARS
# ============================================================

selected_years = [
    str(year)
    for year in year_dimension["values"]
    if str(year).isdigit()
    and START_YEAR <= int(year) <= END_YEAR
]

if not selected_years:
    raise ValueError("No requested years found.")

print("\nSelected years:")
print(selected_years)


# ============================================================
# 10. CHECK REQUEST SIZE
# ============================================================

number_of_cells = (
    len(postal_codes) * len(selected_years)
)

print("\nRequested data cells:")
print(number_of_cells)

if number_of_cells > 100000:
    raise ValueError(
        "Request exceeds the 100,000-cell API limit."
    )


# ============================================================
# 11. BUILD PXWEB QUERY
# ============================================================

selections = {
    postal_dimension["code"]: postal_codes,
    information_dimension["code"]: [median_income_code],
    year_dimension["code"]: selected_years
}

query = []

for variable in variables:

    variable_code = variable["code"]

    if variable_code not in selections:
        raise ValueError(
            f"Unexpected table dimension: {variable_code}"
        )

    query.append({
        "code": variable_code,
        "selection": {
            "filter": "item",
            "values": selections[variable_code]
        }
    })

payload = {
    "query": query,
    "response": {
        "format": "json-stat2"
    }
}

print("\nPxWeb query prepared.")


# ============================================================
# 12. DOWNLOAD MEDIAN INCOME
# ============================================================

print("\nDownloading income observations...")

response = session.post(
    API_URL,
    json=payload,
    timeout=TIMEOUT
)

if not response.ok:
    print("HTTP status:", response.status_code)
    print("API error:", response.text[:3000])

response.raise_for_status()

api_data = response.json()

save_json(api_data, RAW_DATA_FILE)

print("Raw API response saved.")


# ============================================================
# 13. CONVERT JSON-STAT2 INTO DATAFRAME
# ============================================================

data = parse_jsonstat2(api_data)

postal_code_column = postal_dimension["code"]
information_column = information_dimension["code"]
year_column = year_dimension["code"]

# Filter selected median-income variable.
data = data[
    data[information_column].astype(str)
    == str(median_income_code)
].copy()

# Extract postal codes.
data["postal_code"] = (
    data[postal_code_column].astype(str)
)

# Safety check: only 00xxx postal codes.
data = data[
    data["postal_code"].str.fullmatch(r"00\d{3}")
].copy()

# Extract area names.
data["postal_area_name"] = (
    data[f"{postal_code_column}_label"]
    .astype(str)
    .str.replace(
        r"^\d{5}\s*",
        "",
        regex=True
    )
)

# Extract years.
data["year"] = pd.to_numeric(
    data[year_column],
    errors="raise"
).astype(int)

# Convert income values to numeric.
data["median_disposable_income_eur"] = pd.to_numeric(
    data["raw_value"],
    errors="coerce"
)

# Mark missing/confidential observations.
data["income_missing"] = (
    data["median_disposable_income_eur"].isna()
)


# ============================================================
# 14. CREATE CLEAN INCOME DATAFRAME
# ============================================================

income = data[
    [
        "postal_code",
        "postal_area_name",
        "year",
        "median_disposable_income_eur",
        "income_missing"
    ]
].copy()

income = income.sort_values(
    ["postal_code", "year"]
).reset_index(drop=True)


# ============================================================
# 15. EXCLUDE AREAS WITH ZERO INCOME IN EVERY YEAR
# ============================================================

# Exclude an entire postal-code area only when:
#   1. At least one income observation is available.
#   2. Every available income observation is zero.
#
# Missing observations are not treated as zero.

zero_only_mask = (
    income.groupby("postal_code")[
        "median_disposable_income_eur"
    ]
    .transform(
        lambda values:
        values.notna().any()
        and values.dropna().eq(0).all()
    )
)

excluded_income = income[zero_only_mask].copy()

income = income[~zero_only_mask].copy()

# Save excluded postal areas separately.
excluded_income.to_csv(
    EXCLUDED_FILE,
    index=False,
    encoding="utf-8"
)

excluded_postal_codes = sorted(
    excluded_income["postal_code"].unique()
)

print("\nZero-income area exclusion:")
print("Excluded postal-code areas:", len(excluded_postal_codes))
print("Excluded postal codes:", excluded_postal_codes)
print("Excluded observations:", len(excluded_income))


# ============================================================
# 16. VALIDATE FINAL DATASET
# ============================================================

if income.empty:
    raise ValueError("Final income dataset is empty.")

if income.duplicated(
    ["postal_code", "year"]
).any():
    raise ValueError(
        "Duplicate postal-code/year observations found."
    )

if not income["postal_code"].str.fullmatch(
    r"00\d{3}"
).all():
    raise ValueError(
        "Postal codes outside the 00xxx prefix remain."
    )

if not income["year"].between(
    START_YEAR,
    END_YEAR
).all():
    raise ValueError("Unexpected years found.")

if (income["median_disposable_income_eur"].dropna() == 0).any():
    raise ValueError(
        "A zero-income observation remains in the final dataset."
    )

actual_years = sorted(income["year"].unique())

if actual_years != list(range(START_YEAR, END_YEAR + 1)):
    raise ValueError(
        f"Unexpected year coverage: {actual_years}"
    )


# ============================================================
# 17. SAVE FINAL INCOME DATASET
# ============================================================

income.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8"
)


# ============================================================
# 18. DATA QUALITY REPORT
# ============================================================

print("\n========== HELSINKI MEDIAN INCOME REPORT ==========")

print("\nPostal-code prefix:")
print(POSTAL_CODE_PREFIX)

print("\nDataset dimensions:")
print(income.shape)

print("\nNumber of postal-code areas:")
print(income["postal_code"].nunique())

print("\nYears:")
print(actual_years)

print("\nPostal codes:")
print(
    sorted(income["postal_code"].unique())
)

print("\nMissing/confidential income observations:")
print(income["income_missing"].sum())

print("\nMedian income summary (EUR):")
print(
    income["median_disposable_income_eur"]
    .describe()
    .round(2)
)

print("\nExample observations:")
print(income.head(10).to_string(index=False))

print("\nSaved files:")
print("Raw metadata:", METADATA_FILE)
print("Raw API response:", RAW_DATA_FILE)
print("Clean income dataset:", OUTPUT_FILE)
print("Excluded areas:", EXCLUDED_FILE)

print("\n===================================================")
