import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]

file = (
    ROOT / "resources" / "data" / "interim"
    / "paavo_median_income_by_postal_code.csv"
)

income = pd.read_csv(
    file,
    dtype={"postal_code": str}
)

zero_income = income[
    income["median_disposable_income_eur"] == 0
]

print("Number of zero-income observations:", len(zero_income))

print(
    zero_income.head(30).to_string(index=False)
)