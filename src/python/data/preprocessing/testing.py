import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]

file_path = (
    ROOT
    / "resources"
    / "data"
    / "processed"
    / "winter_cycling_complete_dataset.csv"
)

df = pd.read_csv(file_path)

car_columns = [
    col for col in df.columns
    if any(
        word in col.lower()
        for word in ["car", "auto", "household", "ownership"]
    )
]

print(car_columns)