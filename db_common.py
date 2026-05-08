from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "medical_students_dataset.csv"


def load_medical_students_data() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df.columns = [normalize_column_name(column) for column in df.columns]
    return df


def normalize_column_name(column_name: str) -> str:
    return (
        column_name.strip()
        .lower()
        .replace(" ", "_")
        .replace("/", "_")
    )
