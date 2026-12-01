
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "customerID",
    "tenure",
    "TotalCharges",
    "Churn"
}


def load_data(file_path):
    """
    CSV veri setini yükler ve temel veri kontrollerini yapar.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}"
        )

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError("Dataset is empty.")

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    return df
