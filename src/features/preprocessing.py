
"""
Data preprocessing utilities for Customer Churn Prediction.
"""

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

TENURE_BINS = [-1, 6, 12, 24, 48, 72]

TENURE_LABELS = [
    "0-6 Months",
    "7-12 Months",
    "13-24 Months",
    "25-48 Months",
    "49-72 Months"
]


def validate_columns(df: pd.DataFrame, required_columns: list) -> None:
    """Check whether required columns exist in the dataset."""

    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco Customer Churn data."""

    data = df.copy()

    validate_columns(
        data,
        [TARGET_COLUMN, ID_COLUMN, "tenure", "TotalCharges"]
    )

    # Convert empty TotalCharges values to NaN.
    data["TotalCharges"] = data["TotalCharges"].replace(
        r"^\s*$",
        float("nan"),
        regex=True
    )

    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"],
        errors="coerce"
    )

    return data


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional features from existing columns."""

    data = df.copy()

    data["TenureGroup"] = pd.cut(
        data["tenure"],
        bins=TENURE_BINS,
        labels=TENURE_LABELS
    )

    return data


def prepare_features(df: pd.DataFrame):
    """Prepare feature matrix X and target vector y."""

    data = clean_data(df)
    data = create_features(data)

    # Validate target values before encoding.
    invalid_targets = ~data[TARGET_COLUMN].isin(["No", "Yes"])

    if invalid_targets.any():
        raise ValueError(
            "Target column contains values other than 'No' and 'Yes'."
        )

    # Target encoding.
    y = data[TARGET_COLUMN].map({
        "No": 0,
        "Yes": 1
    })

    # Remove ID, target and leakage-prone feature.
    X = data.drop(
        columns=[
            ID_COLUMN,
            TARGET_COLUMN,
            "MonthlyChargesGroup"
        ],
        errors="ignore"
    )

    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build the preprocessing pipeline."""

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    total_charges_features = ["TotalCharges"]

    numeric_features.remove("TotalCharges")

    categorical_features = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    total_charges_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value=0
                )
            ),
            ("scaler", StandardScaler())
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            (
                "total",
                total_charges_transformer,
                total_charges_features
            ),
            (
                "cat",
                categorical_transformer,
                categorical_features
            )
        ]
    )

    return preprocessor
