
import pandas as pd
import pytest

from src.features.preprocessing import (
    clean_data,
    create_features,
    prepare_features,
    build_preprocessor
)


@pytest.fixture
def sample_data():
    """Create a small sample dataset for testing."""

    return pd.DataFrame({
        "customerID": ["001", "002", "003"],
        "tenure": [3, 18, 60],
        "MonthlyCharges": [29.85, 56.95, 89.10],
        "TotalCharges": ["", "1024.50", "5345.20"],
        "Contract": [
            "Month-to-month",
            "One year",
            "Two year"
        ],
        "Churn": ["No", "Yes", "No"]
    })


def test_clean_data_converts_total_charges(sample_data):
    result = clean_data(sample_data)

    assert pd.isna(result.loc[0, "TotalCharges"])
    assert result["TotalCharges"].dtype == "float64"


def test_create_features_adds_tenure_group(sample_data):
    result = create_features(sample_data)

    assert "TenureGroup" in result.columns
    assert result["TenureGroup"].iloc[0] == "0-6 Months"
    assert result["TenureGroup"].iloc[1] == "13-24 Months"
    assert result["TenureGroup"].iloc[2] == "49-72 Months"


def test_prepare_features_encodes_target(sample_data):
    X, y = prepare_features(sample_data)

    assert y.tolist() == [0, 1, 0]
    assert "Churn" not in X.columns


def test_prepare_features_removes_id(sample_data):
    X, y = prepare_features(sample_data)

    assert "customerID" not in X.columns
    assert "MonthlyChargesGroup" not in X.columns


def test_preprocessor_transforms_features(sample_data):
    X, y = prepare_features(sample_data)

    preprocessor = build_preprocessor(X)
    transformed = preprocessor.fit_transform(X)

    assert transformed.shape[0] == 3
    assert transformed.shape[1] > 0
