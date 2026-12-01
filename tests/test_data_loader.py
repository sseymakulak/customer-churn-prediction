
import pandas as pd
import pytest

from src.data.data_loader import load_data


def test_load_data_successfully(tmp_path):
    sample = pd.DataFrame({
        "customerID": ["001", "002"],
        "tenure": [3, 18],
        "TotalCharges": ["", "1024.50"],
        "Churn": ["No", "Yes"]
    })

    file_path = tmp_path / "sample.csv"
    sample.to_csv(file_path, index=False)

    result = load_data(file_path)

    assert result.shape == (2, 4)
    assert list(result.columns) == list(sample.columns)


def test_load_data_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_data("data/non_existing_file.csv")


def test_load_data_empty_file(tmp_path):
    file_path = tmp_path / "empty.csv"
    file_path.write_text(
        "customerID,tenure,TotalCharges,Churn\n",
        encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Dataset is empty"):
        load_data(file_path)


def test_load_data_missing_columns(tmp_path):
    sample = pd.DataFrame({
        "customerID": ["001"],
        "tenure": [3]
    })

    file_path = tmp_path / "invalid.csv"
    sample.to_csv(file_path, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        load_data(file_path)
