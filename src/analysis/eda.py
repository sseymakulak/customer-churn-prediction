
"""
Exploratory Data Analysis utilities
for Customer Churn Prediction.
"""

import pandas as pd

from src.features.preprocessing import clean_data, create_features


def analyze_churn_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate customer churn counts and percentages."""

    churn_counts = df["Churn"].value_counts()

    churn_percentages = (
        df["Churn"].value_counts(normalize=True) * 100
    )

    result = pd.DataFrame({
        "Customer Count": churn_counts,
        "Percentage (%)": churn_percentages
    })

    return result.round(2)


def calculate_churn_rate(df: pd.DataFrame) -> dict:
    """Calculate churn and retention rates."""

    total_customers = len(df)

    churned_customers = (df["Churn"] == "Yes").sum()
    retained_customers = (df["Churn"] == "No").sum()

    return {
        "Total Customers": total_customers,
        "Churned Customers": churned_customers,
        "Retained Customers": retained_customers,
        "Churn Rate (%)": churned_customers / total_customers * 100,
        "Retention Rate (%)": retained_customers / total_customers * 100
    }


def compare_numeric_by_churn(df: pd.DataFrame) -> pd.DataFrame:
    """Compare numerical feature means by churn status."""

    data = clean_data(df)

    result = data.groupby("Churn")[
        ["tenure", "MonthlyCharges", "TotalCharges"]
    ].mean()

    return result.round(2)



def calculate_categorical_churn_rates(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Calculate churn rates for categorical feature groups."""

    data = clean_data(df)

    categorical_features = data.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    excluded_columns = ["customerID", "Churn"]

    categorical_features = [
        col for col in categorical_features
        if col not in excluded_columns
    ]

    results = []

    for col in categorical_features:

        churn_rates = (
            data.groupby(col, observed=True)["Churn"]
            .apply(lambda x: (x == "Yes").mean() * 100)
        )

        for category, rate in churn_rates.items():

            results.append({
                "Feature": col,
                "Category": category,
                "Churn Rate (%)": rate
            })

    return (
        pd.DataFrame(results)
        .sort_values(
            by="Churn Rate (%)",
            ascending=False
        )
        .reset_index(drop=True)
        .round(2)
    )


def calculate_numeric_correlations(
    df: pd.DataFrame,
    method: str = "pearson"
) -> pd.DataFrame:
    """Calculate correlation matrix for numerical features."""

    if method not in ["pearson", "spearman"]:
        raise ValueError(
            "Method must be either 'pearson' or 'spearman'."
        )

    data = clean_data(df)

    numeric_df = data.select_dtypes(include=["number"])

    return numeric_df.corr(method=method).round(3)


def calculate_tenure_group_churn(
    df: pd.DataFrame
) -> pd.Series:
    """Calculate churn rates by customer tenure group."""

    data = create_features(clean_data(df))

    result = (
        data.groupby("TenureGroup", observed=True)["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
    )

    return result.round(2)
