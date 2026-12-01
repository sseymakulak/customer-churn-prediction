
"""
Statistical analysis utilities for Customer Churn Prediction.

Includes:
- Chi-square test
- Cramér's V
- Mann-Whitney U test
"""

import pandas as pd

from scipy.stats import chi2_contingency, mannwhitneyu

from src.features.preprocessing import clean_data


def calculate_cramers_v(
    contingency_table: pd.DataFrame
) -> float:
    """
    Calculate Cramér's V association measure.

    Parameters
    ----------
    contingency_table : pd.DataFrame
        Contingency table between two categorical variables.

    Returns
    -------
    float
        Cramér's V value.
    """

    chi2, _, _, _ = chi2_contingency(contingency_table)

    n = contingency_table.to_numpy().sum()
    rows, columns = contingency_table.shape

    denominator = min(rows - 1, columns - 1)

    if denominator <= 0 or n == 0:
        return 0.0

    return (chi2 / (n * denominator)) ** 0.5


def chi_square_test(
    df: pd.DataFrame,
    feature: str,
    target: str = "Churn"
) -> dict:
    """
    Perform Chi-square test and calculate Cramér's V.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.
    feature : str
        Categorical feature to analyze.
    target : str
        Target column.

    Returns
    -------
    dict
        Chi-square statistics and association strength.
    """

    contingency_table = pd.crosstab(
        df[feature],
        df[target]
    )

    chi2, p_value, degrees_of_freedom, _ = (
        chi2_contingency(contingency_table)
    )

    cramers_v = calculate_cramers_v(contingency_table)

    return {
        "Feature": feature,
        "Chi2": chi2,
        "P-Value": p_value,
        "Degrees of Freedom": degrees_of_freedom,
        "Cramers V": cramers_v
    }


def mann_whitney_test(
    df: pd.DataFrame,
    feature: str,
    target: str = "Churn"
) -> dict:
    """
    Compare numerical distributions between churn groups.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.
    feature : str
        Numerical feature to analyze.
    target : str
        Target column.

    Returns
    -------
    dict
        Mann-Whitney U statistics and group medians.
    """

    # Clean dataset.
    data = clean_data(df)

    # Ensure the selected feature is numeric.
    data[feature] = pd.to_numeric(
        data[feature],
        errors="coerce"
    )

    # Separate churn groups and remove missing values.
    group_no = data.loc[
        data[target] == "No",
        feature
    ].dropna()

    group_yes = data.loc[
        data[target] == "Yes",
        feature
    ].dropna()

    if group_no.empty or group_yes.empty:
        raise ValueError(
            "Both churn groups must contain valid numeric values."
        )

    # Perform Mann-Whitney U test.
    statistic, p_value = mannwhitneyu(
        group_no,
        group_yes,
        alternative="two-sided"
    )

    return {
        "Feature": feature,
        "U Statistic": statistic,
        "P-Value": p_value,
        "No Median": group_no.median(),
        "Yes Median": group_yes.median()
    }
