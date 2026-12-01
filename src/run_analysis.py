
"""
Run exploratory data analysis and statistical tests
for Customer Churn Prediction.
"""

from src.data.data_loader import load_data

from src.analysis.eda import (
    analyze_churn_distribution,
    calculate_churn_rate,
    compare_numeric_by_churn,
    calculate_categorical_churn_rates,
    calculate_numeric_correlations,
    calculate_tenure_group_churn,
)

from src.analysis.statistical_analysis import (
    chi_square_test,
    mann_whitney_test,
)


DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"


def main():

    # 1. Load dataset
    print("\n[1/6] Loading dataset...")

    df = load_data(DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    # 2. Churn distribution
    print("\n[2/6] Churn Distribution")

    print(analyze_churn_distribution(df))

    print("\nChurn and Retention Rates:")

    for key, value in calculate_churn_rate(df).items():
        print(f"{key}: {value:.2f}" if isinstance(value, float)
              else f"{key}: {value}")

    # 3. Numerical analysis
    print("\n[3/6] Numerical Feature Analysis")

    print("\nMean values by churn status:")
    print(compare_numeric_by_churn(df))

    print("\nTenure Group Churn Rates:")
    print(calculate_tenure_group_churn(df))

    print("\nNumerical Correlations:")
    print(calculate_numeric_correlations(df))

    # 4. Categorical analysis
    print("\n[4/6] Categorical Churn Analysis")

    categorical_results = calculate_categorical_churn_rates(df)

    print(categorical_results.to_string(index=False))

    # 5. Chi-square tests
    print("\n[5/6] Chi-square Tests")

    categorical_features = [
        "Contract",
        "OnlineSecurity",
        "TechSupport",
        "InternetService",
        "PaymentMethod",
    ]

    chi_square_results = []

    for feature in categorical_features:
        result = chi_square_test(df, feature)
        chi_square_results.append(result)

    print(
        __import__("pandas").DataFrame(
            chi_square_results
        ).round(4).to_string(index=False)
    )

    # 6. Mann-Whitney U tests
    print("\n[6/6] Mann-Whitney U Tests")

    numerical_features = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
    ]

    mann_whitney_results = []

    for feature in numerical_features:
        result = mann_whitney_test(df, feature)
        mann_whitney_results.append(result)

    print(
        __import__("pandas").DataFrame(
            mann_whitney_results
        ).round(4).to_string(index=False)
    )

    print("\nAnalysis workflow completed successfully.")


if __name__ == "__main__":
    main()

