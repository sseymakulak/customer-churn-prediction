
"""
Run SHAP explainability analysis
for Customer Churn Prediction.

This script:
1. Loads the Telco Customer Churn dataset.
2. Prepares training and test data.
3. Loads the optimized Logistic Regression pipeline.
4. Computes SHAP values.
5. Saves feature importance as CSV.
6. Generates SHAP visualizations.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split

from src.data.data_loader import load_data
from src.features.preprocessing import prepare_features
from src.explainability.shap_analysis import compute_shap_analysis


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = "models/best_logistic_regression.joblib"

REPORT_DIR = Path("reports")

RANDOM_STATE = 42
TEST_SIZE = 0.20


# --------------------------------------------------
# Main workflow
# --------------------------------------------------

def main():

    # 1. Load dataset
    print("\n[1/6] Loading dataset...")

    df = load_data(DATA_PATH)

    X, y = prepare_features(df)

    print(f"Dataset shape: {df.shape}")
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")


    # 2. Split dataset
    print("\n[2/6] Splitting dataset...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")


    # 3. Load trained model
    print("\n[3/6] Loading trained model...")

    model = joblib.load(MODEL_PATH)

    print("Optimized Logistic Regression model loaded.")


    # 4. Compute SHAP values
    print("\n[4/6] Computing SHAP values...")

    results = compute_shap_analysis(
        model=model,
        X_train=X_train,
        X_test=X_test,
        background_size=100,
        sample_size=300,
        random_state=RANDOM_STATE
    )

    shap_values = results["shap_values"]
    feature_importance = results["feature_importance"]

    print("\nTop 15 SHAP Features:")

    print(
        feature_importance.head(15).to_string(index=False)
    )


    # 5. Save numerical results
    print("\n[5/6] Saving SHAP results...")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = REPORT_DIR / "shap_feature_importance.csv"

    feature_importance.to_csv(
        csv_path,
        index=False
    )

    print(f"Feature importance saved: {csv_path}")


    # 6. Generate visualizations
    print("\n[6/6] Generating SHAP visualizations...")

    # SHAP Feature Importance Bar Plot
    shap.plots.bar(
        shap_values,
        max_display=15,
        show=False
    )

    plt.gcf().set_size_inches(10, 7)
    plt.tight_layout()

    bar_plot_path = REPORT_DIR / "shap_feature_importance.png"

    plt.savefig(
        bar_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Bar plot saved: {bar_plot_path}")


    # SHAP Summary Beeswarm Plot
    shap.plots.beeswarm(
        shap_values,
        max_display=15,
        show=False
    )

    plt.gcf().set_size_inches(10, 7)
    plt.tight_layout()

    summary_plot_path = REPORT_DIR / "shap_summary_plot.png"

    plt.savefig(
        summary_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Summary plot saved: {summary_plot_path}")


    print("\nSHAP analysis completed successfully.")


# --------------------------------------------------
# Entry point
# --------------------------------------------------

if __name__ == "__main__":
    main()
