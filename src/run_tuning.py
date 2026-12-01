
"""
Run hyperparameter optimization
for Customer Churn Prediction.
"""

import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split

from src.data.data_loader import load_data

from src.features.preprocessing import (
    prepare_features,
    build_preprocessor
)

from src.models.train import (
    tune_logistic_regression,
    tune_gradient_boosting,
    compare_tuned_models
)


DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "best_logistic_regression.joblib"


def main():

    # 1. Load dataset
    print("\n[1/6] Loading dataset...")

    df = load_data(DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    # 2. Prepare features
    print("\n[2/6] Preparing features...")

    X, y = prepare_features(df)

    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")

    # 3. Split dataset
    print("\n[3/6] Splitting dataset...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")

    # 4. Build preprocessor
    print("\n[4/6] Building preprocessor...")

    preprocessor = build_preprocessor(X_train)

    # 5. Hyperparameter optimization
    print("\n[5/6] Hyperparameter optimization")

    print("\nTuning Logistic Regression...")

    lr_search = tune_logistic_regression(
        X_train,
        y_train,
        preprocessor
    )

    print("\nBest Logistic Regression Parameters:")
    print(lr_search.best_params_)

    print(f"Best CV F1: {lr_search.best_score_:.4f}")

    print("\nTuning Gradient Boosting...")

    gb_search = tune_gradient_boosting(
        X_train,
        y_train,
        preprocessor
    )

    print("\nBest Gradient Boosting Parameters:")
    print(gb_search.best_params_)

    print(f"Best CV F1: {gb_search.best_score_:.4f}")

    # 6. Compare and save best model
    print("\n[6/6] Comparing tuned models...")

    results = compare_tuned_models(
        lr_search,
        gb_search
    )

    print("\nTuned Model Comparison:")
    print(results.to_string(index=False))

    # Save optimized Logistic Regression pipeline
    print("\nSaving best Logistic Regression model...")

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        lr_search.best_estimator_,
        MODEL_PATH
    )

    print(f"Model saved successfully: {MODEL_PATH}")

    print("\nHyperparameter optimization completed successfully.")


if __name__ == "__main__":
    main()
