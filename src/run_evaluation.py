
"""
Run model evaluation and threshold optimization
for Customer Churn Prediction.
"""

import joblib

from sklearn.model_selection import train_test_split

from src.data.data_loader import load_data

from src.features.preprocessing import prepare_features

from src.models.train import get_cv

from src.evaluation.evaluate import (
    get_oof_probabilities,
    evaluate_thresholds,
    get_best_threshold,
    evaluate_model,
    get_confusion_matrix,
    get_classification_report
)


DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = "models/best_logistic_regression.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.20


def main():

    # 1. Load dataset
    print("\n[1/6] Loading dataset...")

    df = load_data(DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    # 2. Prepare features
    print("\n[2/6] Preparing features...")

    X, y = prepare_features(df)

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

    # 4. Load trained model
    print("\n[4/6] Loading optimized model...")

    model = joblib.load(MODEL_PATH)

    print("Model loaded successfully.")

    # 5. Threshold optimization using OOF probabilities
    print("\n[5/6] Generating OOF probabilities...")

    oof_probabilities = get_oof_probabilities(
        model,
        X_train,
        y_train,
        cv=get_cv()
    )

    threshold_results = evaluate_thresholds(
        y_train,
        oof_probabilities
    )

    print("\nThreshold Comparison:")
    print(threshold_results.round(4).to_string(index=False))

    best_threshold = get_best_threshold(
        threshold_results
    )

    print("\nBest Threshold Results:")

    for metric, value in best_threshold.items():
        print(f"{metric}: {value:.4f}")

    # 6. Evaluate on test dataset
    print("\n[6/6] Evaluating model on test data...")

    test_probabilities = model.predict_proba(X_test)[:, 1]

    test_predictions = (
        test_probabilities >= best_threshold["Threshold"]
    ).astype(int)

    metrics = evaluate_model(
        y_test,
        test_predictions,
        test_probabilities
    )

    print("\nTest Evaluation Metrics:")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(
        get_confusion_matrix(
            y_test,
            test_predictions
        )
    )

    print("\nClassification Report:")
    print(
        get_classification_report(
            y_test,
            test_predictions
        )
    )

    print("\nModel evaluation completed successfully.")


if __name__ == "__main__":
    main()
