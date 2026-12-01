
import pandas as pd
from src.data.data_loader import load_data
from sklearn.model_selection import train_test_split

from src.features.preprocessing import (
    prepare_features,
    build_preprocessor
)

from src.models.train import evaluate_baseline_models
from src.models.model_factory import get_baseline_models

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20


def main():
    print("\n[1/5] Loading dataset...")

    df = load_data(DATA_PATH)
    print(f"Dataset shape: {df.shape}")

    print("\n[2/5] Preparing features...")

    X, y = prepare_features(df)

    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")

    print("\n[3/5] Splitting dataset...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(f"Training samples: {X_train.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")

    print("\n[4/5] Building preprocessor...")

    preprocessor = build_preprocessor(X_train)

    print("\n[5/5] Evaluating baseline models...")

    models = get_baseline_models()

    print(f"Models: {list(models.keys())}")

    results = evaluate_baseline_models(
        X_train,
        y_train,
        preprocessor
    )

    print("\nBaseline Model Results:")
    print(results.round(4).to_string(index=False))

    print("\nTraining workflow completed successfully.")


if __name__ == "__main__":
    main()
