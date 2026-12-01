
"""
SHAP analysis utilities for Customer Churn Prediction.

Uses LinearExplainer to explain the optimized
Logistic Regression pipeline.
"""

import numpy as np
import pandas as pd
import shap

from scipy import sparse


RANDOM_STATE = 42


def _to_dense(data):
    """Convert sparse matrices to dense NumPy arrays."""

    if sparse.issparse(data):
        return data.toarray()

    return np.asarray(data)


def compute_shap_analysis(
    model,
    X_train,
    X_test,
    background_size=100,
    sample_size=300,
    random_state=RANDOM_STATE
):
    """
    Calculate SHAP values for the optimized pipeline.

    Parameters
    ----------
    model : sklearn Pipeline
        Fitted preprocessing and Logistic Regression pipeline.
    X_train : pd.DataFrame
        Training features.
    X_test : pd.DataFrame
        Test features.
    background_size : int
        Number of background samples.
    sample_size : int
        Number of test samples to explain.
    random_state : int
        Random seed.

    Returns
    -------
    dict
        SHAP explanation, feature importance and
        transformed feature data.
    """

    # 1. Get fitted pipeline components
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    # 2. Transform training and test features
    X_train_transformed = preprocessor.transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    X_train_transformed = _to_dense(X_train_transformed)
    X_test_transformed = _to_dense(X_test_transformed)

    # 3. Get transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    # Remove transformer prefixes for readability
    feature_names = [
        name.split("__", 1)[-1]
        for name in feature_names
    ]

    # 4. Select background samples
    rng = np.random.default_rng(random_state)

    background_indices = rng.choice(
        len(X_train_transformed),
        size=min(background_size, len(X_train_transformed)),
        replace=False
    )

    background_data = X_train_transformed[background_indices]

    # Convert background data to DataFrame
    background_df = pd.DataFrame(
        background_data,
        columns=feature_names
    )

    # 5. Select test samples
    sample_indices = rng.choice(
        len(X_test_transformed),
        size=min(sample_size, len(X_test_transformed)),
        replace=False
    )

    X_sample = X_test_transformed[sample_indices]

    # Convert test samples to DataFrame
    X_sample_df = pd.DataFrame(
        X_sample,
        columns=feature_names
    )

    # 6. Create SHAP LinearExplainer
    explainer = shap.LinearExplainer(
        classifier,
        background_df
    )

    # 7. Calculate SHAP values
    # Passing DataFrame preserves feature names
    shap_explanation = explainer(X_sample_df)

    # 8. Calculate global feature importance
    mean_abs_shap = np.abs(
        shap_explanation.values
    ).mean(axis=0)

    feature_importance = pd.DataFrame({
        "Feature": feature_names,
        "Mean Absolute SHAP": mean_abs_shap
    })

    feature_importance = (
        feature_importance
        .sort_values(
            by="Mean Absolute SHAP",
            ascending=False
        )
        .reset_index(drop=True)
    )

    # 9. Return results
    return {
        "explainer": explainer,
        "shap_values": shap_explanation,
        "X_sample": X_sample_df,
        "feature_importance": feature_importance,
        "feature_names": feature_names,
        "sample_indices": sample_indices
    }
