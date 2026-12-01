
"""
Model evaluation utilities.
Customer Churn Prediction
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


def evaluate_model(y_true, y_pred, y_proba):
    """
    Calculate classification metrics.
    """

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_true, y_proba)
    }


def get_confusion_matrix(y_true, y_pred):
    """Return confusion matrix."""

    return confusion_matrix(y_true, y_pred)


def get_classification_report(y_true, y_pred):
    """Return detailed classification report."""

    return classification_report(
        y_true,
        y_pred,
        target_names=["No Churn", "Churn"],
        zero_division=0
    )


def evaluate_thresholds(y_true, y_proba, thresholds=None):
    """
    Compare model performance at different thresholds.
    """

    if thresholds is None:
        thresholds = np.arange(0.20, 0.701, 0.025)

    results = []

    for threshold in thresholds:

        y_pred = (y_proba >= threshold).astype(int)

        results.append({
            "Threshold": threshold,
            "Precision": precision_score(
                y_true, y_pred, zero_division=0
            ),
            "Recall": recall_score(
                y_true, y_pred, zero_division=0
            ),
            "F1": f1_score(
                y_true, y_pred, zero_division=0
            )
        })

    return pd.DataFrame(results)


def get_best_threshold(threshold_results):
    """Return threshold with the highest F1 score."""

    best_row = threshold_results.loc[
        threshold_results["F1"].idxmax()
    ]

    return {
        "Threshold": best_row["Threshold"],
        "Precision": best_row["Precision"],
        "Recall": best_row["Recall"],
        "F1": best_row["F1"]
    }

def get_oof_probabilities(
    model,
    X_train,
    y_train,
    cv
):
    """
    Generate out-of-fold churn probabilities
    using cross-validation.
    """

    oof_probabilities = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    return oof_probabilities