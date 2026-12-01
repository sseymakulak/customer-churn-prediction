
"""
Model factory for Customer Churn Prediction.

Centralizes baseline machine learning model definitions.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)


def get_baseline_models(random_state: int = 42) -> dict:
    """
    Create baseline classification models.

    Returns
    -------
    dict
        Dictionary containing baseline classifiers.
    """

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=random_state
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_split=20,
            random_state=random_state
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_split=10,
            random_state=random_state,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=random_state
        )
    }

    return models


def get_model_names() -> list:
    """Return the names of available baseline models."""

    return list(get_baseline_models().keys())
