
"""
Model training and hyperparameter optimization.
Customer Churn Prediction
"""

import pandas as pd

from scipy.stats import loguniform

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    RandomizedSearchCV
)

from src.models.model_factory import get_baseline_models


RANDOM_STATE = 42


def get_cv():
    """Create stratified 5-fold cross-validation."""

    return StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )


def create_pipeline(preprocessor, classifier):
    """Combine preprocessing and classifier."""

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )


def evaluate_baseline_models(
    X_train,
    y_train,
    preprocessor
):
    """
    Evaluate baseline models using 5-fold CV.

    Returns a DataFrame containing mean and
    standard deviation of evaluation metrics.
    """

    models = get_baseline_models()
    cv = get_cv()

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    results = []

    for name, classifier in models.items():

        pipeline = create_pipeline(
            preprocessor,
            classifier
        )

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1
        )

        results.append({
            "Model": name,
            "Accuracy Mean": scores["test_accuracy"].mean(),
            "Accuracy Std": scores["test_accuracy"].std(),
            "Precision Mean": scores["test_precision"].mean(),
            "Recall Mean": scores["test_recall"].mean(),
            "F1 Mean": scores["test_f1"].mean(),
            "ROC-AUC Mean": scores["test_roc_auc"].mean(),
            "ROC-AUC Std": scores["test_roc_auc"].std()
        })

    return (
        pd.DataFrame(results)
        .sort_values(
            by="ROC-AUC Mean",
            ascending=False
        )
        .reset_index(drop=True)
    )


def tune_logistic_regression(
    X_train,
    y_train,
    preprocessor
):
    """Optimize Logistic Regression hyperparameters."""

    pipeline = create_pipeline(
        preprocessor,
        LogisticRegression(
            max_iter=3000,
            random_state=RANDOM_STATE
        )
    )

    params = {
        "classifier__C": loguniform(0.001, 100),
        "classifier__class_weight": [None, "balanced"],
        "classifier__solver": ["lbfgs"]
    }

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=params,
        n_iter=20,
        scoring={
            "f1": "f1",
            "recall": "recall",
            "roc_auc": "roc_auc"
        },
        refit="f1",
        cv=get_cv(),
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1
    )

    search.fit(X_train, y_train)

    return search


def tune_gradient_boosting(
    X_train,
    y_train,
    preprocessor
):
    """Optimize Gradient Boosting hyperparameters."""

    pipeline = create_pipeline(
        preprocessor,
        GradientBoostingClassifier(
            random_state=RANDOM_STATE
        )
    )

    params = {
        "classifier__n_estimators": [100, 150, 200, 250],
        "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "classifier__max_depth": [2, 3, 4],
        "classifier__min_samples_leaf": [5, 10, 20],
        "classifier__subsample": [0.8, 1.0]
    }

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=params,
        n_iter=20,
        scoring={
            "f1": "f1",
            "recall": "recall",
            "roc_auc": "roc_auc"
        },
        refit="f1",
        cv=get_cv(),
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1
    )

    search.fit(X_train, y_train)

    return search


def compare_tuned_models(lr_search, gb_search):
    """Compare optimized models using cross-validation results."""

    results = []

    for name, search in [
        ("Tuned Logistic Regression", lr_search),
        ("Tuned Gradient Boosting", gb_search)
    ]:

        best_index = search.best_index_

        results.append({
            "Model": name,
            "CV F1": search.cv_results_["mean_test_f1"][best_index],
            "CV Recall": search.cv_results_["mean_test_recall"][best_index],
            "CV ROC-AUC": search.cv_results_["mean_test_roc_auc"][best_index],
            "Best Params": search.best_params_
        })

    return pd.DataFrame(results)
