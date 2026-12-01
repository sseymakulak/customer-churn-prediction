
"""
Prediction utilities.
Customer Churn Prediction
"""

import pandas as pd

from src.preprocessing import clean_data


def predict_churn(model, customer_data, threshold=0.55):
    """
    Predict churn probability and class for new customers.
    """

    data = clean_data(customer_data)

    # Apply the same feature engineering used during training
    data["TenureGroup"] = pd.cut(
        data["tenure"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=[
            "0-6 Months",
            "7-12 Months",
            "13-24 Months",
            "25-48 Months",
            "49-72 Months"
        ]
    )

    probabilities = model.predict_proba(data)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    return pd.DataFrame({
        "Churn_Probability": probabilities,
        "Churn_Prediction": predictions,
        "Churn_Label": [
            "Churn" if prediction == 1 else "No Churn"
            for prediction in predictions
        ]
    })
