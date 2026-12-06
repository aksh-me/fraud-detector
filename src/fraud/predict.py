"""Score one transaction typed into the app, and explain the score in plain words."""

import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from fraud.features import FEATURES

PRESETS = {
    "Typical purchase": {
        "amount": 45.0,
        "category": "grocery_pos",
        "when": datetime(2020, 7, 1, 14, 0),
        "age": 42,
        "distance_km": 30.0,
        "usual_amount": 50.0,
        "txns_last_24h": 1,
    },
    "Suspicious purchase": {
        "amount": 900.0,
        "category": "shopping_net",
        "when": datetime(2020, 7, 1, 3, 0),
        "age": 42,
        "distance_km": 80.0,
        "usual_amount": 60.0,
        "txns_last_24h": 7,
    },
}


def load_model(models_dir: Path = Path("models")) -> tuple[Pipeline, float]:
    models_dir = Path(models_dir)
    model = joblib.load(models_dir / "model.joblib")
    threshold = json.loads((models_dir / "threshold.json").read_text())["threshold"]
    return model, threshold


def row_from_inputs(inputs: dict) -> pd.DataFrame:
    """Turn the app's form values into one row of model features. Rejects impossible values."""
    if inputs["usual_amount"] <= 0:
        raise ValueError("The customer's usual purchase amount must be more than $0.")
    if inputs["amount"] < 0:
        raise ValueError("The amount can't be negative.")
    if inputs["distance_km"] < 0:
        raise ValueError("Distance from home can't be negative.")
    if inputs["txns_last_24h"] < 0:
        raise ValueError("The number of recent purchases can't be negative.")
    if not 18 <= inputs["age"] <= 100:
        raise ValueError("Customer age must be between 18 and 100.")

    row = {
        "amt": inputs["amount"],
        "hour": inputs["when"].hour,
        "age": inputs["age"],
        "distance_km": inputs["distance_km"],
        "amt_vs_usual": inputs["amount"] / inputs["usual_amount"],
        "txns_last_24h": inputs["txns_last_24h"],
        "category": inputs["category"],
    }
    return pd.DataFrame([row])[FEATURES]


def _clock(hour: int) -> str:
    suffix = "a.m." if hour < 12 else "p.m."
    return f"{hour % 12 or 12} {suffix}"


def _describe(feature: str, row: pd.Series) -> str:
    value = row[feature]
    # Build only the phrase asked for: number formats like ",.2f" would crash on the category text.
    if feature == "amt":
        return f"amount of ${value:,.2f}"
    if feature == "hour":
        return f"made at {_clock(int(value))}"
    if feature == "age":
        return f"customer is {value} years old"
    if feature == "distance_km":
        return f"{value:,.0f} km from the customer's home"
    if feature == "amt_vs_usual":
        return f"amount is {value:.1f}× this customer's usual"
    if feature == "txns_last_24h":
        return f"{value} purchase{'' if value == 1 else 's'} on this card in the last 24 hours"
    return f"category: {str(value).replace('_', ' ')}"


def reasons(model: Pipeline, row: pd.DataFrame, top_n: int = 3) -> list[str]:
    """The `top_n` features that moved this score the most (up or down), as plain phrases."""
    prep, classifier = model.named_steps["prep"], model.named_steps["model"]
    transformed = prep.transform(row)
    contributions = shap.TreeExplainer(classifier).shap_values(transformed)[0]

    # The category was split into one column per category ("cat__category_grocery_pos", ...);
    # add those back together so "category" counts as one reason.
    per_feature = dict.fromkeys(FEATURES, 0.0)
    for column, contribution in zip(prep.get_feature_names_out(), contributions):
        name = column.split("__", 1)[1]
        feature = "category" if column.startswith("cat__") else name
        per_feature[feature] += contribution

    # Rank by size of the push, whichever direction, and say which way each one pushed.
    strongest = sorted(per_feature, key=lambda f: abs(per_feature[f]), reverse=True)[:top_n]
    return [
        f"{_describe(f, row.iloc[0])} ({'raises' if per_feature[f] > 0 else 'lowers'} risk)"
        for f in strongest
    ]


def predict_one(model: Pipeline, threshold: float, inputs: dict) -> dict:
    row = row_from_inputs(inputs)
    score = float(model.predict_proba(row)[0, 1])
    return {"score": score, "flagged": score >= threshold, "reasons": reasons(model, row)}
