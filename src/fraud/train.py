"""Train and compare two models, then save the better-explained one for the app.

Run with:  python -m fraud.train
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import PrecisionRecallDisplay
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fraud.evaluate import BUDGETS, summarize
from fraud.features import CATEGORICAL, FEATURES, NUMERIC, build_features, load_raw

plt.switch_backend("Agg")  # draw charts to files, never open a window (also works in CI)

ALERT_BUDGET = BUDGETS["1%"]
DATASET_HELP = (
    "Download the Kaggle dataset 'Credit Card Transactions Fraud Detection Dataset' "
    "by kartik2112 and put fraudTrain.csv and fraudTest.csv in {data_dir}/"
)


def _prep(scale_numbers: bool) -> ColumnTransformer:
    numbers = StandardScaler() if scale_numbers else "passthrough"
    # handle_unknown="ignore": a category never seen in training just gets all zeros, no crash.
    categories = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", numbers, NUMERIC), ("cat", categories, CATEGORICAL)])


def make_pipelines() -> dict[str, Pipeline]:
    # class_weight="balanced": fraud is rare, so each fraud row counts much more during training.
    return {
        "logistic": Pipeline([
            ("prep", _prep(scale_numbers=True)),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ]),
        "boosting": Pipeline([
            ("prep", _prep(scale_numbers=False)),  # trees don't need scaled numbers
            ("model", HistGradientBoostingClassifier(class_weight="balanced", random_state=0)),
        ]),
    }


def _results_table(summaries: dict[str, dict]) -> str:
    keys = ["pr_auc", "recall@0.5%", "precision@0.5%", "recall@1%", "precision@1%"]
    lines = [
        "| Model | " + " | ".join(keys) + " |",
        "|---" * (len(keys) + 1) + "|",
    ]
    for name, summary in summaries.items():
        lines.append(f"| {name} | " + " | ".join(f"{summary[k]:.3f}" for k in keys) + " |")
    return "\n".join(lines) + "\n"


def _distance_check(features: pd.DataFrame) -> str:
    stats = features.groupby("is_fraud")["distance_km"].agg(["mean", "median"])
    lines = ["| Transactions | Mean distance (km) | Median distance (km) |", "|---|---|---|"]
    for is_fraud, row in stats.iterrows():
        label = "Fraud" if is_fraud else "Normal"
        lines.append(f"| {label} | {row['mean']:.1f} | {row['median']:.1f} |")
    return "\n".join(lines) + "\n"


def train_and_save(features: pd.DataFrame, models_dir: Path, reports_dir: Path) -> dict[str, dict]:
    models_dir = Path(models_dir)
    reports_dir = Path(reports_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Time-based split: learn from the past (train file), judge on the future (test file).
    train = features[~features["is_test"]]
    test = features[features["is_test"]]

    summaries, fitted = {}, {}
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, pipeline in make_pipelines().items():
        pipeline.fit(train[FEATURES], train["is_fraud"])
        scores = pipeline.predict_proba(test[FEATURES])[:, 1]
        summaries[name] = summarize(test["is_fraud"], scores)
        PrecisionRecallDisplay.from_predictions(test["is_fraud"], scores, name=name, ax=ax)
        fitted[name] = pipeline
    ax.set_title("Precision-recall on the test file")
    fig.savefig(reports_dir / "pr_curve.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    model = fitted["boosting"]
    # "Flagged" = in the riskiest 1% — measured on TRAINING scores, so the test file stays unseen.
    train_scores = model.predict_proba(train[FEATURES])[:, 1]
    threshold = float(np.quantile(train_scores, 1 - ALERT_BUDGET))

    joblib.dump(model, models_dir / "model.joblib", compress=3)
    # Trees can't extrapolate, so the app warns when an input is outside what training saw.
    ranges = {f: [train[f].min().item(), train[f].max().item()] for f in NUMERIC}
    (models_dir / "ranges.json").write_text(json.dumps(ranges, indent=2))
    (models_dir / "threshold.json").write_text(
        json.dumps({"budget": ALERT_BUDGET, "threshold": threshold}, indent=2)
    )
    (reports_dir / "results.md").write_text(_results_table(summaries))
    (reports_dir / "distance_check.md").write_text(_distance_check(features))
    return summaries


def main(data_dir: Path = Path("data/raw")) -> None:
    data_dir = Path(data_dir)
    try:
        raw = load_raw(data_dir / "fraudTrain.csv", data_dir / "fraudTest.csv")
    except FileNotFoundError as error:
        print(f"{error}\n\n{DATASET_HELP.format(data_dir=data_dir)}")
        sys.exit(1)

    print(f"Loaded {len(raw):,} transactions. Building features...")
    features = build_features(raw)
    print("Training both models (this can take a few minutes)...")
    summaries = train_and_save(features, Path("models"), Path("reports"))
    print(_results_table(summaries))
    print("Saved models/ and reports/.")


if __name__ == "__main__":
    main()
