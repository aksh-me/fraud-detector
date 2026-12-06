"""Measure a fraud model the way a fraud team would.

Accuracy is useless here: with 0.5% fraud, "never fraud" is 99.5% accurate.
A team can only review so many alerts, so we ask: if investigators look at
the riskiest X% of transactions, how much fraud do they catch (recall), and
how many of their alerts are real fraud (precision)?
"""

import math

import numpy as np
from sklearn.metrics import average_precision_score

BUDGETS = {"0.5%": 0.005, "1%": 0.01}


def at_budget(y_true, scores, budget: float) -> tuple[float, float]:
    """(recall, precision) when alerting on the top `budget` share of transactions."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    # round() first so float noise like 1.0000000002 doesn't become 2 alerts; always at least 1 alert.
    n_alerts = max(1, math.ceil(round(budget * len(scores), 9)))
    top = np.argsort(-scores, kind="stable")[:n_alerts]
    caught = y_true[top].sum()
    return float(caught / y_true.sum()), float(caught / n_alerts)


def summarize(y_true, scores) -> dict[str, float]:
    result = {"pr_auc": float(average_precision_score(y_true, scores))}
    for name, budget in BUDGETS.items():
        recall, precision = at_budget(y_true, scores, budget)
        result[f"recall@{name}"] = recall
        result[f"precision@{name}"] = precision
    return result
