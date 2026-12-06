"""Turn raw Sparkov transactions into model features.

Leakage rule: a feature may only use the card's EARLIER transactions,
never the current one or later ones. That's how the model would see data
in real life, at the moment a transaction happens.
"""

from pathlib import Path

import numpy as np
import pandas as pd

NUMERIC = ["amt", "hour", "age", "distance_km", "amt_vs_usual", "txns_last_24h"]
CATEGORICAL = ["category"]
FEATURES = NUMERIC + CATEGORICAL

TIME = "trans_date_trans_time"
EARTH_RADIUS_KM = 6371.0


def read_transactions(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    return pd.read_csv(path, parse_dates=[TIME, "dob"])


def load_raw(train_path: Path, test_path: Path) -> pd.DataFrame:
    train = read_transactions(train_path).assign(is_test=False)
    test = read_transactions(test_path).assign(is_test=True)
    return pd.concat([train, test], ignore_index=True)


def haversine_km(lat1, lon1, lat2, lon2):
    """Distance between two points on Earth, in km (inputs in degrees)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def _whole_years(born: pd.Series, on: pd.Series) -> pd.Series:
    had_birthday = (on.dt.month > born.dt.month) | (
        (on.dt.month == born.dt.month) & (on.dt.day >= born.dt.day)
    )
    return on.dt.year - born.dt.year - (~had_birthday).astype(int)


def _usual_amount_before(raw: pd.DataFrame) -> pd.Series:
    """Average amount of the card's transactions at strictly earlier times (NaN if none)."""
    # Group by (card, timestamp) so transactions at the same second share the same history.
    per_time = raw.groupby(["cc_num", TIME])["amt"].agg(["sum", "count"])
    # Running total per card, minus the current timestamp = totals of earlier timestamps only.
    earlier = per_time.groupby(level="cc_num").cumsum() - per_time
    usual = earlier["sum"] / earlier["count"]  # 0 / 0 -> NaN for a card's first timestamp
    return raw.join(usual.rename("usual"), on=["cc_num", TIME])["usual"]


def _txns_in_previous_24h(raw: pd.DataFrame) -> pd.Series:
    """How many earlier transactions the card made in the 24 hours before each one."""
    ordered = raw.sort_values(["cc_num", TIME], kind="stable")
    # closed="left": the window is [t - 24h, t), so the current time (and ties) are excluded.
    counts = ordered.groupby("cc_num").rolling("24h", on=TIME, closed="left")["amt"].count()
    # The result comes back in `ordered`'s row order (indexed by card + time), so re-label it by position.
    counts = pd.Series(counts.to_numpy(), index=ordered.index)
    return counts.reindex(raw.index).fillna(0).astype(int)


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Model features for every row of `raw`, keeping raw's index (any row order)."""
    out = pd.DataFrame(index=raw.index)
    out["amt"] = raw["amt"]
    out["hour"] = raw[TIME].dt.hour
    out["age"] = _whole_years(raw["dob"], raw[TIME])
    out["distance_km"] = haversine_km(raw["lat"], raw["long"], raw["merch_lat"], raw["merch_long"])
    out["amt_vs_usual"] = (raw["amt"] / _usual_amount_before(raw)).fillna(1.0)
    out["txns_last_24h"] = _txns_in_previous_24h(raw)
    out["category"] = raw["category"]
    out["is_fraud"] = raw["is_fraud"]
    out["is_test"] = raw["is_test"]
    return out
