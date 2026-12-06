import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def synthetic():
    """600 made-up feature rows where fraud = 6+ purchases in the last 24 hours."""
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({
        "amt": rng.uniform(1, 500, n),
        "hour": rng.integers(0, 24, n),
        "age": rng.integers(18, 90, n),
        "distance_km": rng.uniform(0, 150, n),
        "amt_vs_usual": rng.uniform(0.2, 5, n),
        "txns_last_24h": rng.integers(0, 9, n),
        "category": rng.choice(["grocery_pos", "shopping_net", "gas_transport"], n),
    })
    df["is_fraud"] = (df["txns_last_24h"] >= 6).astype(int)
    df["is_test"] = np.arange(n) >= 400
    return df


@pytest.fixture(scope="session")
def trained(synthetic, tmp_path_factory):
    """(model, threshold) trained once on the synthetic rows, loaded the way the app loads it."""
    from fraud.predict import load_model
    from fraud.train import train_and_save

    root = tmp_path_factory.mktemp("trained")
    train_and_save(synthetic, root / "models", root / "reports")
    return load_model(root / "models")
