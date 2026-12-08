from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from fraud.train import train_and_save

APP = str(Path(__file__).parents[1] / "app.py")


@pytest.fixture(scope="module")
def models_dir(synthetic, tmp_path_factory):
    root = tmp_path_factory.mktemp("app")
    train_and_save(synthetic, root / "models", root / "reports")
    return root / "models"


def score_for(preset: str, models_dir, monkeypatch) -> float:
    monkeypatch.setenv("FRAUD_MODELS_DIR", str(models_dir))
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.button(key=f"preset_{preset}").click().run()
    at.button(key="FormSubmitter:transaction-Score this transaction").click().run()
    assert not at.exception, at.exception
    return float(at.metric[0].value.rstrip("%")) / 100


def test_suspicious_preset_scores_higher_than_typical(models_dir, monkeypatch):
    typical = score_for("Typical purchase", models_dir, monkeypatch)
    suspicious = score_for("Suspicious purchase", models_dir, monkeypatch)
    assert suspicious > typical


def test_shows_three_reasons(models_dir, monkeypatch):
    monkeypatch.setenv("FRAUD_MODELS_DIR", str(models_dir))
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.button(key="FormSubmitter:transaction-Score this transaction").click().run()
    reasons = [m.value for m in at.markdown if m.value.startswith("- ")]
    assert len(reasons) == 3


def test_missing_model_shows_help(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAUD_MODELS_DIR", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert "python -m fraud.train" in at.error[0].value


def test_warns_about_input_beyond_training_range(models_dir, monkeypatch):
    monkeypatch.setenv("FRAUD_MODELS_DIR", str(models_dir))
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.number_input(key="txns_last_24h").set_value(10000)
    at.button(key="FormSubmitter:transaction-Score this transaction").click().run()
    assert not at.exception, at.exception
    assert "outside what the model saw" in at.warning[0].value
