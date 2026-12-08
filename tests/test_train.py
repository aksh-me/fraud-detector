import json

import joblib
import pytest

from fraud.features import FEATURES, NUMERIC
from fraud.train import main, train_and_save

ARTIFACTS = [
    "models/model.joblib",
    "models/threshold.json",
    "reports/results.md",
    "reports/pr_curve.png",
    "reports/distance_check.md",
]


def test_train_and_save_writes_artifacts(synthetic, tmp_path):
    out = train_and_save(synthetic, tmp_path / "models", tmp_path / "reports")
    for f in ARTIFACTS:
        assert (tmp_path / f).exists(), f
    assert set(out) == {"logistic", "boosting"}
    assert out["boosting"]["pr_auc"] > 0.8  # the made-up signal is easy to learn


def test_unknown_category_still_scores(synthetic, tmp_path):
    train_and_save(synthetic, tmp_path / "models", tmp_path / "reports")
    model = joblib.load(tmp_path / "models" / "model.joblib")
    row = synthetic[FEATURES].iloc[[0]].assign(category="never_seen")
    assert 0.0 <= model.predict_proba(row)[0, 1] <= 1.0


def test_main_missing_data_exits_with_help(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        main(tmp_path)
    assert e.value.code == 1
    assert "fraudTrain.csv" in capsys.readouterr().out


def test_saves_training_ranges_of_number_features(synthetic, tmp_path):
    train_and_save(synthetic, tmp_path / "models", tmp_path / "reports")
    ranges = json.loads((tmp_path / "models" / "ranges.json").read_text())
    train = synthetic[~synthetic["is_test"]]
    assert set(ranges) == set(NUMERIC)
    assert ranges["amt"] == [train["amt"].min(), train["amt"].max()]  # training rows only
