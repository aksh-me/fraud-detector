import pytest

from fraud.features import FEATURES
from fraud.predict import PRESETS, _describe, load_ranges, predict_one, range_warnings, row_from_inputs


def test_predict_one_shape(trained):
    model, threshold = trained
    out = predict_one(model, threshold, PRESETS["Typical purchase"])
    assert 0 <= out["score"] <= 1
    assert isinstance(out["flagged"], bool)
    assert len(out["reasons"]) == 3


def test_top_reason_is_spending_speed(trained):
    model, threshold = trained
    out = predict_one(model, threshold, {**PRESETS["Suspicious purchase"], "txns_last_24h": 8})
    assert "last 24 hours" in out["reasons"][0]


@pytest.mark.parametrize(
    "bad", [{"usual_amount": 0}, {"amount": -5}, {"age": 5}, {"txns_last_24h": -1}, {"distance_km": -1}]
)
def test_bad_inputs_raise_value_error(bad):
    with pytest.raises(ValueError):
        row_from_inputs({**PRESETS["Typical purchase"], **bad})


def test_amt_vs_usual_computed():
    row = row_from_inputs({**PRESETS["Typical purchase"], "amount": 80, "usual_amount": 10})
    assert row.loc[0, "amt_vs_usual"] == 8.0


@pytest.mark.parametrize("feature", FEATURES)
def test_every_feature_can_be_described(feature):
    row = row_from_inputs(PRESETS["Suspicious purchase"]).iloc[0]
    assert isinstance(_describe(feature, row), str)


def test_every_reason_says_which_way_it_pushes(trained):
    model, threshold = trained
    for preset in PRESETS.values():
        for reason in predict_one(model, threshold, preset)["reasons"]:
            assert reason.endswith("(raises risk)") or reason.endswith("(lowers risk)"), reason


def test_low_risk_purchase_explains_what_lowered_it(trained):
    # Synthetic rule: fraud = 6+ recent purchases, so 1 recent purchase is the strongest "safe" signal.
    model, threshold = trained
    top = predict_one(model, threshold, PRESETS["Typical purchase"])["reasons"][0]
    assert top == "1 purchase on this card in the last 24 hours (lowers risk)"


RANGES = {"amt": [1.0, 1000.0], "txns_last_24h": [0, 35]}


def test_warns_when_input_is_beyond_training_range():
    row = row_from_inputs({**PRESETS["Typical purchase"], "txns_last_24h": 10000})
    warnings = range_warnings(row, RANGES)
    assert len(warnings) == 1
    assert "Purchases on this card in the last 24 hours" in warnings[0]
    assert "0 to 35" in warnings[0]


def test_no_warning_inside_training_range():
    assert range_warnings(row_from_inputs(PRESETS["Typical purchase"]), RANGES) == []


def test_predict_one_reports_warnings(trained, tmp_path):
    (tmp_path / "ranges.json").write_text('{"txns_last_24h": [0, 35]}')
    model, threshold = trained
    inputs = {**PRESETS["Typical purchase"], "txns_last_24h": 10000}
    assert len(predict_one(model, threshold, inputs, load_ranges(tmp_path))["warnings"]) == 1
    assert predict_one(model, threshold, inputs)["warnings"] == []  # no ranges known, no warnings
