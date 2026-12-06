from pathlib import Path

import pandas as pd
import pytest

from fraud.features import FEATURES, build_features, read_transactions

SAMPLE = Path(__file__).parent / "data" / "sample_transactions.csv"


@pytest.fixture
def raw():
    return read_transactions(SAMPLE).assign(is_test=False)


@pytest.fixture
def features(raw):
    return build_features(raw)


def test_output_columns(features):
    assert list(features.columns) == FEATURES + ["is_fraud", "is_test"]


def test_hour_and_age(features):
    assert features.loc[0, "hour"] == 0 and features.loc[3, "hour"] == 3
    assert features.loc[0, "age"] == 28  # 1990-06-15 -> 2019-01-01, whole years


def test_distance_one_degree_longitude_at_equator(features):
    assert abs(features.loc[0, "distance_km"] - 111.19) < 0.1
    assert features.loc[1, "distance_km"] == 0


def test_amt_vs_usual_uses_only_earlier_rows(features):
    assert features.loc[0, "amt_vs_usual"] == 1.0  # first transaction of the card
    assert features.loc[1, "amt_vs_usual"] == 3.0  # 30 / mean(10)
    assert features.loc[2, "amt_vs_usual"] == 10.0  # 200 / mean(10, 30)


def test_txns_last_24h_counts_earlier_rows_in_window(features):
    # row 2: row 0 is 24.5h back (out of window), row 1 is 23.5h back (in)
    assert list(features.loc[0:2, "txns_last_24h"]) == [0, 1, 1]


def test_same_timestamp_rows_do_not_see_each_other(features):
    assert list(features.loc[3:4, "txns_last_24h"]) == [0, 0]
    assert list(features.loc[3:4, "amt_vs_usual"]) == [1.0, 1.0]


def test_shuffled_input_gives_same_features(raw):
    expected = build_features(raw)
    got = build_features(raw.sample(frac=1, random_state=0)).loc[raw.index]
    pd.testing.assert_frame_equal(got, expected)


def test_changing_a_later_row_does_not_change_earlier_features(raw):
    changed = raw.copy()
    changed.loc[2, "amt"] = 99999
    assert build_features(changed).loc[0:1].equals(build_features(raw).loc[0:1])


def test_history_continues_from_train_into_test(raw):
    raw = raw.copy()
    raw.loc[2, "is_test"] = True
    assert build_features(raw).loc[2, "amt_vs_usual"] == 10.0


def test_missing_file_names_the_path(tmp_path):
    missing = tmp_path / "fraudTrain.csv"
    with pytest.raises(FileNotFoundError, match="fraudTrain.csv"):
        read_transactions(missing)
