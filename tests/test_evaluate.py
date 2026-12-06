from fraud.evaluate import at_budget, summarize

# 10 transactions, 2 fraud. The single highest score (.95) is NOT fraud.
Y = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
S = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.95, 0.9, 0.05]


def test_at_budget_top_one():
    assert at_budget(Y, S, 0.10) == (0.0, 0.0)


def test_at_budget_top_two():
    assert at_budget(Y, S, 0.20) == (0.5, 0.5)


def test_at_budget_rounds_up_to_at_least_one_alert():
    assert at_budget(Y, S, 0.01) == (0.0, 0.0)


def test_summarize_keys():
    assert set(summarize(Y, S)) == {
        "pr_auc", "recall@0.5%", "precision@0.5%", "recall@1%", "precision@1%",
    }
