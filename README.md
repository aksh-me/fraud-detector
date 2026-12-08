# 🔎 Fraud Detector

![tests](https://github.com/aksh-me/fraud-detector/actions/workflows/tests.yml/badge.svg)

A credit-card fraud model that **explains itself**. Type in a transaction and get a risk score plus the top reasons behind it, in plain words ("amount of $900.00", "made at 3 a.m.").

**Live demo:** https://fraud-detection-proj.streamlit.app

> Built on **synthetic** data (the Sparkov generator, US-based). No real people or cards are involved.

## Why I built it

Banks can't investigate every transaction. A fraud team reviews a small slice of the riskiest ones, and an investigator needs to know **why** something was flagged. This project models that: rank transactions by risk, measure how much fraud a limited review budget catches, and explain every score.

## Results

Trained on 1.3M transactions (2019 – mid-2020) and tested on the **next** 556k (mid-2020 onwards). That's a time-based split: learn from the past, judge on the future, like a real deployment.

| Model | Fraud caught reviewing the riskiest 0.5% | …the riskiest 1% | Alerts that are real fraud (1%) | PR-AUC |
|---|---|---|---|---|
| Logistic regression (baseline) | 26% | 44% | 17% | 0.12 |
| **Gradient boosting** (used in the app) | **85%** | **93%** | **36%** | **0.87** |

![Precision-recall curve](reports/pr_curve.png)

**Reading it:** if investigators review only the riskiest 1% of transactions, the boosting model hands them 93% of all fraud. Fraud is only 0.39% of the test transactions, so 1% of transactions is about 2.6× the number of fraud cases. That's why at most ~39% of alerts could ever be fraud at this budget. 36% is close to that ceiling.

### Why not accuracy?

Fraud is about 0.5% of transactions. A "model" that says *never fraud* is **99.5% accurate** and catches nothing. So I measure what a fraud team cares about:

- **Recall at a fixed alert budget:** of all fraud, how much lands in the top X% the team can actually review.
- **Precision at that budget:** how much of the team's time goes to real fraud.
- **PR-AUC:** a single summary of the precision/recall trade-off across every possible threshold.

## Features

Every feature is built from the raw columns, and **only from the past**:

| Feature | Meaning |
|---|---|
| `amt` | Purchase amount |
| `category` | Merchant category (e.g. `shopping_net`, `grocery_pos`) |
| `hour` | Hour of day |
| `age` | Customer age at the time of purchase |
| `distance_km` | Distance from the customer's home to the merchant |
| `amt_vs_usual` | Amount ÷ this card's average **earlier** purchase |
| `txns_last_24h` | Purchases on this card in the **previous** 24 hours |

### Avoiding leakage

"Leakage" is when a model secretly sees information it wouldn't have at prediction time. That makes it look great in testing and then fail in real use. For example, computing a customer's average spend over *all* their purchases would let a fraud transaction's own (huge) amount leak into "what's usual".

So `amt_vs_usual` and `txns_last_24h` only use the card's **earlier** transactions. Purchases at the same second can't see each other. The test-period history continues from the training period, so customers aren't treated as new. Each of these rules has its own test in [`tests/test_features.py`](tests/test_features.py).

## What the data taught me

I wrote down my assumptions before training, then checked them:

| I expected… | The data said… |
|---|---|
| Fraud happens far from home | **No.** Average distance is 76 km for both fraud and normal purchases ([check](reports/distance_check.md)). The generator places merchants at random around each home, so distance carries no signal here. I kept the feature and report it honestly. |
| Fraudsters make many purchases quickly | **Only weakly.** Median purchases in the previous 24h: 4 for fraud, 3 for normal. |
| Fraud amounts are unusual for the customer | **Strongly yes.** Median amount is 5.2× the card's usual for fraud vs 0.7× for normal. |
| Fraud happens at night | **Strongly yes.** 85% of fraud happens between 10 p.m. and 4 a.m., vs 23% of normal purchases. |

**A surprise the explanations revealed: age.** In the "Suspicious purchase" example, the customer's age (42) is the second-strongest reason. That looked odd, so I checked. For online purchases of $800–1,000 made between midnight and 4 a.m., 94% were fraud for customers aged 50 or under, and none were for customers over 50. The model learned that split: the same purchase scores 99.8% at age 42 but 32% at age 55. Three caveats:

- It's a quirk of how the synthetic data was generated, not how real fraud works.
- The over-50 side rests on only 43 purchases.
- A real bank would have to justify scoring people partly by their age.

This is exactly why the model explains its scores: the explanations surfaced a pattern I would otherwise have missed.

## How it works

```
data/raw/*.csv ──► features.py ──► train.py ──► models/model.joblib ──► app.py (Streamlit)
                  (past-only        (both models,                        predict.py:
                   features)         metrics, chart)                     score + SHAP reasons
```

- **`src/fraud/features.py`** turns raw rows into the features above.
- **`src/fraud/evaluate.py`** has the alert-budget metrics.
- **`src/fraud/train.py`** trains both models in scikit-learn `Pipeline`s, so the app runs the exact same preprocessing. It also writes the results and chart. "Flagged" means the score is in the riskiest 1%, using a threshold set on **training** scores only.
- **`src/fraud/predict.py`** scores one transaction. **SHAP** measures how much each feature pushed that score up or down, and the strongest ones become the plain-language reasons. If an input is outside the range the model saw in training (say, 10,000 purchases in a day when training never went past 35), the app warns that the score may not be reliable: tree models can't extrapolate, they treat 10,000 exactly like 35.
- **`app.py`** is the Streamlit page.

## Run it locally

```bash
git clone https://github.com/aksh-me/fraud-detector.git
cd fraud-detector
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py            # uses the trained model in models/
python -m pytest                # 44 tests, no dataset needed
```

To retrain, download the [Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) (by kartik2112) from Kaggle and put `fraudTrain.csv` and `fraudTest.csv` in `data/raw/`. Then run `python -m fraud.train`, which takes about 30 seconds.

## Tech stack

Python 3.11 · pandas · scikit-learn · SHAP · Streamlit · pytest · GitHub Actions

## What I learned

- **Explanations expose what a model really learned.** In the suspicious example, the customer's age was the second-strongest reason, which looked odd. Digging in, I found the synthetic data had a pattern: big online purchases at night were almost always fraud for customers under 50 and never for those over 50. A real bank would also have to be careful about scoring people by age.
- **A model can't judge what it has never seen.** I typed 10,000 purchases in 24 hours into my own app and got 0% risk. Training never went past 35, and tree models treat anything bigger as if it were 35. I added a warning for inputs outside the training range.
- **Synthetic data teaches unrealistic lessons.** A $1,500 purchase scored lower than a $1,000 one, because the data generator never created a fraud above $1,376, so the model learned that big purchases are safe. The data limits a model more than the algorithm does.
- **"Works on my laptop" isn't "works in production."** After one update, the live app crashed with an ImportError while every test passed locally. The server was still running the old code in memory, and restarting it fixed the problem.
- **AI speeds me up, but I own the result.** I built this with an AI assistant, then tested it like a skeptic: I questioned outputs that looked wrong and had them investigated and fixed.

## Built with AI assistance

I built this with Claude as a coding assistant. I chose the problem, the dataset, the approach (an interpretable baseline vs. gradient boosting, explained with SHAP) and the "spending speed" feature. Each step was built test-first and merged through its own pull request with automated checks.
