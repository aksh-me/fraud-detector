# Fraud Detector — Design

Date: 2026-12-06 · Status: approved 2026-12-06

## Intent and the why

A portfolio project for Aksh (MSc CS, Memorial University), aimed at a software/ML internship in St. John's, NL — especially **Nasdaq Verafin**, whose products help banks find financial crime. It must show that they can take raw transaction data to a working, explainable fraud model and a live demo.

The deeper goal is **understanding**: Aksh is newer to ML and Python and must be able to explain every decision in an interview. So clarity beats cleverness everywhere, and each choice has a written "why".

Success looks like:
- A public GitHub repo `aksh-me/fraud-detector` with a strong README, green CI, and a live Streamlit demo link.
- In the demo, someone types a transaction and gets a risk score plus plain-language reasons ("5 purchases in the last 24 hours", "3 a.m.", "8× usual amount").
- Aksh can answer: why not accuracy? why these features? why this model? what is leakage and how did you avoid it?

## Goals

1. Train and compare two models on the Sparkov synthetic credit-card dataset.
2. Evaluate the way a fraud team would (fixed alert budget), not by accuracy.
3. Explain each prediction with SHAP, shown in plain words in the app.
4. Streamlit app: transaction form → score + top reasons.
5. Tests that run in GitHub Actions without the real dataset.
6. README that tells the story: problem, data, metric choice, results, what I learned, how AI was used.

## Non-goals

- Real bank data, real-time streaming, a database, user accounts, an API service.
- Hyperparameter search beyond a few hand-tried settings.
- Deep learning, XGBoost/LightGBM (deliberately out — sklearn only, plus SHAP).
- Anti-money-laundering network analysis.

## Anti-goals (failure even if it "works")

- Reporting accuracy as the headline number (99.5% by predicting "never fraud").
- **Leakage**: any feature that uses information from the future (e.g. a customer's average spend computed over all their transactions, including later ones).
- Code Aksh can't explain: no clever one-liners, no unexplained library magic.
- Committing the raw dataset (≈ 500 MB, over GitHub's 100 MB file limit) or any personal data.

## Constraints

- Python 3.11 (installed), Windows dev machine, Git + GitHub CLI set up.
- Libraries: pandas, numpy, scikit-learn, shap, streamlit, joblib, pytest. Nothing else without a reason.
- Data: Kaggle "Credit Card Transactions Fraud Detection Dataset" (kartik2112), generated with Sparkov. Files `fraudTrain.csv` (~1.30M rows) and `fraudTest.csv` (~0.56M rows), ~0.5% fraud. Aksh downloads it manually (Kaggle login + terms) into `data/raw/`, which is git-ignored.
- Data is synthetic and US-based; the README says so plainly.
- Commits show only `aksh-me` (no AI co-author trailers). AI use is disclosed in the README instead.
- Work happens on branches with PRs into `main`, as practice.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **1 (chosen)** | Logistic regression baseline vs. sklearn `HistGradientBoostingClassifier`, SHAP for reasons | One extra library (shap); best interview story — readable model vs. stronger model, then explaining the stronger one |
| 2 | XGBoost/LightGBM + SHAP | Industry-common but more setup and harder to explain line by line |
| 3 | Hand-written rules + model score | Mirrors real AML systems but doubles the code and teaches less ML |

Aksh picked **1**.

Data choice (decided earlier): Sparkov synthetic data with readable columns, chosen over the Kaggle ULB dataset whose features are anonymised PCA components (`V1`–`V28`) and can't be typed into a form or explained in words.

## The how (decided)

### Split
Use the dataset's own split: train on `fraudTrain.csv` (earlier dates), test on `fraudTest.csv` (later dates). This is a **time-based split**, like real deployment: train on the past, judge on the future. No random shuffling across the two files.

### Features (built from raw columns)
| Feature | From | Why |
|---|---|---|
| `amt` | amount | Fraud skews to unusual amounts |
| `category` | merchant category (one-hot / native categorical) | Some categories carry more fraud |
| `hour` | transaction time | Night-time fraud |
| `age` | date of birth vs. transaction date | Risk differs by age |
| `distance_km` | customer home lat/long vs. merchant lat/long (haversine) | Far-from-home spending |
| `amt_vs_usual` | amount ÷ customer's average amount **over prior transactions only** | "8× usual" — the leakage-safe version |
| `txns_last_24h` | number of **earlier** transactions on the same card in the 24 hours before this one (the current one not counted) | Spending speed: fraudsters use a stolen card many times quickly. Added on Aksh's choice. |

Customer history for `amt_vs_usual` is computed per card in time order using only earlier transactions (expanding mean, shifted by one). The first transaction of a card has no history; use a neutral value of 1.0. For the test file, history continues from the training file so customers aren't treated as brand new. The same rule (earlier rows only, continuing across files) applies to `txns_last_24h`.

**Distance check:** the Sparkov generator may place merchants at a random offset from home for all transactions, making `distance_km` weak. Keep the feature either way; once the data is loaded, compare it for fraud vs. normal rows and report the finding honestly in the README ("I expected far-from-home to matter; here's what the data said").

Names, street, card number, transaction id, job and city population are **not** model features. (City population was dropped so the app form stays simple: a demo visitor can't be expected to know it. Builder's call.)

### Models
- **Baseline:** logistic regression (scaled numeric features, one-hot category, `class_weight="balanced"`). Coefficients are readable directly.
- **Main:** `HistGradientBoostingClassifier` (handles the rare class with `class_weight="balanced"`).
- Both live in sklearn `Pipeline`s so the exact same preprocessing runs in training and in the app.

### Evaluation (the metric story)
Accuracy is useless at 0.5% fraud. Report, on the test file:
- **Recall at a fixed alert budget**: of all fraud, how much is caught if investigators can review only the top 0.5% / 1% riskiest transactions. This is the headline number.
- **Precision at that budget**: how many alerts are real fraud (investigator time).
- **PR-AUC** (average precision) as the single overall number.
- A precision-recall curve image for the README.
Both models are compared in one results table.

### Explanations
SHAP values for the gradient-boosting model. The app shows the top 3 contributing features, translated to plain phrases (e.g. `txns_last_24h` high → "5 purchases on this card in the last 24 hours").

### App (Streamlit)
One page:
- Form: amount, category, date/time, customer age, **distance from home in km** (typed directly, so no map lookup or city table is needed), customer's usual purchase amount, **purchases on this card in the last 24 hours**. (Distance field: builder's call.)
- Two preset buttons: "Typical purchase" and "Suspicious purchase", to fill the form for demo visitors.
- Output: risk score (0–100%), whether it would be flagged at the 1% alert budget, top 3 reasons.
- Loads a saved model file (`joblib`); never needs the raw dataset.

### Repo layout
```
fraud-detector/
  data/raw/            (git-ignored; Kaggle CSVs go here)
  src/fraud/           features.py, train.py, evaluate.py, explain.py
  app.py               Streamlit app
  models/              saved model (committed if under ~20 MB)
  reports/             results table + PR curve image
  tests/               pytest, using a small hand-made sample CSV
  .github/workflows/   CI: install + pytest
  README.md
```

### Tests (run in CI without the real data)
- Feature building on a tiny hand-made CSV: hour, age, distance, and especially that `amt_vs_usual` and `txns_last_24h` never use future rows (or the current row).
- Metric helper: recall-at-budget on a known toy example.
- App-facing predict function returns a score in [0, 1] and 3 reasons for a sample input.

### Deployment
Streamlit Community Cloud (free), from the public repo, using the committed model file.

## Left to the builder

- Exact SHAP explainer type and plain-phrase wording.
- Model settings (a few sensible hand-tried values; document what was tried).
- Plot styling, Streamlit layout details, README wording drafts (Aksh writes the "What I learned" section personally).
- Order of PRs, as long as each is small and reviewable.
