# Fraud Detector Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An explainable credit-card fraud model (logistic regression vs. gradient boosting, SHAP reasons) with a Streamlit demo, tests, and CI, in the public repo `aksh-me/fraud-detector`.

**Architecture:** A small `fraud` Python package: `features.py` turns raw Sparkov rows into leakage-safe features, `evaluate.py` holds the alert-budget metrics, `train.py` fits both sklearn pipelines and writes the model + reports, `predict.py` scores one form input and explains it with SHAP. `app.py` is a thin Streamlit page over `predict.py`. Tests use a tiny hand-made CSV and generated data, never the real dataset.

**Tech Stack:** Python 3.11, pandas, numpy, scikit-learn, shap, streamlit, joblib, matplotlib (PR-curve image only), pytest, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-06-fraud-detector-design.md`

(Layout note: the spec's `explain.py` is named `predict.py` here because it also holds the form-to-row conversion and scoring the app needs. Matplotlib is added for the PR-curve image the spec asks for.)

## Global Constraints

- Python 3.11. Windows dev machine: run tools as `python -m pytest`, `python -m fraud.train`, venv at `.venv` (`.venv\Scripts\activate`).
- Libraries: pandas, numpy, scikit-learn, shap, streamlit, joblib, pytest, plus matplotlib for the PR-curve image. Nothing else.
- `data/raw/` is git-ignored. Never commit `fraudTrain.csv` / `fraudTest.csv` or anything containing names, streets or card numbers.
- No feature may use the current row or any later row of the same card (`amt_vs_usual`, `txns_last_24h`). First transaction of a card: `amt_vs_usual = 1.0`, `txns_last_24h = 0`.
- Model features, exactly: `NUMERIC = ["amt", "hour", "age", "distance_km", "amt_vs_usual", "txns_last_24h"]`, `CATEGORICAL = ["category"]`, `FEATURES = NUMERIC + CATEGORICAL`. Target column `is_fraud`.
- Train on `fraudTrain.csv`, test on `fraudTest.csv`. Never shuffle across them.
- Alert budgets: 0.5% and 1%. The app's "flagged" threshold is the 1% budget, taken from **training** scores.
- Every task is done on its own branch and merged via a PR (`gh pr create --fill`, `gh pr merge --squash --delete-branch`). Commits show only `aksh-me`: no `Co-Authored-By` trailers, no "Generated with" lines.
- Code must be readable by a newer Python developer: no clever one-liners; one short "why" comment where a line isn't obvious.

## Review Focus

1. **Two transactions on the same card with the same timestamp**: neither counts the other in `txns_last_24h`, and the second's `amt_vs_usual` uses only rows before both. Test in Task 2.
2. **Raw CSV rows not in time order**: features still use only earlier rows. Test in Task 2 (shuffled fixture gives identical features).
3. **Form input "usual purchase amount" of 0 or negative amount**: a clear `ValueError`, shown as a message in the app, never a divide-by-zero or a nonsense score. Test in Task 5.
4. **A category the model never saw**: scoring still works (`OneHotEncoder(handle_unknown="ignore")`). Test in Task 4.
5. **Dataset files missing when training**: `train.py` exits with a message naming `data/raw/fraudTrain.csv` and the Kaggle page, not a pandas traceback. Test in Task 4.

---

### Task 1: Repo, environment and CI

**Files:**
- Create: `.gitignore`, `requirements.txt`, `pyproject.toml`, `src/fraud/__init__.py`, `tests/test_smoke.py`, `.github/workflows/tests.yml`
- Already present: `docs/superpowers/specs/…`, `docs/superpowers/plans/…`

**Interfaces:**
- Produces: importable package `fraud` (src layout); `pytest` configured with `pythonpath = ["src"]`.

- [ ] **Step 1: Init and first commit of the docs**

```powershell
cd "D:\LinkedIN Projects\fraud-detector"
git init
git add docs
git commit -m "docs: add design and implementation plan"
gh repo create fraud-detector --public --source=. --push --description "Explainable credit-card fraud detection: sklearn models, SHAP reasons, Streamlit demo"
git switch -c chore/setup
```

- [ ] **Step 2: Write files**

`.gitignore`: `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `data/raw/`, `.env`.
`requirements.txt`: `pandas`, `numpy`, `scikit-learn`, `shap`, `streamlit`, `joblib`, `matplotlib`, `pytest` (pin major versions that install on 3.11 at build time).
`pyproject.toml`: only `[tool.pytest.ini_options]` with `pythonpath = ["src"]` and `testpaths = ["tests"]`.
`tests/test_smoke.py`: `def test_package_imports(): import fraud`.
`.github/workflows/tests.yml`: on push + pull_request; ubuntu-latest; `actions/checkout@v4`; `actions/setup-python@v5` with `"3.11"` and `cache: pip`; `pip install -r requirements.txt`; `python -m pytest -q`.

- [ ] **Step 3: Create venv, install, run**

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
```
Expected: `1 passed`.

- [ ] **Step 4: Commit, PR, merge; CI green**

```powershell
git add .
git commit -m "chore: project setup, dependencies and CI"
git push -u origin chore/setup
gh pr create --fill
gh pr checks --watch
gh pr merge --squash --delete-branch
```
Expected: the `tests` check passes before merging.

---

### Task 2: Leakage-safe features

**Files:**
- Create: `src/fraud/features.py`, `tests/data/sample_transactions.csv`, `tests/test_features.py`

**Interfaces:**
- Produces:
  - `NUMERIC: list[str]`, `CATEGORICAL: list[str]`, `FEATURES: list[str]` (values in Global Constraints)
  - `read_transactions(path: Path) -> pd.DataFrame` — reads one CSV, parses `trans_date_trans_time` and `dob` to datetimes; raises `FileNotFoundError` naming the path if missing.
  - `load_raw(train_path: Path, test_path: Path) -> pd.DataFrame` — `read_transactions` on both, adds bool column `is_test` (False for train rows), concatenates with a fresh 0..n-1 index.
  - `haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray` (arrays or floats, degrees in, km out, Earth radius 6371.0)
  - `build_features(raw: pd.DataFrame) -> pd.DataFrame` — returns columns `FEATURES + ["is_fraud", "is_test"]` with **the same index as `raw`** (any input order).

**Fixture** `tests/data/sample_transactions.csv` — Sparkov columns used: `trans_date_trans_time, cc_num, category, amt, lat, long, merch_lat, merch_long, dob, is_fraud` (others may be omitted). Rows (card A = 111, card B = 222):

| # | time | cc_num | category | amt | lat,long | merch_lat,merch_long | dob | is_fraud |
|---|---|---|---|---|---|---|---|---|
| 0 | 2019-01-01 00:00:00 | 111 | grocery_pos | 10 | 0,0 | 0,1 | 1990-06-15 | 0 |
| 1 | 2019-01-01 01:00:00 | 111 | gas_transport | 30 | 0,0 | 0,0 | 1990-06-15 | 0 |
| 2 | 2019-01-02 00:30:00 | 111 | shopping_net | 200 | 0,0 | 0,0 | 1990-06-15 | 1 |
| 3 | 2019-01-01 03:00:00 | 222 | misc_net | 50 | 10,10 | 10,10 | 1980-01-01 | 0 |
| 4 | 2019-01-01 03:00:00 | 222 | misc_net | 70 | 10,10 | 10,10 | 1980-01-01 | 0 |

- [ ] **Step 1: Write failing tests** — fixtures: `raw = read_transactions(tests/data/sample_transactions.csv).assign(is_test=False)`, `features = build_features(raw)`.

```python
def test_hour_and_age(features):
    assert features.loc[0, "hour"] == 0 and features.loc[3, "hour"] == 3
    assert features.loc[0, "age"] == 28   # 1990-06-15 -> 2019-01-01, floor of years

def test_distance_one_degree_longitude_at_equator(features):
    assert abs(features.loc[0, "distance_km"] - 111.19) < 0.1
    assert features.loc[1, "distance_km"] == 0

def test_amt_vs_usual_uses_only_earlier_rows(features):
    assert features.loc[0, "amt_vs_usual"] == 1.0          # first txn of card
    assert features.loc[1, "amt_vs_usual"] == 3.0          # 30 / mean(10)
    assert features.loc[2, "amt_vs_usual"] == 10.0         # 200 / mean(10, 30)

def test_txns_last_24h_counts_earlier_rows_in_window(features):
    assert list(features.loc[0:2, "txns_last_24h"]) == [0, 1, 1]   # row 2: row 0 is 24.5h back (out), row 1 is 23.5h back (in)

def test_same_timestamp_rows_do_not_see_each_other(features):
    assert list(features.loc[3:4, "txns_last_24h"]) == [0, 0]
    assert list(features.loc[3:4, "amt_vs_usual"]) == [1.0, 1.0]

def test_shuffled_input_gives_same_features(raw):
    shuffled = raw.sample(frac=1, random_state=0)
    expected = build_features(raw)
    got = build_features(shuffled).loc[raw.index]
    pd.testing.assert_frame_equal(got, expected)

def test_changing_a_later_row_does_not_change_earlier_features(raw):
    changed = raw.copy(); changed.loc[2, "amt"] = 99999
    assert build_features(changed).loc[0:1].equals(build_features(raw).loc[0:1])

def test_history_continues_from_train_into_test(raw):
    raw = raw.copy(); raw.loc[2, "is_test"] = True
    assert build_features(raw).loc[2, "amt_vs_usual"] == 10.0
```

- [ ] **Step 2: Run — expect FAIL** (`ModuleNotFoundError` / `ImportError`)

Run: `python -m pytest tests/test_features.py -v`

- [ ] **Step 3: Implement `features.py`**

Approach: sort a copy by `["cc_num", "trans_date_trans_time"]` (stable), compute per card, then `reindex` back to the input order.
- `amt_vs_usual`: per card, `expanding().mean().shift(1)` of `amt` → divide; fill first row with 1.0. For tied timestamps (Review Focus 1), compute the prior mean **per timestamp group** so rows at the same time share the history from strictly earlier times.
- `txns_last_24h`: per card, time-based `rolling("24h", closed="left")` count on the timestamp — `closed="left"` excludes the current time (and ties). Fill NaN with 0, cast to int.
- `age`: whole years between `dob` and the transaction date.
- Missing file: `read_transactions` raises `FileNotFoundError` naming the path (Task 4 turns this into a friendly message).

- [ ] **Step 4: Run — expect PASS**

Run: `python -m pytest -q` → all pass.

- [ ] **Step 5: Branch, commit, PR, merge**

`git switch -c feat/features` (before Step 1) … `git commit -m "feat: leakage-safe transaction features"`, push, `gh pr create --fill`, CI green, squash-merge.

---

### Task 3: Alert-budget metrics

**Files:**
- Create: `src/fraud/evaluate.py`, `tests/test_evaluate.py`

**Interfaces:**
- Produces:
  - `at_budget(y_true, scores, budget: float) -> tuple[float, float]` — returns `(recall, precision)` when alerting on the top `ceil(budget * n)` scores.
  - `summarize(y_true, scores) -> dict[str, float]` with keys exactly `pr_auc`, `recall@0.5%`, `precision@0.5%`, `recall@1%`, `precision@1%`.

- [ ] **Step 1: Failing tests**

```python
y = [0,0,0,0,0,0,0,0,1,1]; s = [.1,.2,.3,.4,.5,.6,.7,.95,.9,.05]
def test_at_budget_top_one():   assert at_budget(y, s, 0.10) == (0.0, 0.0)   # top 1 is the .95 non-fraud
def test_at_budget_top_two():   assert at_budget(y, s, 0.20) == (0.5, 0.5)
def test_at_budget_rounds_up(): assert at_budget(y, s, 0.01) == (0.0, 0.0)   # ceil -> 1 alert, never 0
def test_summarize_keys():      assert set(summarize(y, s)) == {"pr_auc","recall@0.5%","precision@0.5%","recall@1%","precision@1%"}
```

- [ ] **Step 2: Run — expect FAIL**: `python -m pytest tests/test_evaluate.py -v`
- [ ] **Step 3: Implement** with numpy (`argsort` descending) and `sklearn.metrics.average_precision_score` for `pr_auc`.
- [ ] **Step 4: Run — expect PASS**: `python -m pytest -q`
- [ ] **Step 5: Branch `feat/metrics`, commit `"feat: alert-budget recall and precision metrics"`, PR, merge.**

---

### Task 4: Training script

**Files:**
- Create: `src/fraud/train.py`, `tests/test_train.py`

**Interfaces:**
- Consumes: `load_raw`, `build_features`, `NUMERIC`, `CATEGORICAL`, `FEATURES` (Task 2); `summarize` (Task 3).
- Produces:
  - `make_pipelines() -> dict[str, Pipeline]` with keys `"logistic"` and `"boosting"`; each is `Pipeline([("prep", ColumnTransformer), ("model", clf)])`; the ColumnTransformer's parts are named `"num"` and `"cat"`. Prep: `StandardScaler` on `NUMERIC` (logistic only; passthrough for boosting), `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` on `CATEGORICAL`. Classifiers: `LogisticRegression(class_weight="balanced", max_iter=1000)`, `HistGradientBoostingClassifier(class_weight="balanced", random_state=0)`.
  - `train_and_save(features: pd.DataFrame, models_dir: Path, reports_dir: Path) -> dict[str, dict]` — fits both on `is_test == False`, scores `is_test == True`, writes:
    - `models/model.joblib` (the boosting pipeline)
    - `models/threshold.json` → `{"budget": 0.01, "threshold": <99th percentile of boosting scores on training rows>}`
    - `reports/results.md` (one table: model × the five `summarize` keys, 3 decimals)
    - `reports/pr_curve.png` (both models on one precision-recall plot)
    - `reports/distance_check.md` (mean and median `distance_km` for fraud vs. normal, from all rows)
    Returns `{"logistic": summary, "boosting": summary}`.
  - `main(data_dir: Path = Path("data/raw")) -> None`; run as `python -m fraud.train`. Missing files → print a message naming `data/raw/fraudTrain.csv`, `data/raw/fraudTest.csv` and the Kaggle dataset "Credit Card Transactions Fraud Detection Dataset" by kartik2112, then `sys.exit(1)`.

- [ ] **Step 1: Failing tests** — a `synthetic` fixture: 600 rows, numpy seed 0, all `FEATURES` columns, `category` from 3 values, `is_fraud = txns_last_24h >= 6` with `txns_last_24h` uniform 0–8, last 200 rows `is_test=True`.

```python
def test_train_and_save_writes_artifacts(synthetic, tmp_path):
    out = train_and_save(synthetic, tmp_path/"models", tmp_path/"reports")
    for f in ["models/model.joblib","models/threshold.json","reports/results.md","reports/pr_curve.png","reports/distance_check.md"]:
        assert (tmp_path/f).exists()
    assert set(out) == {"logistic","boosting"}
    assert out["boosting"]["pr_auc"] > 0.8        # the signal is trivially learnable

def test_unknown_category_still_scores(synthetic, tmp_path):
    train_and_save(synthetic, tmp_path/"m", tmp_path/"r")
    model = joblib.load(tmp_path/"m"/"model.joblib")
    row = synthetic[FEATURES].iloc[[0]].assign(category="never_seen")
    assert 0.0 <= model.predict_proba(row)[0, 1] <= 1.0

def test_main_missing_data_exits_with_help(tmp_path, capsys):
    with pytest.raises(SystemExit) as e: main(tmp_path)
    assert e.value.code == 1 and "fraudTrain.csv" in capsys.readouterr().out
```

- [ ] **Step 2: Run — expect FAIL**: `python -m pytest tests/test_train.py -v`
- [ ] **Step 3: Implement** (use `matplotlib.use("Agg")` so it works in CI; `PrecisionRecallDisplay.from_predictions` for the curve).
- [ ] **Step 4: Run — expect PASS**: `python -m pytest -q`
- [ ] **Step 5: Branch `feat/train`, commit `"feat: train and compare logistic vs gradient boosting"`, PR, merge.**

---

### Task 5: Scoring one transaction + SHAP reasons

**Files:**
- Create: `src/fraud/predict.py`, `tests/test_predict.py`

**Interfaces:**
- Consumes: `FEATURES` (Task 2); `model.joblib` / `threshold.json` format (Task 4).
- Produces:
  - `row_from_inputs(inputs: dict) -> pd.DataFrame` — `inputs` keys exactly: `amount: float`, `category: str`, `when: datetime`, `age: int`, `distance_km: float`, `usual_amount: float`, `txns_last_24h: int`. Returns one row with `FEATURES`, `amt_vs_usual = amount / usual_amount`, `hour = when.hour`. Raises `ValueError` with a human message if `usual_amount <= 0`, `amount < 0`, `distance_km < 0`, `txns_last_24h < 0`, or `age` outside 18–100.
  - `reasons(model: Pipeline, row: pd.DataFrame, top_n: int = 3) -> list[str]` — SHAP contributions for the boosting step on the transformed row; one-hot columns summed back into `category`; the `top_n` features with the largest contribution toward fraud, as plain phrases (wording left to the builder, but must include the value, e.g. `"6 purchases on this card in the last 24 hours"`, `"amount is 8.0× this customer's usual"`, `"at 3 a.m."`).
  - `predict_one(model: Pipeline, threshold: float, inputs: dict) -> dict` → `{"score": float in [0,1], "flagged": score >= threshold, "reasons": list[str] of length 3}`.
  - `PRESETS: dict[str, dict]` with keys `"Typical purchase"` and `"Suspicious purchase"` (valid `inputs` dicts; suspicious = high `txns_last_24h`, high `amount` vs `usual_amount`, night hour, `shopping_net`).
  - `load_model(models_dir: Path = Path("models")) -> tuple[Pipeline, float]`.

- [ ] **Step 1: Failing tests** (reuse the Task 4 `synthetic` fixture via `tests/conftest.py`; train once with `train_and_save` into `tmp_path`)

```python
def test_predict_one_shape(trained):
    model, thr = trained
    out = predict_one(model, thr, PRESETS["Typical purchase"])
    assert 0 <= out["score"] <= 1 and isinstance(out["flagged"], bool) and len(out["reasons"]) == 3

def test_top_reason_is_spending_speed(trained):
    model, thr = trained
    out = predict_one(model, thr, {**PRESETS["Suspicious purchase"], "txns_last_24h": 8})
    assert "last 24 hours" in out["reasons"][0]

@pytest.mark.parametrize("bad", [{"usual_amount": 0}, {"amount": -5}, {"age": 5}, {"txns_last_24h": -1}])
def test_bad_inputs_raise_value_error(bad):
    with pytest.raises(ValueError): row_from_inputs({**PRESETS["Typical purchase"], **bad})

def test_amt_vs_usual_computed():
    r = row_from_inputs({**PRESETS["Typical purchase"], "amount": 80, "usual_amount": 10})
    assert r.loc[0, "amt_vs_usual"] == 8.0
```

- [ ] **Step 2: Run — expect FAIL**: `python -m pytest tests/test_predict.py -v`
- [ ] **Step 3: Implement.** Move the `synthetic` fixture to `tests/conftest.py` so Tasks 4 and 5 share it, and add a session-scoped `trained` fixture there: `train_and_save(synthetic, …)` into `tmp_path_factory`, then `load_model(...)` → `(model, threshold)`. SHAP explainer type is the builder's call (`shap.TreeExplainer` on the `model` step if it supports `HistGradientBoostingClassifier` in the installed shap; otherwise `shap.Explainer` with the pipeline's `predict_proba` and a small background sample saved alongside the model).
- [ ] **Step 4: Run — expect PASS**: `python -m pytest -q`
- [ ] **Step 5: Branch `feat/predict`, commit `"feat: score one transaction with SHAP reasons"`, PR, merge.**

---

### Task 6: Streamlit app

**Files:**
- Create: `app.py`

**Interfaces:**
- Consumes: `load_model`, `predict_one`, `PRESETS` (Task 5). Category choices come from the fitted encoder: `model.named_steps["prep"].named_transformers_["cat"].categories_[0]` — never hard-coded.

- [ ] **Step 1: Build the page**: title + one-line explainer ("synthetic data, demo only"); two preset buttons that fill `st.session_state`; form with the seven inputs from Task 5; on submit show score as a percentage, a clear "Would be flagged for review" / "Not flagged" line, and the three reasons as a list. `ValueError` from `predict_one` → `st.error(str(e))`. Load the model with `@st.cache_resource`.
- [ ] **Step 2: Verify manually** (needs a trained model; until Task 7, generate one from the `synthetic` fixture into `models/` and don't commit it)

Run: `streamlit run app.py`
Expected: both presets score; "Suspicious purchase" shows a higher score than "Typical purchase"; usual amount 0 shows the error message instead of a crash.
- [ ] **Step 3: Branch `feat/app`, commit `"feat: Streamlit demo page"`, PR, merge.**

---

### Task 7: Train on the real data and commit results

Needs the dataset: Aksh downloads `fraudTrain.csv` and `fraudTest.csv` from Kaggle into `data/raw/`.

- [ ] **Step 1: Train**

Run: `python -m fraud.train`
Expected: `models/` and `reports/` written; console prints both summaries. Boosting `recall@1%` should beat logistic; if it doesn't, note it — that is a finding, not a bug.
- [ ] **Step 2: Check size and contents**: `models/model.joblib` under 20 MB (if not, stop and raise it with Aksh before committing); `git status` shows nothing under `data/`.
- [ ] **Step 3: Read `reports/distance_check.md`** and write down whether distance differs for fraud vs. normal (used in the README).
- [ ] **Step 4: Run the app** on the real model; confirm presets still behave (suspicious > typical). Adjust preset values if the real model disagrees.
- [ ] **Step 5: Branch `feat/real-model`, commit models + reports (`"feat: model and results trained on Sparkov data"`), PR, merge.**

---

### Task 8: README and deploy

**Files:**
- Create: `README.md`; `LICENSE` (MIT, code only)

- [ ] **Step 1: README** following the portfolio template in `../GIT_GITHUB_GUIDE.md` Part 9: one-line pitch; demo GIF/screenshot; live link; **Why not accuracy** (0.5% fraud, budget metrics); features table with the leakage explanation; results table from `reports/results.md` + `pr_curve.png`; the distance finding; "Data is synthetic (Sparkov), US-based" statement; run locally (`python -m venv`, `pip install -r requirements.txt`, download data, `python -m fraud.train`, `streamlit run app.py`); **What I learned** left as a heading with a `<!-- Aksh writes this -->` note; **Built with AI assistance** section.
- [ ] **Step 2: Repo metadata**: `gh repo edit --add-topic machine-learning --add-topic fraud-detection --add-topic scikit-learn --add-topic shap --add-topic streamlit --add-topic python`.
- [ ] **Step 3: Deploy** — Aksh signs in to Streamlit Community Cloud with GitHub and deploys `app.py` from `main` (account sign-in is Aksh's step). Then `gh repo edit --homepage <app URL>` and add the link to the README.
- [ ] **Step 4: Verify**: open the live URL, run both presets; CI badge green on `main`.
- [ ] **Step 5: Branch `docs/readme`, commit `"docs: README with results and live demo"`, PR, merge.**
