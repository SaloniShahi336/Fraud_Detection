# Card Fraud Risk Scoring: from notebook to a live, tested API

[![CI](https://github.com/SaloniShahi336/Fraud_Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/SaloniShahi336/Fraud_Detection/actions/workflows/ci.yml)
[![Try it](https://img.shields.io/badge/Try%20it-live%20demo-FF4B4B?logo=streamlit&logoColor=white)](https://saloni-fraud-detection-project.streamlit.app)

**Live demo:** https://saloni-fraud-detection-project.streamlit.app

An XGBoost model that scores card transactions for fraud risk, trained on 590,540 transactions from the public IEEE-CIS Fraud Detection dataset. It is served through a FastAPI service, packaged with Docker, tracked with MLflow, tested with pytest, and checked by GitHub Actions on every push. A Streamlit page lets anyone pick a sample transaction and see the prediction in their browser.

| | |
|---|---|
| **Test ROC-AUC (future transactions)** | **0.880** on the newest 20% of transactions, never seen in training |
| **Test ROC-AUC (random split)** | 0.922 |
| **Precision / recall at the chosen threshold** | 55.7% / 38.6% (time split) |
| **Automated tests** | 35 pytest checks, plus a Docker smoke test in CI |

---

## The problem

Fraud is rare, which makes it hard to catch. In this dataset only about 3.5% of transactions are fraud, so a model that says "legit" every time is 96.5% accurate and completely useless. The goal was a model that ranks risky transactions well, a clear rule for when to flag one, and an honest estimate of how it would do on transactions it has never seen.

The second goal was to make it usable. A model in a notebook can't be tried by anyone else, so the project ends with a live demo and an API that another system could call.

## Results

All numbers come from data the model never saw during training. The decision threshold was picked on a separate validation set, then the test set was scored once.

| | Time split (main result) | Random split |
|---|---|---|
| How the data was split | Oldest 60% train, next 20% validation, newest 20% test | 56% train, 14% validation, 30% test (stratified) |
| Test transactions | 118,108 | 177,162 |
| ROC-AUC | **0.880** | 0.922 |
| PR-AUC (random guessing is about 0.035) | **0.447** | 0.586 |
| Threshold (picked on validation) | 0.829 | 0.846 |
| Precision at threshold | **55.7%** | 65.7% |
| Recall at threshold | **38.6%** | 50.5% |
| Fraud caught / missed | 1,570 / 2,494 | 3,131 / 3,068 |
| False alarms | 1,247 | 1,638 |

**Recall by transaction amount (time split, at the 0.829 threshold):**

| Tier | Test rows | Fraud cases | ROC-AUC | Recall | Precision |
|---|---|---|---|---|---|
| Low (under $50) | 37,800 | 1,542 | 0.898 | 53.3% | 61.7% |
| Medium ($50 to $500) | 75,492 | 2,288 | 0.870 | 31.7% | 51.6% |
| High (over $500) | 4,816 | 234 | 0.837 | **9.4%** | 27.8% |

The model's weakest spot is high-dollar fraud: it catches only 9% of it at the global threshold. That's the most expensive kind to miss, so it is the first thing to improve (see [Next steps](#next-steps)).

## Checked: how the model was validated

**1. A holdout set the model never touched.** Data was split three ways. The model learned from the training set, the threshold was tuned on the validation set, and the test set was scored exactly once at the end. Column filtering, category codes, and fill-in values (medians) were all learned from the training set only, so no information from the test set leaked into training.

**2. A time-based split as the main result.** In real life a fraud model always scores transactions that happen after the ones it learned from. The time split copies that: train on the oldest transactions, test on the newest. Its ROC-AUC (0.880) is lower than the random split (0.922) because fraud patterns change over time. I report the lower number as the headline because it's the more realistic one.

**3. Why ROC-AUC, and why not accuracy.** With 3.5% fraud, accuracy rewards a model that never flags anything. ROC-AUC measures how well the model ranks transactions: 0.880 means that if you pick one fraud and one legit transaction at random, the model gives the fraud a higher score 88% of the time. Because ROC-AUC can still look good on rare events, I also report **PR-AUC**, which focuses only on the fraud class: 0.447, compared with about 0.035 for random guessing.

**4. Precision and recall at the chosen threshold.** A score only becomes a decision once you pick a cut-off. I chose the threshold that gives the best F1 score (the balance of precision and recall) on the validation set, then froze it. At 0.829 on the time-split test set:
- **Precision 55.7%:** when the model flags a transaction, it's right a little more than half the time.
- **Recall 38.6%:** it catches about 2 in 5 fraud cases.
- Lowering the threshold to 0.5 raises recall to 66.9% but drops precision to 19.5%, meaning about 4 false alarms for every real fraud. The right trade-off depends on what a missed fraud costs compared with a review.

**5. The score is a ranking, not a probability.** Training weights each fraud case about 29 times more than a legit one (`scale_pos_weight`), which pushes all scores up. A score of 0.19 does not mean a 19% chance of fraud. That's also why the threshold is high.

**6. Fixes made to the original notebook.** Rerunning my original analysis showed a few problems, which this version fixes:
- Missing values were filled using medians from the **full** dataset before the split. Now the medians come from training data only.
- The original 5-fold cross-validation ran on SMOTE-resampled data, so synthetic fraud rows appeared in both training and validation folds. It reported 0.983 ROC-AUC, far above the real holdout score. That number is not used anywhere.
- The best threshold was picked on the test set. Now it is picked on a separate validation set.
- The original README named "XGBoost with SMOTE" as the best model. In the rerun, XGBoost with class weighting scored higher (0.926 vs 0.907 ROC-AUC), so that's the model deployed here.

## Approach

1. **Data.** Joined the transaction table (394 columns) and identity table (41 columns) on `TransactionID`: 590,540 rows.
2. **Cleaning.** Dropped columns more than 70% empty (220 features remain on the time split). Dropped `TransactionDT`, a time offset that means nothing for a brand new transaction.
3. **Encoding.** Turned categories (card type, email domain, and so on) into numeric codes learned from training data. A category never seen in training gets its own "unknown" code.
4. **Class imbalance.** Compared SMOTE oversampling with XGBoost's built-in class weighting. Class weighting won, and it is simpler to serve because nothing has to be resampled.
5. **Model.** XGBoost, 200 trees, depth 6, learning rate 0.05.
6. **Model comparison** (my original notebook rerun, random 70/30 split, original preprocessing):

| Model | ROC-AUC |
|---|---|
| Logistic regression (SMOTE) | 0.681 |
| Random forest (SMOTE) | 0.920 |
| XGBoost (SMOTE) | 0.907 |
| **XGBoost (class weighting)** | **0.926** |

7. **Tracking.** Every training run logs its parameters, metrics, and model to MLflow.

## Architecture

```mermaid
flowchart LR
    subgraph Training["Training (offline, on my machine)"]
        D[("IEEE-CIS data<br/>590,540 rows<br/>not in this repo")] --> T["src/train.py<br/>split, preprocess, XGBoost"]
        T --> M["models/fraud_model.joblib<br/>model + preprocessing values"]
        T --> F[("MLflow<br/>params, metrics, model")]
        T --> R["reports/*.json<br/>test metrics"]
    end
    subgraph Serving["Serving"]
        U(("Visitor")) --> S["Streamlit page<br/>demo/streamlit_app.py"]
        S -->|"JSON request"| A["FastAPI<br/>app/main.py<br/>input validation"]
        A --> P["src/features.py<br/>same preprocessing as training"]
        P --> X["XGBoost model"]
        X -->|"risk score, label"| A
    end
    M --> X
    subgraph CI["GitHub Actions on every push"]
        C1["pytest: 35 tests"] --> C2["Build Docker image,<br/>smoke test the API"]
    end
```

Training and serving use the same `src/features.py`, so the model always sees inputs prepared exactly the way it was trained.

## Try the API

The API has four endpoints:

| Endpoint | What it does |
|---|---|
| `POST /predict` | Scores one transaction |
| `GET /health` | Confirms the model is loaded |
| `GET /model-info` | Returns the saved test metrics |
| `GET /samples` | Returns the made-up demo transactions |

Only `TransactionAmt` is required. Any field you leave out is filled with its training median. Example request:

```json
{
  "TransactionAmt": 42.5,
  "ProductCD": "W",
  "card4": "visa",
  "card6": "debit",
  "P_emaildomain": "yahoo.com",
  "C1": 1,
  "M4": "M0",
  "other_features": {"V70": 0}
}
```

Response:

```json
{
  "fraud_score": 0.1906,
  "is_fraud": false,
  "label": "legit",
  "threshold": 0.8293,
  "severity_tier": "Low",
  "model_version": "xgb_spw_time_split"
}
```

Bad input is rejected with a clear message (status 422): a missing or negative amount, a card type that doesn't exist, a misspelled field, or an unknown column name.

## Run it yourself

You need Python 3.12. Commands below are for Windows PowerShell; on Mac or Linux use `source .venv/bin/activate` and forward slashes.

```powershell
git clone https://github.com/SaloniShahi336/Fraud_Detection.git
cd Fraud_Detection
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
```

**Run the demo page** (the trained model is included, so no data is needed):

```powershell
.\.venv\Scripts\streamlit run demo/streamlit_app.py
```

**Run the API on its own,** then open http://127.0.0.1:8000/docs to try it in the browser:

```powershell
.\.venv\Scripts\uvicorn app.main:app --reload
```

**Run the tests** (they train a tiny model on synthetic rows, so no data is needed):

```powershell
.\.venv\Scripts\pytest
```

**Run with Docker:**

```powershell
docker build -t fraud-api .
docker run --rm -p 8000:8000 fraud-api
```

**Retrain the model.** Download `train_transaction.csv` and `train_identity.csv` from the [Kaggle competition page](https://www.kaggle.com/c/ieee-fraud-detection/data) (you need to accept the competition rules), put them in a `data/` folder, then:

```powershell
.\.venv\Scripts\python -m src.train --data-dir data
.\.venv\Scripts\mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Training runs on the time split and the random split, writes `reports/`, saves the time-split model to `models/`, and logs both runs to MLflow (open http://127.0.0.1:5000 to compare them).

## Deployment

- **Live demo:** [Streamlit Community Cloud](https://saloni-fraud-detection-project.streamlit.app). It redeploys automatically when `main` changes. In this one-process setup, the Streamlit page runs the FastAPI app in-process, so validation and scoring are identical to the standalone API.
- **Docker:** the `Dockerfile` serves the API. On every push, GitHub Actions builds the image, starts it, and checks that a normal sample comes back legit, an obvious fraud pattern is flagged, and bad input is rejected.
- **Optional Hugging Face Space:** `space/` holds a Docker image that runs the API and the Streamlit page as two processes, and CI builds and starts it on every push. A deploy job uploads it to Hugging Face when the `HF_TOKEN` secret and `HF_SPACE` variable are set. Hugging Face now requires a paid plan for Docker Spaces, so this isn't the live deployment.

## Project structure

```
app/             FastAPI service: endpoints and input validation
src/features.py  Preprocessing shared by training and serving
src/train.py     Training, evaluation, and MLflow logging
models/          The deployed model (no transaction rows inside)
reports/         Test metrics for both splits
samples/         8 made-up transactions for the demo
demo/            Streamlit page
tests/           pytest suite
space/           Optional Hugging Face Space image
scripts/         CI helpers (smoke test, Space build)
Dockerfile       API container
.github/         GitHub Actions workflow
```

## About the data

The [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) data comes from a Kaggle competition whose rules limit redistribution, so **it is not included in this repo**. The demo's sample transactions were made up by hand, using the dataset's column names and values in realistic ranges. No real rows appear anywhere. The dataset hides what many columns mean (for example C1 to C14, D1 to D15, M1 to M9, and the V columns), so the demo labels them as "masked meaning" instead of guessing.

## Next steps

- **Improve high-dollar fraud recall** (9.4% today), for example with a separate threshold for the High tier or features that compare an amount with the card's usual spending.
- **Calibrate the scores** so they can be read as probabilities.
- **Add card-level history features** (recent spend, time since last transaction) that the current version leaves out.
- **Monitor for drift.** The gap between the time split and the random split shows that fraud patterns change.

## Original analysis

The first version of this project is kept for reference: `Fraud Detection_Final.py` (the original notebook script), `Preliminary Analysis.pdf`, and the presentation `Predicting-Online-Transaction-Fraud-Using-Machine-Learning.pptx`. The fixes listed under [Checked](#checked-how-the-model-was-validated) describe what changed.

## Tech stack

Python, pandas, scikit-learn, XGBoost, imbalanced-learn (SMOTE comparison), FastAPI, Pydantic, MLflow, Streamlit, Docker, pytest, GitHub Actions.

---

Built by **Saloni Shahi**, MS Business Analytics, Northeastern University. [Portfolio](https://saloni-shahi.netlify.app) · [LinkedIn](https://www.linkedin.com/in/shahi-saloni) · [GitHub](https://github.com/SaloniShahi336)
