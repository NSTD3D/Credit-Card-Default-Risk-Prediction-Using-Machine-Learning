# Credit Card Default Risk Prediction

Predicts whether a credit card client will default on next month's payment, so a risk officer can review risky accounts early. The project covers EDA, a comparison of nine machine learning models, hyperparameter tuning, SHAP explanations, and a small Flask web app deployed on Vercel.

Built for **CSE431 Machine Learning** (Fall 2026), Department of Computer Science and Engineering, Daffodil International University. Group 05, Section 65_D.

| | |
|---|---|
| **Live demo** | [vercel_web_demo](https://creditcarddefaultriskpredictionusin-five.vercel.app/) |
| **EDA notebook** | [credit_card_default_eda (Kaggle)](https://www.kaggle.com/code/nicalsontalukdar/credit-card-default-eda/notebook) |
| **Dataset** | [Credit Card Default Prediction (Kaggle)](https://www.kaggle.com/datasets/nicalsontalukdar/credit-card-default-prediction) |

## Results

The final model is an **XGBoost** classifier (200 trees, depth 4, learning rate 0.05, `scale_pos_weight` = negatives / positives). It had the highest cross-validated PR-AUC (0.567) among the nine models compared. The decision threshold (0.56) was chosen to maximise F1 on out-of-fold training predictions and then applied once to the held-out test set.

| Metric (5,993 unseen test clients) | Value |
|---|---|
| ROC-AUC | 0.778 |
| PR-AUC | 0.560 |
| Recall (defaulters) | 0.576 |
| Precision (defaulters) | 0.506 |
| F1 (defaulters) | 0.539 |
| Accuracy | 0.782 |

At threshold 0.56 the model caught 764 of 1,326 defaulters, missed 562 and raised 747 false alarms. Accuracy alone is misleading here: predicting "no default" for everyone already scores about 78%.

## Dataset

- 30,000 clients and 25 columns (credit limit, demographics, six months of repayment status, bill amounts and payment amounts). The columns follow the UCI [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H) dataset (Taiwan, 2005, CC BY 4.0).
- 29,965 records remain after removing 35 exact duplicates. About 22.1% of clients default (3.5:1 imbalance).
- Stratified 80/20 split with seed 42: 23,972 training and 5,993 test records.

## Key findings from the EDA

- No missing values. Undocumented codes were merged: EDUCATION 0, 5, 6 into "other" and MARRIAGE 0 into "other".
- Money columns are heavily right-skewed with many outliers. They were kept, not removed, because they are valid values.
- Repayment history is the strongest signal. The default rate climbs from **11.7%** for clients with no late months to **70.3%** for clients late in all six.
- Defaulters have lower credit limits (median 90,000 vs 150,000) and roughly double the credit utilization.
- Consecutive monthly bills are highly correlated (r about 0.90), as are consecutive repayment statuses.

## Feature engineering and pipeline

Six behavioural features are computed from each client's own row (no leakage):

| Feature | Definition |
|---|---|
| `UTIL_LAST` | `BILL_AMT1 / LIMIT_BAL` |
| `UTIL_AVG` | mean six-month bill / `LIMIT_BAL` |
| `PAY_RATIO_AVG` | mean of payment / previous bill, limited to 0 to 1 |
| `DELAY_COUNT` | number of months with `PAY` greater than 0 |
| `DELAY_MAX` | largest delay, at least 0 |
| `DELAY_TREND` | `PAY_1 - PAY_6` (positive means worsening) |

Numeric features use median imputation and standard scaling. Categorical features (SEX, EDUCATION, MARRIAGE) use most-frequent imputation and one-hot encoding. Everything sits inside a scikit-learn `Pipeline`, so it is fitted only on the training part of each cross-validation fold.

## Model comparison

Nine models were compared with stratified 5-fold cross-validation, and Logistic Regression, Random Forest and XGBoost were tuned with `RandomizedSearchCV` (objective: PR-AUC). Top results by cross-validated PR-AUC:

| Model | Recall | ROC-AUC | PR-AUC |
|---|---|---|---|
| **XGBoost** | 0.637 | 0.788 | **0.567** |
| XGBoost (tuned) | 0.623 | 0.788 | 0.566 |
| Random Forest (tuned) | 0.594 | 0.787 | 0.563 |
| Gradient Boosting | 0.362 | 0.787 | 0.560 |
| MLP | 0.361 | 0.777 | 0.544 |

Also compared: Decision Tree, Logistic Regression, KNN, SVC and Naive Bayes. The margin between the top four is very small. Gradient Boosting had higher accuracy but much lower recall.

## Explainability

SHAP showed that **DELAY_MAX, DELAY_COUNT, BILL_AMT1, PAY_1 and UTIL_LAST** had the largest influence. Longer delays and higher utilization raised the predicted risk, while larger recent payments lowered it. These show how the model behaves, not what causes default.

## Web app

A Flask app loads the saved pipeline and threshold, takes a client's details (credit limit, demographics and six months of repayment history), and returns:

- a **risk score**
- a **risk tier**: High at or above 0.56, Medium from 0.28, otherwise Low
- the **five largest feature contributions**

Safe and risky sample profiles are built in. The Medium boundary is a design choice, not a validated business rule.

> Because training used class weighting, the score is a risk score, **not a calibrated probability of default**. The tool supports an officer's review and is not meant to decide automatically.

## Repository structure

```
credit-app/
├── app.py                # Flask app (loads the model and serves predictions)
├── final_model.joblib    # Trained pipeline + decision threshold
├── requirements.txt      # Pinned dependencies
└── .python-version       # Python 3.13 (local and Vercel)
```

## Tech stack

Python 3.13, pandas, NumPy, SciPy, scikit-learn 1.6.1, XGBoost (`xgboost-cpu` 3.4.1), SHAP, joblib, Flask, Vercel.

## Run locally

```bash
python -m venv .venv
source .venv/Scripts/activate     # Windows Git Bash. Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## Deploy to Vercel

1. Push the repository to GitHub (make sure the hidden `.python-version` file is included).
2. On vercel.com choose **Add New → Project**, import the repository and click **Deploy**.

Pickled models depend on library versions, so keep `xgboost-cpu`, `scikit-learn` and `numpy` pinned as in `requirements.txt`.

## Limitations

- The data is from Taiwan in 2005 and may not represent current clients or Bangladeshi banks.
- About 42% of defaulters in the test set were missed, and about half of the flagged clients did not default.
- SEX, AGE and MARRIAGE are used as inputs. This raises fairness concerns and no fairness audit was done.
- The threshold maximises F1 and does not reflect actual business costs.

**Future work:** probability calibration, cost-based threshold selection, a fairness audit with and without demographic features, validation on recent local data, and drift monitoring.

## Team (Group 05, Section 65_D)

Nicalson Talukdar, Rakibul Islam Robin, MD Solayman

## Acknowledgements

- Dataset: I-C. Yeh, "Default of Credit Card Clients", UCI Machine Learning Repository, 2009. https://doi.org/10.24432/C55S3H (CC BY 4.0).
- For educational use only, not for real credit decisions.

