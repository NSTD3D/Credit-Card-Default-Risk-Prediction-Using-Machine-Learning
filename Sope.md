# Project Scope

## Credit Card Default Risk Prediction Using Machine Learning

> CSE431 Machine Learning, Fall 2026 | Group 05, Section 65_D | Daffodil International University

---

## 🎯 Objective

Predict whether a credit card client will default on next month's payment, so a risk officer can review risky accounts early. The tool **supports human review**; it does not make automatic credit decisions.

## 📌 Problem Definition

| Item | Description |
|---|---|
| **Task** | Binary classification (`1` = default next month, `0` = no default) |
| **Inputs** | Credit limit, demographics (sex, education, marriage, age), and six months of repayment status, bill amounts and payment amounts |
| **Output** | Risk score, risk tier (High / Medium / Low) and the top five feature drivers |
| **Key metrics** | Recall on defaulters, precision, PR-AUC, ROC-AUC |

> Accuracy alone is misleading: predicting "no default" for everyone would already score about 78%.

---

## ✅ In Scope

### Data
- UCI **Default of Credit Card Clients** dataset (Taiwan, 2005), used via the Kaggle copy
- 29,965 records after duplicate removal; about 22.1% defaulters

### Analysis and Preprocessing
- Exploratory data analysis: data quality, outliers, correlations, default rate by repayment delay
- Duplicate removal and merging of undocumented category codes (`EDUCATION` 0/5/6, `MARRIAGE` 0)
- Stratified 80/20 train/test split (seed 42)
- Imputation, scaling and one-hot encoding inside a scikit-learn `Pipeline` to prevent data leakage

### Feature Engineering
Six behavioural features:

| Feature | Definition |
|---|---|
| `UTIL_LAST` | `BILL_AMT1 / LIMIT_BAL` |
| `UTIL_AVG` | Mean six-month bill / `LIMIT_BAL` |
| `PAY_RATIO_AVG` | Mean of payment / previous bill, limited to 0-1 |
| `DELAY_COUNT` | Number of months with `PAY` > 0 |
| `DELAY_MAX` | Largest delay, at least 0 |
| `DELAY_TREND` | `PAY_1 - PAY_6` (positive means worsening) |

### Modelling
- Nine models compared with stratified 5-fold cross-validation:
  Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost, SVC, KNN, Naive Bayes, MLP
- Hyperparameter tuning with `RandomizedSearchCV` (PR-AUC objective) on Logistic Regression, Random Forest and XGBoost
- Final model: **XGBoost**, selected on cross-validated PR-AUC, with an F1-optimised threshold of **0.56**

### Explainability
- SHAP global summary plot
- SHAP explanations for individual low-risk and high-risk clients

### Application
- Flask web prototype with an input form
- Sample safe and risky client profiles
- Results page showing score, risk tier and main drivers
- Deployed demo on Vercel

---

## ❌ Out of Scope

- Automated approval, rejection or credit-limit decisions
- Calibrated default probabilities (class weighting means scores are **not** true probabilities)
- Cost-based threshold selection using real business loss figures
- Fairness audit of `SEX`, `AGE` and `MARRIAGE` inputs
- Validation on recent or local (e.g., Bangladeshi) bank data
- Production concerns: authentication, database storage, data drift monitoring, regulatory compliance
- Causal claims (SHAP shows model behaviour, not the cause of default)

---

## 📦 Deliverables

| Deliverable | Description |
|---|---|
| Report | CSE431 project report (Group 05) |
| EDA notebook | Kaggle notebook with data analysis |
| Training pipeline | Cleaning, feature engineering, model comparison and tuning |
| Saved model | Selected XGBoost pipeline with its decision threshold |
| Web app | Flask prototype with live demo |

---

## 🏁 Success Criteria

- [x] Compare multiple model families on a leakage-safe pipeline
- [x] Test PR-AUC close to cross-validation (0.560 vs 0.567)
- [x] Detect a meaningful share of defaulters (57.6% recall, 50.6% precision, ROC-AUC 0.778)
- [x] Provide explainable output through SHAP and the web app

### Final Test Results (XGBoost, threshold 0.56)

| Metric | Value |
|---|---|
| Accuracy | 0.782 |
| Precision (default) | 0.506 |
| Recall (default) | 0.576 |
| F1 (default) | 0.539 |
| ROC-AUC | 0.778 |
| PR-AUC | 0.560 |

---

## ⚠️ Known Limitations

- Data is from Taiwan in 2005 and may not represent current clients
- About 42% of test defaulters are missed, and about half of flagged clients did not default
- The Medium-tier boundary (0.28) is a design choice, not a validated business rule
- The threshold maximises F1 and does not reflect actual business costs

## 🔭 Future Work

- Probability calibration
- Cost-based threshold selection
- Fairness audit with and without demographic features
- Validation on recent local data
- Monitoring for data drift

---

## 👥 Team (Group 05, Section 65_D)

| Name | Student ID |
|---|---|
| Nicalson Talukdar | 232-15-590 |
| Rakibul Islam Robin | 232-15-154 |
| MD Solayman | 232-15-815 |


## 🔗 Links

- **Live demo:** [Vercel](https://creditcarddefaultriskpredictionusin-five.vercel.app/)
- **EDA notebook:** [Kaggle](https://www.kaggle.com/code/nicalsontalukdar/credit-card-default-eda/notebook)
- **Dataset:** [Kaggle](https://www.kaggle.com/datasets/nicalsontalukdar/credit-card-default-prediction), based on the [UCI Default of Credit Card Clients](https://doi.org/10.24432/C55S3H) dataset (CC BY 4.0)
