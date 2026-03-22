# 🏦 Credit Risk Default Prediction
### XGBoost-based credit scoring model with SHAP explainability

---

##  Overview

This project builds a **binary credit default classifier** to predict whether a borrower will experience serious financial delinquency (90+ days past due) within two years. Developed as part of a financial risk assessment challenge, it addresses the classic class-imbalance problem using cost-sensitive learning and delivers transparent predictions via SHAP explainability.

The model is designed with production reliability in mind — no synthetic oversampling, realistic data distributions, and a tunable decision threshold to match real-world risk appetite.

---

##  Results

| Metric | Value |
|---|---|
| Cross-Validation AUC (Mean) | **0.865** |
| Cross-Validation Std Dev | ± 0.004 |
| Test AUC | **0.868** |
| Chosen Threshold | 0.25 |
| Recall at Threshold | **91.5%** |
| Precision at Threshold | 13.5% |

> **Design choice:** The threshold is set at 0.25 (risk-first) to maximize recall — catching 91.5% of actual defaulters — at the cost of lower precision. This is appropriate for a lending risk context where false negatives (missed defaulters) are more costly than false positives.

---

##  Dataset

**Source:** Give Me Some Credit (Kaggle / cs-training.csv)

The dataset contains ~150,000 borrower records with the following feature groups:

| Category | Features |
|---|---|
| **Delinquency History** | 30–59, 60–89, 90+ days past due counts |
| **Utilization & Debt Load** | Revolving utilization, Debt ratio |
| **Credit Exposure** | Open credit lines, Real estate loans |
| **Income & Demographics** | Monthly income, Age, Number of dependents |

**Target:** `SeriousDlqin2yrs` (1 = defaulted, 0 = did not default) — heavily imbalanced (~6.7% positive class)

---

## ⚙️ Methodology

### 1. Exploratory Data Analysis
- Default rate visualized against delinquency buckets, real estate loans, age, and utilization
- Correlation heatmap to identify multicollinearity

### 2. Data Preprocessing
- Median imputation for `MonthlyIncome` and `NumberOfDependents`
- Outlier clipping: utilization capped at [0,1], income/debt ratio at 99th percentile, delinquency counts at 10
- Removed unnamed index columns

### 3. Feature Engineering
Four derived features were created to capture compounded risk signals:

```python
DelinquencyScore    = 3×(90+days) + 2×(60-89days) + 1×(30-59days)
TotalDelinquencies  = sum of all past-due counts
UnsecuredCreditLines = OpenLines - RealEstateLines
RealEstateRatio     = RealEstateLines / (OpenLines + 1)
```

### 4. Modelling
- **Algorithm:** XGBoost (`n_estimators=400`, `learning_rate=0.05`, `max_depth=4`)
- **Class imbalance:** Handled via `scale_pos_weight` (ratio of negatives to positives)
- **Validation:** Stratified 5-fold cross-validation

### 5. Explainability
- **SHAP TreeExplainer** used for global feature importance and individual prediction explanations
- Top drivers: delinquency severity and revolving credit utilization

---

##  Project Structure

```
credit-risk-default-prediction/
│
├── barclays_round1.ipynb   # Main notebook (EDA → preprocessing → model → SHAP)
├── cs-training.csv         # Training dataset (download from Kaggle)
├── README.md
└── requirements.txt
```

---

##  Getting Started

### Prerequisites
```bash
pip install -r requirements.txt
```

### requirements.txt
```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
shap
```

### Run
1. Download `cs-training.csv` from [Kaggle – Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit/data)
2. Place it in the project root
3. Open and run `barclays_round1.ipynb` top to bottom

---

## Key Insights (SHAP)

- **Delinquency severity** (`DelinquencyScore`, `NumberOfTimes90DaysLate`) is the strongest predictor of default — far outweighing income or demographics
- **Revolving utilization** near or above 1.0 sharply increases default risk
- **Age** has a protective effect — older borrowers default less frequently
- **Monthly income** contributes but with high variance at the extremes

---

##  Limitations & Future Work

- Dataset is US-centric traditional credit bureau data; alternative signals (utility payments, transaction history) could improve coverage for thin-file borrowers
- Model calibration (Platt scaling / Isotonic regression) can refine probability outputs for better risk bucketing
- Fairness audit across demographic subgroups (age, income brackets) is recommended before production deployment
- Threshold selection should be revisited based on business cost matrices (cost of false positive vs false negative)

---

