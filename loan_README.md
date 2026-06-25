# Loan Approval Prediction

Data analytics portfolio project building a supervised classifier to predict loan approval from borrower features, with a focus on leak-free preprocessing, honest class-imbalance handling, and a business-grounded deployment threshold.

## Contents

| File | Description |
|---|---|
| `loan_analysis.ipynb` | Full Jupyter notebook: preprocessing, EDA, modeling pipeline, CV, tuning, threshold analysis |
| `Loan_Approval_Model_Report.pdf` | 6-page report — model trade-offs & deployment threshold recommendation |
| `loan_prediction.csv` | Source dataset (614 applicants, 13 columns) |

## Data Source

Standard public Loan Prediction dataset (Analytics Vidhya / Kaggle), 614 applicants × 13 columns: `Loan_ID`, `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History`, `Property_Area`, `Loan_Status`.

- Target: `Loan_Status` (Approved / Rejected) — **~69% / 31% class split**

## ⚠️ Methodology Note: Avoiding Data Leakage

This project deliberately corrects two issues common in naive loan-prediction pipelines:

1. **`Loan_ID` is dropped before modeling.** It's a unique identifier with no predictive meaning — leaving it in risks the model fitting to row identity rather than borrower characteristics.
2. **SMOTE is applied strictly inside the training fold**, via an `imblearn` pipeline (`scale → SMOTE → classifier`), never on the full dataset before the train/test split. Resampling before splitting lets synthetic points derived from test-adjacent data leak into training, which inflates accuracy and ROC-AUC in a way that won't hold up on genuinely new applicants. Every metric in this report reflects the corrected, leak-free pipeline — including cross-validation, where SMOTE is refit independently per fold.

## Pipeline

- **Missing values**: median imputation (numeric), mode imputation (categorical)
- **Encoding**: label encoding on categorical columns
- **Split**: 80/20 stratified train/test split — performed *before* any resampling
- **Imbalance handling**: SMOTE (training fold only)
- **Scaling**: StandardScaler (training fold only)
- **Models**: Logistic Regression, Random Forest, XGBoost, + tuned Random Forest (GridSearchCV)
- **Validation**: 5-fold stratified cross-validation on the training set
- **Threshold analysis**: precision/recall/F1 sweep on XGBoost probabilities

## Results — Held-Out Test Set

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.837 | 0.850 | 0.929 | 0.888 | 0.833 |
| Random Forest | 0.789 | 0.839 | 0.859 | 0.849 | 0.769 |
| XGBoost | 0.805 | 0.835 | 0.894 | 0.864 | 0.737 |
| Random Forest (Tuned) | 0.797 | 0.841 | 0.871 | 0.856 | 0.793 |

## Results — 5-Fold Cross-Validation (more reliable estimate)

| Model | Mean ROC-AUC |
|---|---|
| Logistic Regression | 0.712 ± 0.078 |
| Random Forest | 0.748 ± 0.056 |
| XGBoost | 0.749 ± 0.061 |
| Random Forest (Tuned) | 0.753 |

**Note:** Logistic Regression wins on the single test split, but loses under cross-validation — a reminder that single-split rankings on small datasets (123 test rows) are noisy and shouldn't be over-trusted.

## Key Findings

1. **Credit_History dominates feature importance** (0.47 in XGBoost — more than 5x the next feature), matching real-world underwriting practice
2. **Logistic Regression's strong single-split score doesn't replicate under CV** — Random Forest and XGBoost are the more reliable generalizers
3. Demographic features (Gender, Education, Married) carry low predictive weight — reassuring for fairness, but worth monitoring in any regulated deployment
4. **The F1-optimal threshold (~0.28) is lower than the 0.5 default**, not higher — a counter-intuitive result that shows why threshold direction should be measured, not assumed

## Deployment Recommendation

Start at the **default 0.5 threshold** rather than the F1-optimal 0.28, despite F1 favoring the lower value — tuning aggressively on a 123-row test set risks overfitting to test-set noise, and a false approval (bad loan) typically costs more than a false rejection (missed good customer). Re-tune the threshold once a larger, production-representative validation set is available, with the business explicitly setting the relative cost of each error type.

**Model choice**: Random Forest (tuned) or XGBoost for deployment, based on cross-validated ROC-AUC. Logistic Regression retained as an interpretable fallback/audit baseline given the regulatory sensitivity of lending decisions.

## Tools & Libraries

`pandas`, `numpy`, `scikit-learn`, `imbalanced-learn`, `xgboost`, `matplotlib`, `seaborn`, `reportlab` (PDF generation)

## How to Reproduce

```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost matplotlib seaborn
jupyter nbconvert --to notebook --execute loan_analysis.ipynb
```

Requires `loan_prediction.csv` in the same directory as the notebook.
