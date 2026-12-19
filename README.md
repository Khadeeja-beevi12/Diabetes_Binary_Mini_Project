# Intelligent Healthcare Analytics: Binary Diabetes Prediction

A machine-learning mini project that predicts diabetes status (0 = no diabetes, 1 = diabetes) from
health indicators and lifestyle factors, with a Streamlit web app for interactive predictions.

> **Educational prototype only.** Not validated for clinical use and not a diagnostic tool.

## Dataset
CDC Diabetes Health Indicators (BRFSS 2015), binary version (`Diabetes_binary`), from the UCI repository.
- 253,680 rows, 21 features + target; 229,474 rows after removing 24,206 duplicates
- Imbalanced: about 86% no diabetes, 14% diabetes

## Method
- 80/20 stratified train-test split (`random_state=42`)
- Pipeline per model: median imputer -> StandardScaler -> SelectKBest (ANOVA F-test, k=15) -> classifier
- Nine algorithms compared: Logistic Regression, Decision Tree, KNN, Random Forest, Gaussian Naive Bayes,
  SVM, Bagging, AdaBoost, Gradient Boosting
- Best model chosen by highest **F1-score** on the test set (first comparison, section 6)
- Class imbalance handled in section 10: sample weights, SMOTE / undersampling inside the pipeline, and decision-threshold tuning on a separate validation split
- SVM is trained on a balanced 16,000-row subset to keep training time reasonable

## Results (test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.7147 | 0.3179 | 0.7557 | **0.4475** | 0.8092 |
| SVM | 0.7007 | 0.3107 | 0.7856 | 0.4453 | 0.8032 |
| Gaussian Naive Bayes | 0.7584 | 0.3321 | 0.5736 | 0.4206 | 0.7732 |
| Random Forest | 0.7843 | 0.3470 | 0.4650 | 0.3974 | 0.7618 |
| KNN | 0.8334 | 0.4199 | 0.2345 | 0.3009 | 0.7108 |
| Decision Tree | 0.7597 | 0.2631 | 0.3173 | 0.2877 | 0.5815 |
| Bagging | 0.8281 | 0.3920 | 0.2247 | 0.2856 | 0.7465 |
| AdaBoost | 0.8535 | 0.5648 | 0.1844 | 0.2780 | 0.8132 |
| Gradient Boosting | 0.8550 | 0.5916 | 0.1665 | 0.2599 | 0.8176 |

**Best model in this first comparison: Logistic Regression** (F1 0.4475, recall 0.7557, ROC-AUC 0.8092).

Accuracy alone is misleading here: Gradient Boosting has the highest accuracy but misses most diabetes cases
(recall 0.17). Logistic Regression with balanced class weights catches about 3 in 4 cases, at the cost of more
false alarms (precision 0.32). Full details are in `model_comparison_results.csv` and the notebook.

## Handling class imbalance (section 10 of the notebook)

Only some models in the first comparison used class weights, so KNN, Bagging, AdaBoost and Gradient Boosting had
high accuracy but recall below 0.25. Section 10 applies three fixes and compares them on the same test set:
sample weights for boosting, resampling inside the pipeline (SMOTE, random undersampling), and decision-threshold
tuning (threshold chosen on a validation split, never on the test set).

| Model (tuned threshold) | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| **Gradient Boosting + sample weights** | 0.632 | 0.3840 | 0.6233 | **0.4752** | 0.8177 | 0.4437 |
| Gradient Boosting + Undersampling | 0.651 | 0.3915 | 0.5967 | 0.4728 | 0.8171 | 0.4426 |
| AdaBoost + sample weights | 0.537 | 0.3816 | 0.6175 | 0.4717 | 0.8131 | 0.4321 |
| Random Forest + Undersampling | 0.601 | 0.3638 | 0.6500 | 0.4665 | 0.8123 | 0.4297 |
| Logistic Regression + SMOTE | 0.616 | 0.3720 | 0.6142 | 0.4634 | 0.8087 | 0.4075 |
| Logistic Regression (class weight) | 0.599 | 0.3636 | 0.6376 | 0.4631 | 0.8092 | 0.4099 |

**Final model: Gradient Boosting + sample weights, decision threshold 0.632** (F1 0.4752, recall 0.62, precision 0.38).
Gradient Boosting recall rose from 0.17 (no imbalance handling) to 0.62. The F1 gain over the first best model is
modest (0.4475 to 0.4752), which is typical for this dataset: the features limit how well the classes can be separated.
Raising recall lowers precision, so more people are flagged and more of those flags are false alarms.
Full table: `imbalance_comparison_results.csv`. The app loads `models/decision_threshold.joblib` and uses it instead of 0.5.

## Project structure
```
Diabetes_Binary_Mini_Project/
├── data/                 # dataset CSV
├── models/               # saved model, feature list, decision threshold (created by the notebook)
├── Diabetes_Binary_Mini_Project.ipynb
├── app.py                # Streamlit app
├── model_comparison_results.csv      # first comparison (section 6)
├── imbalance_comparison_results.csv  # imbalance experiments (section 10)
├── requirements.txt
├── README.md
└── .gitignore
```

## Run locally (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
To retrain, open the notebook in VS Code, select the `.venv` kernel and **Run All**
(takes roughly 5-10 minutes). It overwrites the files in `models/`.

## Limitations
- Survey data, self-reported, from 2015; the model finds statistical association, not causation.
- Age, Education and Income are CDC category codes, not raw values.
- Class weighting and resampling inflate predicted probabilities, so they are not true clinical risk.
- The final model was picked by F1 on the test set, so its test scores are slightly optimistic.
