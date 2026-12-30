# Credit Card Fraud Detection

A machine-learning project that identifies potentially fraudulent credit-card transactions using transaction features and a Random Forest classifier. The repository includes a model-development notebook, serialized model artifacts, and a Streamlit application for single-transaction and batch predictions.

> **Disclaimer:** This project is an educational demonstration. Predictions are not definitive fraud determinations and must not be used as the sole basis for approving, declining, blocking, or investigating real financial transactions.

## Project Highlights

- Exploratory data analysis and data-quality checks.
- Handling of severe class imbalance using SMOTE on training data.
- Comparison of multiple classification algorithms.
- Random Forest model artifacts for deployment.
- Streamlit interface for manual and CSV-based predictions.
- Class probability estimates when supported by the loaded model.

## Dataset

The notebook uses the commonly used **Credit Card Fraud Detection** dataset, containing European cardholder transactions made over a two-day period.

- **Rows:** 284,807 transactions before duplicate removal.
- **Features:** 30 predictors plus the target column.
- **Target:** `Class`
  - `0` — legitimate transaction
  - `1` — fraudulent transaction
- **Predictors:** `Time`, `V1`–`V28`, and `Amount`.

The `V1`–`V28` variables are anonymized PCA-transformed features. The original dataset contains 492 fraud cases before the notebook removes 1,081 duplicate rows; after duplicate removal, the notebook reports 473 fraud cases and 283,253 legitimate transactions.

The dataset is not included in this repository. Obtain it from an authorized source and review its terms before use. The notebook currently refers to a local Windows file path; update that path to your own dataset location before running it.

## Machine-Learning Workflow

The notebook (`Credit Card Fraud Detection.ipynb`) includes:

1. Load the transaction dataset and inspect its dimensions, data types, descriptive statistics, missing values, duplicates, and class distribution.
2. Remove duplicate records.
3. Explore feature distributions and potential outliers using histograms and boxplots.
4. Apply `log1p` transformation to the `Amount` feature.
5. Separate predictors and target.
6. Split the data into training and test sets (80:20, with `random_state=42`).
7. Fit `StandardScaler` on the training data and transform both sets.
8. Apply SMOTE to the scaled training data to address class imbalance. The test set is not oversampled.
9. Train and compare classification algorithms.
10. Evaluate performance using classification reports, confusion matrices, and ROC-AUC scores.

### Models explored in the notebook

The notebook defines these classifiers:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Gaussian Naive Bayes
- XGBoost

The notebook output includes model comparisons for Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting. The Random Forest has the strongest fraud-class precision/F1 among those displayed results.

## Model Performance

The previous deployment documentation records the following test metrics for the compact, 20-tree Random Forest artifact used by the app:

| Metric | Recorded value |
|---|---:|
| Accuracy | 0.9995 |
| Fraud-class precision | 0.9444 |
| Fraud-class recall | 0.7556 |
| Fraud-class F1-score | 0.8395 |
| ROC-AUC | 0.8777 |

**Metric interpretation:** The recorded ROC-AUC value was calculated from predicted class labels in the documented workflow, rather than predicted probabilities. This is not the standard probability-based ROC-AUC calculation and should not be compared directly with conventional ROC-AUC results. Recalculate it using `predict_proba()` and `roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])` before presenting it as a standard ROC-AUC metric. The notebook's displayed default Random Forest results are also based on a 100-tree estimator, whereas the deployment artifact is documented as a 20-tree model; do not assume the two results are identical.

## Streamlit Application

The app is implemented in `app.py` and has three tabs:

### 1. Single Transaction

Enter the transaction values manually:

- `Time`
- `V1` through `V28` (available in an expandable advanced-features section)
- `Amount`

Click **Analyze Transaction** to view the predicted class and, when available, the model's class probabilities. The app applies `log1p` to the entered amount, orders features according to the saved model schema, and applies the saved scaler before inference.

### 2. Batch CSV

- Download a blank CSV template containing the required predictor columns.
- Upload a CSV with `Time`, `V1`–`V28`, and `Amount`.
- The app validates required columns and numeric values, transforms `Amount`, scales the features, and predicts each row.
- View the results and download a CSV containing the original rows and predictions. If the model supports probability estimates, the output also includes `Fraud_Probability_%`.

Do not include the target column `Class` in the input file. Amount values in uploaded files should be the original, untransformed transaction amounts.

### 3. About

Displays the target labels, model input features, and a summary of the training workflow.

## Repository Structure

```text
Capstone-Project-2_Credit-Card-Fraud-Prediction/
├── Credit Card Fraud Detection.ipynb
├── app.py
├── best_model.joblib
├── scaler.joblib
├── model_columns.joblib
├── requirements.txt
└── README.md
```

| File | Purpose |
|---|---|
| `Credit Card Fraud Detection.ipynb` | Data exploration, preprocessing, model training, and evaluation |
| `app.py` | Streamlit interface for single and batch predictions |
| `best_model.joblib` | Serialized Random Forest model |
| `scaler.joblib` | Fitted feature scaler used during inference |
| `model_columns.joblib` | Expected model feature names and order |
| `requirements.txt` | Python dependencies |
| `README.md` | Project documentation |

The serialized model, scaler, and feature-column file must come from the same training run and remain compatible with one another.

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/anikettiwari670-alt/Capstone-Project-2_Credit-Card-Fraud-Prediction.git
cd Capstone-Project-2_Credit-Card-Fraud-Prediction
```

### 2. Create and activate a virtual environment

**Windows**
```bash
python -m venv .venv
.venv\\Scripts\\activate
```

**macOS / Linux**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the application

```bash
streamlit run app.py
```

Streamlit will display a local URL, usually `http://localhost:8501`.

## Requirements

The current `requirements.txt` specifies:

- Streamlit
- NumPy
- Pandas
- scikit-learn
- Joblib

The notebook additionally imports Matplotlib, Seaborn, imbalanced-learn, and XGBoost. Install those packages separately if you plan to reproduce the complete notebook workflow:

```bash
pip install matplotlib seaborn imbalanced-learn xgboost
```

## Important Limitations and Improvements

- **No dataset included:** The training CSV is not committed. Add a clear download/source reference and update the notebook's hard-coded local path.
- **Reproducibility:** The notebook's model-saving cell currently appears incomplete (`joblib.dump()` has no arguments in the committed notebook). Verify and document the exact commands used to create the three deployment artifacts.
- **Metric validation:** Recompute metrics for the exact 20-tree deployment artifact using a reproducible held-out test set. Use probability scores for standard ROC-AUC.
- **Class imbalance:** Accuracy alone can be misleading when fraud cases are rare. Prioritize precision, recall, F1, PR-AUC, confusion matrix, and the operational cost of false positives and false negatives.
- **Input quality:** The app checks required columns and numeric values, but production use would need stronger validation of ranges, missing values, invalid amounts, and data provenance.
- **Model drift and generalization:** Evaluate on later time periods and external data before drawing conclusions about real-world performance.
- **Security:** Only load Joblib files from trusted sources; serialized Python objects can execute code when loaded.

## Future Enhancements

- Add a reproducible training script and save artifacts from that pipeline.
- Add automated tests for preprocessing, schema validation, and predictions.
- Report PR-AUC and probability-based ROC-AUC, alongside class-specific metrics.
- Add model explainability and feature-importance analysis where appropriate.
- Evaluate threshold selection based on the business cost of missed fraud and false alerts.
- Add model and data versioning.

---

*Capstone Project 2 — Credit Card Fraud Prediction.*
