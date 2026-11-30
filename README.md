# AI-Based Cardiovascular Disease Prediction

Comparative Machine Learning and Neural Network classification for cardiovascular disease (CVD) risk screening using the [Cardiovascular Disease dataset (Svetlana Ulianova)](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) — 70,000 patient records, 11 clinical & lifestyle features, and binary target `cardio`.

**Models compared:** Decision Tree · Gaussian Naive Bayes · K-Nearest Neighbour (KNN) · Artificial Neural Network (ANN / MLP)

---

## Key Findings

- **Dataset after cleaning:** `68,511` patient records (`97.9%` of original `70,000`), `13` features (including engineered `age_years`, `bmi`, and `pulse_pressure`), balanced target (`49.5%` CVD / `50.5%` No CVD).
- **Best overall model (CV ROC-AUC & Test Accuracy):** **ANN (MLP)** — Test Accuracy `0.7320`, Precision `0.7401`, Recall `0.7067`, F1 `0.7230`, ROC-AUC `0.7984`.
- **Highest recall & interpretability:** **Decision Tree** (`entropy`, `max_depth=4`, `min_samples_leaf=10`) — Test Accuracy `0.7258`, Recall `0.7163`, only `0.0063` accuracy behind the ANN while remaining fully explainable.
- **Top risk factors (average permutation importance rank across all 4 models):** Systolic blood pressure (`ap_hi`, rank `1.00`), diastolic blood pressure (`ap_lo`, `2.75`), age (`age_years`, `3.25`), `cholesterol` (`4.00`), and `pulse_pressure` (`5.25`).
- **Screening threshold trade-off:** Lowering the ANN decision threshold from `0.50` to `0.35–0.40` increases Recall from `0.7067` to `0.7974–0.8463` and raises F1 to `0.7337–0.7339`.

---

## 1. Exploratory Data Analysis & Risk Factors

### 1.1 Target Balance
The cleaned dataset is nearly balanced (`50.5%` No CVD vs. `49.5%` CVD).

![Target Distribution](images/01_target_distribution.png)

### 1.2 Numerical Risk Factors
Distributions of `age_years`, `bmi`, `ap_hi`, `ap_lo`, `pulse_pressure`, and `weight` stratified by disease status.

![Numerical Feature Distributions](images/02_numerical_distributions.png)

### 1.3 Categorical & Lifestyle Risk Factors
CVD prevalence across `gender`, `cholesterol`, `gluc`, `smoke`, `alco`, and `active`.

![Categorical CVD Rates](images/03_categorical_cvd_rates.png)

### 1.4 Correlation Matrix
Blood pressure (`ap_hi`: `0.428`, `ap_lo`: `0.341`, `pulse_pressure`: `0.337`), `age_years` (`0.240`), `cholesterol` (`0.221`), and `bmi` (`0.193`) show the strongest linear associations with `cardio`.

![Correlation Matrix](images/04_correlation_matrix.png)

---

## 2. Model Development & Hyperparameter Tuning

All four classifiers are wrapped in `StandardScaler → Classifier` `Pipeline`s (preventing data leakage during cross-validation) on a stratified **80% train (`54,808`) / 20% test (`13,703`)** split.

### 2.1 Decision Tree Depth Tuning
Unpruned trees memorize the training set; `GridSearchCV` selects `criterion='entropy'`, `max_depth=4`, `min_samples_leaf=10` (CV F1 = `0.7251`).

![Decision Tree Depth Curve](images/05_decision_tree_depth_curve.png)

### 2.2 K-Nearest Neighbour (`k`) Tuning
Validation curve across `k = [5, 9, 15, 25, 41, 61]` selects `k = 61` (CV Accuracy = `0.7296`).

![KNN k Tuning Curve](images/06_knn_k_curve.png)

---

## 3. Cross-Validation & Test-Set Evaluation

### 3.1 5-Fold Stratified Cross-Validation (Training Set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | CV Time (s) |
|---|---|---|---|---|---|---|
| **Decision Tree** | `0.7291 ± 0.0023` | `0.7282 ± 0.0025` | `0.7219 ± 0.0055` | `0.7250 ± 0.0030` | `0.7870 ± 0.0038` | 0.4 |
| **Naive Bayes** | `0.7142 ± 0.0045` | `0.7642 ± 0.0083` | `0.6110 ± 0.0085` | `0.6790 ± 0.0053` | `0.7797 ± 0.0032` | 0.3 |
| **KNN (k=61)** | `0.7320 ± 0.0033` | `0.7559 ± 0.0044` | `0.6771 ± 0.0070` | `0.7143 ± 0.0042` | `0.7929 ± 0.0023` | 26.8 |
| **ANN (MLP)** | `0.7330 ± 0.0036` | `0.7441 ± 0.0107` | `0.7026 ± 0.0171` | `0.7225 ± 0.0056` | `0.7991 ± 0.0032` | 10.5 |

![Cross-Validated Accuracy Boxplot](images/07_cv_accuracy_boxplot.png)

### 3.2 Held-Out Test Set Performance

| Model | Train Acc | Test Acc | Precision | Recall | F1-Score | ROC-AUC | Predict Time (s) |
|---|---|---|---|---|---|---|---|
| **ANN (MLP)** | 0.7396 | **0.7320** | 0.7401 | 0.7067 | **0.7230** | **0.7984** | 0.01 |
| **KNN (k=61)** | 0.7389 | 0.7301 | 0.7549 | 0.6732 | 0.7117 | 0.7933 | 5.45 |
| **Decision Tree** | 0.7293 | 0.7258 | 0.7259 | **0.7163** | 0.7211 | 0.7862 | 0.00 |
| **Naive Bayes** | 0.7146 | 0.7136 | **0.7636** | 0.6102 | 0.6784 | 0.7785 | 0.00 |

![Test Metrics Comparison](images/08_test_metrics_comparison.png)

### 3.3 Confusion Matrices

![Confusion Matrices](images/09_confusion_matrices.png)

### 3.4 ROC Curves

![ROC Curves](images/10_roc_curves.png)

### 3.5 ANN Training Curve
The `(64, 32)` ReLU MLP with Adam, L2 regularization (`alpha=1e-3`), and early stopping converged in `34` epochs.

![ANN Training Curve](images/11_ann_training_curve.png)

---

## 4. Feature Importance & Interpretability

### 4.1 Decision Tree Feature Importance & Rules
Impurity-based feature importance and a depth-3 interpretable tree (`0.7243` test accuracy) showing thresholds in clinical units.

![Decision Tree Feature Importance](images/12_dt_feature_importance.png)

![Interpretable Decision Tree](images/13_interpretable_decision_tree.png)

### 4.2 Model-Agnostic Permutation Importance
ROC-AUC drop when permuting each feature on a 2,500-patient test subsample (columns normalized to sum to 1).

![Permutation Importance Heatmap](images/14_permutation_importance.png)

---

## 5. Screening Threshold & System Architecture

### 5.1 Decision Threshold Trade-Off (`ANN (MLP)`)
Lowering the probability cutoff below `0.50` prioritizes recall (fewer missed CVD patients) for initial screening.

![Threshold Trade-Off](images/15_threshold_tradeoff.png)

### 5.2 Conceptual Healthcare Decision-Support Architecture
End-to-end screening workflow from EHR/vitals ingestion to clinician dashboard and drift monitoring.

![System Architecture](images/16_system_architecture.png)

---

## How to Run

1. Open [cardiovascular-disease.ipynb](cardiovascular-disease.ipynb) in Kaggle or Jupyter.
2. **On Kaggle:** Add Input → search *"Cardiovascular Disease dataset"* (`sulianova`) → **Run All** (no GPU or internet required).
3. **Locally:** Place `cardio_train.csv` in the repository directory and run all cells.

### Repository Contents
- `cardiovascular-disease.ipynb` — Full analysis, modeling, evaluation, and inference prototype.
- `images/` — All 16 visualizations exported from the notebook.
- `README.md` — Project overview and visual results summary.
