# ML Ensemble Methods

A collection of step-by-step Python implementations demonstrating core **Ensemble Learning** techniques in `scikit-learn` across both **classification** (Breast Cancer dataset) and **regression** (California Housing dataset) tasks.

## Project Structure

```text
ml-ensemble-classifiers/
├── breast_cancer.csv                           # Classification dataset
├── california_housing.csv                      # Regression dataset
├── unsebal_breastCancer_bagging.py             # Bagging Classifier (Decision Tree base)
├── unsebal_breastCancer_boosting.py            # AdaBoost Classifier (Sequential Boosting)
├── unsebal_breastCancer_randomforest.py        # Random Forest Classifier
├── unsebal_breastCancer_voating_heard.py       # Hard Voting Classifier
├── unsebal_breastCancer_voating_soaft.py       # Soft Voting Classifier
├── ensemble_californiaHousing_bagging.py       # Bagging Regressor (Decision Tree base)
├── ensemble_californiaHousing_boosting.py      # Gradient Boosting Regressor
└── README.md
```

## Overview of Scripts

### Classification (Breast Cancer Dataset)

| File | Ensemble Technique | Models Used | How It Works |
| :--- | :--- | :--- | :--- |
| `unsebal_breastCancer_bagging.py` | **Bagging** | `DecisionTreeClassifier` (×10) | Trains multiple copies of a decision tree in parallel on bootstrap subsets of the training set to reduce variance. |
| `unsebal_breastCancer_boosting.py` | **AdaBoost** | `AdaBoostClassifier` (50 estimators) | Trains weak learners sequentially, increasing weights on misclassified samples so later models focus on harder cases. |
| `unsebal_breastCancer_randomforest.py` | **Random Forest** | 10 Decision Trees | Trains multiple decision trees on random data samples and feature subsets, then averages their predictions. |
| `unsebal_breastCancer_voating_heard.py` | **Hard Voting** | Logistic Regression, Decision Tree, KNN | Combines different algorithms and selects the final class based on majority vote. |
| `unsebal_breastCancer_voating_soaft.py` | **Soft Voting** | Logistic Regression, Decision Tree, KNN | Averages predicted class probabilities (`predict_proba`) across all models and picks the highest-probability class. |

### Regression (California Housing Dataset)

| File | Ensemble Technique | Models Used | How It Works |
| :--- | :--- | :--- | :--- |
| `ensemble_californiaHousing_bagging.py` | **Bagging Regressor** | `DecisionTreeRegressor` (×10) | Trains 10 regression trees in parallel on random bootstrap subsets and averages their continuous predictions. |
| `ensemble_californiaHousing_boosting.py` | **Gradient Boosting** | `GradientBoostingRegressor` (100 trees, depth 3) | Builds regression trees sequentially, where each new tree fits the residual errors left by the previous trees. |

## Machine Learning Pipeline

All scripts follow a structured workflow:
1. **Load Data:** Reads the CSV dataset using `pandas`.
2. **Feature/Target Split:** Separates input features (`X`) from the `target` column (`Y`).
3. **Train-Test Split:** Splits data into 80% training and 20% testing sets (`random_state=42`).
4. **Feature Scaling (Classification):** Applies `StandardScaler` (`fit_transform` on train, `transform` on test to prevent data leakage).
5. **Model Initialization:** Configures the ensemble model and base estimators.
6. **Training:** Fits the ensemble on `X_train` and `Y_train`.
7. **Prediction:** Generates predictions on `X_test`.
8. **Evaluation:** Outputs Accuracy and Confusion Matrix for classification, or Mean Squared Error (`MSE`) and `R²` score for regression.

## Getting Started

### Prerequisites
Install the required Python libraries:
```bash
pip install pandas scikit-learn
```

### Running a Script
Make sure the CSV datasets are in the root directory, then run any script:
```bash
python ensemble_californiaHousing_boosting.py
```

## Sample Results & Model Performance

### Dataset Summary (Breast Cancer)
* **Total Records:** 569 rows × 31 columns
* **Feature Matrix (`X`):** `(569, 30)`
* **Target Vector (`Y`):** `(569,)`
* **Train / Test Split:** 455 training samples (80%) / 114 test samples (20%)

### Random Forest Benchmark (`unsebal_breastCancer_randomforest.py`)
* **Test Accuracy:** **95.61%** (`0.9561`)
* **Confusion Matrix:**
  ```text
  [[40  3]
   [ 2 69]]
  ```
  * **True Negatives (Class 0):** 40
  * **True Positives (Class 1):** 69
  * **False Positives:** 3
  * **False Negatives:** 2
