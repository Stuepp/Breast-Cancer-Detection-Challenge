# Breast Cancer Detection — KNN Classification

Binary classification study predicting benign vs. malignant breast tumors using K-Nearest Neighbors (`KNeighborsClassifier`), hyperparameter tuning with 5-fold cross-validation (`GridSearchCV`), and feature selection via permutation importance.

## Approach
1. **Exploratory Analysis & Class Balance:** Inspected the imbalanced class distribution (~63% Benign / ~37% Malignant) and chose **Sensitivity (Recall)** as the primary optimization metric to minimize false negatives.
2. **Model Tuning (`GridSearchCV`):** Evaluated KNN inside a `StandardScaler` pipeline using 5-fold cross-validation (`80/20` train/test split), optimizing for sensitivity while tracking specificity, precision, F1-score, ROC-AUC, and PR-AUC.
3. **Feature Selection (`permutation_importance`):** Identified and removed low-impact/noisy features (`concave points_worst`, `smoothness_se`, `concavity_mean`, `perimeter_se`, `area_se`, `radius_se`), then re-trained and evaluated against `DummyClassifier` baselines.

## Results (Test Set)

| Model | Accuracy | Sensitivity (Recall) | Specificity | Precision | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Majority Class)** | `0.6316` | `0.0000` | — | `0.0000` | `0.0000` |
| **KNN (GridSearchCV)** | `0.9474` | `0.9286` | `0.9583` | `0.9286` | `0.9286` |
| **KNN + Permutation Feature Filtering** | `0.9649` | `0.9524` | `0.9722` | `0.9524` | `0.9524` |

## Tech Stack
- Python, Jupyter Notebook
- `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`

## Running Locally
```bash
git clone https://github.com/Stuepp/Breast-Cancer-Detection-Challenge.git
cd Breast-Cancer-Detection-Challenge
jupyter notebook Breast-Cancer-Detection.ipynb
```
