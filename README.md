# Telco Customer Churn Prediction

A machine learning project predicting customer churn for a telecom company using the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle.

## Dataset

- **Source:** IBM Sample Data / Kaggle
- **Size:** 7,043 customers, 21 features
- **Target:** Churn (Yes/No) — 26.6% churn rate
- **Features:** Demographics, service subscriptions, contract type, billing information

## Approach

1. **Data Cleaning** — converted `TotalCharges` to numeric, dropped 11 rows with missing values
2. **Feature Encoding** — binary and categorical mapping for all text features
3. **Modeling** — compared six classifiers:
   - Logistic Regression
   - K-Nearest Neighbors
   - Support Vector Machine
   - Decision Tree
   - Random Forest
   - XGBoost / CatBoost
4. **Tuning** — GridSearchCV on Random Forest

## Results

| Model | Test Accuracy |
|-------|--------------|
| Baseline (majority class) | 72.4% |
| Random Forest (tuned) | **85.6%** |

**Best hyperparameters:** `max_depth=10`, `min_samples_leaf=4`, `min_samples_split=5`, `n_estimators=100`

**Top features by importance:**
1. Contract type — 42.1%
2. Internet service — 14.4%
3. Online security — 7.6%

## Usage

Open `model.ipynb` in Jupyter and run all cells. Requires:

```
pip install pandas numpy scikit-learn xgboost catboost matplotlib seaborn
```
