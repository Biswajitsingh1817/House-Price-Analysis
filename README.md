# 🏠 House Prices: Advanced Regression Techniques

An end-to-end machine learning project that predicts residential home sale
prices in Ames, Iowa, using the [Kaggle House Prices: Advanced Regression
Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
dataset (1,460 training homes, 79 explanatory variables).

The project covers the full workflow you'd use on a real tabular ML
problem: exploratory data analysis, principled missing-value handling,
domain-driven feature engineering, cross-validated model comparison, and a
blended ensemble for the final prediction.

## Results

5-fold cross-validated RMSE on `log(SalePrice)` — the same metric Kaggle
uses to score submissions:

| Model                          | CV RMSE (log) |
|---------------------------------|:---:|
| Random Forest                  | 0.1335 |
| Gradient Boosting               | 0.1176 |
| Ridge Regression                | 0.1152 |
| ElasticNet                      | 0.1145 |
| Lasso Regression                 | 0.1140 |
| **Blend (0.6 linear + 0.4 tree)** | **0.1116** |

The blended ensemble of regularized linear models and tree ensembles beats
every individual model, since the two families make partly uncorrelated
errors.

## Project structure

```
.
├── data/                          # raw Kaggle CSVs + column descriptions
│   ├── train.csv
│   ├── test.csv
│   ├── sample_submission.csv
│   └── data_description.txt
├── notebooks/
│   └── house_price_prediction.ipynb   # full walkthrough with EDA plots & results
├── src/
│   ├── features.py                # missing-value handling + feature engineering
│   ├── eda.py                     # generates all EDA figures
│   ├── train_model.py             # trains/compares models, builds the blend, writes submission
│   └── predict.py                 # entry point to reproduce the final submission
├── outputs/
│   ├── figures/                   # saved EDA charts
│   ├── submission.csv             # final Kaggle-format predictions
│   ├── cv_results.json            # cross-validation scores per model
│   └── top_feature_importances.csv
├── requirements.txt
└── README.md
```

## How to run it

```bash
git clone <this-repo-url>
cd house-price-prediction
pip install -r requirements.txt

# Regenerate the EDA charts
python src/eda.py

# Train, compare models, and produce outputs/submission.csv
python src/train_model.py

# Or explore interactively:
jupyter notebook notebooks/house_price_prediction.ipynb
```

## Approach

**1. Exploratory data analysis** (`src/eda.py`, notebook sections 1-3)
`SalePrice` is right-skewed, so the target is modeled as `log1p(SalePrice)`.
About 20 columns have "missing" values, but most aren't actually missing —
`data_description.txt` clarifies that `NA` in fields like `PoolQC` or
`GarageType` means the house simply doesn't have that feature.
`OverallQual`, `GrLivArea`, and `TotalBsmtSF` show the strongest
correlation with price.

**2. Feature engineering** (`src/features.py`)
- "NA-means-none" categoricals → filled with `"None"`; "NA-means-zero"
  numerics → filled with `0`
- `LotFrontage` imputed with the **neighborhood** median, not the global one
- Ordinal quality columns (`ExterQual`, `KitchenQual`, `BsmtExposure`, …)
  mapped to integers so models can use their natural ordering instead of
  treating them as unordered categories
- Engineered features: `TotalSF`, `HouseAge`, `RemodAge`, `TotalBath`,
  `TotalPorchSF`, quality × size interaction terms, and boolean flags
  (`HasPool`, `HasGarage`, `HasFireplace`, …)
- Skewed numeric columns log-transformed; remaining categoricals one-hot
  encoded
- Two documented `GrLivArea` outliers (very large homes sold at unusually
  low prices) dropped before fitting

**3. Modeling** (`src/train_model.py`)
Compared five models with 5-fold cross-validation: Ridge, Lasso,
ElasticNet, Random Forest, and Gradient Boosting. Final predictions come
from a weighted blend (`0.6 × average of linear models + 0.4 × average of
tree models`), which outperforms any single model on cross-validation.

## Possible extensions

- Stacking with a learned meta-model instead of a fixed blend weight
- Target encoding for high-cardinality categoricals like `Neighborhood`
- Hyperparameter search with XGBoost/LightGBM for a further boost
- SHAP values for per-prediction explainability

## Dataset credit

Data and problem description from the Kaggle competition *House Prices:
Advanced Regression Techniques*, compiled by Dean De Cock for use in data
science education.
