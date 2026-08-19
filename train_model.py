"""
Train and compare several regression models for the House Prices dataset,
build a blended ensemble, and report cross-validated RMSE on log(SalePrice)
(this matches the Kaggle competition's evaluation metric).

Run from the project root:
    python src/train_model.py
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import RobustScaler

sys.path.insert(0, "src")
from features import build_feature_matrix, load_raw

RANDOM_STATE = 42
N_FOLDS = 5


def rmse_cv(model, X, y, kf):
    scores = -cross_val_score(model, X, y, scoring="neg_root_mean_squared_error", cv=kf)
    return scores


def main():
    print("Loading data...")
    train_raw, test_raw = load_raw("data")
    X_train, y, X_test, test_ids, skewed_cols = build_feature_matrix(train_raw, test_raw)
    print(f"  Skew-corrected (log1p) {len(skewed_cols)} numeric columns")
    print(f"  X_train: {X_train.shape}, X_test: {X_test.shape}")

    # Remove the two well-known GrLivArea outliers documented by the dataset
    # author (very large houses sold cheaply) - they distort linear models.
    outliers = train_raw.index[
        (train_raw["GrLivArea"] > 4000) & (train_raw["SalePrice"] < 300000)
    ]
    print(f"  Dropping {len(outliers)} known outlier rows")
    keep_mask = ~X_train.index.isin(outliers)
    X_train = X_train.loc[keep_mask].reset_index(drop=True)
    y = y[keep_mask]

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    models = {
        "Ridge": Ridge(alpha=10.0, random_state=RANDOM_STATE),
        "Lasso": Lasso(alpha=0.0005, random_state=RANDOM_STATE, max_iter=50000),
        "ElasticNet": ElasticNet(alpha=0.0005, l1_ratio=0.5, random_state=RANDOM_STATE, max_iter=50000),
        "RandomForest": RandomForestRegressor(
            n_estimators=400, max_depth=None, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=600, learning_rate=0.03, max_depth=3,
            subsample=0.8, random_state=RANDOM_STATE,
        ),
    }

    results = {}
    fitted = {}
    print("\nCross-validated RMSE (log scale), 5-fold:")
    for name, model in models.items():
        t0 = time.time()
        X_in = X_train_scaled if name in ("Ridge", "Lasso", "ElasticNet") else X_train.values
        scores = rmse_cv(model, X_in, y, kf)
        results[name] = {"mean": scores.mean(), "std": scores.std()}
        print(f"  {name:<18} {scores.mean():.5f}  (+/- {scores.std():.5f})   [{time.time()-t0:.1f}s]")
        model.fit(X_in, y)
        fitted[name] = model

    # ------------------------------------------------------------------
    # Blend: average of the best linear model and best tree model tends
    # to beat either alone, since they make different kinds of errors.
    # ------------------------------------------------------------------
    def blend_predict(X_raw, X_scaled):
        pred_lasso = fitted["Lasso"].predict(X_scaled)
        pred_ridge = fitted["Ridge"].predict(X_scaled)
        pred_enet = fitted["ElasticNet"].predict(X_scaled)
        pred_gbr = fitted["GradientBoosting"].predict(X_raw.values)
        pred_rf = fitted["RandomForest"].predict(X_raw.values)
        linear_avg = (pred_lasso + pred_ridge + pred_enet) / 3
        tree_avg = (pred_gbr + pred_rf) / 2
        return 0.6 * linear_avg + 0.4 * tree_avg

    # Evaluate the blend with the same CV folds for a fair comparison
    blend_scores = []
    for tr_idx, va_idx in kf.split(X_train):
        X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        sc = RobustScaler().fit(X_tr)
        X_tr_s, X_va_s = sc.transform(X_tr), sc.transform(X_va)

        fold_models = {
            "Lasso": Lasso(alpha=0.0005, random_state=RANDOM_STATE, max_iter=50000).fit(X_tr_s, y_tr),
            "Ridge": Ridge(alpha=10.0, random_state=RANDOM_STATE).fit(X_tr_s, y_tr),
            "ElasticNet": ElasticNet(alpha=0.0005, l1_ratio=0.5, random_state=RANDOM_STATE, max_iter=50000).fit(X_tr_s, y_tr),
            "GradientBoosting": GradientBoostingRegressor(
                n_estimators=600, learning_rate=0.03, max_depth=3, subsample=0.8,
                random_state=RANDOM_STATE).fit(X_tr.values, y_tr),
            "RandomForest": RandomForestRegressor(
                n_estimators=400, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
            ).fit(X_tr.values, y_tr),
        }
        pred = (
            0.6 * (fold_models["Lasso"].predict(X_va_s) + fold_models["Ridge"].predict(X_va_s) + fold_models["ElasticNet"].predict(X_va_s)) / 3
            + 0.4 * (fold_models["GradientBoosting"].predict(X_va.values) + fold_models["RandomForest"].predict(X_va.values)) / 2
        )
        blend_scores.append(np.sqrt(np.mean((pred - y_va) ** 2)))

    blend_scores = np.array(blend_scores)
    results["Blend (0.6 linear + 0.4 tree)"] = {"mean": blend_scores.mean(), "std": blend_scores.std()}
    print(f"  {'Blend':<18} {blend_scores.mean():.5f}  (+/- {blend_scores.std():.5f})")

    # ------------------------------------------------------------------
    # Final predictions on the real test set, using models fit on all data
    # ------------------------------------------------------------------
    final_pred_log = blend_predict(X_test, X_test_scaled)
    final_pred = np.expm1(final_pred_log)

    submission = pd.DataFrame({"Id": test_ids, "SalePrice": final_pred})
    submission.to_csv("outputs/submission.csv", index=False)
    print("\nSaved outputs/submission.csv")
    print(submission.head())

    with open("outputs/cv_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved outputs/cv_results.json")

    # Feature importance from the gradient boosting model
    importances = pd.Series(
        fitted["GradientBoosting"].feature_importances_, index=X_train.columns
    ).sort_values(ascending=False)
    importances.head(25).to_csv("outputs/top_feature_importances.csv")
    print("Saved outputs/top_feature_importances.csv")


if __name__ == "__main__":
    main()
