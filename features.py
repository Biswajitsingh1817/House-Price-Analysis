"""
Feature engineering and preprocessing for the Ames Housing / House Prices dataset.

This module is intentionally written as plain, readable pandas/numpy code
(no black-box pipeline objects) so it's easy to follow in a portfolio project.
"""
import numpy as np
import pandas as pd
from scipy.stats import skew

# ---------------------------------------------------------------------------
# Column groups, derived from data_description.txt
# ---------------------------------------------------------------------------

# For these columns, NA in the raw data is a *real category* ("does not have
# this feature"), not a missing value -> fill with the string "None".
NONE_COLS = [
    "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
    "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    "MasVnrType",
]

# For these numeric columns, NA means "0 of this thing" (e.g. no garage -> 0 cars)
ZERO_COLS = [
    "GarageYrBlt", "GarageArea", "GarageCars",
    "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
    "BsmtFullBath", "BsmtHalfBath", "MasVnrArea",
]

# Ordinal quality/condition scales -> map to integers so the model can use
# the natural ordering instead of treating them as unordered categories.
QUAL_MAP = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0}
QUAL_COLS = [
    "ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
    "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC",
]

BSMT_EXPOSURE_MAP = {"Gd": 4, "Av": 3, "Mn": 2, "No": 1, "None": 0}
BSMT_FIN_MAP = {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1, "None": 0}
GARAGE_FINISH_MAP = {"Fin": 3, "RFn": 2, "Unf": 1, "None": 0}
FENCE_MAP = {"GdPrv": 4, "MnPrv": 3, "GdWo": 2, "MnWw": 1, "None": 0}
LOT_SHAPE_MAP = {"Reg": 3, "IR1": 2, "IR2": 1, "IR3": 0}
UTILITIES_MAP = {"AllPub": 3, "NoSewr": 2, "NoSeWa": 1, "ELO": 0}
FUNCTIONAL_MAP = {
    "Typ": 7, "Min1": 6, "Min2": 5, "Mod": 4,
    "Maj1": 3, "Maj2": 2, "Sev": 1, "Sal": 0,
}


def load_raw(data_dir="data"):
    train = pd.read_csv(f"{data_dir}/train.csv")
    test = pd.read_csv(f"{data_dir}/test.csv")
    return train, test


def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for col in NONE_COLS:
        df[col] = df[col].fillna("None")

    for col in ZERO_COLS:
        df[col] = df[col].fillna(0)

    # LotFrontage: houses in the same neighborhood tend to have similar
    # frontage, so impute with the neighborhood median rather than the
    # global median.
    df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"].transform(
        lambda s: s.fillna(s.median())
    )
    df["LotFrontage"] = df["LotFrontage"].fillna(df["LotFrontage"].median())

    # A handful of categorical columns have only 1-2 missing values in the
    # whole dataset -> fill with the mode.
    mode_fill_cols = [
        "MSZoning", "Electrical", "KitchenQual", "Exterior1st", "Exterior2nd",
        "SaleType", "Functional", "Utilities",
    ]
    for col in mode_fill_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])

    return df


def encode_ordinals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in QUAL_COLS:
        df[col] = df[col].map(QUAL_MAP)
    df["BsmtExposure"] = df["BsmtExposure"].map(BSMT_EXPOSURE_MAP)
    df["BsmtFinType1"] = df["BsmtFinType1"].map(BSMT_FIN_MAP)
    df["BsmtFinType2"] = df["BsmtFinType2"].map(BSMT_FIN_MAP)
    df["GarageFinish"] = df["GarageFinish"].map(GARAGE_FINISH_MAP)
    df["Fence"] = df["Fence"].map(FENCE_MAP)
    df["LotShape"] = df["LotShape"].map(LOT_SHAPE_MAP)
    df["Utilities"] = df["Utilities"].map(UTILITIES_MAP)
    df["Functional"] = df["Functional"].map(FUNCTIONAL_MAP)
    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
    df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
    df["GarageAge"] = (df["YrSold"] - df["GarageYrBlt"]).clip(lower=0).fillna(0)
    df["WasRemodeled"] = (df["YearBuilt"] != df["YearRemodAdd"]).astype(int)
    df["IsNew"] = (df["YrSold"] == df["YearBuilt"]).astype(int)

    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["TotalPorchSF"] = (
        df["OpenPorchSF"] + df["EnclosedPorch"] + df["3SsnPorch"] + df["ScreenPorch"]
    )
    df["TotalBath"] = (
        df["FullBath"] + 0.5 * df["HalfBath"]
        + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"]
    )
    df["HasPool"] = (df["PoolArea"] > 0).astype(int)
    df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
    df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
    df["HasBsmt"] = (df["TotalBsmtSF"] > 0).astype(int)
    df["Has2ndFlr"] = (df["2ndFlrSF"] > 0).astype(int)

    df["OverallQual_x_GrLivArea"] = df["OverallQual"] * df["GrLivArea"]
    df["OverallQual_x_TotalSF"] = df["OverallQual"] * df["TotalSF"]
    df["Qual_x_Cond"] = df["OverallQual"] * df["OverallCond"]

    # MSSubClass is numerically coded but is really a category (dwelling type)
    df["MSSubClass"] = df["MSSubClass"].astype(str)
    # Same for month sold - treat as categorical (seasonality, not a magnitude)
    df["MoSold"] = df["MoSold"].astype(str)

    return df


def fix_skew(df: pd.DataFrame, numeric_cols, skew_threshold=0.75):
    """Log1p-transform numeric columns whose skew exceeds the threshold."""
    df = df.copy()
    skews = df[numeric_cols].apply(lambda x: skew(x.dropna()))
    skewed_cols = skews[abs(skews) > skew_threshold].index
    for col in skewed_cols:
        df[col] = np.log1p(df[col].clip(lower=0))
    return df, list(skewed_cols)


def build_feature_matrix(train_raw: pd.DataFrame, test_raw: pd.DataFrame):
    """Full pipeline: returns (X_train, y_train_log, X_test, test_ids)."""
    test_ids = test_raw["Id"].copy()
    y = np.log1p(train_raw["SalePrice"].values)

    train = train_raw.drop(columns=["SalePrice"])
    combined = pd.concat([train, test_raw], axis=0, ignore_index=True)
    combined = combined.drop(columns=["Id"])

    combined = fill_missing(combined)
    combined = encode_ordinals(combined)
    combined = add_engineered_features(combined)

    numeric_cols = combined.select_dtypes(include=[np.number]).columns.tolist()
    combined, skewed_cols = fix_skew(combined, numeric_cols)

    combined = pd.get_dummies(combined, drop_first=True)

    n_train = len(train)
    X_train = combined.iloc[:n_train, :].reset_index(drop=True)
    X_test = combined.iloc[n_train:, :].reset_index(drop=True)

    return X_train, y, X_test, test_ids, skewed_cols
