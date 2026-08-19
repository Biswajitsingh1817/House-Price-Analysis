"""
Generate exploratory data analysis figures for the House Prices dataset.
Run from the project root:
    python src/eda.py
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

sys.path.insert(0, "src")
from features import load_raw

sns.set_style("whitegrid")
FIG_DIR = "outputs/figures"


def main():
    train, test = load_raw("data")

    # 1. Target distribution: raw vs log-transformed
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(train["SalePrice"], kde=True, ax=axes[0], color="#4C72B0")
    axes[0].set_title(f"SalePrice (skew={train['SalePrice'].skew():.2f})")
    log_price = np.log1p(train["SalePrice"])
    sns.histplot(log_price, kde=True, ax=axes[1], color="#55A868")
    axes[1].set_title(f"log1p(SalePrice) (skew={log_price.skew():.2f})")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/target_distribution.png", dpi=110)
    plt.close()

    # 2. Missing values
    missing = train.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    missing_pct = (missing / len(train) * 100).round(1)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(x=missing_pct.values, y=missing_pct.index, ax=ax, color="#C44E52")
    ax.set_xlabel("% missing")
    ax.set_title("Missing values by column (train set)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/missing_values.png", dpi=110)
    plt.close()

    # 3. Correlation heatmap - top features correlated with SalePrice
    numeric = train.select_dtypes(include=[np.number])
    corr = numeric.corr()["SalePrice"].abs().sort_values(ascending=False)
    top_feats = corr.index[1:16]
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        numeric[list(top_feats) + ["SalePrice"]].corr(), annot=True, fmt=".2f",
        cmap="coolwarm", ax=ax, cbar_kws={"shrink": 0.8}, annot_kws={"size": 7},
    )
    ax.set_title("Correlation heatmap: top 15 numeric features vs SalePrice")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/correlation_heatmap.png", dpi=110)
    plt.close()

    # 4. Key scatter plots
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    pairs = [
        ("GrLivArea", "Above-ground living area vs price"),
        ("TotalBsmtSF", "Total basement SF vs price"),
        ("YearBuilt", "Year built vs price"),
        ("OverallQual", "Overall quality vs price"),
    ]
    for ax, (col, title) in zip(axes.flat, pairs):
        if col == "OverallQual":
            sns.boxplot(x=train[col], y=train["SalePrice"], ax=ax, color="#8172B2")
        else:
            ax.scatter(train[col], train["SalePrice"], alpha=0.4, s=14, color="#4C72B0")
            ax.set_xlabel(col)
            ax.set_ylabel("SalePrice")
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/key_relationships.png", dpi=110)
    plt.close()

    # 5. Neighborhood price spread
    fig, ax = plt.subplots(figsize=(12, 5))
    order = train.groupby("Neighborhood")["SalePrice"].median().sort_values().index
    sns.boxplot(x="Neighborhood", y="SalePrice", data=train, order=order, ax=ax, color="#64B5CD")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_title("SalePrice distribution by neighborhood")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/neighborhood_prices.png", dpi=110)
    plt.close()

    print("Saved 5 figures to", FIG_DIR)


if __name__ == "__main__":
    main()
