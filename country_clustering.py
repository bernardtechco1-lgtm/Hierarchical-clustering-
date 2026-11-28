"""
Which countries are alike? Hierarchical clustering of country development data
-------------------------------------------------------------------------------
Problem: An international NGO (HELP International) has limited funds and must
decide which countries most need aid. Hierarchical clustering groups the 167
countries into development tiers and shows which countries resemble each other.

Dataset: Kaggle "Unsupervised Learning on Country Data" (Country-data.csv)
https://www.kaggle.com/datasets/rohan0301/unsupervised-learning-on-country-data
Place Country-data.csv inside the 'data' folder.

Columns: country, child_mort, exports, health, imports, income, inflation,
         life_expec, total_fer, gdpp

Install:  pip install numpy pandas scikit-learn scipy matplotlib
Run:      python country_clustering.py
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "data" / "Country-data.csv"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)
FOCUS_COUNTRY = "Nigeria"          # change to any country in the data
FEATURES = ["child_mort", "exports", "health", "imports", "income",
            "inflation", "life_expec", "total_fer", "gdpp"]
SKEWED = ["child_mort", "income", "inflation", "gdpp"]  # log-transform these


# 1. LOAD -------------------------------------------------------------------
def load_data():
    try:
        df = pd.read_csv(CSV_PATH)
    except FileNotFoundError:
        sys.exit(f"Could not find '{CSV_PATH}'. Download it from Kaggle "
                 "(link at top of file) and put it in the data/ folder.")
    missing = [c for c in ["country"] + FEATURES if c not in df.columns]
    if missing:
        sys.exit(f"Missing columns: {missing}")
    print(f"{len(df)} countries loaded.\n")
    return df


# 2. PREPARE ----------------------------------------------------------------
def prepare(df):
    """Log-transform skewed columns (income and gdpp span huge ranges), then scale."""
    X = df[FEATURES].copy()
    for col in SKEWED:
        X[col] = np.log1p(X[col].clip(lower=0) if col == "inflation" else X[col])
    return StandardScaler().fit_transform(X)


# 3. DENDROGRAM -------------------------------------------------------------
def plot_dendrogram(X, labels, path=OUT_DIR / "dendrogram.png"):
    Z = linkage(X, method="ward")
    plt.figure(figsize=(8, 24))
    dendrogram(Z, labels=labels, orientation="left", leaf_font_size=6)
    plt.title("Country Dendrogram (Ward linkage)")
    plt.xlabel("Distance")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
    print(f"Saved {Path(path).name}")


# 4. PICK K -----------------------------------------------------------------
def best_k(X, k_range=range(3, 9)):  # at least 3 tiers is more useful than 2
    scores = {}
    for k in k_range:
        lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
        scores[k] = silhouette_score(X, lab)
        print(f"  k={k}: silhouette = {scores[k]:.3f}")
    return max(scores, key=scores.get)


# 5. NAME CLUSTERS BY DEVELOPMENT LEVEL ---------------------------------------
def rank_clusters(df):
    """Rank clusters from most to least in need, using child mortality
    (higher = worse) and income (lower = worse)."""
    g = df.groupby("cluster")[["child_mort", "income"]].mean()
    need = g["child_mort"].rank() + g["income"].rank(ascending=False)
    order = need.sort_values(ascending=False).index.tolist()
    k = len(order)
    return {c: f"Tier {i + 1}" + (" (highest need)" if i == 0 else
                                  " (most developed)" if i == k - 1 else "")
            for i, c in enumerate(order)}


# 6. PLOT -------------------------------------------------------------------
def plot_pca(X, df, path=OUT_DIR / "clusters_pca.png"):
    pcs = PCA(n_components=2, random_state=0).fit_transform(X)
    plt.figure(figsize=(9, 7))
    for tier in df["tier"].unique():
        m = (df["tier"] == tier).values
        plt.scatter(pcs[m, 0], pcs[m, 1], label=tier, s=40, edgecolor="k", linewidth=0.3)
    f = (df["country"] == FOCUS_COUNTRY).values
    if f.any():
        plt.scatter(pcs[f, 0], pcs[f, 1], s=250, facecolors="none",
                    edgecolors="red", linewidths=2)
        plt.annotate(FOCUS_COUNTRY, pcs[f][0], xytext=(8, 8),
                     textcoords="offset points", color="red", weight="bold")
    plt.title("Countries grouped by development profile (PCA view)")
    plt.xlabel("Principal component 1")
    plt.ylabel("Principal component 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {Path(path).name}")


def closest_peers(X, df, country, n=5):
    idx = df.index[df["country"] == country]
    if len(idx) == 0:
        return None
    d = np.linalg.norm(X - X[idx[0]], axis=1)
    order = np.argsort(d)[1:n + 1]
    return df.loc[order, "country"].tolist()


def main():
    df = load_data()
    X = prepare(df)

    plot_dendrogram(X, df["country"].tolist())

    print("Silhouette scores:")
    k = best_k(X)
    print(f"Best number of clusters: {k}\n")

    df["cluster"] = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    df["tier"] = df["cluster"].map(rank_clusters(df))

    print("Tier profiles (average values):")
    prof = df.groupby("tier")[FEATURES].mean().round(1)
    prof.insert(0, "countries", df.groupby("tier").size())
    print(prof.sort_values("child_mort", ascending=False), "\n")

    for tier, grp in df.groupby("tier"):
        print(f"{tier} ({len(grp)}): {', '.join(grp['country'].head(12))}"
              f"{' ...' if len(grp) > 12 else ''}")

    row = df[df["country"] == FOCUS_COUNTRY]
    if not row.empty:
        print(f"\n{FOCUS_COUNTRY} is in tier: {row['tier'].iloc[0]}")
        print(f"Most similar countries: {', '.join(closest_peers(X, df, FOCUS_COUNTRY))}")

    plot_pca(X, df)
    df.drop(columns="cluster").to_csv(OUT_DIR / "country_tiers.csv", index=False)
    print("Saved country_tiers.csv")


if __name__ == "__main__":
    main()