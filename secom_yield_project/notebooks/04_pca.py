"""
Phase 4 — Dimensionality Reduction (PCA)
==========================================
Reduces ~590 sensors to a handful of principal components, plots
cumulative variance explained, and visualizes pass/fail separation in
PC1-PC2 space. Expect messy separation — that's realistic for this
dataset and worth discussing honestly rather than hiding.

Run after 01_eda.py.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
FIG_DIR = OUT_DIR / "figures"

df = pd.read_pickle(OUT_DIR / "df_clean.pkl")
sensor_cols = [c for c in df.columns if c.startswith("sensor_")]

X = df[sensor_cols].values
y = df["label"].values

# ---------------------------------------------------------------------
# 1. Standardize (PCA is scale-sensitive — essential with mixed sensor units)
# ---------------------------------------------------------------------
X_scaled = StandardScaler().fit_transform(X)

# ---------------------------------------------------------------------
# 2. Fit PCA
# ---------------------------------------------------------------------
pca = PCA(n_components=min(50, X_scaled.shape[1]))
X_pca = pca.fit_transform(X_scaled)

cum_var = np.cumsum(pca.explained_variance_ratio_)
n_for_90 = np.argmax(cum_var >= 0.90) + 1
print(f"Components needed for 90% variance: {n_for_90}")
print(f"Variance explained by PC1, PC2: {pca.explained_variance_ratio_[0]:.2%}, {pca.explained_variance_ratio_[1]:.2%}")

# ---------------------------------------------------------------------
# 3. Scree plot
# ---------------------------------------------------------------------
plt.figure(figsize=(8, 4))
plt.plot(range(1, len(cum_var) + 1), cum_var, marker="o", markersize=3)
plt.axhline(0.90, color="red", linestyle="--", label="90% variance")
plt.axvline(n_for_90, color="red", linestyle=":")
plt.xlabel("Number of components")
plt.ylabel("Cumulative variance explained")
plt.title("PCA Scree Plot")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "pca_scree.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------
# 4. PC1 vs PC2 pass/fail scatter
# ---------------------------------------------------------------------
plt.figure(figsize=(7, 6))
plt.scatter(X_pca[y == 0, 0], X_pca[y == 0, 1], s=8, alpha=0.4, label="Pass")
plt.scatter(X_pca[y == 1, 0], X_pca[y == 1, 1], s=14, alpha=0.8, label="Fail", color="red")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
plt.title("PC1 vs PC2 — Pass/Fail Separation")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "pca_scatter.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------
# 5. Save reduced features for modeling phase
# ---------------------------------------------------------------------
pca_cols = [f"PC{i+1}" for i in range(n_for_90)]
df_pca = pd.DataFrame(X_pca[:, :n_for_90], columns=pca_cols)
df_pca["label"] = y
df_pca.to_pickle(OUT_DIR / "df_pca.pkl")

print(f"\nSaved {n_for_90}-component PCA dataset -> outputs/df_pca.pkl")
print(f"Figures saved to {FIG_DIR}")
