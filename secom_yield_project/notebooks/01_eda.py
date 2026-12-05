"""
Phase 1 — EDA & Data Cleaning
=============================
Loads raw SECOM data, audits missingness, drops near-constant sensors,
visualizes class imbalance, and saves a cleaned dataframe for downstream
phases.

Run from the project root:
    python notebooks/01_eda.py
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------
# secom.data: whitespace-separated, no header, 590 sensor columns
# secom_labels.data: two whitespace-separated columns: label, timestamp
X = pd.read_csv(DATA_DIR / "secom.data", sep=r"\s+", header=None)
X.columns = [f"sensor_{i}" for i in range(X.shape[1])]

labels = pd.read_csv(
    DATA_DIR / "secom_labels.data",
    sep=r"\s+",
    header=None,
    names=["label", "timestamp"],
)

df = X.copy()
df["label"] = labels["label"].map({-1: 0, 1: 1})  # 0 = pass, 1 = fail
df["timestamp"] = pd.to_datetime(labels["timestamp"], errors="coerce")

print(f"Loaded {df.shape[0]} rows, {X.shape[1]} sensor columns")

# ---------------------------------------------------------------------
# 2. Class balance
# ---------------------------------------------------------------------
class_counts = df["label"].value_counts()
fail_rate = class_counts.get(1, 0) / len(df)
print(f"Fail rate: {fail_rate:.2%}")

plt.figure(figsize=(5, 4))
sns.countplot(x="label", data=df)
plt.xticks([0, 1], ["Pass", "Fail"])
plt.title(f"Class balance (fail rate = {fail_rate:.2%})")
plt.tight_layout()
plt.savefig(FIG_DIR / "class_balance.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------
# 3. Missingness audit
# ---------------------------------------------------------------------
missing_frac = X.isna().mean().sort_values(ascending=False)
print("\nTop 10 most-missing sensors:")
print(missing_frac.head(10))

# Drop columns missing above threshold — tune this, 55% is a reasonable start
MISSING_THRESHOLD = 0.55
high_missing_cols = missing_frac[missing_frac > MISSING_THRESHOLD].index.tolist()
print(f"\nDropping {len(high_missing_cols)} columns with >{MISSING_THRESHOLD:.0%} missing")

df_clean = df.drop(columns=high_missing_cols)

plt.figure(figsize=(8, 4))
missing_frac.plot(kind="hist", bins=40)
plt.axvline(MISSING_THRESHOLD, color="red", linestyle="--", label=f"{MISSING_THRESHOLD:.0%} cutoff")
plt.xlabel("Fraction missing")
plt.title("Sensor missingness distribution")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "missingness_hist.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------
# 4. Near-zero variance columns
# ---------------------------------------------------------------------
sensor_cols = [c for c in df_clean.columns if c.startswith("sensor_")]
variances = df_clean[sensor_cols].var(skipna=True)
near_zero_var_cols = variances[variances < 1e-6].index.tolist()
print(f"Dropping {len(near_zero_var_cols)} near-zero-variance columns")

df_clean = df_clean.drop(columns=near_zero_var_cols)
sensor_cols = [c for c in df_clean.columns if c.startswith("sensor_")]

# ---------------------------------------------------------------------
# 5. Impute remaining missing values (median — robust to outliers/skew,
#    common first choice for sensor data before you try anything fancier)
# ---------------------------------------------------------------------
df_clean[sensor_cols] = df_clean[sensor_cols].fillna(df_clean[sensor_cols].median())

# ---------------------------------------------------------------------
# 6. Correlation heatmap (sample of columns — 590 is unreadable raw)
# ---------------------------------------------------------------------
sample_cols = np.random.RandomState(42).choice(sensor_cols, size=min(40, len(sensor_cols)), replace=False)
plt.figure(figsize=(12, 10))
sns.heatmap(df_clean[sample_cols].corr(), cmap="coolwarm", center=0)
plt.title("Correlation heatmap (random 40-sensor sample)")
plt.tight_layout()
plt.savefig(FIG_DIR / "correlation_heatmap.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------
# 7. Save cleaned data for downstream phases
# ---------------------------------------------------------------------
df_clean.to_pickle(OUT_DIR / "df_clean.pkl")
print(f"\nSaved cleaned dataframe: {df_clean.shape} -> outputs/df_clean.pkl")
print(f"Sensor columns remaining: {len(sensor_cols)}")
