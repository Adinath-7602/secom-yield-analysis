"""
Phase 5 — Classification Modeling
====================================
Predicts pass/fail from raw (cleaned) sensor features. Given the severe
class imbalance (~6.6% fail), accuracy is a bad metric — this script
reports precision/recall/F1/ROC-AUC and handles imbalance via class
weighting (simplest, easiest to justify in an interview).

Run after 01_eda.py.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    RocCurveDisplay,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
FIG_DIR = OUT_DIR / "figures"

df = pd.read_pickle(OUT_DIR / "df_clean.pkl")
sensor_cols = [c for c in df.columns if c.startswith("sensor_")]

X = df[sensor_cols].values
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

# ---------------------------------------------------------------------
# 1. Baseline — Logistic Regression with class weighting
# ---------------------------------------------------------------------
logreg = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)
logreg.fit(X_train_s, y_train)
y_pred_lr = logreg.predict(X_test_s)
y_proba_lr = logreg.predict_proba(X_test_s)[:, 1]

print("=== Logistic Regression (class-weighted) ===")
print(classification_report(y_test, y_pred_lr, target_names=["Pass", "Fail"]))
print(f"ROC-AUC: {roc_auc_score(y_test, y_proba_lr):.3f}")

# ---------------------------------------------------------------------
# 2. Random Forest with class weighting
# ---------------------------------------------------------------------
rf = RandomForestClassifier(
    n_estimators=300, class_weight="balanced", max_depth=10, random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)  # tree models don't need scaling
y_pred_rf = rf.predict(X_test)
y_proba_rf = rf.predict_proba(X_test)[:, 1]

print("\n=== Random Forest (class-weighted) ===")
print(classification_report(y_test, y_pred_rf, target_names=["Pass", "Fail"]))
print(f"ROC-AUC: {roc_auc_score(y_test, y_proba_rf):.3f}")

# ---------------------------------------------------------------------
# 3. ROC curves — both models
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 6))
RocCurveDisplay.from_predictions(y_test, y_proba_lr, name="Logistic Regression", ax=ax)
RocCurveDisplay.from_predictions(y_test, y_proba_rf, name="Random Forest", ax=ax)
ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
ax.set_title("ROC Curves — Failure Detection")
plt.tight_layout()
plt.savefig(FIG_DIR / "roc_curves.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------
# 4. Confusion matrix — Random Forest
# ---------------------------------------------------------------------
cm = confusion_matrix(y_test, y_pred_rf)
disp = ConfusionMatrixDisplay(cm, display_labels=["Pass", "Fail"])
disp.plot(cmap="Blues")
plt.title("Random Forest — Confusion Matrix")
plt.tight_layout()
plt.savefig(FIG_DIR / "confusion_matrix_rf.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------
# 5. Feature importance — ties back to Phase 1 sensor screening
# ---------------------------------------------------------------------
importances = pd.Series(rf.feature_importances_, index=sensor_cols).sort_values(ascending=False)
print("\nTop 10 most important sensors (Random Forest):")
print(importances.head(10))

importances.head(20).to_csv(OUT_DIR / "top_feature_importances.csv")

plt.figure(figsize=(8, 6))
importances.head(20).sort_values().plot(kind="barh")
plt.title("Top 20 Sensor Importances (Random Forest)")
plt.tight_layout()
plt.savefig(FIG_DIR / "feature_importance.png", dpi=150)
plt.close()

print(f"\nAll figures saved to {FIG_DIR}")
