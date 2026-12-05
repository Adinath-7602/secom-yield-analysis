"""
Phase 2 — Statistical Process Control (SPC)
============================================
Builds Individual-Moving Range (I-MR) charts for the sensors that best
separate pass/fail. Each SECOM row is a single wafer run (not a
subgroup), so I-MR is the correct chart type — not X-bar/R.

Run after 01_eda.py.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
FIG_DIR = OUT_DIR / "figures"

df = pd.read_pickle(OUT_DIR / "df_clean.pkl")
sensor_cols = [c for c in df.columns if c.startswith("sensor_")]

# ---------------------------------------------------------------------
# 1. Rank sensors by pass/fail separation (simple: absolute mean diff
#    scaled by pooled std — a quick proxy, not a formal test)
# ---------------------------------------------------------------------
pass_df = df[df["label"] == 0]
fail_df = df[df["label"] == 1]

separation = {}
for col in sensor_cols:
    pooled_std = df[col].std()
    if pooled_std == 0 or np.isnan(pooled_std):
        continue
    diff = abs(pass_df[col].mean() - fail_df[col].mean()) / pooled_std
    separation[col] = diff

top_sensors = pd.Series(separation).sort_values(ascending=False).head(6).index.tolist()
print("Top separating sensors:")
print(pd.Series(separation).sort_values(ascending=False).head(6))

# ---------------------------------------------------------------------
# 2. I-MR chart for each top sensor
# ---------------------------------------------------------------------
def imr_chart(series, sensor_name, ax_i, ax_mr):
    values = series.values
    mean = np.nanmean(values)
    moving_range = np.abs(np.diff(values))
    mr_bar = np.nanmean(moving_range)

    # Constants for n=2 subgroup (standard I-MR constants)
    ucl_i = mean + 2.66 * mr_bar
    lcl_i = mean - 2.66 * mr_bar
    ucl_mr = 3.267 * mr_bar

    ax_i.plot(values, marker="o", markersize=2, linewidth=0.7)
    ax_i.axhline(mean, color="green", linestyle="-", label="Mean")
    ax_i.axhline(ucl_i, color="red", linestyle="--", label="UCL/LCL (3σ)")
    ax_i.axhline(lcl_i, color="red", linestyle="--")
    ax_i.set_title(f"{sensor_name} — Individuals")
    ax_i.legend(fontsize=6)

    ax_mr.plot(moving_range, marker="o", markersize=2, linewidth=0.7, color="orange")
    ax_mr.axhline(mr_bar, color="green")
    ax_mr.axhline(ucl_mr, color="red", linestyle="--")
    ax_mr.set_title(f"{sensor_name} — Moving Range")

    out_of_control = np.sum((values > ucl_i) | (values < lcl_i))
    return out_of_control


oc_summary = {}
for sensor in top_sensors:
    fig, (ax_i, ax_mr) = plt.subplots(2, 1, figsize=(10, 5))
    n_ooc = imr_chart(df[sensor].sort_index(), sensor, ax_i, ax_mr)
    oc_summary[sensor] = n_ooc
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"imr_{sensor}.png", dpi=150)
    plt.close()

print("\nOut-of-control point counts (±3σ) per sensor:")
for sensor, n in oc_summary.items():
    print(f"  {sensor}: {n} points")

pd.Series(oc_summary).to_csv(OUT_DIR / "spc_out_of_control_summary.csv")
print(f"\nCharts saved to {FIG_DIR}")
