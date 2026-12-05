"""
Phase 3 — Process Capability (Cpk / Ppk)
==========================================
SECOM has no documented spec limits, so we use pseudo-limits: mean ± 3σ
of "in-control" pass-only data as a stand-in for USL/LSL. This is a
documented workaround — say so explicitly in your writeup, don't present
it as if real spec limits existed.

Run after 01_eda.py.
"""
import pandas as pd
import numpy as np
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

df = pd.read_pickle(OUT_DIR / "df_clean.pkl")
sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
pass_df = df[df["label"] == 0]


def capability_indices(series_all, series_pass):
    """Cp/Cpk use short-term (within) std; Pp/Ppk use overall std.
    Here we approximate both with the pass-population std as the
    'process' reference, and use overall data for Pp/Ppk."""
    mean_pass = series_pass.mean()
    std_pass = series_pass.std()
    if std_pass == 0 or np.isnan(std_pass):
        return None

    usl = mean_pass + 3 * std_pass
    lsl = mean_pass - 3 * std_pass

    # Cp/Cpk — within pass population
    cp = (usl - lsl) / (6 * std_pass)
    cpu = (usl - mean_pass) / (3 * std_pass)
    cpl = (mean_pass - lsl) / (3 * std_pass)
    cpk = min(cpu, cpl)

    # Pp/Ppk — using overall data (pass+fail) against the same limits
    mean_all = series_all.mean()
    std_all = series_all.std()
    if std_all == 0 or np.isnan(std_all):
        return None
    pp = (usl - lsl) / (6 * std_all)
    ppu = (usl - mean_all) / (3 * std_all)
    ppl = (mean_all - lsl) / (3 * std_all)
    ppk = min(ppu, ppl)

    return {"Cp": cp, "Cpk": cpk, "Pp": pp, "Ppk": ppk, "USL": usl, "LSL": lsl}


results = {}
for col in sensor_cols:
    res = capability_indices(df[col], pass_df[col])
    if res:
        results[col] = res

cap_df = pd.DataFrame(results).T.sort_values("Cpk")

print("Sensors with lowest Cpk (capability bottlenecks):")
print(cap_df.head(15)[["Cp", "Cpk", "Pp", "Ppk"]])

BOTTLENECK_THRESHOLD = 1.33
bottlenecks = cap_df[cap_df["Cpk"] < BOTTLENECK_THRESHOLD]
print(f"\n{len(bottlenecks)} / {len(cap_df)} sensors below Cpk={BOTTLENECK_THRESHOLD} threshold")

cap_df.to_csv(OUT_DIR / "capability_indices.csv")
print(f"\nSaved full capability table to outputs/capability_indices.csv")
