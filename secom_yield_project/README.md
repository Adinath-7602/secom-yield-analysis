# SECOM Semiconductor Yield Analysis

End-to-end analysis of the UCI SECOM manufacturing dataset: EDA → SPC →
Process Capability (Cpk/Ppk) → PCA → Failure Classification.

Framed as a yield/process engineering exercise — the goal is not just a
model score, but being able to talk through *which sensors drive failure*
and *how you'd flag an out-of-control process*.

## 1. Get the data

Download these two files from the UCI repository page (search "UCI SECOM
dataset" — direct download links won't work from this sandbox, so grab
them from your own machine and drop them in `data/`):

- `secom.data` — 1567 rows x 590 sensor readings, space-separated
- `secom_labels.data` — 1567 rows: label (-1 = pass, 1 = fail) + timestamp

Place both in `secom_yield_project/data/` before running `01_eda.py`.

## 2. Environment

```bash
pip install -r requirements.txt
```

## 3. Run order

| Script | Phase | What it produces |
|---|---|---|
| `notebooks/01_eda.py` | EDA & cleaning | cleaned dataframe pickle, missingness + class balance plots |
| `notebooks/02_spc.py` | SPC charts | I-MR charts for top separating sensors |
| `notebooks/03_capability.py` | Cpk/Ppk | capability table, bottleneck sensor list |
| `notebooks/04_pca.py` | PCA | scree plot, PC1-PC2 pass/fail scatter |
| `notebooks/05_modeling.py` | Classification | logistic regression + random forest, precision/recall/F1/ROC-AUC |

Each script reads/writes from `data/` and `outputs/` so you can run them
independently once `01_eda.py` has produced the cleaned dataset.

## 4. Suggested time-boxing (given your constraint)

- **Session 1 (2-3 hrs):** 01_eda.py — get through cleaning, note which
  sensors have highest missingness / near-zero variance
- **Session 2 (2-3 hrs):** 02_spc.py + 03_capability.py — this is your
  most "fab-native" talking point, worth doing carefully
- **Session 3 (2-3 hrs):** 04_pca.py + 05_modeling.py — don't over-tune,
  a clean baseline + honest discussion of imbalance handling is enough
- **Session 4 (1-2 hrs):** README + plots into a short summary, push to
  GitHub

## 5. What to say about it in an interview

- "SECOM is real fab sensor data, ~590 signals per wafer run, ~6.6%
  failure rate — heavily imbalanced, like real yield data."
- "I used I-MR charts instead of X-bar/R since each row is a single
  wafer run, not a subgroup."
- "Cpk < 1.33 flagged sensors as capability bottlenecks — that's the
  same threshold language used on the floor."
- "Accuracy is meaningless here given the imbalance, so I optimized for
  recall on the failure class and reported ROC-AUC."
