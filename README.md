# SECOM Yield Analysis

Early fault detection on the UCI SECOM semiconductor manufacturing dataset (1,567 runs, 590 sensors, 6.6% fail rate) using a time-aware ML pipeline.

This is a learning project in Python (pandas, scikit-learn) on using manufacturing sensor data for yield analysis.

## Highlights
* **Temporal validation:** chronological 80/20 split and `TimeSeriesSplit(n_splits=5)`, so models are tested on later runs than they train on.
* **Missing data:** found a 4-sensor block missing together in 91.2% of runs; a 10,000-draw simulation showed no detectable link to failure (`p ≈ 0.42`).
* **Models:** logistic regression (train-only median imputation, `RobustScaler`, clipping to `[-5, 5]`) reached 0.72 test ROC-AUC (95% bootstrap CI `[0.58, 0.83]`), vs. 0.55 for random forest. A dummy baseline caught no fails.
* **Sensor stability:** 4 sensors (`s205`, `s333`, `s341`, `s477`) were selected in all 5 folds; three are highly correlated, so they carry about two distinct signals.
* **Inspection value:** the riskiest 10% of test runs contained 5 of 17 fails (about 3× random), and the riskiest 20% contained 7 of 17 (about 2×).

## Limitations
Only 17 fails in the test set, so results are uncertain. Cross-validation on the training data gave a lower AUC (0.56 ± 0.10). Details are in the notebook.

## Run it
1. `pip install -r requirements.txt`
2. Open `notebooks/01_secom_eda_and_modeling.ipynb` and choose **Run All**.

Data: [UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom)

## Tools
Python, pandas, NumPy, Matplotlib, SciPy, scikit-learn, Jupyter

**Status:** first version complete; more work planned.

