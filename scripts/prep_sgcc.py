"""
scripts/prep_sgcc.py
--------------------
One-time preprocessing: load the full SGCC CSV, subsample N consumers,
truncate to first D days, handle missing values, and save a compact
processed file for fast repeated training.

Run this ONCE before training:
    python scripts/prep_sgcc.py --subsample 5000 --max-days 365

Output: data/processed/sgcc_processed.joblib
Then train:
    python src/training/train_hybrid.py --from-processed
"""

import os, sys, argparse, time
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

def prep(subsample: int, max_days: int):
    fpath = config.SGCC_FILE
    print(f"\n[Prep] Loading CSV: {fpath}")
    t0 = time.time()
    df = pd.read_csv(fpath, low_memory=False)
    print(f"[Prep] Loaded {df.shape} in {time.time()-t0:.1f}s")

    # Find FLAG column (case-insensitive)
    col_map = {c.lower(): c for c in df.columns}
    flag_col = col_map.get("flag")
    if not flag_col:
        raise ValueError(f"FLAG column not found. Columns: {df.columns.tolist()}")

    labels = df[flag_col].astype(int)

    # Drop non-numeric columns (CONS_NO, FLAG itself)
    drop_cols = [flag_col]
    for col in df.columns:
        if col == flag_col:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            drop_cols.append(col)
    consumption = df.drop(columns=drop_cols)
    consumption = consumption.reset_index(drop=True)
    labels      = labels.reset_index(drop=True)
    print(f"[Prep] Consumption shape after drop: {consumption.shape}")
    print(f"[Prep] Label dist: Normal={int((labels==0).sum())}, Theft={int((labels==1).sum())}")

    # Subsample consumers
    if subsample and subsample < len(consumption):
        rng = np.random.default_rng(config.RANDOM_SEED)
        idx = sorted(rng.choice(len(consumption), size=subsample, replace=False))
        consumption = consumption.iloc[idx].reset_index(drop=True)
        labels      = labels.iloc[idx].reset_index(drop=True)
        print(f"[Prep] Subsampled -> {len(consumption)} consumers "
              f"(Theft: {int(labels.sum())}, {labels.mean()*100:.1f}%)")

    # Truncate days
    if max_days and consumption.shape[1] > max_days:
        consumption = consumption.iloc[:, :max_days]
        print(f"[Prep] Truncated -> {consumption.shape[1]} days")

    # Handle missing values (only on the smaller subset now)
    n_miss = int(consumption.isna().sum().sum())
    print(f"[Prep] Missing values: {n_miss}")
    t1 = time.time()
    consumption = consumption.interpolate(method="linear", axis=1, limit_direction="both")
    consumption = consumption.ffill(axis=1).bfill(axis=1)
    # Fallback: fill remaining NaN with row mean
    row_means = consumption.mean(axis=1)
    for col in consumption.columns:
        mask = consumption[col].isna()
        if mask.any():
            consumption.loc[mask, col] = row_means[mask]
    print(f"[Prep] Imputation done in {time.time()-t1:.1f}s")

    # Save
    os.makedirs(config.DATA_PROC_DIR, exist_ok=True)
    out_path = os.path.join(config.DATA_PROC_DIR, "sgcc_processed.joblib")
    joblib.dump({"consumption_df": consumption, "labels": labels}, out_path, compress=3)
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"\n[Prep] Saved -> {out_path}  ({size_mb:.1f} MB)")
    print(f"[Prep] Total time: {time.time()-t0:.1f}s")
    print("\nNow run training:")
    print("  python src/training/train_hybrid.py --from-processed")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-process SGCC data for fast training")
    parser.add_argument("--subsample", type=int, default=5000, metavar="N",
                        help="Number of consumers to sample (default: 5000)")
    parser.add_argument("--max-days",  type=int, default=365,  metavar="D",
                        help="Truncate to first D days (default: 365)")
    args = parser.parse_args()
    prep(subsample=args.subsample, max_days=args.max_days)
