"""
src/features/feature_engineering.py
-------------------------------------
Extracts statistical and temporal features from raw consumption time-series.

Each consumer is represented by a 1D array of daily kWh readings.
This module produces a feature vector per consumer for use by XGBoost.

Features produced
-----------------
mean_consumption     : Average daily kWh
std_consumption      : Standard deviation of daily kWh
min_usage            : Minimum daily usage
peak_usage           : Maximum daily usage (peak demand)
median_consumption   : Median daily kWh
cv                   : Coefficient of variation (std/mean)
trend                : Linear trend slope (kWh/day)
night_ratio          : Fraction of days with < 20th-percentile consumption
                       (proxy for abnormal night/low-usage periods)
zero_day_ratio       : Fraction of days with zero consumption
weekend_avg          : Average kWh on weekend days (days 6,7,13,14... mod 7)
weekday_avg          : Average kWh on weekday days
weekend_weekday_ratio: weekend_avg / (weekday_avg + ε)
q25, q75             : 25th and 75th percentile of daily consumption
iqr                  : Inter-quartile range (q75 - q25)
spike_ratio          : Fraction of days exceeding mean + 2*std (usage spikes)
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config


# ──────────────────────────────────────────────────────────────────────────────
# Single-consumer feature function
# ──────────────────────────────────────────────────────────────────────────────

def _extract_single(row: np.ndarray, n_days: int) -> dict:
    """
    Compute all features for a single consumer's time series.

    Parameters
    ----------
    row    : np.ndarray  (n_days,)
    n_days : int  total number of days in the dataset

    Returns
    -------
    dict of feature_name -> float
    """
    eps = 1e-9  # avoid division by zero

    mean_val  = np.mean(row)
    std_val   = np.std(row)
    min_val   = np.min(row)
    max_val   = np.max(row)
    median    = np.median(row)
    q25       = np.percentile(row, 25)
    q75       = np.percentile(row, 75)
    iqr       = q75 - q25
    cv        = std_val / (mean_val + eps)

    # Trend: linear regression slope over time
    t      = np.arange(n_days)
    trend  = np.polyfit(t, row, 1)[0]

    # Night ratio: days with consumption below the 20th percentile of the series
    low_threshold = np.percentile(row, 20)
    night_ratio   = np.mean(row <= low_threshold)

    # Zero-consumption days
    zero_day_ratio = np.mean(row == 0.0)

    # Weekend / weekday split (using modular day numbering)
    day_indices  = np.arange(n_days)
    weekend_mask = (day_indices % 7) >= 5  # days 5,6 = Sat, Sun
    weekend_vals = row[weekend_mask]
    weekday_vals = row[~weekend_mask]
    weekend_avg  = np.mean(weekend_vals) if len(weekend_vals) > 0 else 0.0
    weekday_avg  = np.mean(weekday_vals) if len(weekday_vals) > 0 else 0.0
    ww_ratio     = weekend_avg / (weekday_avg + eps)

    # Spike ratio: days exceeding mean + 2 * std
    spike_threshold = mean_val + 2 * std_val
    spike_ratio     = np.mean(row > spike_threshold)

    return {
        "mean_consumption":      mean_val,
        "std_consumption":       std_val,
        "min_usage":             min_val,
        "peak_usage":            max_val,
        "median_consumption":    median,
        "cv":                    cv,
        "trend":                 trend,
        "night_ratio":           night_ratio,
        "zero_day_ratio":        zero_day_ratio,
        "weekend_avg":           weekend_avg,
        "weekday_avg":           weekday_avg,
        "weekend_weekday_ratio": ww_ratio,
        "q25":                   q25,
        "q75":                   q75,
        "iqr":                   iqr,
        "spike_ratio":           spike_ratio,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def extract_features(consumption_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract features for all consumers.

    Parameters
    ----------
    consumption_df : pd.DataFrame  (n_consumers, n_days)

    Returns
    -------
    pd.DataFrame  (n_consumers, n_features)
        Ready to concatenate with anomaly scores and feed into XGBoost.
    """
    n_days = consumption_df.shape[1]
    records = []
    for _, row in consumption_df.iterrows():
        feat = _extract_single(row.values.astype(float), n_days)
        records.append(feat)

    feature_df = pd.DataFrame(records)
    feature_df.index = consumption_df.index
    print(
        f"[FeatureEngineering] Extracted {feature_df.shape[1]} features "
        f"for {feature_df.shape[0]} consumers."
    )
    return feature_df


# Feature column names (useful for SHAP labels)
FEATURE_NAMES = [
    "mean_consumption",
    "std_consumption",
    "min_usage",
    "peak_usage",
    "median_consumption",
    "cv",
    "trend",
    "night_ratio",
    "zero_day_ratio",
    "weekend_avg",
    "weekday_avg",
    "weekend_weekday_ratio",
    "q25",
    "q75",
    "iqr",
    "spike_ratio",
    # appended later:
    "transformer_anomaly_score",
    "isolation_forest_score",
]
