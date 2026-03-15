"""
config.py
---------
Central configuration for the Hybrid Electricity Theft Detection project.
All hyperparameters, paths, and constants are defined here so every module
imports from a single source of truth.
"""

import os

# ─────────────────────────────────────────────
# Project Paths
# ─────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_RAW_DIR    = os.path.join(BASE_DIR, "data", "raw")
DATA_PROC_DIR   = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR      = os.path.join(BASE_DIR, "models", "saved")
OUTPUTS_DIR     = os.path.join(BASE_DIR, "outputs")
PLOTS_DIR       = os.path.join(BASE_DIR, "outputs", "plots")
REPORTS_DIR     = os.path.join(BASE_DIR, "outputs", "reports")

# Expected SGCC dataset file (place in data/raw/)
SGCC_FILE       = os.path.join(DATA_RAW_DIR, "sgcc_data.csv")

# ─────────────────────────────────────────────
# Dataset Settings
# ─────────────────────────────────────────────
LABEL_COLUMN    = "flag"          # 0 = normal, 1 = theft
TEST_SIZE       = 0.2             # 80/20 train-test split
RANDOM_SEED     = 42
N_DEMO_USERS    = 500             # synthetic users for --demo mode
N_DEMO_DAYS     = 365             # synthetic days for --demo mode

# ─────────────────────────────────────────────
# Feature Engineering
# ─────────────────────────────────────────────
# Number of days assumed per week cycle for weekend detection
DAYS_PER_WEEK   = 7

# ─────────────────────────────────────────────
# Transformer Autoencoder
# ─────────────────────────────────────────────
AE_INPUT_DIM    = 1               # univariate time series
AE_D_MODEL      = 64              # transformer embedding dimension
AE_N_HEADS      = 4               # multi-head attention heads
AE_N_LAYERS     = 2               # transformer encoder layers
AE_DIM_FF       = 128             # feed-forward hidden size
AE_DROPOUT      = 0.1
AE_EPOCHS       = 50
AE_BATCH_SIZE   = 64
AE_LR           = 1e-3
AE_SEQ_LEN      = N_DEMO_DAYS     # sequence length = number of days

AE_WEIGHTS_PATH = os.path.join(MODELS_DIR, "autoencoder.pt")

# ─────────────────────────────────────────────
# Isolation Forest
# ─────────────────────────────────────────────
IF_N_ESTIMATORS = 200
IF_CONTAMINATION= 0.085           # matches real SGCC theft rate (~8.5%)
IF_MODEL_PATH   = os.path.join(MODELS_DIR, "isolation_forest.joblib")

# ─────────────────────────────────────────────
# XGBoost Classifier
# ─────────────────────────────────────────────
XGB_N_ESTIMATORS = 300
XGB_MAX_DEPTH    = 6
XGB_LR           = 0.05
XGB_SUBSAMPLE    = 0.8
XGB_COLSAMPLE    = 0.8
XGB_USE_GPU      = False          # set True if GPU available
XGB_MODEL_PATH   = os.path.join(MODELS_DIR, "xgboost_model.joblib")

# ─────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────
THRESHOLD        = 0.35           # lowered from 0.5 for imbalanced data (8% theft)

# ─────────────────────────────────────────────
# Dashboard
# ─────────────────────────────────────────────
DASHBOARD_TITLE  = "⚡ Electricity Theft Detection Dashboard"
DEMO_CACHED_DATA = os.path.join(DATA_PROC_DIR, "demo_results.joblib")
