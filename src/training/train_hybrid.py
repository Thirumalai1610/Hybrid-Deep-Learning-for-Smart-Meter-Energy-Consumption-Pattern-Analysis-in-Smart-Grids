"""
src/training/train_hybrid.py
------------------------------
Full hybrid training pipeline:

  Step 1: Load data (real SGCC or synthetic demo)
  Step 2: Extract statistical/temporal features
  Step 3: Train Transformer Autoencoder on normal consumers → get anomaly scores
  Step 4: Train Isolation Forest on training consumption → get anomaly scores
  Step 5: Assemble hybrid feature matrix
  Step 6: Train XGBoost classifier
  Step 7: Evaluate on test set and print metrics
  Step 8: Save all models and a cached result for the dashboard

Usage:
    # Real SGCC data:
    python src/training/train_hybrid.py

    # Synthetic demo data:
    python src/training/train_hybrid.py --demo
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import joblib
import torch
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config
from src.data.data_loader  import load_sgcc_data, generate_demo_data
from src.data.preprocessor import DataPreprocessor
from src.features.feature_engineering import extract_features
from src.models.transformer_autoencoder import (
    TransformerAutoencoder, train_autoencoder, compute_anomaly_scores, save_model
)
from src.models.isolation_forest  import IsolationForestDetector
from src.models.xgboost_classifier import HybridXGBClassifier
from src.evaluation.evaluator      import evaluate_and_report


def run_pipeline(demo: bool = False, subsample: int = None,
                 max_days: int = None, from_processed: bool = False):
    """
    Execute the complete hybrid training pipeline.

    Parameters
    ----------
    demo           : bool - Use synthetic data (no SGCC CSV needed).
    subsample      : int  - Randomly sample N consumers from raw SGCC CSV.
    max_days       : int  - Truncate to first D days (365 recommended).
    from_processed : bool - Load pre-processed joblib saved by prep_sgcc.py.
                            Skips the slow CSV load entirely.
    """

    # -- 1. Load Data ----------------------------------------------------------
    print("\n" + "="*60)
    print("  STEP 1: Loading Data")
    print("="*60)
    if demo:
        consumption_df, labels = generate_demo_data()
    elif from_processed:
        proc_path = os.path.join(config.DATA_PROC_DIR, "sgcc_processed.joblib")
        if not os.path.exists(proc_path):
            raise FileNotFoundError(
                f"Pre-processed file not found: {proc_path}\n"
                "Run first: python scripts/prep_sgcc.py"
            )
        print(f"[DataLoader] Loading pre-processed data from {proc_path}")
        cached = joblib.load(proc_path)
        consumption_df = cached["consumption_df"]
        labels         = cached["labels"]
        print(
            f"[DataLoader] Ready: {len(consumption_df)} consumers x "
            f"{consumption_df.shape[1]} days | "
            f"Theft: {int(labels.sum())} ({labels.mean()*100:.1f}%)"
        )
    else:
        if subsample:
            print(f"  [Note] Subsampling {subsample} consumers from SGCC")
        if max_days:
            print(f"  [Note] Truncating to first {max_days} days for AE speed")
        consumption_df, labels = load_sgcc_data(subsample=subsample, max_days=max_days)

    n_days = consumption_df.shape[1]

    # ── 2. Train / Test Split ─────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 2: Splitting and Normalizing")
    print("="*60)
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.split(consumption_df, labels)

    # Fit normalization on training data only (no data leakage)
    X_train_norm = preprocessor.fit_normalize(X_train)
    X_test_norm  = preprocessor.normalize(X_test)
    preprocessor.save_scaler()

    # ── 3. Feature Engineering ───────────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 3: Feature Engineering")
    print("="*60)
    feat_train = extract_features(X_train)
    feat_test  = extract_features(X_test)

    # ── 4. Transformer Autoencoder ───────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 4: Transformer Autoencoder (Deep Anomaly Detection)")
    print("="*60)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Train on normal consumers only
    normal_mask = (y_train.values == 0)
    X_train_3d_normal = preprocessor.to_tensor_3d(X_train_norm[normal_mask])
    X_train_3d_all    = preprocessor.to_tensor_3d(X_train_norm)
    X_test_3d         = preprocessor.to_tensor_3d(X_test_norm)

    ae_model = TransformerAutoencoder(seq_len=n_days)
    loss_history = train_autoencoder(ae_model, X_train_3d_normal, device=device)

    # Compute anomaly scores for all train + test samples
    ae_score_train = compute_anomaly_scores(ae_model, X_train_3d_all, device=device)
    ae_score_test  = compute_anomaly_scores(ae_model, X_test_3d,      device=device)

    # Normalize AE scores to [0, 1] using training range
    ae_min, ae_max = ae_score_train.min(), ae_score_train.max()
    ae_score_train_norm = (ae_score_train - ae_min) / (ae_max - ae_min + 1e-9)
    ae_score_test_norm  = np.clip((ae_score_test  - ae_min) / (ae_max - ae_min + 1e-9), 0, 1)

    # Save autoencoder
    save_model(ae_model)

    # Save AE normalization params
    joblib.dump(
        {"ae_min": ae_min, "ae_max": ae_max},
        os.path.join(config.MODELS_DIR, "ae_norm_params.joblib")
    )

    # Plot training loss
    _plot_ae_loss(loss_history)

    # ── 5. Isolation Forest ──────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 5: Isolation Forest (Classical Anomaly Detection)")
    print("="*60)
    if_detector = IsolationForestDetector()
    if_detector.fit(X_train_norm)  # fit on all training consumers (unsupervised)

    if_score_train = if_detector.predict_scores(X_train_norm)
    if_score_test  = if_detector.predict_scores(X_test_norm)
    if_detector.save()

    # ── 6. Assemble Hybrid Feature Matrix ────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 6: Assembling Hybrid Feature Matrix")
    print("="*60)
    feat_train = feat_train.reset_index(drop=True)
    feat_test  = feat_test.reset_index(drop=True)

    feat_train["transformer_anomaly_score"] = ae_score_train_norm
    feat_train["isolation_forest_score"]    = if_score_train
    feat_test["transformer_anomaly_score"]  = ae_score_test_norm
    feat_test["isolation_forest_score"]     = if_score_test

    print(f"  Feature matrix shape: {feat_train.shape}")

    # ── 7. Train XGBoost Classifier ──────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 7: Training XGBoost Hybrid Classifier")
    print("="*60)
    y_train_reset = y_train.reset_index(drop=True)
    y_test_reset  = y_test.reset_index(drop=True)

    xgb_clf = HybridXGBClassifier()
    xgb_clf.fit(feat_train, y_train_reset, feat_test, y_test_reset)
    xgb_clf.save()

    # ── 8. Evaluate ──────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 8: Evaluation")
    print("="*60)
    y_pred  = xgb_clf.predict(feat_test)
    y_proba = xgb_clf.predict_proba(feat_test)

    report = evaluate_and_report(
        y_true=y_test_reset.values,
        y_pred=y_pred,
        y_proba=y_proba,
        save_plots=True,
    )

    # ── 9. Cache Dashboard Results ───────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 9: Caching Dashboard Data")
    print("="*60)
    os.makedirs(config.DATA_PROC_DIR, exist_ok=True)
    X_test_df = X_test.reset_index(drop=True)

    dashboard_cache = {
        "consumption_df": X_test_df,
        "labels":         y_test_reset,
        "features":       feat_test,
        "y_pred":         y_pred,
        "y_proba":        y_proba,
        "ae_score":       ae_score_test_norm,
        "if_score":       if_score_test,
        "n_days":         n_days,
        "metrics":        report,
    }
    joblib.dump(dashboard_cache, config.DEMO_CACHED_DATA)
    print(f"  Dashboard cache saved to {config.DEMO_CACHED_DATA}")

    print("\n" + "="*60)
    print("  PIPELINE COMPLETE [OK]")
    print("="*60)
    return dashboard_cache


# ──────────────────────────────────────────────────────────────────────────────
# Helper: Plot AE Loss
# ──────────────────────────────────────────────────────────────────────────────

def _plot_ae_loss(loss_history: list):
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    plt.figure(figsize=(9, 4))
    plt.plot(range(1, len(loss_history) + 1), loss_history,
             color="#4f86f7", linewidth=2, marker="o", markersize=3)
    plt.title("Transformer Autoencoder - Training Loss", fontsize=14)
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(config.PLOTS_DIR, "autoencoder_loss.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  AE loss curve saved -> {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hybrid Electricity Theft Detection Pipeline")
    parser.add_argument(
        "--demo", action="store_true",
        help="Run with synthetic demo data (no SGCC CSV needed)"
    )
    parser.add_argument(
        "--subsample", type=int, default=None, metavar="N",
        help="Randomly sample N consumers from SGCC (e.g. --subsample 5000)"
    )
    parser.add_argument(
        "--max-days", type=int, default=None, metavar="D",
        help=(
            "Truncate to first D days. Recommended: --max-days 365. "
            "Reduces Transformer AE training time by ~8x vs full 1034 days."
        )
    )
    parser.add_argument(
        "--from-processed", action="store_true",
        help=(
            "Load pre-processed joblib (data/processed/sgcc_processed.joblib). "
            "Run scripts/prep_sgcc.py once first to create it. "
            "Skips slow CSV load entirely."
        )
    )
    args = parser.parse_args()
    run_pipeline(
        demo=args.demo,
        subsample=args.subsample,
        max_days=args.max_days,
        from_processed=args.from_processed,
    )
