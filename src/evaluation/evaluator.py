"""
src/evaluation/evaluator.py
----------------------------
Evaluates the hybrid classifier using standard ML metrics.

Metrics
-------
  - Accuracy
  - Precision
  - Recall
  - F1 Score (weighted)
  - ROC-AUC

Also generates:
  - Classification report (printed to console)
  - Confusion matrix heatmap (saved as PNG)
  - ROC curve plot (saved as PNG)

Usage:
    from src.evaluation.evaluator import evaluate_and_report
    report = evaluate_and_report(y_true, y_pred, y_proba)

    # Standalone with demo data:
    python src/evaluation/evaluator.py --demo
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config


def evaluate_and_report(
    y_true:     np.ndarray,
    y_pred:     np.ndarray,
    y_proba:    np.ndarray,
    save_plots: bool = True,
) -> dict:
    """
    Compute all evaluation metrics and optionally save plots.

    Parameters
    ----------
    y_true     : np.ndarray  (n_samples,) – true labels (0/1)
    y_pred     : np.ndarray  (n_samples,) – binary predictions
    y_proba    : np.ndarray  (n_samples,) – theft probabilities [0,1]
    save_plots : bool        – whether to save confusion matrix and ROC plots

    Returns
    -------
    metrics : dict
        {accuracy, precision, recall, f1, roc_auc}
    """
    # ── Compute Metrics ────────────────────────────────────────────────────
    accuracy  = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall    = recall_score(y_true, y_pred, zero_division=0)
    f1        = f1_score(y_true, y_pred, zero_division=0)
    roc_auc   = roc_auc_score(y_true, y_proba)

    metrics = {
        "accuracy":  accuracy,
        "precision": precision,
        "recall":    recall,
        "f1":        f1,
        "roc_auc":   roc_auc,
    }

    # Print Report
    print("\n" + "-"*50)
    print("  EVALUATION RESULTS")
    print("-"*50)
    print(f"  Accuracy  : {accuracy:.4f}")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {roc_auc:.4f}")
    print("-"*50)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=["Normal", "Theft"]))

    if save_plots:
        os.makedirs(config.PLOTS_DIR, exist_ok=True)
        _plot_confusion_matrix(y_true, y_pred)
        _plot_roc_curve(y_true, y_proba, roc_auc)

    return metrics


def _plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray):
    """Save a styled confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Normal", "Theft"],
        yticklabels=["Normal", "Theft"],
        linewidths=0.5, ax=ax
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()

    path = os.path.join(config.PLOTS_DIR, "confusion_matrix.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Confusion matrix saved -> {path}")


def _plot_roc_curve(y_true: np.ndarray, y_proba: np.ndarray, roc_auc: float):
    """Save a styled ROC curve plot."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color="#4f86f7", lw=2,
            label=f"ROC Curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1,
            label="Random Classifier")
    ax.fill_between(fpr, tpr, alpha=0.08, color="#4f86f7")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve - Hybrid Theft Detector", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    path = os.path.join(config.PLOTS_DIR, "roc_curve.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ROC curve saved -> {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Standalone Entry Point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Hybrid Theft Detector")
    parser.add_argument("--demo", action="store_true",
                        help="Load cached demo results and re-evaluate")
    args = parser.parse_args()

    if args.demo:
        import joblib
        print("Loading cached results...")
        cache = joblib.load(config.DEMO_CACHED_DATA)
        evaluate_and_report(
            y_true  = cache["labels"].values,
            y_pred  = cache["y_pred"],
            y_proba = cache["y_proba"],
        )
    else:
        print("Run train_hybrid.py first to generate model outputs, then re-run this.")
