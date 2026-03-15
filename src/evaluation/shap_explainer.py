"""
src/evaluation/shap_explainer.py
----------------------------------
SHAP (SHapley Additive exPlanations) for the XGBoost hybrid classifier.

Computes feature importance via TreeExplainer for interpretability.

Outputs
-------
  - Global bar chart: top-N feature importances
  - Beeswarm/summary plot: feature impact distribution
  - Waterfall plot: per-sample explanation for a chosen consumer

Usage:
    from src.evaluation.shap_explainer import SHAPExplainer
    explainer = SHAPExplainer(xgb_model)
    explainer.fit(X_train_features)
    explainer.plot_summary(X_test_features)
    explainer.plot_waterfall(X_test_features, sample_idx=0)
    values = explainer.get_shap_values(X_features)
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config


class SHAPExplainer:
    """
    SHAP explainability wrapper for the XGBoost hybrid classifier.

    Parameters
    ----------
    xgb_model : HybridXGBClassifier or XGBClassifier
        The trained XGBoost model.
    """

    def __init__(self, xgb_model):
        # Accept either our wrapper or raw XGBClassifier
        raw_model = getattr(xgb_model, "model", xgb_model)
        self.explainer = shap.TreeExplainer(raw_model)
        self.shap_values = None
        self.feature_names = None

    def fit(self, X: pd.DataFrame) -> "SHAPExplainer":
        """
        Compute SHAP values for the given feature set.

        Parameters
        ----------
        X : pd.DataFrame  (n_samples, n_features)

        Returns
        -------
        self
        """
        self.feature_names = list(X.columns)
        print(f"[SHAP] Computing SHAP values for {len(X)} samples...")
        self.shap_values = self.explainer.shap_values(X.values)

        # TreeExplainer may return a list [normal_class, theft_class]
        # We want the theft (class 1) SHAP values
        if isinstance(self.shap_values, list):
            self.shap_values = self.shap_values[1]
        print(f"[SHAP] Done. Shape: {self.shap_values.shape}")
        return self

    def get_shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """
        Compute and return SHAP values for X without calling fit().

        Parameters
        ----------
        X : pd.DataFrame

        Returns
        -------
        np.ndarray  (n_samples, n_features)
        """
        vals = self.explainer.shap_values(X.values)
        if isinstance(vals, list):
            vals = vals[1]
        return vals

    def plot_summary_bar(
        self,
        X: pd.DataFrame,
        top_n: int = 15,
        save_path: str = None,
    ) -> str:
        """
        Bar chart of mean absolute SHAP values (global importance).

        Parameters
        ----------
        X        : pd.DataFrame  (n_samples, n_features)
        top_n    : int  – number of top features to show
        save_path: str  – where to save the PNG

        Returns
        -------
        str – path to the saved plot
        """
        if self.shap_values is None or (
            self.feature_names is not None and X is not None
        ):
            shap_vals = self.get_shap_values(X)
        else:
            shap_vals = self.shap_values

        mean_abs = np.abs(shap_vals).mean(axis=0)
        importance = pd.Series(mean_abs, index=list(X.columns)).sort_values(ascending=True)
        importance = importance.tail(top_n)

        fig, ax = plt.subplots(figsize=(9, max(4, top_n * 0.4)))
        bars = ax.barh(importance.index, importance.values, color="#4f86f7", edgecolor="white")
        ax.set_xlabel("Mean |SHAP Value|", fontsize=12)
        ax.set_title("Feature Importance – SHAP (Global)", fontsize=14, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        for bar, val in zip(bars, importance.values):
            ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=9)
        plt.tight_layout()

        if save_path is None:
            save_path = os.path.join(config.PLOTS_DIR, "shap_importance.png")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f"[SHAP] Summary bar chart saved -> {save_path}")
        return save_path

    def plot_waterfall(
        self,
        X:          pd.DataFrame,
        sample_idx: int = 0,
        save_path:  str = None,
    ) -> str:
        """
        Waterfall plot for a single consumer (local explanation).

        Shows how each feature pushed the prediction above/below
        the baseline (expected) theft probability.

        Parameters
        ----------
        X          : pd.DataFrame  (n_samples, n_features)
        sample_idx : int  – which consumer to explain
        save_path  : str

        Returns
        -------
        str – path to saved plot
        """
        shap_vals = self.get_shap_values(X)
        base_value = self.explainer.expected_value
        if isinstance(base_value, (list, np.ndarray)):
            base_value = base_value[1]

        sample_shap = shap_vals[sample_idx]
        feature_vals = X.iloc[sample_idx].values
        feature_names = list(X.columns)

        # Sort by absolute impact
        order = np.argsort(np.abs(sample_shap))[::-1][:12]
        sorted_names  = [feature_names[i] for i in order]
        sorted_shap   = sample_shap[order]
        sorted_fvals  = feature_vals[order]

        fig, ax = plt.subplots(figsize=(9, max(5, len(order) * 0.5)))
        colors = ["#e84040" if v > 0 else "#4f86f7" for v in sorted_shap]
        labels = [f"{n}\n= {v:.3f}" for n, v in zip(sorted_names, sorted_fvals)]
        ax.barh(labels[::-1], sorted_shap[::-1], color=colors[::-1], edgecolor="white")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("SHAP Value (impact on theft probability)", fontsize=11)
        ax.set_title(
            f"SHAP Waterfall – Consumer #{sample_idx}  |  "
            f"Baseline: {base_value:.3f}",
            fontsize=13, fontweight="bold"
        )
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()

        if save_path is None:
            save_path = os.path.join(config.PLOTS_DIR, f"shap_waterfall_{sample_idx}.png")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f"[SHAP] Waterfall plot saved -> {save_path}")
        return save_path


# ──────────────────────────────────────────────────────────────────────────────
# Standalone Entry Point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SHAP Explainability")
    parser.add_argument("--demo", action="store_true",
                        help="Load cached demo data and run SHAP")
    parser.add_argument("--sample", type=int, default=0,
                        help="Consumer index for waterfall plot")
    args = parser.parse_args()

    if args.demo:
        import joblib
        from src.models.xgboost_classifier import HybridXGBClassifier

        cache = joblib.load(config.DEMO_CACHED_DATA)
        xgb   = HybridXGBClassifier.load()
        explainer = SHAPExplainer(xgb)
        X_feat = cache["features"]
        explainer.plot_summary_bar(X_feat)
        explainer.plot_waterfall(X_feat, sample_idx=args.sample)
        print("[SHAP] Done.")
    else:
        print("Run train_hybrid.py --demo first, then re-run with --demo.")
