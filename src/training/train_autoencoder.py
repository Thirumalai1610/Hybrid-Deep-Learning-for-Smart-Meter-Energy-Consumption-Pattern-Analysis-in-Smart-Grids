"""
src/training/train_autoencoder.py
----------------------------------
Trains the Transformer Autoencoder on normal (non-theft) consumer data.

The autoencoder is trained in a self-supervised / unsupervised manner:
  - Input  = normalized time-series of a normal consumer
  - Target = same time-series (reconstruct input)

After training, it is used to score ALL consumers by reconstruction error,
where high error indicates abnormal (potentially theft) behavior.

Usage:
    # Train with real SGCC data:
    python src/training/train_autoencoder.py

    # Train with synthetic demo data:
    python src/training/train_autoencoder.py --demo
"""

import os
import sys
import argparse
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config
from src.data.data_loader import load_sgcc_data, generate_demo_data
from src.data.preprocessor import DataPreprocessor
from src.models.transformer_autoencoder import (
    TransformerAutoencoder, train_autoencoder, save_model
)


def main(demo: bool = False):
    """
    Full autoencoder training pipeline.

    Parameters
    ----------
    demo : bool
        If True, generate synthetic data instead of loading SGCC CSV.
    """
    # ── 1. Load Data ─────────────────────────────────────────────────────────
    if demo:
        consumption_df, labels = generate_demo_data()
    else:
        consumption_df, labels = load_sgcc_data()

    n_days = consumption_df.shape[1]

    # ── 2. Preprocess ─────────────────────────────────────────────────────────
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.split(consumption_df, labels)

    # Fit scaler on training data
    X_train_norm = preprocessor.fit_normalize(X_train)
    preprocessor.save_scaler()

    # Use only NORMAL consumers for autoencoder training (unsupervised)
    normal_mask  = (y_train.values == 0)
    X_train_norm_normal = X_train_norm[normal_mask]
    print(
        f"[AE Training] Using {normal_mask.sum()} normal consumers "
        f"(of {len(y_train)} train consumers)"
    )

    # Shape: (n_normal, n_days, 1)
    X_train_3d = preprocessor.to_tensor_3d(X_train_norm_normal)

    # ── 3. Build & Train Model ───────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = TransformerAutoencoder(seq_len=n_days)

    loss_history = train_autoencoder(
        model      = model,
        X_train_3d = X_train_3d,
        device     = device,
    )

    # ── 4. Save Model ─────────────────────────────────────────────────────────
    save_model(model)

    # ── 5. Plot Training Loss ─────────────────────────────────────────────────
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    plt.figure(figsize=(9, 4))
    plt.plot(range(1, len(loss_history) + 1), loss_history,
             color="#4f86f7", linewidth=2)
    plt.title("Transformer Autoencoder – Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = os.path.join(config.PLOTS_DIR, "autoencoder_loss.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"[AE Training] Loss curve saved to {plot_path}")
    print("[AE Training] Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Transformer Autoencoder")
    parser.add_argument("--demo", action="store_true",
                        help="Use synthetic demo data instead of SGCC dataset")
    args = parser.parse_args()
    main(demo=args.demo)
