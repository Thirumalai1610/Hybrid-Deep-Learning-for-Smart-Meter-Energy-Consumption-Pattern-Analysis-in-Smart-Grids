"""
src/utils/helpers.py
---------------------
Shared utility functions used across the project.

Includes:
  - Reproducibility seed setting
  - File I/O helpers
  - Plot styling convenience
"""

import os
import random
import numpy as np
import logging


def set_seed(seed: int = 42):
    """
    Set random seeds for reproducibility across numpy and Python random.

    Parameters
    ----------
    seed : int
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_dirs(*paths: str):
    """
    Create directories if they do not exist.

    Parameters
    ----------
    *paths : str  – one or more directory paths
    """
    for path in paths:
        os.makedirs(path, exist_ok=True)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Return a configured logger.

    Parameters
    ----------
    name  : str
    level : int  – logging level (default INFO)

    Returns
    -------
    logging.Logger
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(name)s – %(levelname)s – %(message)s",
            datefmt="%H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def normalize_array(arr: np.ndarray, a_min: float, a_max: float) -> np.ndarray:
    """
    Min-max normalize an array given pre-computed min/max values.

    Parameters
    ----------
    arr   : np.ndarray
    a_min : float
    a_max : float

    Returns
    -------
    np.ndarray  – values in [0, 1]
    """
    eps = 1e-9
    return np.clip((arr - a_min) / (a_max - a_min + eps), 0.0, 1.0)
