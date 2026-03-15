# ============================================================
# Electricity Theft Detection - Google Colab Training Script
# Run this in a Colab notebook cell by cell
# ============================================================

# ── CELL 1: Mount Google Drive ──────────────────────────────
from google.colab import drive
drive.mount('/content/drive')

# ── CELL 2: Install packages ────────────────────────────────
import subprocess
subprocess.run(["pip", "install", "xgboost", "shap", "plotly",
                "seaborn", "tqdm", "--quiet"])
print("Packages installed!")

# ── CELL 3: Set up project path ─────────────────────────────
import os, sys
PROJECT_PATH = "/content/drive/MyDrive/proj-E.theft"   # <- change if different
sys.path.insert(0, PROJECT_PATH)
os.chdir(PROJECT_PATH)
print(f"Working directory: {os.getcwd()}")
print(f"Files: {os.listdir('.')}")

# ── CELL 4: Check SGCC data file ────────────────────────────
sgcc_path = os.path.join(PROJECT_PATH, "data", "raw", "sgcc_data.csv")
if os.path.exists(sgcc_path):
    import pandas as pd
    df = pd.read_csv(sgcc_path, nrows=2)
    print(f"SGCC data found! Shape cols: {df.shape[1]}")
else:
    print("ERROR: sgcc_data.csv not found at:", sgcc_path)
    print("Upload it to Google Drive at: MyDrive/proj-E.theft/data/raw/")

# ── CELL 5: Prep data (subsample for speed or full dataset) ──
# For full 42K consumers (takes ~5 min to prep):
# !python scripts/prep_sgcc.py

# For 20K consumers (recommended first try, ~3 min prep):
# !python scripts/prep_sgcc.py --subsample 20000 --max-days 1034

# For safest/fastest test (5K consumers, 365 days):
os.system("python scripts/prep_sgcc.py --subsample 5000 --max-days 365")

# ── CELL 6: Train the model ─────────────────────────────────
os.system("python src/training/train_hybrid.py --from-processed")

# ── CELL 7: Check results ───────────────────────────────────
os.system("python scripts/check_results.py")

# ── CELL 8: Download trained models ──────────────────────────
# This creates a zip of all saved models to download to your PC
import shutil
shutil.make_archive("/content/trained_models", "zip", 
                    os.path.join(PROJECT_PATH, "models", "saved"))
shutil.make_archive("/content/trained_cache", "zip",
                    os.path.join(PROJECT_PATH, "data", "processed"))
print("Models zipped! Download from Files panel on the left.")

from google.colab import files
files.download("/content/trained_models.zip")
files.download("/content/trained_cache.zip")
print("Download started!")
