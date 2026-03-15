# Hybrid Deep Learning Framework for Electricity Theft Detection in Smart Grids

A complete final-year AI/ML project that detects electricity theft from smart meter time-series data using a **Transformer Autoencoder + Isolation Forest + XGBoost** hybrid pipeline, with full SHAP explainability and an interactive Streamlit dashboard.

---

## 🏗️ Project Structure

```
proj-E.theft/
├── config.py                        # Central configuration
├── requirements.txt                 # Python dependencies
│
├── src/
│   ├── data/
│   │   ├── data_loader.py           # Load SGCC dataset / generate demo data
│   │   └── preprocessor.py         # Normalize + split
│   ├── features/
│   │   └── feature_engineering.py  # 16 statistical/temporal features
│   ├── models/
│   │   ├── transformer_autoencoder.py  # Deep anomaly detector (PyTorch)
│   │   ├── isolation_forest.py         # Classical anomaly detector
│   │   └── xgboost_classifier.py       # Hybrid XGBoost classifier
│   ├── training/
│   │   ├── train_autoencoder.py     # Train AE only
│   │   └── train_hybrid.py         # Full pipeline (main entry)
│   ├── evaluation/
│   │   ├── evaluator.py            # Metrics + plots
│   │   └── shap_explainer.py       # SHAP explanations
│   └── utils/
│       └── helpers.py              # Shared utilities
│
├── dashboard/
│   └── app.py                      # Streamlit dashboard (6 tabs)
│
├── data/
│   ├── raw/                        # Place sgcc_data.csv here
│   └── processed/                  # Auto-generated cached results
│
├── models/saved/                   # Saved model weights
└── outputs/
    ├── plots/                      # Generated plots (PNG)
    └── reports/                    # Evaluation reports
```

---

## ⚙️ Installation

```bash
# Create and activate virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# PyTorch (CPU-only, lighter download):
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## 🚀 Quick Start (Demo Mode – No Dataset Required)

```bash
# 1. Train all models with synthetic demo data
python src/training/train_hybrid.py --demo

# 2. Launch the interactive dashboard
streamlit run dashboard/app.py
```

Open your browser at `http://localhost:8501`

---

## 📂 Using Real SGCC Data

1. Download the SGCC dataset (available on Kaggle or IEEE DataPort).
2. Place the CSV file at `data/raw/sgcc_data.csv`.
3. Ensure the file has a `flag` column (0 = normal, 1 = theft) and remaining columns as daily readings.

```bash
python src/training/train_hybrid.py
streamlit run dashboard/app.py
```

---

## 🔬 Training Pipeline Steps

| Step | Module | Description |
|------|--------|-------------|
| 1 | `data_loader.py` | Load SGCC CSV, handle missing values via interpolation |
| 2 | `preprocessor.py` | MinMaxScaler normalization (fit on train only), 80/20 split |
| 3 | `feature_engineering.py` | Extract 16 statistical + temporal features per consumer |
| 4 | `transformer_autoencoder.py` | Train on normal consumers; compute reconstruction error scores |
| 5 | `isolation_forest.py` | Train on all consumers; compute normalized anomaly scores |
| 6 | `train_hybrid.py` | Assemble hybrid feature matrix (features + AE score + IF score) |
| 7 | `xgboost_classifier.py` | Train XGBoost on assembled features |
| 8 | `evaluator.py` | Accuracy, Precision, Recall, F1, ROC-AUC + plots |
| 9 | `shap_explainer.py` | SHAP TreeExplainer → global bar + per-consumer waterfall |

---

## 📊 Engineered Features

| Feature | Description |
|---------|-------------|
| `mean_consumption` | Average daily kWh |
| `std_consumption` | Daily usage variance |
| `peak_usage` | Maximum daily usage |
| `min_usage` | Minimum daily usage |
| `median_consumption` | Median kWh |
| `cv` | Coefficient of variation |
| `trend` | Linear trend slope (kWh/day) |
| `night_ratio` | Fraction of below-20th-percentile days |
| `zero_day_ratio` | Fraction of zero-consumption days |
| `weekend_avg` | Average weekend consumption |
| `weekday_avg` | Average weekday consumption |
| `weekend_weekday_ratio` | Weekend vs. weekday pattern ratio |
| `q25`, `q75`, `iqr` | Quartile statistics |
| `spike_ratio` | Fraction of days exceeding mean + 2σ |
| `transformer_anomaly_score` | Deep autoencoder reconstruction error [0,1] |
| `isolation_forest_score` | Isolation Forest anomaly score [0,1] |

---

## 📈 Dashboard Tabs

| Tab | Content |
|-----|---------|
| 🏠 Overview | KPI metrics, class distribution pie, theft probability histogram |
| 📈 Consumer Explorer | Daily consumption line chart + moving average, statistics |
| 🔍 Anomaly Analysis | AE and IF score gauges, 2D anomaly score scatter map |
| 🎯 Theft Prediction | Probability gauge, verdict badge, confidence bar chart |
| 📊 Model Performance | Metrics table, confusion matrix, ROC curve |
| 🔎 SHAP Explanations | Global feature importance bar, per-consumer waterfall plot |

---

## 🛠️ Individual Scripts

```bash
# Train autoencoder only
python src/training/train_autoencoder.py --demo

# Evaluate from cached results
python src/evaluation/evaluator.py --demo

# Run SHAP explanations
python src/evaluation/shap_explainer.py --demo --sample 5
```

---

## 📋 Requirements

- Python 3.9+
- CPU-only machine is sufficient (no GPU required)
- ~4 GB RAM for demo, ~16 GB for full SGCC dataset

---

## 🎓 Academic Context

**Project:** Hybrid Deep Learning Framework for Electricity Theft Detection in Smart Grids  
**Dataset:** SGCC Smart Meter Dataset (42,372 consumers × 1,035 days)  
**Framework:** PyTorch + scikit-learn + XGBoost + SHAP + Streamlit
