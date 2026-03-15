import os
import sys
import joblib
import pandas as pd
from flask import Flask, render_template

# allow importing project modules
DASHBOARD_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(DASHBOARD_DIR)
sys.path.insert(0, PROJECT_ROOT)

import config

app = Flask(__name__)

def load_cache():
    if not os.path.exists(config.DEMO_CACHED_DATA):
        return None
    return joblib.load(config.DEMO_CACHED_DATA)

cache = load_cache()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/overview")
def overview():

    metrics = cache["metrics"]
    labels = cache["labels"]

    n_total = len(labels)
    n_theft = int(labels.sum())
    n_normal = n_total - n_theft

    return render_template(
        "overview.html",
        metrics=metrics,
        n_total=n_total,
        n_theft=n_theft,
        n_normal=n_normal
    )

@app.route("/consumer/<int:id>")
def consumer(id):

    consumption = cache["consumption_df"].iloc[id].values.tolist()

    return render_template(
        "consumer.html",
        consumer=id,
        consumption=consumption
    )

@app.route("/prediction/<int:id>")
def prediction(id):

    proba = float(cache["y_proba"][id])
    pred = int(cache["y_pred"][id])

    return render_template(
        "prediction.html",
        probability=proba,
        prediction=pred
    )

@app.route("/performance")
def performance():

    metrics = cache["metrics"]

    return render_template(
        "performance.html",
        metrics=metrics
    )

if __name__ == "__main__":
    app.run(debug=True)