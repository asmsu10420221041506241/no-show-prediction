"""
app.py
------
Flask backend for the No-Show Risk Console.

Run:
    python train_model.py      # once, to create model/model.pkl etc.
    python app.py               # starts the web app at http://127.0.0.1:5000
"""

import json
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

MODEL = joblib.load("model/model.pkl")
with open("model/meta.json") as f:
    META = json.load(f)

FEATURE_COLUMNS = META["feature_columns"]


def build_feature_row(payload):
    neighbourhood = payload.get("neighbourhood", "")
    freq = META["neighbourhood_lookup"].get(
        neighbourhood, META["default_neighbourhood_freq"]
    )

    row = {
        "Age": float(payload.get("age", 0)),
        "Gender": 1.0 if payload.get("gender") == "M" else 0.0,
        "Scholarship": 1.0 if payload.get("scholarship") else 0.0,
        "Hypertension": 1.0 if payload.get("hypertension") else 0.0,
        "Diabetes": 1.0 if payload.get("diabetes") else 0.0,
        "Alcoholism": 1.0 if payload.get("alcoholism") else 0.0,
        "Handcap": float(payload.get("handicap", 0)),
        "SMS_received": 1.0 if payload.get("sms_received") else 0.0,
        "WaitingDays": float(payload.get("waiting_days", 0)),
        "NeighbourhoodFreq": freq,
    }
    return [row[col] for col in FEATURE_COLUMNS]


@app.route("/")
def index():
    return render_template("index.html", neighbourhoods=META["neighbourhoods"])


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True)
    x = np.array([build_feature_row(payload)])
    proba = float(MODEL.predict_proba(x)[0, 1])

    if proba < 0.3:
        risk_level = "Low"
    elif proba < 0.6:
        risk_level = "Moderate"
    else:
        risk_level = "High"

    return jsonify({
        "probability": round(proba, 4),
        "risk_level": risk_level,
    })


if __name__ == "__main__":
    app.run(debug=True)
