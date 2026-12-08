"""
train_model.py
---------------
Trains the no-show prediction model and exports everything the Flask
app needs: the trained model, the neighbourhood frequency table, and
summary stats (class balance, feature importance, metrics) for the
dashboard.

Run this once before starting app.py:
    python train_model.py
"""

import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

DATA_PATH = "data/KaggleV2-May-2016.csv"
MODEL_PATH = "model/model.pkl"
META_PATH = "model/meta.json"
STATS_PATH = "model/stats.json"
RANDOM_STATE = 42

FEATURE_COLUMNS = [
    "Age", "Gender", "Scholarship", "Hypertension", "Diabetes",
    "Alcoholism", "Handcap", "SMS_received", "WaitingDays",
    "NeighbourhoodFreq",
]


def load_and_clean(path):
    df = pd.read_csv(path)
    df = df.rename(columns={"Hipertension": "Hypertension", "No-show": "NoShow"})
    df["ScheduledDay"] = pd.to_datetime(df["ScheduledDay"])
    df["AppointmentDay"] = pd.to_datetime(df["AppointmentDay"])
    df = df[(df["Age"] >= 0) & (df["Age"] <= 115)]
    df["NoShow"] = df["NoShow"].map({"Yes": 1, "No": 0})
    df["Gender"] = df["Gender"].map({"F": 0, "M": 1})
    return df


def engineer_features(df):
    df = df.copy()
    df["WaitingDays"] = (
        df["AppointmentDay"].dt.normalize() - df["ScheduledDay"].dt.normalize()
    ).dt.days.clip(lower=0)

    neigh_freq = df["Neighbourhood"].value_counts(normalize=True)
    df["NeighbourhoodFreq"] = df["Neighbourhood"].map(neigh_freq)

    neighbourhood_lookup = neigh_freq.to_dict()
    default_freq = float(neigh_freq.median())

    X = df[FEATURE_COLUMNS]
    y = df["NoShow"]
    return X, y, neighbourhood_lookup, default_freq


def main():
    df = load_and_clean(DATA_PATH)
    X, y, neighbourhood_lookup, default_freq = engineer_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300, max_depth=12, class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }
    print("Test metrics:", metrics)

    joblib.dump(model, MODEL_PATH)

    meta = {
        "feature_columns": FEATURE_COLUMNS,
        "neighbourhood_lookup": neighbourhood_lookup,
        "default_neighbourhood_freq": default_freq,
        "neighbourhoods": sorted(neighbourhood_lookup.keys()),
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    importances = dict(zip(FEATURE_COLUMNS, model.feature_importances_.round(4)))
    importances = dict(sorted(importances.items(), key=lambda kv: kv[1], reverse=True))

    stats = {
        "n_rows": int(len(df)),
        "noshow_rate": round(float(y.mean()), 4),
        "metrics": metrics,
        "feature_importance": {k: float(v) for k, v in importances.items()},
    }
    with open(STATS_PATH, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved metadata to {META_PATH}")
    print(f"Saved stats to {STATS_PATH}")


if __name__ == "__main__":
    main()
