"""Loading the saved models and scoring trips.

Same logic as the dashboard: drop the label-defining columns, impute, scale,
predict with the ensemble, apply the tuned threshold, and add the online
model's score as a second opinion.
"""
import json
import os
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from . import config

# Columns never fed to the model (identifiers, labels, label-defining features)
DROP_COLS = [
    "trip_id", "vehicle_id", "start_time", "end_time",
    "is_anomaly", "anomaly_score",
    "flag_fuel_theft", "flag_aggressive", "flag_afterhours",
    "flag_abnormal_fuel", "flag_long_trip",
    "suspicious_fuel_drop_L", "is_afterhours", "fuel_per_100km", "duration_min",
]


@dataclass
class ModelBundle:
    model: object = None
    scaler: object = None
    imputer: object = None
    online_model: object = None
    feature_cols: list = None
    threshold: float = config.DEFAULT_THRESHOLD
    threshold_from_file: bool = False
    missing_files: list = None

    @property
    def ready(self):
        return self.model is not None and self.scaler is not None and self.imputer is not None

    def status(self):
        """What the /health endpoint reports."""
        return {
            "detection_model_ready": self.ready,
            "missing_files": self.missing_files or [],
            "online_learning_available": self.online_model is not None,
            "threshold": self.threshold,
            "threshold_from_file": self.threshold_from_file,
            "n_features": len(self.feature_cols) if self.feature_cols else None,
        }


def load_models():
    """Load every saved model file that exists."""
    b = ModelBundle()
    required = [config.ENSEMBLE_MODEL_PATH, config.SCALER_PATH, config.IMPUTER_PATH]
    b.missing_files = [os.path.basename(f) for f in required if not os.path.exists(f)]
    if not b.missing_files:
        b.model = joblib.load(config.ENSEMBLE_MODEL_PATH)
        b.scaler = joblib.load(config.SCALER_PATH)
        b.imputer = joblib.load(config.IMPUTER_PATH)

    if os.path.exists(config.ONLINE_MODEL_PATH):
        b.online_model = joblib.load(config.ONLINE_MODEL_PATH)

    if os.path.exists(config.FEATURE_COLS_PATH):
        with open(config.FEATURE_COLS_PATH, "r") as f:
            b.feature_cols = json.load(f)

    if os.path.exists(config.THRESHOLD_PATH):
        try:
            with open(config.THRESHOLD_PATH, "r") as f:
                b.threshold = float(json.load(f)["threshold"])
            b.threshold_from_file = True
        except Exception:
            b.threshold = config.DEFAULT_THRESHOLD
    return b


def split_parked(features_df):
    """Parked stretches are not trips and were never in the training data."""
    mask = features_df["trip_id"].astype(str).str.endswith("_PARKED")
    return (features_df[~mask].reset_index(drop=True),
            features_df[mask].reset_index(drop=True))


def score_trips(bundle, trips_df):
    """Score real trips (parked stretches removed beforehand).

    Returns a copy with 'Confidence' (%), 'Detection' (0/1) and 'Online model (%)'.
    """
    if not bundle.ready or bundle.feature_cols is None:
        raise RuntimeError("Detection model is not loaded.")
    df = trips_df.copy()

    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    for col in bundle.feature_cols:          # old CSVs may lack newer features
        if col not in X.columns:
            X[col] = 0
    X = X[bundle.feature_cols]               # enforce exact column order

    X_scaled = bundle.scaler.transform(bundle.imputer.transform(X))
    proba = bundle.model.predict_proba(X_scaled)[:, 1]
    df["Confidence"] = np.round(proba * 100, 1)
    df["Detection"] = (proba >= bundle.threshold).astype(int)

    scores = [np.nan] * len(df)
    if bundle.online_model is not None:
        try:
            xs = df.reindex(columns=bundle.feature_cols).fillna(0)
            scores = [round(100 * bundle.online_model.predict_proba_one(r).get(1, 0.0), 1)
                      for r in xs.to_dict("records")]
        except Exception:
            scores = [np.nan] * len(df)
    df["Online model (%)"] = scores
    return df
