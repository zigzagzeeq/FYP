"""Operator verdicts: write the log, teach the online model.

Same behaviour as the dashboard's "Record verdict" button:
  * every verdict is appended to logs/feedback_log.csv
  * the online (River) model learns from it and is saved again
  * parked stretches are logged but the model does not learn from them,
    because they were never in the training data
"""
import os
from datetime import datetime

import joblib
import pandas as pd

from . import config

CONFIRMED = "Confirmed incident"
DISMISSED = "Authorised — dismiss flag"
VALID_DECISIONS = (CONFIRMED, DISMISSED)


def record_verdict(trip_row, decision, bundle, *,
                   log_path=None, online_path=None):
    """Record one verdict.

    trip_row : dict-like with the trip's feature values and trip_id etc.
    decision : CONFIRMED or DISMISSED
    bundle   : ModelBundle (its online_model is updated in place)
    Returns {"true_label", "online_updated", "note"}.
    """
    if decision not in VALID_DECISIONS:
        raise ValueError(f"decision must be one of {VALID_DECISIONS}")
    log_path = log_path or config.FEEDBACK_LOG
    online_path = online_path or config.ONLINE_MODEL_PATH

    true_label = 1 if decision == CONFIRMED else 0
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "trip_id": trip_row.get("trip_id"),
        "vehicle_id": trip_row.get("vehicle_id", ""),
        "decision": decision,
        "true_label": true_label,
        "fuel_drop": trip_row.get("suspicious_fuel_drop_L", 0),
        "speed_max": trip_row.get("speed_max", 0),
    }
    new = pd.DataFrame([entry])
    if os.path.exists(log_path):
        new.to_csv(log_path, mode="a", header=False, index=False)
    else:
        new.to_csv(log_path, index=False)

    is_parked = bool(trip_row.get("is_parked", False))
    online_updated = False
    if is_parked:
        note = "parked stretch, online model not updated"
    elif bundle.online_model is None or bundle.feature_cols is None:
        note = "online model not loaded"
    else:
        xi = {c: (0 if pd.isna(trip_row.get(c)) else trip_row.get(c))
              for c in bundle.feature_cols}
        bundle.online_model.learn_one(xi, true_label)
        joblib.dump(bundle.online_model, online_path)
        online_updated = True
        note = "online model updated"
    return {"true_label": true_label, "online_updated": online_updated, "note": note}


def read_log(log_path=None):
    """The verdict log as a DataFrame (empty if none yet)."""
    log_path = log_path or config.FEEDBACK_LOG
    if not os.path.exists(log_path):
        return pd.DataFrame(columns=["timestamp", "trip_id", "vehicle_id", "decision",
                                     "true_label", "fuel_drop", "speed_max"])
    return pd.read_csv(log_path)
