"""Paths and tunable thresholds.

Folder layout (backend/ sits next to dashboard/, models/ and logs/):

    FYP/
    ├── backend/     <- this package
    ├── dashboard/   <- the Streamlit dashboard (unchanged, kept as fallback)
    ├── models/      <- ensemble_model.pkl, scaler.pkl, imputer.pkl, ...
    ├── logs/        <- feedback_log.csv
    └── data/

Set the FYP_DIR environment variable to use a different root.
"""
import os

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FYP_DIR = os.environ.get("FYP_DIR") or os.path.dirname(BACKEND_DIR)

MODELS_DIR = os.path.join(FYP_DIR, "models")
LOGS_DIR = os.path.join(FYP_DIR, "logs")

ENSEMBLE_MODEL_PATH = os.path.join(MODELS_DIR, "ensemble_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
IMPUTER_PATH = os.path.join(MODELS_DIR, "imputer.pkl")
ONLINE_MODEL_PATH = os.path.join(MODELS_DIR, "online_model.pkl")
FEATURE_COLS_PATH = os.path.join(MODELS_DIR, "feature_cols.json")
THRESHOLD_PATH = os.path.join(MODELS_DIR, "threshold.json")
FEEDBACK_LOG = os.path.join(LOGS_DIR, "feedback_log.csv")

# Used when threshold.json is missing
DEFAULT_THRESHOLD = 0.50

# Route map
FUEL_DROP_MARK_L = 1.0     # stationary fuel drop of at least this many litres gets a marker
STOP_MIN_MINUTES = 3       # stationary stretches at least this long get a marker

# "Low activity": flagged by the model but barely moved and barely used fuel
LOW_ACTIVITY_KM = 0.1
LOW_ACTIVITY_L = 0.5

# Operator-adjustable alert: largest SINGLE stationary fuel drop (litres)
DEFAULT_FUEL_ALERT_L = 5.0
