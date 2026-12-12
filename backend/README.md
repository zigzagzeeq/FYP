# Fleet Security backend

Python backend for the fleet anomaly detection project. It reuses the exact
logic of the Streamlit dashboard, moved into `core/` with no Streamlit in it.

## Layout

    backend/
    ├── core/
    │   ├── config.py     paths and thresholds (set FYP_DIR to change the project root)
    │   ├── ingest.py     read and validate uploaded JSON/CSV
    │   ├── pipeline.py   clean, segment into trips, engineer features
    │   ├── scoring.py    load models, score trips with the saved threshold
    │   ├── triage.py     Flagged / Fuel alert / Low activity / Cleared / Parked
    │   ├── routes.py     route map data for one trip
    │   └── feedback.py   operator verdicts: log + online model update
    ├── tests/
    │   ├── test_core.py      unit tests
    │   ├── parity_check.py   proves core == dashboard
    │   └── synthetic.py      made-up telemetry for tests
    ├── requirements.txt
    └── app.py            (Flow 2: FastAPI endpoints)

## Run the checks

    cd backend
    pip install -r requirements.txt
    python -m pytest tests -q
    python tests/parity_check.py                          # synthetic data
    python tests/parity_check.py ../fleet_security_dashboard.py "C:\path\to\your\json_folder"

The models are read from `../models/` and verdicts are written to `../logs/`,
the same files the dashboard uses.
