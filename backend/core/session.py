"""The working session: everything one operator does, as plain methods.

This is the Streamlit dashboard's `st.session_state` turned into an object.
app.py only translates HTTP into calls on these methods, so all the behaviour
can be tested without a web server.

Single user by design (a local demo): one Session holds the current upload,
the audit results and which trips have been reviewed.
"""
import glob
import os
import shutil
import tempfile
import threading

import numpy as np
import pandas as pd

from . import config, feedback, impact, ingest, pipeline, routes, scanner, scoring, triage
from .serialize import clean, records

VERDICT_LABEL = {feedback.CONFIRMED: "Confirmed", feedback.DISMISSED: "Dismissed"}
DECISIONS = {"confirmed": feedback.CONFIRMED, "dismissed": feedback.DISMISSED}
ALERT_MIN, ALERT_MAX = 0.5, 500.0


class ApiError(Exception):
    """An error the client should see: HTTP status, message and any data notes."""

    def __init__(self, status, detail, messages=None):
        super().__init__(detail)
        self.status = status
        self.detail = detail
        self.messages = messages or {}


def _msgs(m):
    return {"info": list(m.info), "warnings": list(m.warnings), "errors": list(m.errors)}


class Session:
    def __init__(self, bundle=None, log_path=None, online_path=None, staging_dir=None):
        self.bundle = bundle if bundle is not None else scoring.load_models()
        self.log_path = log_path or config.FEEDBACK_LOG
        self.online_path = online_path or config.ONLINE_MODEL_PATH
        self.staging_dir = staging_dir or tempfile.mkdtemp(prefix="fleet_staging_")
        os.makedirs(self.staging_dir, exist_ok=True)
        self.lock = threading.RLock()
        self.fuel_alert_l = config.DEFAULT_FUEL_ALERT_L
        self._clear_data()

    # ── internal state ────────────────────────────────────────────────
    def _clear_data(self):
        self.mode = None            # "json" or "csv"
        self.features_df = None
        self.points_df = None
        self.process_log = []
        self.messages = {"info": [], "warnings": [], "errors": []}
        self._clear_results()

    def _clear_results(self):
        self.scored = None
        self.parked = None
        self.results = None
        self.reviewed = {}          # trip_id -> feedback.CONFIRMED / DISMISSED

    def _need_features(self):
        if self.features_df is None:
            raise ApiError(409, "No data processed yet. Upload files and call /process first.")

    def _need_results(self):
        if self.results is None:
            raise ApiError(409, "No audit results yet. Run the audit first.")

    # ── health ────────────────────────────────────────────────────────
    def health(self):
        with self.lock:
            return {
                "status": "ok",
                **self.bundle.status(),
                "has_data": self.features_df is not None,
                "has_results": self.results is not None,
                "mode": self.mode,
                "gps_available": self.points_df is not None,
                "fuel_alert_l": self.fuel_alert_l,
            }

    # ── upload (staging) ──────────────────────────────────────────────
    def stage(self, files, reset=False):
        """Save uploaded files to a staging folder. files: list of (name, bytes).
        Send big uploads in several batches (reset=True on the first)."""
        with self.lock:
            if reset:
                shutil.rmtree(self.staging_dir, ignore_errors=True)
                os.makedirs(self.staging_dir, exist_ok=True)
            added, skipped = 0, []
            for name, content in files:
                base = os.path.basename(name or "")
                if not base.lower().endswith((".json", ".csv")):
                    skipped.append(base or "(no name)")
                    continue
                with open(os.path.join(self.staging_dir, base), "wb") as f:
                    f.write(content)
                added += 1
            return {"added": added, "skipped": skipped,
                    "staged_total": len(os.listdir(self.staging_dir))}

    def staged_files(self):
        return sorted(os.listdir(self.staging_dir))

    # ── processing ────────────────────────────────────────────────────
    def process(self):
        """Run the pipeline on everything staged."""
        with self.lock:
            names = self.staged_files()
            jsons = [n for n in names if n.lower().endswith(".json")]
            csvs = [n for n in names if n.lower().endswith(".csv")]
            if not names:
                raise ApiError(400, "Nothing staged. Upload files first.")
            if jsons:
                files = []
                for n in jsons:
                    with open(os.path.join(self.staging_dir, n), "rb") as f:
                        files.append((n, f.read()))
                extra = ([f"{len(csvs)} CSV file(s) ignored because JSON telemetry was uploaded."]
                         if csvs else [])
                return self._process_json(files, extra_warnings=extra)
            extra = ([f"Only the first of {len(csvs)} CSV files was used: {csvs[0]}"]
                     if len(csvs) > 1 else [])
            return self._process_csv(os.path.join(self.staging_dir, csvs[0]), extra)

    def process_folder(self, folder):
        """Process every .json in a folder on the machine the server runs on
        (handy locally: no need to upload 900 files)."""
        with self.lock:
            if not folder or not os.path.isdir(folder):
                raise ApiError(404, f"Folder not found: {folder}")
            paths = sorted(glob.glob(os.path.join(folder, "*.json")))
            if not paths:
                raise ApiError(400, "No JSON files found in that folder.")
            files = []
            for p in paths:
                with open(p, "rb") as f:
                    files.append((os.path.basename(p), f.read()))
            return self._process_json(files)

    def _process_json(self, files, extra_warnings=()):
        res = pipeline.run_pipeline(files)
        msg = _msgs(res.messages)
        msg["warnings"].extend(extra_warnings)
        if not res.ok:
            raise ApiError(422, " ".join(msg["errors"]) or "Could not process these files.", msg)
        self._clear_results()
        self.mode = "json"
        self.features_df, self.points_df = res.features_df, res.points_df
        self.process_log, self.messages = list(res.log), msg
        return self.summary()

    def _process_csv(self, path, extra_warnings=()):
        m = ingest.Messages()
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            raise ApiError(422, f"Could not read the CSV: {exc}")
        ok = ingest.validate_feature_csv(df, self.bundle.feature_cols, m)
        msg = _msgs(m)
        msg["warnings"].extend(extra_warnings)
        if not ok:
            raise ApiError(422, " ".join(msg["errors"]), msg)
        self._clear_results()
        self.mode = "csv"
        self.features_df, self.points_df = df, None
        self.process_log = [f"{len(df)} trips loaded from CSV"]
        self.messages = msg
        return self.summary()

    def summary(self):
        """The 'Fleet summary' numbers."""
        with self.lock:
            self._need_features()
            f = self.features_df
            fuel = float(f["fuel_consumed_L"].sum()) if "fuel_consumed_L" in f.columns else 0.0
            return clean({
                "mode": self.mode,
                "trips_segmented": len(f),
                "vehicles": int(f["vehicle_id"].nunique()),
                "distance_km": float(f["total_km"].sum()),
                "fuel_tracked_l": fuel,
                "gps_available": self.points_df is not None,
                "log": self.process_log,
                "messages": self.messages,
            })

    # ── audit ─────────────────────────────────────────────────────────
    def audit(self, fuel_alert_l=None):
        """Score the processed trips and work out each one's status."""
        with self.lock:
            self._need_features()
            if not self.bundle.ready or self.bundle.feature_cols is None:
                missing = ", ".join(self.bundle.missing_files or []) or "feature_cols.json"
                raise ApiError(503, f"Detection model not loaded (missing: {missing}). "
                                    "Run the training notebook and copy the model files to models/.")
            if fuel_alert_l is not None:
                self._set_alert(fuel_alert_l)
            trips, parked = scoring.split_parked(self.features_df)
            self.scored = scoring.score_trips(self.bundle, trips)
            self.parked = parked
            self._retriage()
            return self.kpis()

    def _set_alert(self, value):
        value = float(value)
        if not (ALERT_MIN <= value <= ALERT_MAX):
            raise ApiError(422, f"Fuel alert must be between {ALERT_MIN:g} and {ALERT_MAX:g} litres.")
        self.fuel_alert_l = value

    def set_fuel_alert(self, value):
        """Change the alert limit; statuses are recomputed (no re-scoring needed)."""
        with self.lock:
            self._set_alert(value)
            if self.scored is not None:
                self._retriage()
            return {"fuel_alert_l": self.fuel_alert_l,
                    "kpis": self.kpis() if self.results is not None else None}

    def _retriage(self):
        self.results = triage.build_results(self.scored, self.parked, self.points_df,
                                            self.fuel_alert_l)

    def kpis(self):
        with self.lock:
            self._need_results()
            out = triage.summarise(self.results, self.reviewed.keys())
            out.update({"fuel_alert_l": self.fuel_alert_l, "threshold": self.bundle.threshold,
                        "low_activity_km": config.LOW_ACTIVITY_KM,
                        "low_activity_l": config.LOW_ACTIVITY_L})
            return clean(out)

    # ── trips ─────────────────────────────────────────────────────────
    def _column(self, name):
        r = self.results
        return r[name] if name in r.columns else pd.Series(np.nan, index=r.index)

    def _table(self):
        r = self.results
        t = pd.DataFrame({
            "trip_id": r["trip_id"],
            "vehicle_id": r["vehicle_id"],
            "start_time": self._column("start_time"),
            "distance_km": self._column("total_km"),
            "peak_speed_kmh": self._column("speed_max"),
            "stationary_fuel_drop_l": self._column("suspicious_fuel_drop_L"),
            "largest_single_drop_l": r["Largest single drop (L)"],
            "confidence": r["Confidence"],
            "online_score": r["Online model (%)"],
            "model_status": r["Status_"],
            "needs_review": r["needs_review"],
            "is_parked": r["is_parked"],
        })
        verdict = t["trip_id"].map(lambda i: VERDICT_LABEL.get(self.reviewed.get(i)))
        t["verdict"] = verdict
        t["status"] = np.where(verdict.notna(), verdict, t["model_status"])
        # Flagged first, parked last; keep original order within a status (stable sort)
        rank = t["model_status"].map({s: i for i, s in enumerate(triage.STATUS_ORDER)})
        return t.iloc[np.argsort(rank.values, kind="stable")]

    def trips(self, status=None, vehicle=None, pending_only=False, limit=5000, offset=0):
        with self.lock:
            self._need_results()
            t = self._table()
            if status:
                t = t[t["status"].str.lower() == status.lower()]
            if vehicle is not None and str(vehicle) != "":
                t = t[t["vehicle_id"].astype(str) == str(vehicle)]
            if pending_only:
                t = t[t["needs_review"] & t["verdict"].isna()]
            total = len(t)
            page = t.iloc[offset: offset + limit]
            return {"total": total, "offset": offset, "trips": records(page)}

    def _row(self, trip_id):
        self._need_results()
        m = self.results[self.results["trip_id"] == trip_id]
        if m.empty:
            raise ApiError(404, f"Trip not found: {trip_id}")
        return m.iloc[0]

    def trip_detail(self, trip_id):
        with self.lock:
            row = self._row(trip_id)
            line = self._table()
            line = line[line["trip_id"] == trip_id].iloc[0].to_dict()
            hour = int(row["start_hour"]) if "start_hour" in row and pd.notna(row["start_hour"]) else 0
            outside = bool(hour < 6 or hour >= 22)
            idle_s = row.get("idle_time_s", 0)
            return clean({
                **line,
                "start_hour": hour,
                "outside_operating_hours": outside,
                "idle_minutes": (0 if pd.isna(idle_s) else idle_s) / 60,
                "reviewed": trip_id in self.reviewed,
                "features": row.to_dict(),
            })

    def route(self, trip_id):
        with self.lock:
            self._row(trip_id)                       # 404 for an unknown trip
            if self.points_df is None:
                return {"available": False,
                        "reason": "The route map needs GPS points, which are only kept when you "
                                  "upload the raw JSON files. It is not available in CSV mode."}
            data = routes.route_for_trip(self.points_df, trip_id)
            if data is None:
                return {"available": False,
                        "reason": "Not enough valid GPS points to draw this trip."}
            return {"available": True, **data}

    # ── verdicts ──────────────────────────────────────────────────────
    def record_verdict(self, trip_id, decision):
        with self.lock:
            if decision not in DECISIONS:
                raise ApiError(422, "decision must be 'confirmed' or 'dismissed'.")
            row = self._row(trip_id)
            if not bool(row["needs_review"]):
                raise ApiError(409, f"{trip_id} is not in the review queue "
                                    f"(status: {row['Status_']}).")
            if trip_id in self.reviewed:
                raise ApiError(409, f"{trip_id} already has a verdict.")
            label = DECISIONS[decision]
            out = feedback.record_verdict(row.to_dict(), label, self.bundle,
                                          log_path=self.log_path, online_path=self.online_path)
            self.reviewed[trip_id] = label
            return {"trip_id": trip_id, "verdict": VERDICT_LABEL[label], **out,
                    "kpis": self.kpis()}

    def verdict_log(self):
        with self.lock:
            log = feedback.read_log(self.log_path)
            return {"total": len(log),
                    "confirmed": int((log["true_label"] == 1).sum()) if len(log) else 0,
                    "dismissed": int((log["true_label"] == 0).sum()) if len(log) else 0,
                    "rows": records(log)}

    def clear_verdict_log(self):
        with self.lock:
            existed = os.path.exists(self.log_path)
            if existed:
                os.remove(self.log_path)
            return {"deleted": existed,
                    "note": "The online model keeps what it has already learned."}

    # ── impact and scanner ────────────────────────────────────────────
    def impact(self):
        with self.lock:
            return {"measured": impact.from_log(feedback.read_log(self.log_path)),
                    "simulation": impact.simulation()}

    def scan(self, folder=None):
        folder = folder or config.DATA_RAW_DIR
        try:
            rows, summary = scanner.scan_folder(folder)
        except FileNotFoundError as exc:
            raise ApiError(404, str(exc))
        except ValueError as exc:
            raise ApiError(400, str(exc))
        return {"folder": folder, "summary": summary, "files": clean(rows)}
