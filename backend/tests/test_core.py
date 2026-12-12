"""Unit tests for backend/core. Run from the backend folder:  python -m pytest tests -q"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import synthetic as syn                                   # noqa: E402
from core import config, feedback, ingest, pipeline, routes, scoring, triage  # noqa: E402

FEATURES = ["is_night", "speed_max", "total_km", "speed_mean"]


@pytest.fixture(scope="module")
def result():
    res = pipeline.run_pipeline(syn.telemetry_files())
    assert res.ok, res.messages.errors
    return res


@pytest.fixture()
def bundle():
    return scoring.ModelBundle(
        model=syn.RuleModel(FEATURES), scaler=syn.IdentityTransform(),
        imputer=syn.IdentityTransform(), online_model=syn.FakeOnline(),
        feature_cols=FEATURES, threshold=0.5, missing_files=[])


# ── ingest ────────────────────────────────────────────────────────────
def test_vehicle_ids_from_file_names():
    assert ingest.vehicle_from_filename("3_14_7.json", 1000)[0] == 7
    assert ingest.vehicle_from_filename("truck12.json", 1000)[:4] == (12, None, None, "last number in name")
    assert ingest.vehicle_from_filename("abc.json", 1005)[0] == 1005


def test_bad_json_is_a_warning_not_a_crash():
    msg = ingest.Messages()
    df = ingest.parse_json_files([("1_1_1.json", b"not json")], msg)
    assert df is None and msg.warnings


def test_missing_required_columns_is_an_error():
    msg = ingest.Messages()
    _, ok = ingest.validate_telemetry(pd.DataFrame({"datetime": [1]}), msg)
    assert not ok and "speed" in msg.errors[0]


def test_feature_csv_validation():
    msg = ingest.Messages()
    assert not ingest.validate_feature_csv(pd.DataFrame({"a": [1]}), None, msg)
    msg = ingest.Messages()
    ok = ingest.validate_feature_csv(pd.DataFrame({"trip_id": [1], "vehicle_id": [1], "total_km": [1]}),
                                     ["x"], msg)
    assert ok and msg.warnings


# ── pipeline ──────────────────────────────────────────────────────────
def test_pipeline_finds_expected_segments(result):
    ids = set(result.features_df["trip_id"])
    assert "V1_T0001" in ids and "V1_T0002" in ids      # two ignition trips
    assert "V1_PARKED" in ids                           # parked stretches
    assert "V2_T0001" in ids
    assert any(i.startswith("V3_T") for i in ids)       # time-gap fallback


def test_pipeline_removes_duplicate_and_logs_steps(result):
    assert any("1 duplicates removed" in line for line in result.log)
    assert len(result.points_df) > 0
    assert {"trip_id", "datetime", "latitude", "longitude", "speed", "fuel_delta"} <= set(result.points_df.columns)


def test_pipeline_rejects_missing_columns():
    res = pipeline.run_pipeline([("1_1_1.json", b'[[[{"datetime": "2024-01-01 00:00:00"}]]]')])
    assert not res.ok and res.messages.errors


# ── scoring ───────────────────────────────────────────────────────────
def test_split_parked(result):
    trips, parked = scoring.split_parked(result.features_df)
    assert len(parked) >= 1 and parked["trip_id"].str.endswith("_PARKED").all()
    assert not trips["trip_id"].str.endswith("_PARKED").any()


def test_score_trips_adds_columns_and_flags(result, bundle):
    trips, _ = scoring.split_parked(result.features_df)
    scored = scoring.score_trips(bundle, trips)
    assert {"Confidence", "Detection", "Online model (%)"} <= set(scored.columns)
    flagged = set(scored.loc[scored["Detection"] == 1, "trip_id"])
    assert "V2_T0002" in flagged or "V2_T0001" in flagged   # the night trip
    assert "V1_T0001" not in flagged                        # normal morning trip


def test_score_trips_requires_model():
    with pytest.raises(RuntimeError):
        scoring.score_trips(scoring.ModelBundle(), pd.DataFrame())


def test_missing_feature_filled_with_zero(result, bundle):
    bundle.feature_cols = FEATURES + ["not_in_data"]
    bundle.model = syn.RuleModel(bundle.feature_cols)
    trips, _ = scoring.split_parked(result.features_df)
    scoring.score_trips(bundle, trips)       # must not raise


# ── triage ────────────────────────────────────────────────────────────
def _results(result, bundle, alert=5.0):
    trips, parked = scoring.split_parked(result.features_df)
    scored = scoring.score_trips(bundle, trips)
    return triage.build_results(scored, parked, result.points_df, alert)


def test_statuses(result, bundle):
    res = _results(result, bundle).set_index("trip_id")
    assert res.loc["V1_T0001", "Status_"] == "Cleared"
    assert res.loc["V1_T0002", "Status_"] == "Fuel alert"       # 8 L drop >= 5 L
    assert res.loc["V1_PARKED", "Status_"] == "Parked"
    night = res.loc["V2_T0001"] if "V2_T0001" in res.index else None
    flagged_night = res[(res["vehicle_id"] == 2) & (res["Detection"] == 1)]
    assert len(flagged_night) == 1
    assert flagged_night["Status_"].iloc[0] == "Low activity"   # never moved


def test_alert_threshold_is_adjustable(result, bundle):
    res = _results(result, bundle, alert=20.0).set_index("trip_id")
    assert res.loc["V1_T0002", "Status_"] != "Fuel alert"


def test_needs_review_and_summary(result, bundle):
    res = _results(result, bundle)
    review = set(res.loc[res["needs_review"], "trip_id"])
    assert "V1_T0002" in review
    assert not res.loc[res["is_low"], "needs_review"].any()
    s = triage.summarise(res, reviewed_ids=[])
    assert s["awaiting_review"] == len(review)
    assert s["n_trips"] == int((~res["is_parked"]).sum())
    assert 0 <= s["flag_rate_pct"] <= 100


def test_largest_drop_has_no_negative_zero(result, bundle):
    res = _results(result, bundle)
    vals = res["Largest single drop (L)"].dropna()
    assert not any(str(v).startswith("-") for v in vals)


def test_csv_mode_has_no_points(result, bundle):
    trips, _ = scoring.split_parked(result.features_df)
    scored = scoring.score_trips(bundle, trips)
    res = triage.build_results(scored, None, None)
    assert res["Largest single drop (L)"].isna().all()
    assert not res["is_alert"].any()


# ── routes ────────────────────────────────────────────────────────────
def test_route_json_for_fuel_trip(result):
    r = routes.route_for_trip(result.points_df, "V1_T0002")
    assert r is not None and r["n_points"] >= 2
    assert any("Fuel drop" in f["label"] for f in r["fuel"])
    import json
    json.dumps(r)        # must be JSON-safe


def test_route_ignores_zero_zero_fix(result):
    pts = result.points_df[result.points_df["trip_id"].str.startswith("V3_")]
    assert not ((pts["latitude"] == 0) & (pts["longitude"] == 0)).all()
    r = routes.route_view_data(pts[pts["trip_id"] == pts["trip_id"].iloc[0]])
    if r is not None:
        assert (r["segments"][["lat0", "lat1"]].abs() > 1e-6).all().all()


def test_route_none_when_too_few_points():
    pts = pd.DataFrame({"latitude": [3.1], "longitude": [101.6],
                        "datetime": ["2024-01-01"], "speed": [0]})
    assert routes.route_view_data(pts) is None
    assert routes.route_for_trip(None, "x") is None


# ── feedback ──────────────────────────────────────────────────────────
def test_verdict_logs_and_teaches(tmp_path, bundle, monkeypatch):
    monkeypatch.setattr(feedback.joblib, "dump", lambda obj, path: open(path, "w").write("x"))
    row = {"trip_id": "V1_T0002", "vehicle_id": 1, "suspicious_fuel_drop_L": 8.0,
           "speed_max": 0, "is_parked": False, **{c: 1.0 for c in FEATURES}}
    log = str(tmp_path / "logs" / "feedback_log.csv")
    out = feedback.record_verdict(row, feedback.CONFIRMED, bundle,
                                  log_path=log, online_path=str(tmp_path / "online.pkl"))
    assert out["online_updated"] and out["true_label"] == 1
    assert bundle.online_model.seen[0][1] == 1
    feedback.record_verdict(row, feedback.DISMISSED, bundle,
                            log_path=log, online_path=str(tmp_path / "online.pkl"))
    df = feedback.read_log(log)
    assert list(df["true_label"]) == [1, 0] and len(df) == 2


def test_parked_verdict_is_logged_but_not_learned(tmp_path, bundle):
    row = {"trip_id": "V1_PARKED", "is_parked": True}
    log = str(tmp_path / "f.csv")
    out = feedback.record_verdict(row, feedback.CONFIRMED, bundle, log_path=log)
    assert not out["online_updated"] and bundle.online_model.seen == []
    assert len(feedback.read_log(log)) == 1


def test_invalid_decision_rejected(bundle):
    with pytest.raises(ValueError):
        feedback.record_verdict({"trip_id": "x"}, "Not yet reviewed", bundle)


def test_read_log_empty(tmp_path):
    assert feedback.read_log(str(tmp_path / "none.csv")).empty
