"""Tests for the HTTP layer (app.py): real requests against the real endpoints.

Needs fastapi and httpx installed (both are in requirements.txt):
    python -m pytest tests/test_api.py -v
"""
import os
import sys

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient                 # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import synthetic as syn                                   # noqa: E402
from app import create_app                                # noqa: E402
from core import scoring                                  # noqa: E402
from core.session import Session                          # noqa: E402

FEATURES = ["is_night", "speed_max", "total_km", "speed_mean"]


@pytest.fixture()
def client(tmp_path):
    bundle = scoring.ModelBundle(
        model=syn.RuleModel(FEATURES), scaler=syn.IdentityTransform(),
        imputer=syn.IdentityTransform(), online_model=syn.FakeOnline(),
        feature_cols=FEATURES, threshold=0.5, missing_files=[])
    session = Session(bundle=bundle, log_path=str(tmp_path / "fb.csv"),
                      online_path=str(tmp_path / "online.pkl"),
                      staging_dir=str(tmp_path / "staging"))
    with TestClient(create_app(session)) as c:
        yield c


def upload(client, files, reset=False):
    parts = [("files", (name, content, "application/json")) for name, content in files]
    return client.post("/upload", files=parts, params={"reset": str(reset).lower()})


@pytest.fixture()
def audited(client):
    assert upload(client, syn.telemetry_files(), reset=True).status_code == 200
    assert client.post("/process").status_code == 200
    assert client.post("/audit").status_code == 200
    return client


# ── basics ────────────────────────────────────────────────────────────
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["detection_model_ready"] is True
    assert body["has_data"] is False


def test_docs_page_exists(client):
    assert client.get("/docs").status_code == 200
    assert "/trips/{trip_id}/route" in client.get("/openapi.json").json()["paths"]


def test_cors_allows_the_frontend_origin(client):
    r = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_unknown_origin_is_not_allowed(client):
    r = client.get("/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in r.headers


# ── order of operations ───────────────────────────────────────────────
def test_calls_before_data_return_409_with_a_message(client):
    for path in ("/summary", "/kpis", "/trips"):
        r = client.get(path)
        assert r.status_code == 409 and "detail" in r.json()


# ── upload / process / audit ──────────────────────────────────────────
def test_upload_in_batches_then_process(client):
    files = syn.telemetry_files()
    a = upload(client, files[:1], reset=True).json()
    b = upload(client, files[1:] + [("readme.txt", b"hi")]).json()
    assert a["staged_total"] == 1 and b["staged_total"] == 3 and b["skipped"] == ["readme.txt"]
    s = client.post("/process").json()
    assert s["vehicles"] == 3 and s["mode"] == "json" and s["gps_available"] is True
    assert client.get("/summary").json()["trips_segmented"] == s["trips_segmented"]


def test_process_without_upload(client):
    r = client.post("/process")
    assert r.status_code == 400


def test_bad_file_returns_422_with_messages(client):
    upload(client, [("1_1_1.json", b"not json")], reset=True)
    r = client.post("/process")
    assert r.status_code == 422
    assert r.json()["messages"]["warnings"]


def test_process_folder(client, tmp_path):
    folder = tmp_path / "raw"
    folder.mkdir()
    for n, c in syn.telemetry_files():
        (folder / n).write_bytes(c)
    r = client.post("/process-folder", json={"folder": str(folder)})
    assert r.status_code == 200 and r.json()["vehicles"] == 3
    assert client.post("/process-folder", json={"folder": str(tmp_path / "x")}).status_code == 404


def test_audit_returns_kpis(audited):
    k = audited.get("/kpis").json()
    assert k["awaiting_review"] >= 1 and k["fuel_alert_l"] == 5.0


def test_audit_with_alert_limit_and_validation(client):
    upload(client, syn.telemetry_files(), reset=True)
    client.post("/process")
    assert client.post("/audit", json={"fuel_alert_l": 1.0}).json()["fuel_alert_l"] == 1.0
    assert client.post("/audit", json={"fuel_alert_l": 0.1}).status_code == 422
    assert client.post("/audit", json={"fuel_alert_l": 9999}).status_code == 422


def test_changing_settings_updates_statuses(audited):
    before = audited.get("/trips/V1_T0002").json()["status"]
    assert before == "Fuel alert"
    assert audited.put("/settings", json={"fuel_alert_l": 20}).status_code == 200
    assert audited.get("/trips/V1_T0002").json()["status"] != "Fuel alert"
    assert audited.put("/settings", json={"fuel_alert_l": 0}).status_code == 422


# ── trips ─────────────────────────────────────────────────────────────
def test_trips_list_filters_and_pages(audited):
    body = audited.get("/trips").json()
    assert body["total"] == len(body["trips"]) and body["total"] > 3
    first = body["trips"][0]
    assert {"trip_id", "status", "model_status", "confidence", "needs_review"} <= set(first)
    assert audited.get("/trips", params={"status": "Fuel alert"}).json()["total"] >= 1
    assert audited.get("/trips", params={"vehicle": "1"}).json()["total"] >= 1
    assert len(audited.get("/trips", params={"limit": 2}).json()["trips"]) == 2
    assert audited.get("/trips", params={"limit": 0}).status_code == 422


def test_pending_only_lists_the_review_queue(audited):
    q = audited.get("/trips", params={"pending_only": "true"}).json()["trips"]
    assert q and all(t["needs_review"] for t in q)


def test_trip_detail_and_404(audited):
    d = audited.get("/trips/V1_T0002").json()
    assert d["largest_single_drop_l"] >= 5 and "features" in d
    assert audited.get("/trips/nope").status_code == 404


def test_responses_contain_no_nan(audited):
    """NaN is not valid JSON; the API must send null instead."""
    text = audited.get("/trips").text
    assert "NaN" not in text and "Infinity" not in text


def test_route(audited):
    r = audited.get("/trips/V1_T0002/route").json()
    assert r["available"] is True and r["n_points"] >= 2
    assert {"segments", "stops", "fuel", "start", "end", "center", "zoom"} <= set(r)
    assert audited.get("/trips/nope/route").status_code == 404


# ── verdicts ──────────────────────────────────────────────────────────
def test_verdict_flow(audited):
    before = audited.get("/kpis").json()["awaiting_review"]
    r = audited.post("/verdicts", json={"trip_id": "V1_T0002", "decision": "confirmed"})
    assert r.status_code == 200
    assert r.json()["kpis"]["awaiting_review"] == before - 1
    assert audited.get("/trips/V1_T0002").json()["status"] == "Confirmed"
    log = audited.get("/verdicts").json()
    assert log["total"] == 1 and log["confirmed"] == 1


def test_verdict_errors(audited):
    audited.post("/verdicts", json={"trip_id": "V1_T0002", "decision": "dismissed"})
    again = audited.post("/verdicts", json={"trip_id": "V1_T0002", "decision": "confirmed"})
    assert again.status_code == 409
    assert audited.post("/verdicts", json={"trip_id": "V1_T0001", "decision": "confirmed"}).status_code == 409
    assert audited.post("/verdicts", json={"trip_id": "nope", "decision": "confirmed"}).status_code == 404
    assert audited.post("/verdicts", json={"trip_id": "V1_T0002", "decision": "maybe"}).status_code == 422
    assert audited.post("/verdicts", json={"decision": "confirmed"}).status_code == 422


def test_clear_verdict_log(audited):
    audited.post("/verdicts", json={"trip_id": "V1_T0002", "decision": "confirmed"})
    assert audited.delete("/verdicts").json()["deleted"] is True
    assert audited.get("/verdicts").json()["total"] == 0


# ── impact and scanner ────────────────────────────────────────────────
def test_impact(audited):
    i = audited.get("/impact").json()
    assert i["measured"]["precision_pct"] is None
    assert i["simulation"]["is_simulation"] is True
    audited.post("/verdicts", json={"trip_id": "V1_T0002", "decision": "confirmed"})
    assert audited.get("/impact").json()["measured"]["precision_pct"] == 100.0


def test_scanner(client, tmp_path):
    folder = tmp_path / "raw"
    folder.mkdir()
    for n, c in syn.telemetry_files():
        (folder / n).write_bytes(c)
    r = client.post("/scanner", json={"folder": str(folder)})
    assert r.status_code == 200
    assert r.json()["summary"]["scanned"] == 3
    assert client.post("/scanner", json={"folder": str(tmp_path / "missing")}).status_code == 404
