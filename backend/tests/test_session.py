"""Tests for core.session: every operator action, without a web server."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import synthetic as syn                                   # noqa: E402
from core import scoring                                  # noqa: E402
from core.session import ApiError, Session               # noqa: E402

FEATURES = ["is_night", "speed_max", "total_km", "speed_mean"]


def make_bundle(ready=True):
    if not ready:
        return scoring.ModelBundle(missing_files=["ensemble_model.pkl"])
    return scoring.ModelBundle(
        model=syn.RuleModel(FEATURES), scaler=syn.IdentityTransform(),
        imputer=syn.IdentityTransform(), online_model=syn.FakeOnline(),
        feature_cols=FEATURES, threshold=0.5, missing_files=[])


@pytest.fixture()
def sess(tmp_path):
    return Session(bundle=make_bundle(), log_path=str(tmp_path / "logs" / "fb.csv"),
                   online_path=str(tmp_path / "online.pkl"),
                   staging_dir=str(tmp_path / "staging"))


@pytest.fixture()
def audited(sess):
    sess.stage(syn.telemetry_files(), reset=True)
    sess.process()
    sess.audit()
    return sess


# ── order of operations is enforced ───────────────────────────────────
def test_nothing_works_before_data(sess):
    for call in (sess.summary, sess.kpis, sess.trips):
        with pytest.raises(ApiError) as e:
            call()
        assert e.value.status == 409


def test_process_with_nothing_staged(sess):
    with pytest.raises(ApiError) as e:
        sess.process()
    assert e.value.status == 400


def test_audit_needs_a_loaded_model(tmp_path):
    s = Session(bundle=make_bundle(ready=False), log_path=str(tmp_path / "f.csv"),
                staging_dir=str(tmp_path / "st"))
    s.stage(syn.telemetry_files())
    s.process()
    with pytest.raises(ApiError) as e:
        s.audit()
    assert e.value.status == 503 and "ensemble_model.pkl" in e.value.detail


# ── staging and processing ────────────────────────────────────────────
def test_stage_in_batches_then_process(sess):
    files = syn.telemetry_files()
    a = sess.stage(files[:1], reset=True)
    b = sess.stage(files[1:] + [("notes.txt", b"x")])
    assert a["staged_total"] == 1 and b["staged_total"] == 3 and b["skipped"] == ["notes.txt"]
    s = sess.process()
    assert s["mode"] == "json" and s["vehicles"] == 3 and s["gps_available"] is True


def test_batches_do_not_collide_trip_ids(sess):
    """Staging in batches must give the same trips as one upload."""
    files = syn.telemetry_files()
    sess.stage(files[:2], reset=True)
    sess.stage(files[2:])
    sess.process()
    ids_batched = set(sess.features_df["trip_id"])
    other = Session(bundle=make_bundle(), staging_dir=sess.staging_dir + "_b")
    other.stage(files, reset=True)
    other.process()
    assert ids_batched == set(other.features_df["trip_id"])


def test_bad_files_give_422_with_messages(sess):
    sess.stage([("1_1_1.json", b"not json")])
    with pytest.raises(ApiError) as e:
        sess.process()
    assert e.value.status == 422 and e.value.messages["warnings"]


def test_process_folder(sess, tmp_path):
    folder = tmp_path / "raw"
    folder.mkdir()
    for n, c in syn.telemetry_files():
        (folder / n).write_bytes(c)
    assert sess.process_folder(str(folder))["vehicles"] == 3
    with pytest.raises(ApiError) as e:
        sess.process_folder(str(tmp_path / "nope"))
    assert e.value.status == 404


def test_csv_mode(sess, tmp_path):
    sess.stage(syn.telemetry_files(), reset=True)
    sess.process()
    csv = tmp_path / "trips.csv"
    sess.features_df.to_csv(csv, index=False)
    s2 = Session(bundle=make_bundle(), staging_dir=str(tmp_path / "csvstage"))
    s2.stage([("trips.csv", csv.read_bytes())], reset=True)
    out = s2.process()
    assert out["mode"] == "csv" and out["gps_available"] is False
    s2.audit()
    r = s2.route("V1_T0001")
    assert r["available"] is False and "CSV" in r["reason"]


def test_csv_that_is_not_features(sess):
    sess.stage([("x.csv", b"a,b\n1,2\n")], reset=True)
    with pytest.raises(ApiError) as e:
        sess.process()
    assert e.value.status == 422


# ── audit, trips, kpis ────────────────────────────────────────────────
def test_audit_kpis(audited):
    k = audited.kpis()
    assert k["n_trips"] > 0 and k["n_parked"] >= 1
    assert k["awaiting_review"] >= 1 and k["threshold"] == 0.5
    json.dumps(k)


def test_trips_listing_order_and_filters(audited):
    allt = audited.trips()
    statuses = [t["model_status"] for t in allt["trips"]]
    order = ["Flagged", "Fuel alert", "Low activity", "Cleared", "Parked"]
    assert statuses == sorted(statuses, key=order.index)       # flagged first, parked last
    assert allt["total"] == len(allt["trips"])
    only = audited.trips(status="fuel alert")["trips"]
    assert only and all(t["status"] == "Fuel alert" for t in only)
    v1 = audited.trips(vehicle=1)["trips"]
    assert v1 and all(t["vehicle_id"] == 1 for t in v1)
    page = audited.trips(limit=2, offset=1)
    assert len(page["trips"]) == 2 and page["total"] == allt["total"]
    json.dumps(allt)                                            # NaN must have become null


def test_trip_detail(audited):
    d = audited.trip_detail("V1_T0002")
    assert d["status"] == "Fuel alert" and d["largest_single_drop_l"] >= 5
    assert "features" in d and d["outside_operating_hours"] is False
    json.dumps(d)
    with pytest.raises(ApiError) as e:
        audited.trip_detail("nope")
    assert e.value.status == 404


def test_changing_the_alert_limit_retriages_without_rescoring(audited):
    scored_before = audited.scored
    out = audited.set_fuel_alert(20.0)
    assert out["fuel_alert_l"] == 20.0
    assert audited.scored is scored_before                       # not scored again
    assert audited.trip_detail("V1_T0002")["status"] != "Fuel alert"
    with pytest.raises(ApiError) as e:
        audited.set_fuel_alert(0.1)
    assert e.value.status == 422


def test_audit_accepts_alert_limit(sess):
    sess.stage(syn.telemetry_files(), reset=True)
    sess.process()
    assert sess.audit(fuel_alert_l=1.0)["fuel_alert_l"] == 1.0


# ── route ─────────────────────────────────────────────────────────────
def test_route(audited):
    r = audited.route("V1_T0002")
    assert r["available"] and r["n_points"] >= 2 and "center" in r
    json.dumps(r)
    with pytest.raises(ApiError):
        audited.route("nope")


# ── verdicts ──────────────────────────────────────────────────────────
def test_verdict_flow(audited):
    pending_before = audited.kpis()["awaiting_review"]
    out = audited.record_verdict("V1_T0002", "confirmed")
    assert out["verdict"] == "Confirmed" and out["true_label"] == 1
    assert out["kpis"]["awaiting_review"] == pending_before - 1
    assert out["kpis"]["reviewed"] == 1
    assert audited.trip_detail("V1_T0002")["status"] == "Confirmed"
    assert "V1_T0002" not in [t["trip_id"] for t in audited.trips(pending_only=True)["trips"]]
    assert audited.bundle.online_model.seen[-1][1] == 1
    log = audited.verdict_log()
    assert log["total"] == 1 and log["confirmed"] == 1


def test_verdict_rules(audited):
    audited.record_verdict("V1_T0002", "dismissed")
    with pytest.raises(ApiError) as e:
        audited.record_verdict("V1_T0002", "confirmed")          # already reviewed
    assert e.value.status == 409
    with pytest.raises(ApiError) as e:
        audited.record_verdict("V1_T0001", "confirmed")          # cleared trip, not in queue
    assert e.value.status == 409
    with pytest.raises(ApiError) as e:
        audited.record_verdict("nope", "confirmed")
    assert e.value.status == 404
    with pytest.raises(ApiError) as e:
        audited.record_verdict("V1_T0002", "maybe")
    assert e.value.status == 422


def test_clear_log(audited):
    audited.record_verdict("V1_T0002", "confirmed")
    assert audited.clear_verdict_log()["deleted"] is True
    assert audited.verdict_log()["total"] == 0
    assert audited.clear_verdict_log()["deleted"] is False


def test_new_upload_resets_reviews(audited):
    audited.record_verdict("V1_T0002", "confirmed")
    audited.stage(syn.telemetry_files(), reset=True)
    audited.process()
    assert audited.reviewed == {} and audited.results is None


# ── impact ────────────────────────────────────────────────────────────
def test_impact_without_and_with_verdicts(audited):
    i = audited.impact()
    assert i["measured"]["precision_pct"] is None
    assert i["simulation"]["is_simulation"] is True
    sim = i["simulation"]
    assert sim["reduction_from_deployment_pct"] == 45.3 and sim["reduction_full_year_pct"] == 29.0
    audited.record_verdict("V1_T0002", "confirmed")
    m = audited.impact()["measured"]
    assert m["verdicts"] == 1 and m["precision_pct"] == 100.0 and m["meets_precision_target"]


# ── scanner ───────────────────────────────────────────────────────────
def test_scanner(sess, tmp_path):
    folder = tmp_path / "raw"
    folder.mkdir()
    for n, c in syn.telemetry_files():
        (folder / n).write_bytes(c)
    (folder / "9_9_9.json").write_text("{broken")
    out = sess.scan(str(folder))
    assert out["summary"]["scanned"] == 4
    # vehicle 3 moves but has no IGNITION ON event, so the scanner's rule calls it "Parked"
    assert out["summary"] == {"scanned": 4, "with_movement": 2, "parked_only": 1, "unreadable": 1}
    with pytest.raises(ApiError) as e:
        sess.scan(str(tmp_path / "missing"))
    assert e.value.status == 404
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ApiError) as e:
        sess.scan(str(empty))
    assert e.value.status == 400


def test_health(sess):
    h = sess.health()
    assert h["detection_model_ready"] and not h["has_data"]
