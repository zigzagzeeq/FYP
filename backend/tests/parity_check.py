"""Proof that backend/core gives the same results as the Streamlit dashboard.

It does not re-implement the dashboard. It pulls the dashboard's own functions
and its status block out of fleet_security_dashboard.py (no Streamlit needed),
runs them and core/ on the same data, and compares.

    python tests/parity_check.py [dashboard.py] [folder_with_json_files]

With a folder, your real telemetry is used instead of the synthetic files, and
the real saved models (models/ folder) score the trips if they are found.

Default dashboard path: the first of ../../fleet_security_dashboard.py,
../../dashboard/fleet_security_dashboard.py.
"""
import ast
import os
import sys
import textwrap
import types

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.dirname(HERE)
sys.path.insert(0, BACKEND)
sys.path.insert(0, HERE)

import synthetic as syn                                     # noqa: E402
from core import ingest, pipeline, routes, scoring, triage  # noqa: E402

FUNCS = ["preprocess", "segment_trips", "engineer_features",
         "largest_stationary_drops", "route_view_data"]
CONSTS = ["FUEL_DROP_MARK_L", "STOP_MIN_MINUTES", "LOW_ACTIVITY_KM", "LOW_ACTIVITY_L"]


def dump_no_doc(fn):
    """AST of a function with its docstring removed (wording of comments is not logic)."""
    fn = ast.parse(ast.unparse(fn)).body[0]
    if (fn.body and isinstance(fn.body[0], ast.Expr)
            and isinstance(getattr(fn.body[0], "value", None), ast.Constant)
            and isinstance(fn.body[0].value.value, str)):
        fn.body = fn.body[1:]
    return ast.dump(fn)


def find_dashboard():
    if len(sys.argv) > 1 and sys.argv[1].endswith(".py"):
        return sys.argv[1]
    for rel in ["../../fleet_security_dashboard.py", "../../dashboard/fleet_security_dashboard.py"]:
        p = os.path.normpath(os.path.join(HERE, rel))
        if os.path.exists(p):
            return p
    sys.exit("Dashboard file not found. Pass its path as an argument.")


def load_dashboard_parts(path):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    ns = {"np": np, "pd": pd}
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in FUNCS:
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in CONSTS for t in node.targets):
            keep.append(node)
    exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), ns)
    missing = [f for f in FUNCS if f not in ns] + [c for c in CONSTS if c not in ns]
    assert not missing, f"not found in dashboard: {missing}"

    # the status block is inline in the Streamlit script: lift it out by its first/last lines
    lines = src.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == "res_df['is_parked'] = False")
    end = next(i for i, l in enumerate(lines)
               if l.strip().startswith("res_df['needs_review'] ="))
    block = textwrap.dedent("\n".join(lines[start:end + 1]))
    return ns, block, {n.name: dump_no_doc(n) for n in keep if isinstance(n, ast.FunctionDef)}


def dashboard_statuses(block, scored, parked, points, alert):
    """Run the dashboard's own status block with a stand-in for `st`."""
    state = {"parked_df": parked, "trip_points": points}
    st = types.SimpleNamespace(
        session_state=state,
        sidebar=types.SimpleNamespace(number_input=lambda *a, **k: alert))
    ns = {"np": np, "pd": pd, "st": st, "res_df": scored.copy(),
          "LOW_ACTIVITY_KM": 0.1, "LOW_ACTIVITY_L": 0.5,
          "largest_stationary_drops": FUNCS_NS["largest_stationary_drops"]}
    exec(block, ns)
    return ns["res_df"]


def same(a, b, name):
    a = a.reset_index(drop=True)
    b = b.reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(a, b, check_dtype=False, check_like=True)
        print(f"  PASS  {name}")
        return True
    except AssertionError as e:
        print(f"  FAIL  {name}\n        {str(e).splitlines()[0]}")
        return False


def main():
    global FUNCS_NS
    path = find_dashboard()
    print(f"Dashboard: {path}")
    FUNCS_NS, block, dash_ast = load_dashboard_parts(path)
    ok = True

    # 1. the three pipeline functions are byte-for-byte the same code
    print("Code identical to dashboard:")
    for name in ["preprocess", "segment_trips", "engineer_features",
                 "largest_stationary_drops", "route_view_data"]:
        core_mod = pipeline if name in ("preprocess", "segment_trips", "engineer_features") else (
            triage if name == "largest_stationary_drops" else routes)
        core_src = ast.parse(open(core_mod.__file__, encoding="utf-8").read())
        node = next(n for n in core_src.body if isinstance(n, ast.FunctionDef) and n.name == name)
        if name in ("route_view_data",):
            print(f"  skip  {name} (constants read from config; compared by output below)")
            continue
        same_code = dump_no_doc(node) == dash_ast[name]
        print(f"  {'PASS' if same_code else 'FAIL'}  {name}")
        ok &= same_code

    # 2. end to end on the same synthetic files
    data_dir = next((a for a in sys.argv[1:] if os.path.isdir(a)), None)
    if data_dir:
        names = sorted(f for f in os.listdir(data_dir) if f.lower().endswith(".json"))
        files = [(n, open(os.path.join(data_dir, n), "rb").read()) for n in names]
        print(f"Real data: {len(files)} JSON file(s) from {data_dir}")
    else:
        files = syn.telemetry_files()
        print("Data: synthetic files (pass a folder to use real telemetry)")
    msg = ingest.Messages()
    raw = ingest.parse_json_files(files, msg)
    raw, _ = ingest.validate_telemetry(raw, msg)
    raw["speed"] = pd.to_numeric(raw["speed"], errors="coerce")

    d_clean, d_dupes = FUNCS_NS["preprocess"](raw)
    d_seg = FUNCS_NS["segment_trips"](d_clean)
    d_feat = FUNCS_NS["engineer_features"](d_seg)

    res = pipeline.run_pipeline(files)
    print("Pipeline output (same files through both):")
    ok &= same(d_feat, res.features_df, "trip features")

    d_points = d_seg[d_seg["trip_id"].isin(d_feat["trip_id"])][
        ["trip_id", "datetime", "latitude", "longitude", "speed", "fuel1_volume", "fuel_delta"]]
    d_points = d_points.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
    ok &= same(d_points, res.points_df, "GPS points")

    # 3. scoring + statuses
    trips, parked = scoring.split_parked(res.features_df)
    bundle = scoring.load_models() if data_dir else None
    if bundle is None or not bundle.ready or bundle.feature_cols is None:
        if data_dir:
            print("  (saved models not found, using a simple stand-in model for the status check)")
        bundle = scoring.ModelBundle(
            model=syn.RuleModel(["is_night", "speed_max", "total_km", "speed_mean"]),
            scaler=syn.IdentityTransform(), imputer=syn.IdentityTransform(),
            online_model=None, feature_cols=["is_night", "speed_max", "total_km", "speed_mean"],
            threshold=0.5, missing_files=[])
    scored = scoring.score_trips(bundle, trips)

    print("Statuses (dashboard's own block vs core.triage):")
    for alert in (5.0, 1.0, 20.0):
        d_res = dashboard_statuses(block, scored, parked, res.points_df, alert)
        c_res = triage.build_results(scored, parked, res.points_df, alert)
        cols = ["trip_id", "Detection", "Largest single drop (L)", "is_alert", "is_low",
                "Status_", "needs_review", "is_parked"]
        ok &= same(d_res[cols], c_res[cols], f"status table at alert = {alert:g} L")

    # 4. route map data for every trip
    print("Route map (every trip):")
    all_same = True
    for tid in res.features_df["trip_id"]:
        pts = res.points_df[res.points_df["trip_id"] == tid]
        d = FUNCS_NS["route_view_data"](pts) if len(pts) else None
        c = routes.route_view_data(pts) if len(pts) else None
        if (d is None) != (c is None):
            all_same = False
            print(f"  FAIL  {tid}: one side returned None")
            continue
        if d is None:
            continue
        for k in ("segments", "stops", "fuel", "start", "end"):
            try:
                pd.testing.assert_frame_equal(d[k].reset_index(drop=True),
                                              c[k].reset_index(drop=True), check_dtype=False)
            except AssertionError as e:
                all_same = False
                print(f"  FAIL  {tid}.{k}: {str(e).splitlines()[0]}")
        for k in ("center_lat", "center_lon", "zoom", "n_points"):
            if not np.isclose(d[k], c[k]):
                all_same = False
                print(f"  FAIL  {tid}.{k}: {d[k]} vs {c[k]}")
    print(f"  {'PASS' if all_same else 'FAIL'}  route data for {len(res.features_df)} segments")
    ok &= all_same

    print("\nRESULT:", "core matches the dashboard" if ok else "DIFFERENCES FOUND")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
