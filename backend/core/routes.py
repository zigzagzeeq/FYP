"""Route map data for one trip, built from its own GPS points.

`route_view_data` is the same computation as the dashboard's (it returns
DataFrames). `route_to_json` turns that into plain lists the frontend map
can draw directly.
"""
import numpy as np
import pandas as pd

from . import config


def route_view_data(pts):
    """Turn one trip's GPS points into the pieces the map draws.
    Returns None when there are fewer than 2 usable points."""
    p = pts.copy()
    p["latitude"] = pd.to_numeric(p["latitude"], errors="coerce")
    p["longitude"] = pd.to_numeric(p["longitude"], errors="coerce")
    p = p.dropna(subset=["latitude", "longitude"])
    # Drop invalid fixes: 0,0 (no GPS lock) and out-of-range values
    p = p[(p["latitude"].abs() > 1e-6) & (p["longitude"].abs() > 1e-6)
          & p["latitude"].between(-90, 90) & p["longitude"].between(-180, 180)]
    if len(p) < 2:
        return None

    p["datetime"] = pd.to_datetime(p["datetime"], errors="coerce")
    p = p.sort_values("datetime").reset_index(drop=True)
    p["speed"] = pd.to_numeric(p["speed"], errors="coerce").fillna(0)
    if "fuel_delta" in p.columns:
        p["fuel_delta"] = pd.to_numeric(p["fuel_delta"], errors="coerce").fillna(0)
    else:
        p["fuel_delta"] = 0.0

    # Route line, one short segment per pair of points, coloured by speed
    def seg_colour(v):
        if v <= 0:
            return [135, 147, 160]   # stationary: grey
        if v <= 80:
            return [15, 110, 120]    # normal: teal
        if v <= 100:
            return [201, 122, 10]    # fast: amber
        return [163, 46, 46]         # very fast: red
    seg = pd.DataFrame({
        "lon0": p["longitude"].values[:-1], "lat0": p["latitude"].values[:-1],
        "lon1": p["longitude"].values[1:], "lat1": p["latitude"].values[1:],
        "speed": p["speed"].values[1:],
    })
    seg["color"] = seg["speed"].map(seg_colour)
    seg["label"] = seg["speed"].map(lambda v: f"{v:.0f} km/h")

    # Stops: runs of consecutive stationary records lasting long enough
    stationary = p["speed"] == 0
    run_id = (stationary != stationary.shift()).cumsum()
    stop_rows = []
    for _, run in p[stationary].groupby(run_id[stationary]):
        minutes = (run["datetime"].iloc[-1] - run["datetime"].iloc[0]).total_seconds() / 60
        if minutes >= config.STOP_MIN_MINUTES:
            stop_rows.append({
                "lon": run["longitude"].mean(), "lat": run["latitude"].mean(),
                "label": f"Stopped {minutes:.0f} min",
                "color": [201, 122, 10], "radius": 40,
            })
    stops = pd.DataFrame(stop_rows, columns=["lon", "lat", "label", "color", "radius"])

    # Fuel-drop points: fuel falls by a noticeable amount while the vehicle is stationary
    drops = p[(p["speed"] == 0) & (p["fuel_delta"] <= -config.FUEL_DROP_MARK_L)]
    fuel = pd.DataFrame({
        "lon": drops["longitude"].values, "lat": drops["latitude"].values,
        "label": [f"Fuel drop {-d:.1f} L while stationary" for d in drops["fuel_delta"]],
        "color": [[163, 46, 46]] * len(drops),
        "radius": [min(300, 40 + 8 * -d) for d in drops["fuel_delta"]],
    })

    start = pd.DataFrame([{"lon": p["longitude"].iloc[0], "lat": p["latitude"].iloc[0],
                           "label": f"Start {p['datetime'].iloc[0]:%H:%M}",
                           "color": [14, 124, 102], "radius": 60}])
    end = pd.DataFrame([{"lon": p["longitude"].iloc[-1], "lat": p["latitude"].iloc[-1],
                         "label": f"End {p['datetime'].iloc[-1]:%H:%M}",
                         "color": [30, 30, 30], "radius": 60}])

    # Map framing
    lat_span = p["latitude"].max() - p["latitude"].min()
    lon_span = p["longitude"].max() - p["longitude"].min()
    span = max(lat_span, lon_span, 1e-4)
    zoom = float(np.clip(np.log2(360 / span) - 1.0, 3, 16))

    return {
        "segments": seg, "stops": stops, "fuel": fuel, "start": start, "end": end,
        "center_lat": float((p["latitude"].max() + p["latitude"].min()) / 2),
        "center_lon": float((p["longitude"].max() + p["longitude"].min()) / 2),
        "zoom": zoom, "n_points": len(p),
    }


def route_to_json(data):
    """Plain, JSON-safe version of route_view_data's output (None stays None)."""
    if data is None:
        return None

    def rows(df):
        return [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}
                for r in df.to_dict("records")]

    return {
        "segments": rows(data["segments"]),
        "stops": rows(data["stops"]),
        "fuel": rows(data["fuel"]),
        "start": rows(data["start"])[0],
        "end": rows(data["end"])[0],
        "center": {"lat": data["center_lat"], "lon": data["center_lon"]},
        "zoom": data["zoom"],
        "n_points": int(data["n_points"]),
    }


def route_for_trip(points_df, trip_id):
    """Convenience: filter the points table to one trip and build the JSON."""
    if points_df is None:
        return None
    pts = points_df[points_df["trip_id"] == trip_id]
    return route_to_json(route_view_data(pts)) if len(pts) else None
