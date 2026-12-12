"""Synthetic telemetry for tests. Not real INNONICS data.

Builds raw JSON-style files (nested lists, like the real exports) covering the
cases the dashboard has to handle:

  vehicle 1  normal morning trip, a fuel-theft trip (8 L drop while stopped),
             and parked records between trips
  vehicle 2  a night trip that never moves (the "Low activity" case)
  vehicle 3  no ignition events (30-minute time-gap fallback), with a duplicate
             record and a 0,0 GPS fix
"""
import json
from datetime import datetime, timedelta

import numpy as np


def _rec(t, speed, mileage, fuel, event="", acc=1, lat=3.1390, lon=101.6869, heading=90):
    return {
        "datetime": t.strftime("%Y-%m-%d %H:%M:%S"),
        "speed": speed, "mileage": round(mileage, 3), "fuel1_volume": round(fuel, 2),
        "event_message": event, "acc": acc,
        "latitude": round(lat, 6), "longitude": round(lon, 6), "heading": heading,
    }


def _drive(t0, minutes, start_km, start_fuel, speeds, lat0=3.1390, lon0=101.6869,
           ignition=True, step_s=60):
    """Drive for `minutes`, one record per step; speeds is cycled."""
    recs, km, fuel, t = [], start_km, start_fuel, t0
    lat, lon = lat0, lon0
    n = int(minutes * 60 / step_s)
    for i in range(n):
        v = speeds[i % len(speeds)]
        km += v * step_s / 3600
        fuel -= 0.01 * v * step_s / 3600 * 3          # ~0.03 L per km
        lat += 0.0004 * (1 if v > 0 else 0)
        lon += 0.0003 * (1 if v > 0 else 0)
        ev = "IGNITION ON" if (i == 0 and ignition) else (
            "IGNITION OFF" if (i == n - 1 and ignition) else "")
        recs.append(_rec(t, v, km, fuel, ev, acc=1, lat=lat, lon=lon,
                         heading=(90 + 15 * i) % 360))
        t += timedelta(seconds=step_s)
    return recs, km, fuel, t, lat, lon


def vehicle1_records():
    day = datetime(2024, 3, 14)
    recs = []
    # parked before first trip
    for i in range(4):
        recs.append(_rec(day + timedelta(hours=6, minutes=i), 0, 1000.0, 60.0, acc=0))
    # normal morning trip
    r, km, fuel, t, lat, lon = _drive(day + timedelta(hours=8), 30, 1000.0, 60.0,
                                      [30, 55, 70, 60, 45, 0, 40, 65])
    recs += r
    # parked between trips
    for i in range(3):
        recs.append(_rec(t + timedelta(minutes=i), 0, km, fuel, acc=0, lat=lat, lon=lon))
    # fuel theft trip: stationary with engine on, 8 L vanishes in one step
    t2 = day + timedelta(hours=13)
    r2 = []
    fuel2 = fuel
    for i in range(10):
        ev = "IGNITION ON" if i == 0 else ("IGNITION OFF" if i == 9 else "")
        if i == 5:
            fuel2 -= 8.0
        r2.append(_rec(t2 + timedelta(minutes=i), 0, km, fuel2, ev, acc=1, lat=lat, lon=lon))
    recs += r2
    return recs


def vehicle2_records():
    """Night trip that never moves: flagged by the after-hours rule only."""
    day = datetime(2024, 3, 14)
    recs = []
    for i in range(6):
        ev = "IGNITION ON" if i == 0 else ("IGNITION OFF" if i == 5 else "")
        recs.append(_rec(day + timedelta(hours=23, minutes=i), 0, 2000.0, 45.0, ev, acc=1,
                         lat=3.2, lon=101.7))
    # a normal daytime trip for contrast
    r, *_ = _drive(day + timedelta(hours=9), 25, 2000.0, 45.0, [40, 60, 50, 0, 55])
    return r + recs


def vehicle3_records():
    """No ignition events, a duplicate record and a 0,0 GPS fix."""
    day = datetime(2024, 3, 14)
    r, km, fuel, t, lat, lon = _drive(day + timedelta(hours=10), 20, 3000.0, 50.0,
                                      [35, 50, 65, 20], ignition=False)
    r.append(dict(r[3]))                                  # duplicate record
    r[5]["latitude"], r[5]["longitude"] = 0.0, 0.0        # lost GPS lock
    # long gap -> second trip under the 30-minute rule
    r2, *_ = _drive(day + timedelta(hours=14), 15, km, fuel, [45, 60, 30], ignition=False)
    return r + r2


def telemetry_files():
    """List of (filename, JSON bytes) the way the upload endpoint receives them."""
    def pack(records):
        return json.dumps([[records]]).encode("utf-8")
    return [
        ("3_14_1.json", pack(vehicle1_records())),
        ("3_14_2.json", pack(vehicle2_records())),
        ("3_14_3.json", pack(vehicle3_records())),
    ]


# ── Stand-in models (the real LightGBM/XGBoost/River are not needed to test logic) ──
class RuleModel:
    """Flags after-hours trips and trips above 100 km/h. predict_proba like sklearn."""
    def __init__(self, columns):
        self.columns = list(columns)

    def predict_proba(self, X):
        X = np.asarray(X)
        i_after = self.columns.index("is_night")
        i_speed = self.columns.index("speed_max")
        p = np.where((X[:, i_after] > 0.5) | (X[:, i_speed] > 100), 0.9, 0.1)
        return np.column_stack([1 - p, p])


class IdentityTransform:
    def transform(self, X):
        return np.asarray(X, dtype=float)


class FakeOnline:
    """Same interface as river's ARFClassifier."""
    def __init__(self):
        self.seen = []

    def predict_proba_one(self, x):
        return {1: 0.5, 0: 0.5}

    def learn_one(self, x, y):
        self.seen.append((dict(x), y))
