"""File scanner: which telemetry files contain real vehicle movement.

A file is "Moving" when its top speed is above 0 and it has at least one
IGNITION ON event. Parked-only files produce no trips.
"""
import glob
import json
import os

import pandas as pd

from .ingest import _flatten
from .serialize import clean


def scan_file(path):
    name = os.path.basename(path)
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            df = pd.DataFrame(_flatten(json.load(f)))
        df["speed"] = pd.to_numeric(df["speed"], errors="coerce")
        df["fuel1_volume"] = pd.to_numeric(df["fuel1_volume"], errors="coerce")
        max_speed = df["speed"].max()
        ign_on = int((df["event_message"] == "IGNITION ON").sum())
        ign_off = int((df["event_message"] == "IGNITION OFF").sum())
        fuel_range = df["fuel1_volume"].max() - df["fuel1_volume"].min()
        moving = bool(max_speed > 0 and ign_on >= 1)
        return {
            "file": name, "records": int(len(df)),
            "max_speed": clean(round(max_speed, 1)), "ignition_on": ign_on,
            "ignition_off": ign_off, "fuel_range_l": clean(round(fuel_range, 2)),
            "status": "Moving" if moving else "Parked",
        }
    except Exception as exc:
        return {"file": name, "records": 0, "max_speed": 0, "ignition_on": 0,
                "ignition_off": 0, "fuel_range_l": 0, "status": f"Unreadable: {exc}"}


def scan_folder(folder):
    """Returns (rows, summary). Raises FileNotFoundError / ValueError for bad folders."""
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Folder not found: {folder}")
    paths = sorted(glob.glob(os.path.join(folder, "*.json")))
    if not paths:
        raise ValueError("No JSON files found in that folder.")
    rows = [scan_file(p) for p in paths]
    moving = sum(r["status"] == "Moving" for r in rows)
    parked = sum(r["status"] == "Parked" for r in rows)
    summary = {"scanned": len(rows), "with_movement": moving, "parked_only": parked,
               "unreadable": len(rows) - moving - parked}
    return rows, summary
