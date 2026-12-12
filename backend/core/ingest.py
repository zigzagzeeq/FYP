"""Reading and validating uploaded telemetry.

Same behaviour as the Streamlit dashboard, but messages are returned as lists
instead of being drawn on screen.
"""
import io
import json
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Messages:
    """Notes collected while reading data. The API sends these to the client."""
    info: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    errors: list = field(default_factory=list)


def vehicle_from_filename(filename, fallback_id):
    """Work out (vehicle_id, month, day, how) from a file name.

    Preferred format is Month_Day_Vehicle.json (e.g. 3_14_7.json). Any other
    name is still accepted: the last number in the name is used as the vehicle
    id, and if there is none the file gets its own vehicle id.
    """
    stem = os.path.splitext(filename)[0]
    parts = stem.split("_")
    if len(parts) == 3 and all(p.isdigit() for p in parts):
        return int(parts[2]), int(parts[0]), int(parts[1]), "standard"
    nums = re.findall(r"\d+", stem)
    if nums:
        return int(nums[-1]), None, None, "last number in name"
    return fallback_id, None, None, "assigned automatically"


def _load_json(content):
    """content: bytes, str or a file-like object."""
    if isinstance(content, (bytes, bytearray)):
        return json.loads(content.decode("utf-8-sig"))
    if isinstance(content, str):
        return json.loads(content)
    return json.load(content)


def _flatten(raw):
    records = []
    if isinstance(raw, list):
        for level1 in raw:
            if isinstance(level1, list):
                for level2 in level1:
                    if isinstance(level2, list):
                        records.extend(level2)
                    elif isinstance(level2, dict):
                        records.append(level2)
            elif isinstance(level1, dict):
                records.append(level1)
    return records


def parse_json_files(files, messages=None):
    """Step 1: load and flatten raw JSON telemetry files.

    files: list of (filename, content) where content is bytes, str or file-like.
    Returns a DataFrame, or None if nothing could be read.
    """
    messages = messages if messages is not None else Messages()
    frames = []
    naming_notes = []

    for idx, (filename, content) in enumerate(files):
        vehicle_id, month, day, how = vehicle_from_filename(filename, 1000 + idx)
        if how != "standard":
            naming_notes.append(f"{filename} -> vehicle {vehicle_id} ({how})")
        try:
            records = _flatten(_load_json(content))
            if records:
                df = pd.DataFrame(records)
                df["vehicle_id"] = vehicle_id
                df["file_month"] = month
                df["file_day"] = day
                df["source_file"] = filename
                frames.append(df)
            else:
                messages.warnings.append(
                    f"{filename} has no readable records. Expected a list of "
                    "telemetry records (optionally nested in lists).")
        except Exception as exc:  # bad JSON, wrong type, etc.
            messages.warnings.append(f"Could not parse {filename}: {exc}")

    if naming_notes:
        messages.info.append(
            "Some file names do not follow Month_Day_Vehicle.json, so vehicle ids were "
            "worked out from the name: " + "; ".join(naming_notes))

    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


# ── Validation ────────────────────────────────────────────────────────
REQUIRED_TELEMETRY_COLS = ["datetime", "speed", "mileage"]
OPTIONAL_TELEMETRY_COLS = {
    "event_message": ("No event_message column: ignition events unavailable, so trips are "
                      "segmented with the 30-minute time-gap fallback instead."),
    "acc": ("No acc (ignition state) column: idle time cannot be measured, "
            "so idle features will be 0."),
    "fuel1_volume": ("No fuel1_volume column: fuel features are unavailable, so fuel-theft "
                     "detection is DISABLED for this upload. Fuel features are filled with "
                     "training medians."),
    "heading": "No heading column: heading features will be 0.",
}


def validate_telemetry(raw_df, messages=None):
    """Validate raw telemetry. Returns (df, ok)."""
    messages = messages if messages is not None else Messages()
    missing = [c for c in REQUIRED_TELEMETRY_COLS if c not in raw_df.columns]
    if missing:
        messages.errors.append(
            "This telemetry cannot be processed. Missing required column(s): "
            + ", ".join(missing) + ". Columns found: " + ", ".join(map(str, raw_df.columns))
            + ". Required: datetime, speed (km/h), mileage (cumulative odometer, km).")
        return raw_df, False

    df = raw_df.copy()
    for col, message in OPTIONAL_TELEMETRY_COLS.items():
        if col not in df.columns:
            messages.warnings.append(message)
            df[col] = "" if col == "event_message" else np.nan

    speed_max = pd.to_numeric(df["speed"], errors="coerce").max()
    if pd.notna(speed_max) and speed_max > 250:
        messages.warnings.append(
            f"Maximum speed in this data is {speed_max:.0f}. The model expects km/h, "
            "so check the speed units before trusting the results.")
    return df, True


def validate_feature_csv(df, feature_cols=None, messages=None):
    """Validate a preprocessed trip-feature CSV. Returns ok flag."""
    messages = messages if messages is not None else Messages()
    needed = [c for c in ["trip_id", "vehicle_id", "total_km"] if c not in df.columns]
    if needed:
        messages.errors.append(
            "This CSV is not a trip-feature file. Missing column(s): " + ", ".join(needed)
            + ". Upload trip_features_labelled.csv, or use raw JSON telemetry.")
        return False
    if feature_cols is not None:
        zero_filled = [c for c in feature_cols if c not in df.columns]
        if zero_filled:
            messages.warnings.append(
                f"{len(zero_filled)} model feature(s) are missing from this CSV and will be "
                "filled with 0, which can distort results: " + ", ".join(zero_filled[:12])
                + (" ..." if len(zero_filled) > 12 else ""))
    return True
