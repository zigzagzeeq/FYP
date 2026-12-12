"""Preprocessing pipeline: clean, segment into trips, engineer features.

preprocess, segment_trips and engineer_features are copied unchanged from the
Streamlit dashboard so both give identical results (see tests/parity_check.py).
run_pipeline() replaces the dashboard's st.status progress with a plain log.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .ingest import Messages, parse_json_files, validate_telemetry


def preprocess(df):
    """Step 2 — Clean, deduplicate, sort, compute deltas."""
    df = df.copy()
    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    df = df.dropna(subset=['datetime'])

    numeric_cols = ['mileage', 'heading', 'speed', 'longitude',
                    'latitude', 'acc', 'fuel1_volume', 'fuel2_volume']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    before        = len(df)
    df            = df.drop_duplicates(subset=['vehicle_id', 'datetime'])
    dupes_removed = before - len(df)

    df = df.sort_values(['vehicle_id', 'datetime']).reset_index(drop=True)

    df['time_delta_s']     = df.groupby('vehicle_id')['datetime'].diff().dt.total_seconds().fillna(0)
    df['mileage_delta_km'] = df.groupby('vehicle_id')['mileage'].diff().fillna(0).clip(lower=0)
    df['fuel_delta']       = df.groupby('vehicle_id')['fuel1_volume'].diff().fillna(0)

    return df, dupes_removed


def segment_trips(df):
    """Step 3 — Split into individual trips using IGNITION ON/OFF events.
       Falls back to 30-min time-gap segmentation if no ignition events found.
    """
    segmented_parts = []

    for vid, group in df.groupby('vehicle_id'):
        g = group.reset_index(drop=True).copy()
        g['trip_id'] = None

        ignition = g[g['event_message'].isin(['IGNITION ON', 'IGNITION OFF'])]

        if len(ignition) >= 2:
            trip_counter   = 0
            in_trip        = False
            trip_start_idx = None

            for idx, row in g.iterrows():
                if row['event_message'] == 'IGNITION ON' and not in_trip:
                    in_trip        = True
                    trip_start_idx = idx
                    trip_counter  += 1
                elif row['event_message'] == 'IGNITION OFF' and in_trip:
                    in_trip = False
                    g.loc[trip_start_idx:idx, 'trip_id'] = f"V{vid}_T{trip_counter:04d}"

            if in_trip and trip_start_idx is not None:
                g.loc[trip_start_idx:, 'trip_id'] = f"V{vid}_T{trip_counter:04d}"

            # Assign parked records their own segment
            null_mask = g['trip_id'].isna()
            if null_mask.any():
                g.loc[null_mask, 'trip_id'] = f"V{vid}_PARKED"

        else:
            # Fallback: time-gap segmentation
            trip_counter  = 1
            gap_threshold = 30 * 60
            current_trip  = f"V{vid}_T{trip_counter:04d}"
            trip_ids      = []

            for i in range(len(g)):
                if i > 0 and g.iloc[i]['time_delta_s'] > gap_threshold:
                    trip_counter += 1
                    current_trip  = f"V{vid}_T{trip_counter:04d}"
                trip_ids.append(current_trip)

            g['trip_id'] = trip_ids

        segmented_parts.append(g)

    return pd.concat(segmented_parts, ignore_index=True)


def engineer_features(master_df):
    """Step 4 — Extract extended features per trip (aligned with model training)."""
    trip_features = []

    for trip_id, trip in master_df.groupby('trip_id'):
        if len(trip) < 2:
            continue

        trip         = trip.sort_values('datetime')
        vehicle_id   = trip['vehicle_id'].iloc[0]
        start_time   = trip['datetime'].iloc[0]
        end_time     = trip['datetime'].iloc[-1]
        duration_s   = (end_time - start_time).total_seconds()
        duration_min = duration_s / 60

        # ── Temporal ──────────────────────────────────────────────────
        start_hour   = start_time.hour
        day_of_week  = start_time.dayofweek
        is_weekend   = int(day_of_week >= 5)
        is_afterhours = int(start_hour < 6 or start_hour >= 22)
        is_night     = int(start_hour >= 22 or start_hour < 5)
        is_earlyam   = int(5 <= start_hour < 7)
        is_lunchtime = int(11 <= start_hour < 14)

        # ── Kinematic ─────────────────────────────────────────────────
        speeds     = trip['speed'].dropna()
        speed_mean = speeds.mean() if len(speeds) > 0 else 0
        speed_max  = speeds.max()  if len(speeds) > 0 else 0
        speed_std  = speeds.std()  if len(speeds) > 1 else 0
        speed_cv   = (speed_std / speed_mean) if speed_mean > 0 else 0
        speed_above_80_ratio  = float((speeds > 80).sum()  / len(speeds)) if len(speeds) > 0 else 0
        speed_above_100_ratio = float((speeds > 100).sum() / len(speeds)) if len(speeds) > 0 else 0

        speed_vals        = trip['speed'].values
        time_vals         = trip['time_delta_s'].values
        accel             = np.where(time_vals[1:] > 0,
                                     np.diff(speed_vals) / time_vals[1:], 0)
        harsh_accel_count = int(np.sum(accel >  3.0))
        harsh_brake_count = int(np.sum(accel < -3.0))
        decel_events      = int(np.sum(accel < -2.0))

        idle_mask   = (trip['speed'] == 0) & (trip['acc'] == 1)
        idle_time_s = trip.loc[idle_mask, 'time_delta_s'].sum()
        idle_ratio  = idle_time_s / duration_s if duration_s > 0 else 0

        # ── Spatial ───────────────────────────────────────────────────
        total_km     = trip['mileage_delta_km'].sum()
        stop_count   = int(((trip['speed'] == 0) & (trip['speed'].shift(1) > 0)).sum())
        km_per_hour  = (total_km / (duration_s / 3600)) if duration_s > 0 else 0
        stops_per_km = (stop_count / total_km) if total_km > 0.5 else 0

        if 'heading' in trip.columns:
            headings        = trip['heading'].dropna()
            heading_std     = headings.std() if len(headings) > 1 else 0
            heading_changes = int((headings.diff().abs() > 45).sum())
        else:
            heading_std     = 0
            heading_changes = 0

        # ── Fuel ──────────────────────────────────────────────────────
        fuel_start    = trip['fuel1_volume'].iloc[0]
        fuel_end      = trip['fuel1_volume'].iloc[-1]
        fuel_consumed = fuel_start - fuel_end
        fuel_per_100km = (fuel_consumed / total_km * 100) if total_km > 0.5 else np.nan
        fuel_drop_rate = (fuel_consumed / duration_min) if duration_min > 0 else 0

        stationary            = trip[trip['speed'] == 0]
        fuel_drops_stationary = stationary['fuel_delta'].clip(upper=0).sum()
        suspicious_fuel_drop  = float(abs(fuel_drops_stationary))

        trip_features.append({
            'trip_id':                 trip_id,
            'vehicle_id':              vehicle_id,
            'start_time':              start_time,
            'end_time':                end_time,
            'start_hour':              start_hour,
            'day_of_week':             day_of_week,
            'is_weekend':              is_weekend,
            'is_afterhours':           is_afterhours,
            'is_night':                is_night,
            'is_earlyam':              is_earlyam,
            'is_lunchtime':            is_lunchtime,
            'speed_mean':              round(float(speed_mean), 2),
            'speed_max':               round(float(speed_max), 2),
            'speed_std':               round(float(speed_std), 4),
            'speed_cv':                round(speed_cv, 4),
            'speed_above_80_ratio':    round(speed_above_80_ratio, 4),
            'speed_above_100_ratio':   round(speed_above_100_ratio, 4),
            'harsh_accel_count':       harsh_accel_count,
            'harsh_brake_count':       harsh_brake_count,
            'decel_events':            decel_events,
            'idle_time_s':             round(idle_time_s, 2),
            'idle_ratio':              round(idle_ratio, 4),
            'total_km':                round(total_km, 4),
            'stop_count':              stop_count,
            'km_per_hour':             round(km_per_hour, 4),
            'stops_per_km':            round(stops_per_km, 4),
            'heading_std':             round(heading_std, 4),
            'heading_changes':         heading_changes,
            'fuel_start_L':            round(fuel_start, 2),
            'fuel_end_L':              round(fuel_end, 2),
            'fuel_consumed_L':         round(fuel_consumed, 2),
            'fuel_per_100km':          round(fuel_per_100km, 2) if not np.isnan(fuel_per_100km) else np.nan,
            'fuel_drop_rate':          round(fuel_drop_rate, 4),
            'suspicious_fuel_drop_L':  round(suspicious_fuel_drop, 2),
            'duration_min':            round(duration_min, 2),
        })

    return pd.DataFrame(trip_features)


@dataclass
class PipelineResult:
    ok: bool
    features_df: pd.DataFrame = None
    points_df: pd.DataFrame = None      # GPS points per trip, for the route map
    log: list = field(default_factory=list)
    messages: Messages = field(default_factory=Messages)


def run_pipeline(files):
    """Run all four steps on uploaded files: list of (filename, content)."""
    res = PipelineResult(ok=False)
    log, msg = res.log, res.messages

    log.append("Step 1: parsing JSON files")
    raw_df = parse_json_files(files, msg)
    if raw_df is None:
        msg.errors.append("No valid records parsed. Check your JSON file format.")
        return res
    log.append(f"{len(raw_df):,} raw records from {len(files)} file(s)")

    raw_df, schema_ok = validate_telemetry(raw_df, msg)
    if not schema_ok:
        return res

    raw_df["speed"] = pd.to_numeric(raw_df["speed"], errors="coerce")
    log.append(f"Moving records: {int((raw_df['speed'] > 0).sum()):,} | "
               f"Parked records: {int((raw_df['speed'] == 0).sum()):,}")
    ign = raw_df[raw_df["event_message"].isin(["IGNITION ON", "IGNITION OFF"])].shape[0]
    log.append(f"Ignition events found: {ign}")

    log.append("Step 2: cleaning and deduplicating")
    clean_df, dupes = preprocess(raw_df)
    log.append(f"{dupes} duplicates removed, {len(clean_df):,} clean records")

    log.append("Step 3: segmenting trips")
    segmented_df = segment_trips(clean_df)
    log.append(f"{segmented_df['trip_id'].nunique()} segments across "
               f"{segmented_df['vehicle_id'].nunique()} vehicle(s)")

    log.append("Step 4: engineering features")
    features_df = engineer_features(segmented_df)
    log.append(f"{len(features_df)} trip segments x {len(features_df.columns)} features")

    if len(features_df) == 0:
        msg.errors.append("No usable trips found in these files.")
        return res

    # Compact GPS point table so the route map can draw each trip
    point_cols = [c for c in ["trip_id", "datetime", "latitude", "longitude",
                              "speed", "fuel1_volume", "fuel_delta"]
                  if c in segmented_df.columns]
    points = segmented_df[segmented_df["trip_id"].isin(features_df["trip_id"])][point_cols]
    points = points.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
    log.append(f"{len(points):,} GPS points kept for the route map")

    res.ok = True
    res.features_df = features_df
    res.points_df = points
    return res
