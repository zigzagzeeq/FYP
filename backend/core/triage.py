"""Triage: turn scored trips into the statuses the operator sees.

Same rules as the Streamlit dashboard:

    Flagged       model flagged the trip
    Cleared       model did not flag it
    Low activity  model flagged it, but it barely moved and barely used fuel
    Fuel alert    one stationary fuel drop reached the operator's limit
                  (and the model did not flag the trip)
    Parked        stationary stretch between trips: never scored, never learned from

A trip "needs review" when it is flagged (and not Low activity) or has a fuel alert.
"""
import numpy as np
import pandas as pd

from . import config


def largest_stationary_drops(points):
    """Largest single fuel drop (litres) while stationary, per trip_id.
    Returns {} when GPS/fuel points are not available (CSV mode)."""
    if points is None or len(points) == 0 or "fuel_delta" not in points.columns:
        return {}
    p = points[pd.to_numeric(points["speed"], errors="coerce").fillna(0) == 0]
    drop = (-pd.to_numeric(p["fuel_delta"], errors="coerce").fillna(0)).clip(lower=0)
    return drop.groupby(p["trip_id"]).max().to_dict()


def build_results(scored_df, parked_df=None, points_df=None,
                  fuel_alert_l=config.DEFAULT_FUEL_ALERT_L):
    """Combine scored trips and parked stretches into one table with statuses.

    Adds: is_parked, Largest single drop (L), is_alert, is_low, Status_, needs_review.
    """
    res = scored_df.copy()
    res["is_parked"] = False

    if parked_df is not None and len(parked_df) > 0:
        pk = parked_df.copy()
        pk["Detection"] = 0
        pk["Confidence"] = np.nan
        pk["Online model (%)"] = np.nan
        pk["is_parked"] = True
        res = pd.concat([res, pk], ignore_index=True)

    drops = largest_stationary_drops(points_df)
    # round to 2 decimals; "+ 0.0" turns a negative zero into 0.00
    res["Largest single drop (L)"] = res["trip_id"].map(drops).astype(float).round(2) + 0.0
    is_alert = res["Largest single drop (L)"].fillna(0) >= fuel_alert_l
    is_low = ((res["Detection"] == 1)
              & (res["total_km"].fillna(0) < config.LOW_ACTIVITY_KM)
              & (res["suspicious_fuel_drop_L"].fillna(0) < config.LOW_ACTIVITY_L)
              & ~is_alert)
    res["is_alert"] = is_alert
    res["is_low"] = is_low

    status = np.where(res["Detection"] == 1, "Flagged", "Cleared")
    status = np.where(is_low, "Low activity", status)
    status = np.where(res["is_parked"], "Parked", status)
    status = np.where(is_alert & (res["Detection"] == 0), "Fuel alert", status)
    res["Status_"] = status

    res["needs_review"] = ((res["Detection"] == 1) & ~is_low) | is_alert
    return res


STATUS_ORDER = ["Flagged", "Fuel alert", "Low activity", "Cleared", "Parked"]


def summarise(res, reviewed_ids=()):
    """The KPI numbers shown above the table."""
    reviewed_ids = set(reviewed_ids)
    anomalies = res[res["needs_review"]]
    normal = res[(res["Detection"] == 0) & ~res["is_alert"] & ~res["is_parked"]]
    n_scored = int((~res["is_parked"]).sum())
    pending = anomalies[~anomalies["trip_id"].isin(reviewed_ids)]
    rate = int((~anomalies["is_parked"]).sum()) / max(n_scored, 1) * 100
    return {
        "awaiting_review": int(len(pending)),
        "reviewed": int(len(reviewed_ids)),
        "cleared": int(len(normal)),
        "low_activity": int(res["is_low"].sum()),
        "flag_rate_pct": round(rate, 1),
        "n_trips": n_scored,
        "n_parked": int(res["is_parked"].sum()),
    }
