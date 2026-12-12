"""Make pandas/numpy values safe to send as JSON (NaN -> null, numpy -> plain Python)."""
import datetime
import math

import numpy as np
import pandas as pd


def clean(v):
    """One value -> a JSON-safe value."""
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(v, (pd.Timestamp, datetime.datetime)):
        return None if pd.isna(v) else v.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return [clean(x) for x in v.tolist()]
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


def records(df, columns=None):
    """DataFrame -> list of JSON-safe dicts."""
    if columns is not None:
        df = df[[c for c in columns if c in df.columns]]
    return [{k: clean(v) for k, v in row.items()} for row in df.to_dict("records")]
