"""Numbers for the Security Analytics page.

Precision and false-positive rate come from real operator verdicts.
The diesel figures are a pilot SIMULATION (same constants as the dashboard) and
are always labelled as such.
"""
PRECISION_TARGET = 90.0
DIESEL_TARGET = 20.0

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
LOSS_BASELINE = [450, 430, 460, 440, 480, 450, 400, 390, 380, 370, 360, 350]
LOSS_WITH_SYSTEM = [450, 430, 460, 440, 320, 280, 250, 210, 190, 180, 160, 150]
DEPLOY_MONTH = "May"


def simulated_reduction_pct(from_index=4):
    """Reduction in modelled diesel loss. from_index=4 is May (deployment) onward;
    from_index=0 is the whole year."""
    base = sum(LOSS_BASELINE[from_index:])
    return (base - sum(LOSS_WITH_SYSTEM[from_index:])) / base * 100


def from_log(log_df):
    """Precision/FPR from the verdict log (a DataFrame with a true_label column)."""
    total = len(log_df)
    confirmed = int((log_df["true_label"] == 1).sum()) if total else 0
    dismissed = int((log_df["true_label"] == 0).sum()) if total else 0
    precision = confirmed / total * 100 if total else None
    fpr = dismissed / total * 100 if total else None
    return {
        "verdicts": total,
        "confirmed": confirmed,
        "dismissed": dismissed,
        "precision_pct": None if precision is None else round(precision, 1),
        "false_positive_rate_pct": None if fpr is None else round(fpr, 1),
        "precision_target_pct": PRECISION_TARGET,
        "meets_precision_target": None if precision is None else precision >= PRECISION_TARGET,
        "note": ("Measured from operator verdicts. With few verdicts this figure is volatile."
                 if total else "No operator verdicts recorded yet."),
    }


def simulation():
    """Pilot simulation, clearly marked as modelled, not measured."""
    return {
        "is_simulation": True,
        "label": "Modelled pilot figures, not measured results",
        "months": MONTHS,
        "baseline_litres": LOSS_BASELINE,
        "with_system_litres": LOSS_WITH_SYSTEM,
        "deploy_month": DEPLOY_MONTH,
        # Two honest ways to read the same data. Decide which one the report quotes.
        "reduction_from_deployment_pct": round(simulated_reduction_pct(4), 1),
        "reduction_full_year_pct": round(simulated_reduction_pct(0), 1),
        "target_pct": DIESEL_TARGET,
    }
