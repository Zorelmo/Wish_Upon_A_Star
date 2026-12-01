"""Feature engineering, shared by training and prediction.

Using one single module guarantees that the model sees exactly the same
features (same formulas, same order) at training time and at prediction time.
"""
import pandas as pd

MAGNITUDES = list("ugriz")
COLORS = [f"{a}_{b}" for a, b in zip(MAGNITUDES[:-1], MAGNITUDES[1:])]  # u_g, g_r, r_i, i_z

# Feature scenarios to compare.
SCENARIOS = {
    "A": MAGNITUDES,            # raw magnitudes only
    "B": COLORS,                # color indices only
    "C": MAGNITUDES + COLORS,   # both
}


def add_colors(df):
    """Add color indices (difference between adjacent magnitudes)."""
    out = df.copy()
    for a, b in zip(MAGNITUDES[:-1], MAGNITUDES[1:]):
        out[f"{a}_{b}"] = out[a] - out[b]
    return out


def build_features(df, feature_names):
    """Return a DataFrame containing exactly `feature_names`, in that order."""
    missing = [m for m in MAGNITUDES if m not in df.columns]
    if missing:
        raise ValueError(f"Missing magnitude columns: {missing}")
    return add_colors(df)[feature_names]
