"""Feature engineering, shared by training and prediction.

Using one single module guarantees that the model sees exactly the same
features (same formulas, same order) at training time and at prediction time.
"""
from itertools import combinations

MAGNITUDES = list("ugriz")
# Colors between adjacent filters: u_g, g_r, r_i, i_z
COLORS = [f"{a}_{b}" for a, b in zip(MAGNITUDES[:-1], MAGNITUDES[1:])]
# All 10 pairs of filters (adjacent + non-adjacent such as u_r, g_i, r_z...)
ALL_COLORS = [f"{a}_{b}" for a, b in combinations(MAGNITUDES, 2)]

# Feature scenarios to compare.
SCENARIOS = {
    "A": MAGNITUDES,            # raw magnitudes only
    "B": COLORS,                # adjacent color indices only
    "C": MAGNITUDES + COLORS,   # magnitudes + adjacent colors
    "D": ALL_COLORS,            # all 10 color indices (adjacent and non-adjacent)
}


def add_colors(df):
    """Add every color index (difference between two magnitudes)."""
    out = df.copy()
    for a, b in combinations(MAGNITUDES, 2):
        out[f"{a}_{b}"] = out[a] - out[b]
    return out


def build_features(df, feature_names):
    """Return a DataFrame containing exactly `feature_names`, in that order."""
    missing = [m for m in MAGNITUDES if m not in df.columns]
    if missing:
        raise ValueError(f"Missing magnitude columns: {missing}")
    return add_colors(df)[feature_names]
