"""Prediction with a saved model.

Usage (from the project root):
    python -m src.predict --model models/model_B_tree.joblib --mags 18.2 17.1 16.8 16.7 16.6
    python -m src.predict --model models/model_B_tree.joblib --csv stars_to_classify.csv
    python -m src.predict --model ... --mags ... --thresholds models/xxx/thresholds_B_forest_nocw.json

Magnitudes must be the DEREDDENED u g r i z, like the ones used for training.
As a library (e.g. from a UI):
    bundle = load_model("models/model_B_tree.joblib")
    result = predict(bundle, {"u": [..], "g": [..], "r": [..], "i": [..], "z": [..]})
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd

from .features import MAGNITUDES, build_features


def load_model(path):
    """Load the bundle saved by train.py (model, feature names, classes)."""
    return joblib.load(path)


def load_thresholds(path):
    """Load the thresholds saved by thresholds.py (dict {class: threshold})."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)["thresholds"]


def apply_thresholds(proba, classes, thresholds):
    """Decision rule with per-class thresholds instead of a plain argmax.

    thresholds: dict {class: t}, in priority order. A star is given the first
    class of the dict whose probability is >= its threshold; otherwise it gets
    the class with the highest probability.
    """
    classes = list(classes)
    proba = np.asarray(proba)
    unknown = [c for c in thresholds if c not in classes]
    if unknown:
        raise ValueError(f"Thresholds for classes unknown to the model: {unknown}")
    out = np.array(classes)[proba.argmax(axis=1)]
    for cls, t in reversed(list(thresholds.items())):  # first = highest priority
        out[proba[:, classes.index(cls)] >= t] = cls
    return out


def _to_frame(data):
    """Accept a DataFrame or a dict of lists; normalise the column names."""
    df = pd.DataFrame(data).copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.rename(columns={f"dered_{b}": b for b in MAGNITUDES})
    return df


def predict(bundle, data, thresholds=None):
    """Return a DataFrame with the predicted class and one probability per class."""
    df = _to_frame(data)
    X = build_features(df, bundle["features"])
    model = bundle["model"]
    proba = model.predict_proba(X)
    out = pd.DataFrame(index=df.index)
    if thresholds:
        out["predicted_class"] = apply_thresholds(proba, model.classes_, thresholds)
    else:
        out["predicted_class"] = model.predict(X)
    for i, cls in enumerate(model.classes_):
        out[f"proba_{cls}"] = proba[:, i]
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Predict the spectral class of stars.")
    p.add_argument("--model", required=True, help="path to a .joblib file saved by train.py")
    p.add_argument("--thresholds", default=None,
                   help="optional JSON file saved by thresholds.py (must match the model)")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--mags", nargs=5, type=float, metavar=("U", "G", "R", "I", "Z"),
                       help="dereddened magnitudes of one star")
    group.add_argument("--csv", help="CSV with columns u,g,r,i,z (or dered_u..dered_z)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    bundle = load_model(args.model)
    thresholds = load_thresholds(args.thresholds) if args.thresholds else None
    if args.mags:
        data = {m: [v] for m, v in zip(MAGNITUDES, args.mags)}
    else:
        data = pd.read_csv(args.csv)
    result = predict(bundle, data, thresholds)
    print(result.round(3).to_string())
