"""Prediction with a saved model.

Usage (from the project root):
    python -m src.predict --model models/model_B_tree.joblib --mags 18.2 17.1 16.8 16.7 16.6
    python -m src.predict --model models/model_B_tree.joblib --csv stars_to_classify.csv

Magnitudes must be the DEREDDENED u g r i z, like the ones used for training.
As a library (e.g. from a UI):
    bundle = load_model("models/model_B_tree.joblib")
    result = predict(bundle, {"u": [..], "g": [..], "r": [..], "i": [..], "z": [..]})
"""
import argparse

import joblib
import pandas as pd

from .features import MAGNITUDES, build_features


def load_model(path):
    """Load the bundle saved by train.py (model, feature names, classes)."""
    return joblib.load(path)


def _to_frame(data):
    """Accept a DataFrame or a dict of lists; normalise the column names."""
    df = pd.DataFrame(data).copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.rename(columns={f"dered_{b}": b for b in MAGNITUDES})
    return df


def predict(bundle, data):
    """Return a DataFrame with the predicted class and one probability per class."""
    df = _to_frame(data)
    X = build_features(df, bundle["features"])
    model = bundle["model"]
    out = pd.DataFrame(index=df.index)
    out["predicted_class"] = model.predict(X)
    proba = model.predict_proba(X)
    for i, cls in enumerate(model.classes_):
        out[f"proba_{cls}"] = proba[:, i]
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Predict the spectral class of stars.")
    p.add_argument("--model", required=True, help="path to a .joblib file saved by train.py")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--mags", nargs=5, type=float, metavar=("U", "G", "R", "I", "Z"),
                       help="dereddened magnitudes of one star")
    group.add_argument("--csv", help="CSV with columns u,g,r,i,z (or dered_u..dered_z)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    bundle = load_model(args.model)
    if args.mags:
        data = {m: [v] for m, v in zip(MAGNITUDES, args.mags)}
    else:
        data = pd.read_csv(args.csv)
    result = predict(bundle, data)
    print(result.round(3).to_string())
