"""Inspect a random or numbered star from the SDSS DR17 catalog.

Displays physical properties, size class (from surface gravity log g),
and the spectral class predicted by a saved model.

Usage (from the project root):
    # Interactive mode (loads CSV once; press Enter for random or type a number)
    python -m src.inspect_star --model models/err_005_forest/model_B_forest_nocw.joblib

    # One-shot random star
    python -m src.inspect_star --model models/err_005_forest/model_B_forest_nocw.joblib --random

    # One-shot specific star by number (0-based index in the filtered catalog)
    python -m src.inspect_star --model models/err_005_forest/model_B_forest_nocw.joblib --index 42
"""
import argparse

import numpy as np
import pandas as pd

from .data import VALID_CLASSES, load_dataset
from .predict import load_model, load_thresholds, predict


def classify_size(logg):
    """Map surface gravity (log g in dex) to a stellar size / luminosity class."""
    if pd.isna(logg) or logg <= -100:
        return "Unknown (no log g measurement)"
    if logg >= 4.0:
        return "Regular / Dwarf (Main-sequence, Class V)"
    if logg >= 3.5:
        return "Subgiant (Class IV)"
    if logg >= 1.5:
        return "Giant (Class III)"
    return "Supergiant / Hypergiant (Class I-II)"


def fmt(val, decimals=2, suffix="", min_valid=-100):
    """Format numeric values safely, hiding NaN or SDSS -9999 sentinels."""
    if pd.isna(val) or val <= min_valid:
        return "N/A"
    return f"{val:.{decimals}f}{suffix}"


def display_star(df, idx, bundle, thresholds):
    """Print properties, size class, and model prediction for star #idx."""
    row = df.iloc[idx]
    pred_df = predict(bundle, df.iloc[[idx]], thresholds).iloc[0]

    pred_cls = pred_df["predicted_class"]
    true_cls = row["spec_class"]
    match = "MATCH" if pred_cls == true_cls else "MISS"

    # Order probabilities from hot to cold (O B A F G K M)
    classes = [c for c in VALID_CLASSES if f"proba_{c}" in pred_df.index]
    probs = " | ".join(f"{c}: {pred_df[f'proba_{c}'] * 100:5.1f}%" for c in classes)

    plate = int(row["plate"]) if "plate" in row and pd.notna(row["plate"]) else "?"
    mjd = int(row["mjd"]) if "mjd" in row and pd.notna(row["mjd"]) else "?"
    fiber = int(row["fiberid"]) if "fiberid" in row and pd.notna(row["fiberid"]) else "?"

    u, g, r, i, z = row["u"], row["g"], row["r"], row["i"], row["z"]
    teff = row["teffadop"] if "teffadop" in row else np.nan
    logg = row["loggadop"] if "loggadop" in row else np.nan
    feh = row["fehadop"] if "fehadop" in row else np.nan
    sn = row["snmedian"] if "snmedian" in row else np.nan

    print("\n" + "=" * 64)
    print(f"  STAR #{idx}  (SDSS plate={plate}, mjd={mjd}, fiber={fiber})")
    print("=" * 64)
    print("  [Properties]")
    print(f"    Coordinates (RA, Dec) : {fmt(row.get('ra'), 4, '°')}, {fmt(row.get('dec'), 4, '°')}")
    print(f"    Magnitudes (u g r i z): {u:.2f}, {g:.2f}, {r:.2f}, {i:.2f}, {z:.2f}")
    print(f"    Colors (u-g, g-r, r-i, i-z): {u-g:.2f}, {g-r:.2f}, {r-i:.2f}, {i-z:.2f}")
    print(f"    Temperature (Teff)    : {fmt(teff, 0, ' K', min_valid=0)}")
    print(f"    Surface gravity (logg): {fmt(logg, 2, ' dex')}")
    print(f"    Metallicity ([Fe/H])  : {fmt(feh, 2, ' dex')}")
    print(f"    Spectrum S/N          : {fmt(sn, 1, '', min_valid=0)}")
    print()
    print("  [Classification]")
    print(f"    Predicted spectral class : {pred_cls}  ({match} — SDSS label: {row['subclass']})")
    print(f"    Class probabilities      : {probs}")
    print(f"    Size class (from log g)  : {classify_size(logg)}")
    print("=" * 64)


def parse_args():
    p = argparse.ArgumentParser(description="Inspect a random or numbered star and predict its class.")
    p.add_argument("--data", default="data/stars_dr17_err.csv", help="path to SDSS DR17 CSV")
    p.add_argument("--model", required=True, help="path to a .joblib model saved by train.py")
    p.add_argument("--thresholds", default=None, help="optional thresholds .json from thresholds.py")
    p.add_argument("--max-mag-err", type=float, default=0.05,
                   help="photometric error filter (use 0 to disable)")
    p.add_argument("--include-no-size", action="store_true",
                   help="keep stars even if loggadop / teffadop is missing")

    group = p.add_mutually_exclusive_group()
    group.add_argument("--random", action="store_true", help="pick one random star and exit")
    group.add_argument("--index", type=int, default=None, help="pick a specific star number and exit")
    p.add_argument("--seed", type=int, default=None, help="optional random seed for --random")
    return p.parse_args()


def main():
    args = parse_args()
    bundle = load_model(args.model)
    thresholds = load_thresholds(args.thresholds) if args.thresholds else None

    max_err = args.max_mag_err if args.max_mag_err and args.max_mag_err > 0 else None
    df = load_dataset(args.data, keep_classes=bundle["classes"], max_mag_err=max_err)

    if not args.include_no_size and "loggadop" in df.columns:
        before = len(df)
        df = df[df["loggadop"] > -100].reset_index(drop=True)
        print(f"Kept stars with valid loggadop (for size class): {before} -> {len(df)}")

    n = len(df)
    if n == 0:
        raise RuntimeError("No stars left after filtering.")

    rng = np.random.default_rng(args.seed)

    # One-shot modes
    if args.random:
        display_star(df, int(rng.integers(0, n)), bundle, thresholds)
        return

    if args.index is not None:
        if not (0 <= args.index < n):
            raise ValueError(f"Index {args.index} out of range (valid: 0 to {n - 1}).")
        display_star(df, args.index, bundle, thresholds)
        return

    # Interactive mode
    print(f"\nLoaded {n:,} stars (valid numbers: 0 to {n - 1}).")
    print("Press [Enter] for a random star, type a star number, or 'q' to quit.")
    while True:
        choice = input("\nStar number (Enter = random, q = quit): ").strip().lower()
        if choice in {"q", "quit", "exit"}:
            break
        if choice == "":
            idx = int(rng.integers(0, n))
        elif choice.isdigit():
            idx = int(choice)
            if not (0 <= idx < n):
                print(f"Out of range. Enter a number between 0 and {n - 1}.")
                continue
        else:
            print("Enter a valid integer, press Enter for random, or 'q' to quit.")
            continue
        display_star(df, idx, bundle, thresholds)


if __name__ == "__main__":
    main()