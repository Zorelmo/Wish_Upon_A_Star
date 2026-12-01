"""Inspect a random or numbered star from the SDSS DR17 catalog.

Supports all 13 SDSS stellar classes (O-M, L/T brown dwarfs, WD, CARBON, CV, OTHER).

Usage (from the project root):
    python -m src.inspect_star --model models/all13_forest/model_B_forest_nocw.joblib
    python -m src.inspect_star --model models/all13_forest/model_B_forest_nocw.joblib --random
    python -m src.inspect_star --model models/all13_forest/model_B_forest_nocw.joblib --index 42
"""
import argparse

import numpy as np
import pandas as pd

from .data import ERR_BAND_SETS, VALID_CLASSES, load_dataset
from .predict import load_model, load_thresholds, predict


def classify_size(logg, spec_class=None):
    """Map surface gravity (log g) and exotic class to a stellar size class."""
    if spec_class == "WD":
        return "White Dwarf (Degenerate, Class D)"
    if spec_class in ("L", "T"):
        return f"Brown Dwarf (Substellar, Type {spec_class})"
    if spec_class == "CV":
        return "Compact Binary (Accreting WD + Donor)"
    if pd.isna(logg) or logg <= -100:
        if spec_class == "CARBON":
            return "Carbon Giant (AGB, Typical Class III)"
        return "Unmeasured (no log g in sppParams)"
    if logg >= 4.0:
        return "Main-Sequence Dwarf (Class V)"
    if logg >= 3.5:
        return "Subgiant (Class IV)"
    if logg >= 1.5:
        return "Giant (Class III)"
    return "Supergiant / Hypergiant (Class I-II)"


def fmt(val, decimals=2, suffix="", min_valid=-100):
    if pd.isna(val) or val <= min_valid:
        return "N/A"
    return f"{val:.{decimals}f}{suffix}"


def display_star(df, idx, bundle, thresholds):
    row = df.iloc[idx]
    pred_df = predict(bundle, df.iloc[[idx]], thresholds).iloc[0]

    pred_cls = pred_df["predicted_class"]
    true_cls = row["spec_class"]
    match = "MATCH" if pred_cls == true_cls else "MISS"

    classes = [c for c in VALID_CLASSES if f"proba_{c}" in pred_df.index]
    # Show top 5 classes sorted by probability for readability with 13 classes
    top = sorted(classes, key=lambda c: -pred_df[f"proba_{c}"])[:5]
    probs = " | ".join(f"{c}: {pred_df[f'proba_{c}'] * 100:5.1f}%" for c in top)

    plate = int(row["plate"]) if "plate" in row and pd.notna(row["plate"]) else "?"
    mjd = int(row["mjd"]) if "mjd" in row and pd.notna(row["mjd"]) else "?"
    fiber = int(row["fiberid"]) if "fiberid" in row and pd.notna(row["fiberid"]) else "?"

    u, g, r, i, z = row["u"], row["g"], row["r"], row["i"], row["z"]
    teff = row["teffadop"] if "teffadop" in row else np.nan
    logg = row["loggadop"] if "loggadop" in row else np.nan
    feh = row["fehadop"] if "fehadop" in row else np.nan
    sn = row["snmedian"] if "snmedian" in row else np.nan

    print("\n" + "=" * 68)
    print(f"  STAR #{idx}  (SDSS plate={plate}, mjd={mjd}, fiber={fiber})")
    print("=" * 68)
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
    print(f"    Predicted class       : {pred_cls}  ({match} — SDSS label: {row['subclass']})")
    print(f"    Top probabilities     : {probs}")
    print(f"    Size class            : {classify_size(logg, true_cls)}")
    print("=" * 68)


def parse_args():
    p = argparse.ArgumentParser(description="Inspect a random or numbered star and predict its class.")
    p.add_argument("--data", default="data/stars_dr17_err.csv", help="path to SDSS DR17 CSV")
    p.add_argument("--model", required=True, help="path to a .joblib model saved by train.py")
    p.add_argument("--thresholds", default=None, help="optional thresholds .json from thresholds.py")
    p.add_argument("--max-mag-err", type=float, default=None,
                   help="photometric error cut (defaults to the model's training setting; 0 to disable)")
    p.add_argument("--err-bands", choices=list(ERR_BAND_SETS), default=None,
                   help="error filter bands (defaults to the model's training setting)")
    p.add_argument("--require-logg", action="store_true",
                   help="drop stars without a valid loggadop measurement")

    group = p.add_mutually_exclusive_group()
    group.add_argument("--random", action="store_true", help="pick one random star and exit")
    group.add_argument("--index", type=int, default=None, help="pick a specific star number and exit")
    p.add_argument("--seed", type=int, default=None, help="optional random seed for --random")
    return p.parse_args()


def main():
    args = parse_args()
    bundle = load_model(args.model)
    thresholds = load_thresholds(args.thresholds) if args.thresholds else None

    max_err = bundle.get("max_mag_err", 0.05) if args.max_mag_err is None else args.max_mag_err
    if max_err is not None and max_err <= 0:
        max_err = None
    err_bands = args.err_bands or bundle.get("err_bands", "ugriz")

    df = load_dataset(
        args.data,
        keep_classes=bundle["classes"],
        min_count=1,
        max_mag_err=max_err,
        err_bands=err_bands,
    )

    if args.require_logg and "loggadop" in df.columns:
        before = len(df)
        df = df[df["loggadop"] > -100].reset_index(drop=True)
        print(f"Kept stars with valid loggadop: {before} -> {len(df)}")

    n = len(df)
    if n == 0:
        raise RuntimeError("No stars left after filtering.")

    rng = np.random.default_rng(args.seed)

    if args.random:
        display_star(df, int(rng.integers(0, n)), bundle, thresholds)
        return

    if args.index is not None:
        if not (0 <= args.index < n):
            raise ValueError(f"Index {args.index} out of range (valid: 0 to {n - 1}).")
        display_star(df, args.index, bundle, thresholds)
        return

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
