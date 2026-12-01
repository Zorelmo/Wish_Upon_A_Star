"""Per-class decision thresholds, tuned on saved test predictions (no retraining).

Why: with a plain argmax, rare classes are almost never predicted. Lowering
the probability needed to answer them trades precision for recall.

To avoid a flattering score, the test stars are split in two halves:
thresholds are chosen on the first half and the score is reported on the second.

Usage (from the project root):
    python -m src.thresholds --pred models/all13_forest/test_predictions_B_forest_nocw.csv --tune-classes G B
"""
import argparse
import itertools
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, precision_recall_curve)
from sklearn.model_selection import train_test_split

from .data import VALID_CLASSES
from .predict import apply_thresholds

# Candidate thresholds. 1.01 means "never override the argmax" for that class,
# so the search can always fall back to the plain argmax.
GRID = [round(float(t), 2) for t in np.arange(0.05, 0.65, 0.05)] + [1.01]


def macro_f1(y_true, y_pred, labels):
    return f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)


def search_thresholds(y, proba, classes, tune_classes, labels):
    """Grid search of the thresholds maximising macro-F1 (on the tuning half)."""
    best_score, best = -1.0, None
    for combo in itertools.product(GRID, repeat=len(tune_classes)):
        th = dict(zip(tune_classes, combo))
        score = macro_f1(y, apply_thresholds(proba, classes, th), labels)
        if score > best_score:
            best_score, best = score, th
    return best, best_score


def show(title, y, pred, labels):
    print(f"\n--- {title} ---")
    print(classification_report(y, pred, labels=labels, zero_division=0))
    print(f"accuracy = {accuracy_score(y, pred):.3f} | macro-F1 = {macro_f1(y, pred, labels):.3f}")


def plot_curves(y, proba, classes, labels, path):
    """Precision and recall versus threshold, wrapped cleanly into rows of up to 4 panels."""
    ncols = min(4, len(labels))
    nrows = math.ceil(len(labels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 3.2 * nrows), sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, cls in zip(axes_flat, labels):
        prec, rec, thr = precision_recall_curve(y == cls, proba[:, classes.index(cls)])
        ax.plot(thr, prec[:-1], label="precision")
        ax.plot(thr, rec[:-1], label="recall")
        ax.set_title(f"class {cls}")
        ax.set_xlabel("threshold on proba")
        ax.grid(alpha=0.3)
    for ax in axes_flat[len(labels):]:
        ax.axis("off")
    axes_flat[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(args):
    path = Path(args.pred)
    df = pd.read_csv(path)
    proba_cols = [c for c in df.columns if c.startswith("proba_")]
    if not proba_cols or "true_class" not in df.columns:
        raise ValueError("The file must come from train.py (true_class and proba_* columns).")
    classes = [c[len("proba_"):] for c in proba_cols]
    labels = [c for c in VALID_CLASSES if c in classes]
    proba = df[proba_cols].to_numpy()
    y = df["true_class"].to_numpy()

    counts = pd.Series(y).value_counts().reindex(classes)
    tune_classes = [c.upper() for c in args.tune_classes] if args.tune_classes else counts.sort_values().index[:2].tolist()
    bad = [c for c in tune_classes if c not in classes]
    if bad:
        raise ValueError(f"Unknown classes to tune: {bad} (available: {classes})")
    if len(tune_classes) > 3:
        print(f"Warning: tuning {len(tune_classes)} classes searches {len(GRID)**len(tune_classes):,} combinations.")
    print(f"{len(df)} test stars | classes: {classes} | tuned (priority order): {tune_classes}")

    idx_tune, idx_eval = train_test_split(
        np.arange(len(df)), test_size=0.5, stratify=y, random_state=args.seed)

    thresholds, tuned_score = search_thresholds(
        y[idx_tune], proba[idx_tune], classes, tune_classes, labels)
    print(f"Best thresholds: {thresholds} (macro-F1 on tuning half = {tuned_score:.3f})")
    print("A threshold of 1.01 means: that class is never forced.")

    base = np.array(classes)[proba[idx_eval].argmax(axis=1)]
    tuned = apply_thresholds(proba[idx_eval], classes, thresholds)
    show("EVALUATION HALF, plain argmax", y[idx_eval], base, labels)
    show("EVALUATION HALF, tuned thresholds", y[idx_eval], tuned, labels)

    stem = path.stem.replace("test_predictions_", "")
    size = max(6.0, 0.78 * len(labels))
    fig, ax = plt.subplots(figsize=(size + 1.0, size))
    ConfusionMatrixDisplay.from_predictions(
        y[idx_eval], tuned, labels=labels, normalize="true",
        values_format=".2f", cmap="Blues", ax=ax, xticks_rotation=45)
    ax.set_title(f"Confusion matrix with thresholds - {stem}")
    fig.tight_layout()
    fig.savefig(path.with_name(f"confusion_thresholds_{stem}.png"), dpi=150)
    plt.close(fig)

    plot_curves(y[idx_tune], proba[idx_tune], classes, labels,
                path.with_name(f"threshold_curves_{stem}.png"))

    out_json = path.with_name(f"thresholds_{stem}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"source": path.name, "classes": classes,
                   "thresholds": {k: float(v) for k, v in thresholds.items()},
                   "macro_f1_tuning_half": float(tuned_score)}, f, indent=2)
    print(f"\nSaved: {out_json} and two figures next to it.")


def parse_args():
    p = argparse.ArgumentParser(description="Tune per-class thresholds on saved predictions.")
    p.add_argument("--pred", required=True, help="test_predictions_*.csv written by train.py")
    p.add_argument("--tune-classes", nargs="+", default=None,
                   help="classes to tune, in priority order (default: the two rarest)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
