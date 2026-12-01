"""Training, evaluation and saving of the classifiers.

Usage (from the project root):
    # All 13 SDSS stellar classes (use --err-bands griz so cool M/L/T/Carbon stars survive)
    python -m src.train --data data/stars_dr17_err.csv --max-mag-err 0.05 --err-bands griz --scenario B --model forest --classes all --class-weight none --max-depth 14 --out models/all13_forest

    # Original 4-class benchmark
    python -m src.train --data data/stars_dr17_err.csv --max-mag-err 0.05 --scenario B --classes B A F G --class-weight none --max-depth 12 --out models/err_005_forest --model forest
"""
import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # no display needed: figures are saved to files
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier

from .data import ERR_BAND_SETS, ID_COLUMNS, VALID_CLASSES, load_dataset
from .features import SCENARIOS, build_features


# ---------------------------------------------------------------- models
def make_estimator(name, seed, max_depth, class_weight):
    """Return (estimator, hyperparameter grid for GridSearchCV)."""
    if name == "tree":
        est = DecisionTreeClassifier(
            max_depth=max_depth, min_samples_leaf=5,
            class_weight=class_weight, random_state=seed)
        grid = {
            "max_depth": [4, 6, 8, 10, 15, None],
            "min_samples_leaf": [1, 5, 20, 50],
            "criterion": ["gini", "entropy"],
        }
    elif name == "forest":
        est = RandomForestClassifier(
            n_estimators=200, max_depth=max_depth, min_samples_leaf=2,
            class_weight=class_weight, n_jobs=-1, random_state=seed)
        grid = {
            "n_estimators": [100, 300],
            "max_depth": [10, 20, None],
            "min_samples_leaf": [1, 5],
        }
    else:
        raise ValueError(f"Unknown model: {name}")
    return est, grid


def fit_model(est, grid, X_train, y_train, tune, seed):
    """Plain fit, or grid search with cross-validation on the TRAIN set only."""
    if not tune:
        return est.fit(X_train, y_train)
    search = GridSearchCV(
        est, grid, scoring="f1_macro", n_jobs=-1,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed))
    search.fit(X_train, y_train)
    print(f"  Best params: {search.best_params_} (CV macro-F1 = {search.best_score_:.3f})")
    return search.best_estimator_


# ------------------------------------------------------------ evaluation
def evaluate(model, X_test, y_test, tag, out_dir):
    """Print the report, save the confusion matrix, return the macro-F1."""
    labels = [c for c in VALID_CLASSES if c in model.classes_]
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred, labels=labels, zero_division=0))

    size = max(6.0, 0.78 * len(labels))
    fig, ax = plt.subplots(figsize=(size + 1.0, size))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, labels=labels, normalize="true",
        values_format=".2f", cmap="Blues", ax=ax, xticks_rotation=45)
    ax.set_title(f"Confusion matrix (row-normalised) - {tag}")
    fig.tight_layout()
    fig.savefig(out_dir / f"confusion_{tag}.png", dpi=150)
    plt.close(fig)

    return f1_score(y_test, y_pred, average="macro", zero_division=0)


def save_predictions(model, X_test, y_test, ids, tag, out_dir, n_show=15):
    """Save one row per TEST star: true class, prediction, probabilities, features."""
    out = ids.copy()
    out["true_class"] = y_test
    out["predicted_class"] = model.predict(X_test)
    out["correct"] = out["true_class"] == out["predicted_class"]
    proba = model.predict_proba(X_test)
    for i, cls in enumerate(model.classes_):
        out[f"proba_{cls}"] = proba[:, i].round(3)
    out = out.join(X_test.round(3))

    path = out_dir / f"test_predictions_{tag}.csv"
    out.to_csv(path, index=False)
    print(f"  Correct: {int(out['correct'].sum())}/{len(out)} test stars -> saved to {path}")
    shown = ["true_class", "predicted_class", "correct"] + [c for c in out.columns if c.startswith("proba_")]
    print(out[shown[:9]].sample(min(n_show, len(out)), random_state=0).to_string())


# -------------------------------------------------------------- pipeline
def run(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(
        args.data,
        keep_classes=args.classes,
        min_count=args.min_count,
        min_sn=args.min_sn,
        sn_column=args.sn_column,
        max_mag_err=args.max_mag_err,
        err_bands=args.err_bands,
    )
    y = df["spec_class"]

    # One single split, shared by all scenarios, so that scores are comparable.
    train_idx, test_idx = train_test_split(
        df.index, test_size=args.test_size, stratify=y, random_state=args.seed)

    # Reference point: accuracy of always predicting the most frequent class.
    shares = y.loc[test_idx].value_counts(normalize=True)
    print(f"Majority-class baseline: always '{shares.index[0]}' -> accuracy {shares.iloc[0]:.3f}")

    class_weight = None if args.class_weight == "none" else "balanced"
    scenarios = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    summary = {}

    for sc in scenarios:
        tag = f"{sc}_{args.model}" + ("_nocw" if class_weight is None else "")
        print(f"\n=== Scenario {sc} | features: {SCENARIOS[sc]} | model: {args.model} ===")
        X = build_features(df, SCENARIOS[sc])
        est, grid = make_estimator(args.model, args.seed, args.max_depth, class_weight)
        model = fit_model(est, grid, X.loc[train_idx], y.loc[train_idx], args.tune, args.seed)

        summary[sc] = evaluate(model, X.loc[test_idx], y.loc[test_idx], tag, out_dir)
        id_cols = [c for c in ID_COLUMNS if c in df.columns]
        save_predictions(model, X.loc[test_idx], y.loc[test_idx],
                         df.loc[test_idx, id_cols], tag, out_dir)

        joblib.dump({
            "model": model,
            "features": SCENARIOS[sc],      # names AND order expected by the model
            "classes": list(model.classes_),
            "scenario": sc,
            "model_name": args.model,
            "max_mag_err": args.max_mag_err,
            "err_bands": args.err_bands,
        }, out_dir / f"model_{tag}.joblib")

        if args.model == "tree" and not args.tune:
            print(f"  Tree depth: {model.get_depth()}, leaves: {model.get_n_leaves()}")
        ranking = sorted(zip(SCENARIOS[sc], model.feature_importances_), key=lambda t: -t[1])
        print("  Feature importances:", ", ".join(f"{n}={v:.2f}" for n, v in ranking))

    print("\n=== Summary (macro-F1 on the test set) ===")
    for sc, score in summary.items():
        print(f"  Scenario {sc}: {score:.3f}")


def parse_args():
    p = argparse.ArgumentParser(description="Train spectral-class classifiers on SDSS DR17 stars.")
    p.add_argument("--data", default="data/stars_dr17_err.csv")
    p.add_argument("--out", default="models", help="output folder for models and figures")
    p.add_argument("--scenario", choices=list(SCENARIOS) + ["all"], default="all")
    p.add_argument("--model", choices=["tree", "forest"], default="tree")
    p.add_argument("--classes", nargs="+", default=None,
                   help="e.g. --classes all, or --classes O B A F G K M L T WD CARBON CV OTHER")
    p.add_argument("--min-count", type=int, default=30,
                   help="drop classes with fewer samples (default 30 keeps L, T, OTHER)")
    p.add_argument("--min-sn", type=float, default=None,
                   help="keep only spectra with signal-to-noise >= this value")
    p.add_argument("--sn-column", default="snmedian",
                   help="name of the signal-to-noise column in the CSV (case-insensitive)")
    p.add_argument("--max-mag-err", type=float, default=None,
                   help="keep only stars with modelMagErr <= this value across --err-bands")
    p.add_argument("--err-bands", choices=list(ERR_BAND_SETS), default="ugriz",
                   help="bands checked by --max-mag-err: 'griz' keeps cool M/L/T/Carbon stars")
    p.add_argument("--max-depth", type=int, default=12, help="used when --tune is off")
    p.add_argument("--class-weight", choices=["balanced", "none"], default="balanced",
                   help="balanced favours rare classes (lower accuracy); none keeps natural frequencies")
    p.add_argument("--tune", action="store_true", help="GridSearchCV (slower)")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
