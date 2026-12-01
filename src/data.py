"""Data loading, cleaning and target construction.

Input: the CSV exported from CasJobs (SDSS DR17, SpecPhotoAll).
Output: a clean DataFrame with columns u, g, r, i, z (dereddened magnitudes)
and spec_class (the target: first letter of subClass).
"""
from pathlib import Path

import pandas as pd

VALID_CLASSES = list("OBAFGKM")           # MK spectral classes, hot -> cold
ID_COLUMNS = ["plate", "mjd", "fiberid"]  # identify one spectrum (never features)
BANDS = list("ugriz")
DERED_COLUMNS = [f"dered_{b}" for b in BANDS]
ERR_COLUMNS = [f"modelmagerr_{b}" for b in BANDS]
MAG_MIN, MAG_MAX = 0.0, 35.0              # physically plausible magnitude range


def load_raw(path):
    """Read the CSV. Column names are lower-cased to be robust to CasJobs headers."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def check_columns(df):
    required = DERED_COLUMNS + ["subclass"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in the CSV: {missing}")


def add_spectral_class(df):
    """Target = first letter of subClass; keep only O, B, A, F, G, K, M.

    Exotic labels (white dwarfs, carbon stars, L/T types...) are dropped.
    """
    out = df.copy()
    out["spec_class"] = out["subclass"].astype(str).str.strip().str.upper().str[0]
    return out[out["spec_class"].isin(VALID_CLASSES)]


def clean(df):
    """Drop duplicates, missing values and absurd magnitudes."""
    ids = [c for c in ID_COLUMNS if c in df.columns]
    if len(ids) == len(ID_COLUMNS):
        df = df.drop_duplicates(subset=ids)  # e.g. duplicates created by a join
    df = df.dropna(subset=DERED_COLUMNS)
    in_range = ((df[DERED_COLUMNS] > MAG_MIN) & (df[DERED_COLUMNS] < MAG_MAX)).all(axis=1)
    return df[in_range]


def filter_signal_to_noise(df, column, min_sn):
    """Keep only spectra whose signal-to-noise column is >= min_sn (rows with NaN are dropped)."""
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in the CSV. Available: {list(df.columns)}")
    print(f"Distribution of '{column}':")
    print(df[column].describe(percentiles=[0.25, 0.5, 0.75]).round(2).to_string())
    before = len(df)
    df = df[df[column] >= min_sn]
    print(f"S/N filter ({column} >= {min_sn}): {before} -> {len(df)} rows")
    return df
    
def filter_mag_err(df, max_mag_err):
    """Keep only stars whose magnitude error is <= max_mag_err in all 5 bands."""
    missing = [c for c in ERR_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing error columns in the CSV: {missing}")
    max_err = df[ERR_COLUMNS].max(axis=1)
    print("Distribution of max(modelMagErr_u..z):")
    print(max_err.describe(percentiles=[0.25, 0.5, 0.75]).round(4).to_string())
    before = len(df)
    df = df[max_err <= max_mag_err]
    print(f"Photometric error filter (all bands <= {max_mag_err}): {before} -> {len(df)} rows")
    return df


def select_classes(df, keep=None, min_count=50):
    """Restrict to chosen classes and drop classes with too few samples.

    keep: list such as ["B", "A", "F", "G"], or None to keep every class
    that has at least `min_count` samples.
    """
    if keep:
        df = df[df["spec_class"].isin([k.upper() for k in keep])]
    counts = df["spec_class"].value_counts()
    rare = counts[counts < min_count].index.tolist()
    if rare:
        print(f"Dropping classes with fewer than {min_count} samples: {rare}")
        df = df[~df["spec_class"].isin(rare)]
    return df


def load_dataset(path, keep_classes=None, min_count=50, min_sn=None,
                 sn_column="snmedian", max_mag_err=None):
    """Full data pipeline. Returns a DataFrame ready for feature building."""
    df = load_raw(path)
    check_columns(df)
    print(f"Raw rows: {len(df)}")
    df = add_spectral_class(df)
    df = clean(df)
    if min_sn is not None:
        df = filter_signal_to_noise(df, sn_column.lower(), min_sn)
    if max_mag_err is not None:
        df = filter_mag_err(df, max_mag_err)
    df = select_classes(df, keep_classes, min_count)
    # Expose the dereddened magnitudes under the short names used everywhere else.
    df = df.rename(columns={f"dered_{b}": b for b in BANDS})
    print("Class distribution after cleaning:")
    print(df["spec_class"].value_counts().reindex(VALID_CLASSES).dropna().astype(int).to_string())
    return df.reset_index(drop=True)