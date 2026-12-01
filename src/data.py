"""Data loading, cleaning and target construction.

Input: the CSV exported from CasJobs (SDSS DR17, SpecPhotoAll).
Output: a clean DataFrame with columns u, g, r, i, z (dereddened magnitudes)
and spec_class (normalized stellar class covering O-M, L/T brown dwarfs,
WD, CARBON, CV, and OTHER).
"""
from pathlib import Path

import pandas as pd

# Full SDSS DR17 stellar taxonomy (hot -> cool, then degenerate/exotic)
VALID_CLASSES = [
    "O", "B", "A", "F", "G", "K", "M", "L", "T",
    "WD", "CARBON", "CV", "OTHER",
]
ID_COLUMNS = ["plate", "mjd", "fiberid"]  # identify one spectrum (never features)
BANDS = list("ugriz")
DERED_COLUMNS = [f"dered_{b}" for b in BANDS]
ERR_COLUMNS = [f"modelmagerr_{b}" for b in BANDS]
ERR_BAND_SETS = {
    "ugriz": list("ugriz"),
    "griz": list("griz"),  # avoids dropping cool K/M/L/T/Carbon stars with noisy UV (u) band
}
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


def map_subclass(raw):
    """Map an SDSS DR17 subClass string to one of VALID_CLASSES."""
    s = str(raw).strip().upper()
    if not s or s == "NAN":
        return "OTHER"
    if "WD" in s:
        return "WD"
    if s.startswith("CARBON"):
        return "CARBON"
    if s.startswith("CV"):
        return "CV"
    if s[0] in ("O", "B", "A", "F", "G", "K", "M", "L", "T"):
        return s[0]
    return "OTHER"


def add_spectral_class(df):
    """Assign normalized stellar class for every row in VALID_CLASSES."""
    out = df.copy()
    out["spec_class"] = out["subclass"].map(map_subclass)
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


def filter_mag_err(df, max_mag_err, err_bands="ugriz"):
    """Keep only stars whose magnitude error is <= max_mag_err across `err_bands`."""
    bands = ERR_BAND_SETS.get(str(err_bands).lower())
    if bands is None:
        raise ValueError(f"Unknown err_bands '{err_bands}'. Choose from {list(ERR_BAND_SETS)}.")
    err_cols = [f"modelmagerr_{b}" for b in bands]
    missing = [c for c in err_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing error columns in the CSV: {missing}")
    max_err = df[err_cols].max(axis=1)
    label = "".join(bands)
    print(f"Distribution of max(modelMagErr_{label}):")
    print(max_err.describe(percentiles=[0.25, 0.5, 0.75]).round(4).to_string())
    before = len(df)
    df = df[max_err <= max_mag_err]
    print(f"Photometric error filter ({label} <= {max_mag_err}): {before} -> {len(df)} rows")
    return df


def select_classes(df, keep=None, min_count=50):
    """Restrict to chosen classes and drop classes with too few samples.

    keep: list such as ["O", "B", "A", "F", "G", "K", "M", "WD"], ["all"], or None
    to keep every class that has at least `min_count` samples.
    """
    if keep:
        normalized = [k.strip().upper() for k in keep]
        if "ALL" not in normalized:
            unknown = [k for k in normalized if k not in VALID_CLASSES]
            if unknown:
                raise ValueError(f"Unknown class names: {unknown}. Valid: {VALID_CLASSES}")
            df = df[df["spec_class"].isin(normalized)]
    counts = df["spec_class"].value_counts()
    rare = counts[counts < min_count].index.tolist()
    if rare:
        print(f"Dropping classes with fewer than {min_count} samples: {rare}")
        df = df[~df["spec_class"].isin(rare)]
    return df


def load_dataset(path, keep_classes=None, min_count=50, min_sn=None,
                 sn_column="snmedian", max_mag_err=None, err_bands="ugriz"):
    """Full data pipeline. Returns a DataFrame ready for feature building."""
    df = load_raw(path)
    check_columns(df)
    print(f"Raw rows: {len(df)}")
    df = add_spectral_class(df)
    df = clean(df)
    if min_sn is not None:
        df = filter_signal_to_noise(df, sn_column.lower(), min_sn)
    if max_mag_err is not None:
        df = filter_mag_err(df, max_mag_err, err_bands=err_bands)
    df = select_classes(df, keep_classes, min_count)
    # Expose the dereddened magnitudes under the short names used everywhere else.
    df = df.rename(columns={f"dered_{b}": b for b in BANDS})
    print("Class distribution after cleaning:")
    print(df["spec_class"].value_counts().reindex(VALID_CLASSES).dropna().astype(int).to_string())
    return df.reset_index(drop=True)
