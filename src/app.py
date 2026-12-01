"""Wish Upon A Star — Observatory Desktop Application.

Launches a native desktop window (pywebview + HTML/CSS + Three.js) wired
directly to your SDSS DR17 dataset and trained scikit-learn classifier.
Supports all 13 SDSS stellar classes: O, B, A, F, G, K, M, L, T, WD, CARBON, CV, OTHER.

Usage (from the project root):
    python -m src.app
    python -m src.app --model models/all13_forest/model_B_forest_nocw.joblib
"""
import argparse
import functools
import http.server
import inspect
import math
import re
import socketserver
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import webview
except ImportError as exc:
    raise SystemExit(
        "pywebview is required to launch the desktop window.\n"
        "Install it with:  pip install pywebview"
    ) from exc

from .data import ERR_BAND_SETS, VALID_CLASSES, load_dataset
from .predict import load_model, load_thresholds, predict

# Resolves to repo root in dev, and PyInstaller's _internal/ dir when frozen
BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
UI_DIR = BUNDLE_DIR / "src" / "ui"
SOLAR_TEFF = 5778.0
SOLAR_LOGG = 4.438

CLASS_DISPLAY_NAMES = {
    "O": "Blue Superhot Star",
    "B": "Blue-White Star",
    "A": "White-Blue Star",
    "F": "Yellow-White Star",
    "G": "Solar-Type Star",
    "K": "Orange Star",
    "M": "Red Star / Dwarf",
    "L": "L-Type Brown Dwarf",
    "T": "T-Type Brown Dwarf",
    "WD": "White Dwarf",
    "CARBON": "Carbon Star",
    "CV": "Cataclysmic Variable",
    "OTHER": "Exotic / Other Template",
}

SIZE_META = {
    "DWARF": {
        "key": "DWARF",
        "label": "Main-Sequence Dwarf",
        "short": "Dwarf (V)",
        "roman": "V",
        "detail": "Core hydrogen-burning main-sequence star",
    },
    "SUBGIANT": {
        "key": "SUBGIANT",
        "label": "Subgiant",
        "short": "Subgiant (IV)",
        "roman": "IV",
        "detail": "Evolving off the main sequence",
    },
    "GIANT": {
        "key": "GIANT",
        "label": "Giant",
        "short": "Giant (III)",
        "roman": "III",
        "detail": "Expanded low-gravity convective envelope",
    },
    "SUPERGIANT": {
        "key": "SUPERGIANT",
        "label": "Supergiant / Hypergiant",
        "short": "Supergiant (I–II)",
        "roman": "I–II",
        "detail": "Extreme-radius luminous supergiant",
    },
    "WHITE_DWARF": {
        "key": "WHITE_DWARF",
        "label": "White Dwarf",
        "short": "White Dwarf (D)",
        "roman": "D",
        "detail": "Earth-sized electron-degenerate stellar remnant",
    },
    "BROWN_DWARF": {
        "key": "BROWN_DWARF",
        "label": "Brown Dwarf",
        "short": "Brown Dwarf (L/T)",
        "roman": "Substellar",
        "detail": "Substellar object below the hydrogen-fusion limit",
    },
    "COMPACT_BINARY": {
        "key": "COMPACT_BINARY",
        "label": "Compact Binary (CV)",
        "short": "Compact Binary (CV)",
        "roman": "WD + Disk",
        "detail": "Accreting white dwarf with glowing mass-transfer disk",
    },
    "UNKNOWN": {
        "key": "UNKNOWN",
        "label": "Unmeasured",
        "short": "Unmeasured",
        "roman": "—",
        "detail": "No log g measurement in SDSS sppParams",
    },
}

SIZE_ORDER = [
    "DWARF", "SUBGIANT", "GIANT", "SUPERGIANT",
    "WHITE_DWARF", "BROWN_DWARF", "COMPACT_BINARY", "UNKNOWN",
]


# ---------------------------------------------------------------------------
# Astrophysics & Color Science Helpers
# ---------------------------------------------------------------------------
def _safe_float(val, min_valid=None):
    if val is None or pd.isna(val):
        return None
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return None
    if min_valid is not None and f <= min_valid:
        return None
    return f


def _safe_int(val):
    if val is None or pd.isna(val):
        return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


def parse_subtype_number(subclass_raw, spec_class):
    """Extract numeric spectral subtype (0.0..9.5) from strings like 'O5', 'T2', 'L5', 'F9'."""
    if not subclass_raw or spec_class not in ("O", "B", "A", "F", "G", "K", "M", "L", "T"):
        return None
    s = str(subclass_raw).strip().upper()
    m = re.match(rf"^{re.escape(spec_class)}(\d(?:\.\d)?)", s)
    if m:
        return float(m.group(1))
    return None


def deterministic_unit_spread(plate, mjd, fiber, idx):
    """Deterministic per-star value in [-1.0, 1.0] from SDSS ID (prevents identical clones)."""
    p = int(plate) if plate is not None else 0
    m = int(mjd) if mjd is not None else 0
    f = int(fiber) if fiber is not None else int(idx)
    h = (p * 73856093) ^ (m * 19349663) ^ (f * 83492791) ^ (int(idx) * 2654435761)
    h = ((h >> 16) ^ h) & 0xFFFFFFFF
    return (h / 2147483647.5) - 1.0


def estimate_teff_from_color(g_r, r_i, i_z, spec_class, subtype_num=None, spread=0.0):
    """Estimate effective temperature (K) from SDSS colors, subtype digit, and class."""
    if spec_class == "L":
        # L0 (~2250 K) -> L9 (~1350 K), refined by i-z redness and tiny per-star spread
        base = 2250.0 - 95.0 * subtype_num if subtype_num is not None else 1820.0
        if i_z is not None:
            base += max(-180.0, min(180.0, (1.45 - i_z) * 160.0))
        return float(max(1300.0, min(2350.0, base + spread * 45.0)))

    if spec_class == "T":
        # T0 (~1350 K) -> T8 (~750 K), refined by i-z / r-i color and tiny per-star spread
        base = 1320.0 - 70.0 * subtype_num if subtype_num is not None else 1040.0
        if i_z is not None:
            base += max(-140.0, min(140.0, (1.90 - i_z) * 110.0))
        elif r_i is not None:
            base += max(-120.0, min(120.0, (2.10 - r_i) * 90.0))
        return float(max(720.0, min(1380.0, base + spread * 35.0)))

    if spec_class == "CARBON":
        # Carbon stars span roughly 2400 K - 3700 K depending on redness (g-r, r-i)
        base = 3150.0
        if g_r is not None:
            base -= max(-450.0, min(550.0, (g_r - 1.6) * 320.0))
        if r_i is not None:
            base -= max(-250.0, min(250.0, (r_i - 0.7) * 220.0))
        return float(max(2350.0, min(3750.0, base + spread * 65.0)))

    if spec_class == "O":
        # O2 (~44,000 K) -> O9 (~30,500 K); for 'OB' templates use g-r smoothly
        if subtype_num is not None:
            base = 46000.0 - 1750.0 * subtype_num
        else:
            gr_val = g_r if g_r is not None else -0.30
            # Bluer (more negative g-r) -> hotter O star
            base = 32500.0 + max(-5500.0, min(9500.0, (-0.30 - gr_val) * 16000.0))
        return float(max(26500.0, min(44000.0, base + spread * 750.0)))

    if g_r is None:
        base = {
            "B": 15000.0, "A": 8600.0, "F": 6400.0,
            "G": 5650.0, "K": 4450.0, "M": 3300.0,
            "WD": 16000.0, "CV": 14000.0,
        }.get(spec_class, SOLAR_TEFF)
        return float(base * (1.0 + 0.03 * spread))

    # For cool M stars, r-i tracks temperature better than saturated g-r
    if spec_class == "M" and r_i is not None and r_i > 0.5:
        teff = 4050.0 - 520.0 * min(r_i, 2.8)
        return float(max(2550.0, min(3900.0, teff + spread * 35.0)))

    bv = 0.98 * g_r + 0.22
    denom1 = max(0.22, 0.92 * bv + 1.70)
    denom2 = max(0.14, 0.92 * bv + 0.62)
    teff = 4600.0 * (1.0 / denom1 + 1.0 / denom2)

    if spec_class == "WD":
        # Hot blue WDs vs cooler WDs mapped continuously from g-r
        wd_t = 14500.0 + max(-7500.0, min(17500.0, (-0.10 - g_r) * 26000.0))
        return float(max(6800.0, min(33000.0, 0.55 * wd_t + 0.45 * teff * 1.15 + spread * 350.0)))
    if spec_class == "CV":
        cv_t = 13500.0 + max(-5000.0, min(12500.0, (0.05 - g_r) * 16000.0))
        return float(max(7500.0, min(28000.0, 0.55 * cv_t + 0.45 * teff * 1.1 + spread * 300.0)))
    return float(max(2600.0, min(34000.0, teff + spread * 40.0)))


def classify_size_key(logg, spec_class):
    """Return canonical size key combining exotic class & surface gravity log g."""
    if spec_class == "WD":
        return "WHITE_DWARF"
    if spec_class in ("L", "T"):
        return "BROWN_DWARF"
    if spec_class == "CV":
        return "COMPACT_BINARY"
    if logg is None:
        if spec_class == "CARBON":
            return "GIANT"
        return "UNKNOWN"
    if logg >= 4.0:
        return "DWARF"
    if logg >= 3.5:
        return "SUBGIANT"
    if logg >= 1.5:
        return "GIANT"
    return "SUPERGIANT"


def classify_size(logg, spec_class):
    return dict(SIZE_META[classify_size_key(logg, spec_class)])


def estimate_radius_and_luminosity(teff, logg, spec_class, subtype_num=None,
                                   g_r=None, r_i=None, spread=0.0):
    """Estimate R/R_sun and L/L_sun across all 13 classes with realistic per-star variation."""
    if spec_class == "WD":
        # White dwarfs range ~0.008 - 0.022 R_sun; hotter/younger WDs are slightly inflated
        t_term = (max(6500.0, min(34000.0, teff)) - 14000.0) / 20000.0
        radius = 0.0132 * (1.0 + 0.24 * t_term + 0.16 * spread)
        radius = float(max(0.008, min(0.022, radius)))
        lum = (radius ** 2) * ((teff / SOLAR_TEFF) ** 4)
        return radius, float(lum), False

    if spec_class == "L":
        # L brown dwarfs span ~0.084 - 0.128 R_sun; warmer early-L are slightly larger
        t_norm = (teff - 1800.0) / 500.0
        radius = 0.104 * (1.0 + 0.13 * t_norm + 0.07 * spread)
        radius = float(max(0.082, min(0.132, radius)))
        lum = (radius ** 2) * ((teff / SOLAR_TEFF) ** 4)
        return radius, float(lum), False

    if spec_class == "T":
        # T brown dwarfs span ~0.074 - 0.108 R_sun; cooler late-T contract slightly
        t_norm = (teff - 1050.0) / 350.0
        radius = 0.090 * (1.0 + 0.11 * t_norm + 0.07 * spread)
        radius = float(max(0.072, min(0.112, radius)))
        lum = (radius ** 2) * ((teff / SOLAR_TEFF) ** 4)
        return radius, float(lum), False

    if spec_class == "CV":
        # Representative compact binary / inner disk photospheric scale (~0.11 - 0.28 R_sun)
        t_norm = (teff - 14000.0) / 10000.0
        radius = 0.18 * (1.0 + 0.28 * t_norm + 0.14 * spread)
        radius = float(max(0.10, min(0.30, radius)))
        lum = (radius ** 2) * ((teff / SOLAR_TEFF) ** 4) * 3.5
        return radius, float(lum), False

    base_mass = {
        "O": 22.0, "B": 5.5, "A": 2.0, "F": 1.35,
        "G": 1.0, "K": 0.76, "M": 0.38, "CARBON": 2.2, "OTHER": 1.2,
    }.get(spec_class, 1.1)

    if logg is None:
        # Modulate fallback radius by temperature, subtype digit, and redness so stars vary naturally
        ref_r, ref_teff, exp = {
            "O": (10.5, 33000.0, 1.35),
            "B": (3.6, 15000.0, 0.95),
            "A": (1.75, 8600.0, 0.85),
            "F": (1.30, 6400.0, 0.80),
            "G": (1.00, 5778.0, 0.75),
            "K": (0.78, 4450.0, 0.75),
            "M": (0.38, 3300.0, 1.10),
            "CARBON": (72.0, 3050.0, -1.35),  # cooler/redder AGB carbon giants are larger
            "OTHER": (1.20, 5778.0, 0.85),
        }.get(spec_class, (1.0, SOLAR_TEFF, 0.8))

        ratio = max(0.55, min(2.1, (teff / ref_teff) ** exp))
        radius = ref_r * ratio

        if spec_class == "O" and subtype_num is not None:
            # Blend with O-subtype sequence: O2 (~16 R_sun) -> O9 (~7.4 R_sun)
            sub_r = max(6.8, 18.0 - 1.15 * subtype_num)
            radius = 0.55 * sub_r + 0.45 * radius

        if spec_class == "CARBON" and r_i is not None:
            radius *= max(0.75, min(1.45, 1.0 + 0.25 * (r_i - 0.7)))

        radius *= (1.0 + 0.08 * spread)
        radius = float(max(0.14, min(320.0, radius)))
        lum = (radius ** 2) * ((teff / SOLAR_TEFF) ** 4)
        return radius, float(lum), False

    mass = base_mass
    if logg < 3.5:
        mass = max(mass, 1.6)
    if logg < 1.5:
        mass = max(mass, 8.0)

    g_ratio = 10.0 ** (logg - SOLAR_LOGG)
    radius = math.sqrt(mass / max(g_ratio, 1e-6))
    radius = float(max(0.15, min(350.0, radius)))
    lum = float((radius ** 2) * ((teff / SOLAR_TEFF) ** 4))
    return radius, lum, True


def kelvin_to_rgb(kelvin, spec_class=None):
    """Approximate sRGB color [0..1] for stellar and substellar temperatures."""
    if spec_class == "T" or kelvin < 1350.0:
        # Methane-absorbed optical/near-IR deep magenta-crimson glow
        rgb = [0.58, 0.18, 0.34]
        return rgb, "#{:02x}{:02x}{:02x}".format(*(int(round(c * 255)) for c in rgb))
    if spec_class == "L" or kelvin < 2200.0:
        rgb = [0.84, 0.25, 0.14]
        return rgb, "#{:02x}{:02x}{:02x}".format(*(int(round(c * 255)) for c in rgb))
    if spec_class == "CARBON":
        rgb = [0.96, 0.36, 0.16]
        return rgb, "#{:02x}{:02x}{:02x}".format(*(int(round(c * 255)) for c in rgb))

    t = max(2400.0, min(36000.0, float(kelvin))) / 100.0
    if t <= 66.0:
        r = 255.0
        g = 99.4708025861 * math.log(max(t, 1.0)) - 161.1195681661
        if t <= 19.0:
            b = 0.0
        else:
            b = 138.5177312231 * math.log(t - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * ((t - 60.0) ** -0.1332047592)
        g = 288.1221695283 * ((t - 60.0) ** -0.0755148492)
        b = 255.0

    rgb = [max(0.0, min(255.0, c)) / 255.0 for c in (r, g, b)]
    hex_code = "#{:02x}{:02x}{:02x}".format(*(int(round(c * 255)) for c in rgb))
    return rgb, hex_code


# ---------------------------------------------------------------------------
# Local Static Asset Server (avoids Windows .js MIME-type issues in WebView2)
# ---------------------------------------------------------------------------
class _ObservatoryHTTPHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".html": "text/html; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".svg": "image/svg+xml",
        ".png": "image/png",
        ".woff2": "font/woff2",
    }

    def log_message(self, format, *args):
        return


class _ReusableTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def start_ui_server(directory: Path):
    handler = functools.partial(_ObservatoryHTTPHandler, directory=str(directory))
    server = _ReusableTCPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


# ---------------------------------------------------------------------------
# PyWebView JS API Bridge
# ---------------------------------------------------------------------------
class StarObservatoryAPI:
    """Exposed to JavaScript as window.pywebview.api.*."""

    def __init__(self, data_path, model_path, thresholds_path=None,
                 max_mag_err=None, err_bands=None, require_logg=False):
        self.data_path = Path(data_path)
        self.model_path = Path(model_path)
        self.thresholds_path = Path(thresholds_path) if thresholds_path else None
        self.max_mag_err_arg = max_mag_err
        self.err_bands_arg = err_bands
        self.require_logg = require_logg

        self.max_mag_err = None
        self.err_bands = "ugriz"
        self.bundle = None
        self.thresholds = None
        self.df = None
        self.size_keys = None
        self.rng = np.random.default_rng()
        self._lock = threading.Lock()
        self._ready = False
        self._error = None

    def initialize(self):
        """Load trained model, optional thresholds, and SDSS DR17 catalog."""
        with self._lock:
            if self._ready:
                return self._build_init_payload()
            try:
                self.bundle = load_model(self.model_path)
                # Single-star inference is faster and freeze-safe on Windows with n_jobs=1
                model_obj = self.bundle.get("model")
                if model_obj is not None and hasattr(model_obj, "n_jobs"):
                    model_obj.n_jobs = 1

                if self.thresholds_path and self.thresholds_path.exists():
                    self.thresholds = load_thresholds(self.thresholds_path)
                else:
                    self.thresholds = None

                # Inherit the exact photometric filter used during training unless overridden
                max_err = (
                    self.bundle.get("max_mag_err", 0.05)
                    if self.max_mag_err_arg is None
                    else self.max_mag_err_arg
                )
                if max_err is not None and max_err <= 0:
                    max_err = None
                err_bands = self.err_bands_arg or self.bundle.get("err_bands", "ugriz")

                # If a slim release CSV omitted modelmagerr_* columns, skip re-filtering
                if max_err is not None and self.data_path.exists():
                    cols = {c.strip().lower() for c in pd.read_csv(self.data_path, nrows=0).columns}
                    needed_err = {f"modelmagerr_{b}" for b in ERR_BAND_SETS.get(str(err_bands).lower(), [])}
                    if not needed_err.issubset(cols):
                        max_err = None

                self.max_mag_err = max_err
                self.err_bands = err_bands

                sig = inspect.signature(load_dataset)
                kwargs = {"keep_classes": self.bundle["classes"], "min_count": 1}
                if "max_mag_err" in sig.parameters and max_err is not None:
                    kwargs["max_mag_err"] = max_err
                if "err_bands" in sig.parameters:
                    kwargs["err_bands"] = err_bands

                df = load_dataset(self.data_path, **kwargs)
                if self.require_logg and "loggadop" in df.columns:
                    df = df[df["loggadop"] > -100].reset_index(drop=True)

                if len(df) == 0:
                    raise RuntimeError("No stars remained after catalog filtering.")

                self.df = df
                spec_arr = df["spec_class"].to_numpy()
                logg_arr = (
                    df["loggadop"].to_numpy()
                    if "loggadop" in df.columns
                    else np.full(len(df), np.nan)
                )

                keys = np.full(len(df), "UNKNOWN", dtype=object)
                valid = (~np.isnan(logg_arr)) & (logg_arr > -100)
                keys[valid & (logg_arr >= 4.0)] = "DWARF"
                keys[valid & (logg_arr >= 3.5) & (logg_arr < 4.0)] = "SUBGIANT"
                keys[valid & (logg_arr >= 1.5) & (logg_arr < 3.5)] = "GIANT"
                keys[valid & (logg_arr < 1.5)] = "SUPERGIANT"
                # Carbon stars without logg default to Giant; exotic classes override
                keys[(~valid) & (spec_arr == "CARBON")] = "GIANT"
                keys[spec_arr == "WD"] = "WHITE_DWARF"
                keys[(spec_arr == "L") | (spec_arr == "T")] = "BROWN_DWARF"
                keys[spec_arr == "CV"] = "COMPACT_BINARY"
                self.size_keys = keys

                self._ready = True
                self._error = None
                return self._build_init_payload()
            except Exception as exc:
                self._error = str(exc)
                return {"ok": False, "error": str(exc)}

    def _build_init_payload(self):
        classes_ordered = [c for c in VALID_CLASSES if c in self.bundle["classes"]]
        class_counts = {
            c: int((self.df["spec_class"] == c).sum()) for c in classes_ordered
        }
        size_options = []
        for k in SIZE_ORDER:
            cnt = int((self.size_keys == k).sum())
            if cnt > 0:
                size_options.append({
                    "key": k,
                    "label": SIZE_META[k]["short"],
                    "count": cnt,
                })

        initial_idx = int(self.rng.integers(0, len(self.df)))
        if "teffadop" in self.df.columns:
            good = np.flatnonzero(self.df["teffadop"].to_numpy() > 0)
            if len(good) > 0:
                initial_idx = int(self.rng.choice(good))

        initial_star = self._serialize_star(initial_idx)

        return {
            "ok": True,
            "catalog": {
                "total": int(len(self.df)),
                "classes": classes_ordered,
                "class_counts": class_counts,
                "class_names": {c: CLASS_DISPLAY_NAMES.get(c, c) for c in classes_ordered},
                "size_options": size_options,
                "data_file": self.data_path.name,
                "max_mag_err": self.max_mag_err,
                "err_bands": self.err_bands,
            },
            "model": {
                "file": self.model_path.name,
                "model_name": str(self.bundle.get("model_name", "classifier")),
                "scenario": str(self.bundle.get("scenario", "B")),
                "features": list(self.bundle.get("features", [])),
                "thresholds": {
                    str(k): float(v) for k, v in (self.thresholds or {}).items()
                },
            },
            "initial_star": initial_star,
        }

    def _filtered_indices(self, class_filter="ALL", size_filter="ALL"):
        mask = np.ones(len(self.df), dtype=bool)
        if class_filter and class_filter != "ALL":
            mask &= (self.df["spec_class"].to_numpy() == class_filter)
        if size_filter and size_filter != "ALL":
            mask &= (self.size_keys == size_filter)
        return np.flatnonzero(mask)

    def get_filter_count(self, class_filter="ALL", size_filter="ALL"):
        if not self._ready:
            return {"ok": False, "error": "Catalog not ready."}
        idx = self._filtered_indices(class_filter, size_filter)
        return {"ok": True, "count": int(len(idx)), "total": int(len(self.df))}

    def get_star_by_index(self, index):
        if not self._ready:
            return {"ok": False, "error": "Catalog not ready."}
        try:
            idx = int(index)
        except (ValueError, TypeError):
            return {"ok": False, "error": f"Invalid star index: {index}"}
        if idx < 0 or idx >= len(self.df):
            return {
                "ok": False,
                "error": f"Star #{idx:,} is out of range (0 to {len(self.df) - 1:,}).",
            }
        return {"ok": True, "star": self._serialize_star(idx)}

    def get_random_star(self, class_filter="ALL", size_filter="ALL", exclude_index=None):
        if not self._ready:
            return {"ok": False, "error": "Catalog not ready."}
        candidates = self._filtered_indices(class_filter, size_filter)
        if len(candidates) == 0:
            return {
                "ok": False,
                "error": f"No stars match Class={class_filter} and Size={size_filter}.",
            }
        if exclude_index is not None and len(candidates) > 1:
            candidates_filtered = candidates[candidates != int(exclude_index)]
            if len(candidates_filtered) > 0:
                candidates = candidates_filtered
        chosen = int(self.rng.choice(candidates))
        return {
            "ok": True,
            "star": self._serialize_star(chosen),
            "match_count": int(len(candidates)),
        }

    def step_star(self, current_index, delta, class_filter="ALL", size_filter="ALL"):
        if not self._ready:
            return {"ok": False, "error": "Catalog not ready."}
        cur = int(current_index)
        step = int(delta)
        if class_filter == "ALL" and size_filter == "ALL":
            nxt = (cur + step) % len(self.df)
            return {"ok": True, "star": self._serialize_star(nxt)}

        candidates = self._filtered_indices(class_filter, size_filter)
        if len(candidates) == 0:
            return {
                "ok": False,
                "error": f"No stars match Class={class_filter} and Size={size_filter}.",
            }
        pos = int(np.searchsorted(candidates, cur))
        if pos < len(candidates) and candidates[pos] == cur:
            nxt_pos = (pos + step) % len(candidates)
        else:
            nxt_pos = (pos if step > 0 else pos - 1) % len(candidates)
        return {"ok": True, "star": self._serialize_star(int(candidates[nxt_pos]))}

    def _serialize_star(self, idx):
        row = self.df.iloc[idx]
        pred_df = predict(self.bundle, self.df.iloc[[idx]], self.thresholds).iloc[0]

        pred_cls = str(pred_df["predicted_class"])
        true_cls = str(row["spec_class"])
        subclass_raw = str(row["subclass"]).strip() if "subclass" in row else true_cls

        classes_ordered = [c for c in VALID_CLASSES if f"proba_{c}" in pred_df.index]
        probabilities = [
            {
                "cls": c,
                "prob": float(pred_df[f"proba_{c}"]),
                "threshold": (
                    float(self.thresholds[c])
                    if self.thresholds and c in self.thresholds and self.thresholds[c] <= 1.0
                    else None
                ),
            }
            for c in classes_ordered
        ]

        u = _safe_float(row["u"])
        g = _safe_float(row["g"])
        r = _safe_float(row["r"])
        i_mag = _safe_float(row["i"])
        z = _safe_float(row["z"])

        u_g = (u - g) if (u is not None and g is not None) else None
        g_r = (g - r) if (g is not None and r is not None) else None
        r_i = (r - i_mag) if (r is not None and i_mag is not None) else None
        i_z = (i_mag - z) if (i_mag is not None and z is not None) else None

        plate_id = _safe_int(row.get("plate"))
        mjd_id = _safe_int(row.get("mjd"))
        fiber_id = _safe_int(row.get("fiberid"))
        subtype_num = parse_subtype_number(subclass_raw, true_cls)
        spread = deterministic_unit_spread(plate_id, mjd_id, fiber_id, idx)

        teff_measured = _safe_float(row.get("teffadop"), min_valid=0.0)
        # Always derive physical properties & 3D rendering from the star's real SDSS class
        # (true_cls), never from a potentially mismatched model prediction (pred_cls).
        # SEGUE sppParams Teff is unreliable for ultra-cool L/T, WD, CV, and O templates.
        trust_teff = (
            teff_measured is not None
            and true_cls not in ("L", "T", "WD", "CV", "O", "CARBON")
        )
        if trust_teff:
            teff_effective = teff_measured
            teff_source = "SDSS sppParams"
        else:
            teff_effective = estimate_teff_from_color(
                g_r, r_i, i_z, true_cls, subtype_num=subtype_num, spread=spread
            )
            teff_source = "Class / color model"

        logg = _safe_float(row.get("loggadop"), min_valid=-100.0)
        feh = _safe_float(row.get("fehadop"), min_valid=-100.0)
        sn = _safe_float(row.get("snmedian"), min_valid=0.0)
        ra = _safe_float(row.get("ra"))
        dec = _safe_float(row.get("dec"))

        size_info = classify_size(logg, true_cls)
        radius_solar, lum_solar, radius_from_logg = estimate_radius_and_luminosity(
            teff_effective, logg, true_cls,
            subtype_num=subtype_num, g_r=g_r, r_i=r_i, spread=spread
        )
        rgb, hex_color = kelvin_to_rgb(teff_effective, true_cls)

        return {
            "index": int(idx),
            "sdss_id": {
                "plate": _safe_int(row.get("plate")),
                "mjd": _safe_int(row.get("mjd")),
                "fiber": _safe_int(row.get("fiberid")),
            },
            "coordinates": {"ra": ra, "dec": dec},
            "classification": {
                "predicted": pred_cls,
                "predicted_name": CLASS_DISPLAY_NAMES.get(pred_cls, pred_cls),
                "true_class": true_cls,
                "subclass": subclass_raw,
                "match": pred_cls == true_cls,
                "confidence": float(pred_df[f"proba_{pred_cls}"]),
                "probabilities": probabilities,
            },
            "size": size_info,
            "physics": {
                "spec_class": true_cls,
                "teff_k": float(teff_effective),
                "teff_measured": bool(trust_teff),
                "teff_source": teff_source,
                "logg": logg,
                "feh": feh,
                "sn_median": sn,
                "radius_solar": float(radius_solar),
                "luminosity_solar": float(lum_solar),
                "radius_from_logg": bool(radius_from_logg),
                "has_accretion_disk": true_cls == "CV",
                "color_rgb": rgb,
                "color_hex": hex_color,
            },
            "photometry": {
                "mags": {"u": u, "g": g, "r": r, "i": i_mag, "z": z},
                "colors": {"u_g": u_g, "g_r": g_r, "r_i": r_i, "i_z": i_z},
            },
        }


# ---------------------------------------------------------------------------
# Auto-discovery & CLI Entrypoint
# ---------------------------------------------------------------------------
def resolve_default_data():
    is_frozen = bool(getattr(sys, "frozen", False))
    candidates = (
        (
            BUNDLE_DIR / "data/catalog_release.csv",
            BUNDLE_DIR / "data/stars_dr17_err.csv",
        )
        if is_frozen
        else (
            BUNDLE_DIR / "data/stars_dr17_err.csv",
            BUNDLE_DIR / "data/catalog_release.csv",
        )
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def resolve_default_model():
    for preferred in (
        BUNDLE_DIR / "models/all13_forest/model_B_forest_nocw.joblib",
        BUNDLE_DIR / "models/err_005_forest/model_B_forest_nocw.joblib",
    ):
        if preferred.exists():
            return preferred
    models_dir = BUNDLE_DIR / "models"
    if models_dir.exists():
        found = sorted(models_dir.rglob("model_*.joblib"))
        if found:
            return found[0]
    return BUNDLE_DIR / "models/all13_forest/model_B_forest_nocw.joblib"


def resolve_default_thresholds(model_path: Path):
    stem = model_path.stem.replace("model_", "thresholds_")
    candidate = model_path.with_name(f"{stem}.json")
    return candidate if candidate.exists() else None


def parse_args():
    p = argparse.ArgumentParser(description="Launch the Wish Upon A Star 3D Observatory UI.")
    p.add_argument("--data", default=str(resolve_default_data()), help="Path to SDSS DR17 CSV")
    p.add_argument("--model", default=None, help="Path to saved .joblib model (auto-detected if omitted)")
    p.add_argument("--thresholds", default=None, help="Optional thresholds .json (auto-detected if present)")
    p.add_argument("--no-thresholds", action="store_true", help="Disable auto-loading thresholds JSON")
    p.add_argument("--max-mag-err", type=float, default=None,
                   help="Photometric error cut (defaults to the model's training setting; 0 to disable)")
    p.add_argument("--err-bands", choices=list(ERR_BAND_SETS), default=None,
                   help="Error filter bands (defaults to the model's training setting)")
    p.add_argument("--require-logg", action="store_true",
                   help="Hide stars without a valid loggadop measurement")
    p.add_argument("--debug", action="store_true", help="Enable WebView developer tools")
    return p.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model) if args.model else resolve_default_model()
    if args.no_thresholds:
        thresholds_path = None
    elif args.thresholds:
        thresholds_path = Path(args.thresholds)
    else:
        thresholds_path = resolve_default_thresholds(model_path)

    server, port = start_ui_server(UI_DIR)
    api = StarObservatoryAPI(
        data_path=args.data,
        model_path=model_path,
        thresholds_path=thresholds_path,
        max_mag_err=args.max_mag_err,
        err_bands=args.err_bands,
        require_logg=args.require_logg,
    )

    webview.create_window(
        title="Wish Upon A Star — SDSS DR17 Observatory",
        url=f"http://127.0.0.1:{port}/index.html",
        js_api=api,
        width=1440,
        height=900,
        min_size=(960, 620),
        background_color="#08090B",
    )
    try:
        webview.start(debug=args.debug)
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
