"""Wish Upon A Star — Observatory Desktop Application.

Launches a native desktop window (pywebview + HTML/CSS + Three.js) wired
directly to your SDSS DR17 dataset and trained scikit-learn classifier.

Usage (from the project root):
    python -m src.app
    python -m src.app --model models/err_005_forest/model_B_forest_nocw.joblib
    python -m src.app --data data/stars_dr17_err.csv --thresholds models/err_005_forest/thresholds_B_forest_nocw.json
"""
import argparse
import functools
import http.server
import inspect
import math
import socketserver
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

from .data import VALID_CLASSES, load_dataset
from .predict import load_model, load_thresholds, predict

UI_DIR = Path(__file__).resolve().parent / "ui"
SOLAR_TEFF = 5778.0
SOLAR_LOGG = 4.438


# ---------------------------------------------------------------------------
# Astrophysics & Color Science Helpers
# ---------------------------------------------------------------------------
def _safe_float(val, min_valid=None):
    """Return a JSON-safe Python float or None."""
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


def estimate_teff_from_gr(g_r):
    """Estimate effective temperature (K) from dereddened SDSS (g - r) color.

    Converts g-r to approximate Johnson B-V via Jester et al. (2005) and
    applies Ballesteros' (2012) blackbody formula.
    """
    if g_r is None:
        return SOLAR_TEFF
    bv = 0.98 * g_r + 0.22
    denom1 = max(0.25, 0.92 * bv + 1.70)
    denom2 = max(0.18, 0.92 * bv + 0.62)
    teff = 4600.0 * (1.0 / denom1 + 1.0 / denom2)
    return float(max(3200.0, min(28000.0, teff)))


def classify_size(logg):
    """Map surface gravity (log g in dex) to a stellar size / luminosity class."""
    if logg is None:
        return {
            "key": "UNKNOWN",
            "label": "Unmeasured",
            "roman": "—",
            "detail": "No log g measurement in SDSS sppParams",
        }
    if logg >= 4.0:
        return {
            "key": "DWARF",
            "label": "Main-Sequence Dwarf",
            "roman": "V",
            "detail": "Core hydrogen-burning star (Solar-type dwarf)",
        }
    if logg >= 3.5:
        return {
            "key": "SUBGIANT",
            "label": "Subgiant",
            "roman": "IV",
            "detail": "Evolving off the main sequence",
        }
    if logg >= 1.5:
        return {
            "key": "GIANT",
            "label": "Giant",
            "roman": "III",
            "detail": "Expanded low-gravity convective envelope",
        }
    return {
        "key": "SUPERGIANT",
        "label": "Supergiant / Hypergiant",
        "roman": "I–II",
        "detail": "Extreme-radius luminous supergiant",
    }


def estimate_radius_and_luminosity(teff, logg, spec_class):
    """Estimate R/R_sun and L/L_sun from log g, Teff, and representative mass."""
    base_mass = {
        "O": 20.0,
        "B": 5.5,
        "A": 2.0,
        "F": 1.35,
        "G": 1.0,
        "K": 0.78,
        "M": 0.45,
    }.get(spec_class, 1.1)

    if logg is None:
        # Approximate main-sequence radius from spectral class
        approx_r = {
            "O": 8.0, "B": 3.4, "A": 1.7, "F": 1.3,
            "G": 1.0, "K": 0.82, "M": 0.5,
        }.get(spec_class, 1.0)
        lum = (approx_r ** 2) * ((teff / SOLAR_TEFF) ** 4)
        return approx_r, lum, False

    mass = base_mass
    if logg < 3.5:
        mass = max(mass, 1.6)
    if logg < 1.5:
        mass = max(mass, 8.0)

    # g / g_sun = (M / M_sun) / (R / R_sun)^2
    g_ratio = 10.0 ** (logg - SOLAR_LOGG)
    radius = math.sqrt(mass / max(g_ratio, 1e-6))
    radius = float(max(0.25, min(350.0, radius)))
    lum = float((radius ** 2) * ((teff / SOLAR_TEFF) ** 4))
    return radius, lum, True


def kelvin_to_rgb(kelvin):
    """Approximate sRGB blackbody color [0..1] for a stellar effective temperature."""
    t = max(2500.0, min(35000.0, float(kelvin))) / 100.0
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
        return  # Keep console clean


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
                 max_mag_err=0.05, include_no_size=False):
        self.data_path = Path(data_path)
        self.model_path = Path(model_path)
        self.thresholds_path = Path(thresholds_path) if thresholds_path else None
        self.max_mag_err = max_mag_err
        self.include_no_size = include_no_size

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
                if self.thresholds_path and self.thresholds_path.exists():
                    self.thresholds = load_thresholds(self.thresholds_path)
                else:
                    self.thresholds = None

                # Support both older and updated signatures of src.data.load_dataset
                sig = inspect.signature(load_dataset)
                kwargs = {"keep_classes": self.bundle["classes"]}
                if "max_mag_err" in sig.parameters and self.max_mag_err and self.max_mag_err > 0:
                    kwargs["max_mag_err"] = self.max_mag_err

                df = load_dataset(self.data_path, **kwargs)
                if not self.include_no_size and "loggadop" in df.columns:
                    df = df[df["loggadop"] > -100].reset_index(drop=True)

                if len(df) == 0:
                    raise RuntimeError("No stars remained after catalog filtering.")

                self.df = df
                if "loggadop" in df.columns:
                    logg_vals = df["loggadop"].to_numpy()
                    keys = np.full(len(df), "UNKNOWN", dtype=object)
                    valid = (~np.isnan(logg_vals)) & (logg_vals > -100)
                    keys[valid & (logg_vals >= 4.0)] = "DWARF"
                    keys[valid & (logg_vals >= 3.5) & (logg_vals < 4.0)] = "SUBGIANT"
                    keys[valid & (logg_vals >= 1.5) & (logg_vals < 3.5)] = "GIANT"
                    keys[valid & (logg_vals < 1.5)] = "SUPERGIANT"
                    self.size_keys = keys
                else:
                    self.size_keys = np.full(len(df), "UNKNOWN", dtype=object)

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
        size_order = ["DWARF", "SUBGIANT", "GIANT", "SUPERGIANT", "UNKNOWN"]
        size_counts = {
            k: int((self.size_keys == k).sum())
            for k in size_order
            if int((self.size_keys == k).sum()) > 0
        }

        # Pick an engaging initial star (prefer a star with valid Teff & log g)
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
                "size_counts": size_counts,
                "data_file": self.data_path.name,
                "max_mag_err": self.max_mag_err,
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
        """Move forward/backward in the catalog (respecting active filters if set)."""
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

        teff_measured = _safe_float(row.get("teffadop"), min_valid=0.0)
        if teff_measured is not None:
            teff_effective = teff_measured
            teff_source = "SDSS sppParams"
        else:
            teff_effective = estimate_teff_from_gr(g_r)
            teff_source = "Estimated from g−r"

        logg = _safe_float(row.get("loggadop"), min_valid=-100.0)
        feh = _safe_float(row.get("fehadop"), min_valid=-100.0)
        sn = _safe_float(row.get("snmedian"), min_valid=0.0)
        ra = _safe_float(row.get("ra"))
        dec = _safe_float(row.get("dec"))

        size_info = classify_size(logg)
        radius_solar, lum_solar, radius_from_logg = estimate_radius_and_luminosity(
            teff_effective, logg, pred_cls
        )
        rgb, hex_color = kelvin_to_rgb(teff_effective)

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
                "true_class": true_cls,
                "subclass": subclass_raw,
                "match": pred_cls == true_cls,
                "confidence": float(pred_df[f"proba_{pred_cls}"]),
                "probabilities": probabilities,
            },
            "size": size_info,
            "physics": {
                "teff_k": float(teff_effective),
                "teff_measured": teff_measured is not None,
                "teff_source": teff_source,
                "logg": logg,
                "feh": feh,
                "sn_median": sn,
                "radius_solar": float(radius_solar),
                "luminosity_solar": float(lum_solar),
                "radius_from_logg": bool(radius_from_logg),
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
def resolve_default_model():
    preferred = Path("models/err_005_forest/model_B_forest_nocw.joblib")
    if preferred.exists():
        return preferred
    models_dir = Path("models")
    if models_dir.exists():
        found = sorted(models_dir.rglob("model_*.joblib"))
        if found:
            return found[0]
    return preferred


def resolve_default_thresholds(model_path: Path):
    stem = model_path.stem.replace("model_", "thresholds_")
    candidate = model_path.with_name(f"{stem}.json")
    return candidate if candidate.exists() else None


def parse_args():
    p = argparse.ArgumentParser(description="Launch the Wish Upon A Star 3D Observatory UI.")
    p.add_argument("--data", default="data/stars_dr17_err.csv", help="Path to SDSS DR17 CSV")
    p.add_argument("--model", default=None, help="Path to saved .joblib model (auto-detected if omitted)")
    p.add_argument("--thresholds", default=None, help="Optional thresholds .json (auto-detected if present)")
    p.add_argument("--no-thresholds", action="store_true", help="Disable auto-loading thresholds JSON")
    p.add_argument("--max-mag-err", type=float, default=0.05,
                   help="Photometric error cut (0 to disable)")
    p.add_argument("--include-no-size", action="store_true",
                   help="Include stars without a valid loggadop measurement")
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
        include_no_size=args.include_no_size,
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
