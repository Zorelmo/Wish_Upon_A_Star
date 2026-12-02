# Wish Upon A Star

**Wish Upon A Star** is a stellar spectral classifier and 3D visualizer built on the **SDSS DR17** catalog. It classifies stars into **13 spectral types** from photometric color indices (`u-g`, `g-r`, `r-i`, `i-z`) using Decision Trees and Random Forests, and displays them in a desktop app (`pywebview` + Three.js) with an interactive H-R diagram.

![Wish Upon A Star — 3D Observatory UI](assets/screenshot_v1.1a.png)

![Wish Upon A Star — 3D Observatory UI](assets/screenshot_v1.1b.png)

## Quick Start vs. Local Training

* **Quick Start (Standalone Release):** Ready to run with no Python install, dataset download, or training required. Bundles the pre-trained 13-class Random Forest model and a slim curated catalog (up to 1,000 stars per class) for fast startup.
* **Local Setup & Retraining (From Source):** Requires Python and downloading the full SDSS DR17 dataset (~880k stars) from CasJobs. Use this if you want to browse the full catalog, train custom models or feature scenarios, tune probability thresholds, or use the CLI tools.

## Quick Start (No Python Required)

Download the latest archive from the [**Releases**](../../releases) page:

* **Windows (`WishUponAStar-v1.1-Windows-x64.zip`):** Extract the ZIP and run `WishUponAStar.exe`.
* **Linux (`WishUponAStar-v1.1-Linux-x64.tar.gz`):** Extract with `tar -xzf WishUponAStar-v1.1-Linux-x64.tar.gz` and run `./WishUponAStar/WishUponAStar`.

> **Note:** Requires an internet connection (for Three.js and fonts). On Windows, SmartScreen may warn on first launch because the binary is unsigned—click **More info** -> **Run anyway**.

## Collection of the data

Get the full dataset from [CasJobs](https://mastweb.stsci.edu/mcasjobs/) by selecting the `SDSSDR17` context in the query tab and running:

```sql
SELECT
    s.plate, s.mjd, s.fiberID, s.ra, s.dec, s.class, s.subClass,
    s.dered_u, s.dered_g, s.dered_r, s.dered_i, s.dered_z,
    s.modelMag_u, s.modelMag_g, s.modelMag_r, s.modelMag_i, s.modelMag_z,
    s.modelMagErr_u, s.modelMagErr_g, s.modelMagErr_r, s.modelMagErr_i, s.modelMagErr_z,
    p.teffadop, p.loggadop, p.fehadop,
    o.snMedian, o.rChi2
INTO MyDB.stars_dr17_err
FROM SpecPhotoAll s
JOIN SpecObjAll o ON o.specObjID = s.specObjID
LEFT JOIN sppParams p
    ON p.plate = s.plate AND p.mjd = s.mjd AND p.fiberid = s.fiberID
WHERE s.class = 'STAR'
  AND s.subClass <> ''
  AND s.zWarning = 0
  AND s.scienceprimary = 1
  AND s.modelMag_u > -100 AND s.modelMag_g > -100
  AND s.modelMag_r > -100 AND s.modelMag_i > -100
  AND s.modelMag_z > -100
  AND s.dered_u > -100 AND s.dered_g > -100
  AND s.dered_r > -100 AND s.dered_i > -100
  AND s.dered_z > -100
```

Download the output as a `.csv` and save it to `data/stars_dr17_err.csv`.

## Python packages

| Package | Use |
| ----- | ----- |
| numpy | numerical computing |
| pandas | loading and cleaning the dataset |
| scikit-learn | decision trees, random forest, evaluation |
| matplotlib | plots (confusion matrix, threshold curves) |
| joblib | saving and loading the trained model |
| pywebview | desktop window for the 3D UI (`pywebview[qt]` on Linux) |

Install with:

```bash
pip install -r requirements.txt
pip install pywebview
```

## Supported classes

The pipeline maps SDSS DR17 `subClass` labels into **13 spectral classes**:

* **Main MK sequence:** `O`, `B`, `A`, `F`, `G`, `K`, `M`
* **Brown dwarfs:** `L`, `T`
* **Exotic & compact objects:** `WD` (White Dwarfs), `CARBON`, `CV` (Cataclysmic Variables), `OTHER`

Size classes (`Dwarf (V)`, `Subgiant (IV)`, `Giant (III)`, `Supergiant (I-II)`, `White Dwarf (D)`, `Brown Dwarf`, `Compact Binary (CV)`) are inferred from `loggadop` and spectral type.

## Training the models

Run from the project root.

Train the **13-class Random Forest** on Scenario B (`u-g, g-r, r-i, i-z`) with `--err-bands griz`:

```bash
python -m src.train --data data/stars_dr17_err.csv --max-mag-err 0.05 --err-bands griz --scenario B --model forest --classes all --class-weight none --max-depth 14 --out models/all13_forest
```

Compare all four scenarios (`A`, `B`, `C`, `D`) on `B A F G` with a Decision Tree:

```bash
python -m src.train --data data/stars_dr17_err.csv --max-mag-err 0.05 --scenario all --model tree --classes B A F G --class-weight none --max-depth 12 --out models/err_005_all_tree
```

Models (`.joblib`), confusion matrices (`.png`), and test predictions (`.csv`) are saved in `--out`.

## Tuning thresholds (optional)

Tune probability thresholds on saved test predictions to improve recall on under-predicted classes (e.g. `G` and `B`):

```bash
python -m src.thresholds --pred models/all13_forest/test_predictions_B_forest_nocw.csv --tune-classes G B
```

## Launching the Desktop App

```bash
python -m src.app
```

With custom paths:

```bash
python -m src.app --data data/stars_dr17_err.csv --model models/all13_forest/model_B_forest_nocw.joblib --thresholds models/all13_forest/thresholds_B_forest_nocw.json
```

### Key features

* **3D star viewer:** Real-time star rendering driven by $T_{\text{eff}}$, $\log g$, estimated radius, and luminosity, with orbit/zoom and $1\,R_\odot$ Sun comparison (`S`).
* **Interactive H-R diagram (`H`):** Plots catalog stars, constant-radius lines, and the Sun; click anywhere on the plot to select the nearest star.
* **Catalog navigation:** Class-balanced random sampling (`R`), index lookup (`/`), sequential stepping (`[` / `]`), and class/size filters.
* **Telemetry panel (`I`):** Predicted vs. true SDSS class, class probabilities, physical parameters, `u g r i z` photometry with band/index tooltips, and simulation toggles.

### Keyboard shortcuts

| Key | Action |
| ----- | ----- |
| `R` | Pick a random star (balanced across active filters) |
| `[` / `]` or `Left` / `Right` | Previous / next star |
| `/` | Focus star `#` input |
| `H` | Toggle H-R diagram |
| `Click Plot` | Select nearest star on the H-R diagram |
| `S` | Toggle $1\,R_\odot$ Sun comparison |
| `Space` | Pause / resume simulation |
| `I` | Show / hide telemetry panel |
| `0` | Reset camera view |
| `Esc` | Skip animation / close modal |
| `?` | Show shortcuts |

## CLI Star Inspector & Predicting

Inspect stars in the terminal:

```bash
python -m src.inspect_star --model models/all13_forest/model_B_forest_nocw.joblib
python -m src.inspect_star --model models/all13_forest/model_B_forest_nocw.joblib --random
python -m src.inspect_star --model models/all13_forest/model_B_forest_nocw.joblib --index 42
```

Predict a single star from dereddened `u g r i z` magnitudes:

```bash
python -m src.predict --model models/all13_forest/model_B_forest_nocw.joblib --thresholds models/all13_forest/thresholds_B_forest_nocw.json --mags 18.2 17.1 16.8 16.7 16.6
```

Or predict on a CSV with `u,g,r,i,z` (or `dered_u..dered_z`) columns:

```bash
python -m src.predict --model models/all13_forest/model_B_forest_nocw.joblib --thresholds models/all13_forest/thresholds_B_forest_nocw.json --csv stars_to_classify.csv
```