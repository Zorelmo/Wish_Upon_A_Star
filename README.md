# Wish Upon A Star

**Wish Upon A Star** is a stellar classification and interactive 3D visualization desktop application built on the **SDSS DR17** spectroscopic catalog. It trains machine learning models (Decision Trees and Random Forests) to classify stars across **13 spectral types** using only photometric color indices (`u-g`, `g-r`, `r-i`, `i-z`), and renders each star in a native **3D Observatory** (`pywebview` + Three.js) driven by real astrophysical properties—effective temperature ($T_{\text{eff}}$), surface gravity ($\log g$), estimated radius and luminosity, blackbody color, animated surface convection, corona, and an optional $1\,R_\odot$ Sun scale comparison.

![Wish Upon A Star — 3D Observatory UI](assets/screenshot.png)

## Quick Start (Windows Release — No Python Required)

1. Go to the **[Releases](../../releases)** page and download `WishUponAStar-Windows-x64.zip`.
2. Extract the entire ZIP archive to a folder of your choice.
3. Open the extracted `WishUponAStar` folder and double-click **`WishUponAStar.exe`**.

> **Note:** Requires Windows 10/11 and an internet connection (for Three.js and fonts). Because the executable is unsigned, Windows Defender SmartScreen may show a warning on first launch—click **More info** → **Run anyway**.


## Collection of the data

Get the dataset from [CasJobs](https://mastweb.stsci.edu/mcasjobs/) by selecting in the query tab (after login) the context `SDSSDR17` and inputting this command :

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

Download a `.csv` file of the output and put it in `data/stars_dr17_err.csv`.

## Python packages to use

| Package | Use |
|---------|-----|
| numpy | numerical computing |
| pandas | loading and cleaning the dataset |
| scikit-learn | decision trees, random forest, evaluation |
| matplotlib | plots (confusion matrix, threshold curves) |
| joblib | saving and loading the trained model |
| pywebview | native desktop window hosting the 3D Three.js observatory |

Install them with :

```bash
pip install -r requirements.txt
pip install pywebview
```

## Supported classes

The pipeline maps SDSS DR17 `subClass` labels into **13 spectral classes** :

* **Main MK sequence :** `O`, `B`, `A`, `F`, `G`, `K`, `M`
* **Ultracool / Brown dwarfs :** `L`, `T`
* **Exotic & compact objects :** `WD` (White Dwarfs), `CARBON` (Carbon stars), `CV` (Cataclysmic Variables), `OTHER`

Size / luminosity classes (`Main-Sequence Dwarf (V)`, `Subgiant (IV)`, `Giant (III)`, `Supergiant / Hypergiant (I-II)`, plus `White Dwarf (D)`, `Brown Dwarf`, `Compact Binary (CV)`, and `Carbon Giant`) are derived from `loggadop` and the spectral classification.

## Training the models

Run from the root of the project.

Train the **full 13-class Random Forest** on Scenario B (adjacent color indices `u-g, g-r, r-i, i-z`) using `--err-bands griz` (avoids dropping cool `K/M/L/T` stars due to faint UV `u`-band errors) :

```bash
python -m src.train --data data/stars_dr17_err.csv --max-mag-err 0.05 --err-bands griz --scenario B --model forest --classes all --class-weight none --max-depth 14 --out models/all13_forest
```

Compare all four feature scenarios (`A`, `B`, `C`, `D`) on `B A F G` with a Decision Tree :

```bash
python -m src.train --data data/stars_dr17_err.csv --max-mag-err 0.05 --scenario all --model tree --classes B A F G --class-weight none --max-depth 12 --out models/err_005_all_tree
```

Models (`.joblib`), confusion matrices (`.png`), and test predictions (`.csv`) are saved in the `--out` folder.

## Tuning thresholds (optional)

Tune probability thresholds on the saved test predictions to recover recall on under-predicted classes (e.g. `G` and `B`) :

```bash
python -m src.thresholds --pred models/all13_forest/test_predictions_B_forest_nocw.csv --tune-classes G B
```

This saves `thresholds_B_forest_nocw.json` and the corresponding plots next to the predictions file.

## Launching the 3D Observatory (Desktop UI)

Launch the interactive 3D desktop window (automatically loads `data/stars_dr17_err.csv`, `models/all13_forest/model_B_forest_nocw.joblib`, its matching `err_bands` filter, and thresholds if present) :

```bash
python -m src.app
```

To specify a custom model or dataset :

```bash
python -m src.app --data data/stars_dr17_err.csv --model models/all13_forest/model_B_forest_nocw.joblib --thresholds models/all13_forest/thresholds_B_forest_nocw.json
```

### Using the UI window

* **Selecting stars (Header bar) :** Click **Random** (or press `R`) to pick a random star from the catalog, type a specific star number into the `#` index field and press `Enter`, or step backward/forward through the catalog with `[` and `]`.
* **3D Viewport (Mouse controls) :** Click and drag to orbit around the star, scroll to zoom in/out, and press `0` to smoothly reset the camera framing. Floating labels above the spheres identify the star's `#` index and the `Sun` reference when enabled.
* **Sun comparison :** Toggle **Compare Sun** (`S`) to place a $1\,R_\odot$ ($5,778\text{ K}$) reference Sun beside the inspected star so size differences (e.g. a $0.013\,R_\odot$ White Dwarf vs. a Giant) are immediately visible.
* **Telemetry & Classification panel (Right sidebar) :**
  * Displays the **predicted spectral class**, ground-truth match/miss against the SDSS `subClass` label, and per-class probability bars (use the **Top 5 / All 13** toggle to expand all classes; vertical ticks mark any active tuned thresholds).
  * Shows the star's **size class**, physical properties ($T_{\text{eff}}$, $\log g$, $[\text{Fe/H}]$, estimated $R/R_\odot$ and $L/L_\odot$, spectrum S/N, and sky coordinates), dereddened `u g r i z` magnitudes, and the 4 color indices (`u-g, g-r, r-i, i-z`).
  * Collapse the panel anytime (`I`) for an unobstructed view; the 3D camera automatically re-centers.
* **Filtering & Simulation controls :** Use the **Spectral Class** and **Size Class** dropdowns to restrict random sampling to specific stellar types (such as `WD`, `CV`, `M`, or `Giant`). Use the simulation sliders and pause button (`Space`) to adjust surface convection/rotation speed and visual intensity.

**Keyboard shortcuts in the 3D Observatory :**

| Key | Action |
|-----|--------|
| `R` | Select a random star (respecting active class / size filters) |
| `[` / `]` or `Left` / `Right` | Step to the previous / next star in the catalog |
| `/` | Focus the star `#` index input |
| `S` | Toggle the $1\,R_\odot$ Sun comparison sphere |
| `Space` | Pause / resume surface convection and rotation |
| `I` | Collapse / expand the telemetry panel |
| `0` | Reset camera framing |
| `?` | Show shortcuts reference |

## CLI Star Inspector & Predicting

Inspect a random or numbered star directly in the terminal (interactive mode) :

```bash
python -m src.inspect_star --model models/all13_forest/model_B_forest_nocw.joblib
```

Or run one-shot inspection (`--random` or `--index <N>`) :

```bash
python -m src.inspect_star --model models/all13_forest/model_B_forest_nocw.joblib --random
python -m src.inspect_star --model models/all13_forest/model_B_forest_nocw.joblib --index 42
```

Predict the spectral class of a single star from its dereddened `u g r i z` magnitudes :

```bash
python -m src.predict --model models/all13_forest/model_B_forest_nocw.joblib --thresholds models/all13_forest/thresholds_B_forest_nocw.json --mags 18.2 17.1 16.8 16.7 16.6
```

Or predict on a CSV containing `u,g,r,i,z` (or `dered_u..dered_z`) columns :

```bash
python -m src.predict --model models/all13_forest/model_B_forest_nocw.joblib --thresholds models/all13_forest/thresholds_B_forest_nocw.json --csv stars_to_classify.csv
```