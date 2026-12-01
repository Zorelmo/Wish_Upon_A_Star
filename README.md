# Collection of the data

Get the dataset from [CasJobs](https://mastweb.stsci.edu/mcasjobs/) by selecting in the query tab (after login) the context SDSSDR17 and inputting this command :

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

# Python packages to use

| Package | Use |
|---------|-----|
| numpy | numerical computing |
| pandas | loading and cleaning the dataset |
| scikit-learn | decision trees, random forest, evaluation |
| matplotlib | plots (confusion matrix, threshold curves) |
| joblib | saving and loading the trained model |

Install them with :

```bash
pip install -r requirements.txt
```

# Training the models

Run from the root of the project.

Train the Random Forest on Scenario B (adjacent color indices `u-g, g-r, r-i, i-z`) :

```bash
python -m src.train --data data/stars_dr17_err.csv --max-mag-err 0.05 --scenario B --model forest --classes B A F G --class-weight none --max-depth 12 --out models/err_005_forest
```

Compare all four feature scenarios (`A`, `B`, `C`, `D`) with a Decision Tree :

```bash
python -m src.train --data data/stars_dr17_err.csv --max-mag-err 0.05 --scenario all --model tree --classes B A F G --class-weight none --max-depth 12 --out models/err_005_all_tree
```

Models (`.joblib`), confusion matrices (`.png`), and test predictions (`.csv`) are saved in the `--out` folder.

# Tuning thresholds (optional)

Tune the probability threshold for class `G` on the saved test predictions :

```bash
python -m src.thresholds --pred models/err_005_forest/test_predictions_B_forest_nocw.csv --tune-classes G
```

This saves `thresholds_B_forest_nocw.json` and the corresponding plots next to the predictions file.

# Predicting

Predict the spectral class of a single star from its dereddened `u g r i z` magnitudes :

```bash
python -m src.predict --model models/err_005_forest/model_B_forest_nocw.joblib --thresholds models/err_005_forest/thresholds_B_forest_nocw.json --mags 18.2 17.1 16.8 16.7 16.6
```

Or predict on a CSV containing `u,g,r,i,z` (or `dered_u..dered_z`) columns :

```bash
python -m src.predict --model models/err_005_forest/model_B_forest_nocw.joblib --thresholds models/err_005_forest/thresholds_B_forest_nocw.json --csv stars_to_classify.csv
```