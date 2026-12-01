# Collection of the data

Get the dataset from [CasJobs](https://mastweb.stsci.edu/mcasjobs/) by selecting in the query tab (after login) the context SDSSDR17 and inputing this command :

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

Download an .csv file of the output and put it in the data/ folder

# Python packages to use.

| Package | Use |
|---------|-----|
| numpy | numerical computing |
| pandas | loading and cleaning the dataset |
| scikit-learn | decision trees, random forest, evaluation |
| matplotlib | plots (confusion matrix, depth curves, tree) |
| joblib | saving and loading the trained model |