# Collection of the data

Get the dataset from [CasJobs](https://mastweb.stsci.edu/mcasjobs/) by selecting in the query tab (after login) the context SDSSDR17 and inputing this command :

```sql
SELECT
    plate, mjd, fiberID, class, subClass,
    dered_u, dered_g, dered_r, dered_i, dered_z,
    modelMag_u, modelMag_g, modelMag_r, modelMag_i, modelMag_z
INTO MyDB.stars_dr17
FROM SpecPhotoAll
WHERE class = 'STAR'
  AND subClass <> ''
  AND zWarning = 0
  AND scienceprimary = 1
  AND modelMag_u > -100 AND modelMag_g > -100
  AND modelMag_r > -100 AND modelMag_i > -100
  AND modelMag_z > -100
```