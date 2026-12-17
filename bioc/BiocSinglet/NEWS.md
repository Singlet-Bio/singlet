# BiocSinglet 0.99.0

## NEW FEATURES

- First version, for submission to Bioconductor.
- `loadSCE()` loads studies or samples of the Singlet atlas by GEO accession
  as a `SingleCellExperiment`, with per-cell labels, QC and GEO sample
  metadata in `colData` and other modalities as `altExps`.
- `loadSPE()` loads Visium samples as a `SpatialExperiment` with the
  authors' spot positions and slide images.
- `cellsSCE()`, `fetchCellsSCE()` and `gatherSCE()` load only the cells
  that meet a condition, in one study or across the atlas.
- `singletSamples()` lists the samples of studies and their metadata as a
  `DataFrame`, without counts.
- `asSCE()`, `asSPE()` and `as(x, "SingleCellExperiment")` convert the
  results of the CRAN package singlet; `readCellsSCE()` and `writeS1()`
  read cell downloads and write `.s1` files.
- `downloadStudy()`, `singletCache()` and `singletCacheDir()` keep downloads
  in a `BiocFileCache`.
