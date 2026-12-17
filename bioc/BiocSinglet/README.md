# BiocSinglet

Bioconductor objects from the [Singlet](https://singlet.bio) atlas: public
single-cell RNA-seq studies from GEO, realigned from the raw reads with one
pipeline, as `SingleCellExperiment` and `SpatialExperiment` objects.

BiocSinglet builds on the CRAN package
[singlet](https://github.com/Singlet-Bio/singlet/tree/main/r), which finds
studies, samples and cells and reads the atlas's `.s1` files into sparse
matrices and data frames. This package adds Bioconductor containers and a
`BiocFileCache` for downloads; it has no reader of its own.

## Install

Once accepted by Bioconductor:

```r
if (!requireNamespace("BiocManager", quietly = TRUE))
    install.packages("BiocManager")
BiocManager::install("BiocSinglet")
```

Until then, from the Singlet r-universe (binaries for Windows and macOS):

```r
install.packages("BiocSinglet", repos = c(
    "https://singlet-bio.r-universe.dev", BiocManager::repositories()))
```

## Use

```r
library(BiocSinglet)
sce <- loadSCE("GSM4728858")                      # a sample, all cells
b   <- cellsSCE("GSE156310", cell_type == "B cell") # some cells of a study
spe <- loadSPE("GSM7998254")                      # a Visium sample
singletSamples("GSE156310")                       # sample metadata only
```

`vignette("BiocSinglet")` gathers one cell type across several GEO studies.

## Development

This package lives in `bioc/BiocSinglet/` of
[Singlet-Bio/singlet](https://github.com/Singlet-Bio/singlet).
`export-to-repo.sh` copies it, with its history, to a repository of its own
for Bioconductor.

## License

MIT.
