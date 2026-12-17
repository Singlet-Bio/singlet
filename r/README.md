# singlet (R)

An R client for the [Singlet](https://singlet.bio) single-cell RNA-seq atlas: find studies, samples and cells, read their
metadata, and load counts as sparse matrices with data frames of cell and gene metadata, or as a `Seurat` object. Each
public GEO study is published as one `.s1` object per sample plus a manifest; the package fetches only the parts it needs by
HTTP range requests and caches them.

For `SingleCellExperiment` and `SpatialExperiment` objects use the Bioconductor package
[BiocSinglet](../bioc/BiocSinglet), which builds on this one.

Count matrices are decoded by a header-only C++ reader shared with the Singlet Python package
([`pip install singlet`](https://pypi.org/project/singlet/)); R is a thin Rcpp binding. Zstandard is bundled, so building
from source needs only a C++17 compiler.

## Install

From the Singlet r-universe (binaries for Windows and macOS, no compiler needed):

```r
install.packages("singlet", repos = c("https://singlet-bio.r-universe.dev", "https://cloud.r-project.org"))
```

Once the package is on CRAN, `install.packages("singlet")` is enough. From GitHub, the whole repository (about 43 MB) is
downloaded, so raise R's 60-second download timeout first:

```r
options(timeout = 600)
remotes::install_github("Singlet-Bio/singlet", subdir = "r")
```

For Seurat output (`as = "seurat"`) also run `install.packages("Seurat")`.

**`library(singlet)` loads the wrong package?** An older, unrelated NMF package from `github.com/zdebruine/singlet` has the
same name. If `packageDescription("singlet")$Title` mentions "Non-negative Matrix Factorization", reinstall with the line
above; it replaces that package in the library.

## Quickstart: load studies

```r
library(singlet)

# One study: sparse count matrices plus cell and gene tables (?singlet_data)
d <- singlet_load("GSE138867")
d                                   # genes x cells, assays, cell-table columns
table(d$cells$gsm_id)
d$assays$counts[1:5, 1:5]           # dgCMatrix, genes x cells

# One sample: resolves to its study and keeps only that sample's cells
d <- singlet_load("GSM4120733")

# Several studies, combined on their shared gene axis
d <- singlet_load(c("GSE138867", "GSE146974"))

# Per-cell labels are in the cell table (?singlet_labels); GEO sample fields are geo_*
table(d$cells$cell_type, d$cells$sex_chrom)
deep <- singlet_cells("GSE156310", called_ed & n_umi_exon > 5000, samples = "GSM4728858")

# The samples of a study and their metadata, without counts
singlet_samples("GSE138867")

# ...or as a Seurat object
obj <- singlet_load("GSE138867", as = "seurat")

# Search studies with natural language -> GSE accessions
hits <- singlet_find("T cells from pediatric AML")
d <- singlet_load(hits[1:3])
```

`load()`, `find()`, `find_load()` and `download()` are the same functions under shorter names. They mask `base::load()` and
`utils::find()` once the package is attached, which is why the examples use the `singlet_` names.

A study that is not in the atlas (an unknown accession) stops with a message pointing to
<https://singlet.bio/known-issues>.

## Search and fetch cells across the atlas

```r
# Count and locate cells by label and sample metadata (ontology terms match their descendants)
hits <- singlet_search_cells(list(cell_type = "T cell", sex = "female", tissue = "blood"))
hits                       # cells, samples and studies; hits$studies, hits$samples, hits$facets
hits$unmapped              # how much of the atlas each sample-level filter cannot see

# Fetch the matching cells (only their matrix chunks are downloaded)
d <- singlet_fetch_cells(list(cell_type = "B cell", organism = "Homo sapiens", tissue = "blood"), max_cells = 2000)

# Cells listed elsewhere (MCP get_cells_page / find_cells, Python atlas): (GSM, 0-based columns)
d <- singlet_gather(list(list(gsm = "GSM4728858", columns = c(115L, 175L, 260L))))

singlet_cell_fields()      # every searchable field and its coverage
```

Cell types below lineage level are previews (per-study accuracy 0.84 compartment, 0.75 lineage, 0.43 cell type, 0.32
subtype). Genetic ancestry covers under 2% of cells, and disease is recorded for a minority of samples, so combined filters
can match few cells.

## Other modalities

`singlet_study_modalities("GSE144434")` (CITE-seq of human PBMC) lists what a study's samples carry beyond gene counts (spliced and unspliced layers,
splice junctions and PSI, V(D)J usage), and `singlet_load(..., modalities = )` fetches them. Published objects carry no
per-cell mitochondrial DNA, doublet scores or per-donor germline data.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `SINGLET_DATA_BASE` | `https://data.singlet.bio` | Host serving the `.s1` objects at `<base>/s1/...` |
| `SINGLET_API_BASE` | `https://singlet.bio/api` | Search, cell search and GSM-to-GSE lookups |
| `SINGLET_CACHE_DIR` | `tools::R_user_dir("singlet", "cache")` | Where fetched objects are kept |
| `SINGLET_API_KEY` | unset | Raises the natural-language search limit (see `set_api_key()`) |
| `SINGLET_MAX_REQUESTS_PER_MINUTE` | unset | Caps the request rate (also `options(singlet.max_requests_per_minute = )`) |

`singlet_cache()` lists what the cache holds and `singlet_cache_clear()` removes it.

## Reading pipeline output directly

For `.1pz` files and pipeline output directories you produced yourself:

```r
mat <- read_1pz("samples/GSM4120733/exon_counts.1pz")   # one file -> dgCMatrix
attr(mat, "user_kv")[["gsm_id"]]
dd <- read_singlet_dir("samples/GSM4120733")            # a sample directory -> named list of matrices
```

`singlet_dir_data()` and `as_seurat()` convert such a directory (they need its per-gene `spliced.1pz` or
`gene_counts.1pz`); `BiocSinglet::asSCE(singlet_dir_data(path))` gives a `SingleCellExperiment`.

## How to cite

In a paper, cite the original study of every dataset you use (its paper and GEO accession; the Cite button on each study page at [singlet.bio](https://singlet.bio) gives both) and singlet.bio with the date you accessed it. `citation("singlet")` prints the singlet.bio entry and
this package's entry with the installed version:

```r
citation("singlet")
```

> DeBruine Z. singlet.bio: an open atlas of public single-cell RNA-seq studies reprocessed from raw reads. https://singlet.bio (accessed YYYY-MM-DD).

More formats: [singlet.bio/about#cite](https://singlet.bio/about#cite).

## License

MIT. The bundled Zstandard library is BSD-licensed (see `inst/COPYRIGHTS`). Atlas data is CC0.
