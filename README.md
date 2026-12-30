# singlet

Python, R, and C++ tools for [singlet.bio](https://singlet.bio), an open atlas of public single-cell RNA-seq studies
reprocessed from raw reads with one pipeline.

Load any study in the atlas by its GEO accession, as an AnnData object in Python or a `SingleCellExperiment` or `Seurat`
object in R. The repository also holds the pipeline that produces the atlas, so you can run it on your own reads.

## Install

```bash
pip install singlet
```

Wheels cover Python 3.9 and later on Linux, macOS, and Windows, so no compiler is needed.

```r
install.packages(c("remotes", "BiocManager"))
BiocManager::install("SingleCellExperiment")
remotes::install_github("Singlet-Bio/singlet", subdir = "r")
```

The R package compiles from source and needs a C++17 compiler (Rtools on Windows). Extras, source builds, and the C++
library are covered in [docs/installation.md](docs/installation.md).

## Load a study

```python
import singlet

adata = singlet.load("GSE138867")                      # one study
adata = singlet.load("GSM4120733")                     # one sample
adata = singlet.load(["GSE138867", "GSE146974"])       # several, joined on their genes

singlet.find("human lung fibroblasts")                 # search in plain English, returns accessions
singlet.to_h5ad(adata, "study.h5ad")                   # save for other tools
```

```r
library(singlet)

sce <- singlet_load("GSE138867")                       # SingleCellExperiment
obj <- singlet_load("GSE138867", as = "seurat")        # Seurat
hits <- singlet_find("human lung fibroblasts")
```

Downloads are free and cached on your computer. You can open 100 studies a day without an account, or 1,000 with a free API
key from [singlet.bio/account](https://singlet.bio/account) set as `SINGLET_API_KEY`. The count resets at midnight UTC.

## What a sample contains

| Content | Where it appears in Python |
|---|---|
| Gene-level UMI counts, cells by genes | `adata.X` |
| Spliced and unspliced counts | `adata.layers["spliced"]`, `adata.layers["unspliced"]` |
| Ensembl gene ids and gene symbols | `adata.var_names`, `adata.var["gene_name"]` |
| Cell calls and quality metrics | `adata.obs` |
| Cell type (Cell Ontology), chromosomal sex, genetic ancestry | `adata.obs` |
| Sample metadata from GEO | `adata.obs` |
| Splice junctions and exon inclusion | `singlet.load(..., modalities=["splice_junctions", "psi"])` |

The labels are computed, so check them before you rely on them. Cell types are accurate to the lineage level (0.84 per study
for compartment and 0.75 for lineage) and are previews below it. Ancestry is given only for human samples with enough
coverage. Some samples carry more layers, such as V(D)J gene usage or Visium positions and images.
[docs/quickstart.md](docs/quickstart.md) describes the columns.

## Run the pipeline on your own reads

The pipeline is a C++ program for Linux that you build once. It aligns reads with a bundled copy of STAR, then counts
molecules, calls cells, and writes one directory per sample.

```bash
cmake -B build -DSINGLET_BUILD_PIPELINE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
export SINGLET_BINARY=$PWD/build/src/pipeline/singlet
export SINGLET_REF_BASE=/path/to/references
export SINGLET_WHITELIST_DIR=$(python -c "from singlet.whitelists import WHITELIST_DIR; print(WHITELIST_DIR)")

singlet-process SRR11537951 --output-dir out --organism human
singlet-process --reads R1.fastq.gz R2.fastq.gz --output-dir out --organism human
```

[docs/pipeline.md](docs/pipeline.md) lists the build requirements, the reference layout, the known limitations, and the
output files.

## Other parts of the package

- **Analysis.** `singlet.normalize`, `pca`, `neighbors`, `leiden`, `umap`, `rank_genes_groups`, and others cover a standard
  workflow without scanpy. The objects also work directly with scanpy and Bioconductor tools.
- **Cell search.** `from singlet import atlas` finds and loads cells across all studies by cell type, tissue, disease, and
  other fields.
- **PyTorch.** `singlet.torch` streams mini-batches of cells for model training.
- **MCP.** AI assistants can use the hosted server at `https://singlet.bio/mcp`, or the local `singlet-mcp` command from
  `singlet[mcp]`.
- **GPU.** The CUDA analysis module `singlet.gpu` is experimental and must be built from source ([docs/gpu.md](docs/gpu.md)).

## Documentation

- [singlet.bio/docs](https://singlet.bio/docs): the atlas, its fields, and its web API
- [docs/](docs/README.md): installation, quick start, pipeline, file formats, and API reference
- [notebooks/quickstart.ipynb](notebooks/quickstart.ipynb): a worked example
- [CHANGELOG.md](CHANGELOG.md): release notes

## Get help

Ask questions and report problems in [GitHub issues](https://github.com/Singlet-Bio/singlet/issues). Known data problems are
listed at [singlet.bio/known-issues](https://singlet.bio/known-issues). To report a security problem, see
[SECURITY.md](SECURITY.md). Contributions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).

## How to cite

Cite the original study of every dataset you use, by its paper and GEO accession. Cite singlet.bio with the date you accessed
it:

> DeBruine Z. singlet.bio: an open atlas of public single-cell RNA-seq studies reprocessed from raw reads. https://singlet.bio (accessed YYYY-MM-DD).

If you used the software, cite it with its version (`singlet.__version__` or `packageVersion("singlet")`):

> DeBruine Z. singlet: Python, R and C++ client and engine for singlet.bio. Version X.Y.Z. 2026. https://github.com/Singlet-Bio/singlet

BibTeX and RIS entries are at [singlet.bio/about#cite](https://singlet.bio/about#cite). In R, `citation("singlet")` prints
both entries.

## License

The code is released under the [MIT License](LICENSE). Data served by singlet.bio is licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Bundled third-party code and reference tables keep their own
licenses, which are listed in [NOTICE](NOTICE).
