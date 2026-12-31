# Changelog

Release notes for the Python package, the R package, and the processing pipeline. The three share one version number.

## [1.4.16] (2026-12-31)

**Libraries beside gene expression.** `singlet.load(gse, modalities=["counts", "protein", "hashtags", "guides", "receptors"])`
reads the surface protein, sample tag, CRISPR guide, and T or B cell receptor libraries of each sample. Protein and tag counts go
to `obsm` (R: `altExp`). The tag, clonotype, and receptor of each cell go to `obs`, with the chains in `obsm["receptors"]`
(R: `colData`). Only the requested files are downloaded, and a file counted on an earlier version of the cells is refused.
In R, receptors need the `nanoparquet` package.

**Calls from sample tags.** `hashtag_call` is `singlet`, `doublet`, or `unassigned`. A `doublet` has two sample tags and evidence of two cells; a cell with two tags
and no such evidence is `unassigned`. `two_hashtags` names both tags of either.

**Samples without gene expression.** A study can list samples that have only other libraries. They load by accession, as cells
without genes, and stay out of a study's default load.

**Ribosomal RNA genes.** New samples are counted on references that add eight ribosomal RNA genes (`GRCh38-2024-A-rDNA`,
`GRCm39-2024-A-rDNA`). A table with samples of both kinds keeps these rows, and `ribosomal_measured` in `obs` (R: `colData`) marks
the cells that were counted with them. `singlet.gene_values()` (R: `singlet_gene_values()`) returns the other cells as missing.

**Files and tables.** `Study.modalities()` and R's `singlet_study_modalities()` list these types. `Study.companion_files()`,
`.companion_table()`, and `.companion_path()` (R: `singlet_companion_files()`, `singlet_companion_table()`) return the stored files.
`singlet.download` keeps them in an offline copy. The layout is in `docs/format-s1.md`, section 13.
**What a sample's non-host reads were.** Reads that do not align to the host are reported by cause rather than by the
reference record that matched, since the record's species is often not what the sample contains: a lentiviral vector, a
vaccine antigen, mycoplasma in the culture, ribosomal RNA from a kit enzyme, the sequencing control.

```python
singlet.nonhost("GSE138867")                      # one row per sample and cause
singlet.nonhost("GSE138867", cause="construct")   # every vector, by group
singlet.nonhost("GSE138867", kingdom="bacteria")  # by organism, which crosses cause
```

In R, `singlet_nonhost("GSE138867", cause = "construct")`. The calls come from the catalog rather than from rules
carried in the package, so a change to them reaches both packages without a release. A sample is the unit: these are
facts about samples, not per-cell counts, and read counts per record stay in the study facts at
`https://data.singlet.bio/s1/f/<GSE>.json`.

The pipeline counts exactly as in 1.4.15, and data loads the same way.

## [1.4.15] (2026-12-29)

A maintenance release. The pipeline counts exactly as in 1.4.14, and data loads the same way.

**Removed.** These Python functions pointed at services that never opened, and they always raised `NotImplementedError`:

| Removed | Use instead |
|---|---|
| `singlet.login` | `singlet.set_api_key`, or set `SINGLET_API_KEY` |
| `singlet.query`, `singlet.search` | `singlet.find`, `singlet.atlas.find_cells` |
| `singlet.annotate`, `singlet.project`, `singlet.gene_programs` | `singlet.annotate_cell_types`, `singlet.predict_cell_type` |
| `singlet.atlas.index`, `.sample`, `.search` | `singlet.catalog`, `singlet.info`, `singlet.find` |
| `singlet.gpu.io.write_anndata_to_pz` | `singlet.write_1pz` |

**Fixed.** `singlet.run_pipeline` and `singlet-process` accept paired FASTQ files. They used to stop with an error from the
`encode` step. The `organism` argument now selects the genome index as well as the gene annotation. Before, the pipeline guessed
the genome from the reads, so a mouse sample could be counted against the human annotation. `singlet.pack_gse` removes
file paths and host names from every JSON file and STAR log it packs. In R, `load(x, as = "seurat")` works with the development
version of S4Vectors.

**Documentation.** Data served by singlet.bio is licensed under CC BY-SA 4.0. Earlier files in this repository said CC0. The
README, the pipeline guide, and the installation pages are rewritten.

**Barcode reads of mixed length.** When some barcode reads (read 1) were shorter than the barcode plus the UMI, the encoder
stored the UMIs of later reads in the same block at the wrong position, so those reads got wrong UMIs or barcodes. Every read
now keeps its own length. A read that ends inside the UMI is padded with N, and a read that ends inside the barcode is dropped;
the encoder reports both counts. A run in which some spots lack one read no longer pairs unrelated reads. Libraries whose read 1
has one fixed length were never affected. If you processed mixed-length libraries with 1.4.14 or earlier, process them again.

## [1.4.14] (2026-12-19)

- **Free downloads with a daily limit.** You can open 100 studies a day without a key and 1,000 with a free API key. Past the
  limit, the loader raises `StudyLimitError` (R: class `singlet_s1_study_limit`) and gives the reset time.
- **Visium.** `singlet.load` returns spot positions, tissue images, and scale factors from the authors' Space Ranger files, in
  the layout that Squidpy and scanpy read. In R, `load(x, as = "spe")` returns a `SpatialExperiment`. The content of
  `spatial_summary.json` moved to `uns["spatial"][gsm]["metadata"]["singlet_summary"]`.
- **Contrasts.** `singlet.atlas.contrast` (R: `singlet_contrast`) finds studies that hold two groups of samples and suggests a
  matched control. `atlas.fields` lists every searchable field, and `atlas.search_cells` counts cells by any of them.
- **Changed.** `atlas.gather` and R's `singlet_fetch_cells` and `singlet_gather` download whole samples and keep the matching
  cells, because the server no longer extracts cells.
- **Fixed.** Visium samples that list every spot on the slide load correctly.

## [1.4.12] (2026-12-13)

- `singlet.read_cells` (Python and R) opens the cell downloads from the singlet.bio search page.
- `singlet.phate` works with scikit-learn 1.10.

## [1.4.11] (2026-12-03)

- `from singlet import atlas` is the public name of the client that finds and loads cells across all studies.

## [1.4.10] (2026-11-26)

- **Visium.** The called set of a sample is the authors' `in_tissue` spots when their positions file is given, and otherwise
  every slide spot with at least 100 UMIs (`--visium-min-umi`). The earlier count-based estimate could drop half of a slide that
  was fully covered by tissue.

## [1.4.9] (2026-11-26)

- `singlet gpu-pool` counts reclaimable file cache as free memory, so it admits more samples to a node.

## [1.4.8] (2026-11-25)

- **Parse Evercode WT v2.** Barcode reads are no longer trimmed to 66 nt, which had left no cells.
- **Read loss.** Runs whose read layout changes partway keep all their reads, and every read is written or counted under a
  named reason in `<output>.accounting.json`.
- `summary.json` reports `strand_sense_fraction_3p` and `strand_informative_reads`.

## [1.4.3] to [1.4.7] (2026-11-23 to 2026-11-25)

- Protocol detection no longer assigns a 10x library to another chemistry when at least 25% of its barcode reads match a 10x
  barcode list exactly. The check covers both reads and single-segment layouts.

## [1.4.0] to [1.4.2] (2026-11-18 to 2026-11-20)

- The GPU pipeline is faster and uses less host memory, with the same outputs. It recovers from low device memory by working in
  smaller chunks.
- `singlet gpu-pool` respects the memory limit of a Slurm job.
- Donor demultiplexing no longer splits one person into several donors.
- Ambient RNA estimates and doublet scores changed. Count matrices did not.
- HLA typing can be turned off per chemistry (`--hla-gpu-3p off`, `--hla-gpu-5p off`).

## [1.3.9] (2026-11-14)

- Bacterial and fungal species in the non-host screen keep separate ids. Bacterial records had been labeled as fungal, and some
  fungal reads had been counted under a bacterium.

## [1.3.5] to [1.3.8] (2026-11-11 to 2026-11-13)

- **Pipeline.** New intron counting rules follow STARsolo's gene set and give mitochondrial genes precedence. New outputs cover
  transposable elements, RNA editing, HLA types, and all-site allele counts.
- **Cell lines.** Cells of a cell line carry the line's name and Cellosaurus id as their cell type. Pass `sample_facts=False` to
  keep the automatic label.
- **Clients.** `io_threads` sets the number of parallel requests. Interrupted downloads are retried, and
  `~/.singlet/api_key` is read.
- **`write_s1` with a gene pack.** Files read back correctly, and gene ids that the pack does not contain raise an error. Files
  written this way by 1.3.3 or earlier need `genes=` to be read.
- `singlet.derive`, `singlet.adt.chemistry`, and `singlet.adt.gex` are removed.

## [1.3.4] (2026-11-06)

- **Pipeline.** Alignments stream directly into counting, and results no longer depend on the number of workers. A
  CellRanger4-style aligner profile applies per protocol.
- **Cell calling.** `is_cell` follows EmptyDrops as Cell Ranger runs it, and `called_lowrna` adds low-RNA cells. Doublet scores,
  ambient RNA estimates, reads per UMI, and ancestry labels are new.
- **Assays.** ATAC, Multiome, Visium, hashing, CRISPR guides, SPLiT-seq, and inDrop are supported.
- **GPU.** `singlet --engine gpu` runs mapping and counting on CUDA devices with the same outputs. It is off by default and needs
  a CUDA build.

## Earlier releases

Version 1.0.0 (2026-10-16) was the first release of the current package. Releases 0.1 to 0.5 of `singlet` on PyPI are an
unrelated project from 2017 to 2019.
