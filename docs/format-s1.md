# .s1 format: companion objects, spatial members, and author files

The per-sample `.s1` format is read by `singlet.load`. This page documents the companion objects (proteins, sample
tags, CRISPR guides, receptors) and the Visium (spatial) part that the public client implements; section numbers follow the full format specification.

## 6.1 Gene lists within one study

Each matrix names its gene list in `samples[i].members[<matrix>].names.rows.pack`. Samples of one study can use different lists:
`GRCh38-2024-A-rDNA` and `GRCm39-2024-A-rDNA` hold the genes and coordinates of the same references without the suffix, plus eight
ribosomal RNA genes, `ENSG90000000001` to `ENSG90000000008` (mouse `ENSMUSG90000000001` to `ENSMUSG90000000008`).

`packs.exon` and `packs.intron` of the manifest name one list each, as a string. Clients before 1.4.16 put every sample on that list
and cannot read a manifest that names several. From 1.4.16, clients read each sample's own list. A table then has the ribosomal rows
when any loaded sample has them, and `ribosomal_measured` in `obs` (R: `colData`) says which cells were counted with them. The other
cells hold 0 in these rows, which means "not measured": `singlet.gene_values()` (R: `singlet_gene_values()`) returns them as missing.

## 13. Companion objects: libraries beside gene expression

A cell suspension can be sequenced as several libraries: gene expression, surface proteins, sample tags, CRISPR guides, T and B cell
receptors, open chromatin. Each library beside gene expression is published as an object of its own, so it can be added, replaced or
fetched without touching the sample object. The container is the same (section 2), with every member stored as written, so a member
is plain bytes at `off`, `len`.

**Key.** `s1/e/<GSM>/<first 32 hex of sha256>.s1`, where `<GSM>` is the gene expression sample whose cells it describes.

**Manifest.** `samples[i].extra_objects` is a list; absent when there is none:

| field | meaning |
|---|---|
| `kind` | `adt`, `hto`, `crispr`, `vdj`, `atac` |
| `library` | GSM of the library the reads came from |
| `key`, `bytes`, `sha256` | the object |
| `format` | `singlet.tags/1` or `singlet-vdj/1` |
| `for` | `sha256` of the sample object whose cells it was counted on. A client refuses the pair when they differ |
| `n_cells`, `n_tags`, `receptor`, `n_paired`, `n_contigs` | facts for listings |
| `tag_kinds` | optional: the kinds in the panel (`antibody`, `hashtag`, `guide`); without it a client reads `tags.json` |
| `members` | name -> `{kind, off, len}` |

### 13.1 `singlet.tags/1` (`adt`, `hto`, `crispr`)

| member | content |
|---|---|
| `tags.json` | the panel (`tags[]`: `name`, `target`, `kind`, `sequence`, and `cells` = `{offset, bytes, width, count}` into `tags.cells.bin`), the sample tag caller's summary (`calls`), and totals |
| `tags.cells.bin` | one zstd frame per tag: molecules in each called cell as `width` byte planes of `count` bytes, low byte first |
| `tags.cells.tsv.gz` | one row per called cell, in the order of the counts: `barcode`, `molecules`, and for sample tags `call`, `hashtag`, `origin`, `record_label`, `lead`, `certain`, `two_hashtags`, `doublet_evidence` |
| `tags.other.bin` | the counts of every other barcode |

The cells are the called cells of the object named by `for`, matched by barcode (without a `-1` suffix). An antibody library can hold
sample tags too: `kind` is per tag.

`call` is one of three values, and the clients give it as stored:

- `singlet`: one sample tag.
- `doublet`: two sample tags and evidence of two cells, either two donors by genotype or a probability of at least 0.9 from the RNA.
  `doublet_evidence` names the evidence.
- `unassigned`: every other cell, including one with two sample tags and no evidence of two cells.

`two_hashtags` names both tags of a cell that has two, separated by `;`, whichever of the last two calls it has.

In `tags.json`, `calls.assigned`, `calls.doublets`, and `calls.unassigned` may be absent, and in earlier files they are the shares of the
caller, which counts every cell with two tags as a doublet. Count the calls in `tags.cells.tsv.gz` instead.

### 13.2 `singlet-vdj/1` (`vdj`)

| member | content |
|---|---|
| `vdj_cells.parquet` | one row per called cell with a receptor: `col` (0-based row of the cells table), `receptor` (`TCR`, `BCR`, `mixed`), `paired`, `clonotype_id`, `clonotype_size`, `excess_chains`, and per chain `<chain>_cdr3`, `<chain>_v`, `IGH_c` |
| `vdj_contigs.parquet` | every assembled contig: `col` (-1 outside the cells table), `barcode`, chain, genes, CDR3, molecules |
| `vdj_summary.json` | totals and quality control |

Clonotype ids are unique within a sample; clients prefix them with the GSM.

### 13.3 Samples without gene expression

A library whose study has no matching gene expression is kept, as a sample of its own, in a top-level list beside `samples`:

```json
"samples": [],
"samples_without_expression": [
  {"gsm": "GSM…", "n_cells": 5210, "extra_objects": [{"kind": "atac", "library": "GSM…", "key": "s1/e/GSM…/….s1", "…": "…"}]}
]
```

Entries have no `for`. `samples` may be empty when this list is not. A receptor object of such a sample still names its cells by
`col`, an index into the barcodes of its own contigs. Clients released before 1.4.16 ignore the list. A default load of the study
returns its gene expression samples; these load by accession, as cells without genes. `atac` has no registered layout yet: clients
list and download it.

### 13.4 Clients

| | Python | R |
|---|---|---|
| on the cells | `load(gse, modalities=["counts", "protein", "hashtags", "guides", "receptors"])` | `load(gse, modalities = c("counts", "protein", ...))` |
| counts | `obsm["adt"]`, `obsm["hto"]` (DataFrames), `obsm["crispr"]` (sparse) | `altExp("adt")`, `altExp("hto")`, `altExp("crispr")` |
| which cells were measured | `obs["adt_measured"]`, ... | `colData`, same names |
| sample tag of a cell | `obs`: `hashtag`, `hashtag_call`, `hashtag_label`, `two_hashtags` | `colData`, same names |
| receptors | `obs`: `receptor`, `receptor_paired`, `clonotype_id`, `clonotype_size`; `obsm["receptors"]` | `colData`, chains included |
| files and tables | `Study.companion_files()`, `.companion_table()`, `.companion_path()` | `singlet_companion_files()`, `singlet_companion_table()` |

## 14.2 Spatial (Visium)

### Members of the sample object

| member | kind | content |
|---|---|---|
| `spatial_positions.tsv` | 3 (stored, zstd) | one row per spot: `barcode, spot, array_row, array_col, in_tissue, tissue_prob, primary, umis, in_tissue_count, called`. Older objects list every slide spot (4,992 rows), so the client matches rows to the cells table by barcode |
| `spatial_summary.json` | 3 (stored, zstd) | `singlet-spatial-summary/1`: slide list, tissue method, mixture fit, QC thresholds and pass/fail |

### Author files on the data host

Visium samples are not reprocessed. The authors' Space Ranger files (tissue positions, scalefactors, tissue images) are
copied from GEO unchanged and stored as immutable, content-addressed objects:

`s1/sp/<GSM>/<sha256[:32]>.<ext>` with `ext` one of `csv`, `json`, `png`, `jpg`, `tif`, served with
`Cache-Control: public, max-age=31536000, immutable`.

### Link from the manifest

Each sample of the study manifest `s1/m/<GSE>.json` may carry a `spatial` entry:

```json
"spatial": {
  "version": "sp1",
  "library_id": "GSM7998254",
  "positions": "authors",
  "in_tissue_source": "authors",
  "scalefactors": {"spot_diameter_fullres": 89.4, "tissue_hires_scalef": 0.077, "tissue_lowres_scalef": 0.023},
  "files": {
    "tissue_positions":    {"key": "s1/sp/GSM…/<32hex>.csv", "sha256": "…", "bytes": 1, "source_url": "https://ftp.ncbi.nlm.nih.gov/geo/…"},
    "scalefactors_json":   {"…": "same fields"},
    "tissue_hires_image":  {"…": "same fields", "format": "png"},
    "tissue_lowres_image": {"…": "same fields", "format": "png"}
  },
  "join": {"n_author": 4992, "n_author_in_tissue": 2513, "n_matched": 4992, "jaccard": 0.87},
  "note": "plain sentence when something is missing"
}
```

`positions` is `"authors"` when the pixel positions come from the authors' file and `"grid"` when only the slide array grid
is known. `files` holds any subset of the four kinds (empty when GEO has none). Tissue positions use the Space Ranger 2
header `barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres`.

### Fallback index

When a manifest has no `spatial` entry, clients read the study index `s1/sp/<GSE>.json`:

```json
{"version": "sp1", "gse": "GSE252265", "samples": {"GSM7998254": {"…": "the entry above"}}}
```

The client fetches it once per study, only when a loaded sample has `spatial_positions.tsv`. A 404 means the study has no
author files, and positions are the grid. The manifest entry takes precedence over the index.

### What the client returns

`singlet.load("GSE…")` adds the `spatial` modality for samples that have `spatial_positions.tsv`
(`modalities=` given explicitly is honored as written):

- `obsm["spatial"]`: `(pxl_col_in_fullres, pxl_row_in_fullres)` when `positions == "authors"`, with NaN for spots missing
  from the authors' file; otherwise `(array_col, array_row)`. Spots are matched by barcode with the `-<n>` suffix and any
  `prefix_` removed on both sides.
- `obsm["spatial_grid"]`: `(array_col, array_row)` always.
- `obs`: `library_id` (the GSM), `in_tissue` (the authors' flag where matched, else singlet's call), `in_tissue_source`
  (`"authors"` or `"singlet"` per spot), `array_row`, `array_col`.
- `uns["spatial"][GSM]`: `images` (`hires`, `lowres`; only when positions come from the authors and scalefactors exist),
  `scalefactors` (the inline copy, else `scalefactors_json`), and `metadata` with `positions`, `in_tissue_source`,
  `source_urls`, `note` and `singlet_summary` (the parsed `spatial_summary.json`).

`spatial_images=("lowres", "hires")` selects the images to download; `()` downloads none. Every download is checked against
the `sha256` of its entry and cached under `<cache>/s1/sp/`.
