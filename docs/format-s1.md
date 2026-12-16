# .s1 format: spatial members and author files

The per-sample `.s1` format is read by `singlet.load`. This page documents the Visium (spatial) part that the public
client implements; section numbers follow the full format specification.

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
