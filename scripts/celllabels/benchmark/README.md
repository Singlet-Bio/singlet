# Cell type benchmark sample lists

Inputs for `scripts/celllabels/score_celltype.py`. Accessions and Cell Ontology terms only; no barcodes or donor data.

## `cxg16_samples.tsv`

These are the samples of the 16 GEO studies in the website's `cxg16` set that can be scored on Singlet's s1 data. Five of the 16 studies have no s1 manifest yet: GSE157480, GSE185224, GSE201773, GSE270225 and GSE280852.

Truth comes from the CELLxGENE curated `cell_type_ontology_term_id`, moved onto Singlet's called cells by barcode. The steps:

1. For each sample, find the CELLxGENE obs grouping whose barcodes overlap the sample's called cells most. A grouping is a categorical column value, or the non-barcode part of the obs id.
2. Require that at least 30% of the sample's called cells are matched.
3. Among the groupings that hold at least 90% of that overlap, take the finest one. This avoids pooled groups, where another sample's cell with the same barcode could stand in for one of ours.
4. Drop barcodes that appear twice in the chosen group.

The `column` field names the grouping column; its values are not stored. Rows with status `no match` are not scored.

## `sorted_population.tsv`

There are 115 primary samples from 112 studies. Each sample's curated cell type in the atlas is one sorted or defined population. No study is linked from CELLxGENE, so CellGuide-derived markers cannot have seen these samples' labels.

- **Selection.** Per term, at most one sample per study, up to a fixed quota per term, with 300 to 12,000 called cells. The draw is random (seed 0). Samples whose curated perturbation agent names a stimulation (CD3/CD28, PMA/ionomycin, IL-2 and so on) are taken first.
- **`activated`.** Marks those stimulated samples.
- **Scoring.** Every cell takes the sample's term. Sorting is never pure, so `cross_compartment` (for example, an endothelial call in sorted T cells) is the unambiguous error. Finer metrics are bounded by sample purity.
