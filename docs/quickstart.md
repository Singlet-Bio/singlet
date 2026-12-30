# Quick start

## Find a study

```python
import singlet

singlet.find("human lung fibroblasts")        # plain English
singlet.catalog("lung")                       # keyword search of the study list
singlet.info("GSE138867")                     # one study
```

## Load it

```python
adata = singlet.load("GSE138867")             # a study
adata = singlet.load("GSM4120733")            # a sample
```

The result is an AnnData object with cells as rows and genes as columns. `X` holds UMI counts, and `layers["spliced"]` and
`layers["unspliced"]` split them.

Load only what you need with `modalities`:

```python
spliced = singlet.load("GSM4120733", modalities=["spliced"])           # layers["spliced"]; X is None
sj = singlet.load("GSM4120733", modalities=["splice_junctions"])       # obsm["splice_junctions"]
```

The choices are `counts`, `spliced`, `unspliced`, `splice_junctions`, `psi`, `mt`, and `vdj`. R's `load()` and `singlet_cells()`
take the same names.

## Cell labels

```python
adata.obs[["cell_type", "cell_type_ontology_term_id", "sex_chrom", "ancestry_hancestro", "called_ed"]]
male = singlet.cells("GSE286650", "cell_type == 'cardiac muscle cell' and sex_chrom == 'male'")
```

| Column | Meaning |
|---|---|
| `cell_type`, `cell_type_ontology_term_id` | Cell Ontology label at the compartment or lineage level. Accuracy per study is 0.84 for compartment and 0.75 for lineage |
| `cell_type_deepest` | The most specific label. A preview: accuracy is 0.43 and 0.32 at the next two levels |
| `sex_chrom`, `sex_score` | Chromosomal sex, which agrees with GEO metadata for 98.1% of samples that state it |
| `ancestry_hancestro`, `ancestry_prob` | Continental genetic ancestry, for human donors with enough coverage |
| `called` | The default cell call |
| `called_ed` | The EmptyDrops cell call |

`cell_type_level=6` puts the most specific label in `cell_type`. The doublet score has not been validated, so it is returned only
with `include_unvalidated=True`.

With anndata 0.13 or later, `adata.layers` also lists `None`, which is anndata's name for `X`.

## Analyze it

```python
singlet.normalize(adata)
singlet.pca(adata)
singlet.neighbors(adata)
singlet.leiden(adata)
singlet.umap(adata)
```

The object also works with scanpy, and `singlet.to_h5ad(adata, "study.h5ad")` saves it for other tools.
