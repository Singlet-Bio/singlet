# SPDX-License-Identifier: MIT
"""
singlet.gpu.tools — GPU-native analysis tools.

Exposes (drop-in replacements for scanpy.tl.*):

    leiden(adata, ...)              — Leiden community detection
    umap(adata, ...)                — UMAP dimensionality reduction
    rank_genes_groups(adata, ...)   — Differential expression
    score_genes(adata, ...)         — Marker gene scoring
    celltypist_predict(adata, ...)  — Reference-based cell type annotation

Underlying C++ kernels:
    - graph/leiden.h                      → leiden
    - embed/umap.h                        → umap
    - de/wilcoxon.h, de/ttest.h           → rank_genes_groups
    - anno/marker_score.h, reference_map.h → score_genes, celltypist_predict
"""

from .leiden import leiden
from .markers import celltypist_predict, score_genes
from .rank_genes_groups import rank_genes_groups
from .umap import umap

__all__ = [
    "leiden",
    "umap",
    "rank_genes_groups",
    "score_genes",
    "celltypist_predict",
]
