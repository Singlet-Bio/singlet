# SPDX-License-Identifier: MIT
"""
singlet.gpu.reduce — GPU-native dimensionality reduction.

Public API
----------
pca                  — PCA via factornet 5-method SVD auto-select
svd_lanczos          — Lanczos SVD backend
svd_irlba            — factornet IRLBA SVD backend
svd_randomized       — randomized SVD backend
svd_krylov           — Krylov-constrained SVD backend
svd_deflation        — deflation SVD backend

nmf                  — GPU-native NMF via factornet
nmf_chunked          — out-of-core streaming NMF
nmf_graph_factorize  — multi-modal joint NMF via FactorGraph
"""

from .nmf import (
    nmf,
    nmf_chunked,
    nmf_graph_factorize,
)
from .svd import (
    pca,
    svd_deflation,
    svd_irlba,
    svd_krylov,
    svd_lanczos,
    svd_randomized,
)

__all__ = [
    "pca",
    "svd_lanczos",
    "svd_irlba",
    "svd_randomized",
    "svd_krylov",
    "svd_deflation",
    "nmf",
    "nmf_chunked",
    "nmf_graph_factorize",
]
