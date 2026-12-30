# SPDX-License-Identifier: MIT
"""
singlet.gpu.atac — GPU-native ATAC-seq analysis.

Exposes:
    chromvar.compute — chromVAR motif enrichment scoring.

Underlying C++ kernel (atac/chromvar.h).
"""

from .chromvar import compute

__all__ = ["compute"]
