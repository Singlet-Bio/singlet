# SPDX-License-Identifier: MIT
"""
singlet.gpu.de — GPU-native differential expression analysis.

Exposes:
    pseudobulk_de — donor-aware pseudobulk DE via NB GLM kernel.

Underlying C++ kernels: ``de/*.h`` (Wilcoxon, t-test) and
``de/donor_pseudobulk.h`` (donor-aware pseudobulk NB GLM).

The rank_genes_groups / Wilcoxon wrappers live in ``singlet.gpu.tools``.

Requires the compiled extension ``singlet.gpu._core``, built from source (docs/gpu.md).
"""

from .pseudobulk import pseudobulk_de

__all__ = ["pseudobulk_de"]
