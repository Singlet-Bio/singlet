# SPDX-License-Identifier: MIT
"""
singlet.gpu.lineage — GPU-native mitochondrial lineage tracing.

Exposes:
    detect_clones — MT heteroplasmy clone calling (NEW, no scanpy/MQuad equivalent).

Underlying C++ kernel (anno/mt_lineage.h —
``singlet::gpu::anno::mt_lineage_call_clones`` kernel).

This module exploits the ``mt_alleles.1pz`` singlet output — a (MT sites ×
cells) matrix of per-site heteroplasmy counts — that no other framework reads
natively.  Clone detection is performed entirely on device.

Requires the compiled extension ``singlet.gpu._core``, built from source (docs/gpu.md).
"""

from .mt import detect_clones

__all__ = ["detect_clones"]
