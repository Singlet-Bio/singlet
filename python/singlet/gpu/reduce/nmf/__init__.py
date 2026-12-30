# SPDX-License-Identifier: MIT
"""
singlet.gpu.reduce.nmf — GPU-native NMF.

Public functions:
    nmf                  — in-memory NMF fit (Lee-Seung MU + Hsieh-Dhillon CD).
    nmf_chunked          — out-of-core streaming NMF.
    nmf_graph_factorize  — multi-modal joint NMF (not implemented:
                            raises if called).

The entry points live in ``_nmf_core.py`` and are re-exported here. CSI-GEP
(`run_csi_gep`) is not available in this version.
"""

# Re-export the entry points from the core module.
from singlet.gpu.reduce._nmf_core import (
    NmfResult,
    nmf,
    nmf_chunked,
    nmf_graph_factorize,
)

# CSI-GEP: importable, but the underlying
# binding (csi_gep) is only built when SINGLET_GPU_BUILD_DEFERRED is set.
try:
    from .csi_gep import run_csi_gep
except ImportError:
    run_csi_gep = None  # type: ignore[assignment]

__all__ = [
    "nmf",
    "nmf_chunked",
    "nmf_graph_factorize",
    "NmfResult",
    "run_csi_gep",
]
