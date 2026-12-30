# SPDX-License-Identifier: MIT
"""
singlet.gpu.eqtl — GPU-native single-cell eQTL mapping.

Exposes:
    nebula.run — NEBULA NB mixed-model eQTL mapping.

Underlying C++ kernel (eqtl/nebula.h).
"""

from .nebula import run

__all__ = ["run"]
