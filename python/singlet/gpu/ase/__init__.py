# SPDX-License-Identifier: MIT
"""
singlet.gpu.ase — GPU-native allele-specific expression analysis.

Exposes:
    daesc.run — DAESC beta-binomial ASE calling.

Underlying C++ kernel (ase/daesc.h).
"""

from .daesc import run

__all__ = ["run"]
