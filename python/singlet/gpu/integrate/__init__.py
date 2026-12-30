# SPDX-License-Identifier: MIT
"""
singlet.gpu.integrate — GPU-native batch integration methods.

Exposes:
    harmony_integrate — GPU Harmony integration (drop-in for sc.external.pp.harmony_integrate).
    bbknn             — GPU BBKNN (drop-in for sc.external.pp.bbknn).

Underlying C++ kernel (integrate/harmony.h, integrate/bbknn.h).

Requires the compiled extension ``singlet.gpu._core``, built from source (docs/gpu.md).
"""

from .bbknn import bbknn
from .harmony import harmony_integrate

__all__ = ["harmony_integrate", "bbknn"]
