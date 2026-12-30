# SPDX-License-Identifier: MIT
"""
singlet.gpu.cna — GPU-native copy-number alteration detection.

Exposes:
    numbat.detect — Numbat CNA detection.

Underlying C++ kernel (cna/numbat.h).
"""

from .numbat import detect

__all__ = ["detect"]
