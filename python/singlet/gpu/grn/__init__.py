# SPDX-License-Identifier: MIT
"""
singlet.gpu.grn — GPU-native gene regulatory network inference.

Exposes:
    granie.run_from_csc — GRaNIE multiome GRN inference.

Underlying C++ kernel (grn/granie.h).
"""

from .granie import run_from_csc

__all__ = ["run_from_csc"]
