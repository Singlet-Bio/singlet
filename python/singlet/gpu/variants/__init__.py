# SPDX-License-Identifier: MIT
"""
singlet.gpu.variants — GPU-native somatic variant calling from scRNA pileup.

Exposes:
    monopogen.call — Monopogen germline + somatic SNV calling.

Underlying C++ kernel (variants/monopogen.h).
"""

from .monopogen import call

__all__ = ["call"]
