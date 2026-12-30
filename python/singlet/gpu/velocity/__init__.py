# SPDX-License-Identifier: MIT
"""
singlet.gpu.velocity — GPU-native RNA velocity preprocessing and estimation.

Exposes:
    moments  — first/second-order moment smoothing (drop-in for scvelo.pp.moments).
    velocity — steady-state RNA velocity (drop-in for scvelo.tl.velocity, mode='steady_state').

Underlying C++ kernel (preprocess/velocity_prep.h —
``singlet::gpu::preprocess::velocity_prep_compute`` kernel).

scvelo parity
-------------
Both functions mirror the scvelo 0.3 API for their respective modes.
Only ``mode='steady_state'`` is supported for velocity(); dynamical and
stochastic modes are deferred to a future cycle.

Requires the compiled extension ``singlet.gpu._core``, built from source (docs/gpu.md).
"""

from .moments import moments
from .velocity import velocity

__all__ = ["moments", "velocity"]
