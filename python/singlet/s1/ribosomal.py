# SPDX-License-Identifier: MIT
"""Ribosomal RNA genes of the ``-rDNA`` references.

``GRCh38-2024-A-rDNA`` and ``GRCm39-2024-A-rDNA`` hold the genes and coordinates of the same references without the suffix, plus eight
ribosomal RNA genes. A study can mix samples of both. Its table then has the ribosomal rows, and the ``ribosomal_measured`` column of
``obs`` says which cells were counted against them: in the other cells a zero in these rows means "not measured".
"""

from __future__ import annotations

import re
import warnings
from typing import Iterable, List, Optional

import numpy as np

#: gene ids of the ribosomal genes (45S spacers and mature RNAs, 5S), human and mouse
GENE_ID = re.compile(r"^ENS(MUS)?G9000000000[1-8]$")
OBS = "ribosomal_measured"


def rows(gene_ids: Iterable) -> np.ndarray:
    """Which of ``gene_ids`` are ribosomal genes (bool)."""
    # the plain test first: a gene table has about 40,000 ids
    return np.array(
        ["G9000000000" in g and bool(GENE_ID.match(g)) for g in map(str, gene_ids)], bool
    )


def mark(adata, measured: np.ndarray, stacklevel: int = 3) -> None:
    """Add ``obs["ribosomal_measured"]`` when the table has ribosomal rows; warn when some of the cells lack the measurement."""
    if not rows(adata.var_names).any():
        return
    measured = np.asarray(measured, dtype=bool)
    adata.obs[OBS] = measured
    if not measured.all():
        warnings.warn(
            f"ribosomal genes were measured in {int(measured.sum()):,} of {len(measured):,} cells; the other cells hold 0 in these rows. "
            f"obs[{OBS!r}] tells them apart, and singlet.gene_values() returns NaN for them",
            UserWarning,
            stacklevel=stacklevel,
        )


def mark_concat(combined, parts: List) -> None:
    """``mark`` for a table joined from ``parts``, in their order."""
    flags = [
        np.asarray(p.obs[OBS], dtype=bool) if OBS in p.obs else np.zeros(p.n_obs, dtype=bool)
        for p in parts
    ]
    mark(combined, np.concatenate(flags), stacklevel=4)


def gene_values(adata, gene: str, layer: Optional[str] = None) -> np.ndarray:
    """The counts of one gene (id or name) per cell, as float, with NaN in the cells where the gene was not measured."""
    hit = np.flatnonzero(np.asarray(adata.var_names) == gene)
    if not len(hit) and "gene_name" in adata.var:
        hit = np.flatnonzero(np.asarray(adata.var["gene_name"]) == gene)
    if len(hit) != 1:
        raise KeyError(
            f"{gene!r} matches {len(hit)} genes" + ("; use its gene id" if len(hit) else "")
        )
    x = (adata.X if layer is None else adata.layers[layer])[:, int(hit[0])]
    v = np.asarray(x.todense() if hasattr(x, "todense") else x, dtype=float).ravel()
    if OBS in adata.obs and rows([adata.var_names[int(hit[0])]])[0]:
        v = np.where(np.asarray(adata.obs[OBS], dtype=bool), v, np.nan)
    return v
