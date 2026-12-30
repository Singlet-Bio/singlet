# SPDX-License-Identifier: MIT
"""
singlet.gpu.io.loader — high-level .1pz ↔ AnnData I/O wrappers.

Underlying C++ kernel (io/pz_device_loader.h — zero-copy .1pz →
DeviceCSC) and the pybind11 module ``_core`` (load_pz, DeviceCsc,
Metadata, PzDeviceMatrix).

Requires the compiled extension ``singlet.gpu._core``, built from source (docs/gpu.md).

API
---
read_pz_to_anndata(pz_dir, *, modality="exon", keep_host_pinned=False) -> AnnData
    Load a .1pz sample directory (or file) and return a GPU-resident AnnData.

"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    import anndata

# ---------------------------------------------------------------------------
# Modality → canonical filename stem mapping.
# Mirrors the singlet output artifact table.
# ---------------------------------------------------------------------------
_MODALITY_TO_STEM: dict[str, str] = {
    "exon": "exon_counts",
    "intron": "intron_counts",
    "gene": "gene_counts",
    "sj": "splice_junctions",
    "snp_ad": "snp_ad",
    "snp_dp": "snp_dp",
    "mt": "mt_alleles",
    "adt": "adt",
    "fragments": "fragments",
}


def _resolve_pz_path(pz_dir: Union[str, Path], modality: str) -> str:
    """
    Resolve a ``.1pz`` file path from a file or sample directory.

    Parameters
    ----------
    pz_dir:
        Direct path to a ``.1pz`` file, or a sample directory containing
        ``{stem}.1pz`` matching *modality*.
    modality:
        Modality key (see ``_MODALITY_TO_STEM``).

    Returns
    -------
    str
        Absolute path to the resolved ``.1pz`` file.

    Raises
    ------
    ValueError
        If *modality* is not recognised.
    FileNotFoundError
        If the resolved path does not exist on disk.
    """
    p = Path(pz_dir)
    if p.is_file():
        return str(p)
    if p.is_dir():
        stem = _MODALITY_TO_STEM.get(modality)
        if stem is None:
            raise ValueError(
                f"Unknown modality '{modality}'. Recognised values: {sorted(_MODALITY_TO_STEM)}"
            )
        candidate = p / f"{stem}.1pz"
        if not candidate.exists():
            raise FileNotFoundError(
                f"Expected {candidate} for modality='{modality}' but file not found in {p}"
            )
        return str(candidate)
    raise FileNotFoundError(f"Path does not exist: {pz_dir}")


def _build_anndata(device_csc, metadata) -> "anndata.AnnData":
    """
    Wrap a :class:`~singlet.gpu.DeviceCsc` + :class:`~singlet.gpu.Metadata`
    into an AnnData with a zero-copy ``cupy.sparse.csr_matrix`` at ``.X``.

    Parameters
    ----------
    device_csc : singlet.gpu.DeviceCsc
        Device CSC matrix (genes × cells).
    metadata : singlet.gpu.Metadata
        Embedded GEO metadata.

    Returns
    -------
    anndata.AnnData
        ``adata.X``  — cupy.sparse.csr_matrix (cells × genes), zero-copy.
        ``adata.obs`` — DataFrame indexed by cell barcodes.
        ``adata.var`` — DataFrame indexed by gene names.
        ``adata.uns['singlet']`` — GEO + provenance dict.
    """
    try:
        import anndata as ad
        import cupy as cp
        import pandas as pd

        # cupy >= 14 removed `cupy.sparse`; the new home is `cupyx.scipy.sparse`
        # which exposes the same csc_matrix / csr_matrix API.
        try:
            import cupyx.scipy.sparse as csp  # cupy >= 14
        except ImportError:
            import cupy.sparse as csp  # cupy < 14 fallback
    except ImportError as exc:
        raise ImportError(
            "read_pz_to_anndata requires anndata, cupy, and pandas. "
            "Install: pip install 'singlet-gpu[anndata]' cupy-cuda12x"
        ) from exc

    rows = device_csc.rows
    cols = device_csc.cols

    # Build zero-copy cupy 1-D arrays via __cuda_array_interface__ dicts
    # returned by the DeviceCsc view properties.
    # cupy >= 14 dtype-strictness: cp.asarray() no longer accepts a plain dict;
    # the object must expose __cuda_array_interface__ as an *attribute*.
    # Wrap each dict in a minimal shim so both cupy 13 and 14 work.  Zero copy.
    class _CaiView:  # lightweight shim — not on the hot path
        def __init__(self, d):
            self.__cuda_array_interface__ = d

    cu_data = cp.asarray(_CaiView(device_csc.data_view))
    cu_indices = cp.asarray(_CaiView(device_csc.indices_view))
    cu_indptr = cp.asarray(_CaiView(device_csc.indptr_view))

    # .1pz stores (genes × cells) CSC.  AnnData convention is (cells × genes)
    # with X in CSR layout.  .T on a csc_matrix returns a view — no data copy.
    genes_x_cells_csc = csp.csc_matrix((cu_data, cu_indices, cu_indptr), shape=(rows, cols))
    cells_x_genes_csr = genes_x_cells_csc.T.tocsr()

    obs_names = list(metadata.colnames) if metadata.colnames else [str(i) for i in range(cols)]
    var_names = list(metadata.rownames) if metadata.rownames else [str(i) for i in range(rows)]

    obs = pd.DataFrame(index=obs_names)
    var = pd.DataFrame(index=var_names)

    singlet_meta = dict(metadata.to_dict())
    singlet_meta["n_genes"] = rows
    singlet_meta["n_cells"] = cols

    adata = ad.AnnData(
        X=cells_x_genes_csr,
        obs=obs,
        var=var,
        uns={"singlet": singlet_meta},
    )
    # Keep device allocation alive: stash on the AnnData object itself as a
    # private attribute (NOT in uns — uns is deepcopied by adata.copy() and
    # pybind11 objects are not picklable, which broke score_genes copy mode).
    # adata.copy() / _mutated_copy() does not propagate extra Python attrs;
    # the copy gets its own deep-copied X with fresh device memory, so it
    # does not need this anchor.
    adata._singlet_gpu_device_ref = device_csc
    return adata


def read_pz_to_anndata(
    pz_dir: Union[str, "os.PathLike[str]"],
    *,
    modality: str = "exon",
    keep_host_pinned: bool = False,
) -> "anndata.AnnData":
    """
    Load a ``.1pz`` sample directory (or file) and return a GPU-resident AnnData.

    ``adata.X`` is a ``cupy.sparse.csr_matrix`` backed by device memory —
    no data is ever copied to the host during load.

    Parameters
    ----------
    pz_dir : str or path-like
        Path to a sample directory (containing ``{modality_stem}.1pz``)
        or directly to a ``.1pz`` file.
    modality : str, default ``"exon"``
        Which modality to load when *pz_dir* is a directory.
        Choices: ``"exon"``, ``"intron"``, ``"gene"``, ``"sj"``,
        ``"snp_ad"``, ``"snp_dp"``, ``"mt"``, ``"adt"``, ``"fragments"``.
    keep_host_pinned : bool, default ``False``
        Retain pinned host copies after device transfer.  Enables use of
        host-pointer SVD adapters without a second copy.

    Returns
    -------
    anndata.AnnData
        ``adata.X`` — cupy.sparse.csr_matrix (cells × genes), zero-copy.
        ``adata.uns['singlet']`` — GEO + provenance dict.

    Examples
    --------
    Load by sample directory::

        adata = read_pz_to_anndata("quant/scrna/GSE127/GSE127918/GSM4037629/")

    Load unspliced counts::

        adata_u = read_pz_to_anndata(sample_dir, modality="intron")
    """
    try:
        from singlet.gpu import load_pz as _load_pz
    except (ImportError, TypeError) as exc:
        raise ImportError(
            "singlet.gpu._core is not available — the C++ extension must be "
            "compiled on a CUDA-capable node.  Run: pip install -e python/ "
            "on a GPU node."
        ) from exc

    path = _resolve_pz_path(pz_dir, modality)
    result = _load_pz(path, keep_host_pinned=keep_host_pinned)
    return _build_anndata(result.mat, result.meta)


__all__ = ["read_pz_to_anndata"]
