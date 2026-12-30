# SPDX-License-Identifier: MIT
"""Read cells downloaded earlier from singlet.bio (the zips the search page offered; the server no longer builds them for scripts) into one AnnData.

A download is a zip (or the folder it unpacks to) holding ``matrix.mtx.gz`` (genes x cells, 10x layout),
``features.tsv.gz``, ``barcodes.tsv.gz``, ``obs.tsv.gz`` (every cell's labels and its sample's facts) and
``manifest.json`` (which layer it holds, which cells, and for a download of groups which cells are in which group).
A large download comes as several files of up to 10,000 cells, and each layer (gene counts, spliced, unspliced) as its
own file: ``read_cells`` takes any number of them and returns one AnnData, the parts' cells stacked and the layers
of the same cells side by side.
"""

from __future__ import annotations

import gzip
import io
import json
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    import anndata

_FILES = ("matrix.mtx.gz", "features.tsv.gz", "barcodes.tsv.gz", "obs.tsv.gz", "manifest.json")


def _members(path: Path) -> list[dict[str, bytes]]:
    """Every download inside ``path``: a zip, a folder holding one download, or a folder of zips and folders."""
    out: list[dict[str, bytes]] = []
    if path.is_file() and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            by_dir: dict[str, dict[str, bytes]] = {}
            for name in zf.namelist():
                d, _, base = name.rpartition("/")
                if base in _FILES:
                    by_dir.setdefault(d, {})[base] = zf.read(name)
            out.extend(v for _, v in sorted(by_dir.items()) if "matrix.mtx.gz" in v)
        return out
    if path.is_dir():
        if (path / "matrix.mtx.gz").exists():
            return [{f: (path / f).read_bytes() for f in _FILES if (path / f).exists()}]
        for p in sorted(path.iterdir()):
            if p.suffix == ".zip" or p.is_dir():
                out.extend(_members(p))
        return out
    raise FileNotFoundError(
        f"{path}: not a singlet.bio download (a .zip, or a folder with matrix.mtx.gz)"
    )


def _one(m: dict[str, bytes]):
    import anndata as ad
    import numpy as np
    import pandas as pd
    import scipy.io
    import scipy.sparse as sp

    mat = scipy.io.mmread(io.BytesIO(gzip.decompress(m["matrix.mtx.gz"])))
    x = sp.csr_matrix(mat.T, dtype=np.float32)  # cells x genes
    feats = pd.read_csv(
        io.BytesIO(m["features.tsv.gz"]), sep="\t", header=None, compression="gzip", dtype=str
    )
    var = pd.DataFrame(
        {"gene_symbol": feats[1].values if feats.shape[1] > 1 else feats[0].values},
        index=pd.Index(feats[0].values, name="gene_id"),
    )
    if feats.shape[1] > 2:
        var["feature_type"] = feats[2].values
    if "obs.tsv.gz" in m:
        obs = pd.read_csv(
            io.BytesIO(m["obs.tsv.gz"]),
            sep="\t",
            compression="gzip",
            dtype=str,
            keep_default_na=False,
        )
        obs = obs.set_index("cell" if "cell" in obs.columns else obs.columns[0])
        for c in ("n_umi", "n_counts", "column", "age_years"):
            if c in obs.columns:
                obs[c] = pd.to_numeric(obs[c].replace("", np.nan), errors="coerce")
    else:
        bc = pd.read_csv(
            io.BytesIO(m["barcodes.tsv.gz"]), sep="\t", header=None, compression="gzip", dtype=str
        )
        obs = pd.DataFrame(index=bc[0].values)
    obs.index.name = None
    manifest = json.loads(m["manifest.json"]) if "manifest.json" in m else {}
    groups = (manifest.get("provenance") or {}).get("groups") or []
    if groups and "gsm" in obs.columns and "column" in obs.columns:
        where = {}
        for g in groups:
            for gsm, cols in (g.get("cells") or {}).items():
                for c in cols:
                    where[(gsm, int(c))] = g.get("name")
        obs["group"] = [
            where.get((g, int(c)) if c == c else None) for g, c in zip(obs["gsm"], obs["column"])
        ]
    a = ad.AnnData(X=x, obs=obs, var=var)
    a.uns["singlet_download"] = {
        k: manifest.get(k)
        for k in ("format", "format_version", "index_version", "modality", "cells")
        if k in manifest
    }
    return a, str(manifest.get("modality") or "counts")


def read_cells(paths: str | Path | Iterable[str | Path]) -> "anndata.AnnData":
    """Read one or more singlet.bio cell downloads into one AnnData.

    Parameters
    ----------
    paths
        A downloaded ``.zip``, the folder it unpacks to, a folder holding several downloads, or a list of any of these.

    Returns
    -------
    AnnData of cells x genes. ``X`` holds gene counts when a gene-counts file is given (else the first layer given), and
    ``layers`` every layer given (``counts``, ``spliced``, ``unspliced``) for the cells they share. ``obs`` has each cell's
    labels (cell type, sex, ancestry) and its sample's facts (study, tissue, disease, age, assay, ...); a download of
    groups adds ``obs["group"]``. Genes are joined by Ensembl id.

    Examples
    --------
    >>> adata = singlet.read_cells("singlet_cells_a3f479d2.zip")
    >>> adata = singlet.read_cells("downloads/")          # every part and layer in the folder
    """
    import anndata as ad
    import pandas as pd

    if isinstance(paths, (str, Path)):
        paths = [paths]
    parts: dict[str, list] = {}
    for p in paths:
        for m in _members(Path(p).expanduser()):
            a, layer = _one(m)
            parts.setdefault(layer, []).append(a)
    if not parts:
        raise FileNotFoundError("no singlet.bio download found")
    stacked: dict[str, ad.AnnData] = {}
    for layer, items in parts.items():
        if len(items) == 1:
            a = items[0]
        else:
            a = ad.concat(items, axis=0, join="outer", merge="first", fill_value=0)
            a.obs_names_make_unique()
        stacked[layer] = a
    order = [k for k in ("counts", "spliced", "unspliced") if k in stacked] + [
        k for k in stacked if k not in ("counts", "spliced", "unspliced")
    ]
    main = stacked[order[0]]
    if len(order) == 1:
        main.layers[order[0]] = main.X.copy()
        return main
    cells = main.obs_names
    genes = main.var_names
    for k in order[1:]:
        cells = cells.intersection(stacked[k].obs_names, sort=False)
        genes = genes.union(stacked[k].var_names, sort=False)
    _check_join(cells, {k: stacked[k].n_obs for k in order})
    var = pd.concat([stacked[k].var for k in order])
    var = var[~var.index.duplicated()].reindex(genes)
    out = ad.AnnData(
        X=_reindex_genes(main[cells], genes),
        obs=pd.DataFrame(main.obs.loc[cells]),
        var=var,
        uns=dict(main.uns),
    )
    for k in order:
        out.layers[k] = _reindex_genes(stacked[k][cells], genes)
    return out


def _check_join(cells, sizes):
    """Layers join on the cells they share: refuse layers from different searches, and say when cells are left out."""
    if len(cells) == 0:
        raise ValueError(
            f"the layers {sorted(sizes)} share no cells: they come from different searches. Read each with read_cells() on its own, "
            "and concatenate same-layer downloads (they carry the same genes in the same order)"
        )
    dropped = {k: n - len(cells) for k, n in sizes.items() if n > len(cells)}
    if dropped:
        import warnings

        warnings.warn(
            f"kept the {len(cells):,} cells every layer has; left out "
            + ", ".join(f"{n:,} only in {k}" for k, n in dropped.items()),
            stacklevel=3,
        )


def _reindex_genes(a, genes):
    """``a.X`` with its columns placed at ``genes`` (zeros where ``a`` lacks a gene)."""
    import numpy as np
    import scipy.sparse as sp

    if a.var_names.equals(genes):
        return sp.csr_matrix(a.X)
    pos = genes.get_indexer(a.var_names)
    x = sp.csr_matrix(a.X).tocoo()
    keep = pos[x.col] >= 0
    return sp.csr_matrix(
        (x.data[keep], (x.row[keep], pos[x.col[keep]])),
        shape=(a.n_obs, len(genes)),
        dtype=np.float32,
    )
