# SPDX-License-Identifier: MIT
"""singlet.read_cells: the search page's downloads (one file, several parts, several layers, groups) into one AnnData."""

import gzip
import io
import json
import zipfile

import numpy as np
import pytest

pytest.importorskip("anndata")
pytest.importorskip("scipy")

from singlet import read_cells  # noqa: E402

GENES = [("ENSG1", "A"), ("ENSG2", "B"), ("ENSG3", "C")]


def _zip(path, name, cells, counts, modality="counts", groups=None):
    """A download: counts is cells x genes."""
    buf = io.StringIO()
    nz = [(g, c, v) for c, row in enumerate(counts) for g, v in enumerate(row) if v]
    buf.write("%%MatrixMarket matrix coordinate integer general\n")
    buf.write(f"{len(GENES)} {len(cells)} {len(nz)}\n")
    for g, c, v in nz:
        buf.write(f"{g + 1} {c + 1} {v}\n")
    obs = "cell\tgsm\tgse\tcolumn\tcell_type\tn_umi\n" + "".join(
        f"{gsm}_{col}\t{gsm}\tGSE1\t{col}\tT cell\t{sum(counts[i])}\n"
        for i, (gsm, col) in enumerate(cells)
    )
    manifest = {
        "format": "singlet-cells-export",
        "format_version": 1,
        "modality": modality,
        "cells": len(cells),
    }
    if groups:
        manifest["provenance"] = {"groups": groups}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{name}/matrix.mtx.gz", gzip.compress(buf.getvalue().encode()))
        z.writestr(
            f"{name}/features.tsv.gz",
            gzip.compress("".join(f"{i}\t{s}\tGene Expression\n" for i, s in GENES).encode()),
        )
        z.writestr(
            f"{name}/barcodes.tsv.gz",
            gzip.compress("".join(f"{g}_{c}\n" for g, c in cells).encode()),
        )
        z.writestr(f"{name}/obs.tsv.gz", gzip.compress(obs.encode()))
        z.writestr(f"{name}/manifest.json", json.dumps(manifest))
    return path


def test_one_file(tmp_path):
    p = _zip(
        tmp_path / "a.zip", "singlet_cells_a", [("GSM1", 0), ("GSM1", 5)], [[1, 0, 2], [0, 3, 0]]
    )
    a = read_cells(p)
    assert a.shape == (2, 3)
    assert list(a.obs_names) == ["GSM1_0", "GSM1_5"]
    assert a.var["gene_symbol"].tolist() == ["A", "B", "C"]
    np.testing.assert_array_equal(a.X.toarray(), [[1, 0, 2], [0, 3, 0]])
    assert a.obs["n_umi"].tolist() == [3, 3]


def test_parts_stack_and_layers_join(tmp_path):
    _zip(tmp_path / "p1_counts.zip", "x1", [("GSM1", 0)], [[1, 1, 0]])
    _zip(tmp_path / "p2_counts.zip", "x2", [("GSM2", 0)], [[0, 2, 0]])
    _zip(tmp_path / "p1_spliced.zip", "y1", [("GSM1", 0)], [[1, 0, 0]], modality="spliced")
    _zip(tmp_path / "p2_spliced.zip", "y2", [("GSM2", 0)], [[0, 1, 0]], modality="spliced")
    a = read_cells(tmp_path)
    assert a.n_obs == 2
    assert {k for k in a.layers.keys() if k} == {"counts", "spliced"}
    np.testing.assert_array_equal(a.X.toarray(), a.layers["counts"].toarray())
    np.testing.assert_array_equal(a[["GSM2_0"]].layers["spliced"].toarray(), [[0, 1, 0]])


def test_groups(tmp_path):
    groups = [{"name": "KO", "cells": {"GSM1": [0]}}, {"name": "WT", "cells": {"GSM2": [4]}}]
    p = _zip(
        tmp_path / "g.zip", "g", [("GSM1", 0), ("GSM2", 4)], [[1, 0, 0], [0, 1, 0]], groups=groups
    )
    a = read_cells(p)
    assert a.obs["group"].tolist() == ["KO", "WT"]


def test_not_a_download(tmp_path):
    (tmp_path / "x.txt").write_text("no")
    with pytest.raises(FileNotFoundError):
        read_cells(tmp_path / "x.txt")


def test_all_zero_genes_are_kept(tmp_path):
    """Every download carries every gene of its layer, zeros included, in one order, so downloads compare and merge as they are."""
    _zip(tmp_path / "p1_counts.zip", "x1", [("GSM1", 0)], [[1, 0, 0]])
    _zip(tmp_path / "p2_counts.zip", "x2", [("GSM2", 0)], [[0, 0, 0]])
    a = read_cells(tmp_path)
    assert a.var_names.tolist() == [g for g, _ in GENES]
    assert a.shape == (2, 3)


def test_layers_from_different_searches_refused(tmp_path):
    _zip(tmp_path / "a_counts.zip", "a", [("GSM1", 0)], [[1, 0, 0]])
    _zip(tmp_path / "b_unspliced.zip", "b", [("GSM9", 3)], [[0, 1, 0]], modality="unspliced")
    with pytest.raises(ValueError, match="share no cells"):
        read_cells(tmp_path)


def test_partial_layer_warns(tmp_path):
    _zip(tmp_path / "a_counts.zip", "a", [("GSM1", 0), ("GSM1", 1)], [[1, 0, 0], [0, 0, 1]])
    _zip(tmp_path / "a_spliced.zip", "b", [("GSM1", 0)], [[1, 0, 0]], modality="spliced")
    with pytest.warns(UserWarning, match="left out 1 only in counts"):
        a = read_cells(tmp_path)
    assert a.n_obs == 1
