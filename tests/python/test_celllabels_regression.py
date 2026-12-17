# SPDX-License-Identifier: MIT
"""Regression tests of the cell type guide on real counts: subsets of published samples where the shipped 0.2.0 labeller was
wrong (sorted activated / memory CD4 T cells called lymphatic endothelium; tissue-bound leaves such as decidual or alveolar types
in samples of another or unknown tissue; an organ-specific CL id in another organ), and a true lymphatic sample that the fixes
must leave alone. Fixtures: tests/data/celllabels_regression, built by scripts/celllabels/make_regression_fixtures.py (counts of
250 cells over marker and highly expressed genes; no barcodes, donor labels or sex-informative genes).

Each case is also run with the tissue unknown, which must never yield a tissue-specific node."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sps
from singlet.celllabels import celltype as CT
from singlet.celllabels import guide as G

D = Path(__file__).resolve().parents[1] / "data" / "celllabels_regression"
INDEX = json.loads((D / "index.json").read_text())

# CL ids that are wrong wherever they appear in these samples
DECIDUAL = {"CL:4033088", "CL:2000002"}  # decidual macrophage, decidualised stromal cell
LUNG_ONLY = {
    "CL:4033043",
    "CL:0000583",
    "CL:0002598",
}  # lung interstitial / alveolar macrophage, bronchial smooth muscle
PLACENTAL = {"CL:3000001"}  # Hofbauer cell


@pytest.fixture(scope="module")
def runs():
    out = {}
    for name, m in INDEX.items():
        X = sps.load_npz(D / f"{name}.npz")
        genes = (D / f"{name}.genes.txt").read_text().split()
        for tissue in (m["tissue"], ""):
            out[(name, tissue)] = CT.annotate_cell_types(
                X, genes, species=m["species"], tissue=tissue, disease=m["disease"]
            )
    return out


def _frac_under(r, node_id: str) -> float:
    g = r.guide
    if node_id not in g.index:
        return 0.0
    j = g.index[node_id]
    return float(np.mean([j in g.path(int(k)) for k in r.node]))


def _cls(r) -> set:
    return {c for c in r.cl if c}


@pytest.mark.parametrize("name", ["activated_cd4_t_blood", "memory_cd4_t_blood"])
@pytest.mark.parametrize("known", [True, False])
def test_sorted_cd4_t_cells_stay_t_cells(runs, name, known):
    r = runs[(name, INDEX[name]["tissue"] if known else "")]
    assert _frac_under(r, "endothelial") == 0.0
    assert _frac_under(r, "immune") > 0.97
    assert _frac_under(r, "t_cell") > 0.9
    assert "CL:0002138" not in _cls(r)  # endothelial cell of lymphatic vessel


@pytest.mark.parametrize("known", [True, False])
def test_true_lymphatic_endothelium_is_kept(runs, known):
    r = runs[
        ("lymph_node_lymphatic_ec", INDEX["lymph_node_lymphatic_ec"]["tissue"] if known else "")
    ]
    assert _frac_under(r, "lymphatic_endothelial") > 0.9
    assert _frac_under(r, "epithelial") == 0.0


def test_brain_tumour_gets_no_decidual_or_muscle_types(runs):
    r = runs[("ependymoma_myeloid", INDEX["ependymoma_myeloid"]["tissue"])]
    assert G.tissue_groups(INDEX["ependymoma_myeloid"]["tissue"]) == {"brain"}
    assert not _cls(r) & (DECIDUAL | LUNG_ONLY | PLACENTAL)
    assert _frac_under(r, "muscle") == 0.0
    assert _frac_under(r, "immune") > 0.8


def test_osteosarcoma_gets_no_decidual_or_red_pulp_types(runs):
    r = runs[("osteosarcoma", INDEX["osteosarcoma"]["tissue"])]
    assert G.tissue_groups(INDEX["osteosarcoma"]["tissue"]) == {"bone_joint"}
    assert not _cls(r) & (DECIDUAL | LUNG_ONLY | PLACENTAL | {"CL:0000874"})


def test_heart_macrophages_are_not_lung_macrophages(runs):
    for tissue in (INDEX["heart"]["tissue"], ""):
        r = runs[("heart", tissue)]
        assert not _cls(r) & (LUNG_ONLY | PLACENTAL | DECIDUAL)
        assert _frac_under(r, "macrophage") > 0.3
    assert "CL:0000864" in _cls(
        runs[("heart", "Heart")]
    )  # interstitial macrophage, outside the lung


@pytest.mark.parametrize("name", sorted(INDEX))
def test_unknown_tissue_never_yields_a_tissue_specific_node(runs, name):
    r = runs[(name, "")]
    byid = {n["id"]: n for n in G.load_nodes()}
    called = {r.guide.ids[int(j)] for j in np.unique(r.node) if j}
    for nid in called:
        c = byid[nid]
        while True:
            assert not G.tissue_specific(c, byid), (name, nid, c["id"])
            if c["parent"] == "root":
                break
            c = byid[c["parent"]]
