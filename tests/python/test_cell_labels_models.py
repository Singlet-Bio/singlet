# SPDX-License-Identifier: MIT
"""singlet.celllabels models on synthetic data: guide compilation, gating, sex pooling per donor, ancestry recovery."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sps
from singlet.celllabels import ancestry as ANC
from singlet.celllabels import celltype as CT
from singlet.celllabels import evaluate as EV
from singlet.celllabels import guide as G
from singlet.celllabels import sex as SX


def test_guide_compiles_for_both_species():
    for sp in ("human", "mouse"):
        # every node is allowed in some tissue; compile the union of a few to see the whole tree
        g = G.Guide(
            ["CD3E", "Cd3e", "MS4A1", "Ms4a1"], species=sp, tissue="lung ; brain ; skin ; gut"
        )
        assert g.ids[0] == "root" and g.cl[0] == "CL:0000000"
        assert len(g.nodes) > 200
        assert (g.depth[1:] >= 1).all()
        assert all(c.startswith("CL:") for c in g.cl)


def test_tissue_context_restricts_nodes():
    full = G.Guide(["CD3E"], species="human")
    blood = G.Guide(["CD3E"], species="human", tissue="peripheral blood")
    assert len(blood.nodes) < len(full.nodes)
    assert "t_cell" in blood.index
    assert G.tissue_groups("adrenal gland") == {"adrenal"}  # 'renal' only at a word start
    assert G.tissue_groups("temporal cortex") == {"brain"}


def test_every_guide_cl_id_is_in_the_ontology():
    onto = G.ontology()
    for n in G.load_nodes():
        assert n["cl"] in onto.terms, n["id"]


def _two_lineages(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    markers = sorted({m for nd in G.load_nodes() for m in (nd["markers"].get("pos") or {})})
    genes = markers + ["XIST", "RPS4Y1", "DDX3Y"] + [f"G{i}" for i in range(1500)]
    gi = {g: i for i, g in enumerate(genes)}
    X = rng.poisson(0.1, (n, len(genes))).astype(np.float32)
    h = n // 2
    for g in ("PTPRC", "CD3E", "CD3D", "CD2", "TRAC", "IL7R", "CD8A", "CD8B"):
        X[:h, gi[g]] += rng.poisson(6, h)
    for g in ("PTPRC", "CD19", "MS4A1", "CD79A", "CD79B", "BANK1"):
        X[h:, gi[g]] += rng.poisson(6, n - h)
    # real lineages differ in hundreds of genes, which is what the neighbour graph sees
    X[:h, -1500:-1300] += rng.poisson(1.0, (h, 200))
    X[h:, -1300:-1100] += rng.poisson(1.0, (n - h, 200))
    return X, genes, h


@pytest.mark.parametrize("method", ["guide", "selftrain"])
def test_cell_types_separate_t_and_b(method):
    X, genes, h = _two_lineages()
    r = CT.annotate_cell_types(X, genes, species="human", tissue="blood", method=method)
    t = r.guide.index["t_cell"]
    b = r.guide.index["b_cell"]
    in_t = np.array([t in r.guide.path(int(j)) for j in r.node])
    in_b = np.array([b in r.guide.path(int(j)) for j in r.node])
    # T-like calls include innate-like T nodes (MAIT) that sit beside t_cell in the guide; B and T must not mix
    assert (
        (~in_b[:h]).mean() > 0.95
        and in_b[h:].mean() > 0.9
        and in_t[:h].mean() > 0.8
        and (~in_t[h:]).mean() > 0.95
    )
    assert (
        np.isfinite(r.score[r.node > 0]).all()
        and ((r.score[r.node > 0] >= 0) & (r.score[r.node > 0] <= 1)).all()
    )
    rep = EV.report(
        r.guide, ["CL:0000084"] * h + ["CL:0000236"] * (len(r.node) - h), r.node, r.score
    )
    assert rep["by_depth"][2]["accuracy"] > 0.9


def test_empty_cells_get_no_call():
    X, genes, _ = _two_lineages(200)
    X[:10] = 0
    r = CT.annotate_cell_types(X, genes, species="human", method="guide")
    assert (r.node[:10] == 0).all() and np.isnan(r.score[:10]).all()
    assert all(c is None for c in r.cl[:10])


def _sex_counts(n_f, n_m, seed=0, depth=3000):
    rng = np.random.default_rng(seed)
    genes = ["XIST", "RPS4Y1", "DDX3Y", "UTY", "A", "B"]
    n = n_f + n_m
    lib = rng.integers(depth // 2, depth * 2, n)
    X = np.zeros((n, len(genes)), np.float32)
    X[:, 4] = lib
    X[:n_f, 0] = rng.poisson(lib[:n_f] * 2e-3)
    X[n_f:, 1] = rng.poisson(lib[n_f:] * 4e-4)
    X[n_f:, 2] = rng.poisson(lib[n_f:] * 1e-4)
    return sps.csr_matrix(X), genes


def test_sex_single_donor_sample_inherits_group_call():
    X, genes = _sex_counts(500, 0, depth=800)  # shallow: many cells with zero XIST
    r = SX.call_sex(X, genes)
    assert r.groups["sample"]["call"] == "female"
    assert (r.label == "female").mean() > 0.97


def test_sex_pooled_per_donor():
    X, genes = _sex_counts(300, 300)
    donors = ["donor0"] * 300 + ["donor1"] * 300
    r = SX.call_sex(X, genes, groups=donors)
    assert r.groups["donor0"]["call"] == "female" and r.groups["donor1"]["call"] == "male"
    assert (r.label[:300] == "female").mean() > 0.97 and (r.label[300:] == "male").mean() > 0.97
    # without donor labels, a mixed sample is left to each cell's own evidence
    r2 = SX.call_sex(X, genes)
    assert r2.groups["sample"]["call"] == "ambiguous"
    assert (r2.label[:300] != "male").mean() > 0.9 and (r2.label[300:] != "female").mean() > 0.9


def _af(m, rng):
    F = rng.beta(0.6, 0.6, (m, 5)) * 0.9 + 0.05
    return F


@pytest.mark.parametrize("pop", list(ANC.POPS))
def test_ancestry_recovers_population(pop):
    rng = np.random.default_rng(ANC.POPS.index(pop))
    m = 4000
    F = _af(m, rng)
    g = rng.binomial(2, F[:, ANC.POPS.index(pop)])
    dp = rng.integers(1, 12, m)
    ad = rng.binomial(dp, np.clip(g / 2, 0.01, 0.99))
    c = ANC.infer_ancestry(ad, dp, F, n_boot=5)
    assert c.group == pop and c.prob is not None and c.prob > 0.8
    assert c.hancestro == ANC.HANCESTRO[pop][0]
    assert c.stability == 1.0


def test_ancestry_admixed_and_low_data():
    rng = np.random.default_rng(7)
    m = 6000
    F = _af(m, rng)
    f = 0.5 * F[:, ANC.POPS.index("AFR")] + 0.5 * F[:, ANC.POPS.index("EUR")]
    g = rng.binomial(2, f)
    dp = rng.integers(2, 10, m)
    ad = rng.binomial(dp, np.clip(g / 2, 0.01, 0.99))
    c = ANC.infer_ancestry(ad, dp, F, n_boot=0)
    assert c.group == "admixed" and c.hancestro == "HANCESTRO:0306"
    assert 0.3 < c.q["AFR"] < 0.7 and 0.3 < c.q["EUR"] < 0.7
    few = ANC.infer_ancestry(ad[:50], dp[:50], F[:50])
    assert few.group is None and few.hancestro is None


def test_align_sites_flips_swapped_alleles():
    af = pd.DataFrame(
        {
            "chrom": ["1", "1"],
            "pos": [100, 200],
            "ref": ["A", "C"],
            "alt": ["G", "T"],
            **{p: [0.1, 0.2] for p in ANC.POPS},
        }
    )
    sites = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "pos": [100, 200],
            "ref": ["A", "T"],
            "alt": ["G", "C"],
            "ad": [3, 1],
            "dp": [5, 4],
        }
    )
    ad, dp, F = ANC.align_sites(sites, af)
    assert sorted(zip(ad.tolist(), dp.tolist())) == [(3, 4), (3, 5)]
    assert F.shape == (2, 5)


def test_af_index_matches_merge_join():
    rng = np.random.default_rng(3)
    m = 500
    af = pd.DataFrame(
        {
            "chrom": rng.choice([str(i) for i in range(1, 23)], m),
            "pos": rng.integers(1, 10**8, m),
            "ref": rng.choice(list("AC"), m),
            "alt": rng.choice(list("GT"), m),
        }
    )
    af = af.drop_duplicates(["chrom", "pos"])
    for p in ANC.POPS:
        af[p] = rng.uniform(0.05, 0.95, len(af))
    s = af.sample(200, random_state=0)[["chrom", "pos", "ref", "alt"]].copy()
    s["chrom"] = "chr" + s["chrom"]
    flip = rng.random(len(s)) < 0.3
    s.loc[flip, ["ref", "alt"]] = s.loc[flip, ["alt", "ref"]].to_numpy()
    s["dp"] = rng.integers(1, 9, len(s))
    s["ad"] = rng.integers(0, 1, len(s)) * s["dp"]
    s = pd.concat(
        [
            s,
            pd.DataFrame(
                {"chrom": ["chrX"], "pos": [5], "ref": ["A"], "alt": ["G"], "dp": [3], "ad": [1]}
            ),
        ]
    )
    a1 = ANC.align_sites(s, af)
    a2 = ANC.AFIndex(af).align(s)
    k1 = sorted(zip(a1[1], a1[0], a1[2][:, 0].round(3)))
    k2 = sorted(zip(a2[1], a2[0], a2[2][:, 0].round(3)))
    assert len(k2) == 200 and k1 == k2


def test_ancestry_refuses_defective_depths_and_corrects_reference_bias():
    rng = np.random.default_rng(11)
    m = 6000
    F = _af(m, rng)
    g = rng.binomial(2, F[:, ANC.POPS.index("AFR")])
    dp = rng.integers(10, 40, m)
    # no alternate reads recorded at all (seen in a real study): no call
    c = ANC.infer_ancestry(np.zeros(m, int), dp, F, n_boot=0)
    assert c.group is None and c.reason and "alt read fraction" in c.reason
    # heterozygous sites read at 0.42 alternate (reference-mapping bias): still the right population
    p = np.where(g == 1, 0.42, np.clip(g / 2, 0.01, 0.99))
    ad = rng.binomial(dp, p)
    assert abs(ANC.het_fraction(ad, dp) - 0.42) < 0.02
    c = ANC.infer_ancestry(ad, dp, F, n_boot=0)
    assert c.group == "AFR" and c.prob > 0.9


CT_CHUNK_PAD = 30


def test_cell_types_survive_a_block_of_empty_cells():
    X, genes, _ = _two_lineages(400)
    X = np.vstack([X, np.zeros((CT_CHUNK_PAD, X.shape[1]), np.float32)])
    r = CT.annotate_cell_types(X, genes, species="human", method="guide")
    assert (r.node[-CT_CHUNK_PAD:] == 0).all()
    assert CT.row_ranks(sps.csr_matrix((5, 3), dtype=np.float32)).shape == (0,)


# ------------------------------------------------------------------------------------------- gating rules of cellguide-v2.1
def test_unknown_tissue_keeps_compartments_but_no_tissue_bound_leaf():
    nodes = G.load_nodes()
    for tissue in (None, "", "Tumor", "fetal", "unknown"):
        ok = G.allowed_nodes(nodes, tissue)
        assert {n["id"] for n in nodes if n["parent"] == "root"} <= ok
        for nid in (
            "decidual_macrophage",
            "alveolar_macrophage",
            "airway_smooth_muscle",
            "at2_cell",
        ):
            assert nid not in ok, (tissue, nid)
        assert {"t_cell", "monocyte", "fibroblast", "lymphatic_endothelial", "neuron"} <= ok
        # types found across many organs are not tissue-bound
        assert {"plasma_cell", "cd8_trm", "ilc1"} <= ok
        assert not {"kupffer_cell", "microglia", "hofbauer_cell"} & ok
    assert "caf" in G.allowed_nodes(nodes, "", "tumor")  # what the text does say still counts
    assert "alveolar_macrophage" in G.allowed_nodes(nodes, "lung")


def test_tissue_words():
    assert G.tissue_groups("bone marrow") == {"marrow"}  # not bone
    assert G.tissue_groups("Osteosarcoma") == {"bone_joint"}
    assert G.tissue_groups("human ependymoma") == {"brain"}
    assert G.tissue_groups("cerebral organoid") == {"brain", "embryo"}
    assert G.tissue_groups("Occipital lobe") == {"brain"}
    assert G.tissue_groups("liver lobe") == {"liver"}
    assert G.tissue_groups("temporal cortex") == {"brain"}
    # an organ named only by the diagnosis
    assert "osteoblast" in G.allowed_nodes(G.load_nodes(), "Tumor", "diagnosis: osteosarcoma")


def test_nodes_need_min_markers_to_be_entered():
    genes = sorted({m for n in G.load_nodes() for m in (n["markers"].get("pos") or {})})
    g = G.Guide(genes, species="human", tissue="lymph node")
    lec = g.index["lymphatic_endothelial"]
    cap = g.index["lymphatic_capillary"]
    assert (
        g.n_markers_found[cap] < G.MIN_MARKERS
    )  # CD200 is all that is left once the lymphatic markers are stripped
    assert cap not in g.gateable(lec)
    g1 = G.Guide(genes, species="human", tissue="lymph node", min_markers=1)
    assert g1.index["lymphatic_capillary"] in g1.gateable(g1.index["lymphatic_endothelial"])


def test_lookahead_does_not_lift_a_contradicted_parent():
    g = G.Guide(
        ["PTPRC", "PECAM1", "CDH5", "PROX1", "LYVE1", "MMRN1", "CCL21", "TFF3", "PDPN"],
        tissue="blood",
    )
    endo = g.index["endothelial"]
    lec = g.index["lymphatic_endothelial"]
    s = np.zeros((2, len(g.nodes)), np.float32)
    s[:, lec] = 0.8
    s[0, endo] = -0.08  # PTPRC-positive: the compartment's own markers say no
    s[1, endo] = 0.0  # no evidence either way (erythroid-like): the child may lift it
    eff = CT.lookahead(g, s)
    assert eff[0, endo] == pytest.approx(-0.08)
    assert eff[1, endo] == pytest.approx(CT.BETA * 0.8)


def test_organ_keyed_nodes_take_their_cl_from_the_tissue():
    def cl(nid, tissue):
        g = G.Guide(["CD68"], species="human", tissue=tissue)
        return g.cl[g.index[nid]] if nid in g.index else None

    assert cl("interstitial_macrophage", "lung") == "CL:4033043"  # lung interstitial macrophage
    assert cl("interstitial_macrophage", "heart") == "CL:0000864"  # tissue-resident macrophage
    assert cl("splenic_red_pulp_macrophage", "spleen") == "CL:0000874"
    assert cl("splenic_red_pulp_macrophage", "bone marrow") == "CL:0002476"
    assert cl("b_marginal_zone", "lymph node") == "CL:0009060"
    # evaluation maps a truth label of any of the alternatives to the same node
    full = G.Guide([], species="human", tissue="heart ; lung")
    tm = EV.TruthMapper(full)
    j = full.index["interstitial_macrophage"]
    assert tm("CL:4033043") == j and tm("CL:0000864") != 0
