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
        g = G.Guide(["CD3E", "Cd3e", "MS4A1", "Ms4a1"], species=sp)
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
    # without donor labels, a mixed sample gets no group call; cells are called on their own evidence or not at all
    r2 = SX.call_sex(X, genes)
    assert r2.groups["sample"]["call"] is None and r2.groups["sample"]["reason"] == "mixed"
    assert (r2.label[:300] != "male").mean() > 0.97 and (r2.label[300:] != "female").mean() > 0.97
    assert (r2.label[:300] == "female").mean() > 0.5 and (r2.label[300:] == "male").mean() > 0.3


def _lost_xist(n, seed=0, depth=20000, stray_y=0.002e-4, homolog_y=0.0):
    """A female line that has lost XIST: no XIST, chrY UMIs only at the stray rate (and from X homologues, on ZFY)."""
    rng = np.random.default_rng(seed)
    genes = ["XIST", "RPS4Y1", "DDX3Y", "ZFY", "NLGN4Y", "A"]
    lib = rng.integers(depth // 2, depth * 2, n)
    X = np.zeros((n, len(genes)), np.float32)
    X[:, 5] = lib
    X[:, 1] = rng.poisson(lib * stray_y)
    X[:, 3] = rng.poisson(lib * homolog_y)
    return sps.csr_matrix(X), genes


def test_sex_lost_xist_is_no_call_not_male():
    # the 0.2 failure: deep female line, no XIST, a few stray chrY UMIs -> every cell was called male
    X, genes = _lost_xist(3000, homolog_y=0.05e-4)
    r = SX.call_sex(X, genes)
    g = r.groups["sample"]
    assert g["call"] is None and g["reason"] == "no_y_no_xist"
    assert g["y_status"] == "absent" and g["xist_status"] == "absent"
    assert all(v is None for v in r.label)
    assert np.isnan(r.score).all()


def test_sex_shallow_sample_is_thin():
    X, genes = _sex_counts(40, 0, depth=300)
    r = SX.call_sex(X, genes)
    assert r.groups["sample"]["call"] is None and r.groups["sample"]["reason"] == "thin"


def test_sex_intermediate_chry_is_no_call():
    # a chrY rate well above stray reads but far below a Y copy (partial loss of Y, contamination)
    X, genes = _lost_xist(3000, stray_y=0.15e-4)
    r = SX.call_sex(X, genes)
    assert r.groups["sample"]["reason"] == "y_intermediate" and r.groups["sample"]["call"] is None


def test_sex_male_with_xist_is_conflict():
    rng = np.random.default_rng(3)
    n = 800
    genes = ["XIST", "RPS4Y1", "DDX3Y", "A"]
    lib = rng.integers(2000, 8000, n)
    X = np.zeros((n, 4), np.float32)
    X[:, 3] = lib
    X[:, 0] = rng.poisson(lib * 1e-3)
    X[:, 1] = rng.poisson(lib * 3e-4)
    X[:, 2] = rng.poisson(lib * 2e-4)
    r = SX.call_sex(sps.csr_matrix(X), genes)
    assert r.groups["sample"]["call"] is None and r.groups["sample"]["reason"] == "y_and_xist"


def test_sex_female_and_male_calls_with_scores():
    X, genes = _sex_counts(0, 600)
    r = SX.call_sex(X, genes)
    assert r.groups["sample"]["call"] == "male" and r.groups["sample"]["y_status"] == "present"
    assert (r.label == "male").mean() > 0.97 and np.nanmin(r.score[r.label == "male"]) > 0.9
    X, genes = _sex_counts(600, 0)
    r = SX.call_sex(X, genes)
    assert r.groups["sample"]["call"] == "female" and (r.label == "female").mean() > 0.97


def _line(xist_rate, y_rates=(0.0, 0.0), n=800, seed=5):
    """A sample with the given XIST and chrY (RPS4Y1, DDX3Y) rates, per 10,000 UMIs."""
    rng = np.random.default_rng(seed)
    genes = ["XIST", "RPS4Y1", "DDX3Y", "A"]
    lib = rng.integers(10_000, 30_000, n)
    X = np.zeros((n, 4), np.float32)
    X[:, 3] = lib
    for j, r in enumerate((xist_rate, *y_rates)):
        X[:, j] = rng.poisson(lib * r / 1e4)
    return sps.csr_matrix(X), genes


def test_sex_weak_xist_is_female_only_in_a_known_cell_line():
    X, genes = _line(0.7)
    assert SX.call_sex(X, genes).groups["sample"]["reason"] == "no_y_no_xist"
    r = SX.call_sex(X, genes, sample_type="cell line")
    assert r.groups["sample"]["call"] == "female"
    # a pluripotent line, or any other type, keeps the general floor
    for other in ("pluripotent stem cell line", "organoid", "xenograft", "", None):
        assert SX.call_sex(X, genes, sample_type=other).groups["sample"]["call"] is None


@pytest.mark.parametrize("xist_rate", [0.0, 0.05, 0.29])
def test_sex_male_line_without_a_y_is_never_female(xist_rate):
    # up to the highest XIST rate measured in a male line that has lost its Y
    X, genes = _line(xist_rate)
    g = SX.call_sex(X, genes, sample_type="cell line").groups["sample"]
    assert g["call"] is None and g["reason"] == "no_y_no_xist"


def test_sex_one_chry_gene_is_not_a_y():
    X, genes = _line(0.0, (5.0, 0.0))
    g = SX.call_sex(X, genes).groups["sample"]
    assert g["call"] is None and g["reason"] == "y_intermediate"
    assert g["chry_genes_above_stray"] == 1
    X, genes = _line(0.0, (4.0, 1.0))
    assert SX.call_sex(X, genes).groups["sample"]["call"] == "male"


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


def test_ancestry_abstains_on_altered_genome_and_pools():
    rng = np.random.default_rng(23)
    m = 8000
    F = _af(m, rng)
    k = ANC.POPS.index("EUR")
    f = F[:, k]
    dp = rng.integers(20, 60, m)
    # loss of heterozygosity over most of the genome (a cancer line): far fewer sites show both alleles than one person has
    g = rng.binomial(2, f)
    lost = (g == 1) & (rng.random(m) < 0.85)  # heterozygous sites that kept one allele at random
    g = np.where(lost, 2 * (rng.random(m) < f), g)
    ad = rng.binomial(dp, np.clip(g / 2, 0.01, 0.99))
    c = ANC.infer_ancestry(ad, dp, F, n_boot=0)
    assert c.group is None and c.status == "no_call" and "altered genome" in c.reason
    assert c.het_ratio is not None and c.het_ratio < ANC.HET_RATIO_MIN
    # two people pooled: many allele fractions between the genotypes, and more sites showing both alleles than one person has
    g1, g2 = rng.binomial(2, f), rng.binomial(2, F[:, ANC.POPS.index("EAS")])
    p = np.clip((g1 + g2) / 4, 0.01, 0.99)
    c = ANC.infer_ancestry(rng.binomial(dp, p), dp, F, n_boot=0)
    assert c.group is None and "pooled" in c.reason
    # one person of the same ancestry, read at the same depth: a call
    ad = rng.binomial(dp, np.clip(rng.binomial(2, f) / 2, 0.01, 0.99))
    c = ANC.infer_ancestry(ad, dp, F, n_boot=5)
    assert c.group == "EUR" and c.status == "called" and 0.8 < c.het_ratio < 1.2


def test_ancestry_abstains_when_the_estimate_is_unstable():
    rng = np.random.default_rng(5)
    m = 1200
    F = _af(m, rng)
    f = 0.5 * F[:, ANC.POPS.index("EAS")] + 0.5 * F[:, ANC.POPS.index("SAS")]
    dp = rng.integers(1, 4, m)
    ad = rng.binomial(dp, np.clip(rng.binomial(2, f) / 2, 0.01, 0.99))
    c = ANC.infer_ancestry(ad, dp, F, n_boot=20, use_label_model=False)
    assert c.group is None or c.stability is None or c.stability >= ANC.STABILITY_MIN
    if c.group is None:
        assert c.reason and c.status == "no_call"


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
