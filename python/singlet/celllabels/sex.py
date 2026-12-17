# SPDX-License-Identifier: MIT
"""Chromosomal sex per cell from expression: measure first, conclude only when the measurements support it.

**What is measured** (per cell, and summed per group = the sample, or each donor when genotype demultiplexing found several):

* ``y``: UMIs of the core non-PAR chrY genes (:data:`CHRY_RATE`), as a rate per 10,000 UMIs of the cell or group;
* ``x``: UMIs of XIST, likewise as a rate.

**What is concluded** from those rates, against absolute expectations rather than their split:

* a Y chromosome is *present* when the group's chrY rate reaches the rate a Y copy gives (``y_male_min``, the low edge of
  samples known to be male) and *absent* when it stays at or under the stray rate measured in samples known to be female
  (``y_stray_max``: ambient RNA, index hopping and reads from the X homologues); between the two the evidence is
  *intermediate*; when the group is too small to have shown a Y if it had one it is *thin*;
* XIST is *present* at the rates of an inactive X (``xist_present_min``), *absent* at the stray rates of male samples
  (``xist_absent_max``), *low* in between.

Then: Y present and no XIST -> ``male``; Y absent and XIST present -> ``female``; XIST present with too little depth to test
for a Y -> ``female`` only on plenty of XIST. A female call needs XIST at the rate of an inactive X, not merely above the male
stray rate: male lines that have lost the Y were measured with XIST rates of 0.005 to 0.15 per 10,000, so a trace of XIST next
to an absent Y is the mirror image of the version-2 failure and is left uncalled. Everything else is **no call** with a reason (``reason`` per cell,
``groups[g]["reason"]``), because the evidence does not decide it:

* ``no_y_no_xist``: neither a Y nor XIST (nor XIST above the stray rate of known-male samples). Female cells that have lost XIST (common in cancer and pluripotent lines) and male
  cells that have lost the Y look alike here. The loss of XIST is missing evidence, never evidence for a Y.
* ``y_intermediate``: a chrY rate above the stray rate but below what a Y gives (partial loss of Y, contamination, ambient
  RNA from other samples in the run), or one that rests on a single gene (:data:`Y_GENES_MIN`).
* ``y_and_xist``: a Y and XIST in the same cells (XXY, a male tumour expressing XIST, doublets, contamination).
* ``thin``: too few UMIs to tell.
* ``mixed``: cells of both sexes in one group (pooled donors without demultiplexing, grafts, co-cultures): found before any
  group-level call, from cells whose own evidence is strong. Their cells are called one by one, and the rest are left uncalled.

**Cell lines.** For a sample known to be a cell line (``sample_type="cell line"``, from its catalog record) XIST counts as
present from :data:`CELL_LINE_XIST_MIN`, under half the general floor, because many female lines keep a weak inactive-X signal.
Nothing else changes: without XIST there is still no female call, and a line with neither signal is still left uncalled, so a
male line that has lost its Y does not become female. Pluripotent lines, and organoids grown from them, keep the general floor:
three lines recorded as male show XIST at 0.3 to 1.1 with no chrY, so a weak signal does not separate the sexes there.

A group's call is given to its cells, so that cells with no XIST or chrY UMI (most of them, in shallow data) get their donor's
sex, but only after the group was shown not to be mixed. A cell whose own evidence contradicts its group (XIST in a male
group, a chrY count no stray rate explains in a female group, or substantial XIST and chrY in the same cell) is
``ambiguous``.

Label table: ``sex_chrom`` is ``female`` (PATO:0000383), ``male`` (PATO:0000384), ``ambiguous``, or null (no call).
``sex_score`` is the confidence of the call (null with no call). The measurements and the reason of every group are in
the per-sample summary.

Version history (``model_version`` names it as ``sex=...``):

* ``xist-chrY-split/2``: the split of XIST against chrY UMIs, with no absolute rate. A female sample that had lost XIST was
  judged on its stray chrY reads alone and called male (HeLa, T-47D, most MCF-7 and MDA-MB-231 samples, many WA09).
* ``y-rate-xist/3``: this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Optional, Sequence

import numpy as np
import scipy.sparse as sps

MODEL = "y-rate-xist/3"
PATO = {"female": "PATO:0000383", "male": "PATO:0000384"}

# Non-PAR chrY genes broadly expressed outside the testis, all measured and reported. XIST is the X evidence in both species.
CHRY = {
    "human": (
        "RPS4Y1",
        "DDX3Y",
        "UTY",
        "KDM5D",
        "EIF1AY",
        "ZFY",
        "USP9Y",
        "TXLNGY",
        "NLGN4Y",
        "PRKY",
    ),
    "mouse": ("Ddx3y", "Eif2s3y", "Uty", "Kdm5d"),
}
# The genes whose rate decides whether a Y is present. ZFY, TXLNGY, NLGN4Y and PRKY are left out: in female samples they
# carry most of the stray chrY UMIs (reads of their X homologues ZFX, TXLNG, NLGN4X and PRKX), and NLGN4Y and PRKY are
# barely expressed in many male tissues.
CHRY_RATE = {
    "human": ("RPS4Y1", "DDX3Y", "UTY", "KDM5D", "EIF1AY", "USP9Y"),
    "mouse": ("Ddx3y", "Eif2s3y", "Uty", "Kdm5d"),
}
XIST = {"human": ("XIST",), "mouse": ("Xist",)}


@dataclass(frozen=True)
class SexThresholds:
    """Absolute expectations, in UMIs per 10,000 UMIs. Set on the training studies of the truth panel
    (``tests/python/data/sex_truth``); see ``scripts/sex_truth_panel.py fit``."""

    y_male_min: float  # the lowest chrY rate a Y copy gives (low end of known-male groups)
    y_stray_max: float  # the highest stray chrY rate of known-female groups
    xist_present_min: float  # XIST rate of an inactive X (low end of known-female groups with XIST)
    xist_absent_max: float  # the highest stray XIST rate of known-male groups
    min_expected_y: float = (
        20.0  # a group can show a Y only if a Y would give at least this many UMIs
    )
    min_xist_umis: int = 20  # UMIs of XIST needed to call it present
    min_xist_umis_thin: int = 200  # ... to call a group female without a test for the Y
    # mixed groups: a cell's own evidence
    cell_y_min: int = 2  # chrY UMIs of a male cell
    cell_xist_min: int = 3  # XIST UMIs of a female cell
    cell_p_stray: float = (
        1e-3  # a male cell's chrY count must be this unlikely under the stray rate
    )
    mixed_min_frac: float = 0.05  # each sex's share of the cells with own evidence
    mixed_min_cells: int = 20  # ... and the fewest cells of each
    mixed_excess: float = 5.0  # ... and this many times what stray rates explain


#: Fitted on the training studies of the truth panel (``python scripts/sex_truth_panel.py fit``, which documents the procedure).
#: Each is a rate per 10,000 UMIs. Known-male samples that have a Y run at a chrY rate of 2.7 to 9.3 (median 5.4) and
#: known-female samples that express XIST at 0.0002 to 0.05 (median 0.002), so the band from 0.096 to 1.0 between them is wide,
#: and a group that falls in it is left uncalled rather than pushed to the nearer side. Changing these means re-running the fit
#: and re-recording the panel baseline (``tests/python/data/sex_truth/panel.json``).
THRESHOLDS = {
    "human": SexThresholds(
        y_male_min=1.0, y_stray_max=0.096, xist_present_min=1.1, xist_absent_max=0.013
    ),
    # Not validated: the atlas has no mouse samples yet. The human rates are used until a mouse truth panel exists.
    "mouse": SexThresholds(
        y_male_min=1.0, y_stray_max=0.096, xist_present_min=1.1, xist_absent_max=0.013
    ),
}
SCORE_CAP = 0.999

#: XIST rate that counts as an inactive X in a sample known to be a (non-pluripotent) cell line. The highest rate measured in a
#: male line with no Y is 0.29; the general floor of 1.1 left most female lines that express XIST uncalled.
CELL_LINE_XIST_MIN = 0.4
CELL_LINE = "cell line"
#: A Y is present only when at least this many of the :data:`CHRY_RATE` genes are each above the stray chrY rate.
Y_GENES_MIN = 2


def thresholds_for(species: str = "human", sample_type: Optional[str] = None) -> SexThresholds:
    """The thresholds of a sample. ``sample_type`` is the catalog's sample type; only ``"cell line"`` (human, not pluripotent)
    changes anything, and an unknown type gets the general thresholds."""
    t = THRESHOLDS[species]
    if species == "human" and sample_type == CELL_LINE:
        return replace(t, xist_present_min=CELL_LINE_XIST_MIN)
    return t


@dataclass
class SexEvidence:
    """Per-cell measurements: total UMIs, XIST UMIs, core chrY UMIs (:data:`CHRY_RATE`) and all chrY UMIs (:data:`CHRY`).
    ``y_genes``: cells x genes, the core chrY UMIs gene by gene; None when only their sum is known (no several-gene test)."""

    umis: np.ndarray
    xist: np.ndarray
    y: np.ndarray
    y_all: np.ndarray
    y_genes: Optional[np.ndarray] = None


@dataclass
class SexResult:
    label: np.ndarray  # per cell: 'female' | 'male' | 'ambiguous' | None (no call)
    score: np.ndarray  # confidence of the label (float32, NaN with no call)
    reason: np.ndarray  # per cell: why it has its label ('group', 'own_evidence', 'contrary_evidence', or a no-call reason)
    groups: Dict[str, dict] = field(
        default_factory=dict
    )  # per group: measurements, statuses, call, reason

    @property
    def p_male(self) -> np.ndarray:  # DUAL: the 0.2 attribute; NaN where there is no call
        return np.where(
            self.label == "male",
            self.score,
            np.where(self.label == "female", 1 - self.score, np.nan),
        ).astype(np.float32)


def _genes_index(gene_names: Sequence[str], wanted: Sequence[str]) -> np.ndarray:
    up = {w.upper() for w in wanted}
    return np.array([j for j, g in enumerate(gene_names) if str(g).upper() in up], np.int64)


def _colsum(X: sps.csr_matrix, idx: np.ndarray) -> np.ndarray:
    if not len(idx):
        return np.zeros(X.shape[0])
    return np.asarray(X[:, idx].sum(1)).ravel().astype(np.float64)


def measure(X, gene_names: Sequence[str], species: str = "human") -> SexEvidence:
    """Per-cell sex evidence from a cells x genes count matrix (raw UMIs, every gene, so that row sums are the cells' UMIs)."""
    if species not in CHRY:
        raise ValueError(f"no sex genes for species {species!r}")
    X = sps.csr_matrix(X)
    # one column per gene symbol: a symbol listed twice in the reference is one gene
    by_gene = [_colsum(X, _genes_index(gene_names, (g,))) for g in CHRY_RATE[species]]
    return SexEvidence(
        umis=np.asarray(X.sum(1)).ravel().astype(np.float64),
        xist=_colsum(X, _genes_index(gene_names, XIST[species])),
        y=np.sum(by_gene, axis=0),
        y_all=_colsum(X, _genes_index(gene_names, CHRY[species])),
        y_genes=np.stack(by_gene, 1),
    )


def sex_evidence(X, gene_names: Sequence[str], species: str = "human"):
    """(x, y) per cell: XIST UMIs and core chrY UMIs. DUAL: the 0.2 helper."""
    e = measure(X, gene_names, species)
    return e.xist, e.y


# ----------------------------------------------------------------------------------------------------------- Poisson helpers
def _pois_sf(k: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """P(Poisson(mu) >= k)."""
    from scipy.stats import poisson

    return poisson.sf(np.asarray(k) - 1, np.maximum(mu, 1e-12))


def _pois_llr(k: float, mu1: float, mu0: float) -> float:
    """log P(k | mu1) - log P(k | mu0)."""
    mu1, mu0 = max(mu1, 1e-12), max(mu0, 1e-12)
    return float(k * np.log(mu1 / mu0) - (mu1 - mu0))


def _score(llr: float) -> float:
    return float(min(SCORE_CAP, 1.0 / (1.0 + np.exp(-llr))))


# ----------------------------------------------------------------------------------------------------------- group decision
def y_status(y: float, umis: float, t: SexThresholds) -> str:
    """'present' | 'absent' | 'intermediate' | 'thin' for a group's chrY UMIs over its total UMIs."""
    e = umis / 1e4
    if e * t.y_male_min < t.min_expected_y:
        # too small to show a Y; a rate this far above the stray ceiling still counts as present
        return "present" if y >= t.min_expected_y and y / max(e, 1e-12) >= t.y_male_min else "thin"
    r = y / e
    if r >= t.y_male_min:
        return "present"
    if r <= t.y_stray_max:
        return "absent"
    return "intermediate"


def xist_status(x: float, umis: float, t: SexThresholds) -> str:
    """'present' | 'absent' | 'low' | 'thin'."""
    e = umis / 1e4
    r = x / max(e, 1e-12)
    if x >= t.min_xist_umis and r >= t.xist_present_min:
        return "present"
    if e * t.xist_present_min < t.min_xist_umis:
        return "thin"
    return "absent" if r <= t.xist_absent_max else "low"


def _cell_own(ev: SexEvidence, sel: np.ndarray, t: SexThresholds):
    """Cells whose own evidence is strong: male (a chrY count no stray rate explains, no XIST) and female (XIST, no chrY)."""
    u, x, y = ev.umis[sel], ev.xist[sel], ev.y[sel]
    p_stray = _pois_sf(y, u / 1e4 * t.y_stray_max)
    male = (y >= t.cell_y_min) & (p_stray < t.cell_p_stray) & (x == 0)
    female = (x >= t.cell_xist_min) & (y == 0)
    # what stray rates alone would produce in a one-sex group: at most cell_p_stray of the cells pass the male test (it is a
    # tail test at that level), and the female test passes where stray XIST reaches cell_xist_min
    e_male = t.cell_p_stray * len(u)
    e_female = float(_pois_sf(t.cell_xist_min, u / 1e4 * t.xist_absent_max).sum())
    return male, female, e_male, e_female


def decide_group(ev: SexEvidence, sel: np.ndarray, t: SexThresholds) -> dict:
    """Measurements, statuses, call and reason of one group of cells."""
    u, x, y = float(ev.umis[sel].sum()), float(ev.xist[sel].sum()), float(ev.y[sel].sum())
    e = u / 1e4
    male_c, female_c, e_male, e_female = _cell_own(ev, sel, t)
    nm, nf = int(male_c.sum()), int(female_c.sum())
    n_own = max(nm + nf, 1)
    mixed = (
        min(nm, nf) >= t.mixed_min_cells
        and min(nm, nf) / n_own >= t.mixed_min_frac
        and nm >= t.mixed_excess * max(e_male, 1.0)
        and nf >= t.mixed_excess * max(e_female, 1.0)
    )
    ys, xs = y_status(y, u, t), xist_status(x, u, t)
    n_y_genes = None
    if ev.y_genes is not None:
        n_y_genes = int((ev.y_genes[sel].sum(0) / max(e, 1e-12) > t.y_stray_max).sum())
        if ys == "present" and n_y_genes < Y_GENES_MIN:
            ys = "intermediate"  # one gene alone is not a chromosome
    g = dict(
        n_cells=int(sel.sum()),
        umis=int(u),
        xist_umis=int(x),
        chry_umis=int(y),
        chry_all_umis=int(ev.y_all[sel].sum()),
        y_rate=round(y / max(e, 1e-12), 4),
        xist_rate=round(x / max(e, 1e-12), 4),
        chry_genes_above_stray=n_y_genes,
        y_status=ys,
        xist_status=xs,
        cells_own_male=nm,
        cells_own_female=nf,
        mixed=bool(mixed),
    )
    call, reason = call_from_status(ys, xs, x, t, mixed=mixed)
    llr_m = _pois_llr(
        y, e * t.y_male_min, e * t.y_stray_max
    )  # >0: a Y explains the chrY UMIs better than stray reads
    score = None
    if call == "male":
        score = _score(llr_m)
    elif call == "female":
        score = _score(-llr_m) if reason == "xist_present_y_absent" else _score(np.log(max(x, 2.0)))
    g.update(call=call, reason=reason, score=None if score is None else round(score, 4))
    return g


def call_from_status(
    y_state: str, xist_state: str, xist_umis: float, t: SexThresholds, *, mixed: bool = False
):
    """``(call, reason)`` from the two statuses: the whole decision table, in one place, so that the labeller, the threshold
    fit and the C++ caller cannot drift apart."""
    if mixed:
        return None, "mixed"
    if y_state == "present":
        if xist_state == "present":
            return (
                None,
                "y_and_xist",
            )  # a Y and an inactive X at once: XXY, a tumour expressing XIST, two samples mixed
        return "male", "y_present"
    if y_state == "absent":
        if xist_state == "present":
            return "female", "xist_present_y_absent"
        # A female call needs XIST at the rate of an inactive X. Male samples that have lost the Y carry traces of XIST, so
        # a trace next to an absent Y is the mirror image of the version-2 failure and is left uncalled.
        return None, "no_y_no_xist"
    if y_state == "intermediate":
        return None, "y_intermediate"
    if xist_state == "present" and xist_umis >= t.min_xist_umis_thin:
        return (
            "female",
            "xist_present_y_untested",
        )  # too few UMIs to test for a Y, but plenty of XIST
    return None, "thin"


# ----------------------------------------------------------------------------------------------------------- per cell
def call_sex_from_evidence(
    ev: SexEvidence,
    *,
    species: str = "human",
    groups: Optional[Sequence[Optional[str]]] = None,
    thresholds: Optional[SexThresholds] = None,
    sample_type: Optional[str] = None,
) -> SexResult:
    """Per-cell sex from measured evidence. ``groups``: donor label per cell ('' or None for cells not assigned to a donor:
    they are called on their own evidence only); None = the whole sample is one group. ``sample_type``: see
    :func:`thresholds_for`."""
    t = thresholds or thresholds_for(species, sample_type)
    m = len(ev.umis)
    g = (
        np.array(["sample"] * m, dtype=object)
        if groups is None
        else np.array([s or "" for s in groups], dtype=object)
    )
    label = np.full(m, None, dtype=object)
    score = np.full(m, np.nan, np.float32)
    reason = np.full(m, "unassigned", dtype=object)
    out: Dict[str, dict] = {}
    u, x, y = ev.umis, ev.xist, ev.y
    for s in sorted({v for v in g if v}):
        sel = g == s
        d = decide_group(ev, sel, t)
        out[s] = d
        idx = np.flatnonzero(sel)
        if d["call"] is not None:
            label[idx] = d["call"]
            score[idx] = d["score"]
            reason[idx] = "group"
        else:
            reason[idx] = d["reason"]
        if d["mixed"]:
            male_c, female_c, _, _ = _cell_own(ev, sel, t)
            label[idx[male_c]], reason[idx[male_c]] = "male", "own_evidence"
            label[idx[female_c]], reason[idx[female_c]] = "female", "own_evidence"
            p = _pois_sf(y[idx[male_c]], u[idx[male_c]] / 1e4 * t.y_stray_max)
            score[idx[male_c]] = np.clip(1 - p, 0, SCORE_CAP)
            score[idx[female_c]] = np.clip(
                1 - _pois_sf(x[idx[female_c]], u[idx[female_c]] / 1e4 * t.xist_absent_max),
                0,
                SCORE_CAP,
            )
    # cells outside any donor: own evidence only
    un = np.flatnonzero(g == "")
    if len(un):
        male_c, female_c, _, _ = _cell_own(ev, g == "", t)
        label[un[male_c]], reason[un[male_c]] = "male", "own_evidence"
        label[un[female_c]], reason[un[female_c]] = "female", "own_evidence"
        score[un[male_c | female_c]] = 0.9
    # contrary evidence: a cell whose own counts contradict its label, or that carries both
    p_stray = _pois_sf(y, u / 1e4 * t.y_stray_max)
    y_strong = (y >= max(t.cell_y_min, 3)) & (p_stray < t.cell_p_stray)
    x_strong = x >= t.cell_xist_min
    contrary = ((label == "male") & x_strong) | ((label == "female") & y_strong)
    both = (x >= 2) & (y >= 2) & (np.minimum(x, y) >= 0.25 * np.maximum(x, y))
    amb = (contrary | (both & (label != None))) & (label != None)  # noqa: E711
    label[amb] = "ambiguous"
    score[amb] = 0.5
    reason[amb] = "contrary_evidence"
    return SexResult(label=label, score=score, reason=reason, groups=out)


def call_sex(
    X,
    gene_names: Sequence[str],
    *,
    species: str = "human",
    groups: Optional[Sequence[Optional[str]]] = None,
    thresholds: Optional[SexThresholds] = None,
    sample_type: Optional[str] = None,
) -> SexResult:
    """Per-cell sex of a cells x genes count matrix. ``groups``: donor label per cell ('' or None for cells not assigned to a
    donor); None = the whole sample is one group. ``sample_type``: see :func:`thresholds_for`."""
    if species not in CHRY:
        raise ValueError(f"no sex genes for species {species!r}")
    return call_sex_from_evidence(
        measure(X, gene_names, species),
        species=species,
        groups=groups,
        thresholds=thresholds,
        sample_type=sample_type,
    )
