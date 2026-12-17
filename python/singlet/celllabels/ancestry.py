# SPDX-License-Identifier: MIT
"""Genetic ancestry per donor from the allele depths the pipeline keeps in restricted storage.

Input per donor: reference/alternate read depths over the pipeline's SNP panel (1000 Genomes phase 3 biallelic SNPs with
AF >= 0.05), aggregated over the donor's cells. These are germline data: they are read from the restricted sidecar
(``donor/donor<k>_coverage.tsv``, or ``donor/snp_ad.1pz`` + ``donor/snp_dp.1pz`` with ``donor/donor_assignments.tsv``) on the
compute node and never written anywhere. The only things that leave this module are a super-population label, its HANCESTRO
id and a proportion per donor.

Model (supervised admixture with fixed allele frequencies, as in ADMIXTURE's projection mode): each donor has ancestry
proportions ``q`` over the five 1000 Genomes super-populations; at site ``s`` the donor's alternate-allele frequency is
``f_s = q . F_s`` (``F`` = per-super-population allele frequencies), genotypes follow Hardy-Weinberg at ``f_s``, and reads
follow a binomial with allele fraction ``eps``, 1/2 or ``1 - eps`` for the three genotypes. RNA depth is very uneven and
allelic expression is not always balanced, so each site's depth is capped at ``DP_CAP`` reads (ad scaled down with it) before
the likelihood is formed: one deeply covered site cannot outvote many shallow ones. ``q`` maximises the likelihood on the
simplex (L-BFGS on softmax logits, analytic gradient).

Abstention (``status`` ``no_call`` with a ``reason``; ancestry rev 2): too few sites (``shallow``); a defective depth table
(``alt read fraction``); more than one person (``pooled``: many allele fractions between 0, 1/2 and 1 *and* more sites showing
both alleles than one person has); an altered genome (``altered genome``: loss of heterozygosity leaves far fewer sites showing
both alleles than one person of the fitted ancestry would, or allelic imbalance without the excess of heterozygous sites of a
pool); an estimate that does not survive resampling the sites (``unstable``: bootstrap agreement under :data:`STABILITY_MIN`);
proportions that are neither placeable by the label rule nor a mixture of ancestries (``uncertain``), or that besides
that no reference individual resembles (``outside reference``). A stable mixture is still reported as ``admixed``. The caller adds ``mixed-sex sample`` when the sex labeller finds cells of both sexes in a
sample without demultiplexing. Rev 1 reported the last two as 'admixed' and did not use the bootstrap at all.

The call is the label rule's super-population when its probability is at least ``tau`` (``data/ancestry_label_model.json``: a
multinomial logistic regression on ``q`` trained on leave-out 1000 Genomes reference individuals, so that Puerto Rican, Colombian
and African-American donors get the group 1000 Genomes gives them); otherwise the donor is reported as admixed (HANCESTRO:0306).
With ``use_label_model=False`` (or without the file) the call is the largest proportion when it is at least ``Q_MIN``. ``AMR`` in 1000 Genomes is itself admixed (European, African and Indigenous American),
so Latin American donors are expected to land on AMR or to be reported as admixed. Labels map to HANCESTRO 2025-10-14 genetic
ancestry categories (children of HANCESTRO:0004 'ancestry category'), not to the self-identified geography-based terms.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

POPS = ("AFR", "AMR", "EAS", "EUR", "SAS")
HANCESTRO = {
    "AFR": ("HANCESTRO:0010", "African ancestry"),
    "AMR": ("HANCESTRO:0014", "Latin or Admixed American ancestry"),
    "EAS": ("HANCESTRO:0009", "East Asian ancestry"),
    "EUR": ("HANCESTRO:0005", "European ancestry"),
    "SAS": ("HANCESTRO:0006", "South Asian ancestry"),
    "admixed": ("HANCESTRO:0306", "admixed ancestry"),
}
HANCESTRO_VERSION = "releases/2025-10-14"
MODEL_REV = 2
STABILITY_MIN = 0.8  # bootstrap agreement needed for a call
ADMIX_OTHER_MIN = 0.2  # 'admixed' needs this much of the estimate outside the largest ancestry
HET_DP = 20  # depth at which a heterozygous site shows both alleles almost surely
HET_RATIO_MIN = 0.5  # observed / expected heterozygous sites below this: loss of heterozygosity (altered genome)
HET_RATIO_POOL = 1.15  # above this, together with many mid allele fractions: a pool
DP_CAP = 8
EPS = 0.02
Q_MIN = 0.8
MIN_SITES = 300  # sites with any depth needed before a call is made
MID_AF_DP = 20  # depth at which a site's allele fraction is informative about pooling
MAX_MID_AF = 0.15  # single donors measured 0.04-0.08; above it the donor is treated as a pool
SCREEN_SITES = 20_000  # multi-start screening on at most this many sites
BOOT_SITES = 20_000  # bootstrap replicates of at most this many sites
ALT_READ_RANGE = (
    0.10,
    0.60,
)  # plausible alternate-read fraction over the panel for one person (observed 0.23-0.31)
MIN_MATCH_FRAC = (
    0.5  # a donor whose sites mostly miss the table is on another build or species: no call
)
F_CLIP = 1e-3


@dataclass
class AncestryCall:
    """One donor's result. ``group`` is a key of :data:`HANCESTRO` or None (not enough data)."""

    group: Optional[str]
    prob: Optional[
        float
    ]  # proportion of the called super-population (for 'admixed': the largest proportion)
    q: Dict[str, float]
    n_sites: int
    stability: Optional[float] = None  # fraction of site bootstraps that give the same group
    mid_af: Optional[float] = (
        None  # fraction of deep sites with an allele fraction far from 0, 1/2 and 1 (see infer_ancestry)
    )
    reason: Optional[str] = None  # why there is no call
    het_ratio: Optional[float] = (
        None  # observed / expected share of deep sites showing both alleles
    )

    @property
    def status(self) -> str:
        """'called' (one super-population), 'admixed' (a stable mixture), or 'no_call'."""
        if self.group is None:
            return "no_call"
        return "admixed" if self.group == "admixed" else "called"

    @property
    def hancestro(self) -> Optional[str]:
        return HANCESTRO[self.group][0] if self.group else None

    @property
    def label(self) -> Optional[str]:
        return HANCESTRO[self.group][1] if self.group else None


def het_fraction(ad: np.ndarray, dp: np.ndarray, min_dp: int = 10) -> float:
    """Alternate-read fraction expected at a heterozygous site for this donor. RNA reads carry reference-mapping bias (the
    alternate allele is under-counted by a few points), so it is estimated as the median alternate fraction over deep sites
    that show both alleles, clipped to [0.35, 0.5]; 0.5 when there are fewer than 200 such sites."""
    m = (dp >= min_dp) & (ad > 0) & (ad < dp)
    if m.sum() < 200:
        return 0.5
    return float(np.clip(np.median(ad[m] / dp[m]), 0.35, 0.5))


def _site_terms(ad: np.ndarray, dp: np.ndarray, h: float = 0.5):
    """Read likelihoods of genotypes 0/1/2 per site, with depth capped at DP_CAP (scaled to the max, then rescaled to sum 1).
    ``h``: alternate-read fraction at a heterozygous site."""
    dp = dp.astype(np.float64)
    ad = np.minimum(ad.astype(np.float64), dp)
    scale = np.minimum(1.0, DP_CAP / np.maximum(dp, 1))
    a, r = ad * scale, (dp - ad) * scale
    ll = np.stack(
        [
            a * np.log(EPS) + r * np.log1p(-EPS),
            a * np.log(h) + r * np.log1p(-h),
            a * np.log1p(-EPS) + r * np.log(EPS),
        ],
        1,
    )
    ll -= ll.max(1, keepdims=True)
    return np.exp(ll)


def _negll(theta: np.ndarray, F: np.ndarray, L: np.ndarray):
    e = np.exp(theta - theta.max())
    q = e / e.sum()
    f = np.clip(F @ q, F_CLIP, 1 - F_CLIP)
    p0, p1, p2 = (1 - f) ** 2, 2 * f * (1 - f), f**2
    site = L[:, 0] * p0 + L[:, 1] * p1 + L[:, 2] * p2
    dsite_df = L[:, 0] * (-2 * (1 - f)) + L[:, 1] * (2 - 4 * f) + L[:, 2] * (2 * f)
    g_q = -(F * (dsite_df / site)[:, None]).sum(0)  # d(-ll)/dq
    g_theta = q * (g_q - q @ g_q)  # softmax Jacobian
    return -np.log(site).sum(), g_theta


def fit_q(
    F: np.ndarray, L: np.ndarray, start: Optional[np.ndarray] = None, seed: int = 0
) -> np.ndarray:
    """Maximum-likelihood ``q``. Without ``start`` (a proportion vector) six starts (uniform and near each vertex) are
    screened; above ``SCREEN_SITES`` sites the screening runs on a random subsample and only the best start is refined on
    every site (the validation found the same optimum at a fraction of the cost)."""
    from scipy.optimize import minimize

    def run(x0, Fs, Ls):
        return minimize(
            _negll, x0, args=(Fs, Ls), jac=True, method="L-BFGS-B", options=dict(maxiter=200)
        )

    if start is not None:
        x0 = np.log(np.clip(start, 1e-6, 1))
    else:
        K = F.shape[1]
        starts = [np.zeros(K)] + [np.eye(K)[k] * 2.0 for k in range(K)]
        if len(F) > SCREEN_SITES:
            i = np.random.default_rng(seed).choice(len(F), SCREEN_SITES, replace=False)
            Fs, Ls = F[i], L[i]
        else:
            Fs, Ls = F, L
        x0 = min((run(s0, Fs, Ls) for s0 in starts), key=lambda r: r.fun).x
        if len(F) <= SCREEN_SITES:
            e = np.exp(x0 - x0.max())
            return e / e.sum()
    r = run(x0, F, L)
    e = np.exp(r.x - r.x.max())
    return e / e.sum()


def mid_allele_fraction(ad: np.ndarray, dp: np.ndarray, min_dp: int = MID_AF_DP) -> Optional[float]:
    """Among sites with at least ``min_dp`` reads, the fraction whose alternate-allele fraction lies in (0.15, 0.35) or
    (0.65, 0.85). One person's genotypes put allele fractions near 0, 1/2 or 1 (allele-specific expression spreads them
    somewhat); cells pooled from several people put many in between. None when fewer than 100 deep sites."""
    deep = dp >= min_dp
    if deep.sum() < 100:
        return None
    f = ad[deep] / dp[deep]
    return float((((f > 0.15) & (f < 0.35)) | ((f > 0.65) & (f < 0.85))).mean())


_MODEL_PATH = Path(__file__).with_name("data") / "ancestry_label_model.json"
_MODEL_CACHE: Dict[str, Optional[dict]] = {}


def label_model() -> Optional[dict]:
    """The shipped label rule (``data/ancestry_label_model.json``), or None when the file is absent. It maps the proportions ``q``
    to the 1000 Genomes super-population by multinomial logistic regression trained on leave-out reference individuals, so that
    groups the five-vertex model sees only as mixtures (Puerto Rican, Colombian, African-American) get the label 1000 Genomes gives
    them; the rule still abstains ('admixed') below probability ``tau``."""
    if "m" not in _MODEL_CACHE:
        try:
            m = json.loads(_MODEL_PATH.read_text(encoding="utf-8"))
            m["_coef"] = np.asarray(m["coef"], np.float64)
            m["_icpt"] = np.asarray(m["intercept"], np.float64)
        except (OSError, ValueError, KeyError):
            m = None
        _MODEL_CACHE["m"] = m
    return _MODEL_CACHE["m"]


def _label_features(q: np.ndarray, clip: float) -> np.ndarray:
    q = np.clip(np.asarray(q, np.float64), clip, 1.0)
    # POPS order: AFR, AMR, EAS, EUR, SAS; log-ratios of the others to EUR
    return np.concatenate([q, np.sqrt(q), np.log(q[[0, 1, 2, 4]] / q[3])])


def _nn_l1(q: np.ndarray, model: dict) -> float:
    """L1 distance from ``q`` to the nearest reference individual's proportions (the shipped ``ref_q``)."""
    if "_ref" not in model:
        model["_ref"] = np.asarray(model["ref_q"], np.float64)
    return float(np.abs(model["_ref"] - np.asarray(q, np.float64)).sum(1).min())


def label_probabilities(q: np.ndarray, model: Optional[dict] = None) -> Optional[np.ndarray]:
    """Probability of each super-population (POPS order) under the label rule; None without a model."""
    m = model or label_model()
    if m is None:
        return None
    z = m["_coef"] @ _label_features(q, m["q_clip"]) + m["_icpt"]
    e = np.exp(z - z.max())
    return e / e.sum()


def _is_mixture(q: np.ndarray) -> bool:
    """Whether ``q`` is a mixture of ancestries rather than one with a trace of others."""
    return float(1.0 - np.max(np.asarray(q))) >= ADMIX_OTHER_MIN


def _group(q: np.ndarray, q_min: float, model: Optional[dict] = None) -> str:
    """A super-population, 'admixed' (a mixture of at least two), or a no-call reason prefixed with '-'."""
    if model is not None:
        far = _nn_l1(q, model) > model["ood_l1"]
        p = label_probabilities(q, model)
        k = int(np.argmax(p))
        if p[k] < model["tau"] or far:
            # a mixture of two or more ancestries is reported as admixed even when no single reference individual matches it;
            # proportions that are neither placeable nor a mixture say the fit itself is not of one person's genome
            if _is_mixture(q):
                return "admixed"
            return "-outside reference" if far else "-uncertain"
        return model["classes"][k]
    k = int(np.argmax(q))
    if q[k] >= q_min:
        return POPS[k]
    return "admixed" if _is_mixture(q) else "-uncertain"


def het_ratio(
    ad: np.ndarray, dp: np.ndarray, f: np.ndarray, min_dp: int = HET_DP
) -> Optional[float]:
    """Among sites with at least ``min_dp`` reads: the share showing both alleles (alternate fraction in (0.1, 0.9)) over the
    share one person with alternate-allele frequencies ``f`` would have (2 f (1 - f) under Hardy-Weinberg). About 1 for one
    person (a little under, with allele-specific expression), well under 1 after loss of heterozygosity, over 1 for a pool.
    None when fewer than 200 deep sites."""
    deep = dp >= min_dp
    if deep.sum() < 200:
        return None
    a = ad[deep] / dp[deep]
    obs = float(((a > 0.1) & (a < 0.9)).mean())
    exp = float((2 * f[deep] * (1 - f[deep])).mean())
    return obs / max(exp, 1e-9)


def infer_ancestry(
    ad: np.ndarray,
    dp: np.ndarray,
    freqs: np.ndarray,
    *,
    q_min: float = Q_MIN,
    min_sites: int = MIN_SITES,
    n_boot: int = 20,
    seed: int = 0,
    use_label_model: bool = True,
) -> AncestryCall:
    """Ancestry of one donor. ``ad``/``dp``: alternate and total depth per site; ``freqs``: sites x 5 alternate-allele
    frequencies in :data:`POPS` order, for the same sites and the same alternate allele."""
    ad = np.asarray(ad)
    dp = np.asarray(dp)
    F = np.asarray(freqs, np.float64)
    ok = (dp > 0) & np.isfinite(F).all(1)
    n_sites = int(ok.sum())
    if n_sites < min_sites:
        return AncestryCall(None, None, {}, n_sites, reason="shallow (%d sites)" % n_sites)
    alt = float(ad[ok].sum() / max(dp[ok].sum(), 1))
    if not ALT_READ_RANGE[0] <= alt <= ALT_READ_RANGE[1]:
        # a real person's reads over the panel are ~30% alternate; far outside that the depth table is defective
        # (a study with ad = 0 everywhere was found in validation): no call rather than a wrong one
        return AncestryCall(None, None, {}, n_sites, None, None, "alt read fraction %.3f" % alt)
    mid = mid_allele_fraction(ad[ok], dp[ok])
    L = _site_terms(ad[ok], dp[ok], het_fraction(ad[ok], dp[ok]))
    F = F[ok]
    q = fit_q(F, L)
    qd = {p: float(v) for p, v in zip(POPS, q)}
    hr = het_ratio(ad[ok], dp[ok], np.clip(F @ q, F_CLIP, 1 - F_CLIP))

    def no(reason, stab=None):
        return AncestryCall(None, None, qd, n_sites, stab, mid, reason, hr)

    if mid is not None and mid > MAX_MID_AF:
        if hr is None or hr >= HET_RATIO_POOL:
            return no("pooled (mid allele fraction %.3f)" % mid)
        return no(
            "altered genome (mid allele fraction %.3f, heterozygosity ratio %.2f)" % (mid, hr)
        )
    if hr is not None and hr < HET_RATIO_MIN:
        return no("altered genome (heterozygosity ratio %.2f)" % hr)
    model = label_model() if use_label_model else None
    grp = _group(q, q_min, model)
    if grp.startswith("-"):
        return no(grp[1:])
    stab = None
    if n_boot:
        rng = np.random.default_rng(seed)
        same = 0
        m = min(n_sites, BOOT_SITES)  # stability saturates long before this many sites
        for _ in range(n_boot):
            i = rng.integers(0, n_sites, m)
            same += _group(fit_q(F[i], L[i], start=q), q_min, model) == grp
        stab = same / n_boot
        if stab < STABILITY_MIN:
            return no("unstable (bootstrap agreement %.2f)" % stab, stab)
    return AncestryCall(grp, float(q.max()), qd, n_sites, stab, mid, None, hr)


class AFIndex:
    """The allele-frequency table indexed by (chrom, pos) for fast joins: built once per process, reused for every donor."""

    def __init__(self, af_table):
        chrom = af_table["chrom"].astype(str).str.replace("^chr", "", regex=True).to_numpy()
        self.key = _site_key(chrom, af_table["pos"].to_numpy(np.int64))
        order = np.argsort(self.key, kind="stable")
        self.key = self.key[order]
        self.ref = af_table["ref"].to_numpy().astype("U1")[order]
        self.alt = af_table["alt"].to_numpy().astype("U1")[order]
        self.F = af_table[list(POPS)].to_numpy(np.float32)[order]

    def align(self, sites):
        """(ad, dp, freqs) of ``sites`` (chrom, pos, ref, alt, ad, dp) joined on position with matching alleles; swapped
        ref/alt pairs are flipped (ad := dp - ad)."""
        chrom = sites["chrom"].astype(str).str.replace("^chr", "", regex=True).to_numpy()
        k = _site_key(chrom, sites["pos"].to_numpy(np.int64))
        i = np.clip(np.searchsorted(self.key, k), 0, len(self.key) - 1)
        hit = self.key[i] == k
        ref = sites["ref"].to_numpy().astype("U1")
        alt = sites["alt"].to_numpy().astype("U1")
        same = hit & (self.ref[i] == ref) & (self.alt[i] == alt)
        swap = hit & (self.ref[i] == alt) & (self.alt[i] == ref)
        use = same | swap
        ad = sites["ad"].to_numpy(np.int64)
        dp = sites["dp"].to_numpy(np.int64)
        ad = np.where(swap, dp - ad, ad)
        return ad[use], dp[use], self.F[i[use]].astype(np.float64)


_CHROM_CODE = {**{str(i): i for i in range(1, 23)}, "X": 23, "Y": 24, "MT": 25, "M": 25}


def _site_key(chrom: np.ndarray, pos: np.ndarray) -> np.ndarray:
    code = np.array([_CHROM_CODE.get(c, 0) for c in chrom], np.int64)
    return code * 1_000_000_000 + pos


def align_sites(sites, af_table):
    """Join a donor's sites to the allele-frequency table on (chrom, pos, ref, alt); a swapped ref/alt pair is flipped.

    ``sites``: DataFrame with chrom, pos, ref, alt, ad, dp. ``af_table``: DataFrame with chrom, pos, ref, alt and one column per
    entry of :data:`POPS`. Returns (ad, dp, freqs) for the joined sites."""
    import pandas as pd

    s = sites.copy()
    s["chrom"] = s["chrom"].astype(str).str.replace("^chr", "", regex=True)
    a = af_table.copy()
    a["chrom"] = a["chrom"].astype(str).str.replace("^chr", "", regex=True)
    keys = ["chrom", "pos", "ref", "alt"]
    m = s.merge(a, on=keys, how="inner")
    sw = s.rename(columns={"ref": "alt", "alt": "ref"}).merge(a, on=keys, how="inner")
    if len(sw):
        sw["ad"] = sw["dp"] - sw["ad"]
    j = pd.concat([m, sw], ignore_index=True)
    return j["ad"].to_numpy(), j["dp"].to_numpy(), j[list(POPS)].to_numpy(np.float64)
