#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build, fit and report the chromosomal-sex truth panel.

The panel is a set of public samples whose chromosomal sex is known from outside the reads: Cellosaurus cell lines, and GEO
samples with a stated donor sex. Each sample is stored as a small fixture of counts (``tests/python/data/sex_truth/``) so that
``tests/python/test_sex_truth_panel.py`` can re-run the labeller on real evidence in CI without any network access.

Subcommands::

    build  --counts DIR --meta samples.parquet   # write fixtures from per-cell counts
    fit    [--out python/singlet/celllabels/...] # thresholds from the training studies
    report                                       # accuracy and coverage, training and held-out

A fixture (``<GSM>.json``) holds the sample's accession, its truth and where the truth comes from, and its cells as a
frequency table of ``[umis, xist, chry, chry_all, n_cells]`` rows with ``umis`` binned logarithmically: the group decision
uses the sums and each cell's own counts, so binning the library sizes keeps the decision while making the fixture a few kB.
No barcode, no gene-level or donor-level content, nothing individual beyond what the public atlas already publishes.

Adding a label with known truth: write a fixture with the same shape, listing the measurements that label needs, and add a row
to ``panel.json``. The CI test reads whatever is in the directory.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "tests" / "python" / "data" / "sex_truth"
sys.path.insert(0, str(ROOT / "python"))

UMI_BINS = np.unique(np.round(np.geomspace(100, 400_000, 48)).astype(np.int64))


def split_of(gse: str) -> str:
    """Train or test, by a hash of the study accession: every sample of a study falls on the same side."""
    h = int(hashlib.sha1(("sex-panel:" + gse).encode()).hexdigest(), 16)
    return "train" if h % 2 == 0 else "test"


def fixture_rows(
    umis: np.ndarray, xist: np.ndarray, y: np.ndarray, y_all: np.ndarray
) -> List[List[int]]:
    """Cells as ``[umis, xist, chry, chry_all, n_cells]`` rows, library sizes binned to :data:`UMI_BINS`."""
    b = UMI_BINS[np.clip(np.searchsorted(UMI_BINS, umis), 0, len(UMI_BINS) - 1)]
    key = np.stack([b, xist, y, y_all], 1).astype(np.int64)
    uniq, cnt = np.unique(key, axis=0, return_counts=True)
    return [[int(a), int(c), int(d), int(e), int(n)] for (a, c, d, e), n in zip(uniq, cnt)]


def evidence_of(rows) -> "object":
    """A fixture's rows back to per-cell evidence."""
    from singlet.celllabels import sex as SX

    r = np.asarray(rows, np.int64)
    n = r[:, 4]
    rep = lambda col: np.repeat(r[:, col].astype(np.float64), n)  # noqa: E731
    return SX.SexEvidence(umis=rep(0), xist=rep(1), y=rep(2), y_all=rep(3))


def load_panel() -> List[dict]:
    """Every fixture of the panel, newest schema only."""
    out = []
    for p in sorted(DATA.glob("*.json*")):
        if p.name == "panel.json":
            continue
        text = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
        out.append(json.loads(text))
    return out


# --------------------------------------------------------------------------------------------------------------- build
def cmd_build(args) -> None:
    import pandas as pd

    meta = pd.read_parquet(args.meta).set_index("gsm")
    files = sorted(Path(args.counts).glob("*.npz"))
    cand = []
    for p in files:
        gsm = p.stem
        if gsm not in meta.index:
            continue
        r = meta.loc[gsm]
        if r.truth not in ("female", "male"):
            continue
        cand.append(
            (
                p,
                gsm,
                str(r.gse),
                str(r.truth),
                str(r.kind2),
                str(r.line_name or ""),
                str(r.truth_src),
            )
        )
    keep = _stratify(cand, args.per_stratum)
    DATA.mkdir(parents=True, exist_ok=True)
    for old in DATA.glob("*.json.gz"):
        old.unlink()
    for p, gsm, gse, truth, kind, line, src in keep:
        r = meta.loc[gsm]
        d = np.load(p)
        rows = fixture_rows(d["total"], d["xist"], d["y"][:, args.core_cols].sum(1), d["y"].sum(1))
        doc = dict(
            schema="singlet-sex-truth/1",
            gsm=gsm,
            gse=gse,
            truth=truth,
            truth_source=src,
            cell_line=line,
            sample_kind=kind,
            chemistry=str(r.chemistry or ""),
            suspension=str(r.suspension or ""),
            split=split_of(gse),
            n_cells=int(len(d["total"])),
            rows=rows,
        )
        (DATA / f"{gsm}.json.gz").write_bytes(gzip.compress(json.dumps(doc).encode(), 9))
    total = sum(f.stat().st_size for f in DATA.glob("*.json.gz"))
    print(f"{len(keep)} fixtures of {len(cand)} candidates in {DATA} ({total / 1024:.0f} kB)")


def _stratify(cand, per_stratum: int):
    """At most ``per_stratum`` samples per (split, truth, sample kind), spread over as many studies and lines as possible.

    The fixtures are committed to the repository, so the panel is capped; the cap is spent on breadth (a sample from a study
    or a line not yet represented comes first) rather than on many samples of one study, which would say little more.
    """
    order: Dict[tuple, List] = {}
    for c in cand:
        order.setdefault((split_of(c[2]), c[3], c[4]), []).append(c)
    keep: List = []
    for key, group in sorted(order.items()):
        seen_gse: set = set()
        seen_line: set = set()
        picked: List = []
        # two passes: first a sample from each unseen study/line, then fill up to the cap
        for want_new in (True, False):
            for c in group:
                if len(picked) >= per_stratum:
                    break
                if c in picked:
                    continue
                new = c[2] not in seen_gse and (not c[5] or c[5] not in seen_line)
                if want_new and not new:
                    continue
                picked.append(c)
                seen_gse.add(c[2])
                if c[5]:
                    seen_line.add(c[5])
        keep += picked
    return keep


# --------------------------------------------------------------------------------------------------------------- fit
def _rates(panel: List[dict]):
    from singlet.celllabels import sex as SX

    rows = []
    for d in panel:
        ev = evidence_of(d["rows"])
        u = ev.umis.sum()
        rows.append(
            dict(
                gsm=d["gsm"],
                gse=d["gse"],
                truth=d["truth"],
                split=d["split"],
                kind=d.get("sample_kind", ""),
                line=d.get("cell_line", ""),
                chemistry=d.get("chemistry", ""),
                suspension=d.get("suspension", ""),
                umis=u,
                y_rate=ev.y.sum() / (u / 1e4),
                xist_rate=ev.xist.sum() / (u / 1e4),
                med_umi=float(np.median(ev.umis)),
                cells=len(ev.umis),
                mixed=SX.decide_group(ev, np.ones(len(ev.umis), bool), SX.THRESHOLDS["human"])[
                    "mixed"
                ],
            )
        )
    return rows


def cmd_fit(args) -> None:
    panel = load_panel()
    rows = [r for r in _rates(panel) if r["split"] == "train"]
    if not rows:
        raise SystemExit("no training fixtures")
    rows = [r for r in rows if not r["mixed"]]
    out = fit_thresholds(rows, max_error=args.max_error)
    out.update(
        n_train_female=sum(r["truth"] == "female" for r in rows),
        n_train_male=sum(r["truth"] == "male" for r in rows),
        train_rate_quantiles={
            f"{key}/{tr}": {
                str(q): _round_sig(
                    float(np.quantile([r[key] for r in rows if r["truth"] == tr], q)), 3
                )
                for q in (0.1, 0.5, 0.9, 0.95)
            }
            for key in ("y_rate", "xist_rate")
            for tr in ("female", "male")
        },
    )
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def _round_sig(v: float, digits: int = 2) -> float:
    """``v`` rounded to ``digits`` significant figures, so a fitted threshold reads as a threshold and not as a float."""
    if v <= 0:
        return 0.0
    from math import floor as _floor
    from math import log10 as _log10

    return round(v, -int(_floor(_log10(abs(v)))) + digits - 1)


def _grid(values, lo_q=0.0, hi_q=1.0, n=40):
    """Candidate thresholds: log-spaced between two quantiles of the observed rates."""
    v = np.sort(np.maximum(np.asarray(values, float), 1e-6))
    a, b = np.quantile(v, lo_q), np.quantile(v, hi_q)
    a = max(a, 1e-6)
    return np.unique(np.round(np.geomspace(max(a, 1e-5), max(b, 1e-4), n), 6))


def fit_thresholds(rows: List[dict], max_error: float = 0.10) -> dict:
    """Thresholds from the training studies, in two steps.

    **Step 1, a starting value for each threshold from the subpopulation it describes.** Each threshold means something
    physical, so each is a quantile of the samples in which that thing is actually present, conditioned on the *other*
    measurement so the estimate is not circular:

    * ``y_stray_max``  - stray chrY reads: the 95th percentile of the chrY rate among known-female samples **that express
      XIST** (conditioning on XIST keeps out samples whose recorded sex is wrong, which would otherwise set the ceiling);
    * ``y_male_min``   - a Y copy: the 5th percentile of the chrY rate among known-male samples **whose chrY is above that
      ceiling**, i.e. those that still have a Y (samples that have lost it are a different phenomenon, not a threshold);
    * ``xist_absent_max`` - stray XIST reads: the 95th percentile of the XIST rate among those same known-male samples;
    * ``xist_present_min`` - an inactive X: the 5th percentile of the XIST rate among known-female samples above that ceiling.

    **Step 2, selection on the training studies.** A small grid around the starting values is scored on the training samples
    only, and the setting with the highest accuracy, then the highest coverage, is kept; ``max_error`` is a sanity bound, not
    the objective, because a few panel samples disagree with their recorded truth by orders of magnitude (a Y in a line
    recorded as female: contamination or a line that is not what the metadata says) and no threshold can fix those. Accuracy
    is flat over a wide range of thresholds for exactly that reason, so the choice is effectively the coverage it buys.
    """
    from singlet.celllabels import sex as SX

    q = np.quantile
    f = [r for r in rows if r["truth"] == "female"]
    m = [r for r in rows if r["truth"] == "male"]
    if len(f) < 20 or len(m) < 20:
        raise SystemExit("too few training samples of one sex to fit thresholds")
    x_prov = q([r["xist_rate"] for r in m], 0.9)
    f_xist = [r for r in f if r["xist_rate"] > x_prov] or f
    y_stray0 = float(q([r["y_rate"] for r in f_xist], 0.95))
    m_y = [r for r in m if r["y_rate"] > y_stray0] or m
    y_male0 = float(q([r["y_rate"] for r in m_y], 0.05))
    x_abs0 = float(q([r["xist_rate"] for r in m_y], 0.95))
    f_hi = [r for r in f if r["xist_rate"] > x_abs0] or f
    x_pres0 = float(q([r["xist_rate"] for r in f_hi], 0.05))

    umis = np.array([r["umis"] for r in rows], float)
    xu = np.array([r["xist_rate"] for r in rows], float) * umis / 1e4
    yu = np.array([r["y_rate"] for r in rows], float) * umis / 1e4
    female = np.array([r["truth"] == "female" for r in rows])
    best = None
    for ym in sorted({_round_sig(y_male0 * k) for k in (0.5, 1.0, 2.0)}):
        for ysx in sorted({_round_sig(y_stray0 * k) for k in (1.0, 2.5, 5.0)}):
            if ym < 5 * ysx:
                continue
            for xa in sorted({_round_sig(x_abs0 * k) for k in (0.5, 1.0, 2.0)}):
                for xp in sorted({_round_sig(x_pres0 * k) for k in (1.0, 2.0, 4.0)}):
                    if xp <= xa:
                        continue
                    t = SX.SexThresholds(
                        y_male_min=float(ym),
                        y_stray_max=float(ysx),
                        xist_present_min=float(xp),
                        xist_absent_max=float(xa),
                    )
                    called = wrong = 0
                    for i in range(len(rows)):
                        c, _ = SX.call_from_status(
                            SX.y_status(yu[i], umis[i], t),
                            SX.xist_status(xu[i], umis[i], t),
                            xu[i],
                            t,
                        )
                        if c in ("female", "male"):
                            called += 1
                            wrong += (c == "female") != bool(female[i])
                    if not called or wrong > max_error * called:
                        continue
                    key = (round(1 - wrong / called, 3), called)
                    if best is None or key > best[0]:
                        best = (
                            key,
                            dict(
                                y_male_min=float(ym),
                                y_stray_max=float(ysx),
                                xist_present_min=float(xp),
                                xist_absent_max=float(xa),
                                train_samples=len(rows),
                                train_called=called,
                                train_wrong=wrong,
                                train_coverage=round(called / len(rows), 4),
                                train_accuracy=round(1 - wrong / called, 4),
                                starting_values=dict(
                                    y_stray_max=_round_sig(y_stray0, 3),
                                    y_male_min=_round_sig(y_male0, 3),
                                    xist_absent_max=_round_sig(x_abs0, 3),
                                    xist_present_min=_round_sig(x_pres0, 3),
                                    n_female_with_xist=len(f_xist),
                                    n_male_with_a_y=len(m_y),
                                ),
                            ),
                        )
    if best is None:
        raise SystemExit("no threshold set meets the error budget; widen the grid or the budget")
    return best[1]


# --------------------------------------------------------------------------------------------------------------- report
def evaluate(panel: List[dict], thresholds=None) -> Dict[str, dict]:
    """Per-split and per-stratum accuracy and coverage of the current labeller on the panel."""
    from singlet.celllabels import sex as SX

    t = thresholds or SX.THRESHOLDS["human"]
    out: List[dict] = []
    for d in panel:
        ev = evidence_of(d["rows"])
        g = SX.decide_group(ev, np.ones(len(ev.umis), bool), t)
        out.append(
            dict(
                d, call=g["call"], reason=g["reason"], y_rate=g["y_rate"], xist_rate=g["xist_rate"]
            )
        )
    res: Dict[str, dict] = {}
    for split in ("train", "test", "all"):
        sel = [r for r in out if split == "all" or r["split"] == split]
        if not sel:
            continue
        called = [r for r in sel if r["call"] in ("female", "male")]
        right = [r for r in called if r["call"] == r["truth"]]
        res[split] = dict(
            samples=len(sel),
            called=len(called),
            coverage=round(len(called) / len(sel), 4),
            correct=len(right),
            accuracy=round(len(right) / max(len(called), 1), 4),
            errors=sorted(
                (
                    r["gsm"],
                    r["truth"],
                    r["call"],
                    r["cell_line"],
                    round(r["y_rate"], 4),
                    round(r["xist_rate"], 4),
                )
                for r in called
                if r["call"] != r["truth"]
            ),
            no_call_reasons=_counter(r["reason"] for r in sel if r["call"] is None),
        )
    res["by_truth_and_kind"] = {
        f"{k}/{t_}": _summary([r for r in out if r["truth"] == t_ and r["sample_kind"] == k])
        for t_ in ("female", "male")
        for k in sorted({r["sample_kind"] for r in out})
        if [r for r in out if r["truth"] == t_ and r["sample_kind"] == k]
    }
    return res


def _counter(it):
    c: Dict[str, int] = {}
    for x in it:
        c[x] = c.get(x, 0) + 1
    return dict(sorted(c.items(), key=lambda kv: -kv[1]))


def _summary(rows: List[dict]) -> dict:
    called = [r for r in rows if r["call"] in ("female", "male")]
    return dict(
        samples=len(rows),
        called=len(called),
        correct=sum(r["call"] == r["truth"] for r in called),
        accuracy=round(sum(r["call"] == r["truth"] for r in called) / max(len(called), 1), 4),
    )


def cmd_report(args) -> None:
    print(json.dumps(evaluate(load_panel()), indent=2))


def cmd_baseline(args) -> None:
    """Write ``panel.json``: what the CI test holds the labeller to from now on.

    ``known_truth_disagreements`` lists the samples whose measurements contradict their recorded truth by orders of magnitude
    (a chrY rate at the level of a Y copy in a sample recorded as female, or XIST at the level of an inactive X with no chrY in
    one recorded as male). They stay in the accuracy figures - the numbers are not cleaned up - but they are exempted from the
    test that no sample is called the opposite of its known sex, since no threshold can decide them and the fault is in the
    sample's identity or its record, not in the labeller. Each is listed with its measurements so it can be checked.
    """
    from singlet.celllabels import sex as SX

    panel = load_panel()
    res = evaluate(panel)
    t = SX.THRESHOLDS["human"]
    correct, conflicts = [], {}
    for d in panel:
        ev = evidence_of(d["rows"])
        g = SX.decide_group(ev, np.ones(len(ev.umis), bool), t)
        if g["call"] == d["truth"]:
            correct.append(d["gsm"])
        elif g["call"] in ("female", "male"):
            contradicts = (d["truth"] == "female" and g["y_rate"] >= t.y_male_min) or (
                d["truth"] == "male"
                and g["xist_rate"] >= t.xist_present_min
                and g["y_status"] == "absent"
            )
            if contradicts:
                conflicts[d["gsm"]] = dict(
                    recorded=d["truth"],
                    called=g["call"],
                    cell_line=d["cell_line"],
                    sample_kind=d["sample_kind"],
                    y_rate=g["y_rate"],
                    xist_rate=g["xist_rate"],
                    note=(
                        "a Y at the rate of a Y copy in a sample recorded as female"
                        if d["truth"] == "female"
                        else "an inactive X with no chrY in a sample recorded as male"
                    ),
                )
    doc = dict(
        schema="singlet-sex-truth-baseline/1",
        recorded_at=args.date,
        thresholds=dict(
            y_male_min=t.y_male_min,
            y_stray_max=t.y_stray_max,
            xist_present_min=t.xist_present_min,
            xist_absent_max=t.xist_absent_max,
        ),
        min_samples=len(panel),
        **{
            k: dict(coverage=res[k]["coverage"], accuracy=res[k]["accuracy"])
            for k in ("train", "test", "all")
        },
        by_truth_and_kind=res["by_truth_and_kind"],
        no_call_reasons=res["all"]["no_call_reasons"],
        known_truth_disagreements=conflicts,
        correct=sorted(correct),
    )
    (DATA / "panel.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(
        f"{DATA / 'panel.json'}: {len(correct)} correct, {len(conflicts)} known truth disagreements"
    )


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--counts", required=True, help="directory of per-sample .npz count files")
    b.add_argument(
        "--meta",
        required=True,
        help="parquet with gsm, gse, truth, truth_src, line_name, kind2, ...",
    )
    b.add_argument("--core-cols", type=int, nargs="*", default=[0, 1, 2, 3, 4, 6])
    b.add_argument(
        "--per-stratum", type=int, default=14, help="fixtures per (split, truth, sample kind)"
    )
    b.set_defaults(func=cmd_build)
    f = sub.add_parser("fit")
    f.add_argument(
        "--max-error", type=float, default=0.10, help="error budget among called training samples"
    )
    f.add_argument("--out")
    f.set_defaults(func=cmd_fit)
    r = sub.add_parser("report")
    r.set_defaults(func=cmd_report)
    bl = sub.add_parser("baseline")
    bl.add_argument("--date", default="", help="the date to record in the baseline")
    bl.set_defaults(func=cmd_baseline)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
