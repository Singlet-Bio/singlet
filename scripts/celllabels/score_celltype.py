# SPDX-License-Identifier: MIT
"""Score cell type calls against held-out truth, with coverage beside accuracy.

Two kinds of truth:

* cell-level (``--truth cells.parquet``: gse, gsm, barcode, truth_cl), e.g. curated CELLxGENE labels moved onto Singlet's
  called cells by barcode;
* population-level (``--population samples.tsv``: gse, gsm, truth_cl), samples of one sorted or defined population: every
  cell of the sample takes the sample's term. Sorting is never pure, so read ``cross_compartment`` (an endothelial call in
  sorted T cells) as the unambiguous error and the finer metrics as upper bounds on the error.

Calls are one directory per method (``--calls name=dir``), holding ``<GSM>.parquet`` with ``barcode`` and ``cl`` (CL id) and,
optionally, ``node`` (guide node id). Calls are placed on the tree by their CL id, the label users see (a node whose CL id is
its parent's, such as a macrophage state published as "macrophage", counts as that parent); ``--by node`` scores the nodes. ``label`` writes such a directory with the current code:

    python scripts/celllabels/score_celltype.py label --base MIRROR --out calls/fixed GSE162086:GSM4932917 ...
    python scripts/celllabels/score_celltype.py score --truth cells.parquet --calls shipped=calls/main fixed=calls/fixed

``--base`` is a local mirror of ``s1/`` (manifests and sample objects); the s1 client does not pace its requests, so fetch the
mirror separately within the server's request limit.

Metrics (per study, pooling its samples; then the mean over studies with a 95% bootstrap interval over studies). They follow
the definitions of the website's cell type benchmark:

* ``d<k>_acc``: the call's depth-k ancestor on the guide tree equals the truth's (cells whose truth reaches depth k); a call
  that stops above depth k counts as a miss;
* ``d<k>_cov``: share of those cells called at depth k or deeper;
* ``d<k>_prec``: accuracy among the cells called at depth k;
* ``wrong``: the call is on another branch than the truth (neither its ancestor nor its descendant); ``consistent``: exact,
  coarser or finer; ``cross_compartment``: the call names another depth-1 compartment.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from singlet.celllabels import evaluate as EV
from singlet.celllabels import guide as G

DEPTHS = 4


class Scorer:
    def __init__(self, by: str = "cl") -> None:
        self.by = by
        # the whole tree: every organ named, so a call or truth anywhere maps to its node
        words = " ; ".join(w for ws in G.TISSUE_GROUPS.values() for w in ws)
        self.g = G.Guide([], species="human", tissue=words)
        self.tm = EV.TruthMapper(self.g)
        self.idx = {k: i for i, k in enumerate(self.g.ids)}

    def cl_node(self, c) -> int:
        return self.tm(c) if isinstance(c, str) and c.startswith("CL:") else 0

    def calls(self, d: Path, gsm: str):
        p = d / f"{gsm}.parquet"
        if not p.exists():
            return None
        x = pd.read_parquet(p)
        if self.by == "node" and "node" in x:
            # a node outside this tree (another species' node) is placed by its CL id
            nodes = [
                self.idx[n] if n in self.idx else self.cl_node(c)
                for n, c in zip(x["node"], x.get("cl", [None] * len(x)))
            ]
        else:
            nodes = [self.cl_node(c) for c in x["cl"]]
        return x["barcode"].to_numpy(), np.asarray(nodes, np.int32)

    def metrics(self, tn: np.ndarray, pn: np.ndarray) -> dict:
        g = self.g
        ok = tn > 0
        tn, pn = tn[ok], pn[ok]
        cat = EV.classify(g, tn, pn)
        m: Dict[str, float] = dict(n=int(len(tn)))
        for k in ("exact", "coarse", "finer", "wrong", "unassigned"):
            m[k] = float(np.mean(cat == k))
        m["consistent"] = m["exact"] + m["coarse"] + m["finer"]
        t1, p1 = g.ancestor_at_depth(tn, 1), g.ancestor_at_depth(pn, 1)
        m["cross_compartment"] = float(np.mean((pn > 0) & (t1 != p1)))
        dp = g.depth[pn]
        for d in range(1, DEPTHS + 1):
            td, pd_ = g.ancestor_at_depth(tn, d), g.ancestor_at_depth(pn, d)
            keep = g.depth[td] == d
            if keep.sum() < 20:
                continue
            called = keep & (dp >= d)
            m[f"d{d}_cov"] = float(called.sum() / keep.sum())
            m[f"d{d}_acc"] = float(np.mean(td[keep] == pd_[keep]))
            if called.any():
                m[f"d{d}_prec"] = float(np.mean(td[called] == pd_[called]))
        return m


def summarize(per_study: Dict[str, dict], B: int = 2000) -> dict:
    keys = sorted({k for s in per_study.values() for k in s if k != "n"})
    rng = np.random.default_rng(0)
    out = {}
    for k in keys:
        v = np.array([s[k] for s in per_study.values() if k in s], float)
        bs = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
        out[k] = dict(
            mean=float(v.mean()),
            ci=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
            studies=int(len(v)),
        )
    return out


def score(args) -> None:
    sc = Scorer(args.by)
    methods = dict(c.split("=", 1) for c in args.calls)
    groups: List[tuple] = []
    if args.truth:
        t = pd.read_parquet(args.truth)
        for gsm, x in t.groupby("gsm"):
            groups.append((str(x["gse"].iloc[0]), str(gsm), x))
    else:
        t = pd.read_csv(args.population, sep="\t")
        groups = [(str(a), str(b), str(c)) for a, b, c in zip(t["gse"], t["gsm"], t["truth_cl"])]
    pooled: Dict[str, Dict[str, Tuple[List[int], List[int]]]] = {
        m: collections.defaultdict(lambda: ([], [])) for m in methods
    }
    used, missing = [], []
    for gse, gsm, truth in groups:
        got = {m: sc.calls(Path(d), gsm) for m, d in methods.items()}
        if any(v is None for v in got.values()):  # score only samples every method labelled
            missing.append(gsm)
            continue
        used.append(gsm)
        for m, v in got.items():
            assert v is not None
            bc, pn = v
            if isinstance(truth, pd.DataFrame):
                tr = dict(zip(truth["barcode"], (sc.cl_node(c) for c in truth["truth_cl"])))
                sel = [i for i, b in enumerate(bc) if b in tr]
                pooled[m][gse][0].extend(tr[bc[i]] for i in sel)
                pooled[m][gse][1].extend(pn[sel].tolist())
            else:
                pooled[m][gse][0].extend([sc.cl_node(truth)] * len(pn))
                pooled[m][gse][1].extend(pn.tolist())
    res = dict(samples=used, missing=missing, methods={})
    for m in methods:
        per = {
            gse: sc.metrics(np.asarray(a, np.int32), np.asarray(b, np.int32))
            for gse, (a, b) in pooled[m].items()
        }
        res["methods"][m] = dict(per_study=per, mean=summarize(per))
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    cols = list(methods)
    print(
        f"{len(used)} samples, {len(pooled[cols[0]])} studies; {len(missing)} without calls from every method"
    )
    print(f"{'metric':20s}" + "".join(f"{m:>26s}" for m in cols))
    keys = ["consistent", "wrong", "cross_compartment", "unassigned"]
    keys += [f"d{d}_{k}" for d in range(1, DEPTHS + 1) for k in ("acc", "cov", "prec")]
    for k in keys:
        cells = []
        for m in cols:
            v = res["methods"][m]["mean"].get(k)
            cells.append(f"{v['mean']:.3f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]" if v else "-")
        print(f"{k:20s}" + "".join(f"{c:>26s}" for c in cells))


def label(args) -> None:
    from singlet.celllabels import celltype as CT
    from singlet.celllabels import io as IO

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for item in args.samples:
        gse, gsm = item.split(":")
        if (out / f"{gsm}.parquet").exists():
            continue
        s = IO.read_s1(gse, gsm, base=args.base)
        r = CT.annotate_cell_types(
            s.X, s.gene_names, species=s.species, tissue=s.tissue, disease=s.disease
        )
        pd.DataFrame(
            dict(
                barcode=s.barcodes,
                node=[r.guide.ids[j] if j else None for j in r.node],
                cl=r.cl,
            )
        ).to_parquet(out / f"{gsm}.parquet")
        print(gsm, len(r.cl), flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("score")
    src = a.add_mutually_exclusive_group(required=True)
    src.add_argument("--truth", help="cell-level truth parquet: gse, gsm, barcode, truth_cl")
    src.add_argument("--population", help="population truth TSV: gse, gsm, truth_cl")
    a.add_argument("--calls", nargs="+", required=True, help="name=dir of <GSM>.parquet")
    a.add_argument("--out", default="celltype_scores.json")
    a.add_argument(
        "--by",
        choices=("cl", "node"),
        default="cl",
        help="place each call by its published CL id (default) or by its guide node",
    )
    b = sub.add_parser("label")
    b.add_argument("--base", required=True, help="local mirror of s1/")
    b.add_argument("--out", required=True)
    b.add_argument("samples", nargs="+", help="GSE:GSM")
    args = ap.parse_args(argv)
    {"score": score, "label": label}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
