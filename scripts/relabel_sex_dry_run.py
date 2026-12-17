#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Dry run of a sex relabel: which published samples and cells would change, without writing anything.

Published samples can be relabelled **without the reads**. The per-cell evidence the sex model needs (library size, XIST and
chrY UMIs) is in the stored count matrix of each ``.s1`` sample object, so a relabel is a read of those objects and a rewrite
of the label sidecar; the FASTQs and the pipeline are not involved. Ancestry is different: it needs the per-donor SNP depth
tables in the restricted sidecars, which the pipeline keeps outside the public store. They too are stored, so ancestry can be
recomputed without the reads, but only where a restricted sidecar exists (about 1% of cells).

This script reports, per sample, the published call, the call the current model makes from the same matrices, and how many
cells would change. It only reads; nothing is written to the store and no label file is produced.

::

    python scripts/relabel_sex_dry_run.py --samples GSM123,GSM456 --out /tmp/relabel.csv
    python scripts/relabel_sex_dry_run.py --from-file samples.txt --limit 50 --rate 10

``--rate`` caps requests per minute against data.singlet.bio (default 10). Expect roughly one request and a few seconds per
small sample; a 10 GB sample object is read in the chunk runs that hold the selected cells, so the cost is proportional to the
sample, not to the atlas.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))


class _Limiter:
    def __init__(self, per_minute: float):
        self.gap = 60.0 / max(per_minute, 0.1)
        self.last = 0.0

    def wait(self) -> None:
        now = time.time()
        if now - self.last < self.gap:
            time.sleep(self.gap - (now - self.last))
        self.last = time.time()


def _install_limiter(per_minute: float) -> None:
    from singlet.s1 import transport as T

    lim = _Limiter(per_minute)
    original = T.HttpTransport.get

    def get(self, key, rng=None, **kw):
        lim.wait()
        return original(self, key, rng, **kw)

    T.HttpTransport.get = get


def _parent_gse(gsm: str) -> Optional[str]:
    from singlet._loader import _resolve_gsm_to_gse

    return _resolve_gsm_to_gse(gsm)


def relabel_one(gse: str, gsm: str) -> dict:
    """Published labels against the current model's labels for one sample. Reads only."""
    from singlet.celllabels import sex as SX
    from singlet.s1 import client as C

    st = C.open_study(gse)
    a = st.cells("called", samples=[gsm])
    genes = [str(g) for g in a.var["gene_name"]]
    donor = None
    if "don_donor_id" in a.obs and a.obs["don_donor_id"].notna().any():
        ids = a.obs["don_donor_id"].astype(str).to_numpy()
        if len({x for x in ids if x and x != "nan"}) > 1:
            donor = [x if x.startswith("donor") else "" for x in ids]
    r = SX.call_sex(a.X, genes, species="human", groups=donor)
    old = a.obs.get("sex_chrom")
    old = (
        np.array(["" if x is None else str(x) for x in old], dtype=object)
        if old is not None
        else np.full(len(r.label), "")
    )
    old[old == "nan"] = ""
    new = np.array(["" if x is None else str(x) for x in r.label], dtype=object)
    changed = old != new
    groups = {
        k: dict(
            call=v["call"],
            reason=v["reason"],
            y_rate=v["y_rate"],
            xist_rate=v["xist_rate"],
            mixed=v["mixed"],
        )
        for k, v in r.groups.items()
    }
    return dict(
        gse=gse,
        gsm=gsm,
        cells=int(len(new)),
        published=_majority(old),
        proposed=_majority(new),
        cells_changed=int(changed.sum()),
        cells_losing_a_call=int((changed & (new == "")).sum()),
        cells_gaining_a_call=int((changed & (old == "") & (new != "")).sum()),
        cells_flipping_sex=int(
            (changed & np.isin(old, ["female", "male"]) & np.isin(new, ["female", "male"])).sum()
        ),
        groups=groups,
    )


def _majority(labels: np.ndarray) -> str:
    v, c = np.unique(labels.astype(str), return_counts=True)
    v = [x if x else "none" for x in v]
    return str(v[int(np.argmax(c))]) if len(v) else "none"


FIELDS = (
    "gse",
    "gsm",
    "cells",
    "published",
    "proposed",
    "cells_changed",
    "cells_losing_a_call",
    "cells_gaining_a_call",
    "cells_flipping_sex",
    "reason",
)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--samples", help="comma-separated GSM accessions")
    ap.add_argument("--from-file", help="file of 'GSE GSM' or 'GSM' lines")
    ap.add_argument("--limit", type=int)
    ap.add_argument(
        "--rate", type=float, default=10.0, help="requests per minute against the data host"
    )
    ap.add_argument("--out", help="CSV to write (default: stdout summary only)")
    a = ap.parse_args(argv)

    pairs: List[Tuple[Optional[str], str]] = []
    if a.samples:
        pairs += [(None, s.strip().upper()) for s in a.samples.split(",") if s.strip()]
    if a.from_file:
        for line in Path(a.from_file).read_text(encoding="utf-8").split("\n"):
            parts = line.split()
            if len(parts) == 2:
                pairs.append((parts[0].upper(), parts[1].upper()))
            elif len(parts) == 1 and parts[0]:
                pairs.append((None, parts[0].upper()))
    if not pairs:
        raise SystemExit("give --samples or --from-file")
    if a.limit:
        pairs = pairs[: a.limit]
    _install_limiter(a.rate)

    out_rows: List[dict] = []
    totals: Dict[str, int] = dict(
        samples=0, failed=0, cells=0, changed=0, lost=0, gained=0, flipped=0
    )
    reasons: Dict[str, int] = {}
    for gse, gsm in pairs:
        gse = gse or _parent_gse(gsm)
        if not gse:
            print(f"{gsm}: no parent study", file=sys.stderr)
            totals["failed"] += 1
            continue
        try:
            r = relabel_one(gse, gsm)
        except Exception as e:  # a sample that cannot be read is reported, not fatal
            print(f"{gsm}: {e!r}", file=sys.stderr)
            totals["failed"] += 1
            continue
        reason = ";".join(sorted({str(g["reason"]) for g in r["groups"].values()}))
        reasons[reason] = reasons.get(reason, 0) + 1
        totals["samples"] += 1
        totals["cells"] += r["cells"]
        totals["changed"] += r["cells_changed"]
        totals["lost"] += r["cells_losing_a_call"]
        totals["gained"] += r["cells_gaining_a_call"]
        totals["flipped"] += r["cells_flipping_sex"]
        out_rows.append({**{k: r[k] for k in FIELDS if k != "reason"}, "reason": reason})
        print(
            f"{r['gsm']}\t{r['published']} -> {r['proposed']}\t{r['cells_changed']}/{r['cells']} cells\t{reason}",
            flush=True,
        )
    if a.out:
        with open(a.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(FIELDS))
            w.writeheader()
            w.writerows(out_rows)
        print(f"\nwrote {a.out}")
    print("\n== dry run, nothing written ==")
    print(
        "samples {samples} (failed {failed}), cells {cells}: {changed} would change "
        "({lost} lose a call, {gained} gain one, {flipped} flip sex)".format(**totals)
    )
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {v:6d} samples: {k}")


if __name__ == "__main__":
    main()
