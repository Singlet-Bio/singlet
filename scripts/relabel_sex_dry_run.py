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

A line of ``--from-file`` is ``GSM``, ``GSE GSM`` or ``GSE GSM cell line``: the last form marks a (non-pluripotent) cell line,
which the model judges with its cell-line XIST floor.

``--rate`` caps requests per minute against data.singlet.bio (default 10). Expect roughly one request and a few seconds per
small sample; a 10 GB sample object is read in the chunk runs that hold the selected cells, so the cost is proportional to the
sample, not to the atlas.
"""

from __future__ import annotations

import argparse
import csv
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))


class _Limiter:
    """At most ``per_minute`` requests, counting every thread.

    The read path fetches a sample's byte ranges from several threads, so the gap has to be held under a lock: without one each
    thread sleeps against a stale ``last`` and they fire together, which is how a cap gets exceeded in bursts while the average
    still looks fine."""

    def __init__(self, per_minute: float):
        self.gap = 60.0 / max(per_minute, 0.1)
        self.last = 0.0
        self.n = 0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.time()
            if now - self.last < self.gap:
                time.sleep(self.gap - (now - self.last))
            self.last = time.time()
            self.n += 1


def _install_limiter(per_minute: float) -> "_Limiter":
    from singlet.s1 import transport as T

    lim = _Limiter(per_minute)
    original = T.HttpTransport.get

    def get(self, key, rng=None, **kw):
        lim.wait()
        return original(self, key, rng, **kw)

    T.HttpTransport.get = get
    return lim


def _parent_gse(gsm: str) -> Optional[str]:
    from singlet._loader import _resolve_gsm_to_gse

    return _resolve_gsm_to_gse(gsm)


def relabel_one(gse: str, gsm: str, sample_type: str = "") -> dict:
    """Published labels against the current model's labels for one sample. Reads only."""
    from singlet.celllabels import sex as SX
    from singlet.s1 import client as C

    st = C.open_study(gse)
    a = st.cells("called", samples=[gsm])
    genes = [str(g) for g in a.var["gene_name"]]
    donor = None
    if "don_donor_id" in a.obs and a.obs["don_donor_id"].notna().any():
        # A donor id is one that starts with "donor" (singlet.celllabels.io uses the same rule); anything else is a sentinel
        # such as a doublet or unassigned call. Filter first and only then ask whether the sample really has several donors:
        # testing the raw ids instead treats a sample whose ids are all sentinels as one where no cell has a donor, which
        # gives it no group call at all and reports every cell as losing one.
        ids = a.obs["don_donor_id"].astype(str).to_numpy()
        named = [x if x.startswith("donor") else "" for x in ids]
        if len({x for x in named if x}) > 1:
            donor = named
    r = SX.call_sex(a.X, genes, species="human", groups=donor, sample_type=sample_type)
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
    ap.add_argument(
        "--resume",
        action="store_true",
        help="append to --out and skip the samples already in it (for a run spread over several sittings)",
    )
    a = ap.parse_args(argv)

    pairs: List[Tuple[Optional[str], str, str]] = []
    if a.samples:
        pairs += [(None, s.strip().upper(), "") for s in a.samples.split(",") if s.strip()]
    if a.from_file:
        for line in Path(a.from_file).read_text(encoding="utf-8").split("\n"):
            parts = line.split(None, 2)
            if len(parts) >= 2:
                kind = parts[2].strip() if len(parts) == 3 else ""
                pairs.append((parts[0].upper(), parts[1].upper(), kind))
            elif parts:
                pairs.append((None, parts[0].upper(), ""))
    if not pairs:
        raise SystemExit("give --samples or --from-file")
    done: set = set()
    if a.resume and a.out and Path(a.out).exists():
        with open(a.out, newline="", encoding="utf-8") as fh:
            done = {r["gsm"] for r in csv.DictReader(fh) if r.get("gsm")}
        pairs = [p for p in pairs if p[1] not in done]
        print(f"resuming: {len(done)} samples already done, {len(pairs)} to go", file=sys.stderr)
    if a.limit:
        pairs = pairs[: a.limit]
    limiter = _install_limiter(a.rate)

    # The CSV is written as the run goes, not at the end: a long run that is interrupted keeps what it has measured.
    fh_out = w = None
    if a.out:
        fresh = not (a.resume and done)
        fh_out = open(a.out, "w" if fresh else "a", newline="", encoding="utf-8")
        w = csv.DictWriter(fh_out, fieldnames=list(FIELDS))
        if fresh:
            w.writeheader()
            fh_out.flush()

    started = time.time()
    out_rows: List[dict] = []
    totals: Dict[str, int] = dict(
        samples=0, failed=0, cells=0, changed=0, lost=0, gained=0, flipped=0
    )
    reasons: Dict[str, int] = {}
    for gse, gsm, sample_type in pairs:
        gse = gse or _parent_gse(gsm)
        if not gse:
            print(f"{gsm}: no parent study", file=sys.stderr)
            totals["failed"] += 1
            continue
        try:
            r = relabel_one(gse, gsm, sample_type)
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
        row = {**{k: r[k] for k in FIELDS if k != "reason"}, "reason": reason}
        out_rows.append(row)
        if w is not None:
            w.writerow(row)
            fh_out.flush()
        print(
            f"{r['gsm']}\t{r['published']} -> {r['proposed']}\t{r['cells_changed']}/{r['cells']} cells\t{reason}",
            flush=True,
        )
    if fh_out is not None:
        fh_out.close()
        print(f"\nwrote {a.out}")
    elapsed = max(time.time() - started, 1e-9)
    print(
        f"\n{limiter.n} requests in {elapsed / 60:.1f} min = {limiter.n / (elapsed / 60):.2f}/min (cap {a.rate:g}/min)"
    )
    print("== dry run, nothing written ==")
    print(
        "samples {samples} (failed {failed}), cells {cells}: {changed} would change "
        "({lost} lose a call, {gained} gain one, {flipped} flip sex)".format(**totals)
    )
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {v:6d} samples: {k}")


if __name__ == "__main__":
    main()
