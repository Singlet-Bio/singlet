# SPDX-License-Identifier: MIT
"""Dry run of a cell type relabel: which published samples and cells the current labeller would label differently.

Reads only; writes only to ``--out``. Nothing is published, uploaded or relabeled.

Two modes:

``predict`` (default)
    From the atlas cube (cells per sample x published cell type, ``https://singlet.bio/api/cells/atlas``) and the study
    manifests (``https://data.singlet.bio/s1/m/<GSE>.json``, for the GEO text the labeller reads as tissue), the cells whose
    published label the current rules cannot give in that sample:

    * ``tissue``  the label's guide node is not allowed in the sample's tissue (a tissue-bound type in another or an unknown
      tissue);
    * ``cl_id``   the node now takes another CL id in this tissue (organ-keyed terms such as 'lung interstitial macrophage');
    * ``markers`` the node can no longer be entered (fewer than ``MIN_MARKERS`` own markers even with every gene measured).

    These cells will change. Others may change too (the look-ahead rule depends on the counts), so this is a lower bound; the
    ``recompute`` mode gives exact numbers.

``recompute``
    Reads the counts of the listed samples and labels them with the current code; reports, per cell (``col``), the published
    label and the new one, and per sample the share of cells whose label changes, by compartment.

Outputs (TSV, in ``--out``): ``samples.tsv`` (one row per sample: cells, cells to relabel, by reason), ``labels.tsv``
(sample x published label: cells, reason, the label they fall back to at least) and, for ``recompute``, ``cells/<GSM>.tsv``.

Requests to singlet.bio and data.singlet.bio are spaced by ``--min-interval`` seconds (default 6.5, i.e. under 10 a minute).
Manifests and the cube are cached in ``--cache`` so a rerun sends no request for what it already has.

    python scripts/celllabels/relabel_dry_run.py --out relabel_dry_run [--gse GSE1 GSE2 ...] [--max-studies N]
    python scripts/celllabels/relabel_dry_run.py --mode recompute --samples GSE162086:GSM4932917 --out relabel_dry_run
"""

from __future__ import annotations

import argparse
import base64
import collections
import csv
import gzip
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ATLAS_URL = "https://singlet.bio/api/cells/atlas"
DATA = "https://data.singlet.bio"


# ------------------------------------------------------------------------------------------------------------------ fetching
class Fetcher:
    """GET with a minimum interval between requests (redirects count as requests) and a file cache."""

    def __init__(self, cache: Path, min_interval: float):
        import requests

        self.s = requests.Session()
        self.s.headers["User-Agent"] = "singlet-relabel-dry-run (+https://singlet.bio)"
        self.cache = cache
        self.gap = float(min_interval)
        self.last = 0.0
        self.n = 0
        cache.mkdir(parents=True, exist_ok=True)

    def _get(self, url: str):
        import requests

        for _ in range(4):
            w = self.last + self.gap - time.time()
            if w > 0:
                time.sleep(w)
            r = self.s.get(url, allow_redirects=False, timeout=600)
            self.last = time.time()
            self.n += 1
            if r.is_redirect:
                url = requests.compat.urljoin(url, r.headers["Location"])
                continue
            return r
        raise RuntimeError(f"too many redirects: {url}")

    def get(self, url: str, name: str) -> Optional[bytes]:
        p = self.cache / name
        if p.exists():
            b = p.read_bytes()
            return None if b == b"" else b
        r = self._get(url)
        if r.status_code == 404:
            p.write_bytes(b"")
            return None
        r.raise_for_status()
        tmp = p.with_suffix(p.suffix + ".part")
        tmp.write_bytes(r.content)
        os.replace(tmp, p)
        return r.content


def decode_atlas(raw: bytes) -> Tuple[dict, Dict[str, np.ndarray]]:
    """The atlas cube (layout of src/lib/atlas-decode.ts in the website repository): header JSON and rows (sample index,
    cell type index, cells)."""
    buf = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    hl = struct.unpack_from("<I", buf, 0)[0]
    h = json.loads(buf[4 : 4 + hl].decode())
    S, n = len(h["samples"]["gsm"]), h["n"]
    o = 4 + hl + ((4 - ((4 + hl) % 4)) % 4)
    per = np.frombuffer(buf, "<u4", S, o)
    o += 4 * S
    cells = np.frombuffer(buf, "<u4", n, o)
    o += 4 * n
    ct = np.frombuffer(buf, "<u2", n, o)
    return h, dict(s=np.repeat(np.arange(S), per), ct=ct, n=cells.astype(np.int64))


def study_meta(manifest: dict) -> dict:
    import zstandard

    sm = manifest.get("study_files", {}).get("study_meta.json", {})
    if "zstd_b64" not in sm:
        return {}
    return json.loads(zstandard.ZstdDecompressor().decompress(base64.b64decode(sm["zstd_b64"])))


# ------------------------------------------------------------------------------------------------------------------ predict
def predict(args) -> None:
    from singlet.celllabels import guide as G
    from singlet.celllabels import io as IO

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = Fetcher(Path(args.cache), args.min_interval)
    raw = f.get(ATLAS_URL, "atlas.bin")
    if raw is None:
        sys.exit("the atlas cube is not available")
    h, rows = decode_atlas(raw)
    S = h["samples"]
    gse_of = [h["studies"][i]["gse"] for i in S["study"]]
    ct = h["cell_types"]
    nodes = G.load_nodes()
    byid = {n["id"]: n for n in nodes}
    onto = G.ontology()
    # guide nodes of a published CL id (several nodes can share one); the label is impossible only if all of them are
    by_cl: Dict[str, List[dict]] = collections.defaultdict(list)
    for n in nodes:
        for c in [n["cl"]] + list(n.get("also_cl") or []):
            by_cl[c].append(n)
    genes_all = sorted(
        {g for n in nodes for g in list((n.get("markers") or {}).get("pos") or {})}
        | {g for n in nodes for g in ((n.get("markers") or {}).get("neg") or [])}
    )
    enterable = {}
    full = G.Guide(genes_all, species="human", tissue=" ; ".join(sorted(G.TISSUE_GROUPS)))
    for nid, j in full.index.items():
        enterable[nid] = j == 0 or int(full.n_markers_found[j]) >= full.min_markers

    studies = sorted(set(gse_of))
    if args.gse:
        studies = [g for g in studies if g in set(args.gse)]
    if args.max_studies:
        studies = studies[: args.max_studies]
    idx_by_gse: Dict[str, List[int]] = collections.defaultdict(list)
    for i, g in enumerate(gse_of):
        idx_by_gse[g].append(i)
    rows_by_sample: Dict[int, List[int]] = collections.defaultdict(list)
    for k, s in enumerate(rows["s"]):
        rows_by_sample[int(s)].append(k)

    sample_rows, label_rows = [], []
    for si, gse in enumerate(studies):
        raw = f.get(f"{DATA}/s1/m/{gse}.json", f"m_{gse}.json")
        if raw is None:
            for i in idx_by_gse[gse]:
                sample_rows.append(dict(gse=gse, gsm=S["gsm"][i], status="no manifest"))
            continue
        man = json.loads(raw)
        sm = study_meta(man)
        title = str(sm.get("series_title") or "")
        for i in idx_by_gse[gse]:
            gsm = S["gsm"][i]
            meta = dict((sm.get("gsm_meta") or {}).get(gsm, {}))
            species = IO.species_of(meta.get("organism", "")) or "human"
            tissue, disease = IO.tissue_text(meta, title), IO.disease_text(meta)
            g = G.Guide([], species=species, tissue=tissue, disease=disease)
            allowed = set(g.ids)
            tot, by_reason = 0, collections.Counter()
            for k in rows_by_sample[i]:
                c = ct[int(rows["ct"][k])]
                w = int(rows["n"][k])
                tot += w
                cl = c.get("id")
                cand = by_cl.get(cl or "", [])
                if not cl or not cand:
                    continue  # no call, cell line, or not a guide term
                reason, fallback = "", ""
                ok_nodes = [n for n in cand if n["id"] in allowed]
                if not ok_nodes:
                    reason = "tissue"
                    # the nearest ancestor allowed here: the cell falls back to it at least
                    p = cand[0]["parent"]
                    while p != "root" and p not in allowed:
                        p = byid[p]["parent"]
                    fallback = "" if p == "root" else g.cl[g.index[p]]
                elif all(not enterable.get(n["id"], True) for n in ok_nodes):
                    p = byid[ok_nodes[0]["parent"]]
                    if p.get("cl") != cl:
                        reason, fallback = "markers", G.node_cl(p, tissue)
                if not reason:
                    new = {G.node_cl(n, tissue) for n in ok_nodes}
                    if cl not in new:
                        reason, fallback = "cl_id", sorted(new)[0]
                if reason:
                    by_reason[reason] += w
                    label_rows.append(
                        dict(
                            gse=gse,
                            gsm=gsm,
                            cell_type_cl=cl,
                            cell_type_label=c.get("label"),
                            cells=w,
                            reason=reason,
                            at_least=fallback,
                            at_least_label=onto.name(fallback) if fallback else "",
                            tissue_text=tissue[:120],
                        )
                    )
            sample_rows.append(
                dict(
                    gse=gse,
                    gsm=gsm,
                    status="ok",
                    cells=tot,
                    relabel=sum(by_reason.values()),
                    relabel_tissue=by_reason["tissue"],
                    relabel_cl_id=by_reason["cl_id"],
                    relabel_markers=by_reason["markers"],
                    tissue_text=tissue[:120],
                    tissue_groups=",".join(sorted(G.tissue_groups(tissue))),
                )
            )
        if (si + 1) % 50 == 0:
            print(f"{si + 1}/{len(studies)} studies, {f.n} requests", file=sys.stderr, flush=True)
    _write(out / "samples.tsv", sample_rows)
    _write(out / "labels.tsv", label_rows)
    ok = [r for r in sample_rows if r.get("status") == "ok"]
    summary = dict(
        studies=len(studies),
        samples=len(sample_rows),
        samples_with_manifest=len(ok),
        cells=int(sum(r["cells"] for r in ok)),
        cells_to_relabel=int(sum(r["relabel"] for r in ok)),
        samples_with_any=int(sum(1 for r in ok if r["relabel"])),
        by_reason={
            k: int(sum(r[f"relabel_{k}"] for r in ok)) for k in ("tissue", "cl_id", "markers")
        },
        note="lower bound: changes from the look-ahead rule need the counts (--mode recompute)",
        requests=f.n,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


# ---------------------------------------------------------------------------------------------------------------- recompute
def recompute(args) -> None:
    from singlet.celllabels import celltype as CT
    from singlet.celllabels import io as IO
    from singlet.s1 import client as C

    out = Path(args.out)
    (out / "cells").mkdir(parents=True, exist_ok=True)
    rows = []
    for item in args.samples:
        gse, gsm = item.split(":")
        s = IO.read_s1(gse, gsm, base=args.base)
        pub = C.open_study(gse, base=args.base).cells("called", samples=[gsm], genes=["CD3E"]).obs
        old = dict(
            zip(pub["column"].astype(int), pub["cell_type_deepest_ontology_term_id"].astype(object))
        )
        r = CT.annotate_cell_types(
            s.X, s.gene_names, species=s.species, tissue=s.tissue, disease=s.disease
        )
        new_cl = r.cl
        comp = [r.guide.cl[r.guide.path(int(j))[0]] if j else None for j in r.node]
        changed = 0
        with open(out / "cells" / f"{gsm}.tsv", "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["col", "published_cl", "new_cl", "new_compartment_cl"])
            for col, n, cp in zip(s.col.tolist(), new_cl, comp):
                o = old.get(int(col))
                o = None if o is None or (isinstance(o, float) and np.isnan(o)) else str(o)
                if (o or None) != (n or None):
                    changed += 1
                    w.writerow([col, o or "", n or "", cp or ""])
        rows.append(
            dict(
                gse=gse,
                gsm=gsm,
                cells=len(s.col),
                relabel=changed,
                frac=round(changed / max(1, len(s.col)), 4),
                tissue_text=s.tissue[:120],
            )
        )
        print(rows[-1], flush=True)
    _write(out / "samples_recompute.tsv", rows)


def _write(path: Path, rows: List[dict]) -> None:
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("predict", "recompute"), default="predict")
    ap.add_argument("--out", default="relabel_dry_run")
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/singlet/relabel_dry_run"))
    ap.add_argument("--min-interval", type=float, default=6.5, help="seconds between requests")
    ap.add_argument("--gse", nargs="*", help="only these studies")
    ap.add_argument("--max-studies", type=int, default=0)
    ap.add_argument("--samples", nargs="*", default=[], help="recompute: GSE:GSM ...")
    ap.add_argument(
        "--base", default=None, help="recompute: data directory or URL (default data.singlet.bio)"
    )
    args = ap.parse_args(argv)
    if args.mode == "predict":
        predict(args)
    else:
        if not args.samples:
            ap.error("--mode recompute needs --samples")
        recompute(args)


if __name__ == "__main__":
    main()
