#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""How often the sex and ancestry labels are right, by sample type.

::

    python scripts/label_accuracy.py table                    # offline: committed data -> docs/label-accuracy.tsv
    python scripts/label_accuracy.py fetch --per-stratum 40   # add samples to the committed data (needs the network)

**Known truth** comes from outside the reads. Sex: the Cellosaurus sex of the sample's cell line, else the donor sex recorded
in GEO. Ancestry: the Cellosaurus population of the line (its measured genome ancestry where no population is stated), else the
ancestry recorded in GEO. A recorded ancestry that names no single 1000 Genomes group is left out.

**Committed data** (``tests/python/data/label_accuracy``): ``published.tsv.gz`` has every public sample with a known truth, its
type and its published labels; ``counts.jsonl.gz`` has the counts the sex rule needs for samples outside the truth panel
(rows of ``[umis, xist, chry, chry_all, n_cells]``, library sizes rounded to two digits, and UMIs per chrY gene over the sample).
The current sex rule is run on those counts and on the truth panel (``sex_truth``). The current ancestry rule needs per-donor
allele depths, which are not public, so its row says ``not measured``.

``fetch`` makes at most 10 requests a minute and 150 in total to singlet.bio and never retries one.

**Intervals** are 95% Wilson intervals on the effective number of samples: samples of one study are not independent, so the
number is reduced by the between-study variance of the accuracy (to the number of studies when every call is right or wrong).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import struct
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "tests" / "python" / "data" / "label_accuracy"
OUT = ROOT / "docs" / "label-accuracy.tsv"
for _p in (ROOT / "python", ROOT / "scripts"):
    sys.path.insert(0, str(_p))

SEX_PUBLISHED = "xist-chrY-split/2"  # the rule behind the published sex labels
ANC_PUBLISHED = "1kgp-supervised-admixture/1"
TYPES = (
    "primary tissue",
    "blood",
    "primary cell culture",
    "organoid",
    "pluripotent stem cell line",
    "cell line",
    "xenograft",
    "type not recorded",
)
GROUPS = ("AFR", "AMR", "EAS", "EUR", "SAS")
GENES = ("XIST", "RPS4Y1", "DDX3Y", "UTY", "KDM5D", "EIF1AY", "USP9Y")  # XIST, then CHRY_RATE
GENES_ALL = GENES + ("ZFY", "TXLNGY", "NLGN4Y", "PRKY")
COLUMNS = (
    "gsm",
    "gse",
    "sample_type",
    "cell_line",
    "sex_truth",
    "sex_truth_source",
    "sex_published",
    "ancestry_truth",
    "ancestry_truth_source",
    "ancestry_published",
)
FIELDS = (
    "label",
    "rule",
    "samples_scored",
    "sample_type",
    "known",
    "samples",
    "studies",
    "called",
    "share_called",
    "correct",
    "accuracy",
    "ci95_low",
    "ci95_high",
)


# ------------------------------------------------------------------------------------------------------------- committed data
def load_published() -> List[dict]:
    with gzip.open(DATA / "published.tsv.gz", "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def load_counts() -> List[dict]:
    with gzip.open(DATA / "counts.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _write_gz(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(text.encode("utf-8"), 9, mtime=0))


def current_sex(d: dict, sample_type: str) -> Optional[str]:
    """The current rule's sample-level call from a fixture's counts."""
    from sex_truth_panel import evidence_of
    from singlet.celllabels import sex as SX

    ev = evidence_of(d["rows"])
    if d.get("y_genes"):  # per-gene sums over the sample: enough for the group test
        ev.y_genes = np.zeros((len(ev.umis), len(d["y_genes"])))
        ev.y_genes[0] = d["y_genes"]
    every = np.ones(len(ev.umis), bool)
    return SX.decide_group(ev, every, SX.thresholds_for("human", sample_type))["call"]


# ---------------------------------------------------------------------------------------------------------------------- table
def interval(right: List[int], study: List[str]):
    """95% Wilson interval of the share right, on the effective number of samples given the studies they come from."""
    n, p = len(right), float(np.mean(right))
    by: Dict[str, List[int]] = {}
    for r, s in zip(right, study):
        by.setdefault(s, []).append(r)
    k = len(by)
    n_eff = float(k)
    if 0 < p < 1 and k > 1:
        var = k / (k - 1) * sum((sum(v) - len(v) * p) ** 2 for v in by.values()) / n**2
        n_eff = min(float(n), p * (1 - p) / var) if var > 0 else float(n)
    z = 1.959964
    mid = (p + z * z / (2 * n_eff)) / (1 + z * z / n_eff)
    half = z / (1 + z * z / n_eff) * np.sqrt(p * (1 - p) / n_eff + z * z / (4 * n_eff**2))
    return max(0.0, mid - half), min(1.0, mid + half)


def _row(label, rule, scope, sample_type, known, rows) -> dict:
    """``rows``: (study, called, right) per sample."""
    out = dict(
        label=label,
        rule=rule,
        samples_scored=scope,
        sample_type=sample_type,
        known=known,
        samples=len(rows),
        studies=len({r[0] for r in rows}),
        **{k: "not measured" for k in FIELDS[7:]},
    )
    called = [r for r in rows if r[1]]
    if rows:
        out.update(called=len(called), share_called="%.3f" % (len(called) / len(rows)))
    if called:
        right = [int(r[2]) for r in called]
        lo, hi = interval(right, [r[0] for r in called])
        out.update(
            correct=sum(right),
            accuracy="%.3f" % np.mean(right),
            ci95_low="%.3f" % lo,
            ci95_high="%.3f" % hi,
        )
    return out


def build_table() -> List[dict]:
    from sex_truth_panel import load_panel
    from singlet.celllabels import ancestry as ANC
    from singlet.celllabels import sex as SX

    pub = {r["gsm"]: r for r in load_published()}
    call = {}
    for d in load_counts() + load_panel():
        r = pub.get(d["gsm"])
        if r and r["sex_truth"]:
            call[d["gsm"]] = current_sex(d, r["sample_type"])
    out = []
    for t in TYPES:
        for known in ("all", "female", "male"):
            every = [
                r
                for r in pub.values()
                if r["sample_type"] == t
                and r["sex_truth"]
                and (known == "all" or r["sex_truth"] == known)
            ]
            same = [r for r in every if r["gsm"] in call]
            old = lambda rs: [  # noqa: E731
                (r["gse"], r["sex_published"] != "", r["sex_published"] == r["sex_truth"])
                for r in rs
            ]
            new = [
                (r["gse"], call[r["gsm"]] is not None, call[r["gsm"]] == r["sex_truth"])
                for r in same
            ]
            out.append(_row("sex", SEX_PUBLISHED, "all with known sex", t, known, old(every)))
            out.append(_row("sex", SEX_PUBLISHED, "recounted samples", t, known, old(same)))
            out.append(_row("sex", SX.MODEL, "recounted samples", t, known, new))
    for t in TYPES:
        rs = [r for r in pub.values() if r["sample_type"] == t and r["ancestry_truth"]]
        rows = [
            (
                r["gse"],
                r["ancestry_published"] in GROUPS,
                r["ancestry_published"] in r["ancestry_truth"].split("/"),
            )
            for r in rs
        ]
        out.append(_row("ancestry", ANC_PUBLISHED, "all with known ancestry", t, "all", rows))
        new_rule = f"1kgp-supervised-admixture/{ANC.MODEL_REV}"
        out.append(_row("ancestry", new_rule, "recounted samples", t, "all", []))
    return out


def render(rows: List[dict]) -> str:
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return s.getvalue()


def cmd_table(args) -> None:
    OUT.write_bytes(render(build_table()).encode("utf-8"))
    print(OUT)


# ---------------------------------------------------------------------------------------------------------------------- fetch
class Requests:
    """At most 10 requests a minute and 150 in total to singlet.bio; a failed request is never repeated."""

    def __init__(self, most: int):
        self.left, self.last = min(most, 150), 0.0

    def open(self, url: str, body: Optional[dict] = None) -> Optional[bytes]:
        if self.left <= 0:
            raise SystemExit("request budget spent")
        time.sleep(max(0.0, 6.5 - (time.time() - self.last)))
        self.left, self.last = self.left - 1, time.time()
        data = json.dumps(body).encode() if body is not None else None
        head = {"User-Agent": "python-urllib", "Content-Type": "application/json"}
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, data=data, headers=head), timeout=280
            ) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            print(f"HTTP {e.code}: {e.read()[:200]!r}", file=sys.stderr)
            return None


def read_cube(b: bytes) -> List[dict]:
    """Samples of the public atlas cube (``/api/cells/atlas``) with their facts and majority labels."""
    b = gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b
    size = struct.unpack("<I", b[:4])[0]
    h = json.loads(b[4 : 4 + size])
    S, T, n = h["samples"], h["terms"], h["n"]
    m = len(S["gsm"])
    o = 4 + size + (-(4 + size)) % 4
    per = np.frombuffer(b, "<u4", m, o)
    cells = np.frombuffer(b, "<u4", n, o + 4 * m)
    code = np.frombuffer(b, "u1", n, o + 4 * m + 6 * n)
    i = np.repeat(np.arange(m), per)
    sex, anc = np.zeros((m, 4), np.int64), np.zeros((m, len(h["ancestries"])), np.int64)
    np.add.at(sex, (i, code >> 6), cells)
    np.add.at(anc, (i, code & 63), cells)
    ids = {"HANCESTRO:0010": "AFR", "HANCESTRO:0014": "AMR", "HANCESTRO:0009": "EAS"}
    ids.update({"HANCESTRO:0005": "EUR", "HANCESTRO:0006": "SAS", "HANCESTRO:0306": "admixed"})
    names = lambda k, j: [T[k][c] for c in S[k][j]]  # noqa: E731
    return [
        dict(
            gsm=S["gsm"][j],
            gse=h["studies"][S["study"][j]]["gse"],
            called=S["called"][j],
            lines=names("cell_line", j),
            source=[x[1] for x in names("sample_source", j)],
            organ=[x[1] for x in names("tissue_general", j)],
            sex=[x[1] for x in names("sex", j)],
            ancestry=[x[0] for x in names("ancestry", j)],
            sex_published=("", "female", "male", "")[int(sex[j].argmax())],
            ancestry_published=ids.get(h["ancestries"][int(anc[j].argmax())]["id"], ""),
        )
        for j in range(m)
    ]


def cellosaurus(lines: List[str]) -> Dict[str, dict]:
    out = {}
    for i in range(0, len(lines), 50):
        q = dict(q="ac:(%s)" % " OR ".join(lines[i : i + 50]), fields="id,ac,sx,ca,pop,anc")
        url = "https://api.cellosaurus.org/search/cell-line?" + urllib.parse.urlencode(
            {**q, "format": "json", "rows": 200}
        )
        with urllib.request.urlopen(url, timeout=60) as r:
            for c in json.load(r)["Cellosaurus"]["cell-line-list"]:
                ac = [a["value"] for a in c["accession-list"] if a["type"] == "primary"][0]
                out[ac] = c
        time.sleep(6.5)
    return out


def sample_type(s: dict, line: Optional[dict]) -> str:
    src = s["source"][0] if s["source"] else ""
    category = (line or {}).get("category", "")
    if src in ("xenograft", "organoid"):
        return src
    if category in ("Embryonic stem cell", "Induced pluripotent stem cell"):
        return "pluripotent stem cell line"
    if category or src == "cell line":
        return "cell line"
    if src == "stem cell line":
        return "pluripotent stem cell line"
    if src == "tissue":
        return "blood" if "blood" in s["organ"] else "primary tissue"
    return src or "type not recorded"


_RECORDED = {
    "HANCESTRO:0005": "EUR",
    "HANCESTRO:0016": "AFR",
    "HANCESTRO:0008": "EAS/SAS",
    "HANCESTRO:0014": "AMR",
    "HANCESTRO:0013": "AMR",
    "HANCESTRO:0006": "SAS",
}
_POPULATION = {
    "Caucasian": "EUR",
    "Caucasian; British": "EUR",
    "Caucasian; Scottish": "EUR",
    "Caucasian; German": "EUR",
    "Caucasian; Swedish": "EUR",
    "Caucasian; Finnish in Finland (FIN)": "EUR",
    "Caucasian; Utah residents with ancestry from Northern and Western Europe": "EUR",
    "African American": "AFR",
    "Japanese": "EAS",
    "Chinese; Han and Japanese": "EAS",
    "Asian": "EAS/SAS",
    "Colombian from Medellin (CLM)": "AMR",
}
_GENOME = {"African": "AFR", "Native American": "AMR", "South Asian": "SAS"}


def line_ancestry(c: dict) -> str:
    stated = [x["value"] for x in c.get("comment-list", []) if x["category"] == "Population"]
    if stated:
        return _POPULATION.get(stated[0], "")
    total: Dict[str, float] = {}
    for x in (c.get("genome-ancestry") or {}).get("population-list", []):
        name = x["population-name"]
        g = _GENOME.get(name) or ("EAS" if name.startswith("East Asian") else "EUR")
        total[g] = total.get(g, 0.0) + float(x["population-percentage"])
    best = max(total, key=lambda g: total[g]) if total else ""
    return best if best and total[best] >= 70 else ""


def published_rows(samples: List[dict], lines: Dict[str, dict]) -> List[dict]:
    out = []
    for s in samples:
        ac = s["lines"][0] if len(s["lines"]) == 1 else None
        c = lines.get(ac[0]) if ac else None
        if c:
            sex = {"Female": "female", "Male": "male"}.get(c.get("sex", ""), "")
            anc, src = line_ancestry(c), "Cellosaurus"
        else:
            sex = s["sex"][0] if s["sex"] in (["female"], ["male"]) else ""
            anc = _RECORDED.get(s["ancestry"][0], "") if len(s["ancestry"]) == 1 else ""
            src = "GEO"
        if not (sex or anc):
            continue
        out.append(
            dict(
                gsm=s["gsm"],
                gse=s["gse"],
                sample_type=sample_type(s, c),
                cell_line=ac[1] if ac else "",
                sex_truth=sex,
                sex_truth_source=src if sex else "",
                sex_published=s["sex_published"],
                ancestry_truth=anc,
                ancestry_truth_source=src if anc else "",
                ancestry_published=s["ancestry_published"],
            )
        )
    return sorted(out, key=lambda r: r["gsm"])


def read_export(b: bytes) -> List[dict]:
    """Per-sample count rows from one cell export (``/api/cells/export``) restricted to the sex genes."""
    z = zipfile.ZipFile(io.BytesIO(b))
    part = lambda e: gzip.decompress(  # noqa: E731
        z.read(next(x for x in z.namelist() if x.endswith(e)))
    ).decode("utf-8")
    obs = list(csv.DictReader(io.StringIO(part("obs.tsv.gz")), delimiter="\t"))
    genes = [g.split("\t")[1] for g in part("features.tsv.gz").splitlines() if g]
    M = np.zeros((len(obs), len(GENES_ALL)), np.int64)
    entries = [x.split() for x in part("matrix.mtx.gz").splitlines() if x and x[0] != "%"][1:]
    for g, c, v in entries:
        M[int(c) - 1, GENES_ALL.index(genes[int(g) - 1])] += int(v)
    by: Dict[tuple, List[int]] = {}
    for k, o in enumerate(obs):
        by.setdefault((o["gsm"], o["gse"]), []).append(k)
    out = []
    for (gsm, gse), idx in sorted(by.items()):
        m = M[idx]
        umis = [int(float("%.2g" % float(obs[k]["n_umi"]))) for k in idx]
        key = np.stack([umis, m[:, 0], m[:, 1:7].sum(1), m[:, 1:].sum(1)], 1)
        uniq, cnt = np.unique(key, axis=0, return_counts=True)
        rows = [[*map(int, u), int(n)] for u, n in zip(uniq, cnt)]
        out.append(dict(gsm=gsm, gse=gse, rows=rows, y_genes=[int(v) for v in m[:, 1:7].sum(0)]))
    return out


def cmd_fetch(args) -> None:
    from sex_truth_panel import load_panel

    req = Requests(args.max_requests)
    cube = req.open("https://singlet.bio/api/cells/atlas")
    if cube is None:
        raise SystemExit("the atlas cube could not be read")
    samples = read_cube(cube)
    lines = cellosaurus(sorted({x[0] for s in samples for x in s["lines"]}))
    pub = published_rows(samples, lines)
    text = io.StringIO()
    w = csv.DictWriter(text, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(pub)
    _write_gz(DATA / "published.tsv.gz", text.getvalue())

    counts = load_counts() if (DATA / "counts.jsonl.gz").exists() else []
    have = {d["gsm"] for d in counts} | {d["gsm"] for d in load_panel()}
    size = {s["gsm"]: s["called"] for s in samples}
    strata: Dict[tuple, List[dict]] = {}
    for r in pub:
        if r["sex_truth"] and r["gsm"] not in have and size[r["gsm"]] >= 100:
            strata.setdefault((r["sample_type"], r["sex_truth"]), []).append(r)
    rng = np.random.RandomState(args.seed)
    draw: List[dict] = []
    for _, rs in sorted(strata.items()):
        seen: Dict[tuple, int] = {}
        order = []
        for r in [rs[i] for i in rng.permutation(len(rs))]:  # one per study and line first
            k = (r["gse"], r["cell_line"])
            seen[k] = seen.get(k, 0) + 1
            order.append((seen[k], len(order), r))
        draw += [r for _, _, r in sorted(order, key=lambda x: x[:2])[: args.per_stratum]]
    draw.sort(key=lambda r: size[r["gsm"]])
    while draw and req.left:
        batch: List[dict] = []  # one file holds at most ten studies
        for r in draw:
            if len(batch) < 10 and r["gse"] not in {b["gse"] for b in batch}:
                batch.append(r)
        names = [r["gsm"] for r in batch]
        draw = [r for r in draw if r["gsm"] not in names]
        body = dict(where={"sample": names}, genes=",".join(GENES_ALL), max_cells=2800)
        b = req.open("https://singlet.bio/api/cells/export", {**body, "sampling": "spread"})
        if b is not None:
            counts += read_export(b)
        print(f"{len(counts)} samples, {len(draw)} to go, {req.left} requests left", flush=True)
    counts.sort(key=lambda d: d["gsm"])
    dump = [json.dumps(d, separators=(",", ":")) for d in counts]
    _write_gz(DATA / "counts.jsonl.gz", "\n".join(dump) + "\n")


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("table").set_defaults(func=cmd_table)
    f = sub.add_parser("fetch")
    f.add_argument("--per-stratum", type=int, default=40, help="new samples per type and sex")
    f.add_argument("--max-requests", type=int, default=100, help="at most 150")
    f.add_argument("--seed", type=int, default=0)
    f.set_defaults(func=cmd_fetch)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
