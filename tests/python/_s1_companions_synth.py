# SPDX-License-Identifier: MIT
"""Companion objects (docs/format-s1.md section 13) for the synthetic study of _s1_synth, and the truth they hold."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os

import numpy as np

A, B, LONE = "GSM9000001", "GSM9000003", "GSM9000009"


def _tags_blobs(gsm, barcodes, tags, calls):
    import zstandard

    n = len(barcodes)
    rng = np.random.default_rng(int(gsm[3:]) + len(tags))
    counts = np.zeros((n, len(tags)), dtype=np.uint32)
    body, listed = b"", []
    for j, (name, kind) in enumerate(tags):
        x = rng.poisson(3 if j else 400, n).astype(np.uint32)
        if j == 1:
            x[0] = 70_000  # three bytes: stored four wide
        w = 1 if x.max() < 256 else 2 if x.max() < 65536 else 4
        planes = np.stack([(x >> np.uint32(8 * i)) & 255 for i in range(w)]).astype(np.uint8)
        frame = zstandard.ZstdCompressor().compress(planes.tobytes())
        listed.append(
            {
                "name": name,
                "target": name,
                "kind": kind,
                "sequence": "ACGT",
                "cells": {"offset": len(body), "bytes": len(frame), "width": w, "count": n},
            }
        )
        body += frame
        counts[:, j] = x
    lines = ["barcode\tmolecules\tcall\thashtag\trecord_label\ttwo_hashtags"]
    for i, b in enumerate(barcodes):
        c, h, r, two = calls[i % len(calls)]
        lines.append(f"{b}\t{int(counts[i].sum())}\t{c}\t{h}\t{r}\t{two}")
    info = {
        "format": "singlet.tags/1",
        "expression_sample": gsm,
        "n_tags": len(tags),
        "n_cells": n,
        "tags": listed,
    }
    return {
        "tags.json": json.dumps(info).encode(),
        "tags.cells.bin": body,
        "tags.cells.tsv.gz": gzip.compress(("\n".join(lines) + "\n").encode()),
        "tags.other.bin": b"\0" * 5000,
    }, counts


def _vdj_blobs(rows, barcodes):
    import pandas as pd

    cells = pd.DataFrame(
        {
            "col": np.array(rows, dtype=np.int64),
            "receptor": "TCR",
            "paired": [i % 2 == 0 for i in range(len(rows))],
            "clonotype_id": [f"clonotype{i // 2}" for i in range(len(rows))],
            "clonotype_size": 2,
            "excess_chains": 0,
            "TRA_cdr3": [f"CA{i}F" if i % 2 == 0 else None for i in range(len(rows))],
            "TRB_cdr3": [f"CB{i}F" for i in range(len(rows))],
            "IGK_cdr3": np.nan,
            "TRB_v": "TRBV19",
        }
    )
    contigs = pd.DataFrame(
        {
            "col": [*rows, -1],
            "barcode": [*(barcodes[r] for r in rows), "TTTTTTTTTTTTTTTT"],
            "chain": "TRB",
            "cdr3": "CBF",
            "umis": 3,
            "kept": True,
        }
    )
    out = {}
    for name, df in (("vdj_contigs.parquet", contigs), ("vdj_cells.parquet", cells)):
        b = io.BytesIO()
        df.to_parquet(b, index=False)
        out[name] = b.getvalue()
    out["vdj_summary.json"] = b'{"schema": "singlet-vdj/1"}'
    return out, cells


def _object(root, gsm, kind, library, fmt, blobs, expression_sha, **facts):
    from singlet.s1 import container as C

    w = C.S2Writer(gsm)
    for n, b in blobs.items():
        w.add_stored(n, b, flags=0, as_written=True)
    data = w.build()
    sha = hashlib.sha256(data).hexdigest()
    key = f"s1/e/{gsm}/{sha[:32]}.s1"
    p = os.path.join(root, *key.split("/"))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as fh:
        fh.write(data)
    e = {
        "kind": kind,
        "library": library,
        "key": key,
        "bytes": len(data),
        "sha256": sha,
        "format": fmt,
        **facts,
        "members": {i.name: {"kind": int(i.kind), "off": i.off, "len": i.len} for i in w.infos},
    }
    if expression_sha:
        e["for"] = expression_sha
    return e


def add_companions(s, gse):
    """Give sample A an antibody library that also holds sample tags, and receptors; sample B guides; and add a sample whose only
    libraries are an antibody and an open chromatin one. Returns the truth; rewrites the manifest in place."""
    root = s.root
    mp = os.path.join(root, "s1", "m", f"{gse}.json")
    man = json.load(open(mp))
    by = {x["gsm"]: x for x in man["samples"]}
    truth = {}
    calls = [
        ("singlet", "tag 1", "Week1", ""),
        ("doublet", "", "", "tag 1;tag 2"),
        ("unassigned", "", "", "tag 1;tag 3"),  # two tags, no evidence of two cells
        ("unassigned", "", "", ""),
    ]

    def called(gsm):
        t = s.truth[gsm]
        return [str(t["barcodes"][i]).split("-")[0] for i in np.flatnonzero(t["called"])]

    ba = called(A)[::-1]  # an order of its own: cells are matched by barcode
    blobs, x = _tags_blobs(
        A, ba, [("CD3", "antibody"), ("CD19", "antibody"), ("tag 1", "hashtag")], calls
    )
    adt = _object(
        root,
        A,
        "adt",
        "GSM9100001",
        "singlet.tags/1",
        blobs,
        by[A]["sha256"],
        n_tags=3,
        n_cells=len(ba),
    )
    rows = np.flatnonzero(s.truth[A]["called"])[:7].tolist()
    vb, cells = _vdj_blobs(rows, [str(b).split("-")[0] for b in s.truth[A]["barcodes"]])
    vdj = _object(
        root,
        A,
        "vdj",
        "GSM9100002",
        "singlet-vdj/1",
        vb,
        by[A]["sha256"],
        receptor="TCR",
        n_cells=7,
        n_paired=4,
        n_contigs=8,
    )
    by[A]["extra_objects"] = [adt, vdj]
    truth[A] = {"barcodes": ba, "counts": x, "vdj_rows": rows, "vdj_cells": cells}

    bb = called(B)
    blobs, x = _tags_blobs(B, bb, [("g1", "guide"), ("g2", "guide")], calls)
    by[B]["extra_objects"] = [
        _object(
            root,
            B,
            "crispr",
            "GSM9100003",
            "singlet.tags/1",
            blobs,
            by[B]["sha256"],
            n_tags=2,
            n_cells=len(bb),
        )
    ]
    truth[B] = {"barcodes": bb, "counts": x}

    bl = ["ACGTACGTACGTACGT", "CCCCACGTACGTACGT", "GGGGACGTACGTACGT"]
    blobs, x = _tags_blobs(LONE, bl, [("CD3", "antibody"), ("CD4", "antibody")], calls)
    man["samples_without_expression"] = [
        {
            "gsm": LONE,
            "n_cells": 3,
            "extra_objects": [
                _object(
                    root, LONE, "adt", LONE, "singlet.tags/1", blobs, None, n_tags=2, n_cells=3
                ),
                _object(
                    root,
                    LONE,
                    "atac",
                    "GSM9100004",
                    "singlet-atac/1",
                    {"peaks.bed": b"chr1\t1\t2\n"},
                    None,
                    n_cells=3,
                ),
            ],
        }
    ]
    truth[LONE] = {"barcodes": bl, "counts": x}
    json.dump(man, open(mp, "w"))
    return truth


if (
    __name__ == "__main__"
):  # python _s1_companions_synth.py <out_dir>: the study and its truth as files, for the R tests
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _s1_synth as synth

    out = sys.argv[1]
    st = synth.Synth(os.path.join(out, "store")).build()
    tr = add_companions(st, synth.GSE)
    for g, t in tr.items():
        with open(os.path.join(out, f"companions_{g}.tsv"), "w") as fh:
            for b, r in zip(t["barcodes"], t["counts"]):
                fh.write("\t".join([b, *map(str, r)]) + "\n")
