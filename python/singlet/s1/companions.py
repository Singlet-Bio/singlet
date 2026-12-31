# SPDX-License-Identifier: MIT
"""What a sample holds beside gene expression, each library in an object of its own (docs/format-s1.md section 13).

A study manifest names these objects in ``samples[i].extra_objects`` (libraries of the same cells as a gene expression sample) and in
``samples_without_expression`` (samples whose only libraries are others). Two formats are read here:

* ``singlet.tags/1`` (kinds ``adt``, ``hto``, ``crispr``): molecules per cell for each antibody, sample tag or CRISPR guide, and the
  tag called for each cell;
* ``singlet-vdj/1`` (kind ``vdj``): receptor contigs, and per cell the chains, CDR3 sequences and clonotype.

:mod:`singlet.s1.client` turns them into ``obsm`` and ``obs`` of the AnnData; :func:`table` returns the tables as stored."""

from __future__ import annotations

import gzip
import io
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

TAGS_FORMAT, VDJ_FORMAT = "singlet.tags/1", "singlet-vdj/1"
#: modality name -> the kind of tag it holds in a ``singlet.tags/1`` object
TAG_MODALITIES = {"adt": "antibody", "hto": "hashtag", "crispr": "guide"}
KIND_MODALITY = {
    "adt": "adt",
    "hto": "hto",
    "crispr": "crispr",
    "vdj": "receptors",
    "atac": "atac",
}
RECEPTORS = "receptors"
#: modalities this version turns into matrices or cell columns
READABLE = ("adt", "hto", "crispr", RECEPTORS)
TABLES = ("tags", "tag_counts", "tag_calls", "receptor_cells", "receptor_contigs")


@dataclass(frozen=True)
class CompanionRef:
    """One object beside a sample's gene expression, as the manifest names it."""

    gsm: str
    kind: str
    library: str
    key: str
    bytes: int
    sha256: Optional[str]
    format: Optional[str]
    expression_sha256: Optional[str]  # the gene expression object its cells belong to
    members: Dict[str, dict] = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    @property
    def modality(self) -> str:
        return KIND_MODALITY.get(self.kind, self.kind)

    @property
    def alone(self) -> bool:
        """The sample has no gene expression library."""
        return self.expression_sha256 is None


def refs_of(entry: dict) -> List[CompanionRef]:
    """The objects one manifest entry (of either list) names."""
    return [
        CompanionRef(
            gsm=str(entry["gsm"]),
            kind=str(e.get("kind")),
            library=str(e.get("library") or entry["gsm"]),
            key=str(e["key"]),
            bytes=int(e["bytes"]),
            sha256=e.get("sha256"),
            format=e.get("format"),
            expression_sha256=e.get("for"),
            members=dict(e.get("members") or {}),
            raw=dict(e),
        )
        for e in entry.get("extra_objects") or []
    ]


# ================================================================================================================= decoding
@dataclass
class Tags:
    """A decoded ``singlet.tags/1`` object."""

    info: dict
    barcodes: np.ndarray
    counts: np.ndarray  # cells x tags
    calls: Any  # pandas DataFrame, one row per cell as stored

    @property
    def names(self) -> List[str]:
        return [str(t["name"]) for t in self.info["tags"]]

    @property
    def kinds(self) -> List[str]:
        return [str(t.get("kind")) for t in self.info["tags"]]

    def of(self, modality: str) -> Tuple[np.ndarray, List[str]]:
        k = [i for i, x in enumerate(self.kinds) if x == TAG_MODALITIES[modality]]
        return self.counts[:, k], [self.names[i] for i in k]


def decode_tags(info: dict, cells_bin: bytes, cells_tsv: bytes) -> Tags:
    """``tags.json`` + ``tags.cells.bin`` + ``tags.cells.tsv.gz``. Each tag is one zstd frame of byte planes, little end first."""
    import pandas as pd
    import zstandard

    if info.get("format") != TAGS_FORMAT:
        raise ValueError(
            f"tag counts of format {info.get('format')!r}; this version reads {TAGS_FORMAT}"
        )
    calls = pd.read_csv(
        io.BytesIO(gzip.decompress(cells_tsv)),
        sep="\t",
        dtype={"barcode": str},
        keep_default_na=False,
    )
    n = len(calls)
    out = np.zeros((n, len(info["tags"])), dtype=np.uint32)
    dec = zstandard.ZstdDecompressor()
    for j, t in enumerate(info["tags"]):
        b = t["cells"]
        w, c = int(b["width"]), int(b["count"])
        if c != n:
            raise ValueError(f"tag {t['name']!r} counts {c} cells, the cell list has {n}")
        raw = dec.decompress(
            cells_bin[b["offset"] : b["offset"] + b["bytes"]], max_output_size=max(1, w * c)
        )
        planes = np.frombuffer(raw, np.uint8).reshape(w, c)
        for i in range(w):
            out[:, j] |= planes[i].astype(np.uint32) << np.uint32(8 * i)
    return Tags(info, calls["barcode"].to_numpy(dtype=object), out, calls)


def read_parquet(blob: bytes):
    import pyarrow.parquet as pq

    return pq.read_table(io.BytesIO(blob)).to_pandas()


def strip(barcodes: Sequence[Any]) -> List[str]:
    """Barcodes without a well suffix (``-1``), the form both sides are compared in."""
    return [str(b).split("-", 1)[0] for b in barcodes]


# ================================================================================================================= reading
def member_bytes(study, ref: CompanionRef, names: Sequence[str], io_budget=None) -> List[bytes]:
    """Members of one object as stored, by byte range (from a downloaded copy when there is one)."""
    lack = [n for n in names if n not in ref.members]
    if lack:
        raise KeyError(f"{ref.gsm} / {ref.library} has no {lack}; it has {sorted(ref.members)}")
    src = study.source_for(ref, io_budget)
    try:
        rngs = [(int(ref.members[n]["off"]), int(ref.members[n]["len"])) for n in names]
        return [bytes(b) for b in src.read_ranges(rngs, parallel=False, gap=4096)]
    finally:
        close = getattr(src, "close", None)
        if close:
            close()


def tag_info(study, ref: CompanionRef) -> dict:
    """``tags.json`` of a tag library (kept for the session: a few kilobytes)."""
    memo = study._companion_info
    if ref.key not in memo:
        memo[ref.key] = json.loads(member_bytes(study, ref, ["tags.json"])[0].decode("utf-8"))
    return memo[ref.key]


def read_tags(study, ref: CompanionRef, io_budget=None) -> Tags:
    j, b, t = member_bytes(
        study, ref, ["tags.json", "tags.cells.bin", "tags.cells.tsv.gz"], io_budget
    )
    return decode_tags(json.loads(j.decode("utf-8")), b, t)


def modalities_of(study, ref: CompanionRef) -> List[str]:
    """The modalities of one object. An antibody library can hold sample tags too, which only its tag list says."""
    if ref.kind in TAG_MODALITIES and ref.format == TAGS_FORMAT:
        kinds = ref.raw.get("tag_kinds")
        if not kinds:
            kinds = {str(t.get("kind")) for t in tag_info(study, ref)["tags"]}
        return [m for m, k in TAG_MODALITIES.items() if k in kinds]
    return [ref.modality]


def _receptor_barcodes(study, ref: CompanionRef, cells, contigs=None) -> List[str]:
    """The barcode of each row of ``vdj_cells.parquet``, which names cells by their row in the cells table."""
    if contigs is None:
        contigs = read_parquet(member_bytes(study, ref, ["vdj_contigs.parquet"])[0])
    at = dict(zip(contigs["col"].tolist(), strip(contigs["barcode"])))
    return [at[c] for c in cells["col"].tolist()]


def table(study, gsm: str, name: str, library: Optional[str] = None):
    """One table of a sample as a DataFrame: ``tags`` (the panel), ``tag_counts`` (cells x tags), ``tag_calls`` (the tag of each cell),
    ``receptor_cells`` (chains and clonotype of each cell) or ``receptor_contigs`` (every assembled contig)."""
    import pandas as pd

    if name not in TABLES:
        raise ValueError(f"unknown table {name!r}; choose from {list(TABLES)}")
    vdj = name.startswith("receptor")
    refs = [
        r
        for r in study.companions.get(gsm.strip().upper(), [])
        if (r.kind == "vdj") == vdj
        and (r.format == (VDJ_FORMAT if vdj else TAGS_FORMAT))
        and (library is None or r.library == library)
    ]
    if not refs:
        raise KeyError(
            f"{gsm} has no {'receptor' if vdj else 'tag'} library{f' {library}' if library else ''}"
        )
    out = []
    for r in refs:
        if name == "receptor_contigs":
            df = read_parquet(member_bytes(study, r, ["vdj_contigs.parquet"])[0])
        elif name == "receptor_cells":
            b = member_bytes(study, r, ["vdj_cells.parquet", "vdj_contigs.parquet"])
            df = read_parquet(b[0])
            df.insert(0, "barcode", _receptor_barcodes(study, r, df, read_parquet(b[1])))
        elif name == "tags":
            df = pd.DataFrame(
                [
                    {k: t.get(k, "") for k in ("name", "target", "kind", "sequence")}
                    for t in tag_info(study, r)["tags"]
                ]
            )
        else:
            t = read_tags(study, r)
            df = (
                t.calls
                if name == "tag_calls"
                else pd.DataFrame(
                    t.counts, index=pd.Index(t.barcodes, name="barcode"), columns=t.names
                )
            )
        if len(refs) > 1:
            df = df.assign(library_gsm=r.library)
        out.append(df)
    return out[0] if len(out) == 1 else pd.concat(out)


# ================================================================================================================= AnnData
def _unique(names: List[str], library: str, taken) -> List[str]:
    out = []
    for n in names:
        k = n if n not in taken else f"{n} ({library})"
        i = 2
        while k in taken or k in out:
            k = f"{n} ({library}, {i})"
            i += 1
        out.append(k)
    return out


@dataclass
class SampleCompanions:
    """What the asked-for modalities hold in one sample."""

    gsm: str
    tags: List[Tuple[CompanionRef, Tags]] = field(default_factory=list)
    receptors: List[Tuple[CompanionRef, Any, List[str]]] = field(default_factory=list)

    def barcodes(self) -> List[str]:
        out: Dict[str, None] = {}
        for _, t in self.tags:
            out.update(dict.fromkeys(strip(t.barcodes)))
        for _, _, b in self.receptors:
            out.update(dict.fromkeys(b))
        return list(out)


def read_sample(
    study, gsm: str, mods: Sequence[str], barcode_rows=None, io_budget=None
) -> SampleCompanions:
    out = SampleCompanions(gsm)
    want_tags = [m for m in mods if m in TAG_MODALITIES]
    for r in study.companions.get(gsm, []):
        if r.kind == "vdj" and RECEPTORS in mods and r.format == VDJ_FORMAT:
            df = read_parquet(member_bytes(study, r, ["vdj_cells.parquet"], io_budget)[0])
            if barcode_rows is not None:
                bc = strip(barcode_rows[df["col"].to_numpy()])
            else:
                bc = _receptor_barcodes(study, r, df)
            out.receptors.append((r, df, bc))
        elif want_tags and r.kind in TAG_MODALITIES and r.format == TAGS_FORMAT:
            if any(m in want_tags for m in modalities_of(study, r)):
                out.tags.append((r, read_tags(study, r, io_budget)))
    return out


def attach(adata, study, got: List[SampleCompanions], mods: Sequence[str]) -> None:
    """The modalities of ``got`` on the cells of ``adata`` (rows named ``<GSM>_<barcode>``).

    ``obsm["adt"]`` and ``obsm["hto"]`` are DataFrames (cells x tags), ``obsm["crispr"]`` a sparse matrix, ``obsm["receptors"]`` a
    DataFrame of chains; the calls and the clonotype are ``obs`` columns. Feature names of the matrices are in
    ``uns["obsm_features"]``. ``obs["<modality>_measured"]`` tells a cell without counts from one that was not measured."""
    import pandas as pd
    import scipy.sparse as sp

    n = adata.n_obs
    gs = adata.obs["gsm_id"].astype(str).to_numpy()
    bc = [str(x)[len(g) + 1 :].split("-", 1)[0] for g, x in zip(gs, adata.obs_names)]
    where: Dict[str, Dict[str, int]] = {}
    for i, (g, b) in enumerate(zip(gs, bc)):
        where.setdefault(g, {})[b] = i
    feats = dict(adata.uns.get("obsm_features") or {})

    def rows_of(gsm: str, barcodes: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        at = where.get(gsm, {})
        r = np.array([at.get(b, -1) for b in barcodes], dtype=np.int64)
        return r[r >= 0], np.flatnonzero(r >= 0)

    for m in (x for x in TAG_MODALITIES if x in mods):
        names: List[str] = []
        blocks = []
        measured = np.zeros(n, dtype=bool)
        for s in got:
            seen: List[str] = []
            for ref, t in s.tags:
                x, nm = t.of(m)
                if not nm:
                    continue
                nm = _unique(nm, ref.library, seen)
                seen += nm
                names += [k for k in nm if k not in names]
                dst, src = rows_of(s.gsm, strip(t.barcodes))
                measured[dst] = True
                blocks.append((dst, src, x, nm))
        col = {k: j for j, k in enumerate(names)}
        if m == "crispr":
            parts = []
            for dst, src, x, nm in blocks:
                i, j = np.nonzero(x[src])
                parts.append(
                    (x[src][i, j], dst[i], np.array([col[k] for k in nm], dtype=np.int64)[j])
                )
            v, r, c = (np.concatenate(z) for z in zip(*parts)) if parts else (np.zeros(0),) * 3
            adata.obsm[m] = sp.csr_matrix(
                (v.astype(np.int32), (r.astype(np.int64), c.astype(np.int64))),
                shape=(n, len(names)),
            )
        else:
            full = np.zeros((n, len(names)), dtype=np.int32)
            for dst, src, x, nm in blocks:
                full[np.ix_(dst, [col[k] for k in nm])] = x[src]
            adata.obsm[m] = pd.DataFrame(full, index=adata.obs_names, columns=names)
        feats[m] = np.array(names, dtype=object)
        adata.obs[f"{m}_measured"] = measured

    if "hto" in mods:
        cols = {
            k: np.full(n, "", dtype=object)
            for k in ("hashtag", "hashtag_call", "hashtag_label", "two_hashtags")
        }
        for s in got:
            for _, t in s.tags:
                if "hashtag" not in t.kinds or "call" not in t.calls:
                    continue
                dst, src = rows_of(s.gsm, strip(t.barcodes))
                for k, v in (
                    ("hashtag_call", t.calls["call"]),
                    ("hashtag", t.calls.get("hashtag")),
                    ("hashtag_label", t.calls.get("record_label")),
                    ("two_hashtags", t.calls.get("two_hashtags")),
                ):
                    if v is not None:
                        cols[k][dst] = v.astype(str).to_numpy(dtype=object)[src]
        for k, v in cols.items():
            adata.obs[k] = pd.Categorical(v)

    if RECEPTORS in mods:
        text = [
            c
            for _, df, _ in (x for s in got for x in s.receptors)
            for c in df.columns
            if c.endswith(("_cdr3", "_v", "_c"))
        ]
        names = list(dict.fromkeys(text))
        full_r = {c: np.full(n, "", dtype=object) for c in names}
        rec = np.full(n, "", dtype=object)
        clono = np.full(n, "", dtype=object)
        size = np.zeros(n, dtype=np.int32)
        paired = np.zeros(n, dtype=bool)
        for s in got:
            many = len(s.receptors) > 1
            for ref, df, b in s.receptors:
                dst, src = rows_of(s.gsm, b)
                d = df.iloc[src]
                rec[dst] = d["receptor"].fillna("").to_numpy(dtype=object)
                own = f"{s.gsm}_{ref.library}" if many else s.gsm
                clono[dst] = [
                    f"{own}_{x}" if isinstance(x, str) and x else "" for x in d["clonotype_id"]
                ]
                size[dst] = d["clonotype_size"].fillna(0).to_numpy(dtype=np.int32)
                paired[dst] = d["paired"].fillna(False).to_numpy(dtype=bool)
                for c in names:
                    if c in d:
                        full_r[c][dst] = [x if isinstance(x, str) else "" for x in d[c]]
        adata.obs["receptor"] = pd.Categorical(rec)
        adata.obs["receptor_paired"] = paired
        adata.obs["clonotype_id"] = clono
        adata.obs["clonotype_size"] = size
        adata.obsm[RECEPTORS] = pd.DataFrame(full_r, index=adata.obs_names, columns=names)
    if feats:
        adata.uns["obsm_features"] = feats


def lone_anndata(got: List[SampleCompanions]):
    """The cells of samples without gene expression: rows named ``<GSM>_<barcode>``, no genes."""
    import anndata as ad
    import pandas as pd

    idx, gsm = [], []
    for s in got:
        b = sorted(s.barcodes())
        idx += [f"{s.gsm}_{x}" for x in b]
        gsm += [s.gsm] * len(b)
    obs = pd.DataFrame({"gsm_id": pd.Categorical(gsm)}, index=pd.Index(idx, dtype=object))
    return ad.AnnData(obs=obs, var=pd.DataFrame(index=pd.Index([], dtype=object, name="gene_id")))
