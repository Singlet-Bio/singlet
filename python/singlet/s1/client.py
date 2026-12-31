# SPDX-License-Identifier: MIT
"""singlet.s1.client -- the .s1 read path.

::

    study = open_study("GSE145370")                 # fetches s1/m/GSE145370.json (ETag revalidated), nothing else
    adata = study.to_anndata(samples=["GSM4317426"])
    adata = load("GSM4317426")                      # same, resolving the parent study first
    sub   = cells("GSE145370", where="n_umi_exon > 5000", samples=[...])   # only those cells' chunks are fetched
    adata = load("/data/GSM4317426.s1")             # a downloaded sample object, read from disk (mmap, zero copy)

What is fetched.  A sample is one immutable object ``s1/s/<GSM>/<d>.s1``.  The manifest gives the byte range of every member, so
``load`` issues HTTP Range requests for the members it needs (``cells``, ``exon_counts.1pz``, ``intron_counts.1pz`` by default; with
``modalities=`` only the members of those modalities, see :data:`MODALITIES` and docs/format-s1.md section 11), coalesced into one
request per sample when they are adjacent, and never reads the member table.  Large samples switch to a two-phase plan
(cells table first, then only the chunk runs that cover the wanted cells).  Independent requests are sent together: ``io_threads``
(``"auto"``: 8 over HTTP, 1 for a local directory; 1 sends one request at a time) is how many one read keeps in flight, shared by
its samples (read ``io_threads`` at a time over HTTP unless ``concurrency`` says otherwise) and their chunk runs; see
:mod:`singlet.s1.transport` for the per-process cap.  Every ranged response is checked (HTTP 206,
``Content-Range`` start/end/total against the manifest size), a pz2 header must carry the digest the manifest lists, and with
``verify=True`` the canonical matrix digest is recomputed after decoding.

How it decodes.  Each matrix member is decoded once by ``singlet._pz2`` straight into numpy arrays (GIL released, ``threads``
workers), already aggregated to genes (a stored-row -> gene map derived from the vocabulary pack: no string work), restricted to
the wanted columns.  ``X`` is ``spliced + unspliced``; a genes x cells CSC is exactly a cells x genes CSR, so nothing is
transposed or copied on the way to AnnData.  Names come lazily from packs (shipped in the wheel, else fetched once to the cache
and verified by sha256).

Environment: ``SINGLET_DATA_BASE`` (default ``https://data.singlet.bio``; a directory or ``file://`` URL with the server layout also
works), ``SINGLET_CACHE_DIR`` (default ``~/.singlet/cache``), ``SINGLET_S1_VERIFY=1`` (same as ``verify=True``).
"""

from __future__ import annotations

import hashlib
import json
import mmap
import os
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

from . import FORMATS, PREFIXES, SAMPLE_SUFFIXES
from . import companions as K
from . import labels as L
from . import ribosomal as RB
from . import sample_facts as SF
from . import transport as T
from .transport import NotFound, Transport, TransportError

if TYPE_CHECKING:  # pragma: no cover
    import anndata

__all__ = [
    "S1Error",
    "StudyNotFound",
    "NoUsableSamples",
    "Study",
    "SampleRef",
    "MemberRef",
    "open_study",
    "load",
    "cells",
    "load_s2",
    "download_study",
    "clear_memory_cache",
    "MODALITIES",
    "DEFAULT_MODALITIES",
    "ModalityUnavailable",
    "modality_anndata",
]

MANIFEST_VERSION_MAX = 1
EXON, INTRON, CELLS = "exon_counts.1pz", "intron_counts.1pz", "cells"
AMBIENT = "ambient_corrected_counts.1pz"  # gene rows like the exon matrix; loaded only on request
WHOLE_MAX_BYTES = 48 << 20  # members up to this size (exon+intron+cells) are fetched whole
COALESCE_GAP = (
    2 << 20
)  # merge ranges closer than this (one round trip costs about 6 MB of transfer)
MEMBER_GAP = 63  # whole members are merged only across alignment padding: another member's body never rides along
PART_BYTES = 16 << 20  # a single range larger than 2 parts is split and fetched in parallel
PREFIX_HINT = 512 << 10  # first read of a member in the two-phase plan
PARTIAL_GAP = 256 << 10  # in the two-phase plan, ranges closer than this share a request
SJ, MT, VDJ = "sj_counts.1pz", "mt_heteroplasmy.1pz", "vdj_gene_usage.1pz"
ATAC, GENE_ACT = "atac_peak_counts.1pz", "atac_gene_activity.1pz"
SPATIAL_POS, SPATIAL_SUM = "spatial_positions.tsv", "spatial_summary.json"
ADT, HTO, CRISPR = "adt_counts.1pz", "hto_counts.1pz", "crispr_counts.1pz"
STORED_MEMBERS = (
    SPATIAL_POS,
    SPATIAL_SUM,
)  # stored blobs (kind 3 zstd / kind 5 raw), not pz2 matrices


# ================================================================================================================= modalities
@dataclass(frozen=True)
class ModalitySpec:
    """One name of the ``modalities=`` vocabulary: the sample-object members it needs and where it lands in the AnnData."""

    name: str
    members: Tuple[str, ...]
    slot: str  # "X", "layers" or "obsm"
    description: str
    optional: Tuple[
        str, ...
    ] = ()  # fetched with the modality when the sample has them; never required


MODALITIES: Dict[str, ModalitySpec] = {
    m.name: m
    for m in (
        ModalitySpec(
            "counts", (EXON, INTRON), "X", "X = spliced + unspliced, genes (needs both members)"
        ),
        ModalitySpec("spliced", (EXON,), "layers", 'layers["spliced"]: exon UMIs per gene'),
        ModalitySpec("unspliced", (INTRON,), "layers", 'layers["unspliced"]: intron UMIs per gene'),
        ModalitySpec(
            "ambient_corrected",
            (AMBIENT,),
            "layers",
            'layers["ambient_corrected"]: counts with the estimated ambient molecules of each called cell removed (only on request)',
        ),
        ModalitySpec(
            "splice_junctions", (SJ,), "obsm", 'obsm["splice_junctions"]: reads per junction'
        ),
        ModalitySpec(
            "psi", (SJ,), "obsm", 'obsm["psi"]: float32 percent spliced in, computed from junctions'
        ),
        ModalitySpec("mt", (MT,), "obsm", 'obsm["mt"]: chrM heteroplasmy per variant site'),
        ModalitySpec("vdj", (VDJ,), "obsm", 'obsm["vdj"]: V(D)J segment usage counts'),
        ModalitySpec("adt", (ADT,), "obsm", 'obsm["adt"]: antibody-derived tag UMI counts per tag'),
        ModalitySpec("hto", (HTO,), "obsm", 'obsm["hto"]: hashtag-oligo UMI counts per hashtag'),
        ModalitySpec(
            "crispr", (CRISPR,), "obsm", 'obsm["crispr"]: CRISPR guide UMI counts per guide'
        ),
        ModalitySpec("atac", (ATAC,), "obsm", 'obsm["atac"]: ATAC cut sites per peak'),
        ModalitySpec(
            "gene_activity", (GENE_ACT,), "obsm", 'obsm["gene_activity"]: ATAC fragments per gene'
        ),
        ModalitySpec(
            "spatial",
            (SPATIAL_POS,),
            "obsm",
            'Squidpy/Scanpy layout: obsm["spatial"] = full-resolution pixels (x, y) from the authors\' Space Ranger positions where '
            'GEO has them, else (array_col, array_row); obsm["spatial_grid"] = (array_col, array_row); obs library_id / in_tissue / '
            'in_tissue_source / array_row / array_col; uns["spatial"][gsm] = images (hires, lowres), scalefactors, metadata (incl. '
            "singlet_summary). On by default for samples that have spatial_positions.tsv",
            optional=(SPATIAL_SUM,),
        ),
        ModalitySpec(
            "receptors",
            (),
            "obsm",
            'obs receptor / receptor_paired / clonotype_id / clonotype_size, obsm["receptors"] = CDR3 and genes per chain',
        ),
    )
}
DEFAULT_MODALITIES = ("counts", "spliced", "unspliced")
_MODALITY_ALIASES = {
    "x": "counts",
    "exon": "spliced",
    "intron": "unspliced",
    "ambient": "ambient_corrected",
    "ambient_corrected_counts": "ambient_corrected",
    "junctions": "splice_junctions",
    "sj": "splice_junctions",
    "splice_psi": "psi",
    "mt_heteroplasmy": "mt",
    "vdj_gene_usage": "vdj",
    "peaks": "atac",
    "chromatin": "atac",
    "protein": "adt",
    "cite": "adt",
    "hashtag": "hto",
    "surface_protein": "adt",
    "antibody": "adt",
    "hashtags": "hto",
    "guides": "crispr",
    "receptor": "receptors",
    "tcr": "receptors",
    "bcr": "receptors",
    "clonotypes": "receptors",
}
GENE_MEMBERS = (
    EXON,
    INTRON,
    AMBIENT,
)  # rows on the gene axis (fetched only when a modality names them)


class S1Error(RuntimeError):
    """Something is wrong with a .s1 object or with how it was asked for."""


class StudyNotFound(S1Error, FileNotFoundError):
    """No .s1 manifest exists for the study."""


class NoUsableSamples(S1Error, RuntimeError):
    """Every requested sample is empty (no count matrix, or no called cells). ``reasons`` maps GSM -> why."""

    def __init__(self, message: str, skipped: Sequence[dict]):
        super().__init__(message)
        self.skipped = list(skipped)
        self.reasons = {s["gsm_id"]: s["reason"] for s in self.skipped}


class ModalityUnavailable(S1Error, ValueError):
    """A requested modality is not in the vocabulary, or none of the requested samples carries it."""


def normalize_modalities(
    modalities: Union[None, str, Sequence[str]], *, layers: bool = True
) -> Tuple[str, ...]:
    """The canonical modality names asked for (vocabulary order). ``None`` keeps the default: counts plus the spliced and
    unspliced layers (``layers=True``), or counts alone."""
    if modalities is None:
        return DEFAULT_MODALITIES if layers else ("counts",)
    items = [modalities] if isinstance(modalities, str) else list(modalities)
    out = set()
    for it in items:
        k = str(it).strip().lower()
        k = _MODALITY_ALIASES.get(k, k)
        if k not in MODALITIES:
            raise ModalityUnavailable(
                f"unknown modality {it!r}; the vocabulary is {list(MODALITIES)}"
            )
        out.add(k)
    if not out:
        raise ModalityUnavailable(f"modalities is empty; choose from {list(MODALITIES)}")
    return tuple(k for k in MODALITIES if k in out)


def _member_has_data(sm: "SampleRef", name: str) -> bool:
    """A readable pz2 member with at least one row and column (stubs and empty legacy members are absent)."""
    m = sm.members.get(name)
    if name in STORED_MEMBERS:
        return m is not None and m.kind in (3, 5) and m.len > 0
    if m is None or m.kind != 1 or m.len == 0:
        return False
    return m.meta.get("m", 1) != 0 and m.meta.get("n", 1) != 0


def _sample_modalities(sm: "SampleRef") -> List[str]:
    """The modalities one sample carries. ``counts`` needs only the exon matrix: older samples have no intron matrix and X is
    then the exon counts."""
    return [
        k
        for k, spec in MODALITIES.items()
        if spec.members
        and all(_member_has_data(sm, n) for n in (spec.members if k != "counts" else (EXON,)))
    ]


def _check_modalities(study: "Study", gsms: Sequence[str], mods: Sequence[str]) -> None:
    """Refuse a modality that no requested sample carries (no network: the manifest lists every member)."""
    have = set()
    for g in gsms:
        have.update(study.sample_modalities(g))
    missing = [m for m in mods if m not in have]
    if missing:
        raise ModalityUnavailable(
            f"{study.gse}: no requested sample has {missing}; "
            f"{'these samples have' if len(gsms) > 1 else gsms[0] + ' has'} {sorted(have, key=list(MODALITIES).index)}"
        )


def _companion_mods(study: "Study", gsms: Sequence[str], mods: Sequence[str]) -> Tuple[str, ...]:
    """The asked-for modalities that come from objects of their own: no requested sample has them inside its own object."""
    own = {m for g in gsms if g in study.samples for m in _sample_modalities(study.samples[g])}
    return tuple(m for m in mods if m in K.READABLE and m not in own)


def _attach_companions(
    study: "Study", adata, gsms: Sequence[str], mods: Sequence[str], io, conc: int
):
    """Read the companion objects of ``gsms`` and put ``mods`` on the cells of ``adata`` (docs/format-s1.md section 13)."""
    if not mods:
        return adata

    def one(g: str) -> K.SampleCompanions:
        sm = study.samples.get(g)
        for r in study.companions.get(g, []):
            if (
                sm is not None
                and r.expression_sha256
                and sm.sha256
                and r.expression_sha256 != sm.sha256
            ):
                raise S1Error(
                    f"{g}: the {r.modality} counts of {r.library} belong to an earlier version of this sample's cells; "
                    "try again later or load without them"
                )
        rows = None
        if "receptors" in mods and any(r.kind == "vdj" for r in study.companions.get(g, [])):
            rows = study.barcodes(g)
        return K.read_sample(study, g, mods, rows, io)

    if len(gsms) == 1 or conc == 1:
        got = [one(g) for g in gsms]
    else:
        with ThreadPoolExecutor(min(conc, len(gsms)), thread_name_prefix="singlet-companion") as ex:
            got = list(ex.map(one, gsms))
    for m in mods:
        lack = [g for g in gsms if m not in study.sample_modalities(g)]
        if lack:
            warnings.warn(
                f"{m}: {lack} do not have it; their cells are empty there",
                UserWarning,
                stacklevel=4,
            )
    K.attach(adata, study, got, mods)
    return adata


def _lone_anndata(study: "Study", gsms: Sequence[str], modalities, io, conc: int):
    """AnnData of samples without gene expression: their cells, and what was measured in them."""
    have = [m for m in MODALITIES if any(m in study.sample_modalities(g) for g in gsms)]
    mods = (
        tuple(m for m in have if m in K.READABLE)
        if modalities is None
        else normalize_modalities(modalities)
    )
    if not mods or any(m not in K.READABLE or m not in have for m in mods):
        ask = [m for m in mods if m not in K.READABLE or m not in have]
        raise ModalityUnavailable(
            f"{study.gse}: {', '.join(gsms[:5])} {'has' if len(gsms) == 1 else 'have'} no gene expression, only {have}"
            + (f"; {ask} cannot be loaded from there" if ask else "")
            + ". download_study() and Study.companion_path() give the files."
        )
    got = [K.read_sample(study, g, mods, None, io) for g in gsms]
    adata = K.lone_anndata(got)
    K.attach(adata, study, got, mods)
    _attach_uns(adata, study, list(gsms), [])
    adata.uns["singlet_s1"]["modalities"] = list(mods)
    return adata


def _split_lone(study: "Study", samples: Optional[Sequence[str]]) -> List[str]:
    """The requested samples without gene expression, when the request is for those alone."""
    lone = study.samples_without_expression
    if not lone:
        return []
    if samples is None:
        return [] if study.samples else list(lone)
    asked = [str(s).strip().upper() for s in samples]
    hit = [g for g in asked if g in lone]
    if hit and len(hit) < len(asked):
        raise S1Error(f"{hit[:5]} have no gene expression; load them in a call of their own")
    return hit


def _members_for(mods: Sequence[str]) -> Tuple[str, ...]:
    return tuple(
        dict.fromkeys(n for k in mods for n in MODALITIES[k].members + MODALITIES[k].optional)
    )


# ================================================================================================================= configuration
def cache_root() -> Path:
    """``<$SINGLET_CACHE_DIR or ~/.singlet/cache>/s1`` (created on demand)."""
    env = os.environ.get("SINGLET_CACHE_DIR")
    return (Path(env) if env else (Path.home() / ".singlet" / "cache")) / "s1"


def _native():
    try:
        from singlet import _pz2
    except ImportError as e:  # pragma: no cover - environment dependent
        raise ImportError(
            "singlet._pz2 (the .s1 matrix decoder) is not built. Install with `pip install singlet` (wheel) or build it with "
            "`pip install .` / src/bindings/python/build_pz2_mingw.sh."
        ) from e
    return _pz2


def _env_flag(name: str) -> bool:
    v = os.environ.get(name)
    if v is None and name.startswith("SINGLET_S1_"):  # DUAL: the old SINGLET_V2_* name
        v = os.environ.get("SINGLET_V2_" + name[len("SINGLET_S1_") :])
    return (v or "").strip().lower() in ("1", "true", "yes", "on")


# ================================================================================================================= manifest model
@dataclass
class MemberRef:
    name: str
    kind: int
    off: int
    len: int
    digest: Optional[str] = None
    nnz: Optional[int] = None
    chunk_cols: Optional[int] = None
    meta: dict = field(default_factory=dict)

    @property
    def end(self) -> int:
        return self.off + self.len


@dataclass
class SampleRef:
    gsm: str
    key: str
    bytes: int
    sha256: Optional[str]
    n_columns: Optional[int]
    n_called: Optional[int]
    members: Dict[str, MemberRef]
    stats: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    def member(self, name: str) -> Optional[MemberRef]:
        return self.members.get(name)


def _member_ref(name: str, d: dict) -> MemberRef:
    return MemberRef(
        name=name,
        kind=int(d.get("kind", 0)),
        off=int(d.get("off", 0)),
        len=int(d.get("len", 0)),
        digest=d.get("digest"),
        nnz=(int(d["nnz"]) if d.get("nnz") is not None else None),
        chunk_cols=(int(d["chunk_cols"]) if d.get("chunk_cols") is not None else None),
        meta={
            k: v
            for k, v in d.items()
            if k not in ("kind", "off", "len", "digest", "nnz", "chunk_cols")
        },
    )


def _sample_ref(d: dict) -> SampleRef:
    if "called_ed" not in d and "called_v2" in d:  # DUAL: manifests written before the rename
        d = {**d, "called_ed": d["called_v2"]}
    members = {n: _member_ref(n, m) for n, m in (d.get("members") or {}).items()}
    return SampleRef(
        gsm=d["gsm"],
        key=d["key"],
        bytes=int(d["bytes"]),
        sha256=d.get("sha256"),
        n_columns=(int(d["n_columns"]) if d.get("n_columns") is not None else None),
        n_called=(int(d["n_called"]) if d.get("n_called") is not None else None),
        members=members,
        stats=d.get("stats") or {},
        raw=d,
    )


# ================================================================================================================= packs
class _PackResolver:
    """Wheel packs first, then the cache directory, then ``s1/ref/<id>.pack`` from the data host (sha256 verified against
    ``s1/ref/index.json``). One instance per transport."""

    def __init__(self, transport: Transport):
        from .packs import PackStore

        self.transport = transport
        self.lock = threading.RLock()
        self.dir = cache_root() / "ref"
        outer = self

        class _Store(PackStore):
            def _fetch_remote(self, hexid: str) -> str:  # noqa: D401 - PackStore hook
                return outer._download(self, hexid)

        self.store = _Store(download=True)
        if str(self.dir) not in self.store.dirs:
            self.store.dirs.append(str(self.dir))
            self.store.rescan()
        self._index: Optional[dict] = None
        self._gene: Dict[tuple, Any] = {}

    # ---- download hook
    def _index_doc(self) -> dict:
        if self._index is None:
            r = self._ref_get("index.json")
            self._index = json.loads(bytes(r.body).decode("utf-8"))
        return self._index

    def _ref_get(self, rel: str):
        """GET ``s1/ref/<rel>``; DUAL: on 404 the same object under the old ``v2/ref/`` prefix."""
        try:
            return self.transport.get(f"s1/ref/{rel}", None, kind="packs")
        except NotFound:
            return self.transport.get(f"v2/ref/{rel}", None, kind="packs")

    def _download(self, store, hexid: str) -> str:
        from .packs import PackError, pack_id

        with self.lock:
            idx = self._index_doc()
            ent = [e for e in idx.get("packs", []) if str(e.get("id", "")).startswith(hexid)]
            if len(ent) != 1:
                raise PackError(f"pack {hexid} is not in {self.transport.url('s1/ref/index.json')}")
            e = ent[0]
            r = self._ref_get(f"{e['id']}.pack")
            data = bytes(r.body)
            if (
                hashlib.sha256(data).hexdigest() != e.get("sha256")
                or pack_id(data).hex() != e["id"]
            ):
                raise PackError(f"downloaded pack {e['id']} fails its checksum")
            self.dir.mkdir(parents=True, exist_ok=True)
            path = self.dir / (e["id"] + ".pack")
            tmp = path.with_suffix(f".part{os.getpid()}")
            tmp.write_bytes(data)
            for attempt in range(
                5
            ):  # Windows: a just-written file can be briefly locked (indexer, antivirus)
                try:
                    os.replace(tmp, path)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05 * (attempt + 1))
            store._files[e["id"]] = str(path)
            return e["id"]

    # ---- lookups
    def get(self, hexid: str):
        with self.lock:
            return self.store.get(hexid)

    def gene_table(self, pack_hex: str) -> Tuple[np.ndarray, np.ndarray]:
        """(gene_ids, gene_names) as numpy object arrays."""
        key = ("gt", pack_hex)
        with self.lock:
            v = self._gene.get(key)
            if v is None:
                tbl = self.get(pack_hex).gene_table()
                v = (
                    np.array([g for g, _ in tbl], dtype=object),
                    np.array([n for _, n in tbl], dtype=object),
                )
                self._gene[key] = v
            return v

    def ribosomal(self, pack_hex: str) -> Tuple[np.ndarray, np.ndarray]:
        """The ribosomal genes of a gene list: (gene_ids, gene_names), empty for the references without them."""
        ids, names = self.gene_table(pack_hex)
        key = ("rb", pack_hex)
        with self.lock:
            v = self._gene.get(key)
            if v is None:
                k = RB.rows(ids)
                v = self._gene[key] = (ids[k], names[k])
            return v

    def exon_of(self, pack_hex: str) -> str:
        """The gene list an intron list was derived from (its own id when it names none)."""
        return str(self.get(pack_hex).header.get("derived_from") or pack_hex)

    def row_gene(self, pack_hex: str) -> np.ndarray:
        key = ("rg", pack_hex)
        with self.lock:
            v = self._gene.get(key)
            if v is None:
                v = np.ascontiguousarray(self.get(pack_hex).row_gene(), dtype=np.int32)
                self._gene[key] = v
            return v


_RESOLVERS: Dict[str, _PackResolver] = {}
_RES_LOCK = threading.Lock()


def _resolver_for(transport: Transport) -> _PackResolver:
    with _RES_LOCK:
        r = _RESOLVERS.get(transport.base)
        if r is None:
            r = _RESOLVERS[transport.base] = _PackResolver(transport)
        return r


# ================================================================================================================= fetching
def _coalesce(
    ranges: Sequence[Tuple[int, int]], gap: int = COALESCE_GAP
) -> List[Tuple[int, int, List[int]]]:
    """[(start, end, [indices into ranges])] with ranges closer than ``gap`` merged. ``ranges`` are (off, len); zero length skipped."""
    order = sorted((i for i, (_o, ln) in enumerate(ranges) if ln > 0), key=lambda i: ranges[i][0])
    out: List[list] = []
    for i in order:
        o, ln = ranges[i]
        if out and o - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], o + ln)
            out[-1][2].append(i)
        else:
            out.append([o, o + ln, [i]])
    return [(a, b, ix) for a, b, ix in out]


class _Source:
    """Random access to one sample object: ``read(off, len)`` returns a bytes-like object."""

    local = False

    def read(
        self, off: int, length: int, *, parallel: bool = False
    ):  # pragma: no cover - interface
        raise NotImplementedError

    def read_ranges(
        self, ranges: Sequence[Tuple[int, int]], *, parallel: bool = False, gap: int = COALESCE_GAP
    ) -> List[Any]:
        """Bytes-like for every (off, len) range; near ranges share one request, separate requests run concurrently."""
        res: List[Any] = [b""] * len(ranges)
        co = _coalesce(ranges, gap)
        io = self.io
        if parallel and len(co) > 1 and io is not None and io.n > 1:
            bufs = io.map(lambda r: self._get(r[0], r[1] - r[0]), co)
        else:
            bufs = [self.read(a, b - a, parallel=parallel and len(co) == 1) for a, b, _ in co]
        for (a, b, ix), buf in zip(co, bufs):
            mv = memoryview(buf)
            for i in ix:
                o, ln = ranges[i]
                res[i] = mv[o - a : o - a + ln]
        return res

    io: Optional[T.IOBudget] = None  # remote sources: the read's request budget

    def _get(self, off: int, length: int):  # pragma: no cover - remote sources only
        raise NotImplementedError

    def close(self) -> None:
        pass


class _MmapSource(_Source):
    local = True

    def __init__(self, path: str, expect_size: Optional[int] = None):
        self.path = path
        self._fh = open(path, "rb")
        size = os.fstat(self._fh.fileno()).st_size
        if expect_size is not None and size != expect_size:
            self._fh.close()
            raise S1Error(f"{path} is {size} bytes, expected {expect_size}")
        self.size = size
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ) if size else None
        self._mv = memoryview(self._mm) if self._mm is not None else memoryview(b"")

    def read(self, off, length, *, parallel=False):
        if off < 0 or off + length > self.size:
            raise S1Error(f"{self.path}: range {off}+{length} outside the {self.size}-byte object")
        return self._mv[off : off + length]

    def close(self):
        try:
            self._mv.release()
            if self._mm is not None:
                self._mm.close()
        except (BufferError, ValueError):  # views still alive: the garbage collector closes it
            pass
        try:
            self._fh.close()
        except OSError:
            pass


class _RemoteSource(_Source):
    def __init__(
        self,
        transport: Transport,
        key: str,
        size: int,
        io: Optional[T.IOBudget] = None,
        part_bytes: int = PART_BYTES,
    ):
        self.transport, self.key, self.size = transport, key, size
        self.io = io or T.IOBudget(1)
        self.part_bytes = part_bytes

    def _get(self, off: int, length: int):
        """One ranged request (a leaf: the caller runs it inside the budget)."""
        return self.transport.get(self.key, (off, off + length - 1), expect_total=self.size).body

    def read(self, off, length, *, parallel=False):
        if length <= 0:
            return b""
        if off < 0 or off + length > self.size:
            raise S1Error(f"{self.key}: range {off}+{length} outside the {self.size}-byte object")
        if not parallel or self.io.n == 1 or length < 2 * self.part_bytes:
            return self.io.call(self._get, off, length)
        n_parts = -(-length // self.part_bytes)
        step = -(-length // n_parts)
        parts = [
            (off + k * step, min(off + length, off + (k + 1) * step) - 1) for k in range(n_parts)
        ]
        bodies = self.io.map(lambda p: self._get(p[0], p[1] - p[0] + 1), parts)
        out = bytearray(length)
        pos = 0
        for body in bodies:
            out[pos : pos + len(body)] = body
            pos += len(body)
        return out


# ================================================================================================================= study
_STUDY_CACHE: Dict[Tuple[str, str], Tuple[float, "Study"]] = {}
_STUDY_LOCK = threading.Lock()
_STUDY_TTL = 60.0


def clear_memory_cache() -> None:
    """Forget in-process manifests and transports (kept-alive connections, request counters); not the disk cache."""
    with _STUDY_LOCK:
        _STUDY_CACHE.clear()
    _spatial_files().clear_index_cache()
    with _TRANSPORT_LOCK:
        old = list(_TRANSPORTS.values())
        _TRANSPORTS.clear()
    for t in old:
        close = getattr(t, "close", None)
        if close is not None:
            close()


def _spatial_files():
    from singlet.s1 import spatial_files

    return spatial_files


def _manifest_paths(gse: str) -> Tuple[Path, Path]:
    d = cache_root() / "m"
    return d / f"{gse}.json", d / f"{gse}.etag"


def _validate_manifest(doc: dict, gse: str) -> None:
    if not isinstance(doc, dict) or doc.get("format") not in FORMATS:
        raise S1Error(f"{gse}: not a singlet-s1 manifest")
    if int(doc.get("manifest_version", 1)) > MANIFEST_VERSION_MAX:
        raise S1Error(
            f"{gse}: manifest_version {doc.get('manifest_version')} is newer than this client supports; upgrade singlet"
        )
    if not isinstance(doc.get("samples"), list):
        raise S1Error(f"{gse}: manifest has no sample list")


_TRANSPORTS: Dict[str, Transport] = {}
_TRANSPORT_LOCK = threading.Lock()


def _transport_for(base: Optional[str]) -> Transport:
    """One transport (and so one set of kept-alive connections and one request counter) per base URL."""
    key = (base or T.data_base()).strip()
    with _TRANSPORT_LOCK:
        t = _TRANSPORTS.get(key)
        if t is None:
            t = _TRANSPORTS[key] = T.make_transport(key)
        return t


def open_study(
    gse: str,
    *,
    base: Optional[str] = None,
    force: bool = False,
    transport: Optional[Transport] = None,
    concurrency: Optional[int] = None,
    io_threads: Union[int, str] = "auto",
    verify: Optional[bool] = None,
    _prefix: int = 0,
) -> "Study":
    """Open the per-sample study ``gse``: one GET of ``s1/m/<GSE>.json`` (conditional on the cached ETag), nothing else.

    ``io_threads`` and ``concurrency`` are the defaults of the study's reads (:meth:`Study.to_anndata`, :meth:`Study.cells`).
    Raises :class:`StudyNotFound` when the study has no .s1 manifest."""
    from singlet._integrity import normalize_gse

    gse = normalize_gse(gse)
    t = transport or _transport_for(base)
    ck = (t.base, gse)
    now = time.time()
    if not force:
        with _STUDY_LOCK:
            hit = _STUDY_CACHE.get(ck)
        if hit and now - hit[0] < _STUDY_TTL:
            return hit[1]
    key = f"{PREFIXES[_prefix]}/m/{gse}.json"  # DUAL: try s1/m/ first, then the old v2/m/
    doc: Optional[dict] = None
    mp, ep = _manifest_paths(gse)
    if t.is_local():
        try:
            doc = json.loads(bytes(t.get(key, None, kind="manifest").body).decode("utf-8"))
        except NotFound as e:
            if _prefix + 1 < len(PREFIXES):
                return open_study(
                    gse,
                    base=base,
                    force=force,
                    transport=transport,
                    concurrency=concurrency,
                    io_threads=io_threads,
                    verify=verify,
                    _prefix=_prefix + 1,
                )
            raise StudyNotFound(f"no .s1 manifest for {gse} under {t.base}") from e
        source = {"origin": "local", "path": t.path(key), "etag": None}  # type: ignore[attr-defined]
    else:
        etag = None
        if mp.exists() and ep.exists():
            try:
                etag = ep.read_text().strip() or None
            except OSError:
                etag = None
        try:
            r = t.get(key, None, if_none_match=etag, kind="manifest")
        except NotFound as e:
            if _prefix + 1 < len(PREFIXES):
                return open_study(
                    gse,
                    base=base,
                    force=force,
                    transport=transport,
                    concurrency=concurrency,
                    io_threads=io_threads,
                    verify=verify,
                    _prefix=_prefix + 1,
                )
            raise StudyNotFound(f"no .s1 manifest for {gse} at {t.url(key)}") from e
        except TransportError as e:
            if mp.exists():
                warnings.warn(
                    f"could not revalidate {gse} ({e}); using the cached manifest",
                    RuntimeWarning,
                    stacklevel=2,
                )
                doc = json.loads(mp.read_text(encoding="utf-8"))
                source = {"origin": "cache-offline", "path": str(mp), "etag": etag}
                r = None
            else:
                raise
        if doc is None:
            assert r is not None
            if r.status == 304 and mp.exists():
                doc = json.loads(mp.read_text(encoding="utf-8"))
                source = {"origin": "cache-304", "path": str(mp), "etag": etag}
            else:
                raw = bytes(r.body)
                doc = json.loads(raw.decode("utf-8"))
                _validate_manifest(doc, gse)
                try:
                    mp.parent.mkdir(parents=True, exist_ok=True)
                    tmp = mp.with_suffix(f".part{os.getpid()}")
                    tmp.write_bytes(raw)
                    os.replace(tmp, mp)
                    if r.etag:
                        ep.write_text(r.etag)
                    else:
                        ep.unlink(missing_ok=True)
                except OSError:
                    pass
                source = {"origin": "network", "path": str(mp), "etag": r.etag}
    _validate_manifest(doc, gse)
    st = Study(doc, t, source, concurrency=concurrency, io_threads=io_threads, verify=verify)
    st.manifest_key = key
    with _STUDY_LOCK:
        _STUDY_CACHE[ck] = (now, st)
    return st


class Study:
    """A per-sample study: its manifest plus the means to read its samples. Create with :func:`open_study`."""

    def __init__(
        self,
        doc: dict,
        transport: Transport,
        source: dict,
        *,
        concurrency: Optional[int] = None,
        io_threads: Union[int, str] = "auto",
        verify: Optional[bool] = None,
    ):
        self.doc = doc
        self.transport = transport
        self.source = source
        self.gse: str = doc["gse"]
        self.manifest_key = f"s1/m/{self.gse}.json"
        self.rev: str = doc.get("rev", "")
        self.reference_build: str = doc.get("reference_build", "")
        self.packs: dict = doc.get("packs") or {}
        # default samples per read (None: io_threads over HTTP, 4 from local files) and range requests in flight per read
        self.concurrency: Optional[int] = None if concurrency is None else max(1, int(concurrency))
        self.io_threads: int = T.io_threads(io_threads, transport)
        self.verify = _env_flag("SINGLET_S1_VERIFY") if verify is None else bool(verify)
        self.samples: Dict[str, SampleRef] = {}
        #: objects beside gene expression (surface proteins, sample tags, guides, receptors), by sample
        self.companions: Dict[str, List[K.CompanionRef]] = {}
        for sd in doc["samples"]:
            sm = _sample_ref(sd)
            self.samples[sm.gsm] = sm
            if sd.get("extra_objects"):
                self.companions[sm.gsm] = K.refs_of(sd)
        #: samples whose only libraries are others: GSM -> manifest entry
        self.samples_without_expression: Dict[str, dict] = {}
        for sd in doc.get("samples_without_expression") or []:
            self.samples_without_expression[sd["gsm"]] = sd
            self.companions[sd["gsm"]] = K.refs_of(sd)
        self._companion_info: Dict[str, dict] = {}
        self.gsm_ids: List[str] = list(self.samples)
        self.study_files: dict = doc.get("study_files") or {}
        self._resolver = _resolver_for(transport)
        self._lock = threading.Lock()
        self._maps: Dict[tuple, np.ndarray] = {}
        self._study_meta: Optional[dict] = None
        self._genes: Optional[Tuple[np.ndarray, np.ndarray]] = None

    # ------------------------------------------------------------------ metadata
    @property
    def stats(self) -> T.Stats:
        """Requests and bytes issued through this study's transport so far (all kinds)."""
        return self.transport.stats

    def study_file(self, name: str) -> Optional[bytes]:
        """Bytes of a study-level legacy file (``study_meta.json``, ``manifest.json``, ``feature_vocab.json``, ...), or None."""
        ent = self.study_files.get(name)
        if ent is None:
            return None
        from . import manifest as M

        def regen(recipe_id: str, params: dict) -> bytes:
            if name == "feature_vocab.json":
                return self._resolver.get(self.exon_pack()).vocab_json()
            raise S1Error(
                f"{name} is derived by recipe {recipe_id}; use the legacy tools to regenerate it"
            )

        return M.study_file_bytes(ent, regen)

    @property
    def study_meta(self) -> dict:
        v = self._study_meta
        if v is None:
            ent = self.study_files.get("study_meta.json")
            if ent is None:
                v = {}
            elif "json" in ent:
                v = ent["json"]
            else:
                raw = self.study_file("study_meta.json")
                v = json.loads(raw.decode("utf-8")) if raw else {}
            self._study_meta = v
        return v

    def feature_vocab(self) -> dict:
        """The study's ``feature_vocab.json`` content, regenerated from the vocabulary pack."""
        pk = self._resolver.get(self.exon_pack())
        return json.loads(pk.vocab_json().decode("utf-8"))

    def exon_pack(self) -> str:
        """The gene list the study names (a manifest over samples of two references may name both: the first)."""
        p = self.packs["exon"]
        return p[0] if isinstance(p, (list, tuple)) else p

    def sample_pack(self, gsm: str) -> str:
        """The gene list one sample's matrices are stored on."""
        for name in (EXON, INTRON):
            m = self.samples[gsm].members.get(name)
            rows = (m.meta.get("names") or {}).get("rows") if m is not None else None
            if isinstance(rows, dict) and rows.get("pack"):
                pk = str(rows["pack"])
                return self._resolver.exon_of(pk) if name == INTRON else pk
        return self.exon_pack()

    def ribosomal_measured(self, gsm: str) -> bool:
        """Whether the sample was counted against a reference with the ribosomal RNA genes."""
        return bool(len(self._resolver.ribosomal(self.sample_pack(gsm))[0]))

    def gene_table(self) -> Tuple[np.ndarray, np.ndarray]:
        """(gene_ids, gene_names) of the study: its gene list, then the ribosomal genes only other samples of it have."""
        with self._lock:
            v = self._genes
        if v is None:
            ids, names = self._resolver.gene_table(self.exon_pack())
            have = set(ids[RB.rows(ids)].tolist())
            for pk in sorted({self.sample_pack(g) for g in self.samples} - {self.exon_pack()}):
                rid, rname = self._resolver.ribosomal(pk)
                new = np.array([g not in have for g in rid], dtype=bool)
                if new.any():
                    ids, names = (
                        np.concatenate([ids, rid[new]]),
                        np.concatenate([names, rname[new]]),
                    )
                    have.update(rid[new].tolist())
            v = (ids, names)
            with self._lock:
                self._genes = v
        return v

    def __repr__(self) -> str:
        return f"Study({self.gse!r}, {len(self.samples)} samples, rev={self.rev[:8]!r}, base={self.transport.base!r})"

    # ------------------------------------------------------------------ objects
    def io_budget(self, io_threads: Union[None, int, str, T.IOBudget] = None) -> T.IOBudget:
        """The request budget of one read: ``io_threads`` (default: the study's), or a budget shared with other reads."""
        if isinstance(io_threads, T.IOBudget):
            return io_threads
        return T.IOBudget(
            self.io_threads if io_threads is None else T.io_threads(io_threads, self.transport)
        )

    def sample_threads(self, concurrency: Optional[int], io: T.IOBudget, n: int) -> int:
        """Samples one read handles at once: ``concurrency``, else the study's, else ``io.n`` over HTTP and 4 locally."""
        c = concurrency or self.concurrency or (4 if self.transport.is_local() else io.n)
        return max(1, min(c, n))

    def local_object(self, sm: SampleRef) -> Optional[str]:
        """Path of a locally stored copy of the sample object (a downloaded study or a directory mirror), if present."""
        if self.transport.is_local():
            p = self.transport.path(sm.key)  # type: ignore[attr-defined]
            return p if os.path.exists(p) else None
        p = (
            cache_root() / Path(*sm.key.split("/")[1:])
            if sm.key.startswith(("s1/", "v2/"))
            else cache_root() / sm.key
        )
        try:
            if p.exists() and p.stat().st_size == sm.bytes:
                return str(p)
        except OSError:
            pass
        return None

    def source_for(self, sm: SampleRef, io: Optional[T.IOBudget] = None) -> _Source:
        p = self.local_object(sm)
        if p is not None:
            return _MmapSource(p, sm.bytes)
        return _RemoteSource(self.transport, sm.key, sm.bytes, io or self.io_budget())

    # ------------------------------------------------------------------ gene maps
    def _gene_map(
        self,
        pack_hex: str,
        keep_map: Optional[np.ndarray],
        subset: Optional[np.ndarray] = None,
        key_extra=None,
    ) -> np.ndarray:
        """stored-agnostic canonical row -> final gene index (int32, -1 = dropped) for rows described by a pack."""
        k = (pack_hex, id(keep_map) if keep_map is not None else None, key_extra)
        with self._lock:
            v = self._maps.get(k)
        if v is not None:
            return v
        rg = self._resolver.row_gene(pack_hex)
        study_ids, _ = self.gene_table()
        pack_ids, _ = self._resolver.gene_table(pack_hex)
        if len(pack_ids) == len(study_ids) and (
            pack_ids is study_ids or bool(np.all(pack_ids == study_ids))
        ):
            to_study = None
        else:  # a sample on another vocabulary: translate by gene id
            idx = {g: i for i, g in enumerate(study_ids.tolist())}
            to_study = np.array([idx.get(g, -1) for g in pack_ids.tolist()], dtype=np.int32)
        m = (
            rg
            if to_study is None
            else np.where(rg >= 0, to_study[np.maximum(rg, 0)], -1).astype(np.int32)
        )
        if subset is not None:
            m = m[subset]
        if keep_map is not None:
            m = np.where(m >= 0, keep_map[np.maximum(m, 0)], -1).astype(np.int32)
        m = np.ascontiguousarray(m, dtype=np.int32)
        with self._lock:
            self._maps[k] = m
        return m

    # ------------------------------------------------------------------ high level
    def to_anndata(self, samples: Optional[Sequence[str]] = None, **kw) -> "anndata.AnnData":
        return _study_to_anndata(self, samples, **kw)

    def cells(self, where=None, **kw) -> "anndata.AnnData":
        return _study_cells(self, where, **kw)

    def modalities(self, gsm: Optional[str] = None) -> List[str]:
        """The ``modalities=`` names one sample (or, with no ``gsm``, any sample of the study) carries, from the manifest (and the tag
        list of an antibody library, which can hold sample tags too)."""
        gsms = [gsm.strip().upper()] if gsm else [*self.gsm_ids, *self.samples_without_expression]
        have = set()
        for g in gsms:
            have.update(self.sample_modalities(g))
        return [k for k in MODALITIES if k in have]

    def sample_modalities(self, gsm: str) -> List[str]:
        """The modalities of one sample, those in objects of their own included."""
        if gsm not in self.samples and gsm not in self.samples_without_expression:
            raise KeyError(f"{gsm} is not in {self.gse}")
        have = set(_sample_modalities(self.samples[gsm])) if gsm in self.samples else set()
        for r in self.companions.get(gsm, []):
            have.update(K.modalities_of(self, r))
        return [k for k in MODALITIES if k in have]

    def companion_files(self) -> "Any":
        """Every file beside the gene expression ones, as a DataFrame: sample, modality, library, size, link."""
        import pandas as pd

        rows = [
            {
                "gsm_id": r.gsm,
                "modality": r.modality,
                "library": r.library,
                "n_cells": r.raw.get("n_cells"),
                "bytes": r.bytes,
                "with_expression": g in self.samples,
                "url": self.transport.url(r.key),
            }
            for g, refs in self.companions.items()
            for r in refs
        ]
        return pd.DataFrame(
            rows,
            columns=["gsm_id", "modality", "library", "n_cells", "bytes", "with_expression", "url"],
        )

    def companion_table(self, gsm: str, name: str, library: Optional[str] = None):
        """One table of a sample's other libraries as stored: ``"tags"``, ``"tag_counts"``, ``"tag_calls"``, ``"receptor_cells"`` or
        ``"receptor_contigs"`` (see :func:`singlet.s1.companions.table`)."""
        return K.table(self, gsm, name, library)

    def companion_path(self, gsm: str, modality: Optional[str] = None) -> List[Path]:
        """Paths of a sample's files beside gene expression, downloaded to the cache and checked against their SHA-256."""
        m = None if modality is None else normalize_modalities(modality)[0]
        refs = [
            r
            for r in self.companions.get(gsm.strip().upper(), [])
            if m is None or m in K.modalities_of(self, r)
        ]
        if not refs:
            raise ModalityUnavailable(f"{gsm} has no {m or 'files beside gene expression'}")
        if self.transport.is_local():
            return [Path(self.transport.path(r.key)) for r in refs]  # type: ignore[attr-defined]
        io = self.io_budget()
        return [_mirror_object(self, r, cache_root(), io) for r in refs]

    def barcodes(self, gsm: str) -> np.ndarray:
        """The barcode of every row of a sample's cells table."""
        sm = self.samples[gsm]
        cm = sm.members[CELLS]
        src = self.source_for(sm)
        rd, cols = _sample_columns(
            src.read_ranges([(cm.off, cm.len)], parallel=False, gap=0)[0],
            self._resolver,
            ["barcode"],
        )
        return np.asarray(cols["barcode"], dtype=object)

    def request_plan(
        self,
        samples: Optional[Sequence[str]] = None,
        *,
        include_manifest: bool = True,
        modalities: Union[None, str, Sequence[str]] = None,
    ) -> dict:
        """The requests and bytes a whole-sample ``load`` of these samples issues (no network access)."""
        gsms = list(samples) if samples is not None else self.gsm_ids
        names = (CELLS,) + _members_for(normalize_modalities(modalities))
        reqs = 1 if include_manifest else 0
        total = 0
        per = []
        for g in gsms:
            sm = self.samples[g]
            rngs = [
                (m.off, m.len)
                for n in names
                if (m := sm.member(n)) is not None and (n == CELLS or _member_has_data(sm, n))
            ]
            co = _coalesce(rngs, MEMBER_GAP)
            nb = sum(b - a for a, b, _ in co)
            per.append({"gsm": g, "requests": len(co), "bytes": nb, "object_bytes": sm.bytes})
            reqs += len(co)
            total += nb
        return {"requests": reqs, "bytes": total, "samples": per}

    def close(self) -> None:
        """Nothing to release: requests run on the process-wide pool of :mod:`singlet.s1.transport`."""


# ================================================================================================================= cells table
def _open_cells(buf, resolver: _PackResolver):
    from .cells import CellsReader

    mv = memoryview(buf)
    return CellsReader(lambda off, ln: bytes(mv[off : off + ln]), len(mv), resolver.store)


# ================================================================================================================= per-sample read
@dataclass
class _Part:
    """One matrix read: genes x selected-cells CSC (== cells x genes CSR)."""

    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray
    n_genes: int

    @property
    def n_cells(self) -> int:
        return len(self.indptr) - 1

    def csr(self):
        import scipy.sparse as sp

        m = sp.csr_matrix(
            (self.data, self.indices, self.indptr), shape=(self.n_cells, self.n_genes), copy=False
        )
        m.has_sorted_indices = True
        m.has_canonical_format = True
        return m


@dataclass
class _SampleData:
    gsm: str
    sel: np.ndarray  # selected matrix columns, ascending
    cols: Dict[str, Any]  # cells-table columns restricted to sel (numpy / list)
    spliced: Optional[_Part]
    unspliced: Optional[_Part]
    n_cells_total: int
    skipped: Optional[str] = None
    features: Dict[str, Tuple[_Part, List[str]]] = field(
        default_factory=dict
    )  # feature-level member -> (cells x stored rows, row names)
    spatial: Optional[Dict[str, np.ndarray]] = None  # positions columns restricted to sel
    spatial_summary: Optional[dict] = None
    ambient: Optional[_Part] = None  # ambient-corrected counts (genes), only when asked for

    @property
    def empty(self) -> bool:
        return (
            self.spliced is None
            and self.unspliced is None
            and self.ambient is None
            and not self.features
            and self.spatial is None
        )


def _runs(
    sel: np.ndarray, chunk_first_col: np.ndarray, gap_chunks: int = 0
) -> List[Tuple[int, int]]:
    """Column ranges [c0, c1) aligned to chunk boundaries that cover ``sel`` (ascending). Chunks that touch (or are at most
    ``gap_chunks`` chunks apart) share a run."""
    if len(sel) == 0:
        return []
    ch = np.searchsorted(chunk_first_col, sel, side="right") - 1
    uniq = np.unique(ch)
    runs: List[List[int]] = []
    for c in map(int, uniq):
        if runs and c <= runs[-1][1] + 1 + gap_chunks:
            runs[-1][1] = c
        else:
            runs.append([c, c])
    return [(int(chunk_first_col[a]), int(chunk_first_col[b + 1])) for a, b in runs]


def _open_member(
    src: _Source, mref: MemberRef, *, whole: Optional[Any] = None, first: Optional[Any] = None
):
    """Open a pz2 member from a whole-member buffer, or from its first bytes (the binding fetches what the prefix lacks)."""
    pz = _native()
    if whole is not None:
        return pz.Member(whole)
    if first is None:
        first = src.read(mref.off, min(mref.len, PREFIX_HINT))
    fetch = lambda off, ln: src.read(mref.off + off, min(ln, mref.len - off))  # noqa: E731
    return pz.Member(first, fetch)


def _decode_part(
    member, c_lo: int, c_hi: int, sel: np.ndarray, gene_map: np.ndarray, n_genes: int, threads: int
) -> _Part:
    """Decode columns [c_lo, c_hi), keep ``sel`` (absolute, ascending, inside the range), aggregate to genes."""
    if n_genes == 0:
        return _Part(
            np.zeros(len(sel) + 1, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            0,
        )
    rel = (sel - c_lo).astype(np.uint32) if len(sel) != (c_hi - c_lo) else None
    r = member.decode(
        c_lo, c_hi, mode="gene", threads=threads, cols=rel, gene_map=gene_map, n_genes=n_genes
    )
    return _Part(r["indptr"], r["indices"], r["data"], n_genes)


def _decode_feature_part(
    member, c_lo: int, c_hi: int, sel: np.ndarray, n_rows: int, threads: int
) -> _Part:
    """Decode columns [c_lo, c_hi) of a feature-level matrix (junctions, V(D)J segments, ...) in the legacy row order, keep
    ``sel``; values become int32 (counts) or float32."""
    rel = (sel - c_lo).astype(np.uint32) if len(sel) != (c_hi - c_lo) else None
    r = member.decode(c_lo, c_hi, mode="canonical", threads=threads, cols=rel)
    data = r["data"]
    data = data.astype(np.float32 if data.dtype.kind == "f" else np.int32, copy=False)
    return _Part(r["indptr"], r["indices"], data, n_rows)


def _concat_parts(parts: List[_Part]) -> _Part:
    if len(parts) == 1:
        return parts[0]
    n_genes = parts[0].n_genes
    nnz = sum(int(p.indptr[-1]) for p in parts)
    ncell = sum(p.n_cells for p in parts)
    indptr = np.empty(ncell + 1, dtype=np.int64 if nnz >= 2**31 else np.int32)
    indices = np.empty(nnz, dtype=np.int32)
    data = np.empty(nnz, dtype=parts[0].data.dtype)
    indptr[0] = 0
    c = z = 0
    for p in parts:
        k = p.n_cells
        z_end = z + int(p.indptr[-1])
        indptr[c + 1 : c + k + 1] = p.indptr[1:] + z
        indices[z:z_end] = p.indices
        data[z:z_end] = p.data
        c += k
        z = z_end
    return _Part(indptr, indices, data, n_genes)


def _sample_columns(cells_buf, resolver: _PackResolver, want: Optional[Sequence[str]]):
    """The opened cells table and the wanted columns (``None``: every column, in stored order)."""
    rd = _open_cells(cells_buf, resolver)
    names = rd.names if want is None else [n for n in want if n in rd.entries]
    return rd, {n: rd.column(n) for n in names}


def pk_names_junctions(table, idx: np.ndarray, local) -> List[str]:
    from .junctions import decode_local, row_names

    return row_names(table, idx, decode_local(local) if local is not None else None)  # type: ignore[arg-type]


def _member_row_names(study: "Study", mem, hdr: dict, local=None) -> List[str]:
    """Row names of a feature-level matrix: inline, a vocabulary pack, or a subset of one."""
    kind = hdr["row_names_kind"]
    if kind == "inline":
        return list(mem.row_names()["names"])
    pk = study._resolver.get(hdr["row_names_id"])
    if kind == "pack":
        return list(pk.names())
    idx = np.asarray(mem.row_names()["pack_index"], dtype=np.int64)
    from .junctions import LOCAL_BASE, JunctionTable

    if isinstance(
        pk, JunctionTable
    ):  # rows are junction ids; ids >= LOCAL_BASE are the sample's own junctions
        if local is None and (idx >= LOCAL_BASE).any():
            raise S1Error(
                "junction rows refer to the sample's local junction list, which was not read"
            )
        return pk_names_junctions(pk, idx, local)
    return list(pk.names_at(idx))


def _read_sample(
    study: Study,
    sm: SampleRef,
    *,
    sel_fn: Callable[[Any], np.ndarray],
    want_cols: Optional[Sequence[str]],
    keep_map: Optional[np.ndarray],
    n_genes: int,
    threads: int,
    want_exon: bool = True,
    want_intron: bool = True,
    members: Optional[Sequence[str]] = None,
    parallel_parts: bool = False,
    whole_max: int = WHOLE_MAX_BYTES,
    verify: bool = False,
    src: Optional[_Source] = None,
    io: Optional[T.IOBudget] = None,
) -> _SampleData:
    """Fetch and decode what one sample contributes.

    ``sel_fn(cells_reader) -> ascending int array`` of the matrix columns to keep (e.g. the called cells). ``members`` names
    the matrix members to fetch (default: the exon matrix, plus the intron matrix with ``want_intron``); only those members'
    byte ranges (or, for large samples, their chunk runs that cover the selected cells) are read. A sample that has none of
    them is skipped; a requested member it lacks is simply absent from the result."""
    own_src = src is None
    src = src or study.source_for(sm, io)
    cells_only = members is not None and len(members) == 0
    if members is None:
        members = ([EXON] if want_exon else []) + ([INTRON] if want_intron else [])
    wanted_all = list(dict.fromkeys(members))
    wanted = [n for n in wanted_all if n not in STORED_MEMBERS]
    stored_wanted = [n for n in wanted_all if n in STORED_MEMBERS and _member_has_data(sm, n)]
    try:
        cm = sm.member(CELLS)
        if cm is None:
            raise S1Error(f"{sm.gsm}: the sample object has no cells table")

        def skip(reason: str, n: int = 0, sel: Optional[np.ndarray] = None) -> _SampleData:
            empty = np.zeros(0, np.int64) if sel is None else sel
            return _SampleData(sm.gsm, empty, {}, None, None, n, skipped=reason)

        em = sm.member(EXON)
        if EXON in wanted and (em is None or em.len == 0):
            return skip(f"{EXON} is missing")
        present = [n for n in wanted if n == EXON or _member_has_data(sm, n)]
        if not present and SPATIAL_POS not in stored_wanted and not cells_only:
            return skip(
                f"{wanted_all[0]} is missing"
                if len(wanted_all) == 1
                else f"none of {wanted_all} is present"
            )
        refs = {n: sm.members[n] for n in present}
        total = cm.len + sum(r.len for r in refs.values())
        whole = src.local or total <= whole_max
        bufs: Dict[str, Any] = {}
        prefixes: Dict[str, Any] = {}
        names = [CELLS] + present
        if whole:
            bl = src.read_ranges(
                [(sm.members[n].off, sm.members[n].len) for n in names],
                parallel=parallel_parts,
                gap=MEMBER_GAP,
            )
            bufs = dict(zip(names, bl))
            cbuf = bufs[CELLS]
        else:
            # phase 1: the cells table and the prefix (header, chunk index, tables, rows) of each matrix, concurrently
            bl = src.read_ranges(
                [
                    (
                        sm.members[n].off,
                        min(sm.members[n].len, PREFIX_HINT) if n != CELLS else sm.members[n].len,
                    )
                    for n in names
                ],
                parallel=True,
                gap=PARTIAL_GAP,
            )
            prefixes = dict(zip(names, bl))
            cbuf = prefixes[CELLS]
        rd, cols = _sample_columns(cbuf, study._resolver, want_cols)
        n_rows = rd.n_rows
        if n_rows == 0:
            return skip("count matrix has 0 cells")
        sel = np.asarray(sel_fn(rd), dtype=np.int64)
        if len(sel) == 0:
            return skip("0 cells called", n_rows, sel)
        if len(sel) and (
            sel[0] < 0 or sel[-1] >= n_rows or (len(sel) > 1 and not (np.diff(sel) > 0).all())
        ):
            raise S1Error(f"{sm.gsm}: column selection must be ascending and inside the matrix")
        all_barcodes = cols.get("barcode")
        cols = {
            k: (v[sel] if isinstance(v, np.ndarray) else np.asarray(v, dtype=object)[sel])
            for k, v in cols.items()
        }

        parts: Dict[str, Optional[_Part]] = {EXON: None, INTRON: None, AMBIENT: None}
        features: Dict[str, Tuple[_Part, List[str]]] = {}
        spatial, spatial_summary = None, None
        if stored_wanted:
            blobs = {n: _stored_bytes(src, sm.members[n]) for n in stored_wanted}
            if SPATIAL_POS in blobs:
                spatial = _parse_positions(sm.gsm, blobs[SPATIAL_POS], all_barcodes, n_rows, sel)
            if SPATIAL_SUM in blobs:
                spatial_summary = json.loads(blobs[SPATIAL_SUM].decode("utf-8"))
        live = [(n, r) for n, r in refs.items() if r.len]
        if whole:
            opened = [(r, n, _open_member(src, r, whole=bufs[n])) for n, r in live]
        else:
            # a prefix that stops short of a member's chunk index is topped up while opening: open the members together
            def op(nr):
                mem = _open_member(src, nr[1], first=prefixes[nr[0]])
                mem.chunk_index()
                return nr[1], nr[0], mem

            if len(live) > 1 and src.io is not None and src.io.n > 1:
                with ThreadPoolExecutor(len(live), thread_name_prefix="singlet-open") as ex:
                    opened = list(ex.map(op, live))
            else:
                opened = [op(nr) for nr in live]
        # phase 2 (partial plans): the chunk runs that cover the wanted cells, all matrices at once
        run_bufs: Dict[Tuple[str, int], Any] = {}
        plans: Dict[str, Any] = {}
        if not whole:
            want: List[Tuple[int, int]] = []
            owners: List[Tuple[str, int]] = []
            for mref, name, mem in opened:
                first_col = mem.chunk_index()[:, 2].astype(np.int64)
                runs = _runs(sel, first_col)
                pl = [mem.plan(a, b) for a, b in runs]
                plans[name] = (runs, pl)
                for k, p in enumerate(pl):
                    if mem.has(
                        p["byte_off"], p["byte_len"]
                    ):  # already inside the prefix read (small members)
                        continue
                    want.append((mref.off + p["byte_off"], p["byte_len"]))
                    owners.append((name, k))
            got = src.read_ranges(want, parallel=True, gap=PARTIAL_GAP) if want else []
            for (name, k), buf in zip(owners, got):
                run_bufs[(name, k)] = buf
        for mref, name, mem in opened:
            hdr = mem.header
            if hdr["n"] != n_rows:
                raise S1Error(
                    f"{sm.gsm}: {name} has {hdr['n']} columns, the cells table has {n_rows}"
                )
            if hdr["m"] == 0:
                continue
            if mref.digest and hdr["digest"] != str(mref.digest).lower():
                raise S1Error(
                    f"{sm.gsm}: {name} header digest {hdr['digest']} != manifest {mref.digest}"
                )
            gene_level = name in GENE_MEMBERS
            gmap = _member_gene_map(study, mem, hdr, keep_map) if gene_level else None
            if gene_level and gmap is None:
                continue
            m_rows = int(hdr["m"])

            def dec(a: int, b: int, s: np.ndarray, mem=mem, gmap=gmap, m_rows=m_rows) -> _Part:
                if gmap is not None:
                    return _decode_part(mem, a, b, s, gmap, n_genes, threads)
                return _decode_feature_part(mem, a, b, s, m_rows, threads)

            part: Optional[_Part]
            if whole:
                part = dec(0, int(sel[-1]) + 1, sel)
            else:
                runs, pl = plans[name]
                pieces = []
                for k, ((a, b), p) in enumerate(zip(runs, pl)):
                    if (name, k) in run_bufs:
                        mem.add_range(p["byte_off"], run_bufs[(name, k)])
                    pieces.append(dec(a, b, sel[(sel >= a) & (sel < b)]))
                part = _concat_parts(pieces) if pieces else None
            if gene_level:
                parts[name] = part
            elif part is not None:
                local = None
                lref = sm.members.get(
                    name + ".local"
                )  # junction rows stored as table ids: the sample's own junctions
                if hdr["row_names_kind"] == "pack_subset" and lref is not None and lref.len:
                    local = bytes(src.read(lref.off, lref.len))
                    if lref.kind == 3:  # stored zstd
                        from .util import zstd_decompress

                        local = zstd_decompress(local)
                features[name] = (part, _member_row_names(study, mem, hdr, local))
            if verify:
                _verify_matrix(study, sm, name, mref, mem, hdr)
            del mem, dec
        return _SampleData(
            sm.gsm,
            sel,
            cols,
            parts[EXON],
            parts[INTRON],
            n_rows,
            features=features,
            spatial=spatial,
            spatial_summary=spatial_summary,
            ambient=parts[AMBIENT],
        )
    finally:
        if own_src:
            src.close()


def _stored_bytes(src: _Source, mref: MemberRef) -> bytes:
    """The legacy bytes of a stored member: kind 3 is zstd, kind 5 is as written."""
    buf = bytes(src.read(mref.off, mref.len))
    if mref.kind == 3:
        from .util import zstd_decompress

        buf = zstd_decompress(buf)
    return buf


def _parse_positions(
    gsm: str, blob: bytes, barcodes, n_rows: int, sel: np.ndarray
) -> Dict[str, np.ndarray]:
    """``spatial_positions.tsv`` -> columns restricted to ``sel``: ``array_row``, ``array_col`` (float, NaN where missing),
    ``in_tissue`` (bool). Rows are matched to the cells table by barcode: objects written with one row per cells-table column
    match one to one, older ones list every slide spot (more rows than cells); a cell without a row gets NaN and
    ``in_tissue`` False. Without a barcode column the rows must be the cells-table columns in order."""
    lines = blob.decode("utf-8").rstrip("\n").split("\n")
    head = lines[0].rstrip("\r").split("\t")
    rows = [ln.rstrip("\r").split("\t") for ln in lines[1:]]
    for need in ("array_row", "array_col", "in_tissue"):
        if need not in head:
            raise S1Error(f"{gsm}: {SPATIAL_POS} has no {need!r} column (has {head})")
    take: Optional[np.ndarray] = None  # row index per cells-table column (-1: none)
    if barcodes is not None and "barcode" in head:
        bi = head.index("barcode")
        where = {r[bi]: k for k, r in enumerate(rows)}
        take = np.array([where.get(str(b), -1) for b in barcodes], dtype=np.int64)
    elif len(rows) != n_rows:
        raise S1Error(f"{gsm}: {SPATIAL_POS} has {len(rows)} rows, the cells table has {n_rows}")

    def col(name: str) -> List[str]:
        j = head.index(name)
        return [r[j] if j < len(r) else "NA" for r in rows]

    def num(name: str) -> np.ndarray:
        v = np.array(
            [float(x) if x not in ("", "NA", "nan", "NaN") else np.nan for x in col(name)],
            dtype=np.float64,
        )
        if take is not None:
            v = np.where(take >= 0, v[np.maximum(take, 0)] if len(v) else np.nan, np.nan)
        return v[sel]

    tissue = np.array(
        [v.strip().lower() in ("1", "true", "t", "yes") for v in col("in_tissue")], dtype=bool
    )
    if take is not None:
        tissue = (take >= 0) & (tissue[np.maximum(take, 0)] if len(tissue) else False)
    return {"array_row": num("array_row"), "array_col": num("array_col"), "in_tissue": tissue[sel]}


def _member_gene_map(
    study: Study, mem, hdr: dict, keep_map: Optional[np.ndarray]
) -> Optional[np.ndarray]:
    kind = hdr["row_names_kind"]
    m = hdr["m"]
    if kind == "pack":
        pack = hdr["row_names_id"]
        gm = study._gene_map(pack, keep_map)
        if len(gm) != m:
            raise S1Error(f"vocabulary pack {pack} has {len(gm)} rows, the matrix has {m}")
        return gm
    if kind == "pack_subset":
        info = mem.row_names()
        idx = np.asarray(info["pack_index"], dtype=np.int64)
        return study._gene_map(
            info["pack_id"], keep_map, subset=idx, key_extra=hashlib.md5(idx.tobytes()).hexdigest()
        )
    # inline names: map by the gene id before the first underscore (the legacy rule)
    info = mem.row_names()
    names = info["names"]
    study_ids, _ = study.gene_table()
    gidx = {g: i for i, g in enumerate(study_ids.tolist())}
    gm = np.array([gidx.get(n.split("_")[0], -1) for n in names], dtype=np.int32)
    if keep_map is not None:
        gm = np.where(gm >= 0, keep_map[np.maximum(gm, 0)], -1).astype(np.int32)
    return gm


def _verify_matrix(study: Study, sm: SampleRef, name: str, mref: MemberRef, mem, hdr: dict) -> None:
    """Recompute the canonical digest of the full matrix and compare with the manifest (slow: full decode + name hashing)."""
    pz = _native()
    if hdr["row_names_kind"] != "pack" or hdr["col_names_kind"] not in ("cells", "pack"):
        return
    r = mem.decode(mode="canonical", threads=0, dtype="native")
    rows = study._resolver.get(hdr["row_names_id"]).names()
    rd = _open_cells(
        study.source_for(sm).read(sm.members[CELLS].off, sm.members[CELLS].len), study._resolver
    )
    cols = rd.column("barcode")
    d = pz.digest(
        r["indptr"],
        r["indices"],
        r["data"],
        hdr["m"],
        hdr["n"],
        value_type=hdr["value_type"],
        row_names=rows,
        col_names=cols,
        kv=mem.kv(),
    )
    want = str(mref.digest).lower() if mref.digest else hdr["digest"]
    if d.hex() != want:
        raise S1Error(f"{sm.gsm}: {name}: canonical digest {d.hex()} != {want}")


# ================================================================================================================= study -> AnnData
_OBS_STUDY_COLS = (
    "organism",
    "protocol",
    "protocol_name",
    "sample_source",
    "sample_characteristics",
    "qc_flag",
    "reference_build",
)


def _gene_keep(study: Study, genes: Optional[Sequence[str]], gsms: Sequence[str] = ()):
    """-> (keep_map int32 or None, n_genes, var_ids, var_names) for the requested genes (None = all). Ribosomal rows stay only when
    one of the samples ``gsms`` was counted against them."""
    ids, names = study.gene_table()
    keep = np.ones(len(ids), dtype=bool)
    ribo = RB.rows(ids)
    if len(gsms) and ribo.any():
        have = {
            g
            for pk in {study.sample_pack(s) for s in gsms}
            for g in study._resolver.ribosomal(pk)[0]
        }
        keep = ~ribo | np.array([g in have for g in ids.tolist()], dtype=bool)
    if genes is None and keep.all():
        return None, len(ids), ids, names
    if genes is not None:
        from singlet._loader import _gene_keep_mask

        keep = keep & _gene_keep_mask([str(x) for x in ids], [str(x) for x in names], genes)
    if not keep.any():
        return np.full(len(ids), -1, dtype=np.int32), 0, ids[:0], names[:0]
    new = np.cumsum(keep).astype(np.int32) - 1
    kmap = np.where(keep, new, -1).astype(np.int32)
    return kmap, int(keep.sum()), ids[keep], names[keep]


def _gene_axis(
    study: Study, genes: Optional[Sequence[str]], mods: Sequence[str], gsms: Sequence[str] = ()
):
    """``_gene_keep`` when a gene-level modality is asked for; otherwise no gene axis (no pack is needed)."""
    if any(MODALITIES[k].slot != "obsm" for k in mods):
        return _gene_keep(study, genes, gsms)
    empty = np.array([], dtype=object)
    return None, 0, empty, empty


def _sample_obs_value(meta: dict, key: str, default=""):
    v = meta.get(key, default)
    return default if v is None else v


#: GEO sample metadata repeated on every cell of the sample (after the per-cell columns)
GEO_OBS_COLUMNS = (
    "organism",
    "protocol",
    "protocol_name",
    "sample_source",
    "sample_characteristics",
    "qc_flag",
    "reference_build",
)


def _geo_obs(info: dict, n: int) -> Dict[str, np.ndarray]:
    d = {c: np.full(n, str(_sample_obs_value(info, c)), dtype=object) for c in GEO_OBS_COLUMNS}
    try:
        nc = int(info.get("n_cells", n))
    except (TypeError, ValueError):
        nc = n
    d["n_cells_sample"] = np.full(n, nc, dtype=np.int64)
    return d


def _select_samples(
    study: Study, samples: Optional[Sequence[str]], obs_filter: Optional[dict]
) -> List[str]:
    gsms = list(study.gsm_ids) if samples is None else [str(s).strip().upper() for s in samples]
    missing = [g for g in gsms if g not in study.samples]
    if missing:
        raise KeyError(
            f"sample(s) {missing[:5]} not in {study.gse} (has {len(study.samples)}: {study.gsm_ids[:5]}...)"
        )
    if obs_filter:
        meta = study.study_meta.get("gsm_meta", {})
        keep = []
        for g in gsms:
            gm = meta.get(g, {})
            ok = True
            for col, val in obs_filter.items():
                if col == "gsm_id":
                    cur = g
                elif col in _OBS_STUDY_COLS:
                    cur = gm.get(col, "")
                elif col == "n_cells_sample":
                    cur = gm.get("n_cells", None)
                else:
                    ok = True  # a per-cell column: decided after loading
                    continue
                ok = ok and ((cur in val) if isinstance(val, list) else (cur == val))
            if ok:
                keep.append(g)
        gsms = keep
    return gsms


def _cell_order(cols: Dict[str, Any], sel: np.ndarray, order: str) -> Optional[np.ndarray]:
    """Permutation of the selected cells for the requested ``order`` (None = keep matrix column order)."""
    if order == "column" or len(sel) < 2:
        return None
    bc = cols.get("barcode")
    if order == "barcode" or order == "legacy":
        if bc is None:
            return None
        if order == "legacy":
            if "cc_pos" in cols:
                return np.argsort(np.asarray(cols["cc_pos"]), kind="stable")
            if "cc_listed" in cols or "cc_pvalue" in cols:
                return None  # emptydrops writes ascending column order
        return np.argsort(np.asarray(bc, dtype=object), kind="stable")
    raise ValueError("cell_order must be 'legacy', 'barcode' or 'column'")


def _vstack_parts(mats: List[_Part], n_genes: int, perms: List[Optional[np.ndarray]]) -> "Any":
    """Stack per-sample CSR parts into one CSR (rows permuted per sample when asked), allocating the result once."""
    import scipy.sparse as sp

    nnz = sum(int(p.indptr[-1]) for p in mats)
    ncell = sum(p.n_cells for p in mats)
    indptr = np.empty(ncell + 1, dtype=np.int64 if nnz >= 2**31 else np.int32)
    indices = np.empty(nnz, dtype=np.int32)
    data = np.empty(nnz, dtype=mats[0].data.dtype if mats else np.int32)
    indptr[0] = 0
    c = z = 0
    for p, perm in zip(mats, perms):
        k = p.n_cells
        pn = int(p.indptr[-1])
        if perm is None:
            indptr[c + 1 : c + k + 1] = p.indptr[1:] + z
            indices[z : z + pn] = p.indices
            data[z : z + pn] = p.data
        else:
            lens = np.diff(p.indptr)[perm]
            indptr[c + 1 : c + k + 1] = np.cumsum(lens) + z
            # gather rows in the new order
            starts = p.indptr[:-1][perm]
            tot = int(lens.sum())
            if tot:
                row_of = np.repeat(np.arange(k), lens)
                off_in_row = np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens)
                src = starts[row_of] + off_in_row
                indices[z : z + tot] = p.indices[src]
                data[z : z + tot] = p.data[src]
        c += k
        z += pn
    m = sp.csr_matrix((data, indices, indptr), shape=(ncell, n_genes), copy=False)
    m.has_sorted_indices = True
    m.has_canonical_format = True
    return m


def _empty_part(n_cells: int, n_cols: int, dtype=np.int32) -> _Part:
    return _Part(
        np.zeros(n_cells + 1, dtype=np.int32), np.zeros(0, np.int32), np.zeros(0, dtype), n_cols
    )


def _psi_part(part: _Part, names: List[str]) -> Tuple[_Part, List[str]]:
    """True PSI (float32) of a cells x junctions part, per cell, over the junction events of ``names`` (recipes_psi)."""
    from .recipes_ctx import Matrix
    from .recipes_psi import compute_psi

    m = Matrix(
        part.indptr.astype(np.int64),
        part.indices.astype(np.int64),
        part.data,
        (part.n_genes, part.n_cells),
        list(names),
        None,
        None,
    )
    indptr, rows, psi, _ = compute_psi(m)
    return _Part(indptr, rows.astype(np.int32), psi.astype(np.float32), part.n_genes), names


def _feature_matrix(
    ok: List[_SampleData],
    perms: List[Optional[np.ndarray]],
    member: str,
    transform: Optional[Callable[[_Part, List[str]], Tuple[_Part, List[str]]]] = None,
):
    """cells x features CSR of one feature-level member over the samples, on the union of their feature names (first-seen
    order), the names, and the samples that lack the member (their rows are empty)."""
    import scipy.sparse as sp

    union: Dict[str, int] = {}
    staged: List[Optional[Tuple[_Part, np.ndarray]]] = []
    missing = []
    for r in ok:
        fp = r.features.get(member)
        if fp is None:
            missing.append(r.gsm)
            staged.append(None)
            continue
        part, names = transform(*fp) if transform is not None else fp
        remap = np.fromiter(
            (union.setdefault(n, len(union)) for n in names), dtype=np.int64, count=len(names)
        )
        staged.append((part, remap))
    n_feat = len(union)
    dtype = next((x[0].data.dtype for x in staged if x is not None), np.dtype(np.int32))
    blocks = []
    for r, x, perm in zip(ok, staged, perms):
        if x is None:
            blocks.append(sp.csr_matrix((len(r.sel), n_feat), dtype=dtype))
            continue
        part, remap = x
        m = sp.csr_matrix(
            (part.data, remap[part.indices.astype(np.int64)], part.indptr),
            shape=(part.n_cells, n_feat),
        )
        m.sum_duplicates()  # sorts the column indices again after the remap
        blocks.append(m[perm] if perm is not None else m)
    X = sp.vstack(blocks, format="csr") if len(blocks) > 1 else blocks[0].tocsr()
    return X, np.array(list(union), dtype=object), missing


def _build_anndata(
    ok: List[_SampleData],
    perms: List[Optional[np.ndarray]],
    mods: Sequence[str],
    obs,
    n_genes: int,
    var_ids: np.ndarray,
    var_names: np.ndarray,
    *,
    explicit: bool,
    verbose: bool = False,
    study: Optional["Study"] = None,
    spatial_images: Sequence[str] = ("lowres", "hires"),
):
    """One AnnData from the per-sample reads: ``counts`` -> X, ``spliced`` / ``unspliced`` -> layers, the feature-level
    modalities -> obsm (cells x features CSR; feature names in ``uns["obsm_features"][name]``). Without ``counts`` X is None;
    without any gene-level modality var is empty."""
    import anndata as ad
    import pandas as pd

    gene_mods = [k for k in mods if MODALITIES[k].slot != "obsm"]
    X = None
    if "counts" in mods:
        xs: List[_Part] = []
        for r in ok:
            a, b = r.spliced, r.unspliced
            if a is not None and b is not None:
                xm = a.csr() + b.csr()
                xs.append(
                    _Part(xm.indptr, xm.indices, xm.data.astype(np.int32, copy=False), n_genes)
                )
            elif a is not None or b is not None:
                xs.append(a if a is not None else b)  # type: ignore[arg-type]
            else:
                xs.append(_empty_part(len(r.sel), n_genes))
        X = _vstack_parts(xs, n_genes, perms)
        xs.clear()
    if gene_mods:
        var = pd.DataFrame(
            {"gene_name": var_names.astype(object)},
            index=pd.Index(var_ids.astype(object), name="gene_id"),
        )
    else:
        var = pd.DataFrame(index=pd.Index([], dtype=object, name="gene_id"))
    adata = ad.AnnData(X=X, obs=obs, var=var)
    for lname, attr in (
        ("spliced", "spliced"),
        ("unspliced", "unspliced"),
        ("ambient_corrected", "ambient"),
    ):
        if lname not in mods:
            continue
        plist = [getattr(r, attr) for r in ok]
        if all(p is not None for p in plist):
            adata.layers[lname] = _vstack_parts(plist, n_genes, perms)  # type: ignore[arg-type]
            continue
        lacking = [r.gsm for r, p in zip(ok, plist) if p is None]
        if explicit:
            warnings.warn(
                f"layer {lname!r} omitted: {lacking} have no {MODALITIES[lname].members[0]}",
                UserWarning,
                stacklevel=4,
            )
        elif verbose:
            print(f"  [singlet.s1] {lname} layer unavailable for some samples; skipped")
    names_out: Dict[str, np.ndarray] = {}
    if "spatial" in mods:
        _attach_spatial(adata, ok, perms, explicit, study, spatial_images)
    for k in mods:
        spec = MODALITIES[k]
        if spec.slot != "obsm" or k == "spatial":
            continue
        mat, names, missing = _feature_matrix(
            ok, perms, spec.members[0], _psi_part if k == "psi" else None
        )
        if missing:
            warnings.warn(
                f"{k}: {missing} have no {spec.members[0]}; their rows of obsm[{k!r}] are empty",
                UserWarning,
                stacklevel=4,
            )
        adata.obsm[k] = mat
        names_out[k] = names
    if names_out:
        adata.uns["obsm_features"] = names_out
    return adata


def _attach_spatial(
    adata,
    ok: List[_SampleData],
    perms,
    explicit: bool,
    study: Optional["Study"] = None,
    spatial_images: Sequence[str] = ("lowres", "hires"),
) -> None:
    """``spatial`` modality, in the Squidpy / Scanpy layout (docs/format-s1.md section 14.2).

    ``obsm["spatial"]`` is (x, y) in full-resolution pixels from the authors' Space Ranger positions when the sample's spatial link
    has them (NaN for spots they lack), else (array_col, array_row); ``obsm["spatial_grid"]`` is always (array_col, array_row).
    ``obs``: ``library_id`` (the GSM), ``in_tissue`` (the authors' flag where matched, else singlet's call), ``in_tissue_source``,
    ``array_row``, ``array_col``. ``uns["spatial"][gsm]`` = ``{"images", "scalefactors", "metadata"}``; the sample's
    ``spatial_summary.json`` is ``metadata["singlet_summary"]``. The link is ``sample["spatial"]`` of the manifest, else the study
    index ``s1/sp/<GSE>.json``."""
    missing = [r.gsm for r in ok if r.spatial is None]
    if missing and explicit:
        warnings.warn(
            f"spatial: {missing} have no {SPATIAL_POS}; their rows of obsm['spatial'] are NaN",
            UserWarning,
            stacklevel=4,
        )
    SP = _spatial_files()
    transport = study.transport if study is not None else None
    cache_dir = cache_root() / "sp"
    index = None
    if transport is not None and any(
        r.spatial is not None and not isinstance(study.samples[r.gsm].raw.get("spatial"), dict)
        for r in ok
    ):
        index = SP.study_index(transport, study.gse, cache_dir)
    images = tuple(spatial_images or ())

    def one(r: _SampleData):
        if r.spatial is None:
            return None
        grid = np.column_stack([r.spatial["array_col"], r.spatial["array_row"]])
        link = SP.link_for(study.samples[r.gsm].raw, index, r.gsm) if study is not None else None
        return SP.sample_layout(
            r.gsm,
            link,
            np.asarray(r.cols["barcode"], dtype=object),
            grid,
            r.spatial["in_tissue"],
            r.spatial_summary,
            transport,
            cache_dir,
            images,
        )

    todo = [r for r in ok if r.spatial is not None]
    if len(todo) > 1 and transport is not None and not transport.is_local():
        with ThreadPoolExecutor(min(4, len(todo)), thread_name_prefix="singlet-spatial") as ex:
            laid = dict(zip([r.gsm for r in todo], ex.map(one, todo)))
    else:
        laid = {r.gsm: one(r) for r in todo}

    def cat(get, dtype, fill, width=None) -> np.ndarray:
        blocks = []
        for r, perm in zip(ok, perms):
            n = len(r.sel)
            lo = laid.get(r.gsm)
            if lo is None:
                shape = (n,) if width is None else (n, width)
                v = np.full(shape, fill, dtype=dtype)
            else:
                v = get(r, lo)
            blocks.append(v[perm] if perm is not None else v)
        if blocks:
            return np.concatenate(blocks)
        return np.zeros((0,) if width is None else (0, width), dtype=dtype)

    row = cat(lambda r, lo: r.spatial["array_row"], np.float64, np.nan)
    col = cat(lambda r, lo: r.spatial["array_col"], np.float64, np.nan)
    lib = [np.full(len(r.sel), r.gsm, dtype=object) for r in ok]
    lib = [v[p] if p is not None else v for v, p in zip(lib, perms)]
    adata.obs["library_id"] = np.concatenate(lib) if lib else np.zeros(0, dtype=object)
    adata.obs["in_tissue"] = cat(lambda r, lo: lo["in_tissue"], bool, False)
    adata.obs["in_tissue_source"] = cat(lambda r, lo: lo["in_tissue_source"], object, "").astype(
        object
    )
    adata.obs["array_row"] = row.astype(np.int64) if not np.isnan(row).any() else row
    adata.obs["array_col"] = col.astype(np.int64) if not np.isnan(col).any() else col
    adata.obsm["spatial_grid"] = np.column_stack([col, row]).astype(np.float64)
    adata.obsm["spatial"] = cat(lambda r, lo: lo["xy"], np.float64, np.nan, 2).astype(np.float64)
    uns = {g: lo["uns"] for g, lo in laid.items()}
    if uns:
        adata.uns["spatial"] = uns


def modality_anndata(adata, name: str):
    """A feature-level modality of a .s1 AnnData (``obsm[name]``, e.g. ``"splice_junctions"``) as its own AnnData: the same
    cells (obs), the modality's features as var."""
    import anndata as ad
    import pandas as pd

    k = _MODALITY_ALIASES.get(name, name)
    if k not in adata.obsm:
        raise KeyError(f"{name!r} is not in obsm; this AnnData has {list(adata.obsm.keys())}")
    names = (adata.uns.get("obsm_features") or {}).get(k)
    var = None if names is None else pd.DataFrame(index=pd.Index([str(x) for x in names]))
    x = adata.obsm[k]
    if hasattr(x, "to_numpy"):
        if k == "receptors":
            raise KeyError("receptors is a table: use adata.obsm['receptors'] and the obs columns")
        x = x.to_numpy()
    out = ad.AnnData(X=x, obs=adata.obs.copy(), var=var)
    out.uns["modality"] = k
    return out


def _study_to_anndata(
    study: Study,
    samples: Optional[Sequence[str]] = None,
    *,
    genes: Optional[Sequence[str]] = None,
    obs_filter: Optional[dict] = None,
    layers: bool = True,
    modalities: Union[None, str, Sequence[str]] = None,
    cell_order: str = "legacy",
    concurrency: Optional[int] = None,
    threads: Optional[int] = None,
    io_threads: Union[None, int, str, T.IOBudget] = None,
    verify: Optional[bool] = None,
    whole_max: int = WHOLE_MAX_BYTES,
    verbose: bool = False,
    cell_type_level: int = L.CELL_TYPE_LEVEL,
    cell_type_min_score: float = L.CELL_TYPE_MIN_SCORE,
    include_unvalidated: bool = False,
    sample_facts: bool = True,
    spatial_images: Sequence[str] = ("lowres", "hires"),
) -> "anndata.AnnData":
    """AnnData of the called cells; ``obs`` carries the per-cell labels, cell calls and QC columns of the cells table
    (:mod:`singlet.s1.labels`: ``cell_type`` at level <= ``cell_type_level`` with path score >= ``cell_type_min_score``;
    ``qc_doublet_score`` only with ``include_unvalidated``), then the GEO sample metadata, then the structured sample facts of
    :mod:`singlet.s1.sample_facts` (``tissue_type``, ``cell_line``, ``tumor_sample_type``, ``disease``, ``donor_status``, ...; read
    from the study API, so only for a study read over HTTP and not with ``sample_facts=False`` or ``$SINGLET_OFFLINE``). ``layers``
    holds ``spliced`` and ``unspliced``; anndata 0.13 and newer also list ``X`` itself under the key ``None``.

    Samples with ``spatial_positions.tsv`` (Visium) also return the ``spatial`` modality when ``modalities`` is not given, in
    the Squidpy / Scanpy layout (see :data:`MODALITIES`). ``spatial_images`` names the tissue images to download and put in
    ``uns["spatial"][gsm]["images"]`` (``"lowres"``, ``"hires"``; an empty tuple loads none)."""
    lone = _split_lone(study, samples)
    if lone:
        io = study.io_budget(io_threads)
        out = _lone_anndata(
            study, lone, modalities, io, study.sample_threads(concurrency, io, len(lone))
        )
        return _apply_obs_filter(out, obs_filter) if obs_filter else out
    mods = normalize_modalities(modalities, layers=layers)
    gsms = _select_samples(study, samples, obs_filter)
    if not gsms:
        raise KeyError(f"no sample of {study.gse} matches the request")
    if (
        modalities is None and "spatial" not in mods
    ):  # Visium samples return their spatial layout without being asked
        if any(_member_has_data(study.samples[g], SPATIAL_POS) for g in gsms):
            mods = tuple(k for k in MODALITIES if k in set(mods) | {"spatial"})
    if (
        modalities is not None
    ):  # the default degrades as before (no intron matrix: no unspliced layer)
        _check_modalities(study, gsms, mods)
    comp = _companion_mods(study, gsms, mods) if modalities is not None else ()
    all_mods, mods = mods, tuple(m for m in mods if m not in comp)
    members = _members_for(mods)
    kmap, n_genes, var_ids, var_names = _gene_axis(study, genes, mods, gsms)
    io = study.io_budget(io_threads)
    conc = study.sample_threads(concurrency, io, len(gsms))
    ncpu = os.cpu_count() or 4
    dec_threads = threads if threads is not None else max(1, ncpu // conc)
    do_verify = study.verify if verify is None else verify

    def work(g: str) -> _SampleData:
        sm = study.samples[g]
        return _read_sample(
            study,
            sm,
            sel_fn=lambda rd: np.flatnonzero(np.asarray(rd.column("called"), dtype=bool)),
            want_cols=None,
            keep_map=kmap,
            n_genes=n_genes,
            threads=dec_threads,
            members=members,
            parallel_parts=True,
            whole_max=whole_max,
            verify=do_verify,
            io=io,
        )

    t0 = time.time()
    if conc == 1:
        results = [work(g) for g in gsms]
    else:
        with ThreadPoolExecutor(conc, thread_name_prefix="singlet-sample") as ex:
            results = list(ex.map(work, gsms))
    if verbose:
        print(
            f"  [singlet.s1] fetched+decoded {len(gsms)} sample(s) in {time.time() - t0:.2f}s ({study.stats.requests} requests, {study.stats.bytes:,} bytes)"
        )

    skipped = []
    ok: List[_SampleData] = []
    for r in results:
        if r.skipped or (r.empty and mods):
            reason = r.skipped or "count matrix has no usable features"
            skipped.append({"gsm_id": r.gsm, "reason": reason})
            warnings.warn(f"{r.gsm} skipped: {reason} (in {study.gse})", UserWarning, stacklevel=3)
        else:
            ok.append(r)
    if not ok:
        reasons = "; ".join(f"{s['gsm_id']}: {s['reason']}" for s in skipped[:5])
        raise NoUsableSamples(
            f"{study.gse} has no usable samples: none of its {len(skipped)} sample(s) has a non-empty count matrix with called cells "
            f"({reasons}). See https://singlet.bio/study/{study.gse} for the study's current status.",
            skipped,
        )

    perms = [_cell_order(r.cols, r.sel, cell_order) for r in ok]
    gsm_meta = study.study_meta.get("gsm_meta", {})
    facts = SF.study_facts(study) if sample_facts else {}
    parts, index = [], []
    for r, perm in zip(ok, perms):
        n = len(r.sel)
        cols = r.cols if perm is None else {k: np.asarray(v)[perm] for k, v in r.cols.items()}
        bc = np.asarray(cols["barcode"], dtype=object)
        info = gsm_meta.get(r.gsm, {})
        d: Dict[str, Any] = {"gsm_id": np.full(n, r.gsm, dtype=object)}
        d.update(
            L.obs_columns(
                cols,
                n,
                cats=L.categories(study.samples[r.gsm].members),
                cell_type_level=cell_type_level,
                cell_type_min_score=cell_type_min_score,
                include_unvalidated=include_unvalidated,
            )
        )
        d.update(_geo_obs(info, n))
        if facts:
            d.update(SF.facts_obs(facts.get(r.gsm), n))
            SF.relabel_cell_lines(d, facts.get(r.gsm), n)
        parts.append(d)
        index.extend(f"{r.gsm}_{b}" for b in bc)
    import pandas as pd

    obs = L.to_frame(parts, index=pd.Index(index, dtype=object))
    adata = _build_anndata(
        ok,
        perms,
        mods,
        obs,
        n_genes,
        var_ids,
        var_names,
        explicit=modalities is not None,
        verbose=verbose,
        study=study,
        spatial_images=spatial_images,
    )
    if adata.n_vars:
        RB.mark(
            adata,
            np.concatenate([np.full(len(r.sel), study.ribosomal_measured(r.gsm)) for r in ok]),
            stacklevel=4,
        )
    _attach_companions(study, adata, [r.gsm for r in ok], comp, io, conc)
    _attach_uns(adata, study, [r.gsm for r in ok], skipped)
    adata.uns["singlet_s1"]["modalities"] = list(all_mods)
    if obs_filter:
        adata = _apply_obs_filter(adata, obs_filter)
    return adata


def _apply_obs_filter(adata, obs_filter: dict):
    mask = True
    for col, val in obs_filter.items():
        if col not in adata.obs.columns:
            raise KeyError(
                f"obs_filter column {col!r} not found. Available: {list(adata.obs.columns)}"
            )
        mask = mask & (
            adata.obs[col].isin(val) if isinstance(val, list) else (adata.obs[col] == val)
        )
    return adata[mask].copy()


def _attach_uns(adata, study: Study, gsms: List[str], skipped: list) -> None:
    import pandas as pd

    from singlet.bundle import _manifest_for_uns, _uns_safe

    adata.uns["study_meta"] = _uns_safe(study.study_meta)
    man = {
        "schema_version": "2.0",
        "gse_id": study.gse,
        "gsm_ids": list(gsms),
        "reference_build": study.reference_build,
        "n_gsms": len(gsms),
        "created_at": study.doc.get("created_at"),
        "singlet_version": (study.doc.get("pipeline") or {}).get("singlet_version")
        if isinstance(study.doc.get("pipeline"), dict)
        else None,
        "format": "singlet-s1",
        "rev": study.rev,
        "profile": "public",
    }
    adata.uns["manifest"] = _manifest_for_uns(man)
    adata.uns["singlet_bundle_path"] = study.transport.url(study.manifest_key)
    adata.uns["singlet_s1"] = {"gse": study.gse, "rev": study.rev, "base": study.transport.base}
    if skipped:
        adata.uns["skipped_samples"] = pd.DataFrame(skipped, columns=["gsm_id", "reason"])


# ================================================================================================================= cells()
def _eval_where(where, df):
    """Boolean mask over the rows of ``df`` from a pandas query string, a callable, or a dict {col: value | (lo, hi) | list}."""
    if where is None:
        return np.ones(len(df), dtype=bool)
    if callable(where):
        return np.asarray(where(df), dtype=bool)
    if isinstance(where, str):
        return np.asarray(df.eval(where), dtype=bool)
    if isinstance(where, dict):
        m = np.ones(len(df), dtype=bool)
        for col, cond in where.items():
            if col not in df.columns:
                raise KeyError(f"cells table has no column {col!r}; columns: {list(df.columns)}")
            v = df[col].to_numpy()
            if isinstance(cond, tuple) and len(cond) == 2:
                lo, hi = cond
                if lo is not None:
                    m &= v >= lo
                if hi is not None:
                    m &= v <= hi
            elif isinstance(cond, (list, set, frozenset)):
                m &= np.isin(v, list(cond))
            else:
                m &= v == cond
        return m
    raise TypeError("where must be a pandas query string, a callable(df) -> mask, or a dict")


def _study_cells(
    study: Study,
    where=None,
    *,
    samples: Optional[Sequence[str]] = None,
    columns: Optional[Sequence[str]] = None,
    genes: Optional[Sequence[str]] = None,
    layers: bool = False,
    modalities: Union[None, str, Sequence[str]] = None,
    max_cells: Optional[int] = None,
    concurrency: Optional[int] = None,
    threads: Optional[int] = None,
    io_threads: Union[None, int, str, T.IOBudget] = None,
    verify: Optional[bool] = None,
    whole_max: int = WHOLE_MAX_BYTES,
    called_only: bool = False,
    cell_type_level: int = L.CELL_TYPE_LEVEL,
    cell_type_min_score: float = L.CELL_TYPE_MIN_SCORE,
    include_unvalidated: bool = False,
    sample_facts: bool = True,
) -> "anndata.AnnData":
    """Cell-level slice: the cells of ``samples`` that satisfy ``where`` (evaluated on the cells table), as a cells x genes AnnData.

    Only the cells tables of the samples and the chunk runs of the matrices that contain the selected cells are fetched when the
    samples are large (small samples are fetched whole in one request). ``where`` is a pandas query over the cells-table columns
    (``called``, ``n_umi_exon``, ..., and the label columns of :mod:`singlet.s1.labels`, e.g.
    ``"cell_type == 'T cell' and sex_chrom == 'female'"``), a callable on that DataFrame, or a dict
    ``{column: value | (lo, hi) | [values]}``. ``max_cells`` keeps the first cells per sample in matrix-column order (largest first).
    ``modalities`` picks the matrices (default ``counts``, plus the spliced/unspliced layers with ``layers=True``); only the chunk
    runs of those members are fetched. ``obs`` has ``gsm_id``, ``column`` (the cell's column in the sample object) and the
    per-cell columns (``columns=`` keeps only those; ``qc_doublet_score``, unvalidated, only with ``include_unvalidated`` or when
    named in ``columns``), then the structured sample facts (``tissue_type``, ``cell_line``, ``disease``, ...; see
    :mod:`singlet.s1.sample_facts`; ``sample_facts=False`` leaves them out)."""
    import anndata as ad
    import pandas as pd

    mods = normalize_modalities(modalities, layers=layers)
    gsms = _select_samples(study, samples, None)
    if (
        modalities is not None
    ):  # the default degrades as before (no intron matrix: no unspliced layer)
        _check_modalities(study, gsms, mods)
    comp = _companion_mods(study, gsms, mods) if modalities is not None else ()
    all_mods, mods = mods, tuple(m for m in mods if m not in comp)
    members = _members_for(mods)
    kmap, n_genes, var_ids, var_names = _gene_axis(study, genes, mods, gsms)
    io = study.io_budget(io_threads)
    conc = study.sample_threads(concurrency, io, len(gsms))
    dec_threads = threads if threads is not None else max(1, (os.cpu_count() or 4) // conc)
    do_verify = study.verify if verify is None else verify

    lab = dict(cell_type_level=cell_type_level, cell_type_min_score=cell_type_min_score)

    def sel_fn(rd, gsm):
        df = _cells_frame(rd, columns=None, cats=L.categories(study.samples[gsm].members), **lab)
        m = _eval_where(where, df)
        if called_only and "called" in df.columns:
            m &= df["called"].to_numpy(dtype=bool)
        idx = np.flatnonzero(m)
        if max_cells is not None:
            idx = idx[:max_cells]
        return idx

    def work(g: str) -> _SampleData:
        return _read_sample(
            study,
            study.samples[g],
            sel_fn=lambda rd: sel_fn(rd, g),
            want_cols=None,
            keep_map=kmap,
            n_genes=n_genes,
            threads=dec_threads,
            members=members,
            parallel_parts=True,
            whole_max=whole_max,
            verify=do_verify,
            io=io,
        )

    if conc == 1:
        results = [work(g) for g in gsms]
    else:
        with ThreadPoolExecutor(conc, thread_name_prefix="singlet-sample") as ex:
            results = list(ex.map(work, gsms))
    ok = [r for r in results if not r.skipped and not (r.empty and mods)]
    if not ok:
        return ad.AnnData(
            X=np.zeros((0, n_genes), dtype=np.int32),
            var=pd.DataFrame(
                {"gene_name": var_names.astype(object)},
                index=pd.Index(var_ids.astype(object), name="gene_id"),
            ),
        )
    facts = SF.study_facts(study) if sample_facts else {}
    parts, index = [], []
    for r in ok:
        n = len(r.sel)
        bc = np.asarray(r.cols.get("barcode", np.array([""] * n, dtype=object)), dtype=object)
        d: Dict[str, Any] = {
            "gsm_id": np.full(n, r.gsm, dtype=object),
            "column": r.sel.astype(np.int64),
        }
        d.update(
            L.obs_columns(
                r.cols,
                n,
                cats=L.categories(study.samples[r.gsm].members),
                include_unvalidated=include_unvalidated,
                columns=columns,
                **lab,
            )
        )
        if facts:
            d.update(SF.facts_obs(facts.get(r.gsm), n))
            SF.relabel_cell_lines(d, facts.get(r.gsm), n)
        parts.append(d)
        index.extend(f"{r.gsm}_{b}" for b in bc)
    obs = L.to_frame(parts, index=pd.Index(index, dtype=object))
    adata = _build_anndata(
        ok,
        [None] * len(ok),
        mods,
        obs,
        n_genes,
        var_ids,
        var_names,
        explicit=modalities is not None,
    )
    if adata.n_vars:
        RB.mark(
            adata,
            np.concatenate([np.full(len(r.sel), study.ribosomal_measured(r.gsm)) for r in ok]),
            stacklevel=4,
        )
    _attach_companions(study, adata, [r.gsm for r in ok], comp, io, conc)
    adata.uns["singlet_s1"] = {
        "gse": study.gse,
        "rev": study.rev,
        "base": study.transport.base,
        "modalities": list(all_mods),
    }
    return adata


def _cells_frame(rd, columns: Optional[Sequence[str]], cats=None, **lab):
    """Every row of an opened cells table as a DataFrame of its obs columns (:func:`singlet.s1.labels.obs_columns`, unvalidated
    columns included), for evaluating ``where``."""
    names = [n for n in rd.names if n != "barcode"] if columns is None else columns
    cols = {n: rd.column(n) for n in names if n in rd.entries}
    return L.to_frame([L.obs_columns(cols, rd.n_rows, cats=cats, include_unvalidated=True, **lab)])


# ================================================================================================================= public functions
def load(
    source: str,
    *,
    genes: Optional[Sequence[str]] = None,
    obs_filter: Optional[dict] = None,
    samples: Optional[Sequence[str]] = None,
    layers: bool = True,
    modalities: Union[None, str, Sequence[str]] = None,
    force: bool = False,
    base: Optional[str] = None,
    **kw,
) -> "anndata.AnnData":
    """Load a study (``GSE...``), one sample (``GSM...``, resolved to its parent study), a downloaded ``.s1`` sample object, or a
    manifest ``.json`` path as an AnnData of the called cells at gene level (``X = spliced + unspliced``).

    ``modalities`` (a name or a list, see :data:`MODALITIES`) fetches only the members those modalities need: ``"counts"``
    (X; exon + intron), ``"spliced"`` (exon only), ``"unspliced"`` (intron only), ``"splice_junctions"`` / ``"psi"`` (the
    junction matrix only), ``"mt"``, ``"vdj"``, and from the libraries beside gene expression ``"protein"``, ``"hashtags"``, ``"guides"`` and
    ``"receptors"`` (:mod:`singlet.s1.companions`). The per-cell ``cells`` table is always read. Default: counts + both layers."""
    kw["modalities"] = modalities
    s = str(source).strip()
    p = Path(s).expanduser()
    if p.suffix.lower() in SAMPLE_SUFFIXES and p.exists():
        return load_s2(p, genes=genes, layers=layers, **kw)
    if p.suffix.lower() == ".json" and p.exists():
        root, gse = _manifest_root(p)
        st = open_study(gse, transport=T.DirTransport(root), force=True)
        return st.to_anndata(samples, genes=genes, obs_filter=obs_filter, layers=layers, **kw)
    from singlet._integrity import normalize_accession

    acc = normalize_accession(s)
    gsm_filter = None
    if acc.startswith("GSM"):
        from singlet._loader import _resolve_gsm_to_gse

        parent = _resolve_gsm_to_gse(acc)
        if parent is None:
            raise FileNotFoundError(
                f"Could not resolve parent GSE for sample {acc!r} via the public API. Load the parent series directly."
            )
        gsm_filter, acc = acc, parent
        samples = [gsm_filter] if samples is None else samples
    st = open_study(acc, base=base, force=force)
    return st.to_anndata(samples, genes=genes, obs_filter=obs_filter, layers=layers, **kw)


def cells(
    source: str,
    where=None,
    *,
    samples: Optional[Sequence[str]] = None,
    base: Optional[str] = None,
    force: bool = False,
    **kw,
):
    """Cell-level slice of a study (or of the parent study of a GSM): see :meth:`Study.cells`."""
    from singlet._integrity import normalize_accession

    acc = normalize_accession(str(source))
    if acc.startswith("GSM"):
        from singlet._loader import _resolve_gsm_to_gse

        parent = _resolve_gsm_to_gse(acc)
        if parent is None:
            raise FileNotFoundError(f"Could not resolve parent GSE for sample {acc!r}")
        samples = [acc] if samples is None else samples
        acc = parent
    return open_study(acc, base=base, force=force).cells(where, samples=samples, **kw)


def _manifest_root(p: Path) -> Tuple[str, str]:
    """``<root>/s1/m/<GSE>.json`` -> (root, GSE)."""
    p = p.resolve()
    if p.parent.name != "m" or p.parent.parent.name not in PREFIXES:
        raise S1Error(f"{p} is not under a s1/m/ directory")
    return str(p.parent.parent.parent), p.stem


def load_s2(
    path: Union[str, os.PathLike],
    *,
    genes: Optional[Sequence[str]] = None,
    layers: bool = True,
    modalities: Union[None, str, Sequence[str]] = None,
    threads: Optional[int] = None,
    verify: bool = False,
    **kw,
) -> "anndata.AnnData":
    """AnnData of the called cells of a local ``.s1`` sample object (memory mapped, no network, no copies of the file).

    A one-matrix object that is not an atlas sample (a :func:`singlet.write_s1` file) is read whole by
    :func:`singlet.read_s1`: its counts in ``X``, its gene ids and barcodes as ``var_names`` and ``obs_names``."""
    import pandas as pd

    from .container import S2Reader
    from .write import read_s1, user_member

    um = user_member(path)
    if um is not None:
        extra = set(normalize_modalities(modalities, layers=layers)) - {"counts"}
        if modalities is not None and extra:
            raise ModalityUnavailable(
                f"{path} holds one count matrix ({um!r}); only modality 'counts' is available"
            )
        adata = read_s1(path, member=um)
        if genes is not None:
            adata = adata[:, [g for g in genes if g in adata.var_names]].copy()
        return adata

    path = str(path)
    rd = S2Reader(path)
    if CELLS not in rd.members and ("tags.json" in rd.members or "vdj_cells.parquet" in rd.members):
        return _load_companion_file(path, rd, modalities)
    members = {
        n: MemberRef(
            n, mi.kind, mi.off, mi.len, mi.digest.hex() if mi.digest else None, None, None, mi.meta
        )
        for n, mi in rd.members.items()
    }
    sm = SampleRef(rd.sample_id, "", rd.file_len, None, None, None, members)
    mods = normalize_modalities(modalities, layers=layers)
    have = _sample_modalities(sm)
    missing = [m for m in mods if m not in have] if modalities is not None else []
    if missing:
        raise ModalityUnavailable(f"{path} has no {missing}; it has {have}")
    exon = members.get(EXON)
    t = T.DirTransport(os.path.dirname(os.path.abspath(path)) or ".")
    # a throwaway Study that only supplies packs and the gene axis
    pz = _native()
    src = _MmapSource(path, rd.file_len)
    try:
        packs = {}
        if exon is not None and exon.len:
            packs["exon"] = pz.Member(src.read(exon.off, exon.len)).header["row_names_id"]
        doc = {
            "format": "singlet-s1",
            "manifest_version": 1,
            "gse": "GSE0",
            "rev": "",
            "packs": packs,
            "samples": [],
        }
        st = Study(doc, t, {"origin": "s2"}, concurrency=1, verify=verify)
        kmap, n_genes, var_ids, var_names = _gene_axis(st, genes, mods)
        sd = _read_sample(
            st,
            sm,
            sel_fn=lambda r: np.flatnonzero(np.asarray(r.column("called"), dtype=bool)),
            want_cols=None,
            keep_map=kmap,
            n_genes=n_genes,
            threads=threads if threads is not None else 0,
            members=_members_for(mods),
            src=src,
            verify=verify,
        )
    finally:
        src.close()
    if sd.skipped:
        raise ValueError(f"{sm.gsm} has no usable cells: {sd.skipped}")
    perm = _cell_order(sd.cols, sd.sel, kw.get("cell_order", "legacy"))
    cols = sd.cols if perm is None else {k: np.asarray(v)[perm] for k, v in sd.cols.items()}
    bc = np.asarray(cols["barcode"], dtype=object)
    n = len(sd.sel)
    d: Dict[str, Any] = {"gsm_id": np.full(n, sm.gsm, dtype=object)}
    d.update(
        L.obs_columns(
            cols,
            n,
            cats=L.categories(members),
            cell_type_level=kw.get("cell_type_level", L.CELL_TYPE_LEVEL),
            cell_type_min_score=kw.get("cell_type_min_score", L.CELL_TYPE_MIN_SCORE),
            include_unvalidated=bool(kw.get("include_unvalidated", False)),
        )
    )
    obs = L.to_frame([d], index=pd.Index([f"{sm.gsm}_{b}" for b in bc], dtype=object))
    adata = _build_anndata(
        [sd], [perm], mods, obs, n_genes, var_ids, var_names, explicit=modalities is not None
    )
    RB.mark(adata, np.ones(adata.n_obs, dtype=bool))
    adata.uns["singlet_s1"] = {"sample_object": path, "modalities": list(mods)}
    return adata


def _load_companion_file(path: str, rd, modalities) -> "anndata.AnnData":
    """A downloaded tag or receptor file on its own: its cells, without genes."""
    size = os.path.getsize(path)
    vdj = "vdj_cells.parquet" in rd.members
    entry = {
        "gsm": rd.sample_id,
        "extra_objects": [
            {
                "kind": "vdj" if vdj else "adt",
                "library": rd.sample_id,
                "key": os.path.basename(path),
                "bytes": size,
                "format": K.VDJ_FORMAT if vdj else K.TAGS_FORMAT,
                "members": {
                    n: {"kind": m.kind, "off": m.off, "len": m.len} for n, m in rd.members.items()
                },
            }
        ],
    }
    doc = {
        "format": "singlet-s1",
        "manifest_version": 1,
        "gse": "GSE0",
        "samples": [],
        "samples_without_expression": [entry],
    }
    t = T.DirTransport(os.path.dirname(os.path.abspath(path)) or ".")
    st = Study(doc, t, {"origin": "file"}, concurrency=1)
    adata = _lone_anndata(st, [rd.sample_id], modalities, st.io_budget(), 1)
    adata.uns = {k: v for k, v in adata.uns.items() if k == "obsm_features"}
    adata.uns["singlet_s1"] = {"sample_object": path}
    return adata


def _mirror_object(
    st: Study, sm, root: Path, io, *, force: bool = False, verify: bool = True
) -> Path:
    """One object of the study (a sample's, or one beside it) under ``root``, written whole and checked against its SHA-256."""
    dest = root / Path(*sm.key.split("/")[1:])
    if dest.exists() and dest.stat().st_size == sm.bytes and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    src = _RemoteSource(st.transport, sm.key, sm.bytes, io)
    tmp = dest.with_suffix(dest.suffix + f".part{os.getpid()}")
    h = hashlib.sha256()
    with open(tmp, "wb") as fh:
        pos, step = 0, 64 << 20
        while pos < sm.bytes:
            n = min(step, sm.bytes - pos)
            buf = src.read(pos, n, parallel=True)
            fh.write(buf)
            h.update(buf)
            pos += n
    if verify and sm.sha256 and h.hexdigest() != str(sm.sha256).lower():
        tmp.unlink(missing_ok=True)
        raise S1Error(f"{sm.gsm}: sha256 of the downloaded object does not match the manifest")
    os.replace(tmp, dest)
    return dest


def download_study(
    gse: str,
    output_dir: Optional[Union[str, os.PathLike]] = None,
    *,
    samples: Optional[Sequence[str]] = None,
    force: bool = False,
    base: Optional[str] = None,
    concurrency: int = 4,
    verify: bool = True,
) -> Path:
    """Mirror a study for offline use: the manifest, the sample objects and the objects beside them (surface proteins, sample tags,
    guides, receptors; whole-object sha256 verified) and the packs they need.

    The layout is the server's (``<root>/s1/m/<GSE>.json``, ``<root>/s1/s/<GSM>/<d>.s1``); returns the manifest path. ``load``
    prefers the local copies in the default cache directory automatically."""
    st = open_study(gse, base=base, force=force)
    root = (Path(output_dir) if output_dir else cache_root().parent) / "s1"
    gsms = list(samples) if samples is not None else [*st.gsm_ids, *st.samples_without_expression]
    io = st.io_budget()  # one request budget for the whole download
    objects = [
        st.samples[g] for g in gsms if g in st.samples or g not in st.samples_without_expression
    ]
    objects += [r for g in gsms for r in st.companions.get(g, [])]

    def one(o) -> None:
        _mirror_object(st, o, root, io, force=force, verify=verify)

    with ThreadPoolExecutor(max(1, min(concurrency, len(objects)))) as ex:
        list(ex.map(one, objects))
    mp = root / "m" / f"{st.gse}.json"
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(st.doc), encoding="utf-8")
    named = {
        p for v in st.packs.values() if v for p in (v if isinstance(v, (list, tuple)) else [v])
    }
    for (
        sm
    ) in st.samples.values():  # a sample can be stored on another gene list than the study names
        for m in sm.members.values():
            rows = (m.meta.get("names") or {}).get("rows")
            if isinstance(rows, dict) and rows.get("pack"):
                named.add(str(rows["pack"]))
    for pid in sorted(named):
        try:
            st._resolver.get(pid)
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"pack {pid} could not be fetched: {e}", RuntimeWarning)
    return mp


V2Error = StoreError = S1Error  # DUAL: old name, removed in the cleanup
