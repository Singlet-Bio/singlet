# SPDX-License-Identifier: MIT
"""The authors' Space Ranger files of a Visium sample (docs/format-s1.md section 14.2): positions in full-resolution pixels, the
scalefactors and the tissue images, stored on the data host as ``s1/sp/<GSM>/<sha256[:32]>.<ext>`` and linked from the study manifest
(``sample["spatial"]``) or, when a manifest carries no link, from the study index ``s1/sp/<GSE>.json``.

This module fetches and verifies the files (sha256 of every download, kept in the disk cache under ``<cache>/sp/``), matches the
authors' positions to the spots of a sample and decodes the images. :func:`sample_layout` builds everything ``obsm["spatial"]``,
the spatial ``obs`` columns and ``uns["spatial"][gsm]`` need in the Squidpy / Scanpy layout.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import threading
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from . import transport as T

INDEX_VERSION = "sp1"
IMAGE_KINDS = {"hires": "tissue_hires_image", "lowres": "tissue_lowres_image"}
_INDEX_CACHE: Dict[Tuple[str, str], Optional[dict]] = {}
_INDEX_LOCK = threading.Lock()


def clear_index_cache() -> None:
    with _INDEX_LOCK:
        _INDEX_CACHE.clear()


# ======================================================================================================================== links
def study_index(transport: T.Transport, gse: str, cache_dir: Path) -> Optional[dict]:
    """``s1/sp/<GSE>.json`` (``{"version", "gse", "samples": {GSM: entry}}``), fetched once per study and process. None when the
    study has no index (404) or it cannot be read and no copy is cached."""
    ck = (transport.base, gse)
    with _INDEX_LOCK:
        if ck in _INDEX_CACHE:
            return _INDEX_CACHE[ck]
    key = f"s1/sp/{gse}.json"
    path = cache_dir / f"{gse}.json"
    doc: Optional[dict] = None
    try:
        raw = bytes(transport.get(key, None, kind="spatial").body)
        doc = json.loads(raw.decode("utf-8"))
        if not transport.is_local():
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(f".part{os.getpid()}")
                tmp.write_bytes(raw)
                os.replace(tmp, path)
            except OSError:
                pass
    except T.NotFound:
        doc = None
    except (T.TransportError, ValueError) as e:
        if path.exists():
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                doc = None
        if doc is None:
            warnings.warn(
                f"spatial: could not read the author-file index of {gse} ({e}); positions are the slide grid",
                RuntimeWarning,
                stacklevel=2,
            )
    if doc is not None and not isinstance(doc.get("samples"), dict):
        doc = None
    with _INDEX_LOCK:
        _INDEX_CACHE[ck] = doc
    return doc


def link_for(sample_raw: dict, index: Optional[dict], gsm: str) -> Optional[dict]:
    """The spatial link of one sample: the manifest's ``spatial`` entry if present, else the study index entry."""
    inline = sample_raw.get("spatial")
    if isinstance(inline, dict):
        return inline
    if index:
        e = index["samples"].get(gsm)
        if isinstance(e, dict):
            return e
    return None


# ======================================================================================================================== files
def fetch_file(transport: T.Transport, entry: dict, cache_dir: Path) -> bytes:
    """The bytes of one linked file, sha256 verified (disk cache first; the keys are content addressed, so a cached copy is
    re-verified rather than trusted)."""
    key, want = entry["key"], str(entry.get("sha256", "")).lower()
    path = cache_dir / key.rsplit("/", 1)[-1]
    if path.exists():
        try:
            data = path.read_bytes()
            if not want or hashlib.sha256(data).hexdigest() == want:
                return data
        except OSError:
            pass
    total = int(entry["bytes"]) if entry.get("bytes") is not None else None
    data = bytes(transport.get(key, None, expect_total=total, kind="spatial").body)
    if want and hashlib.sha256(data).hexdigest() != want:
        raise T.IntegrityError(f"{key}: sha256 of the download does not match the manifest")
    if not transport.is_local():
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".part{os.getpid()}")
            tmp.write_bytes(data)
            os.replace(tmp, path)
        except OSError:
            pass
    return data


# ======================================================================================================================== positions
_SUFFIX = re.compile(r"-\d+$")


def norm_barcode(b: str) -> str:
    """Barcode key for matching: ``prefix_`` removed and the ``-<n>`` library suffix dropped (so ``UH17_ACGT-1``, ``ACGT-1`` and
    ``ACGT`` agree)."""
    return _SUFFIX.sub("", str(b).strip().rsplit("_", 1)[-1])


def parse_tissue_positions(blob: bytes) -> Dict[str, np.ndarray]:
    """Space Ranger tissue positions (CSV; header ``barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres``,
    or the six columns without a header as Space Ranger 1 wrote them) -> arrays keyed by column name plus ``key`` (normalized
    barcodes)."""
    rows = list(csv.reader(io.StringIO(blob.decode("utf-8-sig"))))
    names = [
        "barcode",
        "in_tissue",
        "array_row",
        "array_col",
        "pxl_row_in_fullres",
        "pxl_col_in_fullres",
    ]
    if rows and rows[0] and rows[0][0].strip().lower() == "barcode":
        names = [c.strip() for c in rows[0]]
        rows = rows[1:]
    rows = [r for r in rows if len(r) >= len(names)]
    need = ("barcode", "in_tissue", "pxl_row_in_fullres", "pxl_col_in_fullres")
    for n in need:
        if n not in names:
            raise ValueError(f"tissue positions have no {n!r} column (has {names})")
    idx = {n: names.index(n) for n in names}
    out: Dict[str, np.ndarray] = {
        "key": np.array([norm_barcode(r[idx["barcode"]]) for r in rows], dtype=object),
        "in_tissue": np.array([int(float(r[idx["in_tissue"]])) != 0 for r in rows], dtype=bool),
    }
    for n in ("pxl_row_in_fullres", "pxl_col_in_fullres"):
        out[n] = np.array([float(r[idx[n]]) for r in rows], dtype=np.float64)
    return out


def match_positions(spot_barcodes: Sequence[str], auth: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Authors' positions for our spots: ``matched`` (bool), ``x`` = pxl_col_in_fullres, ``y`` = pxl_row_in_fullres (NaN where
    unmatched) and ``in_tissue`` (the authors' flag where matched, False elsewhere; callers fill the rest from their own call)."""
    where = {k: i for i, k in enumerate(auth["key"])}
    n = len(spot_barcodes)
    matched = np.zeros(n, dtype=bool)
    x = np.full(n, np.nan)
    y = np.full(n, np.nan)
    tissue = np.zeros(n, dtype=bool)
    for i, b in enumerate(spot_barcodes):
        j = where.get(norm_barcode(b))
        if j is None:
            continue
        matched[i] = True
        x[i] = auth["pxl_col_in_fullres"][j]
        y[i] = auth["pxl_row_in_fullres"][j]
        tissue[i] = auth["in_tissue"][j]
    return {"matched": matched, "x": x, "y": y, "in_tissue": tissue}


# ======================================================================================================================== images
def decode_image(blob: bytes, fmt: Optional[str], what: str) -> Optional[np.ndarray]:
    """PNG / JPEG / TIFF bytes -> ndarray (H, W, C), like ``scanpy.read_visium``: float32 in [0, 1] for PNG, uint8 otherwise.
    PIL first, then imageio, then matplotlib (PNG only); None with a warning when no decoder is installed or the file is bad."""
    fmt = (fmt or "").lower()
    arr = None
    try:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        im = Image.open(io.BytesIO(blob))
        if im.mode not in ("RGB", "RGBA", "L"):
            im = im.convert("RGB")
        arr = np.asarray(im)
    except ImportError:
        try:
            import imageio.v3 as iio

            arr = np.asarray(iio.imread(blob))
        except ImportError:
            if fmt == "png":
                try:
                    import matplotlib.image as mpimg

                    arr = np.asarray(mpimg.imread(io.BytesIO(blob), format="png"))
                    return arr.astype(
                        np.float32, copy=False
                    )  # matplotlib already scales PNG to [0, 1]
                except ImportError:
                    pass
    except Exception as e:  # a corrupt or unsupported file
        warnings.warn(f"spatial: could not decode the {what} image ({e}); skipped", UserWarning)
        return None
    if arr is None:
        warnings.warn(
            f"spatial: no image decoder found (install pillow); the {what} image is skipped",
            UserWarning,
        )
        return None
    if fmt == "png" and arr.dtype == np.uint8:
        return arr.astype(np.float32) / np.float32(255.0)
    return arr


# ======================================================================================================================== layout
def sample_layout(
    gsm: str,
    link: Optional[dict],
    barcodes: Sequence[str],
    grid_xy: np.ndarray,
    own_tissue: np.ndarray,
    singlet_summary: Optional[dict],
    transport: Optional[T.Transport],
    cache_dir: Path,
    images: Sequence[str] = ("lowres", "hires"),
) -> Dict[str, Any]:
    """Everything one sample contributes to the spatial slots, in the order of ``barcodes``.

    Returns ``xy`` (n x 2 float: full-resolution pixels where the authors' positions are used, else the grid), ``in_tissue``
    (bool), ``in_tissue_source`` (object array of "authors" / "singlet"), and ``uns`` (the ``uns["spatial"][gsm]`` entry)."""
    n = len(barcodes)
    xy = grid_xy.astype(np.float64, copy=True)
    tissue = np.asarray(own_tissue, dtype=bool).copy()
    source = np.full(n, "singlet", dtype=object)
    link = link or {}
    files = link.get("files") or {}
    notes = [link["note"]] if link.get("note") else []
    positions = "grid"
    scalefactors: dict = dict(link.get("scalefactors") or {})
    urls = {
        k: v["source_url"] for k, v in files.items() if isinstance(v, dict) and v.get("source_url")
    }

    def get(kind: str) -> Optional[bytes]:
        ent = files.get(kind)
        if transport is None or not isinstance(ent, dict) or not ent.get("key"):
            return None
        try:
            return fetch_file(transport, ent, cache_dir)
        except T.TransportError as e:
            warnings.warn(f"{gsm}: could not fetch {kind} ({e}); skipped", RuntimeWarning)
            return None

    if link.get("positions") == "authors" and "tissue_positions" in files:
        blob = get("tissue_positions")
        if blob is not None:
            try:
                m = match_positions(barcodes, parse_tissue_positions(blob))
            except ValueError as e:
                warnings.warn(
                    f"{gsm}: authors' positions unreadable ({e}); using the grid", UserWarning
                )
                m = None
            if m is not None and m["matched"].any():
                xy = np.column_stack([m["x"], m["y"]])
                hit = m["matched"]
                tissue = np.where(hit, m["in_tissue"], tissue)
                source[hit] = "authors"
                positions = "authors"
                if not hit.all():
                    notes.append(
                        f"{int((~hit).sum())} of {n} spots are not in the authors' positions file (NaN in obsm['spatial'])"
                    )
            elif m is not None:
                warnings.warn(
                    f"{gsm}: no spot barcode matches the authors' positions; using the grid",
                    UserWarning,
                )
                notes.append("the authors' positions matched no spot; positions are the slide grid")
    if positions == "authors" and not scalefactors and "scalefactors_json" in files:
        blob = get("scalefactors_json")
        if blob is not None:
            try:
                scalefactors = json.loads(blob.decode("utf-8"))
            except ValueError:
                pass
    imgs: Dict[str, np.ndarray] = {}
    if positions == "authors" and scalefactors:
        for kind in images:
            ent = files.get(IMAGE_KINDS.get(kind, ""))
            if not isinstance(ent, dict):
                continue
            blob = get(IMAGE_KINDS[kind])
            if blob is None:
                continue
            arr = decode_image(blob, ent.get("format"), kind)
            if arr is not None:
                imgs[kind] = arr
    uns = {
        "images": imgs,
        "scalefactors": scalefactors,
        "metadata": {
            "positions": positions,
            "in_tissue_source": "authors" if positions == "authors" else "singlet",
            "source_urls": urls,
            "note": " ".join(notes),
            "singlet_summary": singlet_summary if singlet_summary is not None else {},
        },
    }
    return {"xy": xy, "in_tissue": tissue, "in_tissue_source": source, "uns": uns}
