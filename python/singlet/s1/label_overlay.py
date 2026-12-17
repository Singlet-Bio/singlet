# SPDX-License-Identifier: MIT
"""Serve the newest annotation version's labels over the ones stored inside a sample object.

A sample's labels exist in two places. The ``cells`` member of the ``.s1`` object carries them as columns, written when the
sample was transcoded, and that is what a reader returns. The label sidecar (``s1/a/<GSM>/<d16>.parquet``, named by the study
manifest's ``samples[i].annotations[<version>]``) carries the same labels for the cell index, and that is what the atlas API
answers from. Relabelling published samples writes new sidecars and moves the manifest's ``annotations_default``; rewriting the
objects is far more expensive, because each is a single content-addressed blob whose digest and key would change.

Without this module the two would then disagree - the API reporting no sex call for a sample whose object still said ``male``.
With it, a reader prefers the sidecar's labels whenever the manifest's default annotation version is newer than the version the
object was written with, so both surfaces answer the same thing and the objects can be left alone.

**It costs nothing until a relabel happens.** When the object's version and the manifest's default agree, which is the case for
every published sample today, :func:`plan` returns ``None`` from the manifest alone and nothing is fetched.

Two guards, both of which decline rather than raise:

* the sidecar's ``cells_digest`` must equal the digest of the ``cells`` member it is being overlaid onto, so a sidecar computed
  against a different matrix is never applied (across 1,178 published samples checked, the two always agree today);
* the manifest's default version must sort strictly after the object's. Annotation versions are dated names such as
  ``a2026-10``, so this is a string comparison; a scheme that does not sort that way would simply never overlay.

Set ``SINGLET_S1_LABEL_OVERLAY=0`` to turn it off and read the stored columns as written.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

#: cells-table label columns the sidecar is authoritative for when it is newer (``col`` is the join key, not a label)
OVERLAY_COLUMNS: Tuple[str, ...] = (
    "cell_type_cl",
    "cell_type_label",
    "cell_type_score",
    "cell_type_path",
    *(f"cell_type_p{k}" for k in range(1, 7)),
    "sex_chrom",
    "sex_score",
    "ancestry_hancestro",
    "ancestry_prob",
)
#: the label columns that hold strings rather than numbers
_STRING_COLUMNS = frozenset(
    {"cell_type_cl", "cell_type_label", "cell_type_path", "sex_chrom", "ancestry_hancestro"}
)


def enabled() -> bool:
    """False when ``SINGLET_S1_LABEL_OVERLAY`` is set to 0 / false / no / off."""
    v = os.environ.get("SINGLET_S1_LABEL_OVERLAY")
    return v is None or str(v).strip().lower() not in ("0", "false", "no", "off")


def stored_version(cells_member: Any) -> str:
    """The annotation version a sample object's ``cells`` member was written with ("" when it carries no labels)."""
    meta = (
        cells_member
        if isinstance(cells_member, dict)
        else (getattr(cells_member, "meta", None) or {})
    )
    labels = meta.get("labels") if isinstance(meta, dict) else None
    if not isinstance(labels, dict):
        return ""
    return str(labels.get("annot_version") or "")


def plan(
    sample_raw: Mapping[str, Any], doc: Mapping[str, Any], cells_member: Any
) -> Optional[dict]:
    """``{"version", "key", "sha256", "bytes"}`` for the sidecar to overlay, or ``None`` to leave the stored columns alone.

    ``sample_raw`` is the manifest's sample dict (:attr:`singlet.s1.client.SampleRef.raw`), ``doc`` the study manifest. Reads
    only the manifest: no object is fetched to decide."""
    if not enabled():
        return None
    want = str((doc or {}).get("annotations_default") or "")
    if not want:
        return None
    have = stored_version(cells_member)
    if (
        not have or want <= have
    ):  # same version, or an object newer than the manifest's default: nothing to do
        return None
    entry = ((sample_raw or {}).get("annotations") or {}).get(want)
    if not isinstance(entry, dict) or not entry.get("key"):
        return None
    digest = None
    if isinstance(cells_member, dict):
        digest = cells_member.get("digest")
    else:
        digest = getattr(cells_member, "digest", None)
    if not digest or entry.get("cells_digest") != digest:
        return None  # computed against a different cells member: never overlay it
    return {
        "version": want,
        "key": str(entry["key"]),
        "sha256": entry.get("sha256"),
        "bytes": entry.get("bytes"),
        "stored_version": have,
    }


def columns_for(
    data: bytes, sel: np.ndarray, *, want: Optional[Sequence[str]] = None
) -> Dict[str, Any]:
    """The sidecar's label columns, aligned to the selected matrix columns ``sel`` (ascending).

    A cell the sidecar has no row for - one that was not called when the labels were computed - gets null, which is what an
    uncalled cell carries in the stored columns too."""
    from . import atlas

    sc = atlas.read_sidecar(data)
    col = sc.get("col")
    if col is None:
        return {}
    col = np.asarray(col, dtype=np.int64)
    sel = np.asarray(sel, dtype=np.int64)
    n = len(sel)
    order = np.argsort(col, kind="stable")
    scol = col[order]
    out: Dict[str, Any] = {}
    if len(scol):
        pos = np.searchsorted(scol, sel)
        safe = np.clip(pos, 0, len(scol) - 1)
        hit = scol[safe] == sel
        take = order[safe]
    else:
        hit = np.zeros(n, bool)
        take = np.zeros(n, np.int64)
    names = OVERLAY_COLUMNS if want is None else [c for c in OVERLAY_COLUMNS if c in set(want)]
    for name in names:
        v = sc.get(name)
        if v is None:
            continue
        if name in _STRING_COLUMNS:
            src = np.asarray(v, dtype=object)
            dst = np.full(n, None, dtype=object)
        else:
            src = np.asarray(v, dtype=np.float32)
            dst = np.full(n, np.nan, dtype=np.float32)
        if len(src) and hit.any():
            dst[hit] = src[take[hit]]
        out[name] = dst
    return out


def apply_to(cols: Dict[str, Any], data: bytes, sel: np.ndarray) -> Dict[str, Any]:
    """Replace in ``cols`` every label column the sidecar provides. Columns the sidecar does not carry are left as stored."""
    new = columns_for(data, sel, want=[c for c in OVERLAY_COLUMNS if c in cols])
    for name, v in new.items():
        cols[name] = v
    return cols
