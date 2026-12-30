# SPDX-License-Identifier: MIT
"""
Cell search and natural contrasts through the singlet.bio API, with the same fields and vocabularies as the website and the
MCP tools (``GET /api/cells``, ``/api/cells/fields``, ``/api/cells/contrast``).

    from singlet import atlas

    atlas.fields()                                                   # every field, its ontology and coverage
    atlas.search_cells({"tissue_general": "lung", "sample_source": "tissue"})
    c = atlas.contrast({"perturbation_agent": "dexamethasone"})      # the control is suggested
    c = atlas.contrast({"disease": "COVID-19"}, {"donor_status": "healthy"}, scope="within")
    c.within_studies                                                 # studies that hold both groups
    c.curated                                                        # contrasts the studies themselves make

A filter is the API's ``where``: a dict of field to value(s) (AND-ed), or a tree of ``{"and": [...]}``, ``{"or": [...]}``
and ``{"not": ...}`` over leaves ``{"field": ..., "any": [...]}``. Values are ontology ids, labels or synonyms.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Mapping, Optional, Sequence, Union

from singlet.find import _api_base, _request_headers

Where = Union[None, str, Mapping[str, Any]]

__all__ = ["fields", "search_cells", "contrast", "Contrast", "CellSearchError"]


class CellSearchError(RuntimeError):
    """The cell search API refused a request or could not be reached."""


def _where_json(where: Where) -> Optional[str]:
    if where is None:
        return None
    if isinstance(where, str):
        return where
    return json.dumps(where, separators=(",", ":"))


def _get(path: str, params: Mapping[str, Any]) -> dict:
    q = {k: v for k, v in params.items() if v is not None}
    url = f"{_api_base()}/{path}" + (f"?{urllib.parse.urlencode(q)}" if q else "")
    req = urllib.request.Request(url, headers=_request_headers())
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            body = json.loads(e.read().decode("utf-8", "replace"))
            detail = str(body.get("message") or body.get("error") or "")
        except Exception:
            pass
        raise CellSearchError(f"{path}: HTTP {e.code}" + (f" ({detail})" if detail else "")) from e
    except urllib.error.URLError as e:
        raise CellSearchError(f"{path}: {e.reason}") from e


def _frame(rows: Sequence[Mapping[str, Any]], cols: Sequence[str]):
    import pandas as pd

    return pd.DataFrame([{c: r.get(c) for c in cols} for r in rows], columns=list(cols))


def fields():
    """Every field cell search understands: a DataFrame of name, level, kind, ontology, share of cells with a value, description."""
    a = _get("cells/fields", {})
    rows = [
        {
            "name": f.get("name"),
            "level": f.get("level"),
            "kind": f.get("kind"),
            "ontology": f.get("ontology"),
            "cells_share": (f.get("coverage") or {}).get("cells_share"),
            "description": f.get("description"),
        }
        for f in a.get("fields", [])
    ]
    return _frame(rows, ["name", "level", "kind", "ontology", "cells_share", "description"])


def search_cells(
    where: Where = None,
    *,
    question: Optional[str] = None,
    include_low_qc: bool = False,
    limit: int = 20,
    offset: int = 0,
) -> dict:
    """Count and locate cells across the atlas by any metadata; the answer of ``GET /api/cells`` with ``studies`` and ``samples`` as DataFrames."""
    if where is None and not question:
        raise ValueError("give where or question")
    a = _get(
        "cells",
        {
            "where": _where_json(where),
            "q": question,
            "include_low_qc": "true" if include_low_qc else None,
            "limit": int(limit),
            "offset": int(offset),
        },
    )
    out = dict(a)
    out["studies"] = _frame(a.get("studies") or [], ["gse_id", "cells", "samples"])
    out["samples"] = _frame(a.get("samples") or [], ["gsm_id", "gse_id", "cells"])
    return out


class Contrast(dict):
    """The answer of ``/api/cells/contrast`` (a dict), with its tables as DataFrames."""

    @property
    def design(self) -> str:
        """``within`` (every sample in a study that holds both groups), ``between``, ``mixed`` or ``empty``."""
        return self["design"]

    @property
    def groups(self):
        return _frame(self.get("groups") or [], ["name", "cells", "samples", "studies"])

    def _rows(self, part: str):
        rows = (self.get(part) or {}).get("rows") or []
        return _frame(
            [
                {
                    "gse_id": r["gse_id"],
                    "a_cells": r["a"]["cells"],
                    "a_samples": r["a"]["samples"],
                    "b_cells": r["b"]["cells"],
                    "b_samples": r["b"]["samples"],
                }
                for r in rows
            ],
            ["gse_id", "a_cells", "a_samples", "b_cells", "b_samples"],
        )

    @property
    def within_studies(self):
        """Studies that hold both groups, with each group's cells and samples there."""
        return self._rows("within_study")

    @property
    def between_studies(self):
        """Studies that hold only one of the groups."""
        return self._rows("between_study")

    @property
    def curated(self):
        """Curated contrasts of the studies at hand; ``where_a`` and ``where_b`` are ready to pass back to :func:`contrast`."""
        rows = [
            {
                "contrast_id": c["contrast_id"],
                "gse_id": c["gse_id"],
                "label": c["label"],
                "test_cells": c["test"]["cells"],
                "reference_cells": c["reference"]["cells"],
                "where_a": c["where"]["a"],
                "where_b": c["where"]["b"],
            }
            for c in self.get("curated") or []
        ]
        return _frame(
            rows,
            [
                "contrast_id",
                "gse_id",
                "label",
                "test_cells",
                "reference_cells",
                "where_a",
                "where_b",
            ],
        )

    @property
    def differences(self):
        """Fields other than the ones the groups are told apart by on which they still differ (total variation distance)."""
        rows = [
            {
                "field": d["field"],
                "distance": d["distance"],
                "a": ", ".join(f"{p['label']} {p['share']:.0%}" for p in d["a"]),
                "b": ", ".join(f"{p['label']} {p['share']:.0%}" for p in d["b"]),
            }
            for d in self.get("differences") or []
        ]
        return _frame(rows, ["field", "distance", "a", "b"])

    @property
    def where(self) -> tuple:
        """The two groups' filters as the server read them (``b`` is the suggested control when none was given)."""
        g = self.get("groups") or [{}, {}]
        return (g[0].get("where"), g[1].get("where") if len(g) > 1 else None)

    def __repr__(self) -> str:
        g = self.get("groups") or []
        sides = "; ".join(
            f"{x.get('name')}: {x.get('cells', 0):,} cells in {x.get('studies', 0):,} studies"
            for x in g
        )
        within = (self.get("within_study") or {}).get("studies", 0)
        return f"<singlet contrast, {self.get('design')}: {sides}; {within:,} studies hold both>"


def contrast(
    a: Where,
    b: Where = None,
    *,
    scope: str = "any",
    names: Optional[Sequence[str]] = None,
    include_low_qc: bool = False,
    limit: int = 50,
) -> Contrast:
    """
    Two groups of samples from any two filters, and how they meet: within the same studies, between studies, or both.

    With ``b`` left out the control is suggested from ``a``: the reference side of a curated contrast, the reference level
    of a curated design factor, the vehicle, untreated or non-targeting controls of a perturbation, healthy donors for a
    disease, or adjacent normal tissue for a tumor. ``scope`` is ``"any"``, ``"within"`` (only studies that hold both
    groups) or ``"between"``. The answer also lists curated contrasts of the studies at hand, a control matched on
    organ, sample source and assay when the groups sit in different studies, and the fields on which they still differ.
    """
    if scope not in ("any", "within", "between"):
        raise ValueError("scope is 'any', 'within' or 'between'")
    params = {
        "a": _where_json(a),
        "b": _where_json(b),
        "scope": scope,
        "names": ",".join(names) if names else None,
        "include_low_qc": "true" if include_low_qc else None,
        "limit": int(limit),
    }
    return Contrast(_get("cells/contrast", params))
