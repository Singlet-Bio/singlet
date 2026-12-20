# SPDX-License-Identifier: MIT
"""
singlet.atlas — find, count and fetch cells across every study of the atlas.

    from singlet import atlas

    atlas.count_cells(cell_type="T cell", tissue="blood")              # how many
    cells = atlas.find_cells(cell_type="T cell", tissue="blood", n=5000)   # which cells: a DataFrame
    adata = atlas.gather(cells)                                        # those cells, as AnnData
    atlas.fields()                                                     # every field and its coverage
    atlas.contrast({"disease": "COVID-19"})                            # two groups, the control suggested

``find_cells`` and ``count_cells`` ask the index (``POST /s1/cidx/query``) which cells match and how many. ``gather`` then
downloads the samples that hold those cells, whole and free like ``singlet.load``, and keeps the requested cells; the server
no longer gathers or decodes cells for scripts. Opening a study counts toward the daily study limit (100 a day per network
address, 1,000 with an API key in ``SINGLET_API_KEY``); see https://singlet.bio/docs#downloads. ``gather`` also takes the
``[(GSM, [columns])]`` lists that singlet.bio prints for a search.

This is the public name of the atlas cell index client. The same objects are importable from ``singlet.s1.atlas``,
where the client lives with the index builder, and every public name of that module can be reached from here.

Retired: ``index()``, ``sample()`` and ``search()`` were placeholders for a client of ``r2.singlet.bio`` and
``api.singlet.bio``, hosts that were never brought into service. They raise :class:`NotImplementedError` and say what
to use instead (``singlet.catalog``, ``singlet.info``, ``singlet.find``).
"""

from __future__ import annotations

from typing import Any

from singlet.s1 import atlas as _client
from singlet.s1.atlas import Index, IndexError_, OverBudget, count_cells, find_cells, gather

from ._search import CellSearchError, Contrast, contrast, fields, search_cells
from .client import index, sample, search

__all__ = [
    # the atlas cell index
    "find_cells",
    "count_cells",
    "gather",
    "Index",
    "IndexError_",
    "OverBudget",
    # cell search and natural contrasts through the singlet.bio API
    "fields",
    "search_cells",
    "contrast",
    "Contrast",
    "CellSearchError",
    # retired
    "index",
    "sample",
    "search",
]


def __getattr__(name: str) -> Any:
    """Any other public name of the client (``plan_gather``, ``estimate_cost``, ...), so both module paths behave alike."""
    if not name.startswith("_") and hasattr(_client, name):
        return getattr(_client, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {n for n in dir(_client) if not n.startswith("_")})
