# SPDX-License-Identifier: MIT
"""singlet.atlas.fields / search_cells / contrast: requests built as the API reads them and answers turned into tables (offline)."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.parse
from unittest.mock import patch

import pytest

from singlet import atlas
from singlet.atlas import _search

CONTRAST = {
    "groups": [
        {
            "name": "COVID-19",
            "where": {"field": "disease", "any": ["COVID-19"]},
            "cells": 220,
            "samples": 2,
            "studies": 2,
        },
        {
            "name": "Healthy",
            "where": {"field": "donor_status", "any": ["healthy"]},
            "cells": 80,
            "samples": 1,
            "studies": 1,
        },
    ],
    "design": "mixed",
    "within_study": {
        "studies": 1,
        "a": {"cells": 100, "samples": 1},
        "b": {"cells": 80, "samples": 1},
        "rows": [
            {"gse_id": "GSE1", "a": {"cells": 100, "samples": 1}, "b": {"cells": 80, "samples": 1}}
        ],
        "where": None,
    },
    "between_study": {
        "a_only_studies": 1,
        "b_only_studies": 0,
        "rows": [
            {"gse_id": "GSE2", "a": {"cells": 120, "samples": 1}, "b": {"cells": 0, "samples": 0}}
        ],
    },
    "overlap": {"samples": 0},
    "suggested_control": None,
    "matched_control": None,
    "curated": [
        {
            "contrast_id": "GSE3/C1",
            "gse_id": "GSE3",
            "label": "dexamethasone vs DMSO",
            "test": {"cells": 50, "samples": 1},
            "reference": {"cells": 40, "samples": 1},
            "where": {
                "a": {"field": "contrast_group", "any": ["GSE3/C1:test"]},
                "b": {"field": "contrast_group", "any": ["GSE3/C1:reference"]},
            },
        }
    ],
    "differences": [
        {
            "field": "assay",
            "distance": 0.55,
            "a": [{"value": "EFO:0009922", "label": "10x 3' v3", "share": 0.45}],
            "b": [{"value": "EFO:0009922", "label": "10x 3' v3", "share": 1.0}],
        }
    ],
    "notes": [],
}


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _serve(answer, seen):
    def urlopen(req, timeout=None):
        seen.append(req.full_url)
        return _Resp(json.dumps(answer).encode())

    return urlopen


def _params(url):
    return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))


def test_contrast_sends_both_filters_as_json_and_reads_the_tables():
    seen: list = []
    with patch("urllib.request.urlopen", _serve(CONTRAST, seen)):
        c = atlas.contrast(
            {"disease": "COVID-19"},
            {"donor_status": "healthy"},
            names=["COVID-19", "Healthy"],
            scope="within",
        )
    url = seen[0]
    assert urllib.parse.urlsplit(url).path.endswith("/cells/contrast")
    p = _params(url)
    assert json.loads(p["a"]) == {"disease": "COVID-19"}
    assert json.loads(p["b"]) == {"donor_status": "healthy"}
    assert p["scope"] == "within" and p["names"] == "COVID-19,Healthy"
    assert isinstance(c, atlas.Contrast) and c.design == "mixed"
    assert list(c.within_studies.gse_id) == ["GSE1"]
    assert list(c.between_studies.gse_id) == ["GSE2"]
    assert c.curated.loc[0, "where_b"] == {"field": "contrast_group", "any": ["GSE3/C1:reference"]}
    assert c.differences.loc[0, "field"] == "assay"
    assert c.where[1] == {"field": "donor_status", "any": ["healthy"]}
    assert "1 studies hold both" in repr(c)


def test_contrast_without_b_leaves_it_out_so_the_server_suggests_one():
    seen: list = []
    with patch("urllib.request.urlopen", _serve(CONTRAST, seen)):
        atlas.contrast({"perturbation_agent": "dexamethasone"})
    assert "b" not in _params(seen[0])


def test_contrast_checks_the_scope():
    with pytest.raises(ValueError):
        atlas.contrast({"disease": "COVID-19"}, scope="nearby")


def test_fields_and_search_cells():
    seen: list = []
    with patch(
        "urllib.request.urlopen",
        _serve(
            {
                "fields": [
                    {
                        "name": "sample_source",
                        "level": "sample",
                        "kind": "enum",
                        "coverage": {"cells_share": 0.98},
                    }
                ]
            },
            seen,
        ),
    ):
        f = atlas.fields()
    assert f.loc[0, "name"] == "sample_source" and f.loc[0, "cells_share"] == 0.98
    seen.clear()
    answer = {
        "totals": {"cells": 10},
        "studies": [{"gse_id": "GSE1", "cells": 10, "samples": 1}],
        "samples": [],
    }
    with patch("urllib.request.urlopen", _serve(answer, seen)):
        r = atlas.search_cells({"tissue_general": "lung"}, limit=5)
    assert json.loads(_params(seen[0])["where"]) == {"tissue_general": "lung"}
    assert list(r["studies"].gse_id) == ["GSE1"] and r["totals"]["cells"] == 10


def test_an_http_error_says_what_the_server_said():
    def refuse(req, timeout=None):
        raise urllib.error.HTTPError(
            req.full_url,
            400,
            "bad",
            {},
            io.BytesIO(b'{"error":"bad_request","message":"scope is any, within or between."}'),
        )

    with patch("urllib.request.urlopen", refuse):
        with pytest.raises(_search.CellSearchError, match="scope is any"):
            atlas.fields()
