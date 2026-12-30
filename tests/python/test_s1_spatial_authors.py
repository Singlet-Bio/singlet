# SPDX-License-Identifier: MIT
"""The authors' Space Ranger files of Visium samples (docs/format-s1.md section 14.2): barcode matching, the grid fallback, image
handling and sha256 checks run on small local fixtures; ``test_live_*`` read data.singlet.bio and run only with
``SINGLET_LIVE_TESTS=1``."""

from __future__ import annotations

import hashlib
import io
import json
import os
import pathlib
import sys

import numpy as np
import pytest

try:  # a source checkout without an installed package
    import singlet  # noqa: F401
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "python"))

from singlet.s1 import spatial_files as SP  # noqa: E402
from singlet.s1 import transport as T  # noqa: E402

GSM = "GSM9200001"
BARCODES = ["AAAC-1", "AAAG-1", "AAAT-1", "AACC-1"]
POSITIONS = (
    "barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\n"
    "AAAC-1,1,0,0,100,200\n"
    "AAAG-1,0,1,1,110,210\n"
    "AAAT-1,1,2,2,120,220\n"
    "ZZZZ-1,1,3,3,130,230\n"
)
SCALES = {"tissue_hires_scalef": 0.1, "tissue_lowres_scalef": 0.03, "spot_diameter_fullres": 90.0}


def _png(h: int, w: int) -> bytes:
    PIL = pytest.importorskip("PIL.Image")
    arr = (np.arange(h * w * 3).reshape(h, w, 3) % 256).astype(np.uint8)
    buf = io.BytesIO()
    PIL.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _put(root: pathlib.Path, ext: str, data: bytes, **extra) -> dict:
    sha = hashlib.sha256(data).hexdigest()
    key = f"s1/sp/{GSM}/{sha[:32]}.{ext}"
    path = root.joinpath(*key.split("/"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {
        "key": key,
        "sha256": sha,
        "bytes": len(data),
        "source_url": f"https://example.org/{sha[:8]}.{ext}",
        **extra,
    }


@pytest.fixture()
def served(tmp_path):
    root = tmp_path / "data"
    files = {
        "tissue_positions": _put(root, "csv", POSITIONS.encode()),
        "scalefactors_json": _put(root, "json", json.dumps(SCALES).encode()),
        "tissue_hires_image": _put(root, "png", _png(40, 50), format="png"),
        "tissue_lowres_image": _put(root, "png", _png(12, 15), format="png"),
    }
    link = {"version": "sp1", "library_id": GSM, "positions": "authors", "files": files, "note": ""}
    return T.DirTransport(str(root)), link, tmp_path / "cache"


GRID = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=float)
OWN = np.array([False, True, False, True])


def _layout(link, transport, cache, **kw):
    return SP.sample_layout(GSM, link, BARCODES, GRID, OWN, {"schema": "s"}, transport, cache, **kw)


# ----------------------------------------------------------------------------------------------------------- matching
def test_norm_barcode_strips_prefix_and_suffix():
    assert SP.norm_barcode("UH17_ACGT-1") == SP.norm_barcode("ACGT-3") == SP.norm_barcode("ACGT")


def test_match_by_barcode_nan_for_unmatched():
    a = SP.parse_tissue_positions(POSITIONS.encode())
    m = SP.match_positions(["UH17_AAAT-1", "AAAC", "AACC-1"], a)
    assert m["matched"].tolist() == [True, True, False]
    np.testing.assert_array_equal(m["x"][:2], [220, 200])  # pxl_col_in_fullres
    np.testing.assert_array_equal(m["y"][:2], [120, 100])  # pxl_row_in_fullres
    assert np.isnan(m["x"][2]) and np.isnan(m["y"][2])
    assert m["in_tissue"].tolist() == [True, True, False]


def test_positions_without_header():
    a = SP.parse_tissue_positions(b"AAAC-1,1,0,0,100,200\nAAAG-1,0,1,1,110,210\n")
    assert a["key"].tolist() == ["AAAC", "AAAG"] and a["in_tissue"].tolist() == [True, False]


def test_authors_layout(served):
    tr, link, cache = served
    lo = _layout(link, tr, cache)
    xy = lo["xy"]
    np.testing.assert_array_equal(xy[:3], [[200, 100], [210, 110], [220, 120]])
    assert np.isnan(xy[3]).all()  # AACC-1 is not in the authors' file
    # authors' flag where matched, singlet's call elsewhere
    assert lo["in_tissue"].tolist() == [True, False, True, True]
    assert lo["in_tissue_source"].tolist() == ["authors"] * 3 + ["singlet"]
    u = lo["uns"]
    assert u["scalefactors"] == SCALES
    assert set(u["images"]) == {"hires", "lowres"}
    assert u["images"]["hires"].shape == (40, 50, 3) and u["images"]["hires"].dtype == np.float32
    assert 0.0 <= u["images"]["lowres"].min() and u["images"]["lowres"].max() <= 1.0
    md = u["metadata"]
    assert md["positions"] == "authors" and md["in_tissue_source"] == "authors"
    assert md["singlet_summary"] == {"schema": "s"}
    assert set(md["source_urls"]) == set(link["files"])
    assert "not in the authors" in md["note"]


def test_inline_scalefactors_win_and_images_selectable(served):
    tr, link, cache = served
    link = {**link, "scalefactors": {"tissue_lowres_scalef": 0.5}}
    lo = _layout(link, tr, cache, images=("lowres",))
    assert lo["uns"]["scalefactors"] == {"tissue_lowres_scalef": 0.5}
    assert set(lo["uns"]["images"]) == {"lowres"}
    assert _layout(link, tr, cache, images=())["uns"]["images"] == {}


# ----------------------------------------------------------------------------------------------------------- fallbacks
def test_grid_only_sample():
    lo = _layout(None, None, pathlib.Path("."))
    np.testing.assert_array_equal(lo["xy"], GRID)
    np.testing.assert_array_equal(lo["in_tissue"], OWN)
    assert set(lo["in_tissue_source"]) == {"singlet"}
    assert lo["uns"]["images"] == {} and lo["uns"]["scalefactors"] == {}
    assert lo["uns"]["metadata"]["positions"] == "grid"


def test_images_not_loaded_without_positions(served):
    tr, link, cache = served
    link = {
        **link,
        "positions": "grid",
        "files": {k: v for k, v in link["files"].items() if k != "tissue_positions"},
    }
    link["note"] = "GEO has no positions"
    lo = _layout(link, tr, cache)
    np.testing.assert_array_equal(lo["xy"], GRID)
    assert lo["uns"]["images"] == {} and lo["uns"]["metadata"]["note"] == "GEO has no positions"
    assert "tissue_hires_image" in lo["uns"]["metadata"]["source_urls"]  # still listed


def test_no_match_falls_back_to_grid(served):
    tr, link, cache = served
    with pytest.warns(UserWarning, match="no spot barcode matches"):
        lo = SP.sample_layout(GSM, link, ["QQQQ-1"] * 2, GRID[:2], OWN[:2], None, tr, cache)
    np.testing.assert_array_equal(lo["xy"], GRID[:2])
    assert lo["uns"]["metadata"]["positions"] == "grid" and lo["uns"]["images"] == {}


def test_images_skipped_without_a_decoder(served, monkeypatch):
    tr, link, cache = served
    for mod in ("PIL", "PIL.Image", "imageio", "imageio.v3", "matplotlib", "matplotlib.image"):
        monkeypatch.setitem(sys.modules, mod, None)  # import raises ImportError
    with pytest.warns(UserWarning, match="no image decoder"):
        lo = _layout(link, tr, cache)
    assert lo["uns"]["images"] == {}
    assert lo["uns"]["scalefactors"] == SCALES  # positions and scalefactors still load
    assert not np.isnan(lo["xy"][:3]).any()


def test_sha256_is_verified(served):
    tr, link, cache = served
    ent = link["files"]["tissue_positions"]
    bad = {**link, "files": {**link["files"], "tissue_positions": {**ent, "sha256": "0" * 64}}}
    with pytest.warns(RuntimeWarning, match="sha256"):
        lo = _layout(bad, tr, cache)
    np.testing.assert_array_equal(lo["xy"], GRID)  # positions refused: the grid


def test_study_index_and_link_order(tmp_path):
    root = tmp_path / "d"
    (root / "s1" / "sp").mkdir(parents=True)
    entry = {"positions": "grid", "files": {}}
    (root / "s1" / "sp" / "GSE9.json").write_text(
        json.dumps({"version": "sp1", "gse": "GSE9", "samples": {GSM: entry}})
    )
    tr = T.DirTransport(str(root))
    SP.clear_index_cache()
    idx = SP.study_index(tr, "GSE9", tmp_path / "c")
    assert SP.link_for({}, idx, GSM) == entry
    inline = {"positions": "authors", "files": {}}
    assert SP.link_for({"spatial": inline}, idx, GSM) is inline  # the manifest wins
    assert SP.link_for({}, idx, "GSM0") is None
    assert SP.study_index(tr, "GSE404", tmp_path / "c") is None  # 404: none


# ----------------------------------------------------------------------------------------------------------- positions file
def test_parse_positions_matches_by_barcode_when_rows_outnumber_cells():
    from singlet.s1 import client

    tsv = (
        "barcode\tspot\tarray_row\tarray_col\tin_tissue\n"
        "AAA\tAAA\t0\t0\t1\nCCC\tCCC\t1\t3\t0\nGGG\tGGG\t2\t4\t1\n"
    ).encode()
    out = client._parse_positions(
        "GSMX", tsv, np.array(["GGG", "AAA", "TTT"], dtype=object), 3, np.arange(3)
    )
    np.testing.assert_array_equal(out["array_row"][:2], [2, 0])
    assert np.isnan(out["array_row"][2])
    assert out["in_tissue"].tolist() == [True, True, False]


# ====================================================================================================================== live
live = pytest.mark.skipif(
    os.environ.get("SINGLET_LIVE_TESTS") != "1", reason="set SINGLET_LIVE_TESTS=1"
)


@live
def test_live_authors_positions_and_images():
    import singlet

    ad = singlet.load("GSE252265", samples=["GSM7998254"])
    g = "GSM7998254"
    assert set(ad.obs["library_id"]) == {g}
    sp = ad.obsm["spatial"]
    ok = ~np.isnan(sp).any(axis=1)
    assert ok.all() and sp.max() > 1000  # fullres pixels, not the 0-127 grid
    assert ad.obsm["spatial_grid"].max() < 130
    assert int(ad.obs.loc[ok, "in_tissue"].sum()) == 2513
    assert set(ad.obs["in_tissue_source"]) == {"authors"}
    u = ad.uns["spatial"][g]
    assert set(u["images"]) == {"hires", "lowres"}
    low = u["images"]["lowres"]
    PIL = pytest.importorskip("PIL.Image")
    from singlet.s1.client import cache_root

    png = next((cache_root() / "sp").glob("6e1e0a574fed642e7a5d11b271a79e1f.png"))
    with PIL.open(png) as im:
        assert low.shape[:2] == (im.height, im.width)
    # sc.pl.spatial math: fullres pixels * scalefactor land inside the image
    f = u["scalefactors"]["tissue_lowres_scalef"]
    xy = sp[ad.obs["in_tissue"].to_numpy()] * f
    assert xy[:, 0].min() >= 0 and xy[:, 0].max() < low.shape[1]
    assert xy[:, 1].min() >= 0 and xy[:, 1].max() < low.shape[0]
    assert u["metadata"]["positions"] == "authors"
    assert u["metadata"]["singlet_summary"]["schema"].startswith("singlet-spatial-summary")


@live
def test_live_hires_only_sample_has_grid_and_no_images():
    import singlet

    ad = singlet.load("GSE228056", samples=["GSM7113330"])
    np.testing.assert_array_equal(ad.obsm["spatial"], ad.obsm["spatial_grid"])
    assert set(ad.obs["in_tissue_source"]) == {"singlet"}
    u = ad.uns["spatial"]["GSM7113330"]
    assert u["images"] == {} and u["metadata"]["positions"] == "grid"
    assert "tissue_hires_image" in u["metadata"]["source_urls"]
    assert u["metadata"]["note"]
