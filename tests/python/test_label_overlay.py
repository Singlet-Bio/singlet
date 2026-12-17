# SPDX-License-Identifier: MIT
"""singlet.s1.label_overlay: a reader serves the newest annotation version's labels over the ones stored in the sample object.

The point of the overlay is that relabelling published samples writes new sidecars and moves the manifest's
``annotations_default`` without rewriting the content-addressed sample objects, so a reader and the atlas API must not drift
apart in the meantime. These tests are offline: the sidecars are built here with the real
:func:`singlet.s1.atlas.normalize_sidecar`.
"""

from __future__ import annotations

import os
import pathlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parent)
)  # _s1_synth, as the other client tests do

from singlet.celllabels import output as O  # noqa: E402
from singlet.s1 import atlas  # noqa: E402
from singlet.s1 import label_overlay as LO  # noqa: E402

N_COLUMNS = 12
OLD, NEW = "a2026-10", "a2026-12"


def _sidecar(calls, *, gsm="GSM1", cells_digest="d0", annot_version=NEW, n_columns=N_COLUMNS):
    """Canonical sidecar bytes + manifest entry for ``{col: sex_chrom}`` (None for a no call)."""
    cols = np.array(sorted(calls), np.int64)
    df = O.empty_table(gsm, cols, "sex=y-rate-xist/3")
    df["sex_chrom"] = [calls[int(c)] for c in cols]
    df["sex_score"] = np.array([np.nan if calls[int(c)] is None else 0.9 for c in cols], np.float32)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / f"{gsm}.labels.parquet"
        O.write_labels(df, p)
        return atlas.normalize_sidecar(
            p,
            gsm=gsm,
            n_columns=n_columns,
            called=np.ones(n_columns, bool),
            cells_digest=cells_digest,
            annot_version=annot_version,
        )


def _cells_member(version=OLD, digest="d0"):
    return {"digest": digest, "labels": {"annot_version": version}}


def _manifest(entry, *, default=NEW, version=NEW, gsm="GSM1"):
    doc = {"gse": "GSE1", "annotations_default": default, "samples": []}
    sample = {"gsm": gsm, "annotations": {OLD: {"key": "old", "cells_digest": "d0"}}}
    if entry is not None:
        sample["annotations"][version] = entry
    doc["samples"].append(sample)
    return sample, doc


# ----------------------------------------------------------------------------------------------------------- plan


def test_no_plan_when_the_versions_agree():
    """The case for every published sample today: nothing to overlay, and nothing fetched to find that out."""
    entry, _ = _sidecar({0: "female"})[1], None
    sample, doc = _manifest(entry, default=OLD, version=OLD)
    assert LO.plan(sample, doc, _cells_member(OLD)) is None


def test_plan_when_the_manifest_default_is_newer():
    _, entry = _sidecar({0: "female"})
    sample, doc = _manifest(entry)
    p = LO.plan(sample, doc, _cells_member(OLD))
    assert p is not None
    assert p["version"] == NEW and p["stored_version"] == OLD
    assert p["key"] == entry["key"]


def test_no_plan_when_the_sidecar_was_computed_on_another_cells_member():
    """The guard that matters: a sidecar whose cells_digest does not match is never applied."""
    _, entry = _sidecar({0: "female"}, cells_digest="something-else")
    sample, doc = _manifest(entry)
    assert LO.plan(sample, doc, _cells_member(OLD, digest="d0")) is None


def test_no_plan_when_the_object_carries_no_labels():
    _, entry = _sidecar({0: "female"})
    sample, doc = _manifest(entry)
    assert LO.plan(sample, doc, {"digest": "d0"}) is None


def test_no_plan_when_the_manifest_has_no_entry_for_its_own_default():
    sample, doc = _manifest(None)
    assert LO.plan(sample, doc, _cells_member(OLD)) is None


def test_no_plan_when_the_object_is_newer_than_the_manifest_default():
    """An object written with a newer version than the manifest names: leave it alone rather than go backwards."""
    _, entry = _sidecar({0: "female"})
    sample, doc = _manifest(entry)
    assert LO.plan(sample, doc, _cells_member("a2027-01")) is None


def test_the_env_switch_turns_it_off():
    _, entry = _sidecar({0: "female"})
    sample, doc = _manifest(entry)
    old = os.environ.get("SINGLET_S1_LABEL_OVERLAY")
    try:
        os.environ["SINGLET_S1_LABEL_OVERLAY"] = "0"
        assert not LO.enabled()
        assert LO.plan(sample, doc, _cells_member(OLD)) is None
    finally:
        os.environ.pop("SINGLET_S1_LABEL_OVERLAY", None)
        if old is not None:
            os.environ["SINGLET_S1_LABEL_OVERLAY"] = old
    assert LO.enabled()


# ------------------------------------------------------------------------------------------------------- alignment


def test_labels_land_on_the_cells_they_belong_to():
    """Alignment is by matrix column number, not by position: the selection is a subset, out of step with the sidecar."""
    data, _ = _sidecar({1: "female", 4: "male", 7: None, 9: "female"})
    sel = np.array([0, 1, 4, 7, 9, 11], np.int64)
    got = LO.columns_for(data, sel)
    assert list(got["sex_chrom"]) == [None, "female", "male", None, "female", None]
    assert np.isnan(got["sex_score"][0]) and got["sex_score"][1] == pytest.approx(0.9)
    assert np.isnan(got["sex_score"][3])  # a no call carries no score


def test_a_cell_the_sidecar_has_no_row_for_is_null():
    data, _ = _sidecar({3: "male"})
    got = LO.columns_for(data, np.array([0, 1, 2], np.int64))
    assert list(got["sex_chrom"]) == [None, None, None]


def test_empty_selection_and_empty_sidecar():
    data, _ = _sidecar({5: "male"})
    assert list(LO.columns_for(data, np.zeros(0, np.int64))["sex_chrom"]) == []
    empty, _ = _sidecar({}, n_columns=N_COLUMNS)
    got = LO.columns_for(empty, np.array([0, 1], np.int64))
    assert list(got["sex_chrom"]) == [None, None]


def test_apply_to_replaces_a_withdrawn_call_and_leaves_other_columns_alone():
    """The relabel case end to end: version 2 said male for every cell, version 3 withdraws the call."""
    sel = np.array([0, 1, 2], np.int64)
    cols = {
        "barcode": np.array(["AAA", "CCC", "GGG"], dtype=object),
        "sex_chrom": np.array(["male", "male", "male"], dtype=object),
        "sex_score": np.array([1.0, 1.0, 1.0], np.float32),
        "n_umi_exon": np.array([10, 20, 30], np.int64),
    }
    data, _ = _sidecar({0: None, 1: None, 2: None})
    LO.apply_to(cols, data, sel)
    assert list(cols["sex_chrom"]) == [None, None, None]
    assert np.isnan(cols["sex_score"]).all()
    assert list(cols["barcode"]) == ["AAA", "CCC", "GGG"]  # untouched
    assert list(cols["n_umi_exon"]) == [10, 20, 30]


def test_apply_to_does_not_add_columns_the_sample_does_not_store():
    cols = {"sex_chrom": np.array(["male"], dtype=object)}
    data, _ = _sidecar({0: "female"})
    LO.apply_to(cols, data, np.array([0], np.int64))
    assert set(cols) == {"sex_chrom"}
    assert list(cols["sex_chrom"]) == ["female"]


# ------------------------------------------------------------------- end to end, through the real read path

GSE, G1 = "GSE900001", "GSM9000001"


def _patch_manifest(root: Path, value):
    """Give the synthetic study a newer annotation version for G1, whose sidecar calls every cell ``value``. Returns its key."""
    import json

    mp = root / "s1" / "m" / f"{GSE}.json"
    doc = json.loads(mp.read_text())
    sample = next(s for s in doc["samples"] if s["gsm"] == G1)
    digest = sample["members"]["cells"]["digest"]
    n_columns = int(sample["n_columns"])
    data, entry = _sidecar(
        {c: value for c in range(n_columns)},
        gsm=G1,
        cells_digest=digest,
        annot_version=NEW,
        n_columns=n_columns,
    )
    key = entry["key"]
    p = root / key
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    sample["members"]["cells"].setdefault("labels", {})["annot_version"] = OLD
    sample.setdefault("annotations", {})[NEW] = entry
    doc["annotations_default"] = NEW
    mp.write_text(json.dumps(doc))
    return key


@pytest.fixture()
def labelled_study(tmp_path, monkeypatch):
    pytest.importorskip("singlet._pz2", reason="singlet._pz2 is not built")
    pytest.importorskip("zstandard")
    synth = pytest.importorskip("_s1_synth")
    monkeypatch.setenv("SINGLET_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("SINGLET_DATA_BASE", raising=False)
    from singlet.s1 import client

    root = tmp_path / "store"
    try:
        synth.Synth(str(root)).build(labels=True)
    except IndexError:  # pragma: no cover - packs not shipped
        pytest.skip("vocabulary packs are not available")
    client.clear_memory_cache()
    yield root, client
    client.clear_memory_cache()


def _sex_of(client_mod, root):
    st = client_mod.open_study(GSE, base=str(root))
    ad = st.to_anndata([G1])
    return st, list(ad.obs["sex_chrom"].astype(object).where(ad.obs["sex_chrom"].notna(), None))


def test_a_read_serves_the_stored_labels_when_there_is_no_newer_version(labelled_study):
    root, client_mod = labelled_study
    st, sex = _sex_of(client_mod, root)
    assert set(sex) - {None}, "the fixture should store some sex call"
    assert st.label_overlay_notes == {}, "nothing should have been fetched or overlaid"


def test_a_read_serves_the_newer_version_without_the_object_being_rewritten(labelled_study):
    """The relabel case: the sidecar withdraws every sex call, the object still carries them, the reader reports the sidecar's."""
    root, client_mod = labelled_study
    st, before = _sex_of(client_mod, root)
    assert set(before) - {None}
    import json

    doc = json.loads((root / "s1" / "m" / f"{GSE}.json").read_text())
    obj = root / next(s["key"] for s in doc["samples"] if s["gsm"] == G1)
    assert obj.exists(), (
        "the test must be looking at the real sample object for its last assertion to mean anything"
    )
    bytes_before = obj.read_bytes()

    _patch_manifest(root, None)
    client_mod.clear_memory_cache()
    st2, after = _sex_of(client_mod, root)

    assert after == [None] * len(after), "the withdrawn calls should be what the reader returns"
    assert st2.label_overlay_notes.get(G1) == NEW
    assert obj.read_bytes() == bytes_before, "the sample object must not have been rewritten"


def test_the_overlay_can_also_restore_a_call(labelled_study):
    """Not only withdrawal: whatever the newest version says is what the reader returns."""
    root, client_mod = labelled_study
    _patch_manifest(root, "female")
    client_mod.clear_memory_cache()
    st, after = _sex_of(client_mod, root)
    assert set(after) == {"female"}
    assert st.label_overlay_notes.get(G1) == NEW


def test_a_missing_sidecar_leaves_the_stored_labels_alone(labelled_study):
    """Never fail a read because of the labels: a planned overlay whose sidecar is gone falls back and records why."""
    root, client_mod = labelled_study
    _, before = _sex_of(client_mod, root)
    key = _patch_manifest(root, None)
    (root / key).unlink()
    client_mod.clear_memory_cache()
    st, after = _sex_of(client_mod, root)
    assert after == before
    assert "failed" in st.label_overlay_notes.get(G1, "")
