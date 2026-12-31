# SPDX-License-Identifier: MIT
"""Studies that mix samples of a reference with and without the eight ribosomal RNA genes."""

from __future__ import annotations

import json
import pathlib
import sys
import warnings

import numpy as np
import pytest

try:
    import singlet
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "python"))
    import singlet
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

pytest.importorskip("singlet._pz2", reason="singlet._pz2 is not built")

import _s1_synth as synth  # noqa: E402
from singlet.s1 import client  # noqa: E402

NEW, OLD = "GSM9000001", "GSM9000003"  # with and without the ribosomal genes
IDS = [g for g, _ in synth.RIBOSOMAL]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    root = tmp_path_factory.mktemp("ribosomal")
    s = synth.Synth(str(root)).build(ribosomal=NEW)
    return root, s


@pytest.fixture(params=["old", "new", "both"])
def study(request, made, tmp_path, monkeypatch):
    """The study with either gene list, or both, named in the manifest: it depends on which group of samples shipped last."""
    monkeypatch.setenv("SINGLET_CACHE_DIR", str(tmp_path / "cache"))
    client.clear_memory_cache()
    root, s = made
    path = root / "s1" / "m" / f"{synth.GSE}.json"
    kept = path.read_bytes()
    man = json.loads(kept)
    old, new = [s.exon_pack, s.intron_pack], s.more_packs
    for k, a, b in zip(("exon", "intron"), old, new):
        a, b = a.id.hex(), b.id.hex()
        man["packs"][k] = {"old": a, "new": b, "both": [a, b]}[request.param]
    path.write_text(json.dumps(man), encoding="utf-8")
    yield client.open_study(synth.GSE, base=root.as_uri(), force=True)
    path.write_bytes(kept)
    client.clear_memory_cache()


def quiet(f, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **kw)


def check(adata, s):
    """Every count equals the sample's own matrix, gene by gene."""
    for gsm in adata.obs["gsm_id"].unique():
        t = s.truth[gsm]
        want = t["exon_g"] + (t["intron_g"] if t["intron_g"] is not None else 0)
        sub = adata[adata.obs["gsm_id"] == gsm]
        at = {b: i for i, b in enumerate(t["barcodes"])}
        cols = [at[n.split("_", 1)[1]] for n in sub.obs_names]
        pos = {g: i for i, g in enumerate(t["gene_ids"])}
        have = [g for g in sub.var_names if g in pos]
        rows = [pos[g] for g in have]
        assert (sub[:, have].X.toarray() == want[rows][:, cols].toarray().T).all()


def test_mixed_study_keeps_ribosomal_genes_and_marks_the_cells_without(study, made):
    with pytest.warns(UserWarning, match="ribosomal genes were measured in 40 of 65 cells"):
        a = singlet_load(study)
    assert set(IDS) <= set(a.var_names) and a.var_names.is_unique
    assert (a.obs["ribosomal_measured"] == (a.obs["gsm_id"] == NEW)).all()
    check(a, made[1])
    assert a[a.obs["gsm_id"] == NEW, IDS].X.sum() > 0
    v = singlet.gene_values(a, "RNA18S")
    assert (
        np.isnan(v[a.obs["gsm_id"] == OLD]).all() and not np.isnan(v[a.obs["gsm_id"] == NEW]).any()
    )
    assert not np.isnan(singlet.gene_values(a, a.var_names[0])).any()


def singlet_load(study, **kw):
    return study.to_anndata(verbose=False, **kw)


def test_one_kind_of_sample_alone(study, made):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        new, old = singlet_load(study, samples=[NEW]), singlet_load(study, samples=[OLD])
    assert set(IDS) <= set(new.var_names) and new.obs["ribosomal_measured"].all()
    assert not set(IDS) & set(old.var_names) and "ribosomal_measured" not in old.obs
    check(new, made[1])
    check(old, made[1])


def test_chosen_genes_and_cells(study):
    a = quiet(singlet_load, study, genes=["RNA18S", "RNA28S"])
    assert list(a.var["gene_name"]) == ["RNA18S", "RNA28S"]
    c = quiet(study.cells, "called", genes=["RNA18S"])
    assert (c.obs["ribosomal_measured"] == (c.obs["gsm_id"] == NEW)).all()
    assert np.isnan(singlet.gene_values(c, "RNA18S")).sum() == 25


def test_joined_tables_keep_the_mark(study, monkeypatch):
    parts = {g: quiet(singlet_load, study, samples=[g]) for g in (OLD, NEW)}
    monkeypatch.setattr("singlet._loader._load_one", lambda s, **kw: parts[s].copy())
    with pytest.warns(UserWarning, match="ribosomal genes"):
        a = singlet.load([OLD, NEW])
    assert set(IDS) <= set(a.var_names)
    assert (a.obs["ribosomal_measured"].to_numpy() == (a.obs["gsm_id"] == NEW).to_numpy()).all()
    assert quiet(singlet.load, [OLD, OLD]).n_vars == parts[OLD].n_vars


def test_download_brings_both_gene_lists(study, made, tmp_path, monkeypatch):
    got = set()
    real = client._PackResolver.get
    monkeypatch.setattr(client._PackResolver, "get", lambda self, h: (got.add(h), real(self, h))[1])
    client.download_study(synth.GSE, base=study.transport.base, output_dir=str(tmp_path / "copy"))
    s = made[1]
    assert got >= {p.id.hex() for p in (s.exon_pack, s.intron_pack, *s.more_packs)}


def test_atlas_gene_axis_grows(made, study):
    from singlet.s1.atlas import _GeneSpace

    old, new = made[1].exon_pack.id.hex(), made[1].more_packs[0].id.hex()
    for order in ((old, new), (new, old)):
        sp = _GeneSpace(study._resolver)
        maps = {p: sp.row_map(p) for p in order}
        assert set(IDS) <= set(sp.ids) and len(set(sp.ids)) == sp.n
        for p, m in maps.items():
            ids, _ = study._resolver.gene_table(p)
            assert (sp.ids[m] == ids[study._resolver.row_gene(p)]).all()
        assert sp.ribosomal == {old: False, new: True}
