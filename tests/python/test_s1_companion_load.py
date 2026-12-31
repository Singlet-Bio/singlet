# SPDX-License-Identifier: MIT
"""Loading what samples hold beside gene expression: surface proteins, sample tags, guides, receptors, and samples without expression."""

from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np
import pytest

try:
    import singlet  # noqa: F401
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

pytest.importorskip("singlet._pz2", reason="singlet._pz2 is not built")

import _s1_companions_synth as cs  # noqa: E402
import _s1_range_server as rs  # noqa: E402
import _s1_synth as synth  # noqa: E402
from singlet.s1 import client  # noqa: E402

GSE, A, B, LONE = synth.GSE, cs.A, cs.B, cs.LONE


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("companions"))
    s = synth.Synth(root).build()
    return root, s, cs.add_companions(s, GSE)


@pytest.fixture()
def study(made, tmp_path, monkeypatch):
    monkeypatch.setenv("SINGLET_CACHE_DIR", str(tmp_path / "cache"))
    client.clear_memory_cache()
    yield client.open_study(GSE, base=pathlib.Path(made[0]).as_uri(), force=True)
    client.clear_memory_cache()


def expected(adata, truth, gsm, j):
    at = {b: i for i, b in enumerate(truth[gsm]["barcodes"])}
    return np.array(
        [truth[gsm]["counts"][at[n.split("_", 1)[1].split("-")[0]], j] for n in adata.obs_names]
    )


def test_modalities_are_listed(study):
    assert {"adt", "hto", "receptors"} <= set(study.modalities(A))
    assert "crispr" in study.modalities(B) and "adt" not in study.modalities(B)
    assert study.modalities(LONE) == ["adt", "atac"]
    f = study.companion_files()
    assert list(f["with_expression"]) == [True, True, True, False, False] and (f["bytes"] > 0).all()


def test_matrices_calls_and_clonotypes_land_on_their_cells(study, made):
    truth = made[2]
    plain = study.to_anndata([A])
    ad = study.to_anndata([A], modalities=["counts", "protein", "hashtags", "tcr"])
    assert list(ad.obs_names) == list(plain.obs_names) and (ad.X != plain.X).nnz == 0
    assert list(ad.obsm["adt"].columns) == ["CD3", "CD19"] and list(ad.obsm["hto"].columns) == [
        "tag 1"
    ]
    np.testing.assert_array_equal(ad.obsm["adt"]["CD3"], expected(ad, truth, A, 0))
    np.testing.assert_array_equal(ad.obsm["adt"]["CD19"], expected(ad, truth, A, 1))
    assert ad.obsm["adt"]["CD19"].max() == 70_000
    first = f"{truth[A]['barcodes'][0]}"
    row = next(i for i, n in enumerate(ad.obs_names) if n.split("_", 1)[1].startswith(first))
    assert (
        ad.obs["hashtag_call"].iloc[row] == "singlet"
        and ad.obs["hashtag_label"].iloc[row] == "Week1"
    )
    assert set(zip(ad.obs["hashtag_call"], ad.obs["two_hashtags"])) == {
        ("singlet", ""),
        ("doublet", "tag 1;tag 2"),
        ("unassigned", "tag 1;tag 3"),
        ("unassigned", ""),
    }
    bc = [str(b) for b in made[1].truth[A]["barcodes"]]
    has = {f"{A}_{bc[r]}": i for i, r in enumerate(truth[A]["vdj_rows"])}
    assert set(ad.obs_names[ad.obs["receptor"] == "TCR"]) == set(has)
    for n, i in has.items():
        assert (
            ad.obs.loc[n, "clonotype_id"] == f"{A}_clonotype{i // 2}"
            and ad.obsm["receptors"].loc[n, "TRB_cdr3"] == f"CB{i}F"
        )
        assert bool(ad.obs.loc[n, "receptor_paired"]) == (i % 2 == 0)
    assert client.modality_anndata(ad, "protein").var_names.tolist() == ["CD3", "CD19"]


def test_a_study_joins_samples_and_says_who_was_measured(study, made):
    with pytest.warns(UserWarning, match="do not have it"):
        ad = study.to_anndata([A, B], modalities=["counts", "protein", "guides"])
    m = ad.obs["adt_measured"].to_numpy()
    assert set(ad.obs["gsm_id"][m]) == {A} and ad.obsm["adt"].to_numpy()[~m].sum() == 0
    b = ad[ad.obs["gsm_id"] == B]
    np.testing.assert_array_equal(
        np.asarray(b.obsm["crispr"][:, 0].todense()).ravel(), expected(b, made[2], B, 0)
    )


def test_a_companion_alone_brings_the_cells_without_genes(study):
    ad = study.to_anndata([A], modalities="receptors")
    assert ad.X is None and ad.n_vars == 0 and ad.n_obs == study.to_anndata([A]).n_obs


def test_a_sample_without_expression_loads(study, made):
    ad = study.to_anndata([LONE])
    assert ad.n_obs == 3 and ad.n_vars == 0
    np.testing.assert_array_equal(ad.obsm["adt"]["CD4"], expected(ad, made[2], LONE, 1))
    assert LONE not in set(
        study.to_anndata().obs["gsm_id"]
    )  # a study's default stays its expression
    with pytest.raises(client.S1Error, match="call of their own"):
        study.to_anndata([A, LONE])
    with pytest.raises(client.ModalityUnavailable, match="no gene expression"):
        study.to_anndata([LONE], modalities="counts")
    with pytest.raises(client.ModalityUnavailable, match="cannot be loaded"):
        study.to_anndata([LONE], modalities="atac")
    assert study.companion_path(LONE, "atac")[0].exists()


def test_a_study_with_nothing_else(made, tmp_path, monkeypatch):
    doc = json.load(open(os.path.join(made[0], "s1", "m", f"{GSE}.json")))
    doc["samples"] = []
    st = client.Study(doc, client.T.DirTransport(made[0]), {})
    assert st.to_anndata().n_obs == 3


def test_errors_name_what_there_is(study):
    with pytest.raises(client.ModalityUnavailable, match="no requested sample has"):
        study.to_anndata([B], modalities=["counts", "protein"])
    study.samples[A].sha256 = "0" * 64
    with pytest.raises(client.S1Error, match="earlier version"):
        study.to_anndata([A], modalities=["counts", "protein"])


def test_tables_as_stored(study, made):
    assert study.companion_table(A, "tags")["kind"].tolist() == ["antibody", "antibody", "hashtag"]
    np.testing.assert_array_equal(
        study.companion_table(A, "tag_counts").to_numpy(), made[2][A]["counts"]
    )
    c = study.companion_table(A, "receptor_cells")
    bc = made[1].truth[A]["barcodes"]
    assert c["barcode"].tolist() == [str(bc[r]).split("-")[0] for r in made[2][A]["vdj_rows"]]
    assert len(study.companion_table(A, "receptor_contigs")) == 8 and len(
        study.companion_table(A, "tag_calls")
    ) == len(made[2][A]["barcodes"])
    with pytest.raises(KeyError):
        study.companion_table(B, "receptor_cells")


def test_cells_takes_them_too(study):
    ad = study.cells("called", samples=[A], modalities=["counts", "protein"], max_cells=5)
    assert ad.obsm["adt"].shape == (5, 2)


def test_download_over_http_and_open_a_file(made, tmp_path, monkeypatch):
    import anndata

    monkeypatch.setenv("SINGLET_CACHE_DIR", str(tmp_path / "cache"))
    client.clear_memory_cache()
    with rs.serve(made[0]) as (base, _):
        mp = client.download_study(GSE, tmp_path / "copy", base=base)
        ad = client.open_study(GSE, base=base).to_anndata(
            [A], modalities=["counts", "protein", "hashtags", "receptors"], sample_facts=False
        )
    files = sorted((tmp_path / "copy" / "s1" / "e").rglob("*.s1"))
    assert len(files) == 5
    off = client.load(str(mp), samples=[A], modalities=["protein"])
    assert off.obsm["adt"].shape[1] == 2
    one = [f for f in files if f.parent.name == LONE and f.stat().st_size > 3000][0]
    assert singlet_load(one).obsm["adt"].shape == (3, 2)
    ad.write_h5ad(tmp_path / "x.h5ad")
    back = anndata.read_h5ad(tmp_path / "x.h5ad")
    assert (
        list(back.obsm["adt"].columns) == ["CD3", "CD19"]
        and back.obsm["receptors"].shape[0] == ad.n_obs
    )
    client.clear_memory_cache()


def singlet_load(p):
    import singlet

    return singlet.load(str(p))


@pytest.mark.skipif(
    os.environ.get("SINGLET_LIVE") != "1", reason="set SINGLET_LIVE=1 to read the public host"
)
def test_live_study(tmp_path, monkeypatch):
    monkeypatch.setenv("SINGLET_CACHE_DIR", str(tmp_path / "cache"))
    client.clear_memory_cache()
    st = client.open_study("GSE301689")
    g = next(iter(st.companions))
    ad = st.to_anndata([g], modalities=["protein", "hashtags", "receptors"], sample_facts=False)
    assert (
        ad.n_obs == 18828
        and list(ad.obsm["adt"].columns) == ["CD103"]
        and ad.obsm["hto"].shape[1] == 4
    )
    assert (
        int(ad.obsm["adt"].to_numpy().sum() + ad.obsm["hto"].to_numpy().sum()) == 93_747_191
    )  # molecules_in_cells of tags.json
    assert (
        int((ad.obs["receptor"] != "").sum()) == 15596
        and int(ad.obs["receptor_paired"].sum()) == 12438
    )
    client.clear_memory_cache()
