# SPDX-License-Identifier: MIT
"""Build the cell type regression fixtures in tests/data/celllabels_regression from published Singlet counts.

Each fixture is a random subset of one sample's called cells, restricted to the guide's marker genes and the sample's most
expressed genes (so within-cell ranks, which the guide scores on, stay close to the full sample's), stored as a compressed
sparse count matrix with the gene symbols and the sample's tissue and disease text. Nothing else is kept: no barcodes, no donor
labels, no sex-informative genes (XIST, TSIX, the chrY genes of :mod:`singlet.celllabels.sex`), no metadata beyond the tissue and
disease text the labeller reads.

    python scripts/celllabels/make_regression_fixtures.py [--base DIR] [--out tests/data/celllabels_regression]

``--base`` is a directory with the data host's layout (``s1/m/<GSE>.json``, ``s1/s/<GSM>/<d>.s1``) or the default host.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sps

# (fixture name, GSE, GSM, what the sample is). The expectations live in tests/python/test_celllabels_regression.py.
CASES = [
    (
        "activated_cd4_t_blood",
        "GSE162086",
        "GSM4932917",
        "sorted CD154+ (activated) CD4 T cells, peripheral blood",
    ),
    ("memory_cd4_t_blood", "GSE150132", "GSM4524029", "memory CD4 T cells, peripheral blood"),
    (
        "lymph_node_lymphatic_ec",
        "GSE248214",
        "GSM7908456",
        "lymph node stromal cells, mostly lymphatic endothelium",
    ),
    (
        "ependymoma_myeloid",
        "GSE163686",
        "GSM5014460",
        "ependymoma (brain tumour) sample, mostly myeloid",
    ),
    ("osteosarcoma", "GSE152048", "GSM4600968", "osteosarcoma sample"),
    ("heart", "GSE217494", "GSM6720578", "heart sample with interstitial macrophages"),
]
N_CELLS = 250
N_TOP = 1200
SEED = 0


def build(base: str | None, out: Path) -> None:
    from singlet.celllabels import guide as G
    from singlet.celllabels import io as IO
    from singlet.celllabels import sex as SX

    markers = set()
    for n in G.load_nodes():
        m = n.get("markers") or {}
        markers |= {g.upper() for g in (m.get("pos") or {})} | {
            g.upper() for g in (m.get("neg") or [])
        }
    sex_genes = {g.upper() for sp in ("human", "mouse") for g in SX.CHRY.get(sp, ())} | {
        "XIST",
        "TSIX",
    }
    out.mkdir(parents=True, exist_ok=True)
    index = {}
    for name, gse, gsm, what in CASES:
        s = IO.read_s1(gse, gsm, base=base)
        X = sps.csr_matrix(s.X)
        rng = np.random.default_rng(SEED)
        rows = np.sort(rng.choice(X.shape[0], min(N_CELLS, X.shape[0]), replace=False))
        X = X[rows]
        names = np.array([g.upper() for g in s.gene_names])
        mean = np.asarray(X.mean(0)).ravel()
        top = set(np.argsort(-mean)[:N_TOP].tolist())
        keep = [
            j
            for j, g in enumerate(names)
            if (g in markers or j in top) and g not in sex_genes and mean[j] > 0
        ]
        # one column per symbol (the first), as the guide indexes genes by symbol
        seen, cols = set(), []
        for j in keep:
            if names[j] not in seen:
                seen.add(names[j])
                cols.append(j)
        Y = sps.csr_matrix(X[:, cols].astype(np.int32))
        sps.save_npz(out / f"{name}.npz", Y, compressed=True)
        (out / f"{name}.genes.txt").write_text("\n".join(str(s.gene_names[j]) for j in cols) + "\n")
        index[name] = dict(
            gse=gse,
            gsm=gsm,
            description=what,
            tissue=s.tissue,
            disease=s.disease,
            species=s.species,
            n_cells=int(Y.shape[0]),
            n_genes=int(Y.shape[1]),
        )
        print(name, Y.shape, Y.nnz)
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default=None)
    ap.add_argument("--out", default="tests/data/celllabels_regression")
    a = ap.parse_args()
    build(a.base, Path(a.out))
