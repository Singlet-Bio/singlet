# SPDX-License-Identifier: MIT
"""The chromosomal-sex truth panel: the labeller re-run on real counts from public samples whose sex is known.

The fixtures under ``data/sex_truth`` are frequency tables of per-cell UMI, XIST and chrY counts (see
``scripts/sex_truth_panel.py``), so this runs offline and in a second. It fails when accuracy or coverage falls below the
baseline recorded in ``data/sex_truth/panel.json``, on the held-out studies as well as overall, and when a sample that the
baseline lists as called correctly stops being called correctly.

Adding another label with known truth: drop a fixture of the same shape in that directory and add its accession to the
baseline's ``correct`` list (``python scripts/sex_truth_panel.py report`` prints the numbers to record).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = Path(__file__).parent / "data" / "sex_truth"
sys.path.insert(0, str(ROOT / "scripts"))

sex_truth_panel = pytest.importorskip("sex_truth_panel")


@pytest.fixture(scope="module")
def panel():
    p = sex_truth_panel.load_panel()
    if not p:
        pytest.skip("no truth-panel fixtures")
    return p


@pytest.fixture(scope="module")
def baseline():
    return json.loads((DATA / "panel.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def result(panel):
    return sex_truth_panel.evaluate(panel)


def test_panel_covers_both_sexes_and_both_splits(panel, baseline):
    assert len(panel) >= baseline["min_samples"], "fixtures are missing from the panel"
    for split in ("train", "test"):
        for truth in ("female", "male"):
            n = sum(1 for d in panel if d["split"] == split and d["truth"] == truth)
            assert n >= 5, f"{split}/{truth} has only {n} samples"


@pytest.mark.parametrize("split", ["train", "test", "all"])
def test_accuracy_and_coverage_do_not_get_worse(result, baseline, split):
    got, want = result[split], baseline[split]
    assert got["accuracy"] >= want["accuracy"] - 1e-9, (
        f"{split}: accuracy {got['accuracy']} below the baseline {want['accuracy']}; errors: {got['errors']}"
    )
    assert got["coverage"] >= want["coverage"] - 1e-9, (
        f"{split}: coverage {got['coverage']} below the baseline {want['coverage']}; "
        f"no calls: {got['no_call_reasons']}"
    )


def test_no_known_female_line_is_called_male(result, baseline):
    """The 0.2 failure: female lines that have lost XIST were called male on stray chrY reads."""
    allowed = set(baseline["known_truth_disagreements"])
    bad = [e for e in result["all"]["errors"] if e[0] not in allowed]
    assert not bad, f"samples called as the opposite of their known sex: {bad}"


def test_samples_the_baseline_calls_right_are_still_right(panel, baseline):
    import numpy as np
    from singlet.celllabels import sex as SX

    want = set(baseline["correct"])
    got = set()
    for d in panel:
        ev = sex_truth_panel.evidence_of(d["rows"])
        g = SX.decide_group(ev, np.ones(len(ev.umis), bool), SX.THRESHOLDS["human"])
        if g["call"] == d["truth"]:
            got.add(d["gsm"])
    lost = sorted(want - got)
    assert not lost, f"samples that were called correctly and no longer are: {lost}"


def test_every_fixture_is_small_and_carries_no_individual_data(panel):
    for p in DATA.glob("*.json.gz"):
        assert p.stat().st_size < 200_000, f"{p.name} is too large for a fixture"
    allowed = {
        "schema",
        "gsm",
        "gse",
        "truth",
        "truth_source",
        "cell_line",
        "sample_kind",
        "chemistry",
        "suspension",
        "split",
        "n_cells",
        "rows",
        "note",
    }
    for d in panel:
        assert set(d) <= allowed, f"{d['gsm']}: unexpected fields {sorted(set(d) - allowed)}"
        assert all(len(r) == 5 for r in d["rows"]), (
            f"{d['gsm']}: rows must be [umis, xist, chry, chry_all, n_cells]"
        )
