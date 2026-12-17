# SPDX-License-Identifier: MIT
"""The recorded accuracy by sample type (``docs/label-accuracy.tsv``) is what the current rules give on the committed data."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

label_accuracy = pytest.importorskip("label_accuracy")


@pytest.fixture(scope="module")
def recorded():
    with open(label_accuracy.OUT, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def test_recorded_rules_are_the_current_ones(recorded):
    from singlet.celllabels import ancestry as ANC
    from singlet.celllabels import sex as SX

    rules = {(r["label"], r["rule"]) for r in recorded}
    assert ("sex", SX.MODEL) in rules
    assert ("ancestry", f"1kgp-supervised-admixture/{ANC.MODEL_REV}") in rules


def test_recorded_table_is_reproduced(recorded):
    now = [{k: str(v) for k, v in r.items()} for r in label_accuracy.build_table()]
    assert now == recorded, "run `python scripts/label_accuracy.py table` and review the change"


def test_no_male_cell_line_is_called_female(recorded):
    """Loss of the Y in a male line is a no call."""
    from singlet.celllabels import sex as SX

    r = [
        r
        for r in recorded
        if (r["label"], r["rule"], r["sample_type"], r["known"])
        == ("sex", SX.MODEL, "cell line", "male")
    ]
    assert len(r) == 1 and r[0]["correct"] == r[0]["called"]
