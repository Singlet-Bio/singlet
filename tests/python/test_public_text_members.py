# SPDX-License-Identifier: MIT
"""Published text members carry no run directory, user name, or host name, whichever file they come from."""

import json

from singlet.bundle import _public_text_member as clean

ROOT = "/mnt/projects/lab_project/someuser/singlet"


def test_json_members_keep_values_and_lose_directories():
    doc = {
        "slide_list": f"{ROOT}/builds/c0/bin/../whitelists/visium-v1_coordinates.tsv",
        "spots": 4992,
        "ratio": 0.25,
        "unit": "reads/UMI",
    }
    for name in ("spatial_summary.json", "pileup_stats.json", "nonhost/nonhost_summary.json"):
        out = json.loads(clean(name, json.dumps(doc).encode()))
        assert out == {**doc, "slide_list": "visium-v1_coordinates.tsv"}


def test_a_member_without_paths_is_returned_byte_for_byte():
    data = b'{"a":1.0,  "b":"exon/intron",\n"url":"https://ftp.ensembl.org/pub/x.gz"}'
    assert clean("summary.json", data) == data
    assert clean("counts.tsv", ROOT.encode()) == ROOT.encode()


def test_every_star_log_is_cleaned():
    text = f"\t{ROOT}/bin/STAR --genomeDir {ROOT}/ref/GRCh38 --runThreadN 8\nhost c003.cluster\n".encode()
    for name in (
        "star_Log.out",
        "star_Log.std.out",
        "star_Log.progress.out",
        "star_Log.final.out",
        "cr4_probe/cr4_Log.out",
    ):
        out = clean(name, text)
        assert b"someuser" not in out and b"/mnt" not in out and b"c003" not in out
        assert b"STAR --genomeDir GRCh38 --runThreadN 8" in out
