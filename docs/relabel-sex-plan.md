# Relabelling published sex labels: plan

Label version 3 withdraws a sex call where version 2 made one without evidence. This is the plan for applying it to samples that
are already published. Nothing here has been run: no sidecar, manifest, sample object or index has been written.

Read `cell-labels-sex-ancestry.md` first for what the model does and what it measures.

## What changes, and what does not

A relabel of sex **almost only withdraws calls**. Across the 388 truth-panel samples and the 393 measured with
`scripts/relabel_sex_dry_run.py`, **no sample flipped male to female or female to male**. On the panel the transitions are:

| version 2 → version 3 | samples |
|---|---|
| male → male | 154 |
| female → female | 96 |
| male → none | 57 |
| female → none | 46 |
| ambiguous → none | 34 |
| ambiguous → male | 1 |
| male ↔ female | **0** |

So "withdraws and adds none" is nearly but not exactly right, and the exception matters for how the change is described.
GSM7083282, a primary sample recorded as male, was `ambiguous` under version 2 and is `male` under version 3 — correctly: it
carries chrY at 1.44 per 10,000 with XIST at 0.092, which version 2's split could not resolve. Expect a small number of such
gains, all from `ambiguous`.

How much of this is structural rather than lucky:

- **male → female cannot happen.** Version 2 called male when chrY UMIs exceeded XIST UMIs, which at a shared library size means
  a higher chrY rate. Version 3 calls female only when chrY is at or below 0.096 per 10,000 and XIST at or above 1.1, which
  requires the XIST rate to be the larger of the two by more than tenfold. The two conditions are mutually exclusive.
- **female → male is possible in principle but was not observed.** It needs XIST UMIs above chrY UMIs while the XIST rate still
  falls below the 1.1 floor and chrY reaches 1.0 — a narrow band, and empty in 781 measured samples. Gate 3 below exists to
  catch it rather than to assume it away.
- **Gains come only from `ambiguous`**, never from a sample version 2 called male or female.
- **At the level of individual cells a few do flip, in mixed samples.** The first 45 samples of the Stage 0 run contain one such
  sample, GSM4224435: a cell-line sample carrying both sexes (341 female cells and 470 male under version 2, at 92,000 UMIs a
  cell), whose three groups get three different reasons. Its sample-level call goes from `ambiguous` to none, 932 of its 1,639
  cells lose a call, and **6 cells change from one sex to the other** because version 3 calls them from their own evidence
  rather than from the group. So "no flips" is a statement about sample-level calls; per-cell flips exist, they are rare, and
  they are confined to samples that are genuinely a mixture.

Projected from those 393 samples by sample kind (the `cell_line`, `stem_cell` and `unstated` strata rest on one measured sample
each, so treat their share as weak):

| | samples | cells |
|---|---|---|
| lose the call (call → null) | ~3,431 | ~23.7M |
| unchanged | ~18,544 | ~126.9M |
| gain a call (from `ambiguous`) | not projected; 1 of 388 on the panel | — |
| flip male ↔ female | 0 | 0 |

The dry run's 393 samples produced no gained calls, so the projection has no row for them; the panel's single gain says the true
rate is small but not zero. Stage 0 settles it.

Stage 0 is under way and will not finish against the public host; the figures above stand until it does. Note when reading its
partial output that the ordering below puts the kinds most likely to change first, so the share of changed samples early in the
run is far above the atlas-wide rate by construction and must not be read as an estimate of it.

## The thing that makes this harder than it looks

**The labels exist in two places, and only one of them is a sidecar.**

1. **Inside each sample object.** `singlet.s1.migrate._label_cells` writes `sex_chrom` and `sex_score` as columns of the
   `cells` member of the `.s1` object, with `meta["labels"]` recording the annotation and model versions. This is what
   `singlet_cells()` and the Python and R loaders return: `singlet/s1/labels.py` reads `STORED_LABEL_COLUMNS` from that table,
   and **no loader reads a sidecar**.
2. **In the label sidecar.** `labels_step.finalize_sidecar` writes `s1/a/<GSM>/<d16>.parquet`, referenced from the study
   manifest as `samples[i].annotations["a2026-10"]`. This is what the atlas cell index ingests, and therefore what
   `https://singlet.bio/api/cells/atlas`, the website and the MCP server answer from.

A sidecar-only relabel makes these two disagree: the API would report no call for HeLa while a direct object load still reported
`male`. Both are public surfaces of the same atlas, so that divergence is not acceptable for long, and resolving it is the main
decision in this plan rather than an implementation detail.

Rewriting the `cells` member is not cheap. A sample object is a single content-addressed blob — the manifest carries
`samples[i].key` and `samples[i].sha256` — so changing one column rewrites the object, changes its digest and its key, and
invalidates every cached byte range and any digest a user has pinned. Sidecars, by contrast, are addressed by their own content
and attached additively: `atlas.attach_annotations` adds `annotations[<new version>]` and leaves `annotations["a2026-10"]` in
place.

## Stages

### Stage 0 — measure all of it, stop projecting

Run `scripts/relabel_sex_dry_run.py` over all 22,766 samples and keep the per-sample CSV. This replaces the projection above
with the actual change list, which every later stage is checked against.

```bash
python scripts/relabel_sex_dry_run.py --from-file all_samples.txt --out relabel-sex-all.csv --rate 10
```

Measured cost, from the 514 samples fetched while building the truth panel: **2.4 range requests and 25.4 MB read per sample**,
so about **55,000 requests and 579 GB** over the atlas. The model itself costs nothing worth measuring — two gene rows summed
per cell — so this is entirely an I/O job and parallelises by sample. Reading only the XIST and chrY gene rows rather than whole
chunk runs would cut the 579 GB substantially; the figure above is what the script actually does, not a floor.

Measured throughput against the public host at the 10-requests-a-minute cap: **about 1.1 samples a minute** over a sustained
run, so the full 22,766 is of the order of **340 hours**, two weeks. (An earlier 2.2 a minute was measured over the first few
samples, whose objects were already in the local cache from building the truth panel; 1.1 is the sustained figure on samples
fetched cold, and the deep cell lines the ordering puts first are the slowest of them.) That is the rate cap talking, not the
work: Stage 0 belongs operator-side, against the store directly, where it is a few hours spread over as many workers as there
are samples to read. Run from a session against the public host it will not finish, which is what the resumability below is
for.

Two things follow for how it is run, both of which the script now does:

- **Write as you go and be resumable.** `--out` is written row by row and `--resume` skips the accessions already in it, so a run
  can be stopped, moved or restarted without losing what it has measured. A multi-day job that only writes its results at the end
  is a job that loses them.
- **Order the samples so a partial run still answers the question.** Sorting by rank-within-kind divided by that kind's measured
  change rate gives a weighted round robin: the kinds most likely to change are sampled most densely, every kind appears early,
  and studies are spread rather than taken one at a time. The first 400 samples in that order cover all nine sample kinds,
  including the three the projection currently rests on one sample each. A run truncated at any point is then a usable estimate
  rather than a depth-first walk through whichever study sorted first.

Output of the stage: a list of every sample whose call changes, with its measurements and reason, and a count of cells affected.

### Stage 1 — new sidecars under a new annotation version

Write the new sidecars as `annot_version = "a2026-12"`, leaving `a2026-10` in place:

- `labels_step.finalize_sidecar` produces the canonical sidecar at a new content-addressed key, so nothing is overwritten.
- `atlas.attach_annotations(manifest, entries, "a2026-12", default=True)` adds the new entry per sample and moves
  `annotations_default`. Old entries stay readable for anyone who pins the old version.
- Publish the amended study manifests.
- Re-ingest the cell index and rebuild the cube.

This stage is reversible by publishing the manifests again with `annotations_default` back to `a2026-10` and re-ingesting. No
byte of the old labels is destroyed at any point, which is the reason for doing it this way rather than rewriting in place.

### Stage 2 — make the two surfaces agree

Pick one of:

- **(a) Overlay in the reader.** The loader reads the sidecar named by `annotations_default` and prefers its labels over the
  `cells` columns when its annotation version is newer than the object's `meta["labels"]["annot_version"]`. Sample objects stay
  immutable, caches stay valid, and both surfaces answer version 3 immediately. The cost is one extra fetch per sample load, and
  only for samples whose versions differ.
- **(b) Rewrite the objects.** Rewrite the `cells` member of every affected sample object, accept new digests and keys, update
  the manifests and invalidate the caches. Correct, self-contained, and by far the most expensive and most disruptive option.
- **(c) Accept the divergence** and document it, with the API on version 3 and object loads on version 2 until the next
  transcode. Cheapest, and leaves two public surfaces contradicting each other on the samples the review complained about.

**(a) is the chosen option and is implemented** in `singlet/s1/label_overlay.py`, hooked into the one place the read path
builds a sample's cells columns (`client._read_sample`). (b) should be folded into the next transcode pass rather than run as a
campaign of its own; (c) would reproduce, in a different place, the problem this work exists to fix.

How the overlay behaves:

- It decides from the manifest alone, so **while the object's version and `annotations_default` agree it fetches nothing**.
  Checked against every sample of the 355 cached study manifests — 3,634 published samples — it plans no fetch for any of them,
  so merging it changes neither what a reader returns nor what a read costs until a relabel moves the default.
- It applies a sidecar only when that sidecar's `cells_digest` equals the digest of the `cells` member it is overlaying, so one
  computed against a different matrix is never used. Across 1,178 published samples the two always agree today.
- It aligns by matrix column number, not by position, and a cell the sidecar has no row for reads null — the same as an
  uncalled cell in the stored columns.
- It never fails a read. A sidecar that is missing or unreadable leaves the stored columns as they were, and the reason lands
  in `study.label_overlay_notes`.
- `SINGLET_S1_LABEL_OVERLAY=0` turns it off and reads the stored columns as written.

`tests/python/test_label_overlay.py` covers this, including end to end through the real read path: with a newer version in the
manifest a read returns the sidecar's withdrawn calls while the sample object's bytes are unchanged.

### Stage 3 — objects at the next transcode

Whenever samples are next transcoded, the `cells` columns come out at version 3 with no extra work, and the overlay from Stage 2
becomes a no-op for those samples. No separate campaign.

## Verification gates

Each gate runs before the next stage starts, and the fixtures make the first two cheap:

1. `pytest tests/python/test_sex_truth_panel.py` passes at the pinned baseline (it does today).
2. The 388 truth-panel samples, relabelled through the real path, give the same calls as the fixtures. Any difference means the
   production path and the measured path disagree, which invalidates every number in the PR.
3. Stage 0's change list contains **no sample-level male↔female flip**, and every gained call comes from a sample version 2
   called `ambiguous`. A male→female flip is structurally impossible, so one would mean a bug rather than a surprise; a
   female→male flip is possible in a narrow band and was not seen in 781 samples, so one or two would not invalidate the plan
   but each needs reading individually before the stage proceeds. `cells_flipping_sex` is expected to be non-zero and small,
   and every sample carrying it should be a mixture; one that is not is worth reading before proceeding.
4. After Stage 1, for a sample of studies: the cube's per-cell sex codes match the new sidecars, and the counts of called and
   null cells match Stage 0's prediction for those samples.
5. Spot-check the samples the review named — HeLa, T-47D, MCF-7, MDA-MB-231, WA09, K-562, A-549 — on both surfaces. K-562
   (female, 18/18 right today) and A-549 (male, 42/43) must keep their calls: they are the control for over-withdrawal.
6. Published totals recomputed and the website numbers replaced in the same change, not after it. The current claim is not
   supportable once the labels move; replacement text is in the pull request.

## Rollback

Stage 1 rolls back by republishing manifests with `annotations_default = "a2026-10"` and re-ingesting; both sidecar sets remain
addressable throughout. Stage 2(a) rolls back by disabling the overlay. Stage 2(b) does not roll back cheaply, which is the main
argument against doing it first.

## Ancestry

Ancestry is **not** part of this plan and should not ride along with it. It needs the per-donor SNP depth tables in the
restricted sidecars rather than the public count matrices, so it is a different input, a different access path and a different
review. Two things about it are already known and want decisions of their own: 20,399 samples carry a donor-level ancestry label
where the documentation claims about 1% of cells, and the 59 mixed-sex samples carry one ancestry for every cell. Under rev 2 a
sample the sex model finds mixed loses its ancestry call, so a sex relabel and an ancestry relabel interact — which is a further
reason to sequence them rather than combine them.

## Decisions this plan needs

1. **Stage 2: (a) overlay, (b) rewrite the objects, or (c) accept the divergence.** Nothing else in the plan depends on
   infrastructure the way this does.
2. **Whether `annotations_default` moves at Stage 1 or only after Stage 2.** Moving it early puts the API on version 3 while
   object loads lag; moving it late keeps the atlas publishing calls now known to be wrong.
3. **Whether ~23.7M cells losing a sex label needs an announcement**, and where — a changelog entry, a note on the website, or
   nothing.
4. **Whether the 15 known record conflicts are corrected upstream** before the relabel, so they stop being counted as labeller
   error.
5. **Who runs Stage 0**, since at the public rate cap it is about 92 hours and operator-side it is a few hours.

## Sample types the run needs

The cell-line XIST floor (0.4 per 10,000 UMIs, against 1.1 in general) applies only when the labeller is told a sample is a cell
line. Each line of the Stage 0 list is therefore `GSE GSM cell line` for a non-pluripotent line and `GSE GSM` otherwise;
`sample_type` in `scripts/label_accuracy.py` derives the type. Without it K-562 and other female lines with weak XIST lose a
correct call and gate 5 fails. The projections above used the general floor, so they overstate the calls lost on cell lines.
