# Chromosomal sex and genetic ancestry labels

How the two donor-level labels are produced, when they abstain, and how they are tested. Cell type is documented separately.

## What is measured, what is concluded

The labeller keeps the two apart.

**Measured** per cell, and summed per group (the sample, or each donor when genotype demultiplexing found several):

| measurement | meaning |
|---|---|
| chrY rate | UMIs of `RPS4Y1, DDX3Y, UTY, KDM5D, EIF1AY, USP9Y` per 10,000 UMIs of the group |
| XIST rate | UMIs of `XIST` per 10,000 UMIs of the group |

`ZFY`, `TXLNGY`, `NLGN4Y` and `PRKY` are summed and reported too, but are not part of the rate that decides the call: in
samples known to be female they carry most of the stray chrY UMIs, because reads of their X homologues (`ZFX`, `TXLNG`,
`NLGN4X`, `PRKX`) mismap to them.

**Concluded**, against the absolute rates a Y copy and an inactive X give at that depth
(`singlet.celllabels.sex.SexThresholds`), never against the split between the two measurements:

| chrY | XIST | label | reason |
|---|---|---|---|
| present | absent / low / untestable | `male` | `y_present` |
| absent | present | `female` | `xist_present_y_absent` |
| untestable (too few UMIs) | present, ≥ 200 UMIs | `female` | `xist_present_y_untested` |
| absent | absent / low | **no call** | `no_y_no_xist` |
| intermediate | any | **no call** | `y_intermediate` |
| present | present | **no call** | `y_and_xist` |
| untestable | not present | **no call** | `thin` |
| both sexes among the cells | | **no call** | `mixed` |

`no_y_no_xist` is the important one. A female sample that has lost XIST expression and a male sample that has lost the Y look
identical in RNA: neither has XIST and neither has chrY above the stray rate. **The absence of XIST is missing evidence, never
evidence for a Y.**

### Mixed samples come first

Before any group-level call, the group is tested for cells of both sexes: cells whose own chrY count no stray rate explains
(Poisson tail at `cell_p_stray`) against cells with XIST and no chrY. When both are present in quantity, the group gets no
call, its cells are labelled one by one from their own evidence, and cells with no evidence of their own stay unlabelled. This
catches pooled donors without demultiplexing, sex-mismatched grafts and co-cultures. The sample-level finding also blocks the
ancestry call, since a mixed sample is more than one person whatever its depth table shows.

A group that is **not** mixed gives its call to all of its cells, including the many with no XIST or chrY UMI at all, which is
how shallow data gets a sex at all. A cell whose own counts contradict its group, or that carries substantial XIST and chrY at
once, is `ambiguous`.

## Genetic ancestry

Same design. The model (supervised admixture over the 1000 Genomes super-populations, from the per-donor SNP depths in
restricted storage) is unchanged; what changed is that it abstains instead of reporting a label it cannot support:

| reason | what it means |
|---|---|
| `shallow` | fewer than `MIN_SITES` sites with any depth |
| `alt read fraction` | the depth table is defective (no alternate reads over the panel, or far too many) |
| `pooled` | many allele fractions between the genotypes **and** more sites showing both alleles than one person has |
| `altered genome` | far fewer sites showing both alleles than one person of the fitted ancestry would (loss of heterozygosity in a cancer line), or allelic imbalance without a pool's excess heterozygosity |
| `unstable` | the estimate does not survive resampling the sites (bootstrap agreement below `STABILITY_MIN`) |
| `uncertain` | proportions the label rule cannot place, and not a mixture of ancestries either |
| `outside reference` | besides that, no reference individual resembles them |
| `mixed-sex sample` | the sex labeller found cells of both sexes in a sample with no demultiplexing |

A stable mixture is still reported as `admixed` (HANCESTRO:0306). Before this version, `uncertain` and `outside reference` were
both reported as `admixed`, and the bootstrap was computed but never used to withhold a call.

Ancestry is a **donor-level** label: every cell of a donor carries the donor's label. It says nothing about an individual
cell, and in an altered genome (most cancer lines) it is an estimate of the genome in the dish, not of the person it came
from.

## Output and compatibility

The label table is unchanged (schema 2). A no call is a **null** `sex_chrom` / `sex_score` (`ancestry_hancestro` /
`ancestry_prob` for ancestry), which the format has always allowed and which the atlas index already shows as `unknown`; it is
not a new value and no reader has to change. `ambiguous` keeps its meaning: a cell whose own evidence conflicts.

The reason behind every call and every abstention is in the per-sample annotation summary (`sex.groups[<group>].reason`,
`sex.cell_reasons`, `ancestry[<donor>].reason` and `.status`), not in the per-cell table.

Versions in `model_version`:

| version | sex | ancestry |
|---|---|---|
| `singlet-annotate=0.2.0` | `sex=xist-chrY-split/2` | `ancestry=1kgp-supervised-admixture/1/...` |
| `singlet-annotate=0.3.0` | `sex=y-rate-xist/3` | `ancestry=1kgp-supervised-admixture/2/...` |

The pipeline's own C++ caller (`include/singlet/pileup/sex_calling.h`, which writes the legacy `sex_call.json`) applies the
same thresholds and returns the same reasons, with one deliberate difference: it also requires two distinct chrY genes before
it calls a Y present, which the Python group call does not (the committed fixtures store a chrY total, not per-gene counts, so
the truth panel cannot measure that requirement). The two are separate implementations of one decision table and are kept in
step by hand; only the Python side is measured against the truth panel. The atlas labels have never come from the C++ file.

## The truth panel

`tests/python/data/sex_truth/` holds public samples whose chromosomal sex is known from outside the reads — Cellosaurus cell
lines and GEO samples with a stated donor sex — as small fixtures of per-cell UMI, XIST and chrY counts (a frequency table of
`[umis, xist, chry, chry_all, n_cells]` rows, library sizes binned; a few kB each, no barcodes, nothing individual beyond what
the public atlas already carries).

`tests/python/test_sex_truth_panel.py` re-runs the labeller on them in CI, offline, and fails when accuracy or coverage falls
below the baseline in `panel.json` — on the held-out studies as well as overall — or when a sample that used to be called
correctly stops being. Studies are split into training and held-out halves by a hash of the accession, so every sample of a
study lands on the same side and thresholds fitted on one half are reported on the other.

```bash
python scripts/sex_truth_panel.py fit      # thresholds from the training studies
python scripts/sex_truth_panel.py report   # accuracy and coverage, per split and stratum
```

### What it measures

On the 388 samples committed here, with the thresholds above:

| samples | coverage | accuracy on calls |
|---|---|---|
| threshold-fitting studies | 0.66 | 0.91 |
| **held-out studies** | **0.64** | **0.96** |
| all | 0.65 | 0.94 |

Version 2 on the same 388 samples: coverage 0.91, accuracy 0.82 (65 wrong — 54 female samples called male, 11
male called female). Version 3 is wrong on 15, and in every one of those the measurement contradicts the record by orders of
magnitude (a chrY rate at the level of a Y copy in a sample recorded as female, or an inactive X and no chrY in one recorded as
male); they are listed with their measurements in `panel.json` under `known_truth_disagreements`, and they stay in the accuracy
figures. The panel is deliberately enriched in cell lines, so it is harder than the atlas as a whole.

Coverage is not uniform, and the panel says where it is low:

| sample kind | known sex | samples | called | coverage | accuracy on calls |
|---|---|---|---|---|---|
| primary | female | 80 | 69 | 0.86 | 0.99 |
| primary | male | 80 | 76 | 0.95 | 0.95 |
| other cell line | female | 71 | 19 | 0.27 | 0.74 |
| other cell line | male | 44 | 26 | 0.59 | 0.96 |
| pluripotent line | female | 50 | 8 | 0.16 | 0.50 |
| pluripotent line | male | 46 | 42 | 0.91 | 1.00 |
| organoid | female | 7 | 4 | 0.57 | 1.00 |
| organoid | male | 7 | 6 | 0.86 | 1.00 |

Strata with fewer than five samples in the panel are left out of this table. A female pluripotent or cancer line that has lost XIST carries no evidence of either sex, so it gets no call. That is the
intended behaviour — version 2 called those samples male — but it is the reason coverage on female lines is low, and raising it
needs evidence this model does not have (chrX dosage, or the genotypes, which are not public).

To add another label with known truth: write a fixture of the same shape with the measurements that label needs, add its
accession to the baseline's `correct` list, and the CI test picks it up.

## Relabelling published samples

Published samples can be relabelled **without the reads**. Everything the sex model needs is in the stored count matrix of the
`.s1` sample object, so a relabel reads those objects and rewrites the label sidecar; the FASTQs and the pipeline are not
involved. Ancestry needs the per-donor SNP depth tables in the restricted sidecars, which are also stored, so it too needs no
reads — but only where such a sidecar exists.

`scripts/relabel_sex_dry_run.py` reports, per sample, the published call, the call the current model makes from the same
matrices, and how many cells would change. It only reads; it writes nothing to the store.

One caveat worth knowing before planning one: the labels live in two places. The `cells` member of each sample object carries
`sex_chrom` and `sex_score`; the sidecar is what the atlas cell index and the API answer from. Rewriting only the sidecar would
make the two disagree, so `singlet.s1.label_overlay` has a reader prefer the sidecar named by the manifest's
`annotations_default` whenever its annotation version is newer than the one the object was written with. That lets a relabel
write sidecars and move the default without rewriting the content-addressed sample objects, and it fetches nothing at all while
the two versions agree. `relabel-sex-plan.md` works through the staging and the cost.
