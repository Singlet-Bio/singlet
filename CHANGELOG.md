# Changelog

All notable changes to the singlet project.

## [Unreleased] — Sex and ancestry labels: a call only where the evidence supports it

**The problem.** Chromosomal sex (label version 2, `sex=xist-chrY-split/2`) was decided by the *split* of XIST UMIs against
chrY UMIs, with no minimum chrY rate. A sample with no XIST was therefore judged on its stray chrY reads alone — ambient RNA,
index hopping, and reads mismapped from the X homologues of `ZFY`, `TXLNG`, `NLGN4X` and `PRKX` — and came out male. Loss of
XIST expression is common in cancer lines and in pluripotent cultures, so female lines were called male: HeLa in 11 samples of
11, T-47D 19 of 19, MDA-MB-231 41 of 53, MCF-7 24 of 39. Over the 804 samples of Cellosaurus female lines in the atlas, the
label was right in 44% of the samples it called; male lines were right in 97%. A sample's whole group also inherited one call,
so a sample holding cells of two sexes got one sex for all of them.

**Sex, label version 3 (`sex=y-rate-xist/3`).** What is measured (the chrY rate and the XIST rate, per 10,000 UMIs) is now
separate from what is concluded (chromosomal sex), and the conclusion is drawn against the absolute rate a Y copy gives at that
depth and the stray chrY rate measured in samples known to be female — not against the split. A sample with neither a Y nor
XIST gets **no call** with the reason `no_y_no_xist`, because a female sample that has lost XIST and a male sample that has
lost the Y look identical in RNA; the absence of XIST is never evidence for a Y. The other abstentions are `y_intermediate`
(chrY above the stray rate but below a Y copy), `y_and_xist`, `thin` and `mixed`. Cells of both sexes in one group are now
detected *before* any group-level call, from each cell's own evidence; such a group gets no call and its cells are labelled one
by one. `ZFY`, `TXLNGY`, `NLGN4Y` and `PRKY` are still measured and reported but no longer decide a call: in female samples
they carry most of the stray chrY UMIs. The pipeline's C++ caller (`sex_call.json`) applies the same thresholds and reports the
same reasons.

**Cell lines, and accuracy by sample type.** A sample known to be a (non-pluripotent) cell line is judged with a lower XIST floor
(`call_sex(..., sample_type="cell line")`, `SampleInput.sample_type`), which doubles the female lines called without adding a wrong
call; a male line that has lost its Y still gets no call. A Y now needs two chrY genes above the stray rate. The accuracy of both
labels by sample type is recorded in `docs/label-accuracy.tsv` (`scripts/label_accuracy.py`) and checked in CI.

**Ancestry (`ancestry=1kgp-supervised-admixture/2`).** The model is unchanged; it now abstains with a reason instead of
reporting a label it cannot support: `shallow`, `pooled`, `altered genome` (loss of heterozygosity, as in most cancer lines),
`unstable` (the estimate does not survive resampling the sites — computed before, but never used to withhold a call),
`uncertain`, `outside reference`, and `mixed-sex sample` when the sex labeller finds two sexes in a sample with no
demultiplexing. Proportions that the label rule could not place used to be reported as `admixed`; only a stable mixture is now.

**Standing test.** `tests/python/data/sex_truth/` holds public samples whose sex is known from outside the reads (Cellosaurus
lines, GEO's stated donor sex) as small fixtures of per-cell UMI, XIST and chrY counts.
`tests/python/test_sex_truth_panel.py` re-runs the labeller on them offline in CI and fails when accuracy or coverage falls
below the recorded baseline, on studies held out from the threshold fitting as well as overall. `scripts/sex_truth_panel.py`
builds the fixtures, fits the thresholds and prints the report; `scripts/relabel_sex_dry_run.py` lists which published samples
and cells a relabel would change, without writing anything, and `docs/relabel-sex-plan.md` stages the relabel of published
samples, with its measured cost and the surfaces it has to keep in step. Nothing is relabelled by this change.

**Reading the newest labels without rewriting the objects.** A sample's labels are stored twice: as columns of the `cells`
member, which is what a reader returns, and in the label sidecar, which is what the atlas cell index and the API answer from.
`singlet.s1.label_overlay` lets a reader prefer the sidecar named by the manifest's `annotations_default` when its annotation
version is newer than the version the object was written with, so relabelling can write sidecars and move the default without
rewriting content-addressed sample objects. It decides from the manifest alone and fetches nothing while the two versions
agree, which is every published sample today; it applies a sidecar only when its `cells_digest` matches the `cells` member it
is overlaying; and it never fails a read. `SINGLET_S1_LABEL_OVERLAY=0` turns it off.

**Compatibility.** The label table is unchanged (schema 2): a no call is a null `sex_chrom` / `sex_score`, which the format has
always allowed and the atlas already shows as `unknown`. `ambiguous` keeps its meaning. `singlet-annotate` is 0.3.0, and
`model_version` says which version produced a row; samples labelled by version 2 keep that label until they are relabelled.
`SexResult` now carries `label` (`None` where there is no call), `score`, `reason` and per-group measurements; `p_male` remains
as a property. See `docs/cell-labels-sex-ancestry.md`.

## [1.4.14] — Visium in the Squidpy layout, and natural contrasts from any annotation

This release carries loader and catalog features only. The native engine is the same as 1.4.12 and does not include
the read-1 encoder fix, which is held for a separate 1.4.13 release.

**Spatial author files.** `singlet.load("GSE…")` on a Visium study returns the `spatial` modality by default (for samples
that carry `spatial_positions.tsv`; other samples are unaffected) in the layout Squidpy and `sc.pl.spatial` read.
`obsm["spatial"]` holds full-resolution pixel coordinates `(x, y)` from the authors' Space Ranger positions file when GEO has
one (NaN for spots it lacks), otherwise the slide grid `(array_col, array_row)`; `obsm["spatial_grid"]` always holds the grid.
`obs` gains `library_id` (the GSM) and `in_tissue_source` (`"authors"` or `"singlet"` per spot); `in_tissue` is the authors'
flag where matched and singlet's count-based call elsewhere. `uns["spatial"][gsm]` has `images` (`hires` and `lowres`, float32
in [0, 1] for PNG, decoded with Pillow, or imageio or matplotlib when Pillow is missing), `scalefactors`, and `metadata`
(`positions`, `in_tissue_source`, `source_urls`, `note`). The files are stored on the data host and verified by sha256.
`spatial_images=("lowres", "hires")` chooses which images to download; `()` loads none. The new
`singlet.s1.spatial_files` module holds the matching and fetching code.

**Changed.** The `spatial_summary.json` content that used to be `uns["spatial"][gsm]` is now
`uns["spatial"][gsm]["metadata"]["singlet_summary"]`.

**Fixed.** Visium samples whose `spatial_positions.tsv` lists every slide spot (4,992 rows) while the cells table holds fewer
spots (for example GSM7998254) failed to load the `spatial` modality. Rows are now matched to the cells table by barcode.

**`singlet.atlas.contrast`.** `atlas.contrast({"disease": "COVID-19"}, {"donor_status": "healthy"})` asks singlet.bio
how two groups of samples meet: the studies that hold both, the studies that hold only one, the curated contrasts of
those studies, a control matched on organ, sample source and assay, and the fields on which the groups still differ.
Leave the second group out and the control is suggested (the reference side of a curated contrast, vehicle or
non-targeting controls of a perturbation, healthy donors for a disease). `atlas.fields()` lists every field with its
ontology and coverage, and `atlas.search_cells(where)` counts cells by any of them, including the new `sample_source`,
`tissue_general`, `suspension_type`, `perturbation_type`, `perturbation_agent`, `design_level` and `contrast_group`.
The R package has the same `singlet_contrast()`, and the MCP server the same `build_contrast` tool.

## [1.4.12] — `read_cells`, for the cells downloaded from singlet.bio

**`singlet.read_cells`.** `adata = singlet.read_cells("singlet_cells_….zip")` opens what the search page at singlet.bio
and the `export_cells` link hand out: one zip, the folder it unzips to, a folder of downloads, or a list of them. Parts of
the same layer are stacked; layers (counts, spliced, unspliced) are joined on the cells they share; every gene of the
layer is kept, all-zero genes included, so downloads compare and merge as they are; a download split into groups gets a
`group` column. Layers from different searches (no shared cells) are refused with a message; cells only some layers have
are left out with a warning. The R package has the same `singlet::read_cells()` (SingleCellExperiment, or Seurat with
`as = "seurat"`).

**PHATE on scikit-learn 1.10.** `singlet.phate` passes MDS the distance keyword the installed scikit-learn takes
(`metric` from 1.10, `dissimilarity` before).

## [1.4.11] — `singlet.atlas`, the public name of the atlas cell index client

**`singlet.atlas`.** `from singlet import atlas` gives `atlas.find_cells`, `atlas.count_cells`, `atlas.gather`,
`atlas.Index` and the client's other public names: the same objects as `singlet.s1.atlas`, which keeps working. Code
that fetches the cells of a search no longer has to name the storage format in an import. `import singlet` alone does
not load the client; `singlet.atlas` is resolved when first asked for. The three retired placeholders of the old
`singlet.atlas` (`index`, `sample`, `search`) keep their names and still raise `NotImplementedError`.

## [1.4.10] — Visium calls every measured spot

**Visium called set.** A Visium sample's called spots no longer come from the count-based tissue estimate. That estimate
splits a slide in two when the whole capture area is tissue (GSM6210840: authors 4,992 spots, singlet 2,023). The called
set is now the authors' `in_tissue` spots when their Space Ranger positions file is given, else every slide spot with at
least `--visium-min-umi` UMIs (default 100). Recall of author spots is at least 0.98 on all six Visium samples with author
matrices. The count estimate stays as `in_tissue_count` and `tissue_prob` in `spatial_positions.tsv`, which also gains a
`called` column; `in_tissue` is the authors' flag when given, else the count estimate. `call_method` is
`visium_spaceranger` or `visium_min_umis`, and `spatial_summary.json` gains `called_spots`, `call_method`, `min_umis` and
`tissue_spots_count`.

Non-Visium outputs are byte-identical to 1.4.8 and 1.4.9.

## [1.4.9] — H100 fill: the pool's memory gate counts cold page cache

**gpu-pool admission.** The host-memory gate now counts free memory as the smaller of the node and the job cgroup, each as
free pages plus 0.9 of the clean inactive file cache plus the cache share of the active file cache, so a node whose memory is
mostly cold page cache no longer holds samples back. The job term bounds admission by the job's own memory limit. The same rule
applies in the peak-model gate (`SINGLET_POOL_PEAKADMIT=1`). Every run of a multi-run sample has its input page cache dropped
after decode, not only the first. `SINGLET_POOL_INACTIVE_SHARE=0` restores the 1.4.8 gate. Sample outputs are unchanged: through gpu-pool, 1.4.9 and
1.4.8 gave identical outputs on pbmc2m, pbmc10m, pbmc1k_v3, pbmc1k_cite_v3, pbmc5p_v1, neuron1k_v3 and nuclei2k_v2.

**Peak-model gate back-off.** `SINGLET_POOL_PEAKADMIT=1` admits on measured held peaks, so it packs a node closer to its
limit. Unset it (the default gate above takes over) at the first sign of memory pressure: an `oom` or `oom_kill` increment
in the job cgroup's `memory.events`, an item ending on signal 9 (exit 137), or node free memory under 10 GiB for over 60 s.

## [1.4.8] — Parse WT v2, no silent read loss, strand fraction

**Parse WT v2.** A Parse barcode read is no longer trimmed to 66 nt, which dropped barcode round 1 (bases 78-85) and left no
cells. Round-1 random-hexamer barcodes merge into the oligo-dT barcode of the same well (table from pachterlab/SBP_2025,
BSD-2; see NOTICE). On GSM7873661 (GSE246624) singlet calls 1,293 cells against split-pipe's 1,310 for that sublibrary
(1,290 shared, median UMIs per shared cell within 2 %, log-UMI r 0.996).

**Encoder.** The generic two-read path now applies every R1/R2 swap the probe decided, not only the whitelist one; it
had left cDNA in R1 for a run that the detection-score swap fixed but that missed the fast path. A run whose read layout
changes partway (a second flow cell with fewer cDNA cycles) no longer loses its off-layout spots: 1,024 sampled rows flag
such runs, which write R2 as variable length and read each off-layout spot from its own segments (GSM4955614 136.6 M →
211.7 M spots, GSM5672477 68.2 M → 253.3 M). Every spot is written or counted under a named discard, logged as
`[1fq-encode] accounting:` and written to `<output>.accounting.json`. Runs with one layout keep the old path and bytes.

**Outputs.** `summary.json` gains `strand_sense_fraction_3p` (sense share of strand-informative reads, relative to 3'
orientation: about 0.9 for 3', 0.1 for 5') and `strand_informative_reads`.

**Build.** The GPU target builds again (`stitch.cuh` moved into `src/engine_gpu` after #277), and CI builds it.

Outputs are byte-identical to 1.4.7 on the 3' and 5' identity fixtures.

## [1.4.7] — 10x guard bar at 25 %

**Fix.** The 10x whitelist guard now overrides a non-10x call when a 10x list holds 25 % of barcode reads exactly (was 40 %).
A 10x 5' v2 library whose 150 nt barcode read hits the v2 list in about 40 % of reads (SRR30855730) stayed rejected as Microwell-seq
at the old bar. The highest non-10x hit seen is 8 % (inDrop). When the guard does not fire but a 10x list reaches 5 %, the best
rate is logged. Samples already detected as 10x are unchanged. (1.4.6 was tagged with this change but did not compile and was
never built or released.)

## [1.4.5] — 10x guard reads both reads and single-segment layouts

**Fix.** The 1.4.3 guard looked only at the read detection treated as the barcode read, and skipped single-segment layouts, so
both rejects it was written for were still rejected. It now checks both reads (a barcode in R2 of a 150/150 pair sets
the swap flag the encoders honour, and the 3'/5' check runs on the swapped reads) and runs in concat mode (a 33 nt barcode read
with a variable cDNA read). List loading has a 30 s wall-clock budget. Samples already detected as 10x are unchanged.
(1.4.4 was tagged with this change but did not compile and was never built or released.)

## [1.4.3] — 10x whitelist guard in protocol detection

**Fix.** Auto-detection no longer sends a 10x library to a non-10x chemistry when a 10x whitelist holds at least 40 % of its
barcode reads exactly. A 33 nt v2 Read 1 went to Drop-seq and a 150 nt v2 Read 1 went to Microwell-seq, so the pre-gate rejected
both (Beta production run protocol-detect panel, 2026-11-23). The guard runs only when the detected protocol is not a 10x protocol, so a
sample already detected as 10x is unchanged; outputs are byte-identical to 1.4.2 on the identity gate.

## [1.4.2] — host memory and chimeric throughput

**Speed and memory.** Each change has a switch that restores the old behavior (`=0`).
- Lower host memory per deep item on the GPU path: lean slices dropped per chunk, 16-bit clip amounts, early frees, compacted
  auxiliary arrays, early release. A 1,000 M-read item peaks at 214 GiB instead of 271.
- The records phase is built in record chunks when it exceeds the GPU budget, instead of falling back to the CPU.
- The CPU engine's sequence cache also covers reads that contain N.
- `--chimeric`: each distinct read is mapped once, the pair loop is pruned exactly, and the pass reuses the pool's resident genome.
- An optional peak-model memory admission gate for the GPU pool (`SINGLET_POOL_PEAKADMIT=1`, off by default).

Outputs are byte-identical to 1.4.1 on the identity gate.

## [1.4.1] — gpu-pool memory admission

**Fixes.**
- `singlet gpu-pool` reads the host-memory limit of a Slurm job from every ancestor of its cgroup instead of the leaf alone. Under
  Slurm the limit sits on the job's cgroup while the process runs in a child with no limit of its own, so the pool saw the whole
  node and could admit more deep samples than the job's memory held. The smallest headroom among the ancestors now wins (cgroup v2
  and v1).
- The memory estimate of a sample made of several runs counts the reads of every run, not only the first.

Admission only: no counting, alignment, output or format change; outputs are byte-identical to 1.4.0.

## [1.4.0] — GPU node throughput and robustness

**Speed.** The GPU pipeline is faster per node with byte-identical outputs: on a 300 M-pair 3' library, an H100 node goes from
6.3 to 9.1 M read pairs/s (whole run). The work spans the mapping slot hold, pileup and all-site overlap, and the end-of-run
stage graph.

**Reliability.**
- `singlet gpu-pool` admits samples against a node-wide host-memory budget estimated from each sample's read count, and limits
  transparent huge pages under memory pressure. Mixed batches of deep and shallow samples no longer livelock a node.
- The GPU hand-off pass, mapping lanes and Solo recover from device out-of-memory by smaller chunks and bounded waits instead of
  failing the sample.
- A 110-sample mix from 2 M to 1.3 G pairs completes 110/110 on one node.

**Devices.** The GPU engine is built for Volta through Hopper (sm_70-90) and accepts compute capability 7.0 and up with at least
30 GiB of device memory. Any other device takes the CPU route, with the reason given by `singlet gpu-probe`. The identity gate
passes on V100S, RTX 8000 and H100.

**HLA.**
- Typing can be turned off per chemistry (`--hla-gpu-3p off`).
- Candidate reads can be capped by even-stride sampling (`--hla-max-reads`).

Every change has a switch that restores the earlier path. See .

**Fixes.**
- Donor demultiplexing no longer splits one subject into several donors. When the auto-K search finds several donors it searches
  again without the SNPs in the extended MHC (GRCh38 chr6:28.5-33.5 Mb) and reports one donor if nothing is left. The final fit and
  every output use all SNPs. Donor labels are stored metadata: no count table or cell call changes.
- Counting-parity sweep scripts and a diagnostic for the remaining counting gaps.
- Calls: the shallow cells that stay out of the ambient cluster fits are now those below 30% of the median depth (was 10%),
  and `doublet/score_v2` takes the Scrublet score (MIT port, credited in NOTICE) as an eighth input. The ambient and doublet
  files change; no count output does.

## [1.3.9] — bacterial and fungal species keep their own ids in the non-host screen

The bacterial and the fungal sketch index both number their species from 1, and the engine joined them without an offset.
Every bacterial record was published under kingdom FUNGAL, and fungal ITS or rRNA hits with an id up to 10,995 were counted
under the bacterium with that id. The fungal ids are now read with bit 30 set when the two indexes are joined, on the CPU and in
the GPU classify kernel, so each species has one id, one name and one kingdom. The index files are not rebuilt and output ids
stay the id in the species' own index. Count tables, cell calls and every file outside the non-host tables and members equal
1.3.8. The `nonhost_confirmed_reads` member writes the fungal bit in the species key of a confirmed fungus.

## [1.3.8] — concurrent end-of-run stages and a bounded pileup host half

Two speed changes on 1.3.7 with byte-identical outputs. The end-of-run stages (cell calling, ambient, doublets, donor
demultiplexing, TE, editing, donor files and the all-site export) run side by side, with `--tail-threads` /
`SINGLET_TAIL_THREADS` setting their thread count. The host half of the GPU pileup builds per-partition runs and merges them
once, which removes the quadratic copy at deep samples. Outputs equal 1.3.7 apart from run metadata.

## [1.3.7] — the Research Beta engine

The Beta engine: the 1.3.6 storage safeguards (per-barcode uncalled mt counts off by default, run-length coded callable
mask) combined with the faster freeze candidate (deep-sample memory path, alignment, host-cost and HLA typing work, a 2-bit
read store with an exact N mask, and the deep pileup). HLA typing uses the `t1k-p3b` route. Outputs equal 1.3.5 apart from
the storage files and `pileup_stats.json` metadata.

## [1.3.5] — the Research Beta freeze (date set at the tag)

The launch candidate of the Research Beta engine, on top of `main` at 1.3.4. The client APIs are those of 1.3.4 plus the
additions below. Every entry derives from a merged change.

- **Engine.** The all-site pass has a device route (discovery and counting on the GPU, with a host fallback), the GPU pool
  shares one device index by default, and the stream loop stages UMIs in a flat table. New intron rules add chrM
  precedence, transcript compatibility and STARsolo Gene's gene set (the default set is 61837). Whitelist lookup follows one
  order for encode, download and run. Chimeric junctions carry transcript-strand names, a canonical call set, the Arriba
  blacklist and a recurrent flag. TE counts, allele outputs, RNA editing and HLA typing (by chemistry, 3' on the node and
  5' deferred) are folded in, the B20 confidence policy is applied, and the V(D)J IG barcode floor is added with its
  preregistered addenda. The nonhost cache copy runs in-process instead of through `cp`.
- **Clients.** Atlas readers take `io_threads` in Python and R; `write_s1(gene_pack=)` writes files that read
  back; cell lines carry their line as cell type; a truncated range body is requested again, `load_sample` falls back
  to `load`, and `~/.singlet/api_key` is read (issue 73). A `CITATION.cff` and how-to-cite sections are added.
- **CI.** Python 3.9 runs on `ubuntu-24.04`; `actions/checkout`, `cibuildwheel` and `download-artifact` are updated
  (#183 to #185).
- **Removed.** The retired `singlepress` extension, `singlet.derive`, and the unused `singlet.adt.chemistry` and
  `singlet.adt.gex` modules.

### Also in this release

- **Cell lines carry their line as cell type.** The labeller was trained on primary tissue, so on a cultured cell line it gave
  the nearest primary type, often wrong (K-562 cells came out as "transit amplifying cell"). With sample facts on (the
  default), every cell of a cell-line sample now has `cell_type` / `cell_type_deepest` = the line's name and
  `cell_type_ontology_term_id` = its Cellosaurus id (or `cultured cell` / `CL:0000010` when the GEO record does not name the
  line); level 0, no score, no path. Python `singlet.s1.sample_facts.relabel_cell_lines`, R `load` / `singlet_cells`, as on
  singlet.bio. `sample_facts=False` keeps the labeller's calls.
- **Run metadata is kept apart from data** (summary.json schema 1.2). `memory_tier` described the process that ran, bucketed
  from its peak RSS, so two runs of the same input near a tier boundary wrote different summary.json files. It now lives in
  `private/run_metadata.json` with the peak RSS and the timings; summary.json keeps `peak_rss_gb` and its timing keys where they
  were. `provenance.json` gains a `run` block (timestamp, host, timings, peak RSS and the output inventory with `bytes_public`)
  whose note says these vary between runs. `--memory-tier` still sets the value, now written to the private file.
- **`read_stats.tsv` uses one set of definitions on every input route.** The align row's `reads_in` is the number of reads
  given to STAR (the stored reads of the `.1fq` input), and its `reads_out` counts mapped reads without secondary alignments.
  The CPU FIFO and STAR-ingest routes used to fall back to the number of BAM records, which also counts multimapped
  secondaries, so the same sample showed a larger `reads_in` there than on the GPU route.
- **The content probe sees the same reads on every decode route.** The ingest route sampled one read per stride, while the
  decode routes offered every read to the content-hash sampler; both now offer every read, so the probe's read set (and
  everything derived from it) matches between routes.
- **`write_s1(gene_pack=)` writes files that read back, and refuses ids it would lose (Python and R).** The member meta
  had no `names.rows`, so a reader took a gene-level matrix's rows to be the pack's exon rows. `read_s1` then failed
  with "vocabulary pack ... is not installed", even with the pack installed. Ids that were not the pack's were accepted
  and silently replaced by the pack's names.
  - `write_s1` now resolves the pack: installed, or downloaded from data.singlet.bio. It accepts the ids only if they
    equal the pack's gene table (`names.rows.member"genes"`) or its rows (the pack's member, such as `"exon"`). Any
    other ids, or a pack it cannot find, raise `ValueError` (an error in R).
  - `read_s1` reports a row count that does not fit the pack as that, not as a missing pack.
  - Files written with gene-level ids and a pack by 1.3.3 or earlier have no `names.rows`, so they read only with
    `genes=`.

## [1.3.4] — 2026-11-06: the production engine on `main`

The engine that processed Research Alpha and the Research Beta pilot is now on `main`. The Python
and R client APIs are unchanged from 1.3.3.

- **Alignment and counting.** STAR's sorted BAM is replaced by an unsorted stream into the pileup for CB/UMI protocols
  (#63; `--sorted-bam` opts out), with counts that no longer depend on the worker count. The Beta aligner profile
  adds Cell Ranger 4 clipping, a junction guard and a mismatch cap per protocol, and splice junctions count only
  uniquely mapped molecules. Exon/intron counts keep the legacy split, and alevin-fry USA labels are published
  as spliced, unspliced and ambiguous matrices.
- **Cell calling and per-cell features.** In called_v2 2.2, `is_cell` is the EmptyDrops_CR call, with extra low-RNA
  calls in `called_lowrna`. Other per-cell additions are a frozen cross-study doublet stacker,
  per-cell ambient RNA estimates, a cell x gene reads-per-UMI matrix as a compact `.s1` member and ancestry labels from a rule trained on 1000 Genomes.
- **Genotypes and donors.** The donor genotype call follows cellsnp-lite's posterior cut, and EM and donor
  demultiplexing are deterministic.
- **Other modalities.** ATAC, Multiome and Visium processing and QC, HTO demultiplexing, CRISPR guide
  matching and SPLiT-seq and inDrop geometry. ADT, HTO, CRISPR, V(D)J, ATAC and spatial modalities are
  registered, and the `singlet.adt`, `singlet.vdj` and `singlet.crispr` packages are included without pipeline
  wiring.
- **Non-host reads.** The screen keeps classified and EM-confirmed reads. The non-host index cache is now
  copied in-process rather than through a shell command, which closes a CodeQL command-injection alert.
- **Optional GPU engine.** `singlet --engine gpu` runs STAR's mapping and the pileup on CUDA with identical outputs. It is off by default and needs a CUDA build.
- **Robustness and throughput.** Fixes cover a FIFO race that gave STAR zero reads, the stall watchdog in every
  phase and wrong-strand libraries restarting on the sorted path. The finalize step uses less memory, and protocol detection keeps trimmed 10x barcode reads as 10x. The scATAC whitelist ships
  gzipped.
- **Atlas re-run tooling** : per-run `.1fq` input, staged `.1fg2` encoding, a
  multi-sample GPU drain worker, companion-library fetch and immutable engine builds identified by
  commit.
- **CI.** Python 3.9 is tested on `ubuntu-24.04` because `ubuntu-latest` (26.04) has no 3.9 toolchain, and one failing
  Python version no longer cancels the others.
