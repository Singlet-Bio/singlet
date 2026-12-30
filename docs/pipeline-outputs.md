# Pipeline output files

This page lists what `singlet ... --pipeline` writes beyond the gene count matrices. [pipeline.md](pipeline.md) shows the main
files.

## Private files

Files under `<out>/private/` hold genotypes or reads. Do not share them for human donors without checking the consent terms. The
packing functions of the Python package leave them out of `.singlet` bundles.

| Private file | Content |
|---|---|
| `private/snp_ad.*`, `private/snp_dp.*` | per-cell alt / total depth over the SNP panel |
| `private/ase_counts.tsv` | allele-specific counts per cell and SNP |
| `private/donor/donor*.vcf`, coverage maps | per-donor genotypes from demux |
| `private/mt_allele_counts.*`, `private/mt_allele_counts_rev.*` | raw per-cell chrM allele counts, all reads and the reverse-strand subset (forward = total - reverse); features `chrM:<pos>:<A/C/G/T>`; columns of non-called barcodes empty (uncalled barcodes: see below) |
| `private/mt_allele_counts_uncalled.*`, `_rev.*` | the same layout for the uncalled barcodes; written only with `SINGLET_UNCALLED_MODE=3` (off by default: the pooled file below covers the ambient mitochondrial share) |
| `private/mt_allele_counts_uncalled.tsv.gz` | the chrM allele counts of all uncalled barcodes pooled: one row per covered position (A C G T, then the reverse-strand subset), for the ambient share of mitochondrial alleles |
| `private/allsite/allele_delta_uncalled.bin`, `cells_uncalled.tsv.gz` | the all-site delta store of the uncalled barcodes (stored against the reference genome), same format as `allele_delta.bin` / `cells.tsv.gz` |
| `private/donor/donorN_callable.rle.gz` | run-length coded intervals where donor N's summed depth gives a confident genotype (panel and all-site sites): per contig a `>name` line, then `gap<TAB>length` lines (start = previous end + gap); a donor VCF can tell reference from not covered |
| `private/mt/donorN_mt_variants.vcf`, `donorN_mt_consensus.fa`, `het_site_donor_af.tsv` | mt haplotypes per donor (homoplasmic calls with DP/AD/AF/SB/NC) |
| `private/mt_sites.tsv` | every chrM site the caller looked at, with its class and the filters it failed |
| `private/editing/editing_alt.*`, `private/editing/editing_dp.*` | per-cell edited / total UMIs at the REDIportal A-to-I sites covered in called cells (rows `chrom:pos:A>G` or `chrom:pos:T>C`, genome strand); same pileup kernels and filters as the SNP panel |
| `private/editing/editing_sites.tsv.gz` | per site: strand, ref / edited UMIs and editing level over called cells, cells covered and edited, UMIs over all barcodes |
| `private/hla/hla_genotype.tsv`, `hla_allele.tsv`, `hla_allele.vcf` | sample HLA genotype from T1K (class I and II genes, allele, abundance, quality), T1K's own formats |
| `private/hla/donors/donorK_genotype.tsv` | the same per assigned donor (cells with label `donorK` and prob_max >= 0.9) |
| `private/hla/hla_candidate_reads.fq.gz` | the reads that reached T1K (k-mer prefilter on the IPD-IMGT/HLA sequences), named `idx_CB`, kept so HLA can be typed again with a newer index |
| `private/hla/hla_summary.json` | reads scanned and kept, alleles in the index and typed against (`typed_alleles`), donors typed, timings, T1K and IPD-IMGT/HLA versions |
| `private/hla/pending/` | with `--hla-defer`, and by default on the GPU engine for 5' libraries (`--hla-gpu-3p`, `--hla-gpu-5p` choose `type` or `defer`), until the CPU step has run: the candidate reads and `manifest.json` for `singlet hla --pending`. Deleted once `hla_summary.json` has landed; holds reads |

### HLA frequency prior (K=2)

T1K types against the alleles recorded in at least 2 cells of IPD-IMGT/HLA (`hlaidx/Allele_status.txt`, the release of the index): 9,881 of 30,322 alleles in release 3.66.0. 3' reads do not cover the exons that separate alleles of one group, so unrestricted T1K picks rare, mostly unconfirmed alleles over the common one. The prefilter still uses the full index. The prior is applied when `Allele_status.txt` sits in the T1K `hlaidx` directory (otherwise the full index is used and the log says so); `hla_summary.json` reports `typed_alleles` and `min_cells`. Cost: 34 of about 26,000 truth alleles in the validation sets belong to a group the prior removes, so those can no longer be called.

Validation: Geuvadis RNA-seq against Abi-Rached 2018, 29 samples typed by all four methods, 2-field accuracy over class I and DRB1/DQB1: Singlet K=2 268/268, stock T1K 99.3%, arcasHLA 89.2%. HLA-A: K=2 58/58, T1K 58/58, arcasHLA 51/58. 10x 3' libraries from donors of known type: K=2 0.914 against 0.686 for the unrestricted index (T1K's genotyper unchanged) and for arcasHLA.


`provenance.json` lists every file under `outputs` with its size and visibility. Donor labels
(`donor_assignments.tsv`) are public.

## Other outputs

| Output | Kind | What | Notes |
|---|---|---|---|
| `ambient_corrected_counts` (`.1pz` or `.mtx.gz` + features/barcodes) | matrix genes x barcodes | counts with each called cell's estimated ambient molecules removed (integer, totals preserved by largest-remainder rounding); other columns empty; raw counts untouched | `ambient_correction.h::correct_ambient_gene_level` (cluster-aware off-gene estimate, Gamma prior per cell) |
| `ambient_contamination.tsv` | table | barcode, rho, n_genes_used, cluster, n_umi, n_ambient_umi_removed (called cells) | |
| `ambient_contamination.json` | json | `estimated_contamination_fraction` = UMI-weighted ambient fraction the correction removes over the called cells that are not called doublets (`estimated_contamination_basis`, `n_cells_in_estimate`, `n_doublets_excluded`); `mean_rho_cells` is the per-cell mean; also median rho, method, profile stats. Show the per-cell `rho_total` column of the TSV, not the mean | |
| `ambient_profile.tsv` | table | ambient expression per gene (`gene_id_gene_name`) |  |
| `doublet_scores.tsv` | table | scrublet-style score (simulated doublets in PCA kNN + logistic on kNN fraction and library size), call = top `min(0.8%/1000 cells, 25%) x n x detectable fraction` | |
| `donor_assignments.tsv`, `donor/donor_assignments.tsv` | table | `prob_doublet`, `best_singlet`, `best_doublet` filled; label `doublet`; auto-K by held-out likelihood | |
| `mt_variants.tsv`, `mt_heteroplasmy` | table, matrix | heteroplasmic sites only, VAF against the genome's chrM (rCRS for GRCh38), mgatk-like filters (strand concordance, masks, per-cell significance, MAPQ gate on chrM reads) |  |
| `cell_qc_metrics.tsv` | table | per-cell metrics, including `is_doublet`, `multimapped_reads`, `mismatch_rate` (STAR nM over aligned bases of unique reads), `star_cb_reads`, `unmapped_reads`, `star_multimapped_reads`, `exonic_reads`, `intronic_reads`, `antisense_reads`, `mito_reads`, `intergenic_reads` | STARsolo `--soloCellReadStats Standard` (CB_UMI_Simple runs), `star_cell_read_stats.h`; the raw `CellReads.stats` is removed after parsing |
| `read_qc_summary.json` | json | reads whose barcode matched no passlist entry (`CBnotInPasslist`), with their genome-unique / multi counts | sample level |
| `polya_counts` (`.1pz` or `.mtx.gz`) | matrix sites x barcodes | molecules per poly(A) site cluster and cell, from unique reads whose transcript 3' end carries a soft-clipped A tail (>= 6 nt, >= 80% A); 3' protocols only | `polya_sites.h` |
| `polya_sites.tsv.gz` | table | one row per `polya_counts` row: gene, chrom, strand, mode position, span, molecules, reads, cells, `internal_priming` (>= 12 A in the 20 nt downstream or an A run >= 8, from the STAR Genome binary), `downstream_a`, `pas_motif` | flagged, not removed |
| `sj_features.tsv.gz` | table | one row per `sj_counts` junction: STAR intron coordinates, strand, motif, annotated, unique / multi reads, max overhang, `star_sj_pass` (junction in STAR's filtered SJ.out.tab = the STARsolo-comparable set), molecules, cells | all junctions stay in `sj_counts` |
| `filtered_feature_bc_matrix/` (mtx) | matrix | called cells only | `raw_feature_bc_matrix/` with `--raw-matrix` |
| `barnyard_classification.tsv` | table | species call per cell, called cells only | |
| `nonhost/nonhost_per_cell.*` | table | only EM-confirmed species are counted per cell | `nonhost_summary.json` adds `per_cell_species` and `missing_reference_fasta` |
| `nonhost/nonhost_confirmed_reads.bin` | binary (`SNCR` v2: species keys carry bit 31 for microbial species; `include/singlet/pileup/nonhost/nonhost_confirmed_reads.h`) | the cDNA reads (2-bit) with cell barcode, UMI and species id of EM-confirmed non-host species only; written only when `em_species_count > 0` and the host Bloom filter is loaded and reads with a host k-mer are left out; absent on uninfected samples | may still contain human sequence; review before sharing |
| `editing_cells.tsv` | table | per called cell: edited UMIs, total UMIs and sites covered over the REDIportal panel, and `editing_index` = edited / total (an Alu editing index over known sites) | public: a per-cell aggregate, no site-level allele counts; `rna_editing.h` |
| `editing_summary.json` | json | panel name and size, sites covered, sites with >= 10 UMIs in called cells, sample editing index and its definition | `provenance.editing_panel` records the panel path and its manifest (REDIportal version, sha256) |
| `multimap_counts` (`.1pz` or `.mtx.gz` + features/barcodes) | matrix gene sets x barcodes | molecules whose reads fit two genes, per gene set and cell; the gene counts never include them | see "Multi-mapping record" below; `multimap_record.h` |

## Reads per UMI

The number of reads behind each molecule is kept with the counts whenever UMI collapse and a gene model are on. `--no-reads-matrix`
turns these files off. The CPU and GPU engines write the same bytes.

| Output | Kind | What | In the `.s1` |
|---|---|---|---|
| `exon_reads.1pz`, `intron_reads.1pz` | matrix, same rows, columns and nonzeros as `exon_counts` / `intron_counts` | reads merged into each counted entry (uint32) | as `exon_reads_delta.bin` / `intron_reads_delta.bin`: reads minus UMIs on the called cells' nonzeros (`singlet.s1.readsvals.reads_matrix` rebuilds the matrix); the full matrices stay in the run directory |
| `reads_per_umi_hist.tsv.gz` | table, one row per barcode | molecules with 1 to 15 reads and with 16 or more (`n1` .. `n15`, `n16plus`), over every molecule the counts emit (exon and intron) | member `reads_per_umi_hist`, called cells only |

Validation against Cell Ranger 3.0's `molecule_info.h5` read counts on pbmc1k_v3, over the 1,217 cells both callers keep:

| Metric | Engine | Cell Ranger |
|---|---|---|
| Median of the per-cell mean reads per UMI | 3.59 | 3.65 |
| Molecules with one read | 21.6% | 20.9% |
| Sequencing saturation over these cells | 71.6% | 72.2% |
| Per-cell mean reads per UMI, Pearson / Spearman | 0.967 / 0.961 | |
| Pooled histogram, total variation distance | 0.014 | |

The engine counts 1.48 times as many molecules per cell because its histogram includes intronic molecules, which Cell Ranger
3.0 leaves out.


## Multi-mapping record

The gene count matrices count a molecule only when its reads are assigned to one gene. STARsolo's Unique counts make the same choice, so
reads that fit two genes go uncounted: multimappers whose alignments touch two genes, uniquely mapped reads on the shared exon of two
overlapping genes, and reads on one gene's exon inside another gene's intron (STARsolo GeneFull's gene-body set, the engine's default
`kGeneFullSet` intron rule). Gene families with near-identical paralogs lose most of their molecules this way. `multimap_counts` keeps those reads as
molecules so that a user can add them back when the data are pulled, or leave them out. The stored gene counts do not change.

Each row is a gene set, named `<gene_id>_<gene_name>|<gene_id>_<gene_name>` for two genes. Columns are the sample's barcodes, as in every
other count matrix, and values are molecule counts. Molecules are built the way STARsolo builds them in `collapseUMIperCB`: reads are
grouped by cell and exact UMI, and the molecule keeps the genes present in every one of its reads. A UMI whose reads share one gene becomes
a single-gene row (`<gene_id>_<gene_name>`), and a UMI whose reads share no gene is dropped. Reads with three or more candidate genes are
left out, as are multimappers with a secondary alignment that itself spans two genes, which keeps the record small. A multimapper is
judged on the gene set the counts use: under the default `kExonPrecedence` rule, its exonic alignments when it has any. A read that rule
counts for one gene (a retrocopy in another gene's intron, for example) is in the gene counts and never in the record. A UMI that also
has a read in the gene counts is left out as well, because STARsolo pools all of a UMI's reads and one uniquely assigned read makes the
whole UMI a unique molecule. No molecule is counted twice; the run log reports reads, molecules, gene sets, dropped UMIs and UMIs already
in the gene counts on its `[multimap]` line.

The CPU pileup collects the reads in its multimapper buffer and on unique two-gene primaries. The GPU pileup returns the same reads from
`k_resolve` and the exact (cell, UMI) keys of its gene store, and one host function (`multimap::build`) turns either into the matrix, so
the two engines write identical bytes.

Retrieval distributes the molecules over their genes in `singlet.multimap.distribute`, a port of STARsolo's `--soloMultiMappers`:

```python
b.raw_counts(gsm)                                   # unique reads only (default)
b.raw_counts(gsm, include_multimappers=True)        # + multimappers by EM
b.raw_counts(gsm, include_multimappers=True, multimappers="Uniform")
```

EM uses the cell's unique counts as the prior, with STARsolo's constants, so a molecule shared by a highly and a lowly expressed gene goes
mostly to the first. Uniform splits each molecule evenly. With multimappers included, `X` becomes float, the added part is in
`layers["multimapped"]` and `uns["multimappers"]` names the method. Samples processed before the record existed keep their unique counts and
raise a warning.

## Defaults of `--pipeline`

| Default | Value | Change it with |
|---|---|---|
| 5' constant-prefix clip | On when at least 10,000 reads spread through the file share one base per position over more than 10 bp; recorded in `provenance.clip5p` | `--no-clip5p` |
| Alignment sorting | On disk | `--bam-sort-mode` |
| SNP panel | 1000 Genomes phase 3 sites for human and a mouse panel, from `<ref-base>/pileup_indices/`; none for other or mixed species | `--snps FILE`, `--no-snps` |
| Adapter clipping | STAR `--clip3pAdapterSeq` with the protocol's template switch oligo on 5' kits | `--no-adapter-clip` |
| RNA editing panel | REDIportal v3 sites for human (GRCh38) and mouse (lifted to GRCm39), from `<ref-base>/pileup_indices/`; none for mixed species | `--editing-sites FILE`, `--no-editing` |
| HLA typing | Human samples, with T1K v1.0.10 and the index at `<ref-base>/hla/t1k`. The GPU engine writes candidate reads for a later `singlet hla --pending` | `--hla-t1k DIR`, `--no-hla`, `--hla-gpu-3p`, `--hla-gpu-5p` |
