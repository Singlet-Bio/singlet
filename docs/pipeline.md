# Running the pipeline

The pipeline takes an SRA run, a URL, or a pair of FASTQ files and writes one directory of outputs per sample. It runs on Linux.

## Build the binary

The Python package contains a wrapper, not the pipeline itself. Build the C++ program once:

```bash
git clone https://github.com/Singlet-Bio/singlet.git
cd singlet
cmake -B build -DSINGLET_BUILD_PIPELINE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The build needs a C++17 compiler with OpenMP, zlib, zstd, htslib 1.10 or later, and the NCBI VDB library with its headers. conda
provides all of them, and CMake searches `$CONDA_PREFIX`.

Then tell the wrapper where to find the program, the references, and the barcode lists:

```bash
export SINGLET_BINARY=$PWD/build/src/pipeline/singlet
export SINGLET_REF_BASE=/path/to/references
export SINGLET_WHITELIST_DIR=$(python -c "from singlet.whitelists import WHITELIST_DIR; print(WHITELIST_DIR)")
```

The barcode lists for GEM-X chemistries are not bundled. `$SINGLET_BINARY whitelists fetch` downloads them.

## References

`$SINGLET_REF_BASE` holds one directory per genome. The project does not distribute a ready-made bundle.

```text
references/
├── GRCh38-2024-A/            # human
│   ├── star_2.7.11b/         # STAR 2.7.11b genome index
│   └── genes/genes.gtf       # gene annotation used for the index
└── GRCm39-2024-A/            # mouse, same layout
```

Optional files under `references/pileup_indices/` turn on the SNP, RNA editing, and transposable element outputs of
`--pipeline-extras`. The non-host screen reads `references/nonhost/`.

## Command line

```bash
# An SRA run
singlet-process SRR11537951 --output-dir out --organism human --threads 8

# A pair of FASTQ files: the barcode read, then the cDNA read
singlet-process --reads R1.fastq.gz R2.fastq.gz --output-dir out --organism mouse

# Anything after -- goes to the binary unchanged
singlet-process SRR11537951 --output-dir out -- --min-mapq 30
```

## Python

```python
from singlet.pipeline import PipelineError, run

try:
    result = run("SRR11537951", output_dir="out", organism="human", threads=8)
except PipelineError as exc:
    print("pipeline failed:", exc)
else:
    print(result.output_dir)
```

`source` is an SRA, ENA, or DDBJ run accession, a URL, a local `.1fq` file, or a list of two FASTQ paths.

| Argument | Default | Purpose |
|---|---|---|
| `organism` | `"human"` | Selects the genome and annotation (`"human"`, `"mouse"`, or a directory name in the reference base) |
| `threads` | automatic | Worker threads |
| `enable_snps` | `True` | Counts alleles at `<genome>/snps/common.vcf.gz` when that file exists |
| `enable_pipeline_extras` | `False` | Adds donor demultiplexing, mitochondrial variants, SNP alleles, RNA editing, and HLA typing, where the reference files exist |
| `cascade` | `"off"` | Second alignment pass (`"on"` or `"auto"`) |
| `te_classify` | `"off"` | Transposable element counts |
| `nonhost` | `False` | Screens unmapped reads for viral and microbial sequences |
| `raw_matrix` | `False` | Also writes the matrix over all barcodes |
| `metadata_json` | `None` | Sample metadata to store with the outputs |
| `extra_args` | `()` | More flags for the binary |

## Outputs

```text
out/
├── exon_counts.1pz, intron_counts.1pz          # UMI counts, all barcodes
├── spliced_counts.1pz, unspliced_counts.1pz, ambiguous_counts.1pz
├── sj_counts.1pz, splice_psi.1pz               # splice junctions and exon inclusion
├── cell_calls.tsv                              # which barcodes are cells
├── cell_qc_metrics.tsv                         # quality metrics per cell
├── summary.json, provenance.json               # sample totals, versions, and parameters
├── saturation_curve.tsv
├── star_Log.final.out
└── private/                                    # genotypes and reads; do not publish for human donors
```

Read a matrix with `singlet.read_1pz("out/exon_counts.1pz")`. [pipeline-outputs.md](pipeline-outputs.md) describes every file.
`--output-format mtx`, `h5ad`, or `loom` writes those formats in place of the `.1pz` matrices.

## Known limitations

- **Barcode reads of varying length.** Versions 1.4.14 and earlier gave some reads wrong UMIs or barcodes when read 1 varied in
  length. Process such libraries again with 1.4.15 or later. A read 1 that ends inside the UMI is padded with N, and one that ends
  inside the barcode is dropped.
- **Mixed human and mouse samples.** Mitochondrial genes are recognized by the names `chrM`, `MT`, and `MT-`. In a combined genome
  that adds a species prefix to these names, the mitochondrial fraction is reported as zero.
- **Non-host reads.** Reads assigned to a microbial species can still contain human sequence. Review
  `nonhost/nonhost_confirmed_reads.bin` before you share it.
- **`singlet download --metadata-json`** rewrites the metadata file it is given and can lose values. Pass it a copy.

Current reports are in the [issue tracker](https://github.com/Singlet-Bio/singlet/issues).

## File formats

- [`.1pz`](format-1pz.md): count matrices
- [`.1fq`](format-1fq.md): compressed reads
