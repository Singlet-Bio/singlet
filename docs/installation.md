# Installation

## Python

`pip install singlet` installs a wheel with the compiled codec (Linux x86_64/aarch64, macOS Intel/Apple silicon,
Windows). The commands below install the development version from GitHub, which builds the codec from source.

```bash
# Core package: find/load studies as AnnData, .1pz I/O, catalog snapshot
pip install "singlet @ git+https://github.com/Singlet-Bio/singlet"

# Optional extras use the same URL
pip install "singlet[analysis] @ git+https://github.com/Singlet-Bio/singlet"  # matplotlib, scanpy, statsmodels, igraph, leidenalg
pip install "singlet[torch] @ git+https://github.com/Singlet-Bio/singlet"     # PyTorch DataLoaders
pip install "singlet[zarr] @ git+https://github.com/Singlet-Bio/singlet"      # Zarr export/import
pip install "singlet[mcp] @ git+https://github.com/Singlet-Bio/singlet"       # local MCP server (singlet-mcp)
```

Installing from source compiles the `.1pz` codec extension, which needs:

- a **C++17 compiler** (GCC ≥ 7, Clang ≥ 5, or Xcode command-line tools), and
- **zstd** headers and library: `apt install build-essential libzstd-dev`
  (Debian/Ubuntu), `dnf install gcc-c++ libzstd-devel` (Fedora/RHEL),
  `brew install zstd` (macOS), or `conda install -c conda-forge zstd`.

Linux and macOS are supported. On Windows, use WSL.

Check the install:

```bash
python -m singlet        # prints the version and live catalog totals
```

The GPU module (`singlet.gpu`) is experimental. `singlet[gpu]` installs only
CuPy; the CUDA extension (`singlet.gpu._core`) must be built from source on a
CUDA 12 machine and is not produced by `pip install`.

## R

```r
# Binaries for Windows and macOS from the Singlet r-universe; no compiler needed
install.packages("singlet", repos = c("https://singlet-bio.r-universe.dev", "https://cloud.r-project.org"))

# SingleCellExperiment / SpatialExperiment objects
install.packages("BiocSinglet", repos = c("https://singlet-bio.r-universe.dev", BiocManager::repositories()))
```

From GitHub instead (downloads the whole repository, about 43 MB, so raise R's 60-second timeout; needs a C++17
compiler, zstd is bundled):

```r
options(timeout = 600)
remotes::install_github("Singlet-Bio/singlet", subdir = "r")
```

## C++ (CMake)

```bash
git clone https://github.com/Singlet-Bio/singlet.git
cd singlet

# Header-only usage (just copy include/singlet/)
cmake -B build
cmake --install build --prefix /usr/local

# In your CMakeLists.txt:
find_package(Singlet REQUIRED COMPONENTS pz fq)
target_link_libraries(myapp Singlet::pz)
```

## Building the pipeline binary

```bash
cmake -B build \
    -DSINGLET_BUILD_PIPELINE=ON \
    -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
# Binary: build/src/pipeline/singlet
```

The Python wrapper (`singlet.run_pipeline`, `singlet-process`) finds the
binary through `$SINGLET_BINARY`, then `singlet-pipeline` on `$PATH`, then a
`singlet` on `$PATH` that is not a Python script. (The Python package installs
a deprecated `singlet` command for its MCP server; it is skipped.)

## Dependencies

| Component | Required | Optional |
|-----------|----------|----------|
| Python core | numpy, scipy, pandas, anndata, requests, pyarrow, scikit-learn, zstandard, tqdm; C++17 + zstd to build | torch, zarr, tiledbsoma, mcp, matplotlib, scanpy |
| R package (`singlet`) | Rcpp, Matrix, jsonlite, curl, C++17 (zstd bundled) | Seurat |
| R package (`BiocSinglet`) | singlet, SingleCellExperiment, BiocFileCache | SpatialExperiment |
| C++ headers | zstd, zlib | htslib (pipeline), CUDA (GPU) |
| Pipeline binary | htslib, zstd, zlib, OpenMP, ncbi-vdb | LZ4, HDF5 |
