# Installation

## Python

```bash
pip install singlet
```

The wheel includes the compiled codec for Linux (x86_64 and aarch64), macOS (Intel and Apple silicon), and Windows. Python 3.9
or later is required.

Optional extras:

```bash
pip install "singlet[analysis]"   # matplotlib, scanpy, statsmodels, igraph, leidenalg
pip install "singlet[torch]"      # PyTorch data loaders
pip install "singlet[zarr]"       # Zarr export and import
pip install "singlet[tiledb]"     # TileDB-SOMA export and import
pip install "singlet[mcp]"        # local MCP server (singlet-mcp)
```

Check the install with `python -m singlet`, which prints the version and the current atlas totals.

### From source

```bash
pip install "singlet @ git+https://github.com/Singlet-Bio/singlet"
```

A source install compiles the codec, so it needs a C++17 compiler and the zstd headers and library:

| System | Command |
|---|---|
| Debian, Ubuntu | `apt install build-essential libzstd-dev` |
| Fedora, RHEL | `dnf install gcc-c++ libzstd-devel` |
| macOS | `brew install zstd` |
| conda | `conda install -c conda-forge zstd` |
| Windows | Visual Studio Build Tools and `vcpkg install zstd:x64-windows` |

## R

```r
install.packages(c("remotes", "BiocManager"))
BiocManager::install("SingleCellExperiment")
remotes::install_github("Singlet-Bio/singlet", subdir = "r")
```

The package compiles from source and needs a C++17 compiler (Rtools on Windows). It bundles zstd. Install `Seurat` as well if you
want Seurat objects.

## C++

The `.1pz`, `.1fq`, and `.s1` codecs are header-only.

```bash
git clone https://github.com/Singlet-Bio/singlet.git
cd singlet
cmake -B build
cmake --install build --prefix /usr/local
```

```cmake
find_package(Singlet REQUIRED COMPONENTS pz fq)
target_link_libraries(myapp Singlet::pz)
```

## Pipeline and GPU module

Both are built from source on Linux. See [pipeline.md](pipeline.md) and [gpu.md](gpu.md).
