# GPU module (experimental)

`singlet.gpu` wraps CUDA kernels for single-cell analysis. It is experimental, and `pip install` does not produce a working copy.
Loading studies, searching the atlas, and the CPU analysis functions do not need it.

| Part | Location |
|---|---|
| CUDA kernels (header-only C++) | `include/singlet/gpu/`, `src/gpu/` |
| Python wrappers | `python/singlet/gpu/` |
| Source of the Python extension `singlet.gpu._core` | `src/bindings/python/_gpu_core.cpp` |

## Current limits

- `pip install "singlet[gpu]"` installs CuPy only. It does not compile `singlet.gpu._core`, and the repository has no packaged
  build target for that extension yet.
- Without the extension, `import singlet.gpu` gives a warning, and functions that need it raise an error.
- Some wrappers have no kernel behind them in this version. Their docstrings say so under "Limitation".

## Build the C++ library

You need the CUDA 12 toolkit (`nvcc`, cuBLAS, cuSPARSE, cuSOLVER, cuRAND) and GCC 13 or later, or Clang 17 or later.

```bash
cmake -B build-gpu \
  -DSINGLET_BUILD_GPU=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="70;80;90"
cmake --build build-gpu -j8
```

Headers that launch kernels must be compiled by `nvcc` in your own project, either as `.cu` files or with `nvcc -x cu`. The library
has been used on Linux x86_64 with V100, A100, and H100 cards.

The GPU mode of the processing pipeline (`singlet --engine gpu`) is a separate build option of the pipeline binary and does not use
this module.
