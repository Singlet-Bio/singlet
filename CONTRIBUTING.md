# Contributing

Bug reports, documentation fixes, and code are all welcome. For a larger change, open an issue first so that we can agree on the
approach.

## Set up

```bash
git clone https://github.com/Singlet-Bio/singlet.git
cd singlet
pip install -e ".[dev]"
```

The editable install compiles the codec, which needs a C++17 compiler and zstd. The C++ tests also need htslib and zlib.

## Test

| Command | What it does |
|---|---|
| `make test-python` | Python tests |
| `make test-cpp` | builds and runs the C++ tests |
| `make lint` | `ruff check` and `ruff format --check` |
| `make typecheck` | `pyright` |
| `make check` | all of the above |

For the R package, run `devtools::test()` and `devtools::check()` in `r/`. CI runs the same checks on every pull request.

## Layout

| Path | Content |
|---|---|
| `python/singlet/` | Python package |
| `r/` | R package |
| `include/singlet/` | header-only C++ library: codecs, counting, GPU kernels |
| `src/pipeline/` | pipeline program |
| `src/star/` | bundled STAR aligner |
| `src/bindings/` | Python extensions |
| `tests/` | C++ tests, Python tests, and fuzz targets |
| `docs/`, `docs-python/` | documentation |

The R package carries a copy of the C++ headers it uses in `r/inst/include/singlet/`. When you change one of those headers in
`include/singlet/`, copy the change there too.

## Pull requests

1. Branch from `main` and keep the change to one topic.
2. Add a test for each fix or feature. A change that affects counts needs a test that shows the old and the new result.
3. Run `make check`, and update the documentation if behavior changes.
4. Describe what changed and why.

Python code follows `ruff` with 100-character lines, and public functions have type annotations. C++ code is C++17 in the
`singlet` namespace.

Everyone who takes part is expected to follow the [code of conduct](CODE_OF_CONDUCT.md). Contributions are released under the
[MIT License](LICENSE).
