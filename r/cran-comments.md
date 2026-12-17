## Submission

This is a new submission: the first CRAN release of 'singlet' (version 2.0.0), the R client for the Singlet single-cell
RNA-seq atlas (<https://singlet.bio>). Earlier versions (1.x) were distributed on GitHub only; 2.0.0 drops the Bioconductor
classes from this package (they move to a separate Bioconductor package, BiocSinglet, which will import this one) so that
it depends on CRAN packages only.

The name 'singlet' has never been used on CRAN (no current or archived package). An unrelated GitHub-only package of the
same name (github.com/zdebruine/singlet, by the same maintainer) is being renamed.

## Test environments

- GitHub Actions, `R CMD check --as-cran --no-manual` (`.github/workflows/R-CMD-check.yml`): ubuntu-latest (R release,
  devel, oldrel-1), macos-latest (R release, devel), windows-latest (R release, devel).
- Local: Ubuntu 24.04, R 4.6.2, `R CMD check --as-cran --no-manual` with `--run-donttest` (the default with `--as-cran`).
- To add before submitting: win-builder R-devel and R-release, and the CRAN macOS builder.

## R CMD check results

0 errors | 0 warnings | 1 note

* checking CRAN incoming feasibility ... NOTE
  New submission

Other notes seen on some machines, not from the package:

* "Compilation used the following non-portable flag(s): '-mno-omit-leaf-frame-pointer'" appears only with R from the Ubuntu
  24.04 packages, whose `Makeconf` sets that flag; the package's `src/Makevars` sets only include paths, `-DZSTD_DISABLE_ASM=1` and `CXX_STD = CXX17`.
* "installed size is ... libs" may appear on Linux, where the compiled library carries debugging symbols (the source
  tarball is about 0.6 MB).

## Notes for the CRAN team

- The package bundles Zstandard 1.5.6 (`src/zstd/`, BSD licence) so that it needs no system library on any platform. The
  copyright holders are listed in Authors@R and in `inst/COPYRIGHTS`; the multithreaded compressor, dictionary builder,
  legacy formats and assembly decoder are left out.
- Functions that query the atlas need network access. Their examples are in `\donttest{}`, guarded by
  `curl::has_internet()` and wrapped in `try()`, and write only to `tempdir()`; examples outside `\donttest{}` run offline.
  Examples left in `\dontrun{}` need a local pipeline output directory or `.singlet` file that cannot be shipped, an API
  key (`set_api_key()`), or the rate-limited natural-language search (`find()`, `find_load()`).
- Tests that use the network run only when `SINGLET_LIVE_TESTS=1` is set, never on CRAN (`skip_on_cran()`), and only when
  the host answers. All other tests run offline and write to `tempdir()`.
- Downloads are cached in `tools::R_user_dir("singlet", "cache")` (or `cache_dir` / `SINGLET_CACHE_DIR`). Nothing is written
  to the home directory otherwise; `singlet_cache_clear()` removes the cache and asks first in interactive sessions.
- `load()` and `find()` mask `base::load()` and `utils::find()` when the package is attached. They are kept for users of
  earlier versions; prefixed aliases (`singlet_load()`, `singlet_find()`, ...) are exported and used throughout the
  documentation.

## Reverse dependencies

None (new package).
