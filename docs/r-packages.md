# The R packages: singlet (CRAN) and BiocSinglet (Bioconductor)

Decided 2026-12-16: submit `singlet` to CRAN and create `BiocSinglet` for Bioconductor. Both are about loading atlas data
and gathering metadata; neither adds analysis functions.

## Roles

| | `singlet` (CRAN), `r/` | `BiocSinglet` (Bioconductor), `bioc/BiocSinglet/` |
|---|---|---|
| Job | The client: find studies, samples and cells; read metadata; count and fetch cells; read `.s1` files | Bioconductor containers and caching on top of `singlet` |
| Returns | `singlet_data` (named list of `dgCMatrix`, cell and gene `data.frame`s, alt matrices, metadata); `Seurat` optionally | `SingleCellExperiment`; `SpatialExperiment` for Visium; `DataFrame` for sample tables |
| Readers | The only `.s1` / `.1pz` / `.singlet` readers (C++ via Rcpp) | None of its own: every loader calls `singlet::` with `as = "data"` and converts |
| Downloads | `tools::R_user_dir("singlet", "cache")` | A `BiocFileCache` in `tools::R_user_dir("BiocSinglet", "cache")`; singlet's cache is one resource of it |
| Imports | Rcpp, Matrix, jsonlite, curl, methods, stats, utils, tools | singlet, SingleCellExperiment, SummarizedExperiment, S4Vectors, BiocFileCache, Matrix |
| Suggests | Seurat, SeuratObject, png, digest, testthat, withr, knitr, rmarkdown | SpatialExperiment, magick, png, curl, testthat, withr, knitr, rmarkdown, BiocStyle |

The split is the one suggested, with one change made because of a CRAN rule: `singlet` no longer suggests any Bioconductor
package. CRAN checks packages with all Suggests installed and asks that suggested packages be used conditionally; four
Bioconductor packages in Suggests meant the SCE code paths were only half-tested on CRAN and gave reviewers a reason to ask.
`as = "sce"` / `as = "spe"` now stop with an error of class `singlet_moved_to_bioc` that names the BiocSinglet function.
`singlet` does not call BiocSinglet (a circular soft dependency would draw an "undeclared package" NOTE); it only names it in
messages and documentation.

| singlet (2.0.0) | BiocSinglet (0.99.0) |
|---|---|
| `singlet_load(x)` | `loadSCE(x)`, `loadSPE(x)` |
| `singlet_cells(gse, where)` | `cellsSCE(gse, where)` |
| `singlet_fetch_cells(where)` | `fetchCellsSCE(where)` |
| `singlet_gather(cells)` | `gatherSCE(cells)` |
| `read_cells(path)` | `readCellsSCE(path)` |
| `write_s1(x, path)` | `writeS1(sce, path)` |
| `singlet_samples(gse)` | `singletSamples(gse)` |
| `singlet_download(gse)`, `singlet_cache()` | `downloadStudy(gse)`, `singletCache()`, `singletCacheDir()` |
| `singlet_dir_data(path)` | `asSCE(singlet_dir_data(path))` |

`singlet` goes from 1.4.14 to **2.0.0** because the default return type changed. Its version no longer follows the Python
package's.

## Names

Checked 2026-12-16 and 2026-12-17:

- **CRAN, `singlet`: free.** No `Package: singlet` in `src/contrib/PACKAGES`; `src/contrib/Archive/singlet/` and
  `web/packages/singlet/` return 404; no archived package of that name in `src/contrib/Meta/archive.rds`. CRAN compares
  names case-insensitively; nothing matches "singlet" in any case.
- **Bioconductor, `BiocSinglet` and `singlet`: free.** No package matching "singlet" (any case) in the 3.24 (release) or
  3.25 (devel) software, annotation, experiment-data or workflow repositories; the package pages for both names return 404
  in release and devel. No CRAN package is called `BiocSinglet`. Bioconductor also refuses names that clash with CRAN, so
  the CRAN `singlet` and the Bioconductor `BiocSinglet` do not collide.

### The other `singlet`: github.com/zdebruine/singlet

The lab's older package (version 0.99.9, "Non-negative Matrix Factorization for single-cell analysis"; `RunNMF()`,
`RunLNMF()`, `AnnotateNMF()`; about 50 stars) has the same package name. It was never on CRAN or Bioconductor, so CRAN will
accept the name, but one R library can hold only one package called `singlet`: installing either replaces the other.

What its users will see:

- Nothing changes for them until they install the atlas client. `remotes::install_github("zdebruine/singlet")` keeps
  working.
- Installing the atlas client (from CRAN, r-universe or GitHub) replaces the NMF package in that library, and
  `library(singlet); RunNMF(...)` then fails with "could not find function". Installing the NMF package again replaces the
  client, and `singlet::singlet_load` is missing (the problem seen on 2026-12-16).
- After the CRAN release, `update.packages()` compares installed packages with CRAN by name and version only, so it
  offers CRAN's singlet 2.0.0 as an update to anyone who has the NMF package (0.99.9) installed, and accepting replaces
  the NMF package. This is the main risk and the reason for the rename below.

Suggested plan for `zdebruine/singlet` (not changed here; the owner applies it there):

1. Rename the package to **`singletNMF`** (or `RcppML.singlet`): `Package:` in `DESCRIPTION`, `useDynLib()` in `NAMESPACE`,
   `R_init_singlet` → `R_init_singletNMF` in `src/RcppExports.cpp` (regenerate with `Rcpp::compileAttributes()`), and the
   README's install line. Rename the GitHub repository to match; GitHub redirects the old URL.
2. Until then, or for those who keep the old version, add a start-up notice:

   ```r
   # R/zzz.R in zdebruine/singlet
   .onAttach <- function(libname, pkgname) {
       packageStartupMessage(
           "This is the NMF toolkit formerly called 'singlet' (github.com/zdebruine/singlet). ",
           "The singlet.bio atlas client is a different package with the same name ",
           "(install.packages(\"singlet\")); the two cannot be installed in the same library. ",
           "This package is being renamed 'singletNMF'.")
   }
   ```

3. Pin an issue in that repository pointing to the rename and to singlet.bio.

What the atlas packages do about it (in this pull request):

- `BiocSinglet`'s `.onLoad` checks the installed `singlet`: if its title mentions "Non-negative Matrix Factorization" or its
  version is below 2.0.0 it stops with a message that names both packages and gives the install line. `BiocSinglet` uses
  `singlet::` calls only (no `importFrom(singlet, ...)`), so that check runs before anything else fails.
- The `singlet` README says how to tell which package is installed (`packageDescription("singlet")$Title`).
- An `.onAttach` message in `singlet` itself cannot help: when the wrong package is loaded, this code is not there.

## Install path today

`remotes::install_github("Singlet-Bio/singlet", subdir = "r")` downloads the whole repository as one tarball (about 43 MB
compressed; `python/` is 113 MB and `include/` 27 MB unpacked) and R's default download timeout is 60 seconds, hence the
failure on 2026-12-16; it also compiles the C++ code, which needs Rtools on Windows.

The fix is an **r-universe**: it builds both packages from this repository's subdirectories after every push, for Linux,
macOS and Windows, and serves binaries from a small CRAN-style repository. The README line becomes:

```r
install.packages("singlet", repos = c("https://singlet-bio.r-universe.dev", "https://cloud.r-project.org"))
```

and for Bioconductor objects:

```r
install.packages("BiocSinglet", repos = c("https://singlet-bio.r-universe.dev", BiocManager::repositories()))
```

Setting it up (owner; about 10 minutes, then about an hour for the first build):

1. Create a public repository **`Singlet-Bio/singlet-bio.r-universe.dev`** with one file, `packages.json`:

   ```json
   [
     {"package": "singlet", "url": "https://github.com/Singlet-Bio/singlet", "subdir": "r"},
     {"package": "BiocSinglet", "url": "https://github.com/Singlet-Bio/singlet", "subdir": "bioc/BiocSinglet"}
   ]
   ```

   (Before this pull request is merged, add `"branch": "claude/funny-faraday-fl5yxm"` to both entries to build from this
   branch; remove it after the merge.)
2. Install the r-universe GitHub app on the Singlet-Bio organization: <https://github.com/apps/r-universe/installations/new>.
3. Wait for <https://singlet-bio.r-universe.dev> to list both packages with binaries, then check the README line in a fresh
   R session on Windows.

The README also keeps the GitHub route as a fallback, with `options(timeout = 600)` first.

## Checks and CI

- `.github/workflows/R-CMD-check.yml`: `R CMD check --as-cran` of `r/` on Ubuntu (release, devel, oldrel-1), macOS
  (release, devel) and Windows (release, devel). One job (Ubuntu release, "full") also runs the live-atlas tests
  (`SINGLET_LIVE_TESTS=1`), the `\donttest{}` examples and a check that `man/` and `NAMESPACE` match the roxygen comments.
  The reader tests run everywhere against a synthetic study built once per run by the Python encoder.
- `.github/workflows/BiocSinglet-check.yml`: `R CMD build`, `R CMD check` (Bioconductor's flags) and `BiocCheck` of
  `bioc/BiocSinglet` on Bioconductor devel and R devel: Linux (`bioconductor/bioconductor_docker:devel`), macOS and Windows.
  `singlet` is installed from `r/` first.
- Network: every request either package makes honours `options(singlet.max_requests_per_minute = n)` or
  `SINGLET_MAX_REQUESTS_PER_MINUTE` (the lower wins when both are set). The two CI jobs that use the network set 5 each, so
  CI stays at 10 requests a minute or fewer to singlet.bio and data.singlet.bio. The BiocSinglet vignette sets 10.

## Submission guide: singlet to CRAN

Order matters: BiocSinglet imports singlet, and Bioconductor accepts only dependencies that are on CRAN or Bioconductor, so
singlet goes first.

1. Merge this pull request once both workflows are green on all platforms.
2. Bump nothing: the version is 2.0.0. Check `r/cran-comments.md` and fill in the run links.
3. Run the CRAN builders from a clone (each emails the maintainer, zacharydebruine@gmail.com, a link to the result in about
   30 minutes):

   ```r
   devtools::check_win_devel("r")
   devtools::check_win_release("r")
   devtools::check_mac_release("r")
   ```

   Expect only the "New submission" NOTE (and, on some platforms, "installed size ... libs"); see `cran-comments.md`.
4. Optional: `urlchecker::url_check("r")` and `spelling::spell_check_package("r")`.
5. Build and submit: `devtools::release("r")` walks through the questions and uploads; or `R CMD build r` and upload
   `singlet_2.0.0.tar.gz` at <https://cran.r-project.org/submit.html>. Confirm the email CRAN sends to the maintainer
   address.
6. Answer the reviewer by email; resubmit with an increased version (2.0.1) if they ask for changes, and record the change
   in `r/cran-comments.md` under "Resubmission".
7. After acceptance: tag `r-v2.0.0`, change the README's R line to `install.packages("singlet")`, and keep the r-universe
   for development builds.

## Submission guide: BiocSinglet to Bioconductor

1. Wait until singlet is on CRAN (step 7 above), then raise `singlet (>= 2.0.0)` in `bioc/BiocSinglet/DESCRIPTION` if a
   later version was accepted, and raise `R (>= 4.6.0)` to the R version of Bioconductor devel at that time (4.7.0 for
   Bioconductor 3.25; BiocCheck on devel notes it). It stays at 4.6.0 until then so that the r-universe builds on current
   R.
2. Create an empty public repository, e.g. **`Singlet-Bio/BiocSinglet`**, with default branch `devel`.
3. Export the package with its history:

   ```bash
   bioc/BiocSinglet/export-to-repo.sh git@github.com:Singlet-Bio/BiocSinglet.git devel
   ```

   Run the same line again after each change to `bioc/BiocSinglet/`.
4. In that repository, check once more on Bioconductor devel (the `BiocSinglet check` workflow does the same here):

   ```r
   BiocManager::install(version = "devel")
   devtools::build("."); BiocCheck::BiocCheck("BiocSinglet_0.99.0.tar.gz", `new-package` = TRUE)
   ```

5. Add the maintainer's SSH public key to the GitHub account and to the Bioconductor Git credentials app
   (<https://git.bioconductor.org/BiocCredentials/>); Bioconductor's build system pulls over SSH after acceptance.
6. Open a new-package issue at <https://github.com/Bioconductor/Contributions/issues/new> with the repository URL, and
   confirm the checklist (the maintainer subscribes to the bioc-devel mailing list and registers on the support site).
7. Add the webhook the bot asks for, so each push to the repository triggers a new build; bump the version (0.99.1,
   0.99.2, ...) with every push that should be rebuilt.
8. Answer the reviewer in the issue. After acceptance, the package is released with the next Bioconductor release (version
   1.0.0); update the README install lines then.
