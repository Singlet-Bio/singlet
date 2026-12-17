# SPDX-License-Identifier: MIT
# The local cache: where it is, what it holds, and how to clear it.
#
# By default the cache is tools::R_user_dir("singlet", "cache") (SINGLET_CACHE_DIR overrides it). It holds study manifests,
# vocabulary packs, the GSM -> GSE index, spatial files and the sample objects of studies copied with download(). Sample
# objects are named by their content digest, so a revised sample gets a new file: download() removes the copies the
# manifest no longer names, and singlet_cache_clear("outdated") does the same for every cached study.

#' See and clear the local cache
#'
#' \code{singlet_cache()} reports where the cache is and how much it holds. \code{singlet_cache_clear()} removes all of it
#' or a part: \code{"samples"} (the sample objects copied by \code{\link{download}}, the large part), \code{"outdated"}
#' (sample objects a newer manifest no longer names, and files left by interrupted downloads), or \code{"legacy"} (retired
#' \code{.singlet} bundles).
#'
#' The cache is \code{tools::R_user_dir("singlet", "cache")} unless \code{cache_dir} or the \code{SINGLET_CACHE_DIR}
#' environment variable names another directory. Nothing is written there until data is read from the atlas.
#'
#' @param cache_dir Cache directory (default as above).
#' @param what What to remove: \code{"all"}, \code{"samples"}, \code{"outdated"} or \code{"legacy"}.
#' @param ask Ask before removing anything (default: in an interactive session).
#' @return \code{singlet_cache()}: a data frame with one row per kind of file (\code{kind}, \code{files},
#'   \code{size_mb}), with the directory in the \code{"path"} attribute. \code{singlet_cache_clear()}: the paths removed,
#'   invisibly.
#' @examples
#' cache <- file.path(tempdir(), "singlet-cache-example")
#' singlet_cache(cache)
#' singlet_cache_clear("outdated", cache_dir = cache, ask = FALSE)
#' @export
singlet_cache <- function(cache_dir = NULL) {
    d <- .singlet_cache_path(cache_dir)
    files <- if (dir.exists(d)) list.files(d, recursive = TRUE, all.files = TRUE, no.. = TRUE) else character(0)
    kind <- .singlet_cache_kind(files)
    sizes <- if (length(files)) file.size(file.path(d, files)) else numeric(0)
    kinds <- c("manifests", "packs", "samples", "spatial", "legacy bundles", "other")
    out <- data.frame(kind = kinds,
                      files = vapply(kinds, function(k) sum(kind == k), integer(1), USE.NAMES = FALSE),
                      size_mb = vapply(kinds, function(k) round(sum(sizes[kind == k], na.rm = TRUE) / 1024^2, 1), numeric(1),
                                       USE.NAMES = FALSE),
                      stringsAsFactors = FALSE)
    attr(out, "path") <- d
    out
}

#' @rdname singlet_cache
#' @export
singlet_cache_clear <- function(what = c("all", "samples", "outdated", "legacy"), cache_dir = NULL, ask = interactive()) {
    what <- match.arg(what)
    d <- .singlet_cache_path(cache_dir)
    if (!dir.exists(d)) return(invisible(character(0)))
    files <- list.files(d, recursive = TRUE, all.files = TRUE, no.. = TRUE)
    kind <- .singlet_cache_kind(files)
    drop <- switch(what,
                   all = files,
                   samples = files[kind == "samples"],
                   legacy = files[kind == "legacy bundles"],
                   outdated = .singlet_cache_outdated(d, files))
    if (length(drop) == 0L) return(invisible(character(0)))
    if (isTRUE(ask)) {
        mb <- round(sum(file.size(file.path(d, drop)), na.rm = TRUE) / 1024^2, 1)
        ok <- utils::askYesNo(sprintf("Remove %d file(s), %.1f MB, from %s?", length(drop), mb, d), default = FALSE)
        if (!isTRUE(ok)) return(invisible(character(0)))
    }
    paths <- file.path(d, drop)
    unlink(paths)
    if (what == "all") unlink(d, recursive = TRUE)
    .s1_clear_memory()
    invisible(paths)
}

# The cache directory without creating it.
.singlet_cache_path <- function(cache_dir = NULL) {
    if (!is.null(cache_dir)) return(path.expand(cache_dir))
    env <- Sys.getenv("SINGLET_CACHE_DIR", unset = "")
    if (nzchar(env)) return(path.expand(env))
    tools::R_user_dir("singlet", "cache")
}

.singlet_cache_kind <- function(files) {
    k <- rep("other", length(files))
    k[grepl("^(s1|store|v2)/m/", files)] <- "manifests"
    k[grepl("^(s1|store|v2)/ref/", files)] <- "packs"
    k[grepl("^(s1|store|v2)/s/", files)] <- "samples"
    k[grepl("^(s1|store|v2)/(sp|x)/", files)] <- "spatial"
    k[grepl("^GSE[0-9]+\\.singlet$", files)] <- "legacy bundles"
    k
}

# Sample objects no cached manifest names, and *.part files of interrupted downloads.
.singlet_cache_outdated <- function(d, files) {
    part <- files[grepl("\\.part$", files)]
    samples <- files[grepl("^s1/s/GSM[0-9]+/[^/]+\\.s1$", files)]
    if (length(samples) == 0L) return(part)
    keys <- character(0)
    for (m in files[grepl("^s1/m/GSE[0-9]+\\.json$", files)]) {
        doc <- tryCatch(jsonlite::fromJSON(file.path(d, m), simplifyVector = FALSE), error = function(e) NULL)
        if (is.list(doc$samples)) keys <- c(keys, vapply(doc$samples, function(s) as.character(s$key %||% ""), ""))
    }
    c(part, setdiff(samples, keys))
}
