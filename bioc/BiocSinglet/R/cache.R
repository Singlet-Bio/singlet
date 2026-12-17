# Downloads are kept in a BiocFileCache under tools::R_user_dir("BiocSinglet",
# "cache"). singlet's own cache (manifests, vocabulary packs, sample objects)
# is one resource of it, so one place holds everything and BiocFileCache
# tools can list and remove it.

.cacheRoot <- function() {
    env <- Sys.getenv("BIOCSINGLET_CACHE", "")
    if (nzchar(env)) return(env)
    getOption("BiocSinglet.cache",
        tools::R_user_dir("BiocSinglet", which = "cache"))
}

#' The BiocSinglet download cache
#'
#' \code{singletCache()} opens the \code{BiocFileCache} that holds
#' everything BiocSinglet downloads. \code{singletCacheDir()} returns the
#' directory, one resource of that cache, where \pkg{singlet} keeps study
#' manifests, vocabulary packs and the sample objects of studies fetched
#' with \code{\link{downloadStudy}}; every loader uses it by default.
#'
#' The cache lives in \code{tools::R_user_dir("BiocSinglet", "cache")};
#' set the option \code{BiocSinglet.cache} or the environment variable
#' \code{BIOCSINGLET_CACHE} to use another directory.
#' \code{singlet::singlet_cache(singletCacheDir())} lists what is in it and
#' \code{singlet::singlet_cache_clear(cache_dir = singletCacheDir())}
#' removes it.
#'
#' @param ask Passed to \code{BiocFileCache::BiocFileCache()}: ask before
#'   creating the cache directory.
#' @return \code{singletCache()}: a \code{BiocFileCache}.
#'   \code{singletCacheDir()}: the directory path.
#' @examples
#' op <- options(BiocSinglet.cache = file.path(tempdir(), "bs-cache"))
#' bfc <- singletCache()
#' singletCacheDir()
#' BiocFileCache::bfcinfo(bfc)
#' options(op)
#' @export
singletCache <- function(ask = FALSE) {
    BiocFileCache::BiocFileCache(.cacheRoot(), ask = ask)
}

#' @rdname singletCache
#' @export
singletCacheDir <- function() {
    bfc <- singletCache()
    hit <- BiocFileCache::bfcquery(bfc, "singlet-cache", field = "rname",
        exact = TRUE)
    path <- if (nrow(hit) > 0L) {
        BiocFileCache::bfcrpath(bfc, rids = hit$rid[[1L]])
    } else {
        BiocFileCache::bfcnew(bfc, "singlet-cache")
    }
    dir.create(path, recursive = TRUE, showWarnings = FALSE)
    unname(path)
}

#' Download a study for offline use
#'
#' Fetches the manifest and every sample object of a GEO Series into
#' \code{\link{singletCacheDir}()} with \code{singlet::singlet_download()}.
#' Later \code{loadSCE()} calls on the study, or on the returned path, read
#' the local copies. Studies on singlet.bio are versioned: a later download
#' replaces sample objects whose content changed and keeps the rest.
#'
#' @param x A GEO Series or Sample accession.
#' @param ... Passed to \code{singlet::singlet_download()}.
#' @param cacheDir See \code{\link{loadSCE}}.
#' @return The path of the local study manifest.
#' @examples
#' if (interactive() && curl::has_internet()) {
#'     path <- downloadStudy("GSE156310")
#'     sce <- loadSCE(path)
#' }
#' @export
downloadStudy <- function(x, ..., cacheDir = singletCacheDir()) {
    singlet::singlet_download(x, cache_dir = cacheDir, ...)
}
