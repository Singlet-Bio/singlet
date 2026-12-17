# SPDX-License-Identifier: MIT
#' singlet: Access the Singlet single-cell atlas from R
#'
#' A light client for the Singlet atlas (\url{https://singlet.bio}): public
#' single-cell RNA-seq studies from the Gene Expression Omnibus, reprocessed
#' from raw reads with one pipeline. Find studies, samples and cells, read
#' their metadata, and load count matrices into sparse matrices and data
#' frames (\code{\link{singlet_data}}), or into Seurat objects when
#' \pkg{Seurat} is installed. The Bioconductor package \pkg{BiocSinglet}
#' builds \code{SingleCellExperiment} and \code{SpatialExperiment} objects
#' on top of this package.
#'
#' @section Main entry points:
#' \describe{
#'   \item{\code{\link{singlet_load}}}{Load one or more studies (or samples)
#'     by accession or local path into one object.}
#'   \item{\code{\link{singlet_samples}}}{The samples of a study and their
#'     metadata, without downloading counts.}
#'   \item{\code{\link{singlet_cells}}}{The cells of a study that meet a
#'     condition, fetching only their part of the matrices.}
#'   \item{\code{\link{singlet_search_cells}}, \code{\link{singlet_fetch_cells}}}{
#'     Find and fetch cells across the whole atlas.}
#'   \item{\code{\link{singlet_find}}}{Search the atlas with natural language
#'     and get matching accessions.}
#'   \item{\code{\link{singlet_download}}}{Copy a study to the local cache for
#'     offline use.}
#'   \item{\code{\link{singlet_cache}}}{See and clear the local cache.}
#' }
#' \code{load()}, \code{find()}, \code{find_load()} and \code{download()}
#' are the same functions under shorter names; \code{load()} and
#' \code{find()} mask \code{base::load()} and \code{utils::find()} once the
#' package is attached.
#'
#' @section Low-level readers:
#' \code{\link{read_1pz}}, \code{\link{read_singlet_dir}},
#' \code{\link{read_cohort}}, \code{\link{singlet_dir_data}}, and
#' \code{\link{as_seurat}} operate on raw pipeline output directories and the
#' underlying per-sample matrix codec. Most users will not need them.
#'
#' @keywords internal
#' @aliases singlet-package
"_PACKAGE"


#' Read a single .1pz file into a dgCMatrix.
#'
#' @param path Path to the \code{.1pz} file.
#' @return A \code{\link[Matrix:dgCMatrix-class]{dgCMatrix}} with dimensions
#'   ``features x cells``. The following attributes are attached:
#'   \describe{
#'     \item{\code{user_kv}}{Named character vector of the embedded
#'       pipeline metadata (gsm_id, gse_id, organism, protocol,
#'       singlet_version, pipeline_date, etc.).}
#'     \item{\code{vt_code}}{Writer's value-type hint (1=uint8, 2=uint16, 3=uint32).}
#'   }
#'
#' @examples
#' \dontrun{
#' # Pull one matrix out of a downloaded bundle and read it
#' path <- singlet_download("GSE138867")
#' exdir <- tempfile()
#' member <- "samples/GSM4120733/exon_counts.1pz"
#' utils::unzip(path, files = member, exdir = exdir)
#' mat <- read_1pz(file.path(exdir, member))
#' dim(mat)
#' attr(mat, "user_kv")[["gsm_id"]]
#' }
#'
#' @export
read_1pz <- function(path) {
    raw <- pz_read_1pz_raw(path.expand(as.character(path)))

    shape <- raw$shape
    nrow_ <- shape[1L]
    ncol_ <- shape[2L]

    mat <- Matrix::sparseMatrix(
        i = raw$indices + 1L,          # C++ is 0-indexed, R is 1-indexed
        p = raw$indptr,                 # CSC column pointers are already 0-indexed per dgCMatrix convention
        x = raw$data,
        dims = c(nrow_, ncol_),
        index1 = TRUE,
        repr = "C"
    )
    if (length(raw$rownames) == nrow_) rownames(mat) <- raw$rownames
    if (length(raw$colnames) == ncol_) colnames(mat) <- raw$colnames

    attr(mat, "user_kv") <- raw$user_kv
    attr(mat, "vt_code") <- raw$vt_code
    mat
}


#' Read every .1pz file in a pipeline output directory.
#'
#' @param path Directory containing ``.1pz`` files.
#' @param include Optional character vector of matrix names (without the
#'   ``.1pz`` suffix) to load; default loads all files.
#' @param exclude Optional character vector of matrix names to skip.
#' @return A named list whose elements are \code{\link[Matrix:dgCMatrix-class]{dgCMatrix}}
#'   objects keyed by matrix name. The list has a ``user_kv`` attribute
#'   containing the embedded pipeline metadata from the first-loaded file.
#'
#' @examples
#' \dontrun{
#' # Each sample directory inside a bundle is a pipeline output directory
#' path <- singlet_download("GSE138867")
#' exdir <- tempfile()
#' utils::unzip(path, exdir = exdir)
#' dd <- read_singlet_dir(file.path(exdir, "samples", "GSM4120733"))
#' names(dd)
#' attr(dd, "user_kv")[["gsm_id"]]
#' dd$exon_counts
#' }
#'
#' @export
read_singlet_dir <- function(path, include = NULL, exclude = NULL) {
    path <- path.expand(as.character(path))
    if (!dir.exists(path)) {
        stop(sprintf("not a directory: %s", path))
    }

    files <- list.files(path, pattern = "\\.1pz$", full.names = TRUE)
    if (length(files) == 0L) {
        stop(sprintf("no .1pz files in %s", path))
    }

    out <- list()
    user_kv <- NULL

    for (f in files) {
        name <- sub("\\.1pz$", "", basename(f))
        if (!is.null(include) && !(name %in% include)) next
        if (!is.null(exclude) && (name %in% exclude)) next

        mat <- read_1pz(f)
        out[[name]] <- mat
        if (is.null(user_kv)) user_kv <- attr(mat, "user_kv")
    }

    attr(out, "user_kv") <- user_kv
    attr(out, "path") <- path
    class(out) <- c("singlet_dir", class(out))
    out
}


#' Bulk-read the same matrix from many singlet pipeline output directories.
#'
#' Cohort-level convenience reader. Walks a list of GSM sample directories
#' and loads the same matrix from each. The most common use case: you have
#' a GSE directory with N GSM subdirectories and want the spliced matrix
#' from each to merge into a single sparse matrix for cross-sample analysis.
#'
#' @param paths Character vector of pipeline output directories.
#' @param matrix_name Which matrix to load (without ``.1pz`` suffix). Default ``"spliced"``.
#' @param show_progress When TRUE, print one-line-per-sample progress to stderr.
#' @return A named list of \code{Matrix::dgCMatrix} objects keyed by gsm_id.
#'   Directories that lack the requested matrix are silently dropped.
#'
#' @examples
#' \dontrun{
#' # Load the exon matrix from every sample of a study
#' path <- singlet_download("GSE138867")
#' exdir <- tempfile()
#' utils::unzip(path, exdir = exdir)
#' sample_dirs <- list.dirs(file.path(exdir, "samples"), recursive = FALSE)
#' cohort <- read_cohort(sample_dirs, matrix_name = "exon_counts")
#'
#' # Concatenate column-wise into one big matrix
#' library(Matrix)
#' big <- do.call(cbind, cohort)
#' dim(big)
#' }
#'
#' @export
read_cohort <- function(paths, matrix_name = "spliced", show_progress = FALSE) {
    out <- list()
    for (i in seq_along(paths)) {
        pdir <- path.expand(as.character(paths[i]))
        if (show_progress) {
            message(sprintf("[%d/%d] %s", i, length(paths), basename(pdir)))
        }
        target <- file.path(pdir, paste0(matrix_name, ".1pz"))
        if (!file.exists(target)) {
            if (show_progress) {
                message(sprintf("  skip - %s.1pz not present", matrix_name))
            }
            next
        }
        mat <- read_1pz(target)
        gsm <- attr(mat, "user_kv")[["gsm_id"]]
        if (is.null(gsm) || nchar(gsm) == 0L) {
            gsm <- basename(pdir)
        }
        out[[gsm]] <- mat
    }
    out
}


#' @exportS3Method print singlet_dir
print.singlet_dir <- function(x, ...) {
    gsm <- attr(x, "user_kv")
    gsm_id <- if (!is.null(gsm) && "gsm_id" %in% names(gsm)) gsm[["gsm_id"]] else "?"
    cat(sprintf("singlet pipeline directory (%d matrices, gsm=%s)\n",
                length(x), gsm_id))
    for (nm in names(x)) {
        d <- dim(x[[nm]])
        nnz <- length(x[[nm]]@x)
        cat(sprintf("  %-20s %d x %d, nnz=%d\n", nm, d[1], d[2], nnz))
    }
    invisible(x)
}
