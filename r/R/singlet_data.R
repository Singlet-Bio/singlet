# SPDX-License-Identifier: MIT
# The plain container every reader returns: sparse matrices and data frames, no Bioconductor classes.
#
# singlet hands back a "singlet_data" list. The BiocSinglet package (Bioconductor) turns it into a SingleCellExperiment or
# SpatialExperiment; load(as = "seurat") turns it into a Seurat object. Keeping one container here means the readers are
# written once, in this package.


#' The plain data object returned by singlet readers
#'
#' \code{\link{load}}, \code{\link{singlet_cells}}, \code{\link{read_singlet}}, \code{\link{read_cells}} and the other readers
#' return a \code{singlet_data} object: a list of base R and \pkg{Matrix} objects that needs no other package.
#'
#' \describe{
#'   \item{\code{assays}}{A named list of sparse matrices (\code{dgCMatrix}), features x cells, all with the same dimnames.
#'     \code{counts} is always first when present; \code{spliced}, \code{unspliced} and \code{ambient_corrected} follow when
#'     asked for.}
#'   \item{\code{genes}}{A data frame with one row per row of the assays (row names are the gene ids), with
#'     \code{gene_id} and \code{gene_name} or the reader's own feature columns.}
#'   \item{\code{cells}}{A data frame with one row per cell (row names are the cell names, \code{<GSM>_<barcode>}): the
#'     sample, the per-cell labels and QC values (see \code{\link{singlet_labels}}), the GEO sample metadata and the sample
#'     facts.}
#'   \item{\code{alt}}{A named list of sparse matrices on other feature axes (splice junctions, PSI, mitochondrial
#'     heteroplasmy, V(D)J, ATAC peaks, ...), each features x the same cells.}
#'   \item{\code{metadata}}{A list: the study manifest summary, \code{study_meta}, \code{skipped_samples} (a data frame of
#'     samples left out and why), the modalities read and, for Visium samples, \code{spatial}.}
#' }
#'
#' \code{dim()} and \code{dimnames()} give those of the assays (genes x cells); \code{print()} summarises the object. The
#' Bioconductor package \pkg{BiocSinglet} converts it to a \code{SingleCellExperiment} or \code{SpatialExperiment}.
#'
#' @param x A \code{singlet_data} object.
#' @param ... Ignored.
#' @return \code{print()} returns \code{x} invisibly; \code{dim()} an integer vector of length 2; \code{dimnames()} a list
#'   of the gene ids and the cell names.
#' @name singlet_data
#' @examples
#' m <- Matrix::sparseMatrix(i = c(1, 2), j = c(1, 2), x = c(3, 4), dims = c(2, 2),
#'                           dimnames = list(c("ENSG1", "ENSG2"), c("GSM1_AAAC", "GSM1_AAAG")))
#' d <- read_s1(write_s1(m, file.path(tempdir(), "example.s1")), as = "data")
#' d
#' dim(d)
#' d$assays$counts
NULL

# Internal constructor. `assays` and `alt` are named lists of matrices; dimnames are taken from the first assay (or the first
# alt matrix when there is no gene axis). `cells` and `genes` are data frames (or NULL for empty ones).
.sd_new <- function(assays = list(), genes = NULL, cells = NULL, alt = list(), metadata = list()) {
    assays <- assays[!vapply(assays, is.null, NA)]
    cn <- if (length(assays)) colnames(assays[[1L]]) else if (length(alt)) colnames(alt[[1L]]) else rownames(cells)
    rn <- if (length(assays)) rownames(assays[[1L]]) else character(0)
    if (is.null(cells)) cells <- data.frame(row.names = cn)
    cells <- as.data.frame(cells, stringsAsFactors = FALSE, optional = TRUE)
    if (!is.null(cn)) rownames(cells) <- cn
    if (is.null(genes)) genes <- data.frame(row.names = rn)
    genes <- as.data.frame(genes, stringsAsFactors = FALSE, optional = TRUE)
    if (length(rn) && nrow(genes) == length(rn)) rownames(genes) <- rn
    structure(list(assays = assays, genes = genes, cells = cells, alt = alt, metadata = metadata), class = "singlet_data")
}

#' @rdname singlet_data
#' @export
dim.singlet_data <- function(x) {
    if (length(x$assays)) return(dim(x$assays[[1L]]))
    c(0L, nrow(x$cells))
}

#' @rdname singlet_data
#' @export
dimnames.singlet_data <- function(x) {
    if (length(x$assays)) return(dimnames(x$assays[[1L]]))
    list(character(0), rownames(x$cells))
}

#' @rdname singlet_data
#' @export
print.singlet_data <- function(x, ...) {
    d <- dim(x)
    cat(sprintf("<singlet_data: %d genes x %d cells>\n", d[[1L]], d[[2L]]))
    show <- function(label, v) {
        if (length(v) == 0L) return(invisible())
        more <- if (length(v) > 8L) sprintf(" ... (%d)", length(v)) else ""
        cat(sprintf("  %-9s %s%s\n", label, paste(utils::head(v, 8L), collapse = " "), more))
    }
    show("assays:", names(x$assays))
    show("alt:", vapply(names(x$alt), function(k) sprintf("%s(%d)", k, nrow(x$alt[[k]])), ""))
    show("cells:", colnames(x$cells))
    show("genes:", colnames(x$genes))
    gsm <- x$cells$gsm_id
    if (!is.null(gsm)) show("samples:", unique(as.character(gsm)))
    sk <- x$metadata$skipped_samples
    if (is.data.frame(sk) && nrow(sk)) cat(sprintf("  skipped:  %d sample(s), see $metadata$skipped_samples\n", nrow(sk)))
    invisible(x)
}

# Keep rows (genes) `i` of every assay and of `genes`.
.sd_rows <- function(d, i) {
    d$assays <- lapply(d$assays, function(m) m[i, , drop = FALSE])
    d$genes <- d$genes[i, , drop = FALSE]
    d
}

# Combine several objects column-wise on their shared genes; the per-cell columns become their union (NA where an input has
# none), alt matrices the union of their features, and skipped_samples one table.
.sd_combine <- function(ds) {
    if (length(ds) == 1L) return(ds[[1L]])
    gene_sets <- lapply(ds, function(d) rownames(d$genes))
    common <- Reduce(intersect, gene_sets)
    if (length(common) == 0L && any(vapply(ds, function(d) length(d$assays) > 0L, NA))) {
        stop("cannot combine inputs: no genes in common", call. = FALSE)
    }
    ds <- lapply(ds, function(d) if (identical(rownames(d$genes), common)) d else .sd_rows(d, match(common, rownames(d$genes))))
    anames <- Reduce(intersect, lapply(ds, function(d) names(d$assays)))
    dropped <- setdiff(unique(unlist(lapply(ds, function(d) names(d$assays)))), anames)
    if (length(dropped)) warning(sprintf("assay(s) %s are not in every input and were left out", paste(dropped, collapse = ", ")),
                                 call. = FALSE)
    assays <- lapply(stats::setNames(anames, anames), function(a) do.call(cbind, lapply(ds, function(d) d$assays[[a]])))
    cells <- .sd_rbind_frames(lapply(ds, `[[`, "cells"))
    alt <- list()
    for (k in unique(unlist(lapply(ds, function(d) names(d$alt))))) {
        alt[[k]] <- .sd_cbind_union(lapply(ds, function(d) {
            m <- d$alt[[k]]
            if (is.null(m)) Matrix::sparseMatrix(i = integer(0), j = integer(0), x = numeric(0), dims = c(0L, nrow(d$cells)),
                                                  dimnames = list(character(0), rownames(d$cells))) else m
        }))
    }
    md <- ds[[1L]]$metadata
    md$skipped_samples <- do.call(rbind, lapply(ds, function(d) d$metadata$skipped_samples))
    others <- lapply(ds[-1L], `[[`, "metadata")
    if (length(others)) md$inputs <- c(list(ds[[1L]]$metadata[setdiff(names(ds[[1L]]$metadata), "skipped_samples")]),
                                       lapply(others, function(m) m[setdiff(names(m), "skipped_samples")]))
    sp <- unlist(lapply(ds, function(d) d$metadata$spatial), recursive = FALSE)
    if (length(sp)) md$spatial <- sp
    .sd_new(assays, ds[[1L]]$genes, cells, alt, md)
}

# rbind data frames with different columns: the union, NA (of the right type) where a frame has none.
.sd_rbind_frames <- function(frames) {
    all_cols <- unique(unlist(lapply(frames, colnames), use.names = FALSE))
    proto <- list()
    for (f in frames) for (nm in colnames(f)) if (is.null(proto[[nm]])) proto[[nm]] <- f[[nm]][0]
    frames <- lapply(frames, function(f) {
        for (nm in setdiff(all_cols, colnames(f))) f[[nm]] <- rep(proto[[nm]][NA_integer_], nrow(f))
        f[, all_cols, drop = FALSE]
    })
    out <- do.call(rbind, frames)
    for (nm in all_cols) if (is.factor(proto[[nm]])) out[[nm]] <- factor(as.character(out[[nm]]))
    out
}

# cbind sparse matrices on the union of their row names (empty rows where a matrix has none).
.sd_cbind_union <- function(mats) {
    feats <- unique(unlist(lapply(mats, rownames), use.names = FALSE))
    if (is.null(feats)) feats <- character(0)
    blocks <- lapply(mats, function(m) {
        if (identical(rownames(m), feats)) return(methods::as(m, "CsparseMatrix"))
        t <- methods::as(m, "TsparseMatrix")
        Matrix::sparseMatrix(i = match(rownames(m), feats)[t@i + 1L], j = t@j + 1L, x = t@x, dims = c(length(feats), ncol(m)),
                             dimnames = list(feats, colnames(m)))
    })
    methods::as(do.call(cbind, blocks), "CsparseMatrix")
}

# The `as =` values that moved to BiocSinglet: a clear error instead of match.arg()'s.
.sd_check_as <- function(as, allowed, caller) {
    as <- as.character(as)[[1L]]
    if (as %in% c("sce", "spe", "SingleCellExperiment", "SpatialExperiment")) {
        stop(structure(class = c("singlet_moved_to_bioc", "error", "condition"), list(message = sprintf(
            paste0("%s: as = \"%s\" moved to the Bioconductor package BiocSinglet in singlet 2.0.0. singlet now returns plain ",
                   "sparse matrices and data frames (as = \"data\"). For a %s, install BiocSinglet and call BiocSinglet::%s() ",
                   "(see https://github.com/Singlet-Bio/singlet#r)."),
            caller, as, if (as %in% c("spe", "SpatialExperiment")) "SpatialExperiment" else "SingleCellExperiment",
            if (as %in% c("spe", "SpatialExperiment")) "loadSPE" else "loadSCE"), call = NULL)))
    }
    if (!as %in% allowed) {
        stop(sprintf("%s: `as` must be one of %s", caller, paste(sprintf("\"%s\"", allowed), collapse = ", ")), call. = FALSE)
    }
    as
}


# ---------------------------------------------------------------------------
# Seurat (optional): Seurat or SeuratObject in Suggests
# ---------------------------------------------------------------------------
.sd_to_seurat <- function(d, caller = "as = \"seurat\"") {
    .require_seurat(caller)
    a <- d$assays
    if (!length(a)) stop(sprintf("%s: there is no gene-level assay to put in a Seurat object", caller), call. = FALSE)
    obj <- SeuratObject::CreateSeuratObject(counts = a[[1L]], assay = "RNA", min.cells = 0, min.features = 0)
    for (k in setdiff(names(a), names(a)[[1L]])) {
        obj[[k]] <- SeuratObject::CreateAssayObject(counts = a[[k]])
    }
    cd <- d$cells
    if (ncol(cd) > 0L) {
        cd <- cd[, setdiff(colnames(cd), c("spatial_x", "spatial_y")), drop = FALSE]
        obj <- SeuratObject::AddMetaData(obj, metadata = cd)
    }
    md <- d$metadata
    obj@misc$manifest <- md$manifest
    obj@misc$study_meta <- md$study_meta
    obj@misc$skipped_samples <- md$skipped_samples
    for (k in setdiff(names(md), c("manifest", "study_meta", "skipped_samples", "spatial"))) obj@misc[[k]] <- md[[k]]
    if (length(md$spatial) > 0L && "library_id" %in% colnames(obj@meta.data)) obj <- .s1_sp_seurat_images(obj, md$spatial)
    obj
}
