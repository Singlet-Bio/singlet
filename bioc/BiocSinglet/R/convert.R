# Conversion of singlet's plain result (a "singlet_data" list of sparse
# matrices and data frames) into SingleCellExperiment and SpatialExperiment.

#' Convert a singlet result to a SingleCellExperiment or SpatialExperiment
#'
#' \pkg{singlet} readers return a \code{singlet_data} object: a list with
#' \code{assays} (sparse matrices, genes x cells), \code{genes} and
#' \code{cells} (data frames), \code{alt} (matrices on other feature axes)
#' and \code{metadata}. \code{asSCE()} puts these in a
#' \code{SingleCellExperiment}: assays as assays, \code{genes} as
#' \code{rowData}, \code{cells} as \code{colData}, each \code{alt} matrix as
#' an \code{altExp} (with one assay of the same name) and \code{metadata} as
#' \code{metadata}. \code{as(x, "SingleCellExperiment")} does the same.
#'
#' \code{asSPE()} needs the spot positions that
#' \code{singlet::singlet_load(spatial = TRUE)} reads (as \code{\link{loadSPE}}
#' does). \code{spatialCoords} are the authors' full-resolution pixel
#' positions where they exist and the array grid otherwise; the slide images
#' that were fetched are added to \code{imgData} with their scale factors;
#' \code{metadata(spe)$spatial} holds, per library, the scale factors, source
#' URLs and whether the positions are the authors' or the grid.
#'
#' @param x A \code{singlet_data} object.
#' @param images Add the slide images (\code{asSPE()}); \code{FALSE} keeps
#'   only the coordinates.
#' @return A \code{SingleCellExperiment} (\code{asSCE()}) or
#'   \code{SpatialExperiment} (\code{asSPE()}).
#' @examples
#' m <- Matrix::sparseMatrix(i = c(1, 2, 3), j = c(1, 2, 2), x = c(4, 1, 7),
#'     dims = c(3, 2),
#'     dimnames = list(c("ENSG01", "ENSG02", "ENSG03"), c("GSM1_A", "GSM1_B")))
#' f <- singlet::write_s1(m, file.path(tempdir(), "asSCE-example.s1"))
#' d <- singlet::read_s1(f, as = "data")
#' sce <- asSCE(d)
#' sce
#' @export
asSCE <- function(x) {
    .checkSingletData(x)
    cd <- S4Vectors::DataFrame(x$cells, check.names = FALSE)
    rownames(cd) <- rownames(x$cells)
    md <- x$metadata
    if (length(x$assays)) {
        rd <- S4Vectors::DataFrame(x$genes, check.names = FALSE)
        rownames(rd) <- rownames(x$assays[[1L]])
        sce <- SingleCellExperiment(assays = x$assays, colData = cd,
            rowData = rd, metadata = md)
    } else {
        sce <- SingleCellExperiment(assays = list(), colData = cd,
            metadata = md)
    }
    for (k in names(x$alt)) {
        a <- stats::setNames(list(x$alt[[k]]), k)
        altExp(sce, k) <- SummarizedExperiment::SummarizedExperiment(a)
    }
    sce
}

setAs("singlet_data", "SingleCellExperiment", function(from) asSCE(from))

#' @rdname asSCE
#' @export
asSPE <- function(x, images = TRUE) {
    .checkSingletData(x)
    .requireSPE("asSPE()")
    cd <- x$cells
    if (!all(c("spatial_x", "spatial_y") %in% colnames(cd))) {
        stop("asSPE(): no spot positions; read the data with ",
            "singlet::singlet_load(spatial = TRUE), or use loadSPE()",
            call. = FALSE)
    }
    xy <- cbind(pxl_col_in_fullres = as.numeric(cd$spatial_x),
        pxl_row_in_fullres = as.numeric(cd$spatial_y))
    rownames(xy) <- rownames(cd)
    sp <- x$metadata$spatial
    x$cells <- cd[, setdiff(colnames(cd), c("spatial_x", "spatial_y")),
        drop = FALSE]
    x$cells$sample_id <- as.character(cd$gsm_id)
    x$metadata$spatial <- NULL
    spe <- SpatialExperiment::toSpatialExperiment(asSCE(x),
        spatialCoords = xy)
    if (isTRUE(images)) spe <- .addImages(spe, sp)
    md <- S4Vectors::metadata(spe)
    md$spatial <- stats::setNames(lapply(sp, `[[`, "meta"),
        vapply(sp, function(s) s$meta$library_id, ""))
    S4Vectors::metadata(spe) <- md
    spe
}

# One imgData row per fetched image of every library.
.addImages <- function(spe, sp) {
    for (s in sp) {
        for (im in names(s$images)) {
            spe <- SpatialExperiment::addImg(spe,
                imageSource = s$images[[im]], scaleFactor = s$scale[[im]],
                sample_id = s$meta$library_id, image_id = im, load = TRUE)
        }
    }
    spe
}

.checkSingletData <- function(x) {
    if (!inherits(x, "singlet_data")) {
        stop("expected a singlet_data object (from the singlet package), ",
            "not ", paste(class(x), collapse = "/"), call. = FALSE)
    }
    invisible(TRUE)
}

.requireSPE <- function(caller) {
    if (!requireNamespace("SpatialExperiment", quietly = TRUE)) {
        stop(caller, " needs the SpatialExperiment package: ",
            "BiocManager::install(\"SpatialExperiment\")", call. = FALSE)
    }
    invisible(TRUE)
}
