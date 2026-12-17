#' BiocSinglet: Bioconductor objects from the Singlet atlas
#'
#' The Singlet atlas (\url{https://singlet.bio}) holds public single-cell
#' RNA-seq studies from the Gene Expression Omnibus, reprocessed from raw
#' reads with one pipeline. The CRAN package \pkg{singlet} finds studies,
#' samples and cells and reads them into sparse matrices and data frames.
#' This package returns them as Bioconductor objects:
#'
#' \describe{
#'   \item{\code{\link{loadSCE}}}{Studies or samples, by GEO accession, as a
#'     \code{SingleCellExperiment}.}
#'   \item{\code{\link{loadSPE}}}{Visium samples as a
#'     \code{SpatialExperiment} with the authors' slide images.}
#'   \item{\code{\link{cellsSCE}}}{The cells of a study that meet a
#'     condition, fetching only their part of the matrices.}
#'   \item{\code{\link{fetchCellsSCE}}, \code{\link{gatherSCE}}}{Cells
#'     matching a search, or listed by sample and column, from every
#'     study of the atlas that has them.}
#'   \item{\code{\link{singletSamples}}}{The samples of a study and their
#'     metadata, as a \code{DataFrame}, without downloading counts.}
#'   \item{\code{\link{asSCE}}, \code{\link{asSPE}}}{Convert a
#'     \code{singlet_data} object returned by \pkg{singlet}.}
#'   \item{\code{\link{downloadStudy}}, \code{\link{singletCache}}}{Offline
#'     copies of studies, kept in a \code{BiocFileCache}.}
#' }
#'
#' @keywords internal
#' @importFrom methods setOldClass setAs is
#' @importFrom SingleCellExperiment SingleCellExperiment altExp<-
"_PACKAGE"

# singlet's plain result (an S3 list) as a class S4 coercions can name.
setOldClass("singlet_data")
