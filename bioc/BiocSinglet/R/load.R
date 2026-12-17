# Loaders: each reads with singlet (the one reader of the .s1 format) and
# returns a Bioconductor object.

#' Load Singlet studies or samples as a SingleCellExperiment
#'
#' Reads one or more GEO Series (\code{"GSE..."}) or Sample (\code{"GSM..."})
#' accessions, or local study manifests from \code{\link{downloadStudy}}, with
#' \code{singlet::singlet_load()} and returns one object on the shared gene
#' axis. Only the parts of each sample object that the requested matrices
#' need are fetched, with HTTP range requests.
#'
#' The \code{SingleCellExperiment} has the assays \code{counts} (spliced +
#' unspliced UMIs), \code{spliced} and \code{unspliced}; \code{rowData} with
#' \code{gene_id} and \code{gene_name}; \code{colData} with the per-cell
#' labels (cell type, chromosomal sex, genetic ancestry), cell calls and QC
#' columns, then the GEO sample metadata and the sample facts (see
#' \code{?singlet::singlet_labels}); other modalities (splice junctions,
#' PSI, V(D)J, ...) as \code{altExps}; and in \code{metadata} the manifest
#' summary, \code{study_meta} and \code{skipped_samples}.
#'
#' @param x A character vector of accessions and/or local paths.
#' @param ... Passed to \code{singlet::singlet_load()}: \code{modalities},
#'   \code{cell_type_level}, \code{sample_facts}, \code{io_threads}, ...
#' @param cacheDir Directory where \pkg{singlet} keeps manifests and
#'   vocabulary packs; by default one managed by \code{\link{singletCache}}.
#' @return A \code{SingleCellExperiment}.
#' @seealso \code{\link{loadSPE}}, \code{\link{cellsSCE}},
#'   \code{\link{singletSamples}}
#' @examples
#' if (interactive() && curl::has_internet()) {
#'     sce <- loadSCE("GSM4728858")
#'     table(sce$cell_type)
#' }
#' @export
loadSCE <- function(x, ..., cacheDir = singletCacheDir()) {
    asSCE(singlet::singlet_load(x, as = "data", cache_dir = cacheDir, ...))
}

#' Load Visium samples as a SpatialExperiment
#'
#' Reads Visium samples with their spot positions and, where GEO has the
#' authors' Space Ranger output, their pixel positions and slide images; see
#' \code{\link{asSPE}} for the result and the Visium section of
#' \code{?singlet::singlet_load} for where the positions come from.
#'
#' @inheritParams loadSCE
#' @param spatialImages Which slide images to fetch: \code{"lowres"}
#'   (default), \code{"hires"} or both. Images are fetched once and cached.
#' @return A \code{SpatialExperiment}.
#' @examples
#' if (interactive() && curl::has_internet()) {
#'     spe <- loadSPE("GSM7998254", modalities = "counts")
#'     SpatialExperiment::imgData(spe)
#' }
#' @export
loadSPE <- function(x, ..., spatialImages = "lowres",
    cacheDir = singletCacheDir()) {
    .requireSPE("loadSPE()")
    d <- singlet::singlet_load(x, as = "data", spatial = TRUE,
        spatial_images = spatialImages, cache_dir = cacheDir, ...)
    asSPE(d)
}

#' Cells of a study that meet a condition, as a SingleCellExperiment
#'
#' Evaluates \code{where} on each sample's cell table (labels, cell calls and
#' QC columns) and fetches only the matrix chunks that hold the selected
#' cells, with \code{singlet::singlet_cells()}.
#'
#' @param x A GEO Series or Sample accession.
#' @param where A condition on the cell-table columns, such as
#'   \code{cell_type == "B cell" & n_umi_exon > 1000}; a function of the cell
#'   table returning a logical vector; or \code{NULL} for every cell.
#' @param ... Passed to \code{singlet::singlet_cells()}: \code{samples},
#'   \code{max_cells}, \code{columns}, \code{modalities}, ...
#' @param cacheDir See \code{\link{loadSCE}}.
#' @return A \code{SingleCellExperiment}, one column per selected cell
#'   (no columns when no cell meets the condition).
#' @examples
#' if (interactive() && curl::has_internet()) {
#'     b <- cellsSCE("GSE156310", n_umi_exon > 5000, samples = "GSM4728858")
#' }
#' @export
cellsSCE <- function(x, where = NULL, ..., cacheDir = singletCacheDir()) {
    cond <- substitute(where)
    env <- parent.frame()
    val <- tryCatch(where, error = function(e) NULL)
    fn <- if (is.null(cond)) {
        NULL
    } else if (is.function(val)) {
        val
    } else if (is.character(val) && length(val) == 1L) {
        function(df) eval(parse(text = val), df, env)
    } else {
        function(df) eval(cond, df, env)
    }
    # do.call passes the value, so singlet sees a function or NULL, not a
    # symbol to evaluate.
    d <- do.call(singlet::singlet_cells, list(x, where = fn, as = "data",
        cache_dir = cacheDir, ...))
    asSCE(d)
}

#' Gather cells across the whole atlas as a SingleCellExperiment
#'
#' Finds the cells that match \code{where} with the singlet.bio cell index
#' (\code{singlet::singlet_search_cells()} shows what a filter matches) and
#' loads just those cells, from every study and sample that has them, into
#' one object on the shared gene axis. Cells of one organism combine; name
#' the organism when a filter could match several.
#'
#' @param where A named list of filters, such as
#'   \code{list(cell_type = "B cell", organism = "Homo sapiens")};
#'   \code{singlet::singlet_cell_fields()} lists the fields.
#' @param maxCells Stop after about this many cells (whole samples are
#'   taken, so a few more may come back).
#' @param includeLowQC Include cells of samples flagged as low quality.
#' @param ... Passed to \code{singlet::singlet_cells()}.
#' @param cacheDir See \code{\link{loadSCE}}.
#' @return A \code{SingleCellExperiment}, or \code{NULL} when nothing
#'   matches.
#' @examples
#' if (interactive() && curl::has_internet()) {
#'     b <- fetchCellsSCE(list(cell_type = "B cell",
#'         organism = "Homo sapiens", tissue = "blood"), maxCells = 200)
#'     table(b$gsm_id)
#' }
#' @export
fetchCellsSCE <- function(where, maxCells = 10000L, includeLowQC = FALSE,
    ..., cacheDir = singletCacheDir()) {
    d <- singlet::singlet_fetch_cells(where, max_cells = maxCells,
        include_low_qc = includeLowQC, as = "data", cache_dir = cacheDir,
        ...)
    if (is.null(d)) return(NULL)
    asSCE(d)
}

#' Read cells downloaded from singlet.bio as a SingleCellExperiment
#'
#' Reads a cell download from the singlet.bio search page (a zip, the folder
#' it unzips to, or several of them) with \code{singlet::read_cells()}.
#'
#' @param path Paths of downloads (see \code{singlet::read_cells()}).
#' @return A \code{SingleCellExperiment}.
#' @examples
#' if (interactive()) {
#'     sce <- readCellsSCE("singlet_cells_1a2b3c.zip")
#' }
#' @export
readCellsSCE <- function(path) {
    asSCE(singlet::read_cells(path, as = "data"))
}

#' Write an assay of a SingleCellExperiment as a .s1 file
#'
#' Stores one count assay with its gene ids and cell names as a \code{.s1}
#' sample object, with \code{singlet::write_s1()}; read it back with
#' \code{loadSCE(path)} or \code{singlet::read_s1()}.
#'
#' @param x A \code{SingleCellExperiment} or \code{SummarizedExperiment}.
#' @param path File to write.
#' @param assay The assay holding integer counts.
#' @param ... Passed to \code{singlet::write_s1()} (\code{sample_id},
#'   \code{member}, ...).
#' @return \code{path}, invisibly.
#' @examples
#' m <- Matrix::sparseMatrix(i = c(1, 3), j = c(1, 2), x = c(5, 2),
#'     dims = c(3, 2), dimnames = list(paste0("g", 1:3), c("c1", "c2")))
#' sce <- SingleCellExperiment(assays = list(counts = m))
#' f <- writeS1(sce, file.path(tempdir(), "writeS1-example.s1"))
#' loadSCE(f, cacheDir = file.path(tempdir(), "writeS1-cache"))
#' @export
writeS1 <- function(x, path, assay = "counts", ...) {
    if (!is(x, "SummarizedExperiment")) {
        stop("writeS1(): x must be a SingleCellExperiment or ",
            "SummarizedExperiment", call. = FALSE)
    }
    m <- SummarizedExperiment::assay(x, assay)
    if (is.null(rownames(m))) rownames(m) <- rownames(x)
    if (is.null(colnames(m))) colnames(m) <- colnames(x)
    singlet::write_s1(m, path, ...)
}

#' The samples of studies and their metadata
#'
#' One row per sample: cells called, sequencing depth, size, modalities, GEO
#' sample metadata and sample facts, read from the study manifest with
#' \code{singlet::singlet_samples()} and no count matrix.
#'
#' @param x GEO Series or Sample accessions.
#' @param ... Passed to \code{singlet::singlet_samples()}.
#' @param cacheDir See \code{\link{loadSCE}}.
#' @return A \code{DataFrame} with one row per sample, named by its GSM
#'   accession.
#' @examples
#' if (interactive() && curl::has_internet()) {
#'     singletSamples("GSE156310")
#' }
#' @export
singletSamples <- function(x, ..., cacheDir = singletCacheDir()) {
    df <- singlet::singlet_samples(x, cache_dir = cacheDir, ...)
    out <- S4Vectors::DataFrame(df, check.names = FALSE)
    rownames(out) <- df$gsm_id
    out
}

#' Load given cells from any number of studies as a SingleCellExperiment
#'
#' Loads the listed cells, from as many samples and studies as they come
#' from, into one object on the shared gene axis, with
#' \code{singlet::singlet_gather()}. The cell lists come from
#' \code{singlet::singlet_cells_slice()}, which pages through the cells
#' matching a search, or from the singlet.bio search page.
#'
#' @param cells A list of \code{list(gsm = , columns = )} (0-based matrix
#'   columns), or a named list \code{GSM = columns}.
#' @param gse Optional named character vector GSM -> GSE (as
#'   \code{singlet_cells_slice()} returns); looked up when missing.
#' @param ... Passed to \code{singlet::singlet_gather()}: \code{modalities},
#'   \code{cell_type_level}, ...
#' @param cacheDir See \code{\link{loadSCE}}.
#' @return A \code{SingleCellExperiment}; \code{colData} has
#'   \code{matrix_column}, the 1-based column of each cell in its sample.
#' @examples
#' if (interactive() && curl::has_internet()) {
#'     b <- list(cell_type = "B cell", organism = "Homo sapiens")
#'     sl <- singlet::singlet_cells_slice(c(b, study = "GSE156310"),
#'         max_cells = 50)
#'     sce <- gatherSCE(sl$cells, gse = sl$gse)
#' }
#' @export
gatherSCE <- function(cells, gse = NULL, ..., cacheDir = singletCacheDir()) {
    asSCE(singlet::singlet_gather(cells, gse = gse, as = "data",
        cache_dir = cacheDir, ...))
}
