# SPDX-License-Identifier: MIT
#' Read a singlet pipeline output directory into one object
#'
#' Builds a \code{\link{singlet_data}} object from a directory the singlet
#' pipeline wrote for one sample. The primary per-gene matrix goes into
#' \code{$assays$counts}; the velocity trio (spliced / unspliced /
#' ambiguous) become additional assays when present; per-cell TSV sidecars
#' (\code{cell_qc_metrics.tsv}, \code{cell_cycle_scores.tsv}, etc.) are loaded
#' into \code{$cells}; the embedded GEO metadata (\code{user_kv}) becomes
#' \code{$metadata$singlet}.
#'
#' Per-feature matrices with a different axis than the per-gene matrices
#' (\code{exon_counts}, \code{intron_counts}, \code{sj_counts},
#' \code{splice_psi}, \code{mt_heteroplasmy}, \code{vdj_gene_usage}) are put in
#' \code{$alt}. \pkg{BiocSinglet}'s \code{asSCE()} turns the result into a
#' \code{SingleCellExperiment} (with those as \code{altExps}).
#'
#' @param path Directory containing the pipeline's \code{.1pz} + TSV files.
#' @param primary_assay Matrix name to use for \code{$assays$counts}. Tried in
#'   order: user value, \code{"spliced"}, \code{"gene_counts"}, \code{"gene_counts_em"}.
#' @return A \code{\link{singlet_data}} object.
#'
#' @examples
#' \dontrun{
#' # A directory the singlet pipeline wrote for one sample
#' d <- singlet_dir_data("pipeline_out/GSE138867/GSM4120733")
#' d
#' d$metadata$singlet[["gsm_id"]]
#' }
#'
#' @seealso \code{\link{read_singlet_dir}}, \code{\link{as_seurat}}
#' @export
singlet_dir_data <- function(path, primary_assay = "spliced") {
    dd <- read_singlet_dir(path)

    # Pick the primary per-gene assay
    per_gene <- c(primary_assay, "spliced", "gene_counts", "gene_counts_em")
    chosen <- NULL
    for (name in per_gene) {
        if (name %in% names(dd)) { chosen <- name; break }
    }
    if (is.null(chosen)) {
        stop("no per-gene count matrix found in ", path)
    }

    X <- dd[[chosen]]
    assays_list <- list(counts = X)
    derived_assays <- character(0)

    # Additional per-gene assays (same feature axis). If a per-gene velocity matrix is missing but its per-feature
    # counterpart is present, reconstruct it via aggregate_features_to_gene.
    derive_from <- list(spliced = "exon_counts", unspliced = "intron_counts")
    for (nm in c("spliced", "unspliced", "ambiguous", "gene_counts_em")) {
        if (nm == chosen) next
        if (nm %in% names(dd) && all(dim(dd[[nm]]) == dim(X))) {
            assays_list[[nm]] <- dd[[nm]]
        } else if (nm %in% names(derive_from)) {
            src <- derive_from[[nm]]
            if (src %in% names(dd)) {
                agg <- aggregate_features_to_gene(dd[[src]])
                if (all(dim(agg) == dim(X))) {
                    assays_list[[nm]] <- agg
                    derived_assays <- c(derived_assays,
                                        sprintf("%s (from %s)", nm, src))
                }
            }
        }
    }
    assays_list <- lapply(assays_list, function(m) {
        m <- methods::as(m, "CsparseMatrix")
        dimnames(m) <- dimnames(X)
        m
    })

    coldata <- .load_cell_sidecars(attr(dd, "path"), colnames(X))

    alt <- list()
    for (nm in c("exon_counts", "intron_counts", "sj_counts",
                 "splice_psi", "mt_heteroplasmy", "vdj_gene_usage")) {
        if (nm %in% names(dd) && ncol(dd[[nm]]) == ncol(X)) {
            alt[[nm]] <- dd[[nm]]
        }
    }

    md <- list()
    user_kv <- attr(dd, "user_kv")
    if (!is.null(user_kv)) {
        md$singlet <- as.list(user_kv)
    }
    md$singlet_primary_assay <- chosen
    md$singlet_source_path <- attr(dd, "path")
    if (length(derived_assays) > 0L) {
        md$singlet_derived_assays <- derived_assays
    }
    genes <- data.frame(gene_id = rownames(X), row.names = rownames(X), stringsAsFactors = FALSE)
    .sd_new(assays_list, genes, coldata, alt, md)
}

# Internal — load cell_qc_metrics.tsv and friends and align to barcode order.
.load_cell_sidecars <- function(dir_path, barcodes) {
    sidecars <- c(
        "cell_qc_metrics.tsv",
        "cell_cycle_scores.tsv",
        "doublet_scores.tsv",
        "read_stats.tsv",
        "ambient_contamination.tsv"
    )
    coldata <- data.frame(row.names = barcodes)
    for (sc in sidecars) {
        p <- file.path(dir_path, sc)
        if (!file.exists(p)) next
        df <- tryCatch(
            utils::read.table(p, sep = "\t", header = TRUE,
                              stringsAsFactors = FALSE, check.names = FALSE),
            error = function(e) NULL
        )
        if (is.null(df) || nrow(df) == 0L) next

        # Detect the barcode column
        bc_col <- NULL
        for (c in c("barcode", "cell_barcode", "cell", "cell_id", "CB")) {
            if (c %in% colnames(df)) { bc_col <- c; break }
        }
        if (is.null(bc_col)) {
            if (is.character(df[[1]])) bc_col <- colnames(df)[1]
            else next
        }

        rownames(df) <- df[[bc_col]]
        df[[bc_col]] <- NULL
        df <- df[match(barcodes, rownames(df)), , drop = FALSE]

        prefix <- sub("\\.tsv$", "", sc)
        colnames(df) <- paste0(prefix, "__", colnames(df))
        coldata <- cbind(coldata, df)
    }
    coldata
}
