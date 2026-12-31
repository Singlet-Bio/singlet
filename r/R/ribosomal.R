# SPDX-License-Identifier: MIT
# Ribosomal RNA genes of the "-rDNA" references (the Python side is python/singlet/s1/ribosomal.py). GRCh38-2024-A-rDNA and
# GRCm39-2024-A-rDNA hold the genes and coordinates of the same references without the suffix, plus eight ribosomal RNA genes. A study
# can mix samples of both: its table then has the ribosomal rows, and colData column `ribosomal_measured` says which cells were counted
# against them. In the other cells a zero in these rows means "not measured".

.ribo_obs <- "ribosomal_measured"
.ribo_rows <- function(gene_ids) grepl("^ENS(MUS)?G9000000000[1-8]$", gene_ids)

# The gene list one sample's matrices are stored on (the study's own list when the manifest does not say).
.s1_study_pack <- function(study) study$packs$exon[[1L]]
.s1_sample_pack <- function(study, gsm) {
    members <- study$samples[[gsm]]$members
    for (name in .s1_gene_members) {
        rows <- members[[name]]$names$rows
        if (is.list(rows) && !is.null(rows$pack)) return(rows$pack)  # an intron list resolves to the genes of its exon list
    }
    .s1_study_pack(study)
}

# Ribosomal genes of the samples `gsms`: list(gene_id, gene_name), empty for the references without them.
.s1_ribosomal <- function(study, gsms) {
    out <- list(gene_id = character(0), gene_name = character(0))
    for (id in unique(vapply(gsms, function(g) .s1_sample_pack(study, g), ""))) {
        v <- .s1_vocab(study, id)
        k <- which(.ribo_rows(v$gene_id) & !(v$gene_id %in% out$gene_id))
        out <- list(gene_id = c(out$gene_id, v$gene_id[k]), gene_name = c(out$gene_name, v$gene_name[k]))
    }
    out
}

# Per cell of the samples read: whether its sample was counted with the ribosomal genes.
.s1_ribo_measured <- function(study, ok) {
    unlist(lapply(ok, function(r) rep(length(.s1_ribosomal(study, r$gsm)$gene_id) > 0L, length(r$sel))), use.names = FALSE)
}

# Add colData(sce)$ribosomal_measured when the table has ribosomal rows; warn when some of the cells lack the measurement.
.ribo_mark <- function(sce, measured) {
    if (!any(.ribo_rows(rownames(sce)))) return(sce)
    SummarizedExperiment::colData(sce)[[.ribo_obs]] <- measured
    if (!all(measured)) {
        warning(sprintf(paste0("ribosomal genes were measured in %d of %d cells; the other cells hold 0 in these rows. colData column ",
                               "\"%s\" tells them apart, and singlet_gene_values() returns NA for them"),
                        sum(measured), length(measured), .ribo_obs), call. = FALSE)
    }
    sce
}

.ribo_flag <- function(sce) {
    v <- SummarizedExperiment::colData(sce)[[.ribo_obs]]
    if (is.null(v)) rep(FALSE, ncol(sce)) else as.logical(v)
}

# `sce` with a row of zeros for each of the ribosomal genes (a DataFrame of rowData) it lacks.
.ribo_pad <- function(sce, genes) {
    genes <- genes[!(rownames(genes) %in% rownames(sce)), , drop = FALSE]
    if (nrow(genes) == 0L) return(sce)
    rd <- SummarizedExperiment::rowData(sce)
    for (nm in setdiff(colnames(rd), colnames(genes))) genes[[nm]] <- rd[[nm]][rep(NA_integer_, nrow(genes))]
    zero <- .s1_empty_gene_matrix(nrow(genes), ncol(sce))
    dimnames(zero) <- list(rownames(genes), colnames(sce))
    assays <- lapply(SummarizedExperiment::assays(sce), function(a) rbind(a, zero))
    out <- SingleCellExperiment::SingleCellExperiment(
        assays = assays, colData = SummarizedExperiment::colData(sce), rowData = rbind(rd, genes[, colnames(rd), drop = FALSE]),
        metadata = S4Vectors::metadata(sce))
    for (k in SingleCellExperiment::altExpNames(sce)) SingleCellExperiment::altExp(out, k) <- SingleCellExperiment::altExp(sce, k)
    out
}

#' Counts of one gene, with cells that were not measured as missing
#'
#' References whose name ends in \code{-rDNA} count eight ribosomal RNA genes that the older ones leave out. When a table joins samples of
#' both, the cells of the older ones hold 0 in those rows and \code{FALSE} in the \code{ribosomal_measured} column of \code{colData}. This
#' function returns \code{NA} for them.
#'
#' @param sce A \code{SingleCellExperiment} from \code{\link{load}} or \code{\link{singlet_cells}}.
#' @param gene A gene id or a gene name.
#' @param assay The assay to read.
#' @return A numeric vector, one value per cell.
#' @examples
#' \dontrun{
#' sce <- singlet_load("GSE301689")
#' x <- singlet_gene_values(sce, "RNA18S")
#' }
#' @export
singlet_gene_values <- function(sce, gene, assay = "counts") {
    i <- which(rownames(sce) == gene)
    if (length(i) == 0L) i <- which(SummarizedExperiment::rowData(sce)$gene_name == gene)
    if (length(i) != 1L) {
        stop(sprintf("\"%s\" matches %d genes%s", gene, length(i), if (length(i)) "; use its gene id" else ""), call. = FALSE)
    }
    v <- as.numeric(SummarizedExperiment::assay(sce, assay)[i, ])
    flag <- SummarizedExperiment::colData(sce)[[.ribo_obs]]
    if (!is.null(flag) && .ribo_rows(rownames(sce)[[i]])) v[!as.logical(flag)] <- NA_real_
    stats::setNames(v, colnames(sce))
}
