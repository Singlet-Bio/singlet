# read_cells(): the search page's downloads into one SingleCellExperiment.

.rc_zip <- function(dir, name, cells, counts, modality = "counts", groups = NULL) {
    d <- file.path(dir, name); dir.create(d, recursive = TRUE)
    genes <- c("ENSG1", "ENSG2", "ENSG3")
    m <- Matrix::Matrix(t(counts), sparse = TRUE)
    Matrix::writeMM(methods::as(m, "CsparseMatrix"), file.path(d, "matrix.mtx"))
    gz <- function(src, dst) { con <- gzfile(dst, "w"); writeLines(readLines(src), con); close(con); unlink(src) }
    gz(file.path(d, "matrix.mtx"), file.path(d, "matrix.mtx.gz"))
    w <- function(lines, f) { con <- gzfile(file.path(d, f), "w"); writeLines(lines, con); close(con) }
    w(paste(genes, c("A", "B", "C"), "Gene Expression", sep = "\t"), "features.tsv.gz")
    bc <- paste0(cells$gsm, "_", cells$col)
    w(bc, "barcodes.tsv.gz")
    w(c("cell\tgsm\tcolumn\tn_umi", paste(bc, cells$gsm, cells$col, rowSums(counts), sep = "\t")), "obs.tsv.gz")
    man <- list(format = "singlet-cells-export", modality = modality)
    if (!is.null(groups)) man$provenance <- list(groups = groups)
    jsonlite::write_json(man, file.path(d, "manifest.json"), auto_unbox = TRUE)
    d
}

test_that("read_cells keeps every gene, stacks parts and joins layers", {
    skip_if_not_installed("SingleCellExperiment")
    td <- withr::local_tempdir()
    .rc_zip(td, "p1", data.frame(gsm = "GSM1", col = 0), rbind(c(1, 0, 0)))
    .rc_zip(td, "p2", data.frame(gsm = "GSM2", col = 0), rbind(c(0, 0, 0)))
    .rc_zip(td, "s1", data.frame(gsm = "GSM1", col = 0), rbind(c(1, 0, 0)), modality = "spliced")
    .rc_zip(td, "s2", data.frame(gsm = "GSM2", col = 0), rbind(c(0, 0, 0)), modality = "spliced")
    sce <- read_cells(td)
    expect_equal(dim(sce), c(3L, 2L))
    expect_equal(rownames(sce), c("ENSG1", "ENSG2", "ENSG3"))
    expect_equal(SummarizedExperiment::assayNames(sce), c("counts", "spliced"))
    expect_equal(sce$n_umi, c(1, 0))
})

test_that("read_cells adds the group column", {
    skip_if_not_installed("SingleCellExperiment")
    td <- withr::local_tempdir()
    g <- list(list(name = "KO", cells = list(GSM1 = list(0))), list(name = "WT", cells = list(GSM2 = list(4))))
    .rc_zip(td, "g", data.frame(gsm = c("GSM1", "GSM2"), col = c(0, 4)), rbind(c(1, 0, 0), c(0, 1, 0)), groups = g)
    expect_equal(read_cells(td)$group, c("KO", "WT"))
})

test_that("read_cells refuses layers from different searches", {
    skip_if_not_installed("SingleCellExperiment")
    td <- withr::local_tempdir()
    .rc_zip(td, "a", data.frame(gsm = "GSM1", col = 0), rbind(c(1, 0, 0)))
    .rc_zip(td, "b", data.frame(gsm = "GSM9", col = 3), rbind(c(0, 1, 0)), modality = "unspliced")
    expect_error(read_cells(td), "share no cells")
})
