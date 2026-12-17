test_that("asSCE keeps assays, gene and cell tables, alt and metadata", {
    d <- toyData()
    sce <- asSCE(d)
    expect_s4_class(sce, "SingleCellExperiment")
    expect_identical(dim(sce), c(3L, 3L))
    expect_identical(SummarizedExperiment::assayNames(sce),
        c("counts", "spliced"))
    expect_identical(as.matrix(SummarizedExperiment::assay(sce)),
        as.matrix(d$assays$counts))
    expect_s4_class(SummarizedExperiment::assay(sce), "dgCMatrix")
    expect_identical(SummarizedExperiment::rowData(sce)$gene_name,
        c("A", "B", "C"))
    expect_identical(sce$gsm_id, c("GSM1", "GSM1", "GSM2"))
    expect_true(is.factor(sce$cell_type))
    expect_identical(SingleCellExperiment::altExpNames(sce), "junctions")
    ae <- SingleCellExperiment::altExp(sce, "junctions")
    expect_identical(SummarizedExperiment::assayNames(ae), "junctions")
    expect_identical(colnames(ae), colnames(sce))
    expect_identical(S4Vectors::metadata(sce)$skipped_samples, character(0))
    expect_identical(as(d, "SingleCellExperiment"), sce)
})

test_that("asSCE of a result with no cells or no assays", {
    d <- toyData(alt = FALSE)
    d$assays <- lapply(d$assays, function(m) m[, 0, drop = FALSE])
    d$cells <- d$cells[0, , drop = FALSE]
    sce <- asSCE(d)
    expect_identical(dim(sce), c(3L, 0L))
    d2 <- toyData(alt = FALSE)
    d2$assays <- list()
    expect_identical(ncol(asSCE(d2)), 3L)
})

test_that("only singlet_data is converted", {
    expect_error(asSCE(list()), "singlet_data")
    expect_error(asSCE(matrix(1)), "singlet_data")
})

test_that("a file written with singlet reads back as a SingleCellExperiment", {
    m <- Matrix::sparseMatrix(i = c(1, 3), j = c(1, 2), x = c(5L, 2L),
        dims = c(3, 2),
        dimnames = list(c("ENSG01", "ENSG02", "ENSG03"), c("c1", "c2")))
    f <- singlet::write_s1(m, tempfile(fileext = ".s1"))
    sce <- asSCE(singlet::read_s1(f, as = "data"))
    expect_identical(dim(sce), c(3L, 2L))
    expect_equal(as.matrix(SummarizedExperiment::assay(sce, "counts")),
        as.matrix(m), ignore_attr = TRUE)
})

test_that("writeS1 stores an assay that loadSCE reads back", {
    m <- Matrix::sparseMatrix(i = c(1, 2, 3), j = c(1, 1, 2),
        x = c(1, 9, 4), dims = c(3, 2),
        dimnames = list(c("ENSG01", "ENSG02", "ENSG03"), c("c1", "c2")))
    sce <- SingleCellExperiment(assays = list(counts = m))
    f <- writeS1(sce, tempfile(fileext = ".s1"))
    back <- loadSCE(f, cacheDir = tempfile())
    expect_s4_class(back, "SingleCellExperiment")
    expect_identical(rownames(back), rownames(sce))
    expect_equal(sum(SummarizedExperiment::assay(back, "counts")), 14)
    expect_error(writeS1(m, tempfile()), "SingleCellExperiment")
})

test_that("asSPE takes the spot positions and drops them from colData", {
    skip_if_not_installed("SpatialExperiment")
    spe <- asSPE(toyData(spatial = TRUE))
    expect_s4_class(spe, "SpatialExperiment")
    xy <- SpatialExperiment::spatialCoords(spe)
    expect_identical(colnames(xy),
        c("pxl_col_in_fullres", "pxl_row_in_fullres"))
    expect_identical(unname(xy[, 1]), c(100, 200, NA))
    expect_false(any(c("spatial_x", "spatial_y") %in%
        colnames(SummarizedExperiment::colData(spe))))
    expect_identical(spe$sample_id, c("GSM1", "GSM1", "GSM2"))
    expect_identical(names(S4Vectors::metadata(spe)$spatial),
        c("GSM1", "GSM2"))
    expect_identical(S4Vectors::metadata(spe)$spatial$GSM2$positions, "grid")
})

test_that("asSPE needs positions", {
    skip_if_not_installed("SpatialExperiment")
    expect_error(asSPE(toyData()), "spatial = TRUE")
})
