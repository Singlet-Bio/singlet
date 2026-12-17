# The live atlas. Off by default; see skipIfNoLive().

test_that("a GEO sample loads as a SingleCellExperiment", {
    skipIfNoLive()
    sce <- loadSCE("GSM4728858", modalities = "counts")
    expect_s4_class(sce, "SingleCellExperiment")
    expect_true(all(sce$gsm_id == "GSM4728858"))
    expect_true("cell_type" %in% colnames(SummarizedExperiment::colData(sce)))
})

test_that("a Visium sample with the authors' positions and lowres image", {
    skipIfNoLive()
    skip_if_not_installed("SpatialExperiment")
    skip_if_not_installed("png")
    spe <- loadSPE("GSM7998254", modalities = "counts")
    expect_s4_class(spe, "SpatialExperiment")
    expect_true(all(spe$sample_id == "GSM7998254"))
    xy <- SpatialExperiment::spatialCoords(spe)
    matched <- !is.na(xy[, 1])
    expect_gt(sum(matched), 0.9 * ncol(spe))
    expect_gt(max(xy[matched, 1]), 1000)
    expect_equal(sum(spe$in_tissue[matched]), 2513L)
    img <- SpatialExperiment::imgData(spe)
    expect_identical(img$image_id, "lowres")
    expect_equal(img$scaleFactor, 0.01789122, tolerance = 1e-6)
    md <- S4Vectors::metadata(spe)$spatial[["GSM7998254"]]
    expect_identical(md$positions, "authors")
})

test_that("a Visium sample without positions keeps the array grid", {
    skipIfNoLive()
    skip_if_not_installed("SpatialExperiment")
    spe <- loadSPE("GSM7113330", modalities = "counts")
    xy <- SpatialExperiment::spatialCoords(spe)
    expect_equal(unname(xy[, 1]), as.numeric(spe$array_col))
    expect_equal(unname(xy[, 2]), as.numeric(spe$array_row))
    expect_identical(nrow(SpatialExperiment::imgData(spe)), 0L)
    expect_identical(
        S4Vectors::metadata(spe)$spatial[["GSM7113330"]]$positions, "grid")
})
