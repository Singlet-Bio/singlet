# SPDX-License-Identifier: MIT
# Visium samples: spot tables, the authors' files, SpatialExperiment and the Seurat image slot.
# The first block needs no network; the network blocks read two real samples from data.singlet.bio.

test_that("barcodes match across prefixes and suffixes", {
    expect_equal(singlet:::.s1_sp_key(c("AAAC-1", "S1_AAAC-1", "AAAC")), rep("AAAC", 3))
})

test_that("a sample's spatial link is the manifest's own, else the study index", {
    st <- list(gse = "GSE1", samples = list(GSM1 = list(spatial = list(positions = "authors"))))
    expect_equal(singlet:::.s1_sp_link(st, "GSM1")$positions, "authors")
})

test_that("the images argument is checked", {
    expect_equal(singlet:::.s1_sp_check_images(c("lowres", "hires", "lowres")), c("lowres", "hires"))
    expect_error(singlet:::.s1_sp_check_images("full"), "lowres")
})

test_that("a grid-only sample keeps the array grid and singlet's tissue call", {
    tsv <- data.frame(barcode = c("A-1", "B-1", "C-1"), array_row = c(0, 1, 2), array_col = c(5, 6, 7),
                      in_tissue = c(1, 0, 1))
    study <- list(gse = "GSE1", samples = list(GSM1 = list(spatial = list(positions = "grid", in_tissue_source = "singlet",
                                                                          files = list(), note = "no positions"))))
    s <- singlet:::.s1_sp_sample(study, "GSM1", tsv, c(1L, 2L, 3L), tsv$barcode)
    expect_equal(s$table$spatial_x, c(5, 6, 7))
    expect_equal(s$table$spatial_y, c(0, 1, 2))
    expect_equal(s$table$in_tissue, c(TRUE, FALSE, TRUE))
    expect_equal(unique(s$table$in_tissue_source), "singlet")
    expect_length(s$images, 0L)
    expect_equal(s$meta$positions, "grid")
})

test_that("author positions are matched by barcode and unmatched spots are NA", {
    d <- withr::local_tempdir()
    pos <- file.path(d, "pos.csv")
    writeLines(c("barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres",
                 "S_A-1,1,0,5,100,200", "S_B-1,0,1,6,110,210"), pos)
    sha <- singlet:::pz2_sha256_(readBin(pos, "raw", file.size(pos)))
    root <- file.path(d, "root")
    dir.create(file.path(root, "s1", "sp", "GSM1"), recursive = TRUE)
    key <- sprintf("s1/sp/GSM1/%s.csv", substr(sha, 1, 32))
    file.copy(pos, file.path(root, key))
    link <- list(positions = "authors", in_tissue_source = "authors", scalefactors = NULL,
                 files = list(tissue_positions = list(key = key, sha256 = sha, source_url = "https://example.org/p")))
    study <- list(gse = "GSE1", samples = list(GSM1 = list(spatial = link)), root = file.path(d, "cache"),
                  transport = list(kind = "dir", root = root, base = root))
    tsv <- data.frame(array_row = c(0, 1, 2), array_col = c(5, 6, 7), in_tissue = c(0, 0, 1))
    s <- singlet:::.s1_sp_sample(study, "GSM1", tsv, 1:3, c("A-1", "B-1", "C-1"))
    expect_equal(s$table$spatial_x, c(200, 210, NA))
    expect_equal(s$table$spatial_y, c(100, 110, NA))
    expect_equal(s$table$in_tissue, c(TRUE, FALSE, TRUE))  # authors' flag where present, ours for the unmatched spot
    expect_equal(s$table$in_tissue_source, c("authors", "authors", "singlet"))
    expect_length(s$images, 0L)  # no scale factors: nothing to place an image with
    # a damaged copy fails its checksum
    unlink(file.path(d, "cache"), recursive = TRUE)
    link$files$tissue_positions$sha256 <- strrep("0", 64)
    study$samples$GSM1$spatial <- link
    expect_error(singlet:::.s1_sp_file(study, link$files$tissue_positions), "sha256")
})

test_that("as = \"spe\" points to BiocSinglet", {
    expect_error(singlet::load("GSM7998254", as = "spe"), class = "singlet_moved_to_bioc")
})

# ---- real samples ---------------------------------------------------------------------------------------------------

with_cache <- function() file.path(tempdir(), "singlet-spatial-test")

test_that("GSM7998254 (authors' positions) has its spot positions and lowres image with spatial = TRUE", {
    skip_if_no_live()
    d <- singlet::load("GSM7998254", spatial = TRUE, cache_dir = with_cache(), modalities = "counts")
    cd <- d$cells
    expect_true(all(c("array_row", "array_col", "library_id", "in_tissue", "in_tissue_source", "spatial_x", "spatial_y") %in%
                    colnames(cd)))
    matched <- !is.na(cd$spatial_x)
    expect_gt(sum(matched), 0.9 * nrow(cd))
    expect_gt(max(cd$spatial_x[matched]), 1000)  # full-resolution pixels, not the 0-127 grid
    expect_equal(sum(cd$in_tissue[matched]), 2513L)
    expect_true(all(cd$in_tissue_source[matched] == "authors"))
    sp <- d$metadata$spatial[["GSM7998254"]]
    expect_equal(sp$meta$positions, "authors")
    expect_equal(sp$meta$scalefactors$tissue_lowres_scalef, 0.01789122, tolerance = 1e-6)
    expect_true(file.exists(sp$images$lowres))
    expect_equal(unname(sp$scale[["lowres"]]), 0.01789122, tolerance = 1e-6)
    expect_true(length(sp$meta$source_urls) > 0L)
    # the default load leaves the spot columns out
    plain <- singlet::load("GSM7998254", cache_dir = with_cache(), modalities = "counts", sample_facts = FALSE)
    expect_false("spatial_x" %in% colnames(plain$cells))
    expect_null(plain$metadata$spatial)
})

test_that("GSM7998254 as Seurat carries an image with the author coordinates", {
    skip_if_no_live()
    skip_if_not_installed("SeuratObject")
    skip_if_not_installed("Seurat")
    skip_if_not_installed("png")
    obj <- singlet::load("GSM7998254", as = "seurat", cache_dir = with_cache(), modalities = "counts")
    expect_equal(SeuratObject::Images(obj), "GSM7998254")
    expect_true(all(c("in_tissue", "array_row", "array_col", "in_tissue_source") %in% colnames(obj@meta.data)))
    expect_equal(sum(obj$in_tissue[!is.na(obj$in_tissue)]), 2513L)
    expect_equal(obj@misc$spatial$GSM7998254$positions, "authors")
})

test_that("GSM7113330 (hires image only, no positions) keeps the grid and has no images", {
    skip_if_no_live()
    d <- singlet::load("GSM7113330", spatial = TRUE, cache_dir = with_cache(), modalities = "counts")
    expect_equal(d$cells$spatial_x, as.numeric(d$cells$array_col))
    expect_equal(d$cells$spatial_y, as.numeric(d$cells$array_row))
    expect_true(all(d$cells$in_tissue_source == "singlet"))
    expect_length(d$metadata$spatial[["GSM7113330"]]$images, 0L)
    expect_equal(d$metadata$spatial[["GSM7113330"]]$meta$positions, "grid")
})

test_that("GSM7113330 as Seurat has the grid in meta.data and no image", {
    skip_if_no_live()
    skip_if_not_installed("Seurat")
    obj <- singlet::load("GSM7113330", as = "seurat", cache_dir = with_cache(), modalities = "counts")
    expect_length(SeuratObject::Images(obj), 0L)
    expect_true(all(c("array_row", "array_col", "in_tissue") %in% colnames(obj@meta.data)))
})
