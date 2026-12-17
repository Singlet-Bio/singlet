# SPDX-License-Identifier: MIT
# The plain container (R/singlet_data.R) and the cache helpers (R/cache.R).

mk <- function(genes, cells, gsm, extra = NULL, seed = 1) {
    set.seed(seed)
    m <- Matrix::rsparsematrix(length(genes), length(cells), 0.5, rand.x = function(n) sample(1:9, n, TRUE))
    dimnames(m) <- list(genes, paste0(gsm, "_", cells))
    cd <- data.frame(gsm_id = rep(gsm, length(cells)), stringsAsFactors = FALSE)
    if (!is.null(extra)) cd[[extra]] <- factor(rep("x", length(cells)))
    singlet:::.sd_new(list(counts = m, spliced = m), data.frame(gene_id = genes, gene_name = toupper(genes)), cd,
                      alt = list(sj = Matrix::sparseMatrix(i = 1, j = 1, x = 2, dims = c(1L, length(cells)),
                                                           dimnames = list(paste0(gsm, ":1-2"), colnames(m)))),
                      metadata = list(skipped_samples = data.frame(gsm_id = character(0), reason = character(0))))
}

test_that("a singlet_data object has dims, dimnames and a print method", {
    d <- mk(c("g1", "g2", "g3"), c("A", "B"), "GSM1")
    expect_s3_class(d, "singlet_data")
    expect_identical(dim(d), c(3L, 2L))
    expect_identical(rownames(d), c("g1", "g2", "g3"))
    expect_identical(colnames(d), c("GSM1_A", "GSM1_B"))
    expect_identical(rownames(d$cells), colnames(d))
    expect_identical(rownames(d$genes), rownames(d))
    expect_output(print(d), "3 genes x 2 cells")
    expect_output(print(d), "GSM1")
})

test_that("combining keeps shared genes, unions the cell columns and the alt features", {
    a <- mk(c("g1", "g2", "g3"), c("A", "B"), "GSM1", extra = "only_a")
    b <- mk(c("g3", "g2", "g4"), c("C"), "GSM2", seed = 2)
    b$metadata$skipped_samples <- data.frame(gsm_id = "GSM9", reason = "empty")
    d <- singlet:::.sd_combine(list(a, b))
    expect_identical(rownames(d), c("g2", "g3"))
    expect_identical(colnames(d), c("GSM1_A", "GSM1_B", "GSM2_C"))
    expect_equal(as.matrix(d$assays$counts[, "GSM2_C"]), as.matrix(b$assays$counts[c("g2", "g3"), "GSM2_C"]))
    expect_identical(d$cells$gsm_id, c("GSM1", "GSM1", "GSM2"))
    expect_true(is.factor(d$cells$only_a))
    expect_identical(as.character(d$cells$only_a), c("x", "x", NA))
    expect_identical(rownames(d$alt$sj), c("GSM1:1-2", "GSM2:1-2"))
    expect_identical(dim(d$alt$sj), c(2L, 3L))
    expect_identical(d$metadata$skipped_samples$gsm_id, "GSM9")
    expect_error(singlet:::.sd_combine(list(a, mk("zz", "Q", "GSM3"))), "no genes in common")
})

test_that("an assay missing from one input is left out with a warning", {
    a <- mk(c("g1", "g2"), c("A"), "GSM1")
    b <- mk(c("g1", "g2"), c("B"), "GSM2")
    b$assays$spliced <- NULL
    expect_warning(d <- singlet:::.sd_combine(list(a, b)), "spliced")
    expect_identical(names(d$assays), "counts")
})

test_that("as = \"seurat\" builds a Seurat object from a singlet_data object", {
    skip_if_not_installed("SeuratObject")
    skip_if_not_installed("Seurat")
    d <- mk(c("g1", "g2", "g3"), c("A", "B"), "GSM1")
    obj <- singlet:::.sd_to_seurat(d)
    expect_s4_class(obj, "Seurat")
    expect_identical(sort(SeuratObject::Assays(obj)), c("RNA", "spliced"))
    expect_identical(as.character(obj$gsm_id), c("GSM1", "GSM1"))
})

test_that("the cache can be listed and cleared, and outdated sample copies are found", {
    d <- file.path(tempdir(), "singlet-cache-test")
    unlink(d, recursive = TRUE)
    expect_equal(sum(singlet_cache(d)$files), 0)
    expect_false(dir.exists(d))  # listing does not create it
    dir.create(file.path(d, "s1", "m"), recursive = TRUE)
    dir.create(file.path(d, "s1", "s", "GSM1"), recursive = TRUE)
    jsonlite::write_json(list(samples = list(list(gsm = "GSM1", key = "s1/s/GSM1/new.s1"))), file.path(d, "s1", "m", "GSE1.json"),
                         auto_unbox = TRUE)
    writeBin(as.raw(1:10), file.path(d, "s1", "s", "GSM1", "new.s1"))
    writeBin(as.raw(1:20), file.path(d, "s1", "s", "GSM1", "old.s1"))
    writeBin(as.raw(1:5), file.path(d, "s1", "s", "GSM1", "x.s1.123.part"))
    writeBin(as.raw(1:5), file.path(d, "GSE1.singlet"))
    info <- singlet_cache(d)
    expect_identical(attr(info, "path"), d)
    expect_equal(info$files[info$kind == "samples"], 3L)
    expect_equal(info$files[info$kind == "legacy bundles"], 1L)
    gone <- singlet_cache_clear("outdated", cache_dir = d, ask = FALSE)
    expect_setequal(basename(gone), c("old.s1", "x.s1.123.part"))
    expect_true(file.exists(file.path(d, "s1", "s", "GSM1", "new.s1")))
    singlet_cache_clear("legacy", cache_dir = d, ask = FALSE)
    expect_false(file.exists(file.path(d, "GSE1.singlet")))
    singlet_cache_clear("all", cache_dir = d, ask = FALSE)
    expect_false(dir.exists(d))
})

test_that("the default cache is the user cache directory, or SINGLET_CACHE_DIR", {
    withr::local_envvar(SINGLET_CACHE_DIR = "")
    expect_identical(attr(singlet_cache(), "path"), tools::R_user_dir("singlet", "cache"))
    withr::local_envvar(SINGLET_CACHE_DIR = file.path(tempdir(), "elsewhere"))
    expect_identical(attr(singlet_cache(), "path"), file.path(tempdir(), "elsewhere"))
})

test_that("a request-rate ceiling spaces requests and is off by default", {
    withr::local_options(singlet.max_requests_per_minute = NULL)
    withr::local_envvar(SINGLET_MAX_REQUESTS_PER_MINUTE = "")
    expect_true(is.na(singlet:::.singlet_rate_limit()))
    expect_false(singlet:::.singlet_throttle())
    withr::local_envvar(SINGLET_MAX_REQUESTS_PER_MINUTE = "30")
    expect_equal(singlet:::.singlet_rate_limit(), 30)
    withr::local_options(singlet.max_requests_per_minute = 10)  # both set: the stricter wins
    expect_equal(singlet:::.singlet_rate_limit(), 10)
    withr::local_envvar(SINGLET_MAX_REQUESTS_PER_MINUTE = "")
    withr::local_options(singlet.max_requests_per_minute = 600)  # 0.15 s apart
    expect_equal(singlet:::.singlet_rate_limit(), 600)
    expect_false(singlet:::.singlet_throttle("http://127.0.0.1:8123/s1/m/GSE1.json"))  # a local server is not paced
    expect_true(singlet:::.singlet_local_url("http://localhost/s1"))
    expect_false(singlet:::.singlet_local_url("https://data.singlet.bio/s1"))
    expect_false(singlet:::.singlet_local_url("http://localhost.example.com/s1"))
    t0 <- Sys.time()
    for (i in 1:3) singlet:::.singlet_throttle()
    expect_gte(as.numeric(difftime(Sys.time(), t0, units = "secs")), 0.2)
})
