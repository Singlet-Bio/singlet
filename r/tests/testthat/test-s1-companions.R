# SPDX-License-Identifier: MIT
# Surface proteins, sample tags, guides and receptors, and samples without gene expression, on the study of
# tests/python/_s1_companions_synth.py (built with `python` as in test-s1-modalities.R, or SINGLET_S1_COMPANIONS_ROOT).

companions_root <- local({
    cache <- NULL
    function() {
        if (!is.null(cache)) return(cache)
        env <- Sys.getenv("SINGLET_S1_COMPANIONS_ROOT")
        if (nzchar(env) && dir.exists(file.path(env, "store"))) return(cache <<- normalizePath(env, winslash = "/"))
        py <- Sys.getenv("SINGLET_PYTHON", Sys.which("python"))
        top <- testthat::test_path("..", "..", "..")
        script <- normalizePath(file.path(top, "tests", "python", "_s1_companions_synth.py"), mustWork = FALSE)
        if (!nzchar(py) || !file.exists(script)) return(NA_character_)
        out <- file.path(tempdir(), "s1_companions")
        dir.create(out, showWarnings = FALSE)
        suppressWarnings(tryCatch(
            system2(py, c("-P", shQuote(script), shQuote(out)), stdout = TRUE, stderr = TRUE,
                    env = c(paste0("PYTHONPATH=", normalizePath(file.path(top, "python"), mustWork = FALSE)))),
            error = function(e) NULL))
        if (!file.exists(file.path(out, "companions_GSM9000009.tsv"))) return(NA_character_)
        cache <<- normalizePath(out, winslash = "/")
        cache
    }
})

with_companions <- function(code) {
    testthat::skip_if_not_installed("SingleCellExperiment")
    r <- companions_root()
    if (is.na(r)) testthat::skip("no companion test study: python -P tests/python/_s1_companions_synth.py <dir>")
    d <- tempfile("singlet_cache_")
    dir.create(d)
    old <- Sys.getenv("SINGLET_CACHE_DIR", unset = NA)
    Sys.setenv(SINGLET_CACHE_DIR = d)
    singlet:::.s1_clear_memory()
    on.exit({
        if (is.na(old)) Sys.unsetenv("SINGLET_CACHE_DIR") else Sys.setenv(SINGLET_CACHE_DIR = old)
        unlink(d, recursive = TRUE)
        singlet:::.s1_clear_memory()
    })
    code(singlet::singlet_study("GSE900001", base = file.path(r, "store"), force = TRUE), r)
}

truth_of <- function(root, gsm, cells) {
    t <- utils::read.delim(file.path(root, sprintf("companions_%s.tsv", gsm)), header = FALSE, colClasses = c(V1 = "character"))
    as.matrix(t[match(sub("-.*$", "", sub("^GSM[0-9]+_", "", cells)), t$V1), -1L, drop = FALSE])
}
A <- "GSM9000001"; B <- "GSM9000003"; LONE <- "GSM9000009"
read_study <- function(...) singlet:::.s1_read_study(...)

test_that("the study lists what each sample holds", {
    with_companions(function(st, root) {
        expect_true(all(c("adt", "hto", "receptors") %in% singlet_study_modalities(st, A)))
        expect_setequal(singlet_study_modalities(st, LONE), c("atac", "adt"))
        f <- singlet_companion_files(st)
        expect_identical(f$with_expression, c(TRUE, TRUE, TRUE, FALSE, FALSE))
        expect_true(all(f$bytes > 0))
        expect_identical(singlet_companion_table(st, A, "tags")$kind, c("antibody", "antibody", "hashtag"))
        expect_equal(unname(singlet_companion_table(st, LONE, "tag_counts")), unname(truth_of(root, LONE, singlet_companion_table(st, LONE, "tag_calls")$barcode)))
        expect_error(singlet_companion_table(st, B, "receptor_cells"), class = "singlet_s1_modality_unavailable")
    })
})

test_that("counts and calls land on their cells", {
    with_companions(function(st, root) {
        plain <- read_study(st, A)
        sce <- read_study(st, A, modalities = c("counts", "protein", "hashtags"))
        expect_identical(colnames(sce), colnames(plain))
        expect_equal(SummarizedExperiment::assay(sce, "counts"), SummarizedExperiment::assay(plain, "counts"))
        t <- truth_of(root, A, colnames(sce))
        x <- t(as.matrix(SummarizedExperiment::assay(SingleCellExperiment::altExp(sce, "adt"), "counts")))
        expect_identical(colnames(x), c("CD3", "CD19"))
        expect_equal(unname(x), unname(t[, 1:2]))
        expect_equal(max(x[, "CD19"]), 70000)
        expect_equal(unname(as.matrix(SummarizedExperiment::assay(SingleCellExperiment::altExp(sce, "hto"), "counts"))[1L, ]), unname(t[, 3L]))
        expect_setequal(paste(sce$hashtag_call, sce$two_hashtags),
                        c("singlet ", "doublet tag 1;tag 2", "unassigned tag 1;tag 3", "unassigned "))
        expect_true(all(sce$adt_measured))
    })
})

test_that("receptors land on their cells", {
    testthat::skip_if_not_installed("nanoparquet")
    with_companions(function(st, root) {
        sce <- read_study(st, A, modalities = c("counts", "tcr"))
        cells <- singlet_companion_table(st, A, "receptor_cells")
        at <- match(cells$barcode, sub("-.*$", "", sub("^GSM[0-9]+_", "", colnames(sce))))
        expect_false(anyNA(at))
        expect_setequal(which(sce$receptor == "TCR"), at)
        expect_identical(sce$TRB_cdr3[at], as.character(cells$TRB_cdr3))
        expect_identical(sce$clonotype_id[at], paste0(A, "_", cells$clonotype_id))
        expect_identical(sce$receptor_paired[at], as.logical(cells$paired))
        only <- read_study(st, A, modalities = "receptors")
        expect_identical(dim(only), c(0L, ncol(sce)))
        expect_identical(nrow(singlet_companion_table(st, A, "receptor_contigs")), 8L)
    })
})

test_that("samples join, and one without the type is empty there", {
    with_companions(function(st, root) {
        expect_warning(sce <- read_study(st, c(A, B), modalities = c("counts", "protein", "guides")), "do not have it")
        expect_setequal(sce$gsm_id[sce$adt_measured], A)
        b <- sce[, sce$gsm_id == B]
        expect_equal(unname(t(as.matrix(SummarizedExperiment::assay(SingleCellExperiment::altExp(b, "crispr"), "counts")))),
                     unname(truth_of(root, B, colnames(b))))
        some <- singlet_cells(st, samples = A, modalities = c("counts", "protein"), max_cells = 5)
        expect_identical(dim(SingleCellExperiment::altExp(some, "adt")), c(2L, 5L))
    })
})

test_that("a sample without gene expression loads by itself", {
    with_companions(function(st, root) {
        sce <- read_study(st, LONE)
        expect_identical(dim(sce), c(0L, 3L))
        expect_equal(unname(t(as.matrix(SummarizedExperiment::assay(SingleCellExperiment::altExp(sce, "adt"), "counts")))),
                     unname(truth_of(root, LONE, colnames(sce))))
        expect_error(read_study(st, c(A, LONE)), "call of their own")
        expect_error(read_study(st, LONE, modalities = "counts"), class = "singlet_s1_modality_unavailable")
        expect_error(read_study(st, LONE, modalities = "atac"), class = "singlet_s1_modality_unavailable")
    })
})

test_that("errors name what there is, and stale data are refused", {
    with_companions(function(st, root) {
        expect_error(read_study(st, B, modalities = c("counts", "protein")), "no requested sample has adt")
        st$samples[[A]]$sha256 <- strrep("0", 64)
        expect_error(read_study(st, A, modalities = c("counts", "protein")), "earlier version")
    })
})

test_that("an offline copy holds these files too", {
    with_companions(function(st, root) {
        old <- Sys.getenv("SINGLET_DATA_BASE", unset = NA)
        Sys.setenv(SINGLET_DATA_BASE = file.path(root, "store"))
        on.exit(if (is.na(old)) Sys.unsetenv("SINGLET_DATA_BASE") else Sys.setenv(SINGLET_DATA_BASE = old))
        mp <- singlet:::.s1_download("GSE900001")
        Sys.setenv(SINGLET_DATA_BASE = "http://127.0.0.1:1")
        singlet:::.s1_clear_memory()
        expect_length(list.files(file.path(dirname(dirname(mp)), "e"), recursive = TRUE), 5L)
        sce <- singlet:::.s1_load_manifest(mp, LONE)
        expect_identical(dim(SingleCellExperiment::altExp(sce, "adt")), c(2L, 3L))
    })
})

test_that("a live study loads its proteins, tags and receptors", {
    testthat::skip_if_not(identical(Sys.getenv("SINGLET_LIVE"), "1"))
    testthat::skip_if_not_installed("nanoparquet")
    with_companions(function(st, root) {
        st <- singlet_study("GSE301689")
        g <- singlet_companion_files(st)$gsm_id[[1L]]
        sce <- read_study(st, g, modalities = c("protein", "hashtags", "receptors"), sample_facts = FALSE)
        expect_identical(ncol(sce), 18828L)
        total <- function(k) sum(SummarizedExperiment::assay(SingleCellExperiment::altExp(sce, k), "counts"))
        expect_equal(total("adt") + total("hto"), 93747191)
        expect_identical(sum(sce$receptor != ""), 15596L)
        expect_identical(sum(sce$receptor_paired), 12438L)
    })
})
