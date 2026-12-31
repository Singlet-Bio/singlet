# SPDX-License-Identifier: MIT
# A study that mixes samples of a reference with and without the eight ribosomal RNA genes
# (python -P tests/python/_s1_synth.py <dir> --ribosomal, or SINGLET_S1_RIBOSOMAL_ROOT).

ribosomal_root <- local({
    cache <- NULL
    function() {
        if (!is.null(cache)) return(cache)
        env <- Sys.getenv("SINGLET_S1_RIBOSOMAL_ROOT")
        if (nzchar(env) && dir.exists(file.path(env, "s1"))) return(cache <<- normalizePath(env, winslash = "/"))
        py <- Sys.getenv("SINGLET_PYTHON", Sys.which("python"))
        top <- testthat::test_path("..", "..", "..")
        script <- normalizePath(file.path(top, "tests", "python", "_s1_synth.py"), mustWork = FALSE)
        if (!nzchar(py) || !file.exists(script)) return(NA_character_)
        out <- file.path(tempdir(), "s1_ribosomal")
        suppressWarnings(tryCatch(
            system2(py, c("-P", shQuote(script), shQuote(out), "--ribosomal"), stdout = TRUE, stderr = TRUE,
                    env = c(paste0("PYTHONPATH=", normalizePath(file.path(top, "python"), mustWork = FALSE)))),
            error = function(e) NULL))
        if (!file.exists(file.path(out, "genes.txt"))) return(NA_character_)
        cache <<- normalizePath(out, winslash = "/")
        cache
    }
})

NEW <- "GSM9000001"; OLD <- "GSM9000003"
IDS <- sprintf("ENSG9000000000%d", 1:8)

# `named`: which gene list the manifest names, "old", "new" or both; it depends on which group of samples shipped last.
with_ribosomal <- function(named, code) {
    testthat::skip_if_not_installed("SingleCellExperiment")
    r <- ribosomal_root()
    if (is.na(r)) testthat::skip("no ribosomal test study: python -P tests/python/_s1_synth.py <dir> --ribosomal")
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
    st <- singlet::singlet_study("GSE900001", base = r, force = TRUE)
    lists <- vapply(c(old = OLD, new = NEW), function(g) st$samples[[g]]$members[["exon_counts.1pz"]]$names$rows$pack, "")
    testthat::expect_false(lists[["old"]] == lists[["new"]])
    st$packs$exon <- if (named == "both") as.list(unname(lists)) else lists[[named]]
    code(st, r)
}
read_study <- function(...) suppressWarnings(singlet:::.s1_read_study(...))
truth <- function(root, sce, gsm) {
    m <- Matrix::readMM(file.path(root, sprintf("truth_%s.mtx", gsm)))
    genes <- utils::read.delim(file.path(root, "genes.txt"), header = FALSE, quote = "")$V1
    if (nrow(m) != length(genes)) genes <- genes[!grepl("^ENSG9000000000", genes)]
    bc <- readLines(file.path(root, sprintf("truth_%s_barcodes.txt", gsm)))
    s <- sce[, SummarizedExperiment::colData(sce)$gsm_id == gsm]
    have <- rownames(s)[rownames(s) %in% genes]
    expect_equal(unname(as.matrix(SummarizedExperiment::assay(s, "counts")[have, ])),
                 unname(as.matrix(m[match(have, genes), match(sub("^GSM[0-9]+_", "", colnames(s)), bc)])))
}

for (named in c("old", "new", "both")) test_that(paste("a mixed study keeps ribosomal genes and marks the other cells; list named:", named), {
    with_ribosomal(named, function(st, root) {
        expect_warning(sce <- singlet:::.s1_read_study(st), "ribosomal genes were measured in 40 of 65 cells")
        expect_true(all(IDS %in% rownames(sce)))
        expect_identical(anyDuplicated(rownames(sce)), 0L)
        cd <- SummarizedExperiment::colData(sce)
        expect_identical(cd$ribosomal_measured, cd$gsm_id == NEW)
        truth(root, sce, NEW)
        truth(root, sce, OLD)
        v <- singlet_gene_values(sce, "RNA18S")
        expect_identical(unname(is.na(v)), cd$gsm_id == OLD)
        expect_true(all(v[cd$gsm_id == NEW] > 0))
        expect_false(anyNA(singlet_gene_values(sce, rownames(sce)[[1L]])))

        new <- read_study(st, NEW)
        old <- read_study(st, OLD)
        expect_true(all(SummarizedExperiment::colData(new)$ribosomal_measured))
        expect_false(any(IDS %in% rownames(old)))
        expect_null(SummarizedExperiment::colData(old)$ribosomal_measured)

        cells <- suppressWarnings(singlet_cells(st, called))
        expect_identical(sum(!SummarizedExperiment::colData(cells)$ribosomal_measured), 25L)

        expect_warning(both <- singlet:::.combine_sces(list(old, new)), "ribosomal genes were measured in 40 of 65")
        expect_setequal(rownames(both), rownames(new))
        expect_identical(SummarizedExperiment::colData(both)$ribosomal_measured, rep(c(FALSE, TRUE), c(25L, 40L)))
        expect_equal(as.matrix(SummarizedExperiment::assay(both, "counts")[rownames(new), 26:65]), as.matrix(SummarizedExperiment::assay(new, "counts")))
        expect_identical(nrow(singlet:::.combine_sces(list(old, old[, 1:3]))), nrow(old))
    })
})
