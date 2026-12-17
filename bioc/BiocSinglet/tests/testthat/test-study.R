# Loaders on the synthetic study, served from a local directory.
withStudy <- function(code) {
    root <- skipIfNoStudy()
    withr::local_envvar(SINGLET_DATA_BASE = root)
    force(code)
}

test_that("loadSCE reads a study as a SingleCellExperiment", {
    withStudy({
        sce <- suppressWarnings(loadSCE("GSE900001", cacheDir = tempfile()))
        expect_s4_class(sce, "SingleCellExperiment")
        expect_true(all(c("counts", "spliced", "unspliced") %in%
            SummarizedExperiment::assayNames(sce)))
        expect_setequal(unique(sce$gsm_id), c("GSM9000001", "GSM9000003"))
        expect_true(all(c("gene_id", "gene_name") %in%
            colnames(SummarizedExperiment::rowData(sce))))
        skipped <- S4Vectors::metadata(sce)$skipped_samples
        expect_identical(skipped$gsm_id, "GSM9000002")
    })
})

test_that("cellsSCE takes an expression, a function or nothing", {
    withStudy({
        cd <- tempfile()
        all1 <- cellsSCE("GSE900001", samples = "GSM9000001", cacheDir = cd)
        cut <- stats::median(all1$n_umi_exon)
        big <- cellsSCE("GSE900001", n_umi_exon > cut,
            samples = "GSM9000001", cacheDir = cd)
        expect_true(all(big$n_umi_exon > cut))
        expect_lt(ncol(big), ncol(all1))
        f <- function(df) df$n_umi_exon > cut
        expect_identical(colnames(cellsSCE("GSE900001", f,
            samples = "GSM9000001", cacheDir = cd)), colnames(big))
        none <- cellsSCE("GSE900001", n_umi_exon > 1e12,
            samples = "GSM9000001", cacheDir = cd)
        expect_identical(ncol(none), 0L)
    })
})

test_that("singletSamples gives a DataFrame named by sample", {
    withStudy({
        s <- singletSamples("GSE900001", cacheDir = tempfile())
        expect_s4_class(s, "DataFrame")
        expect_identical(rownames(s), s$gsm_id)
        expect_true(all(c("n_cells", "modalities") %in% colnames(s)))
    })
})

test_that("downloadStudy keeps a local copy that loadSCE reads", {
    withStudy({
        cd <- tempfile()
        mp <- downloadStudy("GSE900001", cacheDir = cd)
        expect_true(file.exists(mp))
        sce <- suppressWarnings(loadSCE(mp, cacheDir = cd))
        expect_gt(ncol(sce), 0L)
    })
})
