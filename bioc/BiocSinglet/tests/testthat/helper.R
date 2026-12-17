# A small singlet_data object built from parts, as singlet's readers return.
toyData <- function(alt = TRUE, spatial = FALSE) {
    genes <- c("ENSG01", "ENSG02", "ENSG03")
    cells <- c("GSM1_AAAC", "GSM1_AAAG", "GSM2_AAAC")
    m <- Matrix::sparseMatrix(i = c(1, 2, 3, 1), j = c(1, 2, 2, 3),
        x = c(4, 1, 7, 2), dims = c(3, 3), dimnames = list(genes, cells))
    cd <- data.frame(gsm_id = c("GSM1", "GSM1", "GSM2"),
        cell_type = factor(c("B cell", "T cell", "B cell")),
        row.names = cells)
    if (spatial) {
        cd$spatial_x <- c(100, 200, NA)
        cd$spatial_y <- c(10, 20, NA)
        cd$in_tissue <- c(TRUE, FALSE, TRUE)
    }
    gd <- data.frame(gene_id = genes, gene_name = c("A", "B", "C"),
        row.names = genes)
    al <- list()
    if (alt) {
        al$junctions <- Matrix::sparseMatrix(i = c(1, 2), j = c(1, 3),
            x = c(3, 5), dims = c(2, 3),
            dimnames = list(c("j1", "j2"), cells))
    }
    md <- list(skipped_samples = character(0))
    if (spatial) {
        md$spatial <- list(
            GSM1 = list(meta = list(library_id = "GSM1",
                positions = "authors"), images = list(), scale = list()),
            GSM2 = list(meta = list(library_id = "GSM2", positions = "grid"),
                images = list(), scale = list()))
    }
    structure(list(assays = list(counts = m, spliced = m), genes = gd,
        cells = cd, alt = al, metadata = md), class = "singlet_data")
}

# Tests that read the live atlas run only with SINGLET_LIVE_TESTS=1 (one
# continuous-integration job sets it), and only when the host answers.
skipIfNoLive <- function(host = "data.singlet.bio") {
    testthat::skip_if_not(identical(Sys.getenv("SINGLET_LIVE_TESTS"), "1"),
        "set SINGLET_LIVE_TESTS=1 to read the live atlas")
    testthat::skip_if_offline(host)
}

# The synthetic study that singlet's tests build (three samples, real codec;
# python -P tests/python/_s1_synth.py <dir> in the singlet repository).
skipIfNoStudy <- function() {
    root <- Sys.getenv("SINGLET_S1_TEST_ROOT")
    if (!nzchar(root) || !dir.exists(file.path(root, "s1"))) {
        testthat::skip("set SINGLET_S1_TEST_ROOT to a synthetic study")
    }
    normalizePath(root, winslash = "/")
}
