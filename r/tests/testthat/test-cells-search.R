# SPDX-License-Identifier: MIT
# Atlas-wide cell search (R/cells_search.R): request building, answer parsing, paging and gather's grouping, all offline
# (the API calls are mocked).

answers <- function() {
    list(
        cells = list(totals = list(cells = 1631, samples = 1, studies = 1),
                     studies = list(list(gse_id = "GSE114724", cells = 1631, samples = 1)),
                     samples = list(list(gsm_id = "GSM3148582", gse_id = "GSE114724", cells = 1631)),
                     facets = list(sex = list()), unmapped = list(tissue = list(samples = 10)),
                     caveats = list("previews"), basis = list(index_version = "v1")),
        plan1 = list(totals = list(cells = 10, samples = 3, studies = 2),
                     samples = list(list(gsm_id = "GSM1", gse_id = "GSE10", cells = 5), list(gsm_id = "GSM2", gse_id = "GSE20", cells = 3)),
                     query = list(where = list(and = list(list(field = "cell_type", any = list("T cell")),
                                                          list(field = "tissue", any = list("blood"))))),
                     filters = list(list(field = "cell_type", values = list(list(value = "T cell", ids = list("CL:0000084"),
                                                                                  labels = list("T cell")))))),
        plan2 = list(totals = list(cells = 10, samples = 3, studies = 2),
                     samples = list(list(gsm_id = "GSM3", gse_id = "GSE10", cells = 2)))
    )
}

test_that("where is sent as JSON and the answer becomes data frames", {
    seen <- list()
    local_mocked_bindings(.singlet_api_json = function(path, params = list(), what = "") {
        seen[[length(seen) + 1L]] <<- list(path = path, params = params)
        answers()$cells
    })
    hits <- singlet_search_cells(list(cell_type = "T cell", sex = "female"), limit = 5)
    expect_s3_class(hits, "singlet_cell_search")
    expect_equal(seen[[1]]$path, "cells")
    expect_equal(jsonlite::fromJSON(seen[[1]]$params$where), list(cell_type = "T cell", sex = "female"))
    expect_equal(seen[[1]]$params$limit, 5L)
    expect_null(seen[[1]]$params$include_low_qc)
    expect_equal(hits$totals$cells, 1631)
    expect_equal(hits$studies$gse_id, "GSE114724")
    expect_equal(hits$samples$cells, 1631)
    expect_equal(hits$unmapped$tissue$samples, 10)
    expect_output(print(hits), "1,631 cells in 1 samples of 1 studies")
    expect_error(singlet_search_cells(), "where")
})

test_that("an empty answer gives empty tables", {
    local_mocked_bindings(.singlet_api_json = function(...) list(totals = list(cells = 0, samples = 0, studies = 0),
                                                                  studies = list(), samples = list()))
    hits <- singlet_search_cells(question = "nothing")
    expect_equal(nrow(hits$studies), 0L)
    expect_named(hits$samples, c("gsm_id", "gse_id", "cells"))
})

test_that("the plan lists samples by matching cells, paged until max_cells or the last sample", {
    offsets <- integer()
    local_mocked_bindings(.singlet_api_json = function(path, params = list(), what = "") {
        expect_equal(path, "cells")
        offsets <<- c(offsets, params$offset)
        if (params$offset == 0L) answers()$plan1 else answers()$plan2
    })
    s <- singlet_cells_slice(list(cell_type = "T cell"), max_cells = 1000L, page_cells = 2L)
    expect_equal(offsets, c(0L, 2L))
    expect_true(s$complete)
    expect_equal(s$total, 10)
    expect_equal(s$samples$gsm_id, c("GSM1", "GSM2", "GSM3"))
    expect_equal(s$samples$cells, c(5, 3, 2))
    offsets <- integer()
    s <- singlet_cells_slice(list(cell_type = "T cell"), max_cells = 4L)
    expect_equal(offsets, 0L)
    expect_equal(s$samples$gsm_id, "GSM1")
    expect_false(s$complete)
    s <- singlet_cells_slice(list(cell_type = "T cell"), max_samples = 2L)
    expect_equal(nrow(s$samples), 2L)
})

test_that("the cell matcher keeps called cells of the cell types, sexes and ranges asked for", {
    qw <- list(and = list(list(field = "cell_type", any = list("T cell")), list(field = "tissue", any = list("blood")),
                          list(field = "sex", any = list("female")), list(field = "n_umi", min = 100)))
    fl <- list(list(field = "cell_type", values = list(list(value = "T cell", ids = list("CL:0000084"), labels = list("T cell")))),
               list(field = "sex", values = list(list(value = "female", ids = list("PATO:0000383"), labels = list("female")))))
    df <- data.frame(
        cell_type_path = c("CL:0000000>CL:0000084", "CL:0000000>CL:0000084>CL:0000624", "CL:0000000>CL:0000236", NA, "CL:0000084", "CL:0000084"),
        sex_chrom = c("female", "female", "female", "female", "male", "female"),
        n_umi_exon = c(90, 100, 500, 500, 500, 500), n_umi_intron = c(20, 0, 0, 0, 0, 0),
        called = c(TRUE, TRUE, TRUE, TRUE, TRUE, FALSE), stringsAsFactors = FALSE
    )
    m <- singlet:::.singlet_cell_matcher(qw, fl)
    expect_equal(m(df), c(TRUE, TRUE, FALSE, FALSE, FALSE, FALSE))
    # not() of a sample field keeps every cell; not() of a cell field inverts it
    expect_equal(sum(singlet:::.singlet_cell_matcher(list(not = list(field = "tissue", any = list("lung"))), NULL)(df)), 5L)
    expect_equal(singlet:::.singlet_cell_matcher(list(not = list(field = "sex", any = list("male"))), fl)(df),
                 c(TRUE, TRUE, TRUE, TRUE, FALSE, FALSE))
    expect_equal(sum(singlet:::.singlet_cell_matcher(NULL, NULL)(df)), 5L)
})

test_that("a seeded subset is reproducible and leaves the caller's RNG alone", {
    set.seed(7); before <- runif(1); set.seed(7)
    a <- singlet:::.singlet_seeded_subset(100L, 10L, seed = 3L)
    expect_equal(runif(1), before)
    expect_equal(a, singlet:::.singlet_seeded_subset(100L, 10L, seed = 3L))
    expect_length(a, 10L)
})

test_that("fetch loads each planned sample whole and caps the filtered cells", {
    got <- list()
    local_mocked_bindings(
        .singlet_api_json = function(path, params = list(), what = "") answers()$plan2,
        singlet_study = function(accession, cache_dir = NULL, ...) accession,
        singlet_cells = function(x, where = NULL, samples = NULL, whole_max = NULL, ...) {
            got[[length(got) + 1L]] <<- list(x = x, samples = samples, whole_max = whole_max, is_fn = is.function(where))
            SingleCellExperiment::SingleCellExperiment(assays = list(counts = matrix(1L, 2, 6, dimnames = list(c("a", "b"), paste0(samples, "_", 1:6)))))
        }
    )
    skip_if_not_installed("SingleCellExperiment")
    sce <- singlet_fetch_cells(list(cell_type = "T cell"), max_cells = 4L, seed = 1L)
    expect_equal(ncol(sce), 4L)
    expect_equal(got[[1]]$x, "GSE10")
    expect_equal(got[[1]]$samples, "GSM3")
    expect_equal(got[[1]]$whole_max, Inf)
    expect_true(got[[1]]$is_fn)
    expect_equal(colnames(sce), colnames(singlet_fetch_cells(list(cell_type = "T cell"), max_cells = 4L, seed = 1L)))
})

test_that("gather groups cells by study and merges repeated samples", {
    got <- list()
    local_mocked_bindings(
        .singlet_cells_by_column = function(gse, cols_by_gsm, cache_dir = NULL, ...) {
            got[[gse]] <<- cols_by_gsm
            gse
        },
        .combine_sces = function(sces) unlist(sces)
    )
    out <- singlet_gather(list(list(gsm = "GSM1", columns = c(2L, 0L)), list("GSM3", 1L), list(gsm = "GSM1", columns = 2L),
                               list(gsm = "GSM2", columns = 5L)),
                          gse = c(GSM1 = "GSE10", GSM2 = "GSE20", GSM3 = "GSE10"))
    expect_equal(sort(out), c("GSE10", "GSE20"))
    expect_equal(got$GSE10, list(GSM1 = c(0L, 2L), GSM3 = 1L))
    expect_equal(got$GSE20, list(GSM2 = 5L))
    expect_error(singlet_gather(list()), "no cells")
    # a named list GSM = columns works too
    got <- list()
    singlet_gather(list(GSM2 = 5L), gse = c(GSM2 = "GSE20"))
    expect_equal(got$GSE20, list(GSM2 = 5L))
})

test_that("the cell search hits the live API", {
    skip_on_cran()
    skip_if_offline("singlet.bio")
    skip_if(nzchar(Sys.getenv("SINGLET_OFFLINE")))
    hits <- singlet_search_cells(list(cell_type = "T cell"), limit = 2)
    expect_gt(hits$totals$cells, 0)
    f <- singlet_cell_fields()
    expect_true(all(c("cell_type", "sex", "ancestry", "tissue", "disease") %in% f$name))
})

test_that("singlet_contrast sends both filters and reads the tables", {
    seen <- list()
    ans <- list(
        groups = list(list(name = "COVID-19", where = list(field = "disease", any = list("COVID-19")), cells = 220, samples = 2, studies = 2),
                      list(name = "Healthy", where = list(field = "donor_status", any = list("healthy")), cells = 80, samples = 1, studies = 1)),
        design = "mixed",
        within_study = list(studies = 1, rows = list(list(gse_id = "GSE1", a = list(cells = 100, samples = 1), b = list(cells = 80, samples = 1)))),
        between_study = list(rows = list(list(gse_id = "GSE2", a = list(cells = 120, samples = 1), b = list(cells = 0, samples = 0)))),
        curated = list(list(contrast_id = "GSE3/C1", gse_id = "GSE3", label = "dexamethasone vs DMSO",
                            test = list(cells = 50, samples = 1), reference = list(cells = 40, samples = 1),
                            where = list(a = list(field = "contrast_group", any = list("GSE3/C1:test")),
                                         b = list(field = "contrast_group", any = list("GSE3/C1:reference"))))),
        differences = list(list(field = "assay", distance = 0.55, a = list(list(label = "10x 3' v3", share = 0.45)), b = list(list(label = "10x 3' v3", share = 1)))),
        notes = list()
    )
    local_mocked_bindings(.singlet_api_json = function(path, params = list(), what = "") {
        seen[[length(seen) + 1L]] <<- list(path = path, params = params)
        ans
    })
    ct <- singlet_contrast(list(disease = "COVID-19"), list(donor_status = "healthy"), scope = "within", names = c("COVID-19", "Healthy"))
    expect_s3_class(ct, "singlet_contrast")
    expect_equal(seen[[1]]$path, "cells/contrast")
    expect_equal(jsonlite::fromJSON(seen[[1]]$params$a), list(disease = "COVID-19"))
    expect_equal(jsonlite::fromJSON(seen[[1]]$params$b), list(donor_status = "healthy"))
    expect_equal(seen[[1]]$params$scope, "within")
    expect_equal(seen[[1]]$params$names, "COVID-19,Healthy")
    expect_equal(ct$design, "mixed")
    expect_equal(ct$within_studies$gse_id, "GSE1")
    expect_equal(ct$between_studies$gse_id, "GSE2")
    expect_equal(ct$curated$where_b[[1]]$any[[1]], "GSE3/C1:reference")
    expect_equal(ct$differences$field, "assay")
    expect_output(print(ct), "Studies that hold both groups: 1")
    singlet_contrast(list(perturbation_agent = "dexamethasone"))
    expect_null(seen[[2]]$params$b)
    expect_error(singlet_contrast(list(disease = "x"), scope = "near"))
})
