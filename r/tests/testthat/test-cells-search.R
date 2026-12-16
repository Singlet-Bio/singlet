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
        slice1 = list(cells = list(list("GSM1", list(0L, 2L)), list("GSM2", list(5L))),
                      objects = list(list(gsm_id = "GSM1", gse_id = "GSE10"), list(gsm_id = "GSM2", gse_id = "GSE20")),
                      progress = list(cells_total = 4), next_cursor = "c2"),
        slice2 = list(cells = list(list("GSM3", list(1L))), objects = list(list(gsm_id = "GSM3", gse_id = "GSE10")),
                      progress = list(cells_total = 4), next_cursor = NULL)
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

test_that("the slice is paged until the cursor runs out or max_cells is reached", {
    calls <- 0L
    local_mocked_bindings(.singlet_api_json = function(path, params = list(), what = "") {
        calls <<- calls + 1L
        if (is.null(params$cursor)) answers()$slice1 else answers()$slice2
    })
    s <- singlet_cells_slice(list(cell_type = "T cell"))
    expect_equal(calls, 2L)
    expect_true(s$complete)
    expect_equal(s$total, 4)
    expect_equal(vapply(s$cells, function(x) x$gsm, ""), c("GSM1", "GSM2", "GSM3"))
    expect_equal(s$cells[[1]]$columns, c(0L, 2L))
    expect_equal(unname(s$gse[c("GSM1", "GSM2", "GSM3")]), c("GSE10", "GSE20", "GSE10"))

    calls <- 0L
    s <- singlet_cells_slice(list(cell_type = "T cell"), max_cells = 2L)
    expect_equal(calls, 1L)
    expect_false(s$complete)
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
