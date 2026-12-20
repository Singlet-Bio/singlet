# Atlas-wide cell search: the singlet.bio cell index (GET /api/cells), the R counterpart of the MCP tools
# search_cells / get_cells_page and of singlet.s1.atlas.gather() in Python.

# GET <api>/<path>?<params> and parse the JSON answer. Cell search needs no key; one set with set_api_key() is sent.
.singlet_api_json <- function(path, params = list(), what = "cell search") {
    params <- Filter(Negate(is.null), params)
    q <- if (length(params)) {
        paste0("?", paste(vapply(names(params), function(k) {
            paste0(k, "=", utils::URLencode(as.character(params[[k]]), reserved = TRUE))
        }, ""), collapse = "&"))
    } else ""
    url <- paste0(sub("/+$", "", .singlet_api_base()), "/", path, q)
    jsonlite::fromJSON(.singlet_http_get(url, auth = FALSE, what = what), simplifyVector = FALSE)
}

.singlet_where_json <- function(where) {
    if (is.null(where)) return(NULL)
    if (is.character(where) && length(where) == 1L) return(where)  # already JSON
    as.character(jsonlite::toJSON(where, auto_unbox = TRUE))
}

.rows_to_df <- function(rows, cols) {
    out <- lapply(cols, function(k) {
        if (length(rows) == 0L) return(character(0))
        v <- lapply(rows, function(r) if (is.null(r[[k]])) NA else r[[k]])
        unlist(v, use.names = FALSE)
    })
    names(out) <- cols
    as.data.frame(out, stringsAsFactors = FALSE)
}

#' Search the atlas for cells by their labels and sample metadata
#'
#' Counts and locates cells across every study in the atlas by cell type (Cell Ontology), chromosomal sex, genetic
#' ancestry (HANCESTRO), UMIs and genes per cell, and by the metadata of their sample (tissue, disease, developmental stage,
#' age, organism, assay, chemistry, QC) and study. Ontology terms match their descendants: \code{"T cell"} also finds CD4 and
#' CD8 T cells. The answer comes from the singlet.bio cell index and costs no download; fetch the cells with
#' \code{\link{singlet_fetch_cells}}.
#'
#' @param where A filter: a named list such as \code{list(cell_type = "T cell", sex = "female", tissue = "lung")} (fields are
#'   combined with AND, vector values with OR, a \code{not} element negates), the tree form
#'   \code{list(and = list(...), or = ..., not = ...)}, or the same as a JSON string. Values are ontology ids, labels or
#'   synonyms. The fields and how much of the atlas each covers are listed by \code{singlet_cell_fields()}.
#' @param question Plain English instead of (or ANDed with) \code{where}, read with the server's built-in vocabulary; the
#'   readings are returned so you can check them.
#' @param include_low_qc Also count samples flagged low QC.
#' @param limit,offset Rows of the study and sample tables.
#' @return A list of class \code{singlet_cell_search}: \code{totals} (cells, samples, studies), data frames \code{studies}
#'   and \code{samples} (most cells first), \code{facets} (a breakdown by every other field), \code{unmapped} (for each sample
#'   field filtered on, the served samples with no value for it, which can never match), \code{caveats} and the raw
#'   \code{answer}.
#' @details Cell types below lineage level are previews: per-study accuracy is 0.84 (compartment), 0.75 (lineage), 0.43 (cell
#'   type) and 0.32 (subtype). Genetic ancestry is called only for donors with enough covered sites, and sample metadata such
#'   as disease is recorded for a minority of samples, so a combined filter can match few cells; \code{unmapped} says how
#'   much of the atlas each filter cannot see.
#' @examples
#' \donttest{
#' if (curl::has_internet()) {
#'   hits <- singlet_search_cells(list(cell_type = "T cell", sex = "female", tissue = "blood"),
#'                                limit = 5)
#'   hits$totals
#'   head(hits$studies)
#' }
#' }
#' @seealso \code{\link{singlet_fetch_cells}}, \code{\link{singlet_cell_fields}}
#' @export
singlet_search_cells <- function(where = NULL, question = NULL, include_low_qc = FALSE, limit = 20L, offset = 0L) {
    if (is.null(where) && is.null(question)) stop("give `where` or `question`", call. = FALSE)
    a <- .singlet_api_json("cells", list(where = .singlet_where_json(where), q = question,
                                         include_low_qc = if (isTRUE(include_low_qc)) "true" else NULL,
                                         limit = as.integer(limit), offset = as.integer(offset)))
    out <- list(
        totals = a$totals,
        studies = .rows_to_df(a$studies, c("gse_id", "cells", "samples")),
        samples = .rows_to_df(a$samples, c("gsm_id", "gse_id", "cells")),
        facets = a$facets,
        unmapped = a$unmapped,
        caveats = unlist(a$caveats),
        basis = a$basis,
        answer = a
    )
    class(out) <- "singlet_cell_search"
    out
}

#' @method print singlet_cell_search
#' @export
print.singlet_cell_search <- function(x, ...) {
    t <- x$totals
    cat(sprintf("singlet cell search: %s cells in %s samples of %s studies\n", format(t$cells, big.mark = ","),
                format(t$samples, big.mark = ","), format(t$studies, big.mark = ",")))
    if (nrow(x$studies)) {
        cat("Most cells:\n")
        print(utils::head(x$studies, 10L), row.names = FALSE)
    }
    if (length(x$unmapped)) cat("Some filters cannot see every sample: see $unmapped.\n")
    invisible(x)
}

#' The fields cell search understands, and their coverage
#'
#' @return A data frame with one row per field: \code{name}, \code{level} (cell, sample or study), \code{kind}, the share of
#'   cells with a value (\code{cells_share}) and a description.
#' @examples
#' \donttest{
#' if (curl::has_internet()) singlet_cell_fields()[, c("name", "level", "cells_share")]
#' }
#' @rdname singlet_search_cells
#' @export
singlet_cell_fields <- function() {
    a <- .singlet_api_json("cells/fields", what = "cell search fields")
    f <- a$fields
    data.frame(
        name = vapply(f, function(x) x$name, ""),
        level = vapply(f, function(x) x$level %||% NA_character_, ""),
        kind = vapply(f, function(x) x$kind %||% NA_character_, ""),
        cells_share = vapply(f, function(x) as.numeric(x$coverage$cells_share %||% NA_real_), 0),
        description = vapply(f, function(x) x$description %||% NA_character_, ""),
        stringsAsFactors = FALSE
    )
}

`%||%` <- function(a, b) if (is.null(a)) b else a

#' Two groups of samples from any two filters, within or between studies
#'
#' The R counterpart of the MCP tool \code{build_contrast} and of \code{singlet.atlas.contrast()} in Python: both groups
#' are filters of the same fields as \code{\link{singlet_search_cells}} (see \code{\link{singlet_cell_fields}}), such as
#' \code{sample_source}, \code{tissue_general}, \code{perturbation_agent}, \code{design_level} or \code{contrast_group}.
#'
#' With \code{b} left out the control is suggested from \code{a}: the reference side of a curated contrast, the reference
#' level of a curated design factor, the vehicle, untreated or non-targeting controls of a perturbation, healthy donors for
#' a disease, or adjacent normal tissue for a tumor.
#'
#' @param a The first group's filter: a named list of field = value(s), a filter tree, or JSON text.
#' @param b The second group's filter, or \code{NULL} for the suggested control.
#' @param scope \code{"any"}, \code{"within"} (only studies that hold both groups) or \code{"between"}.
#' @param names Two names for the groups.
#' @param include_low_qc Count samples below the QC bar too.
#' @param limit Studies listed per table, up to 500.
#' @return A list of class \code{singlet_contrast}: \code{design} (within, between, mixed or empty), \code{groups},
#'   \code{within_studies} and \code{between_studies} (data frames of studies with each group's cells and samples),
#'   \code{curated} (contrasts the studies make, with filters to pass back), \code{differences}, the suggested and
#'   matched controls, and the raw \code{answer}.
#' @examples
#' \donttest{
#' if (curl::has_internet()) {
#'   ct <- singlet_contrast(list(disease = "COVID-19"), list(donor_status = "healthy"))
#'   ct$within_studies
#' }
#' }
#' @seealso \code{\link{singlet_search_cells}}
#' @export
singlet_contrast <- function(a, b = NULL, scope = c("any", "within", "between"), names = NULL,
                             include_low_qc = FALSE, limit = 50L) {
    scope <- match.arg(scope)
    if (is.null(a)) stop("give `a`", call. = FALSE)
    x <- .singlet_api_json("cells/contrast", list(
        a = .singlet_where_json(a), b = .singlet_where_json(b), scope = scope,
        names = if (length(names) == 2L) paste(names, collapse = ",") else NULL,
        include_low_qc = if (isTRUE(include_low_qc)) "true" else NULL, limit = as.integer(limit)
    ), what = "contrast")
    studies <- function(part) {
        rows <- x[[part]]$rows %||% list()
        data.frame(
            gse_id = vapply(rows, function(r) r$gse_id, ""),
            a_cells = vapply(rows, function(r) as.numeric(r$a$cells), 0),
            a_samples = vapply(rows, function(r) as.numeric(r$a$samples), 0),
            b_cells = vapply(rows, function(r) as.numeric(r$b$cells), 0),
            b_samples = vapply(rows, function(r) as.numeric(r$b$samples), 0),
            stringsAsFactors = FALSE
        )
    }
    cur <- x$curated %||% list()
    curated <- data.frame(
        contrast_id = vapply(cur, function(r) r$contrast_id, ""),
        gse_id = vapply(cur, function(r) r$gse_id, ""),
        label = vapply(cur, function(r) r$label, ""),
        test_cells = vapply(cur, function(r) as.numeric(r$test$cells), 0),
        reference_cells = vapply(cur, function(r) as.numeric(r$reference$cells), 0),
        stringsAsFactors = FALSE
    )
    curated$where_a <- lapply(cur, function(r) r$where$a)
    curated$where_b <- lapply(cur, function(r) r$where$b)
    dif <- x$differences %||% list()
    share <- function(parts) paste(vapply(parts, function(p) sprintf("%s %d%%", p$label, round(100 * p$share)), ""), collapse = ", ")
    out <- list(
        design = x$design,
        groups = .rows_to_df(x$groups, c("name", "cells", "samples", "studies")),
        within_studies = studies("within_study"),
        between_studies = studies("between_study"),
        curated = curated,
        differences = data.frame(
            field = vapply(dif, function(d) d$field, ""),
            distance = vapply(dif, function(d) as.numeric(d$distance), 0),
            a = vapply(dif, function(d) share(d$a), ""),
            b = vapply(dif, function(d) share(d$b), ""),
            stringsAsFactors = FALSE
        ),
        suggested_control = x$suggested_control,
        matched_control = x$matched_control,
        notes = unlist(x$notes),
        answer = x
    )
    class(out) <- "singlet_contrast"
    out
}

#' @method print singlet_contrast
#' @export
print.singlet_contrast <- function(x, ...) {
    g <- x$groups
    cat(sprintf("singlet contrast (%s)\n", x$design))
    for (i in seq_len(nrow(g))) cat(sprintf("  %s: %s cells in %s studies\n", g$name[i], format(g$cells[i], big.mark = ","), format(g$studies[i], big.mark = ",")))
    cat(sprintf("Studies that hold both groups: %d\n", nrow(x$within_studies)))
    if (nrow(x$curated)) cat(sprintf("Curated contrasts: %d (see $curated)\n", nrow(x$curated)))
    invisible(x)
}


#' Fetch the cells a search matches
#'
#' Asks the singlet.bio cell index which samples hold cells that match \code{where} (counts per sample, no download), then
#' downloads those samples whole, as \code{\link{load}} does, and keeps the cells that pass the cell-level part of
#' \code{where} (\code{cell_type}, \code{sex}, \code{ancestry}, \code{n_umi}, \code{n_genes}). The server no longer gathers or
#' decodes cells for scripts. Downloads are free; opening a study counts toward a daily limit (100 studies a day per network
#' address, 1,000 with an API key), see \url{https://singlet.bio/docs#downloads}.
#'
#' @inheritParams singlet_search_cells
#' @param max_cells Keep at most this many cells (default 10,000): a random subset of the matching cells of the samples
#'   loaded, drawn after filtering with \code{seed}. Samples are loaded, most matching cells first, until they hold at least
#'   \code{max_cells} cells.
#' @param max_samples Load at most this many samples (default: as many as \code{max_cells} needs).
#' @param seed Seed of the random subset (restored afterwards).
#' @param as \code{"sce"} (default) or \code{"seurat"}.
#' @param cache_dir Cache directory (see \code{\link{load}}).
#' @param ... Passed to \code{\link{singlet_cells}} (for example \code{layers = TRUE} or \code{cell_type_level}).
#' @return A \code{SingleCellExperiment} (or \code{Seurat}) with one column per cell, \code{colData} as in
#'   \code{\link{singlet_cells}}; or \code{NULL} (invisibly) if nothing matches.
#' @details Cells of one organism can be combined; give \code{organism} in \code{where} when the filter could match several.
#'   Fields of the sample (\code{tissue}, \code{disease}, \code{study}, ...) choose the samples; they are not re-checked on
#'   the cells. A cell type matches its descendants through the cell's Cell Ontology path, \code{sex} the chromosomal sex
#'   call, \code{ancestry} the genetic ancestry call, and only called cells are kept.
#' @examples
#' \donttest{
#' if (curl::has_internet() && requireNamespace("SingleCellExperiment", quietly = TRUE)) {
#'   b_cells <- list(cell_type = "B cell", organism = "Homo sapiens", tissue = "blood")
#'   sce <- singlet_fetch_cells(b_cells, max_cells = 50, max_samples = 1)
#' }
#' }
#' @seealso \code{\link{singlet_search_cells}}, \code{\link{singlet_gather}}
#' @export
singlet_fetch_cells <- function(where, max_cells = 10000L, include_low_qc = FALSE, as = c("sce", "seurat"),
                                cache_dir = NULL, max_samples = NULL, seed = 1L, ...) {
    as <- match.arg(as)
    plan <- singlet_cells_slice(where, max_cells = max_cells, include_low_qc = include_low_qc, max_samples = max_samples)
    if (nrow(plan$samples) == 0L) {
        message("singlet_fetch_cells: no cells match")
        return(invisible(NULL))
    }
    keep <- .singlet_cell_matcher(plan$query_where, plan$filters)
    cache <- .singlet_cache_dir(cache_dir)
    extra <- list(...)
    if (is.null(extra$whole_max)) extra$whole_max <- Inf  # whole samples, as load() does
    sces <- list()
    for (s in unique(plan$samples$gse_id)) {
        study <- singlet_study(s, cache_dir = cache_dir)
        for (g in plan$samples$gsm_id[plan$samples$gse_id == s]) {
            r <- do.call(singlet_cells, c(list(study, where = keep, samples = g, cache_dir = cache_dir), extra))
            if (ncol(r) > 0L) sces[[length(sces) + 1L]] <- r
        }
    }
    if (length(sces) == 0L) {
        message("singlet_fetch_cells: no cells match")
        return(invisible(NULL))
    }
    sce <- if (length(sces) == 1L) sces[[1L]] else .combine_sces(sces)
    if (!is.null(max_cells) && ncol(sce) > max_cells) {
        sce <- sce[, .singlet_seeded_subset(ncol(sce), max_cells, seed)]
    }
    if (as == "seurat") return(.sce_to_seurat(sce))
    sce
}

# A sorted random subset of 1..n of size k, drawn with `seed`; the caller's RNG state is put back.
.singlet_seeded_subset <- function(n, k, seed) {
    had <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
    if (had) old <- get(".Random.seed", envir = globalenv())
    on.exit(if (had) assign(".Random.seed", old, envir = globalenv()) else if (exists(".Random.seed", envir = globalenv(), inherits = FALSE)) rm(".Random.seed", envir = globalenv()))
    set.seed(seed)
    sort(sample.int(n, k))
}

#' Which samples hold cells that match a filter
#'
#' The planning step of \code{\link{singlet_fetch_cells}}: counts per sample from the cell index (\code{GET /api/cells}),
#' most matching cells first, no download.
#'
#' @inheritParams singlet_fetch_cells
#' @param page_cells Samples requested per page (at most 500).
#' @return A list: \code{samples}, a data frame \code{gsm_id}, \code{gse_id}, \code{cells} (matching cells per sample, as the
#'   index counts them); \code{total}, the cells the filter matches; \code{complete}, whether every matching sample is
#'   listed; and the normalized filter the cell-level match is built from (\code{query_where}, \code{filters}).
#' @rdname singlet_fetch_cells
#' @export
singlet_cells_slice <- function(where, max_cells = 10000L, include_low_qc = FALSE, page_cells = 500L, max_samples = NULL) {
    w <- .singlet_where_json(where)
    rows <- list()
    n <- 0
    offset <- 0L
    total <- NA_real_
    n_samples <- Inf
    first <- NULL
    repeat {
        p <- .singlet_api_json("cells", list(where = w, include_low_qc = if (isTRUE(include_low_qc)) "true" else NULL,
                                             limit = as.integer(min(page_cells, 500L)), offset = offset),
                               what = "cell search")
        if (is.null(first)) {
            first <- p
            total <- as.numeric(p$totals$cells %||% NA_real_)
            n_samples <- as.numeric(p$totals$samples %||% Inf)
        }
        got <- p$samples %||% list()
        for (r in got) {
            rows[[length(rows) + 1L]] <- r
            n <- n + as.numeric(r$cells)
            if ((!is.null(max_samples) && length(rows) >= max_samples) || n >= max_cells) break
        }
        offset <- offset + length(got)
        if (length(got) == 0L || offset >= n_samples || n >= max_cells || (!is.null(max_samples) && length(rows) >= max_samples)) break
    }
    samples <- .rows_to_df(rows, c("gsm_id", "gse_id", "cells"))
    samples$cells <- as.numeric(samples$cells)
    list(samples = samples, total = total, complete = length(rows) >= n_samples,
         query_where = first$query$where, filters = first$filters)
}

# The cell-level part of a normalized search filter (the answer's `query$where` tree and `filters`) as a function of a cells table:
# cell_type (the cell's Cell Ontology path holds the term or its ancestor, so descendants match), sex (sex_chrom), ancestry
# (ancestry_hancestro), n_umi (exon + intron) and n_genes ranges, and the cell is called. Sample and study fields choose the
# samples on the server and do not constrain cells here (a not/or that mixes them keeps every cell).
.singlet_cell_matcher <- function(qwhere, filters) {
    vals <- list()
    for (f in filters %||% list()) {
        for (v in f$values %||% list()) {
            vals[[paste(f$field, v$value, sep = "\r")]] <- unique(c(unlist(v$ids), unlist(v$labels), v$value, unlist(f$covered)))
        }
    }
    terms <- function(field, any) {
        out <- unlist(lapply(any, function(a) vals[[paste(field, a, sep = "\r")]] %||% a))
        unique(out[!is.na(out)])
    }
    leaf <- function(nd, df) {
        n <- nrow(df)
        f <- nd$field
        if (identical(f, "cell_type")) {
            if (is.null(df$cell_type_path)) return(NULL)
            path <- paste0(">", df$cell_type_path, ">")
            ids <- terms(f, unlist(nd$any))
            m <- rep(FALSE, n)
            for (id in ids) m <- m | grepl(paste0(">", id, ">"), path, fixed = TRUE)
            m
        } else if (identical(f, "sex") || identical(f, "ancestry")) {
            col <- if (f == "sex") df$sex_chrom else df$ancestry_hancestro
            if (is.null(col)) return(NULL)
            tolower(as.character(col)) %in% tolower(terms(f, unlist(nd$any)))
        } else if (identical(f, "n_umi") || identical(f, "n_genes")) {
            x <- if (f == "n_umi") {
                if (is.null(df$n_umi_exon)) return(NULL)
                df$n_umi_exon + if (is.null(df$n_umi_intron)) 0 else df$n_umi_intron
            } else {
                if (is.null(df$n_feat_exon)) return(NULL)
                df$n_feat_exon
            }
            m <- rep(TRUE, n)
            if (!is.null(nd$min)) m <- m & x >= nd$min
            if (!is.null(nd$max)) m <- m & x <= nd$max
            m
        } else {
            NULL
        }
    }
    ev <- function(nd, df) {
        if (!is.null(nd$and)) {
            ms <- Filter(Negate(is.null), lapply(nd$and, ev, df = df))
            return(if (length(ms)) Reduce(`&`, ms) else NULL)
        }
        if (!is.null(nd$or)) {
            ms <- lapply(nd$or, ev, df = df)
            return(if (length(ms) == 0L || any(vapply(ms, is.null, TRUE))) NULL else Reduce(`|`, ms))
        }
        if (!is.null(nd$not)) {
            m <- ev(nd$not, df)
            return(if (is.null(m)) NULL else !m)
        }
        if (!is.null(nd$field)) return(leaf(nd, df))
        NULL
    }
    function(df) {
        m <- if (is.null(qwhere)) NULL else ev(qwhere, df)
        if (is.null(m)) m <- rep(TRUE, nrow(df))
        m[is.na(m)] <- FALSE
        if (!is.null(df$called)) m <- m & (df$called %in% TRUE)
        m
    }
}

#' Load given cells from any number of samples into one object
#'
#' Each sample is downloaded whole (as \code{\link{load}} does, with its cache) and only the given columns are kept.
#'
#' @param cells A list of \code{list(gsm, columns)} (0-based matrix columns, as the MCP
#'   tools \code{get_cells_page} / \code{find_cells} and Python's \code{atlas.gather()} use), or a named list
#'   \code{GSM = columns}.
#' @param gse Optional named character vector GSM -> GSE; looked up when missing.
#' @inheritParams singlet_fetch_cells
#' @return A \code{SingleCellExperiment} (or \code{Seurat}); \code{colData$matrix_column} is the 1-based column.
#' @examples
#' \donttest{
#' if (curl::has_internet() && requireNamespace("SingleCellExperiment", quietly = TRUE)) {
#'   sce <- singlet_gather(list(list(gsm = "GSM4728858", columns = c(115L, 175L, 260L))))
#' }
#' }
#' @rdname singlet_fetch_cells
#' @export
singlet_gather <- function(cells, gse = NULL, as = c("sce", "seurat"), cache_dir = NULL, ...) {
    as <- match.arg(as)
    if (!is.null(names(cells)) && all(nzchar(names(cells))) && !is.list(cells[[1L]])) {
        cells <- lapply(names(cells), function(g) list(gsm = g, columns = cells[[g]]))
    }
    want <- list()
    for (cc in cells) {
        g <- if (is.null(cc$gsm)) cc[[1L]] else cc$gsm
        cols <- as.integer(if (is.null(cc$columns)) cc[[2L]] else cc$columns)
        want[[g]] <- sort(unique(c(want[[g]], cols)))
    }
    if (length(want) == 0L) stop("no cells given", call. = FALSE)
    cache <- .singlet_cache_dir(cache_dir)
    gse_of <- vapply(names(want), function(g) {
        if (!is.null(gse) && !is.na(gse[g])) unname(gse[g]) else .gse_of(g, cache = cache)
    }, "")
    sces <- lapply(unique(gse_of), function(s) {
        .singlet_cells_by_column(s, want[names(want)[gse_of == s]], cache_dir = cache_dir, ...)
    })
    sce <- if (length(sces) == 1L) sces[[1L]] else .combine_sces(sces)
    if (as == "seurat") return(.sce_to_seurat(sce))
    sce
}

# singlet_cells() for given 0-based columns per sample of one study.
.singlet_cells_by_column <- function(gse, cols_by_gsm, cache_dir = NULL, ...) {
    parts <- lapply(names(cols_by_gsm), function(g) {
        cols <- cols_by_gsm[[g]]
        extra <- list(...)
        if (is.null(extra$whole_max)) extra$whole_max <- Inf  # the whole sample, as load() does
        do.call(singlet_cells, c(list(gse, where = function(df) (seq_len(nrow(df)) - 1L) %in% cols, samples = g, cache_dir = cache_dir), extra))
    })
    if (length(parts) == 1L) parts[[1L]] else .combine_sces(parts)
}
