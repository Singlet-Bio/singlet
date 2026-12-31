# SPDX-License-Identifier: MIT
# What a sample holds beside gene expression, each library in an object of its own (docs/format-s1.md section 13; the Python
# side is python/singlet/s1/companions.py): surface proteins, sample tags and CRISPR guides (singlet.tags/1), and T and B cell
# receptors (singlet-vdj/1). Read only when asked for with modalities=, or for a sample that has no gene expression.

.s1_tag_kinds <- c(adt = "antibody", hto = "hashtag", crispr = "guide")
.s1_companion_mods <- c("adt", "hto", "crispr", "receptors")

# The objects of one sample; `alone` marks a sample without gene expression.
.s1_companions <- function(study, gsm) {
    ent <- study$samples[[gsm]]
    alone <- is.null(ent)
    if (alone) ent <- study$without_expression[[gsm]]
    lapply(ent$extra_objects, function(e) {
        e$gsm <- gsm
        e$alone <- alone
        if (is.null(e$library)) e$library <- gsm
        e
    })
}

.s1_is_tags <- function(e) isTRUE(e$kind %in% names(.s1_tag_kinds)) && identical(e$format, "singlet.tags/1")
.s1_is_vdj <- function(e) identical(e$kind, "vdj") && identical(e$format, "singlet-vdj/1")

# Members of one object, as stored.
.s1_companion_bytes <- function(study, e, names, io_threads = 1L) {
    lack <- setdiff(names, names(e$members))
    if (length(lack) > 0L) .s1_stop(sprintf("%s / %s has no %s", e$gsm, e$library, paste(lack, collapse = ", ")))
    num <- function(what) vapply(names, function(n) as.numeric(e$members[[n]][[what]]), numeric(1))
    out <- .s1_reader(study, e, io_threads)(num("off"), num("len"), gap = 4096)
    names(out) <- names
    out
}

.s1_tag_info <- function(study, e) {
    hit <- .s1_mem$tag_info[[e$key]]
    if (is.null(hit)) {
        hit <- .s1_json(.s1_companion_bytes(study, e, "tags.json")[[1L]])
        .s1_mem$tag_info[[e$key]] <- hit
    }
    hit
}

# An antibody library can hold sample tags too, which only its tag list says.
.s1_companion_modalities <- function(study, e) {
    if (.s1_is_tags(e)) {
        kinds <- unlist(e$tag_kinds)
        if (is.null(kinds)) kinds <- vapply(.s1_tag_info(study, e)$tags, function(t) t$kind, character(1))
        return(names(.s1_tag_kinds)[.s1_tag_kinds %in% kinds])
    }
    if (identical(e$kind, "vdj")) "receptors" else e$kind
}

# Every modality of one sample, those in objects of their own included.
.s1_all_modalities <- function(study, gsm) {
    sm <- study$samples[[gsm]]
    have <- if (is.null(sm)) character(0) else .s1_sample_modalities(sm)
    have <- c(have, unlist(lapply(.s1_companions(study, gsm), function(e) .s1_companion_modalities(study, e))))
    intersect(names(.s1_modality_members), have)
}

# The asked-for modalities that no requested sample has inside its own object.
.s1_split_companions <- function(study, gsms, mods) {
    own <- unique(unlist(lapply(gsms, function(g) .s1_sample_modalities(study$samples[[g]]))))
    setdiff(intersect(mods, .s1_companion_mods), own)
}

.s1_strip_barcode <- function(b) sub("-.*$", "", as.character(b))

# Counts (cells x tags) and calls. Each tag is one zstd frame of byte planes, little end first.
.s1_read_tags <- function(study, e, io_threads = 1L) {
    b <- .s1_companion_bytes(study, e, c("tags.json", "tags.cells.bin", "tags.cells.tsv.gz"), io_threads)
    info <- .s1_json(b[[1L]])
    txt <- rawToChar(memDecompress(b[[3L]], type = "gzip"))
    Encoding(txt) <- "UTF-8"
    calls <- utils::read.delim(text = txt, colClasses = "character", quote = "", comment.char = "", na.strings = character(0),
                               check.names = FALSE, encoding = "UTF-8")
    n <- nrow(calls)
    counts <- vapply(info$tags, function(t) {
        at <- t$cells
        if (at$count != n) .s1_stop(sprintf("%s: tag %s counts %d cells, the cell list has %d", e$gsm, t$name, at$count, n))
        v <- as.numeric(pz2_zstd_(b[[2L]][at$offset + seq_len(at$bytes)]))
        dim(v) <- c(n, at$width)
        as.vector(v %*% 256^(seq_len(at$width) - 1))
    }, numeric(n))
    dim(counts) <- c(n, length(info$tags))
    colnames(counts) <- vapply(info$tags, function(t) t$name, character(1))
    list(library = e$library, info = info, calls = calls, counts = counts, barcode = .s1_strip_barcode(calls$barcode),
         kinds = vapply(info$tags, function(t) t$kind, character(1)))
}

.s1_read_parquet <- function(raw) {
    f <- tempfile(fileext = ".parquet")
    on.exit(unlink(f))
    writeBin(raw, f)
    if (requireNamespace("nanoparquet", quietly = TRUE)) {
        as.data.frame(nanoparquet::read_parquet(f))
    } else {
        stop("receptors are stored as Parquet: install.packages(\"nanoparquet\") to read them", call. = FALSE)
    }
}

# vdj_cells.parquet names cells by their 0-based row in the cells table; the contigs give each row's barcode.
.s1_receptor_barcodes <- function(cells, contigs) {
    .s1_strip_barcode(contigs$barcode[match(cells$col, contigs$col)])
}

# The companion data of one sample, with `at(cells)`: which output cell each stored cell is (NA when it is not selected).
.s1_read_companions <- function(study, gsm, mods, io_threads = 1L, barcodes = NULL, rows = NULL) {
    sm <- study$samples[[gsm]]
    out <- list(gsm = gsm, tags = list(), receptors = list())
    for (e in .s1_companions(study, gsm)) {
        if (!any(.s1_companion_modalities(study, e) %in% mods)) next
        if (!is.null(sm) && !is.null(e[["for"]]) && !is.null(sm$sha256) && !identical(e[["for"]], sm$sha256)) {
            .s1_stop(sprintf("%s: the data of %s belong to an earlier version of this sample's cells; try again later or load without them",
                             gsm, e$library))
        }
        if (.s1_is_tags(e)) {
            t <- .s1_read_tags(study, e, io_threads)
            t$at <- if (is.null(barcodes)) NULL else match(t$barcode, barcodes)
            out$tags[[length(out$tags) + 1L]] <- t
        } else if (.s1_is_vdj(e)) {
            want <- c("vdj_cells.parquet", if (is.null(rows)) "vdj_contigs.parquet")
            b <- .s1_companion_bytes(study, e, want, io_threads)
            r <- list(library = e$library, cells = .s1_read_parquet(b[[1L]]))
            if (is.null(rows)) {
                r$barcode <- .s1_receptor_barcodes(r$cells, .s1_read_parquet(b[[2L]]))
            } else {
                r$at <- match(r$cells$col, rows)
            }
            out$receptors[[length(out$receptors) + 1L]] <- r
        }
    }
    out
}

# altExps (tags x cells) and colData columns of `mods` on the output cells `cn`; `offset` is each sample's first cell minus one.
.s1_companion_parts <- function(got, offset, cn, mods) {
    n <- length(cn)
    alt <- list()
    cols <- list()
    for (m in intersect(names(.s1_tag_kinds), mods)) {
        blocks <- list()
        measured <- logical(n)
        for (s in seq_along(got)) {
            seen <- character(0)
            for (t in got[[s]]$tags) {
                k <- which(t$kinds == .s1_tag_kinds[[m]])
                if (length(k) == 0L) next
                nm <- colnames(t$counts)[k]
                dup <- nm %in% seen | duplicated(nm)
                nm[dup] <- sprintf("%s (%s)", nm[dup], t$library)
                nm <- make.unique(nm, sep = " ")
                seen <- c(seen, nm)
                hit <- which(!is.na(t$at))
                measured[offset[[s]] + t$at[hit]] <- TRUE
                x <- t$counts[hit, k, drop = FALSE]
                nz <- which(x != 0, arr.ind = TRUE)
                blocks[[length(blocks) + 1L]] <- list(names = nm, i = nm[nz[, 2L]], j = offset[[s]] + t$at[hit][nz[, 1L]], x = x[nz])
            }
        }
        feats <- unique(unlist(lapply(blocks, `[[`, "names"), use.names = FALSE))
        pull <- function(what) unlist(lapply(blocks, `[[`, what), use.names = FALSE)
        X <- Matrix::sparseMatrix(i = match(pull("i"), feats), j = as.integer(pull("j")), x = as.numeric(pull("x")),
                                  dims = c(length(feats), n), dimnames = list(feats, cn))
        alt[[m]] <- SummarizedExperiment::SummarizedExperiment(assays = list(counts = X))
        cols[[paste0(m, "_measured")]] <- measured
    }
    fill <- function(field) {
        v <- rep("", n)
        for (s in seq_along(got)) for (t in got[[s]]$tags) {
            if (!any(t$kinds == "hashtag") || is.null(t$calls[[field]])) next
            hit <- which(!is.na(t$at))
            v[offset[[s]] + t$at[hit]] <- t$calls[[field]][hit]
        }
        v
    }
    if ("hto" %in% mods) {
        cols$hashtag <- factor(fill("hashtag"))
        cols$hashtag_call <- factor(fill("call"))
        cols$hashtag_label <- factor(fill("record_label"))
        cols$two_hashtags <- factor(fill("two_hashtags"))
    }
    if ("receptors" %in% mods) {
        cols$receptor <- rep("", n)
        cols$receptor_paired <- logical(n)
        cols$clonotype_id <- rep("", n)
        cols$clonotype_size <- integer(n)
        for (s in seq_along(got)) for (r in got[[s]]$receptors) {
            d <- r$cells
            hit <- which(!is.na(r$at))
            to <- offset[[s]] + r$at[hit]
            chr <- function(v) { v <- as.character(v); v[is.na(v)] <- ""; v }
            own <- if (length(got[[s]]$receptors) > 1L) paste0(got[[s]]$gsm, "_", r$library) else got[[s]]$gsm
            id <- chr(d$clonotype_id)
            id[nzchar(id)] <- paste0(own, "_", id[nzchar(id)])
            cols$receptor[to] <- chr(d$receptor)[hit]
            cols$receptor_paired[to] <- (!is.na(d$paired) & as.logical(d$paired))[hit]
            cols$clonotype_id[to] <- id[hit]
            size <- as.integer(d$clonotype_size)
            size[is.na(size)] <- 0L
            cols$clonotype_size[to] <- size[hit]
            for (k in grep("(_cdr3|_v|_c)$", names(d), value = TRUE)) {
                if (is.null(cols[[k]])) cols[[k]] <- rep("", n)
                cols[[k]][to] <- chr(d[[k]])[hit]
            }
        }
        cols$receptor <- factor(cols$receptor)
    }
    list(alt = alt, cols = cols)
}

# Put the companion modalities `mods` of the read samples `ok` (each with sel, ord, and cols) on `sce`.
.s1_attach_companions <- function(sce, study, ok, mods, io_threads = 1L) {
    if (length(mods) == 0L) return(sce)
    n <- vapply(ok, function(r) length(r$cn), integer(1))
    got <- lapply(ok, function(r) {
        .s1_read_companions(study, r$gsm, mods, io_threads, barcodes = .s1_strip_barcode(r$cols$barcode[r$ord]), rows = r$sel[r$ord])
    })
    for (m in mods) {
        lack <- Filter(function(g) !(m %in% .s1_all_modalities(study, g)), vapply(ok, `[[`, "", "gsm"))
        if (length(lack) > 0L) {
            warning(sprintf("%s: %s do not have it; their cells are empty there", m, paste(lack, collapse = ", ")), call. = FALSE)
        }
    }
    .s1_put_parts(sce, .s1_companion_parts(got, cumsum(c(0L, n))[seq_along(n)], colnames(sce), mods))
}

.s1_put_parts <- function(sce, parts) {
    for (k in names(parts$cols)) SummarizedExperiment::colData(sce)[[k]] <- parts$cols[[k]]
    for (k in names(parts$alt)) SingleCellExperiment::altExp(sce, k) <- parts$alt[[k]]
    sce
}

# Samples without gene expression: their cells and what was measured in them, with no genes.
.s1_read_lone <- function(study, gsms, modalities = NULL, io_threads = 1L) {
    have <- intersect(names(.s1_modality_members), unlist(lapply(gsms, function(g) .s1_all_modalities(study, g))))
    mods <- if (is.null(modalities)) intersect(have, .s1_companion_mods) else .s1_normalize_modalities(modalities)
    if (length(mods) == 0L || !all(mods %in% intersect(have, .s1_companion_mods))) {
        .s1_stop(sprintf("%s: %s without gene expression, with %s; %s", study$gse, paste(gsms, collapse = ", "), paste(have, collapse = ", "),
                         "download() and singlet_companion_files() give the files of the others"), "singlet_s1_modality_unavailable")
    }
    got <- lapply(gsms, function(g) .s1_read_companions(study, g, mods, io_threads))
    bcs <- lapply(got, function(s) sort(unique(unlist(lapply(c(s$tags, s$receptors), `[[`, "barcode"))), method = "radix"))
    for (s in seq_along(got)) {
        for (what in c("tags", "receptors")) {
            got[[s]][[what]] <- lapply(got[[s]][[what]], function(t) { t$at <- match(t$barcode, bcs[[s]]); t })
        }
    }
    n <- lengths(bcs)
    cn <- unlist(lapply(seq_along(gsms), function(s) paste0(rep(gsms[[s]], n[[s]]), "_", bcs[[s]])), use.names = FALSE)
    cd <- S4Vectors::DataFrame(gsm_id = rep(gsms, n), row.names = cn)
    sce <- SingleCellExperiment::SingleCellExperiment(assays = list(), colData = cd)
    sce <- .s1_put_parts(sce, .s1_companion_parts(got, cumsum(c(0L, n))[seq_along(n)], cn, mods))
    S4Vectors::metadata(sce)$modalities <- mods
    S4Vectors::metadata(sce)$manifest <- list(gse_id = study$gse, gsm_ids = gsms, n_gsms = length(gsms), format = "singlet-s1", rev = study$rev)
    sce
}

#' Files beside the gene expression ones
#'
#' Surface proteins, sample tags, CRISPR guides, T and B cell receptors and open chromatin are stored in objects of their own.
#' \code{singlet_companion_files} lists them for a study, those of samples without gene expression included, and
#' \code{singlet_companion_table} reads one table of a sample as stored. \code{\link{load}} puts the same data on the cells with
#' \code{modalities = c("counts", "protein", "hashtags", "guides", "receptors")}.
#'
#' @param x A \code{singlet_study} or a GEO Series accession.
#' @param gsm A sample accession (\code{singlet_companion_files}: optional, only that sample's files).
#' @param table \code{"tags"} (the panel), \code{"tag_counts"} (cells x tags), \code{"tag_calls"} (the tag of each cell),
#'   \code{"receptor_cells"} (chains and clonotype of each cell) or \code{"receptor_contigs"} (every assembled contig).
#' @param library The library's accession, when a sample has several of a kind (default: the first).
#' @return \code{singlet_companion_files}: a data frame with \code{gsm_id}, \code{modality}, \code{library}, \code{n_cells},
#'   \code{bytes}, \code{with_expression} and \code{url}. \code{singlet_companion_table}: a data frame, or a matrix for
#'   \code{"tag_counts"}. Receptor tables need the \pkg{nanoparquet} package.
#' @examples
#' \donttest{
#' if (curl::has_internet()) {
#'   st <- singlet_study("GSE301689", cache_dir = file.path(tempdir(), "singlet-example"))
#'   singlet_companion_files(st)
#' }
#' }
#' @seealso \code{\link{load}}, \code{\link{singlet_study_modalities}}
#' @export
singlet_companion_files <- function(x, gsm = NULL) {
    study <- if (inherits(x, "singlet_study")) x else singlet_study(x)
    gsms <- if (is.null(gsm)) c(study$gsm_ids, names(study$without_expression)) else toupper(gsm)
    rows <- unlist(lapply(gsms, function(g) .s1_companions(study, g)), recursive = FALSE)
    pick <- function(f, proto) vapply(rows, f, proto)
    data.frame(
        gsm_id = pick(function(e) e$gsm, ""),
        modality = pick(function(e) if (identical(e$kind, "vdj")) "receptors" else e$kind, ""),
        library = pick(function(e) e$library, ""),
        n_cells = pick(function(e) if (is.null(e$n_cells)) NA_real_ else as.numeric(e$n_cells), 0),
        bytes = pick(function(e) as.numeric(e$bytes), 0),
        with_expression = pick(function(e) !e$alone, NA),
        url = pick(function(e) paste0(study$transport$base, "/", e$key), ""),
        stringsAsFactors = FALSE)
}

#' @rdname singlet_companion_files
#' @export
singlet_companion_table <- function(x, gsm, table = c("tags", "tag_counts", "tag_calls", "receptor_cells", "receptor_contigs"),
                                    library = NULL) {
    table <- match.arg(table)
    study <- if (inherits(x, "singlet_study")) x else singlet_study(x)
    vdj <- startsWith(table, "receptor")
    es <- Filter(function(e) (if (vdj) .s1_is_vdj(e) else .s1_is_tags(e)) && (is.null(library) || identical(e$library, library)),
                 .s1_companions(study, toupper(gsm)))
    if (length(es) == 0L) {
        .s1_stop(sprintf("%s has no %s library", gsm, if (vdj) "receptor" else "tag"), "singlet_s1_modality_unavailable")
    }
    e <- es[[1L]]
    if (table == "receptor_contigs") return(.s1_read_parquet(.s1_companion_bytes(study, e, "vdj_contigs.parquet")[[1L]]))
    if (table == "receptor_cells") {
        b <- .s1_companion_bytes(study, e, c("vdj_cells.parquet", "vdj_contigs.parquet"))
        d <- .s1_read_parquet(b[[1L]])
        return(cbind(barcode = .s1_receptor_barcodes(d, .s1_read_parquet(b[[2L]])), d, stringsAsFactors = FALSE))
    }
    if (table == "tags") {
        tags <- .s1_tag_info(study, e)$tags
        get <- function(k) vapply(tags, function(t) if (is.null(t[[k]])) "" else as.character(t[[k]]), "")
        return(data.frame(name = get("name"), target = get("target"), kind = get("kind"), sequence = get("sequence"), stringsAsFactors = FALSE))
    }
    t <- .s1_read_tags(study, e)
    if (table == "tag_calls") return(t$calls)
    rownames(t$counts) <- t$calls$barcode
    t$counts
}
