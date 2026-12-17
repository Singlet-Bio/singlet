# Write and read a count matrix as a .s1 sample object of your own (docs/format-s1.md).
#
# write_s1() stores one integer count matrix with its gene ids and cell barcodes as a sample object holding a single pz2
# member ("counts"), coded by the same C++ encoder as the Python package: singlet.write_s1() in Python writes the same bytes
# for the same matrix. read_s1() reads it back exactly; load("x.s1") routes such a file to read_s1().

.s1_counts_of <- function(x, assay) {
    if (inherits(x, "singlet_data")) {
        m <- x$assays[[assay]]
        if (is.null(m)) stop(sprintf("write_s1: the object has no assay '%s' (assays: %s)", assay, paste(names(x$assays), collapse = ", ")),
                             call. = FALSE)
        return(m)
    }
    if (methods::is(x, "SummarizedExperiment")) {
        stop("write_s1: pass the count matrix (for example assay(x, \"counts\")), or use BiocSinglet::writeS1() for a ",
             "SingleCellExperiment", call. = FALSE)
    }
    if (methods::is(x, "Seurat")) {
        if (requireNamespace("SeuratObject", quietly = TRUE) && "LayerData" %in% getNamespaceExports("SeuratObject")) {
            m <- SeuratObject::LayerData(x, layer = assay)
        } else {
            m <- SeuratObject::GetAssayData(x, slot = assay)
        }
        return(m)
    }
    x
}

#' Write a count matrix as a .s1 sample object
#'
#' Stores one integer count matrix, its gene ids (row names) and cell barcodes (column names) as a \code{.s1} sample
#' object with a single matrix member. The bytes are identical to what \code{singlet.write_s1()} writes in Python for the
#' same matrix. Read it back with \code{\link{read_s1}} or \code{load("x.s1")}; stream minibatches from it in Python with
#' \code{singlet.torch.S1Cells}.
#'
#' @param x A \code{dgCMatrix} or base matrix (genes x cells, with dimnames), a \code{\link{singlet_data}} object (assay
#'   \code{assay}), or a \code{Seurat} object (layer \code{assay} of the default assay). For a \code{SingleCellExperiment},
#'   \code{BiocSinglet::writeS1()} does the same.
#'   Values must be non-negative integers below 2^32.
#' @param path File to write. It is written under a temporary name and renamed.
#' @param sample_id ASCII id stored in the object header, at most 16 bytes.
#' @param assay Assay (\code{singlet_data}) or layer (Seurat) holding the counts.
#' @param member Name of the matrix member.
#' @param gene_pack \code{NULL} to store gene ids inline, or the id of a vocabulary pack (at least 16 hex characters)
#'   that holds them, stored as a reference instead. The row names must be the pack's gene table in order (a gene-level
#'   matrix) or its rows in order (an exon-level matrix); anything else is an error. The pack is read from the cache, or
#'   downloaded from data.singlet.bio and checked against its sha256.
#' @param threads Encoder threads (the output does not depend on it).
#' @return \code{path}, invisibly.
#' @examples
#' m <- Matrix::rsparsematrix(100, 20, 0.1, rand.x = function(n) sample(1:5, n, TRUE))
#' dimnames(m) <- list(paste0("g", 1:100), paste0("c", 1:20))
#' f <- tempfile(fileext = ".s1")
#' write_s1(m, f)
#' identical(as.matrix(read_s1(f)), as.matrix(m))
#' @export
write_s1 <- function(x, path, sample_id = "sample", assay = "counts", member = "counts", gene_pack = NULL, threads = 4L) {
    m <- .s1_counts_of(x, assay)
    if (is.null(rownames(m)) || is.null(colnames(m))) {
        stop("write_s1: the matrix needs row names (gene ids) and column names (cell barcodes)")
    }
    m <- methods::as(methods::as(methods::as(m, "CsparseMatrix"), "generalMatrix"), "dMatrix")
    m <- Matrix::drop0(m)
    if (length(m@x) && (any(m@x < 0) || any(m@x != floor(m@x)))) {
        stop("write_s1: values must be non-negative integers (counts, not normalised data)")
    }
    rows <- if (is.null(gene_pack)) list(pack = "", member = "", sha256 = "") else .s1_pack_rows(gene_pack, rownames(m))
    raw <- tryCatch(
        s1_write_(m@p, m@i, m@x, nrow(m), ncol(m), as.character(rownames(m)), as.character(colnames(m)),
                  as.character(sample_id), as.character(member), rows$pack, rows$member, rows$sha256, as.integer(threads)),
        error = function(e) stop("write_s1: ", conditionMessage(e), call. = FALSE))
    path <- path.expand(path)
    tmp <- paste0(path, ".part")
    writeBin(raw, tmp)
    if (!file.rename(tmp, path)) {
        unlink(tmp)
        stop("write_s1: could not write ", path)
    }
    invisible(path)
}

# names.rows of a gene_pack reference, as pack_rows() in python/singlet/s1/write.py: list(pack = full 32-hex id, member =
# "genes" or the pack's member, sha256 = the sha256 s1_write_ checks the NUL-terminated row names against, "" when the ids were
# compared here). A reference replaces the ids, so ids the pack does not hold are refused rather than lost.
.s1_pack_rows <- function(gene_pack, genes) {
    id <- tolower(as.character(gene_pack))
    if (length(id) != 1L || !grepl("^[0-9a-f]{16,32}$", id)) {
        stop("write_s1: gene_pack must be a vocabulary pack id (16 to 32 hex characters)", call. = FALSE)
    }
    src <- list(transport = .s1_transport(), root = .s1_root())
    raw <- tryCatch(.s1_pack(src, id), error = function(e) {
        stop(sprintf("write_s1: gene_pack %s: the vocabulary pack is not cached and could not be downloaded (%s); store the gene ids inline with gene_pack = NULL",
                     id, conditionMessage(e)), call. = FALSE)
    })
    full <- substr(pz2_sha256_(raw), 1L, 32L)
    info <- pz2_pack_info_(raw)
    if (!info$kind %in% c(1L, 3L)) stop(sprintf("write_s1: gene_pack %s is not a vocabulary pack", full), call. = FALSE)
    hdr <- .s1_json(info$header)
    v <- .s1_vocab(src, full)
    genes <- as.character(genes)
    if (identical(genes, as.character(v$gene_id))) return(list(pack = full, member = "genes", sha256 = ""))
    if (length(genes) == hdr$n && !is.null(hdr$sha256_names)) {
        return(list(pack = full, member = hdr$member, sha256 = hdr$sha256_names))  # s1_write_ checks the ids
    }
    msg <- sprintf("write_s1: gene_pack %s holds %d genes and %d %s rows; the %d gene ids given are neither, in that order",
                   full, length(v$gene_id), as.integer(hdr$n), hdr$member, length(genes))
    if (length(genes) == hdr$n) {  # an intron pack lists no sha256 of its rows, and R does not expand intron names
        msg <- sprintf("write_s1: gene_pack %s is an %s pack; R writes references to its gene table or to an exon pack's rows only",
                       full, hdr$member)
    } else if (length(genes) == length(v$gene_id)) {
        k <- which(genes != v$gene_id)[[1L]]
        msg <- sprintf("%s (gene id %d is '%s', the pack's is '%s')", msg, k, genes[[k]], v$gene_id[[k]])
    }
    stop(msg, ". Store them inline with gene_pack = NULL", call. = FALSE)
}

.s1_read_head <- function(path) {
    con <- file(path, "rb")
    on.exit(close(con))
    head <- readBin(con, "raw", n = 65536L)
    if (length(head) >= 32L) {
        table_end <- 64 + sum(as.numeric(head[25:32]) * 256^(0:7))
        if (table_end > length(head) && table_end <= file.size(path)) {
            head <- c(head, readBin(con, "raw", n = table_end - length(head)))
        }
    }
    head
}

#' The matrix member of a .s1 object that is not an atlas sample (none of the atlas members): "counts" if it has one, else
#' its only pz2 matrix member. NULL for an atlas sample, a file that is not a sample object, or several matrices and no
#' "counts". As user_member() in python/singlet/s1/write.py.
#' @keywords internal
#' @noRd
.s1_user_member <- function(path) {
    info <- tryCatch(s1_members_(.s1_read_head(path)), error = function(e) NULL)
    if (is.null(info) || any(c("exon_counts.1pz", "intron_counts.1pz", "cells") %in% info$name)) return(NULL)
    k <- match("counts", info$name)
    if (!is.na(k) && info$kind[[k]] == 1L) return("counts")
    mats <- info$name[info$kind == 1L]
    if (length(mats) == 1L) mats else NULL
}

#' Is a file a one-matrix .s1 object, such as one written by write_s1?
#' @keywords internal
#' @noRd
.s1_is_user_object <- function(path) !is.null(.s1_user_member(path))

# The header and member table of a .s1 object at an http(s) URL (two range requests), and the object's size.
.s1_read_head_url <- function(tr, key) {
    r <- .s1_get(tr, key, c(0, 63))
    if (is.na(r$total)) stop(sprintf("read_s1: %s/%s did not report the object size", tr$base, key))
    head <- r$body
    table_end <- 64 + sum(as.numeric(head[25:32]) * 256^(0:7))
    if (table_end > 64) head <- c(head, .s1_get(tr, key, c(64, table_end - 1), expect_total = r$total)$body)
    list(head = head, total = r$total)
}

#' Read a .s1 object written by write_s1
#'
#' @param path A \code{.s1} file written by \code{\link{write_s1}} (or by \code{singlet.write_s1()} in Python), or the
#'   \code{http(s)} URL of one on a server that answers byte ranges.
#' @param as \code{"matrix"} (a \code{dgCMatrix}, genes x cells), \code{"data"} (a \code{\link{singlet_data}} object) or
#'   \code{"seurat"}.
#' @param member Name of the matrix member.
#' @param genes Gene ids, for an object written with \code{gene_pack} (the pack is not read here).
#' @param threads Decoder threads.
#' @param io_threads For a URL, range requests in flight at once: \code{"auto"} (8 for a URL, 1 for a local file) or a whole
#'   number; 1 sends them one at a time. A large member is fetched in pieces of at least 8 MiB.
#' @return The counts as \code{as} asks, with gene ids as row names and barcodes as column names.
#' @export
read_s1 <- function(path, as = c("matrix", "data", "seurat"), member = "counts", genes = NULL, threads = 4L, io_threads = "auto") {
    as <- .sd_check_as(as[[1L]], c("matrix", "data", "seurat"), "read_s1()")
    remote <- grepl("^https?://", path)
    if (remote) {
        tr <- list(kind = "http", base = sub("/[^/]*$", "", path))
        key <- sub("^.*/", "", path)
        io_threads <- .s1_io_threads(io_threads, tr)
        h <- .s1_read_head_url(tr, key)
        info <- s1_members_(h$head)
    } else {
        .s1_io_threads(io_threads)  # checked; a local file is read in one piece
        path <- path.expand(path)
        info <- s1_members_(.s1_read_head(path))
    }
    k <- match(member, info$name)
    if (is.na(k)) stop(sprintf("read_s1: %s has no member '%s' (members: %s)", path, member, paste(info$name, collapse = ", ")))
    if (info$kind[[k]] != 1L) stop(sprintf("read_s1: member '%s' is not a matrix", member))
    if (remote) {
        req <- list(key = key, range = c(info$off[[k]], info$off[[k]] + info$len[[k]] - 1), expect_total = h$total)
        body <- .s1_get_many(tr, list(req), io_threads)[[1L]]$body
    } else {
        con <- file(path, "rb")
        on.exit(close(con))
        seek(con, info$off[[k]])
        body <- readBin(con, "raw", n = info$len[[k]])
    }
    h <- pz2_header_(body)
    d <- pz2_decode_(body, numeric(), list(), 0, h$n, "canonical", NULL, NULL, 0L, as.integer(threads), "auto")
    rn <- pz2_names_(body, TRUE)
    cn <- pz2_names_(body, FALSE)
    rows <- if (length(rn$names)) rn$names else genes
    if (is.null(rows)) stop(sprintf("read_s1: the gene ids are in vocabulary pack %s; pass genes =", rn$pack_id))
    if (length(rows) != h$m) stop(sprintf("read_s1: %d gene ids for %d genes", length(rows), h$m))
    m <- methods::new("dgCMatrix", i = d$i, p = d$p, x = d$x, Dim = c(as.integer(h$m), as.integer(h$n)),
                      Dimnames = list(as.character(rows), as.character(cn$names)))
    if (as == "matrix") return(m)
    d <- .sd_new(list(counts = m), data.frame(gene_id = rownames(m), row.names = rownames(m), stringsAsFactors = FALSE),
                 metadata = list(s1 = list(sample_id = info$sample_id, member = member)))
    if (as == "data") return(d)
    .sd_to_seurat(d, "read_s1(as = \"seurat\")")
}
