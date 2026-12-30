# SPDX-License-Identifier: MIT
#
# read_cells(): the cells downloaded from singlet.bio's search page (or from
# the export_cells link) into one SingleCellExperiment or Seurat object.
#
# A download is a zip, or the folder it unzips to, holding matrix.mtx.gz
# (genes x cells), features.tsv.gz, barcodes.tsv.gz, obs.tsv.gz and
# manifest.json. A large download comes as several parts, and each layer
# (counts, spliced, unspliced) as its own file. read_cells() stacks the parts
# of a layer, joins the layers on their shared cells, and keeps every gene of
# the layer, all-zero genes included.


#' Read cells downloaded from singlet.bio into one object
#'
#' @param path A downloaded zip, the folder it unzipped to, a folder holding
#'   several downloads (parts and layers), or a character vector of any of
#'   these.
#' @param as `"sce"` (default) for a SingleCellExperiment, or `"seurat"` for a
#'   Seurat object (counts in the RNA assay, other layers as their own assays).
#' @return A SingleCellExperiment (genes x cells) whose `counts` assay holds
#'   the counts layer (or the first layer downloaded), other layers as further
#'   assays, each cell's labels in `colData`, a `group` column when the
#'   download was split into groups, and the manifests in `metadata()`.
#' @examples
#' \dontrun{
#' sce <- singlet::read_cells("singlet_cells_1a2b3c.zip")
#' obj <- singlet::read_cells("downloads/", as = "seurat")
#' }
#' @export
read_cells <- function(path, as = c("sce", "seurat")) {
    as <- match.arg(as)
    .require_sce("read_cells()")
    dirs <- .rc_find(path)
    if (!length(dirs)) {
        stop("no singlet.bio cell download found in ", paste(path, collapse = ", "))
    }
    parts <- lapply(dirs, .rc_read_one)

    mods <- vapply(parts, `[[`, "", "modality")
    order <- unique(c(intersect(c("counts", "spliced", "unspliced"), mods), mods))
    layers <- lapply(order, function(m) .rc_stack(parts[mods == m]))
    names(layers) <- order

    # Join the layers on the cells they share, in the first layer's order.
    cells <- colnames(layers[[1]]$x)
    for (l in layers[-1]) cells <- intersect(cells, colnames(l$x))
    if (!length(cells)) {
        stop("the layers ", paste(order, collapse = ", "), " share no cells: they come from different searches. ",
             "Read each with read_cells() on its own; same-layer downloads carry the same genes in the same order, so they combine with cbind().")
    }
    left <- vapply(layers, function(l) ncol(l$x) - length(cells), 0)
    if (any(left > 0)) {
        warning("kept the ", length(cells), " cells every layer has; left out ",
                paste(left[left > 0], "only in", names(left)[left > 0], collapse = ", "), call. = FALSE)
    }
    genes <- layers[[1]]$features
    for (l in layers[-1]) genes <- .rc_union_features(genes, l$features)

    assays <- lapply(layers, function(l) .rc_reindex(l$x, l$features$id, genes$id)[, cells, drop = FALSE])
    names(assays)[1] <- if (order[1] == "counts") "counts" else order[1]
    if (!"counts" %in% names(assays)) names(assays)[1] <- "counts"

    obs <- layers[[1]]$obs
    obs <- obs[match(cells, obs$cell), , drop = FALSE]
    rownames(obs) <- cells
    obs$group <- .rc_groups(parts, obs)
    if (all(is.na(obs$group))) obs$group <- NULL

    rd <- S4Vectors::DataFrame(gene_id = genes$id, gene_symbol = genes$symbol,
                               feature_type = genes$type, row.names = genes$id)
    sce <- SingleCellExperiment::SingleCellExperiment(
        assays = assays, rowData = rd,
        colData = S4Vectors::DataFrame(obs, check.names = FALSE))
    S4Vectors::metadata(sce)$singlet_download <- lapply(parts, `[[`, "manifest")

    if (as == "sce") return(sce)
    .require_seurat("read_cells(as = \"seurat\")")
    obj <- .sce_to_seurat(sce)
    for (a in setdiff(names(assays), "counts")) {
        obj[[a]] <- Seurat::CreateAssayObject(counts = assays[[a]])
    }
    obj@misc$singlet_download <- S4Vectors::metadata(sce)$singlet_download
    obj
}


# The download folders under `path`: each holds a manifest.json.
.rc_find <- function(path) {
    out <- character()
    for (p in path) {
        p <- path.expand(p)
        if (!file.exists(p)) stop("not found: ", p)
        if (!dir.exists(p)) {
            if (!grepl("\\.zip$", p, ignore.case = TRUE)) stop("not a singlet.bio cell download: ", p)
            d <- tempfile("singlet_cells_")
            utils::unzip(p, exdir = d)
            out <- c(out, .rc_find(d))
            next
        }
        here <- list.files(p, pattern = "^manifest\\.json$", recursive = TRUE, full.names = TRUE)
        out <- c(out, dirname(here))
        zips <- list.files(p, pattern = "\\.zip$", ignore.case = TRUE, full.names = TRUE)
        if (length(zips)) out <- c(out, .rc_find(zips))
    }
    unique(sort(out))
}

.rc_tsv <- function(f, header) {
    utils::read.delim(f, header = header, sep = "\t", quote = "", comment.char = "",
                      check.names = FALSE, stringsAsFactors = FALSE, na.strings = c("", "NA"))
}

.rc_read_one <- function(d) {
    man <- jsonlite::fromJSON(file.path(d, "manifest.json"), simplifyVector = FALSE)
    x <- methods::as(Matrix::readMM(file.path(d, "matrix.mtx.gz")), "CsparseMatrix")
    f <- .rc_tsv(file.path(d, "features.tsv.gz"), header = FALSE)
    feats <- data.frame(id = f[[1]],
                        symbol = if (ncol(f) >= 2) f[[2]] else f[[1]],
                        type = if (ncol(f) >= 3) f[[3]] else "Gene Expression",
                        stringsAsFactors = FALSE)
    bc <- readLines(file.path(d, "barcodes.tsv.gz"))
    dimnames(x) <- list(feats$id, bc)
    obs_f <- file.path(d, "obs.tsv.gz")
    obs <- if (file.exists(obs_f)) .rc_tsv(obs_f, header = TRUE) else data.frame(cell = bc)
    if (!"cell" %in% names(obs)) obs$cell <- bc
    list(x = x, features = feats, obs = obs, manifest = man,
         modality = if (is.null(man$modality)) "counts" else man$modality)
}

.rc_union_features <- function(a, b) {
    rbind(a, b[!b$id %in% a$id, , drop = FALSE])
}

# Rows of x (named by `from`) placed on gene list `to`; missing genes are zero.
.rc_reindex <- function(x, from, to) {
    if (identical(from, to)) return(x)
    i <- match(from, to)
    xt <- Matrix::summary(x)
    Matrix::sparseMatrix(i = i[xt$i], j = xt$j, x = xt$x,
                         dims = c(length(to), ncol(x)),
                         dimnames = list(to, colnames(x)))
}

# The parts of one layer, side by side, on the union of their genes.
.rc_stack <- function(ps) {
    feats <- ps[[1]]$features
    for (p in ps[-1]) feats <- .rc_union_features(feats, p$features)
    xs <- lapply(ps, function(p) .rc_reindex(p$x, p$features$id, feats$id))
    x <- do.call(cbind, xs)
    keep <- !duplicated(colnames(x))
    obs <- do.call(rbind, lapply(ps, function(p) {
        o <- p$obs
        for (n in setdiff(unique(unlist(lapply(ps, function(q) names(q$obs)))), names(o))) o[[n]] <- NA
        o
    }))
    list(x = x[, keep, drop = FALSE], features = feats, obs = obs[!duplicated(obs$cell), , drop = FALSE])
}

# Each cell's group, from the manifests' provenance.groups.
.rc_groups <- function(parts, obs) {
    g <- rep(NA_character_, nrow(obs))
    for (p in parts) {
        gs <- p$manifest$provenance$groups
        if (is.null(gs)) next
        for (grp in gs) {
            for (gsm in names(grp$cells)) {
                cols <- unlist(grp$cells[[gsm]])
                hit <- obs$gsm == gsm & obs$column %in% cols
                g[hit %in% TRUE] <- grp$name
            }
        }
    }
    g
}
