# SPDX-License-Identifier: MIT
# Visium samples: the spot table of a .s1 sample (spatial_positions.tsv), the authors' Space Ranger files linked from the
# manifest (sample$spatial) or from the study index s1/sp/<GSE>.json, and their assembly into a SpatialExperiment or the
# image slot of a Seurat object. Layout of the link: docs/format-s1.md section 14.2.

.s1_sp_pos_member <- "spatial_positions.tsv"

# TRUE when the sample object holds a spot table.
.s1_sp_has_positions <- function(sm) {
    m <- sm$members[[.s1_sp_pos_member]]
    !is.null(m) && as.integer(m$kind) %in% c(3L, 5L) && m$len > 0
}

# Barcode key shared by our spots and the authors' file: "prefix_" and the "-1" style suffix removed.
.s1_sp_key <- function(x) sub("-[0-9]+$", "", sub("^.*_", "", as.character(x)))

.s1_sp_na_chr <- c("", "NA", "nan", "NaN")

# The spot table of one sample: a data.frame with one row per cells-table column (cells-table order).
.s1_sp_read_positions <- function(study, sm, io_threads = 1L) {
    m <- sm$members[[.s1_sp_pos_member]]
    bl <- .s1_fetch(study, list(list(sm = sm, off = as.numeric(m$off), len = as.numeric(m$len), gap = 0)), io_threads)[[1L]][[1L]]
    if (as.integer(m$kind) == 3L) bl <- pz2_zstd_(bl)
    utils::read.delim(text = rawToChar(bl), sep = "\t", header = TRUE, stringsAsFactors = FALSE, na.strings = .s1_sp_na_chr,
                      check.names = FALSE, quote = "")
}

# ---------------------------------------------------------------------------
# The link: sample$spatial from the manifest, else the study index s1/sp/<GSE>.json (404 = none)
# ---------------------------------------------------------------------------
.s1_sp_index <- function(study) {
    key <- sprintf("s1/sp/%s.json", study$gse)
    path <- file.path(study$root, "sp", paste0(study$gse, ".json"))
    memo <- paste(study$transport$base, study$gse, sep = "|")
    if (!is.null(.s1_mem$sp_index[[memo]])) return(.s1_mem$sp_index[[memo]]$doc)
    doc <- NULL
    r <- tryCatch(.s1_get(study$transport, key), singlet_s1_not_found = function(e) NULL,
                  error = function(e) e)
    if (inherits(r, "error")) {
        if (file.exists(path)) {
            warning(sprintf("could not fetch %s (%s); using the cached spatial index", key, conditionMessage(r)), call. = FALSE)
            doc <- .s1_json(paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n"))
        } else {
            warning(sprintf("could not fetch %s (%s); no author images", key, conditionMessage(r)), call. = FALSE)
        }
    } else if (!is.null(r)) {
        doc <- .s1_json(r$body)
        if (study$transport$kind == "http") {
            dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
            writeBin(r$body, path)
        }
    }
    if (is.null(.s1_mem$sp_index)) .s1_mem$sp_index <- list()
    .s1_mem$sp_index[[memo]] <- list(doc = doc)
    doc
}

.s1_sp_link <- function(study, gsm) {
    sm <- study$samples[[gsm]]
    if (!is.null(sm$spatial)) return(sm$spatial)
    idx <- .s1_sp_index(study)
    if (is.null(idx)) return(NULL)
    idx$samples[[gsm]]
}

# A linked file (immutable, content-addressed) as a path in the cache; fetched once and verified by sha256.
.s1_sp_file <- function(study, ent) {
    if (is.null(ent) || is.null(ent$key)) return(NULL)
    path <- file.path(study$root, ent$key)
    ok <- function(p) file.exists(p) && (is.null(ent$sha256) || identical(pz2_sha256_(readBin(p, "raw", file.size(p))), tolower(ent$sha256)))
    if (ok(path)) return(path)
    r <- .s1_get(study$transport, ent$key)
    if (!is.null(ent$sha256) && !identical(pz2_sha256_(r$body), tolower(ent$sha256))) {
        .s1_stop(sprintf("%s: sha256 of the downloaded spatial file does not match the link", ent$key), "singlet_s1_integrity")
    }
    dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
    tmp <- paste0(path, ".", Sys.getpid(), ".part")
    writeBin(r$body, tmp)
    file.rename(tmp, path)
    path
}

# The authors' positions file (Space Ranger 1 without a header, 2 with one): data.frame with the SR2 column names.
.s1_sp_read_author_positions <- function(path) {
    cn <- c("barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres")
    first <- readLines(path, n = 1L, warn = FALSE)
    hdr <- grepl("^barcode", first)
    d <- utils::read.csv(path, header = hdr, stringsAsFactors = FALSE, na.strings = .s1_sp_na_chr, colClasses = NA)
    if (ncol(d) < 6L) .s1_stop(sprintf("%s: expected 6 columns, found %d", basename(path), ncol(d)))
    d <- d[, 1:6]
    names(d) <- cn
    d
}

# ---------------------------------------------------------------------------
# One sample
# ---------------------------------------------------------------------------
# `cells_barcodes`: barcodes of the cells (columns) in the order of the result; `tsv` the sample's spot table and `tsv_rows` the
# rows (1-based, into tsv) those cells come from. Returns a list: table (data.frame, one row per cell), meta (for metadata()),
# images (named list of file paths), scale (named numeric) or NULL parts.
.s1_sp_sample <- function(study, gsm, tsv, tsv_rows, cells_barcodes, images = "lowres") {
    n <- length(cells_barcodes)
    g <- function(nm) if (!is.null(tsv) && nm %in% names(tsv)) tsv[[nm]][tsv_rows] else rep(NA, n)
    ours <- as.logical(g("in_tissue"))
    if (is.character(g("in_tissue"))) ours <- tolower(g("in_tissue")) %in% c("1", "true", "t", "yes")
    tab <- data.frame(array_row = as.integer(g("array_row")), array_col = as.integer(g("array_col")),
                      in_tissue = ours, in_tissue_source = rep(if (is.null(tsv)) NA_character_ else "singlet", n),
                      pxl_col_in_fullres = rep(NA_real_, n), pxl_row_in_fullres = rep(NA_real_, n),
                      library_id = rep(gsm, n), stringsAsFactors = FALSE)
    link <- if (is.null(tsv)) NULL else tryCatch(.s1_sp_link(study, gsm), error = function(e) {
        warning(sprintf("%s: spatial link not read (%s)", gsm, conditionMessage(e)), call. = FALSE)
        NULL
    })
    meta <- list(library_id = gsm, positions = "grid", in_tissue_source = "singlet", source_urls = list(), note = NULL,
                 scalefactors = NULL)
    out <- list(table = tab, meta = meta, images = list(), scale = c(), barcodes = as.character(cells_barcodes))
    if (is.null(link)) {
        out$table <- .s1_sp_finish(tab, "grid")
        return(out)
    }
    meta$note <- link$note
    meta$source_urls <- lapply(link$files, function(f) f$source_url)
    meta$positions <- if (is.null(link$positions)) "grid" else link$positions
    meta$in_tissue_source <- if (is.null(link$in_tissue_source)) "singlet" else link$in_tissue_source
    sf <- link$scalefactors
    if (is.null(sf) && !is.null(link$files$scalefactors_json)) {
        p <- tryCatch(.s1_sp_file(study, link$files$scalefactors_json), error = function(e) NULL)
        if (!is.null(p)) sf <- jsonlite::fromJSON(p)
    }
    meta$scalefactors <- sf
    out$meta <- meta
    if (identical(meta$positions, "authors") && !is.null(link$files$tissue_positions)) {
        p <- .s1_sp_file(study, link$files$tissue_positions)
        a <- .s1_sp_read_author_positions(p)
        hit <- match(.s1_sp_key(cells_barcodes), .s1_sp_key(a$barcode))
        tab$pxl_col_in_fullres <- as.numeric(a$pxl_col_in_fullres[hit])
        tab$pxl_row_in_fullres <- as.numeric(a$pxl_row_in_fullres[hit])
        ai <- as.integer(a$in_tissue[hit])
        use <- !is.na(ai)
        tab$in_tissue[use] <- ai[use] == 1L
        tab$in_tissue_source <- ifelse(use, "authors", "singlet")
        if (identical(meta$in_tissue_source, "singlet")) tab$in_tissue_source[] <- "singlet"
        out$n_matched <- sum(use)
    } else {
        out$meta$positions <- "grid"
    }
    out$table <- tab
    out$table <- .s1_sp_finish(out$table, out$meta$positions)
    # images only where they can be placed: author positions and scale factors
    if (identical(out$meta$positions, "authors") && !is.null(sf)) {
        for (im in images) {
            ent <- link$files[[paste0("tissue_", im, "_image")]]
            sc <- sf[[paste0("tissue_", im, "_scalef")]]
            if (is.null(ent) || is.null(sc)) next
            out$images[[im]] <- .s1_sp_file(study, ent)
            out$scale[[im]] <- as.numeric(sc)
        }
    }
    out
}

# x, y of spatialCoords: fullres pixels from the authors, else the array grid (NA where a sample has no spot table).
.s1_sp_finish <- function(tab, positions) {
    if (identical(positions, "authors")) {
        tab$.sp_x <- tab$pxl_col_in_fullres
        tab$.sp_y <- tab$pxl_row_in_fullres
    } else {
        tab$.sp_x <- as.numeric(tab$array_col)
        tab$.sp_y <- as.numeric(tab$array_row)
    }
    tab
}

# Spatial columns for every sample of `ok` (list of reads with sel, ord, cols); fetches the spot tables.
.s1_sp_collect <- function(study, ok, images, io_threads = 1L) {
    lapply(ok, function(r) {
        sm <- study$samples[[r$gsm]]
        tsv <- NULL
        if (.s1_sp_has_positions(sm)) {
            tsv <- tryCatch(.s1_sp_read_positions(study, sm, io_threads), error = function(e) {
                if (inherits(e, "singlet_s1_integrity")) stop(e)
                warning(sprintf("%s: spatial_positions.tsv not read (%s)", r$gsm, conditionMessage(e)), call. = FALSE)
                NULL
            })
        }
        bc <- r$cols$barcode[r$ord]
        # the spot table may hold more rows than the cells table (and in another order): match by barcode
        rows <- if (!is.null(tsv) && "barcode" %in% names(tsv)) match(as.character(bc), as.character(tsv$barcode)) else r$sel[r$ord] + 1L
        if (!is.null(tsv) && all(is.na(rows))) {
            warning(sprintf("%s: no barcode of spatial_positions.tsv matches the cells table; ignored", r$gsm), call. = FALSE)
            tsv <- NULL
        }
        .s1_sp_sample(study, r$gsm, tsv, rows, bc, images)
    })
}

# Columns added to colData (the pixel coordinates stay in the spatial object).
.s1_sp_coldata <- function(sp) {
    keep <- c("in_tissue", "in_tissue_source", "array_row", "array_col", "library_id", ".sp_x", ".sp_y")
    do.call(rbind, lapply(sp, function(s) s$table[, keep, drop = FALSE]))
}

.s1_sp_check_images <- function(images) {
    images <- unique(as.character(images))
    bad <- setdiff(images, c("lowres", "hires"))
    if (length(bad)) stop(sprintf("spatial_images must be \"lowres\" and/or \"hires\", not %s", paste(bad, collapse = ", ")), call. = FALSE)
    images
}

# ---------------------------------------------------------------------------
# SpatialExperiment
# ---------------------------------------------------------------------------
.s1_sp_to_spe <- function(sce, sp) {
    if (!requireNamespace("SpatialExperiment", quietly = TRUE)) {
        stop("load(as = \"spe\") needs the SpatialExperiment package: BiocManager::install(\"SpatialExperiment\")", call. = FALSE)
    }
    cd <- SummarizedExperiment::colData(sce)
    xy <- cbind(pxl_col_in_fullres = as.numeric(cd$.sp_x), pxl_row_in_fullres = as.numeric(cd$.sp_y))
    cd$.sp_x <- NULL
    cd$.sp_y <- NULL
    cd$sample_id <- as.character(cd$gsm_id)
    SummarizedExperiment::colData(sce) <- cd
    spe <- SpatialExperiment::toSpatialExperiment(sce, spatialCoords = xy)
    for (s in sp) {
        for (im in names(s$images)) {
            spe <- SpatialExperiment::addImg(spe, imageSource = s$images[[im]], scaleFactor = s$scale[[im]],
                                             sample_id = s$meta$library_id, image_id = im, load = TRUE)
        }
    }
    md <- S4Vectors::metadata(spe)
    md$singlet_spatial_parts <- NULL
    md$spatial <- stats::setNames(lapply(sp, function(s) s$meta), vapply(sp, function(s) s$meta$library_id, ""))
    S4Vectors::metadata(spe) <- md
    spe
}

# ---------------------------------------------------------------------------
# Seurat
# ---------------------------------------------------------------------------
# Adds one image per library with author positions, a lowres image and scale factors; the grid goes to meta.data only.
.s1_sp_seurat_images <- function(obj, sp) {
    md <- list()
    for (s in sp) {
        gsm <- s$meta$library_id
        md[[gsm]] <- s$meta
        sf <- s$meta$scalefactors
        if (!identical(s$meta$positions, "authors") || is.null(sf) || is.null(s$images$lowres)) next
        if (!requireNamespace("png", quietly = TRUE)) {
            warning("the png package is needed for the Seurat image slot; coordinates are in meta.data only", call. = FALSE)
            next
        }
        t <- s$table
        cells <- paste0(gsm, "_", s$barcodes)
        keep <- !is.na(t$pxl_row_in_fullres) & cells %in% colnames(obj)
        coords <- data.frame(tissue = as.integer(t$in_tissue), row = t$array_row, col = t$array_col,
                             imagerow = t$pxl_row_in_fullres, imagecol = t$pxl_col_in_fullres, row.names = cells,
                             stringsAsFactors = FALSE)[keep, , drop = FALSE]
        if (nrow(coords) == 0L) next
        img <- png::readPNG(s$images$lowres)
        scale <- Seurat::scalefactors(spot = sf$spot_diameter_fullres, fiducial = sf$fiducial_diameter_fullres,
                                      hires = if (is.null(sf$tissue_hires_scalef)) NA_real_ else sf$tissue_hires_scalef,
                                      lowres = sf$tissue_lowres_scalef)
        slice <- gsm
        key <- SeuratObject::Key(make.names(gsm), quiet = TRUE)
        assay <- SeuratObject::DefaultAssay(obj)
        v2 <- utils::packageVersion("SeuratObject") >= "5.1.0" && methods::isClass("VisiumV2")
        im <- if (v2) {
            fov <- SeuratObject::CreateFOV(coords[, c("imagerow", "imagecol")], type = "centroids", radius = scale[["spot"]],
                                           assay = assay, key = key)
            methods::new("VisiumV2", boundaries = fov@boundaries, molecules = fov@molecules, assay = fov@assay, key = fov@key,
                         image = img, scale.factors = scale)
        } else {
            v1 <- methods::new("VisiumV1", assay = assay, key = key, coordinates = coords, scale.factors = scale, image = img)
            v1@spot.radius <- SeuratObject::Radius(v1)
            v1
        }
        obj[[slice]] <- im
    }
    obj@misc$spatial <- md
    obj
}
