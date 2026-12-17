# SPDX-License-Identifier: MIT
# singlet_samples(): the samples of a study and their metadata, read from the manifest (and the study API's sample facts)
# without fetching any count matrix.

#' The samples of a study and their metadata
#'
#' One row per sample of a study, from its manifest: cell counts, sequencing depth, the modalities it carries, the GEO
#' sample metadata and the structured sample facts. Nothing but the manifest (a few kilobytes) and, for the facts, one API
#' request is fetched, so this is the cheap way to decide what to load.
#'
#' @param x A GEO Series accession (\code{"GSE..."}), a sample accession (\code{"GSM..."}, which lists the samples of its
#'   Series), a vector of them, or a \code{singlet_study} object.
#' @param cache_dir Cache directory (see \code{\link{load}}).
#' @param sample_facts Add the sample facts of the singlet.bio study API (\code{tissue_type}, \code{cell_line},
#'   \code{disease}, ...; see \code{\link{load}}).
#' @return A data frame with one row per sample: \code{gse_id}, \code{gsm_id}, \code{n_cells} (cells called),
#'   \code{n_barcodes} (columns of the stored matrix), \code{median_umi}, \code{median_genes}, \code{size_mb} (size of the
#'   sample object), \code{modalities} (as \code{\link{singlet_study_modalities}}, separated by \code{";"}), the GEO
#'   sample metadata (\code{organism}, \code{protocol}, \code{geo_tissue}, \code{geo_cell_type}, \code{geo_disease},
#'   \code{geo_sex}, \code{geo_age}, ...) and, with \code{sample_facts = TRUE}, the sample facts.
#' @examples
#' \donttest{
#' if (curl::has_internet()) {
#'   s <- try(singlet_samples("GSE156310", cache_dir = file.path(tempdir(), "singlet-example")))
#'   if (!inherits(s, "try-error")) s[, c("gsm_id", "n_cells", "geo_tissue")]
#' }
#' }
#' @seealso \code{\link{singlet_study}}, \code{\link{load}}, \code{\link{singlet_cells}}
#' @export
singlet_samples <- function(x, cache_dir = NULL, sample_facts = TRUE) {
    if (inherits(x, "singlet_study")) {
        studies <- list(x)
    } else {
        acc <- vapply(as.character(x), .as_accession, character(1), USE.NAMES = FALSE)
        if (length(acc) == 0L || anyNA(acc)) {
            stop(sprintf("not a GEO accession (GSE... or GSM...): %s", paste(as.character(x)[is.na(acc)], collapse = ", ")),
                 call. = FALSE)
        }
        cache <- .singlet_cache_dir(cache_dir)
        gses <- unique(vapply(acc, .gse_of, character(1), cache = cache, USE.NAMES = FALSE))
        studies <- lapply(gses, singlet_study, cache_dir = cache_dir)
    }
    frames <- lapply(studies, .singlet_samples_one, sample_facts = sample_facts)
    out <- .sd_rbind_frames(frames)
    rownames(out) <- NULL
    out
}

.singlet_samples_one <- function(study, sample_facts = TRUE) {
    meta <- .s1_study_file(study, "study_meta.json")
    gsm_meta <- if (!is.null(meta)) meta$gsm_meta else NULL
    facts <- if (isTRUE(sample_facts)) .sample_facts_for_study(study) else list()
    num <- function(v) if (is.null(v) || length(v) == 0L) NA_real_ else as.numeric(v[[1L]])
    rows <- lapply(study$gsm_ids, function(g) {
        sm <- study$samples[[g]]
        info <- if (!is.null(gsm_meta) && g %in% names(gsm_meta)) gsm_meta[[g]] else list()
        geo <- .bundle_obs_frame(g, info, 1L)
        base <- data.frame(gse_id = study$gse, gsm_id = g, n_cells = num(sm$n_called), n_barcodes = num(sm$n_columns),
                           median_umi = num(sm$stats$median_umi), median_genes = num(sm$stats$median_genes),
                           size_mb = round(num(sm$bytes) / 1024^2, 1),
                           modalities = paste(.s1_sample_modalities(sm), collapse = ";"), stringsAsFactors = FALSE)
        row <- cbind(base, geo[, setdiff(names(geo), "gsm_id"), drop = FALSE])
        if (isTRUE(sample_facts)) {
            f <- .sample_facts_flatten(facts[[g]])
            row <- cbind(row, as.data.frame(as.list(f), stringsAsFactors = FALSE))
        }
        row
    })
    do.call(rbind, rows)
}
