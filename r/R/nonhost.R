# What a study's non-host reads were: the R counterpart of singlet.nonhost() in Python.
#
# Reads that do not align to the host are reported by cause rather than by the reference record that matched: an
# organism said to be present, a laboratory construct, a vaccine antigen, a culture contaminant, a reagent or water
# organism, the sequencing control, or reads that are not sequence from the sample at all. Where the cause is an
# organism its kingdom sits beside the cause rather than above it, since the same bacterium is reagent background in
# one sample and an infection in another.
#
# The calls come from the catalog (GET /api/gse/<GSE>/nonhost), so there is one classifier rather than two.

.singlet_kingdoms <- c(
    bacteria = "bacteria", bacterial = "bacteria", bacterium = "bacteria",
    fungi = "fungi", fungal = "fungi", fungus = "fungi", yeast = "fungi",
    viruses = "viruses", virus = "viruses", viral = "viruses"
)

#' What the non-host reads of a study or sample were
#'
#' One row per sample and cause. Read and UMI counts per record are not here: they are in the study facts at
#' \code{https://data.singlet.bio/s1/f/<GSE>.json}. A sample is the unit, so these are facts about samples rather than
#' per-cell counts. A record match the curators have not settled is left out, and a cause nothing has been screened
#' against yet is absent rather than zero.
#'
#' @param accession A study ("GSE138867") or one of its samples ("GSM4120733"); a sample is looked up through its
#'   study and filtered to that sample.
#' @param kingdom Keep only rows whose organism is this kingdom ("bacteria", "fungi", "viruses"). A cause that is not
#'   an organism carries no kingdom and is dropped by this filter.
#' @param cause Keep only rows at or under this cause, by identifier or label: "construct" keeps every vector,
#'   "culture.mycoplasma" keeps mycoplasma alone.
#' @return A data frame with columns gsm_id, gse_id, cause, label, group, kingdom, record; no rows when the study has
#'   nothing confirmed.
#' @examples
#' \dontrun{
#' singlet_nonhost("GSE138867")
#' singlet_nonhost("GSE138867", cause = "construct")
#' singlet_nonhost("GSE138867", kingdom = "bacteria")
#' }
#' @export
singlet_nonhost <- function(accession, kingdom = NULL, cause = NULL) {
    acc <- toupper(trimws(as.character(accession)[1]))
    if (!grepl("^GS[EM]", acc)) stop("singlet_nonhost() needs a GEO study or sample accession, got ", accession)
    one_sample <- if (startsWith(acc, "GSM")) acc else NULL
    gse <- if (is.null(one_sample)) acc else .singlet_study_of(acc)

    payload <- .singlet_api_json(paste0("gse/", gse, "/nonhost"), what = "non-host reads")
    cols <- c("gsm_id", "gse_id", "cause", "label", "group", "kingdom", "record")
    rows <- list()
    paths <- list()
    for (sample in payload$samples) {
        gsm <- as.character(sample$gsm_id)
        if (!is.null(one_sample) && !identical(gsm, one_sample)) next
        for (item in sample$items) {
            path <- vapply(item$path, as.character, "")
            k <- if (is.null(item$kingdom)) NA_character_ else sub("^.*\\.", "", as.character(item$kingdom))
            rows[[length(rows) + 1L]] <- list(
                gsm_id = gsm, gse_id = gse,
                cause = as.character(item$id), label = as.character(item$label),
                group = if (length(path)) path[1] else "",
                kingdom = k,
                record = if (is.null(item$record)) NA_character_ else as.character(item$record)
            )
            paths[[length(paths) + 1L]] <- path
        }
    }
    out <- .rows_to_df(rows, cols)
    keep <- rep(TRUE, nrow(out))
    if (!is.null(cause) && nrow(out)) {
        want <- tolower(trimws(as.character(cause)[1]))
        ids <- character(0)
        for (v in payload$vocabulary) {
            if (identical(tolower(as.character(v$id)), want) || identical(tolower(as.character(v$label)), want)) {
                ids <- c(ids, tolower(as.character(v$id)))
            }
        }
        if (!length(ids)) ids <- want
        keep <- keep & vapply(paths, function(p) any(tolower(p) %in% ids), TRUE)
    }
    if (!is.null(kingdom) && nrow(out)) {
        want <- tolower(trimws(as.character(kingdom)[1]))
        want <- if (!is.na(.singlet_kingdoms[want])) unname(.singlet_kingdoms[want]) else want
        keep <- keep & !is.na(out$kingdom) & out$kingdom == want
    }
    out[keep, , drop = FALSE]
}

# The study a sample belongs to, from the sample endpoint.
.singlet_study_of <- function(gsm) {
    payload <- .singlet_api_json(paste0("gsm/", gsm), what = "sample lookup")
    gse <- payload$sample$gse_id
    if (is.null(gse)) gse <- payload$series$gse_id
    if (is.null(gse)) stop("the study of ", gsm, " is not known here; pass its GSE instead")
    as.character(gse)
}
