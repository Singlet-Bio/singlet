# The lab's older NMF package (github.com/zdebruine/singlet) is also called
# "singlet". If it is the one installed, stop with a message that says so,
# instead of failing later with "object 'singlet_load' not found".

.wrongSinglet <- function(desc) {
    if (!is.list(desc)) return(FALSE)
    title <- if (is.null(desc$Title)) "" else desc$Title
    ver <- if (is.null(desc$Version)) "0" else desc$Version
    grepl("Non-negative Matrix Factorization", title, fixed = TRUE) ||
        utils::compareVersion(ver, "2.0.0") < 0L
}

.wrongSingletMessage <- function(desc) {
    paste0("BiocSinglet needs the singlet.bio client 'singlet' (>= 2.0.0), ",
        "but the installed 'singlet' is version ", desc$Version, ": \"",
        desc$Title, "\".\n",
        "That is a different package with the same name (the NMF toolkit ",
        "from github.com/zdebruine/singlet). Install the singlet.bio ",
        "client with\n",
        "  install.packages(\"singlet\")\n",
        "(it replaces the NMF package in this library; keep that one in a ",
        "separate library if you need both).")
}

.onLoad <- function(libname, pkgname) {
    path <- system.file("DESCRIPTION", package = "singlet")
    if (!nzchar(path)) return(invisible())
    desc <- as.list(read.dcf(path, fields = c("Version", "Title"))[1L, ])
    if (.wrongSinglet(desc)) stop(.wrongSingletMessage(desc), call. = FALSE)
    invisible()
}
