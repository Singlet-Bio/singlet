# SPDX-License-Identifier: MIT
# Shared fixture resolver for testthat tests.
#
# Tests need a real singlet pipeline output because the whole point of
# the package is to decode the wire format faithfully. Rather than
# shipping large fixtures in the package, we look up a known-good sample
# at test time:
#
#   1. Environment variable SINGLET_TEST_FIXTURE_DIR takes precedence.
#   2. Otherwise search the canonical fallback paths on the the cluster NFS
#      tree (smallest known-good sample first).
#
# Tests that need a fixture call skip_if_no_fixture() first. This keeps
# R CMD check clean in environments without pipeline outputs.

fixture_dir <- function() {
    env <- Sys.getenv("SINGLET_TEST_FIXTURE_DIR")
    if (nzchar(env) && dir.exists(env)) return(env)

    candidates <- character(0)
    # A small committed file so the decode tests also run in CI.
    candidates <- c(candidates, testthat::test_path("fixtures", "sample"))
    for (p in candidates) {
        if (!dir.exists(p)) next
        if (file.exists(file.path(p, "gene_counts.1pz")) ||
            file.exists(file.path(p, "spliced.1pz"))) {
            return(p)
        }
    }
    NA_character_
}

skip_if_no_fixture <- function() {
    d <- fixture_dir()
    if (is.na(d)) {
        testthat::skip(paste0(
            "no singlet pipeline fixture available. Set ",
            "SINGLET_TEST_FIXTURE_DIR to a directory with .1pz files."
        ))
    }
    d
}

# Tests that read the live atlas (singlet.bio, data.singlet.bio) run only when SINGLET_LIVE_TESTS=1, never on CRAN, and only
# when the host answers. Continuous integration sets it in one job, so the hosts see one test run per push, not one per job.
skip_if_no_live <- function(host = "data.singlet.bio") {
    testthat::skip_on_cran()
    testthat::skip_if_not(identical(Sys.getenv("SINGLET_LIVE_TESTS"), "1"), "set SINGLET_LIVE_TESTS=1 to read the live atlas")
    testthat::skip_if_offline(host)
}
