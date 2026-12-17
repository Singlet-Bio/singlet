# Keep every download of the tests in a temporary cache.
withr::local_envvar(
    BIOCSINGLET_CACHE = file.path(tempdir(), "BiocSinglet-test-cache"),
    .local_envir = testthat::teardown_env()
)
