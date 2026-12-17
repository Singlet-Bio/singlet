test_that("the cache is a BiocFileCache with singlet's directory in it", {
    root <- file.path(tempdir(), "bs-cache-test")
    withr::local_options(BiocSinglet.cache = root)
    withr::local_envvar(BIOCSINGLET_CACHE = "")
    bfc <- singletCache()
    expect_s4_class(bfc, "BiocFileCache")
    expect_identical(normalizePath(BiocFileCache::bfccache(bfc)),
        normalizePath(root))
    p1 <- singletCacheDir()
    p2 <- singletCacheDir()
    expect_identical(p1, p2)
    expect_true(dir.exists(p1))
    expect_identical(nrow(BiocFileCache::bfcquery(singletCache(),
        "singlet-cache", field = "rname", exact = TRUE)), 1L)
})

test_that("the environment variable names the cache", {
    root <- file.path(tempdir(), "bs-cache-env")
    withr::local_envvar(BIOCSINGLET_CACHE = root)
    expect_identical(BiocSinglet:::.cacheRoot(), root)
})

test_that("the NMF package of the same name is recognised", {
    nmf <- list(Version = "0.99.9",
        Title = "Non-negative Matrix Factorization for single-cell analysis")
    expect_true(BiocSinglet:::.wrongSinglet(nmf))
    expect_true(BiocSinglet:::.wrongSinglet(list(Version = "1.4.14",
        Title = "Singlet")))
    expect_false(BiocSinglet:::.wrongSinglet(list(Version = "2.0.0",
        Title = "Client for the Singlet Single-Cell RNA-Seq Atlas")))
    expect_false(BiocSinglet:::.wrongSinglet(NA))
    msg <- BiocSinglet:::.wrongSingletMessage(nmf)
    expect_match(msg, "zdebruine/singlet", fixed = TRUE)
    expect_match(msg, "install.packages(\"singlet\")", fixed = TRUE)
})
