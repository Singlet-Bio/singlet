# SPDX-License-Identifier: MIT
# write_s1() / read_s1(): a count matrix as a .s1 sample object of your own, and load() of such a file.
#
# fixtures/s1_write_fixture.s1 is the object singlet.write_s1() (Python) writes for fixture_matrix() below; the Python suite
# (tests/python/test_s1_write.py) builds the same matrix. Both compare what does not depend on the zstd library the codec
# links: the container (sample id, member, kind, digest, offset), the pz2 header and the decoded counts and names. The names
# and tables sections are zstd level 19, whose bytes can differ between zstd releases; built against one zstd, the two
# packages write identical files.

fixture_matrix <- function() {
    g <- 0:39
    cc <- 0:29
    v <- outer(g, cc, function(g, c) ifelse((g * 3 + c * 5) %% 4 == 0, (g * 7 + c * 13) %% 11, 0))
    v[6, 8] <- 70000
    m <- methods::as(Matrix::Matrix(v, sparse = TRUE), "CsparseMatrix")
    dimnames(m) <- list(sprintf("g%02d", 1:40), sprintf("c%02d", 1:30))
    m
}

random_counts <- function(n_genes, n_cells, density, seed = 1) {
    set.seed(seed)
    m <- Matrix::rsparsematrix(n_genes, n_cells, density, rand.x = function(n) as.numeric(sample(c(1:5, 1:5, 1:40, 900), n, TRUE)))
    dimnames(m) <- list(sprintf("ENSG%011d", seq_len(n_genes)), sprintf("CELL%07d", seq_len(n_cells)))
    m
}

test_that("write_s1 and read_s1 round-trip a dgCMatrix exactly", {
    m <- random_counts(300, 500, 0.05)
    f <- tempfile(fileext = ".s1")
    write_s1(m, f)
    r <- read_s1(f)
    expect_s4_class(r, "dgCMatrix")
    expect_identical(dimnames(r), dimnames(m))
    expect_identical(r@i, m@i)
    expect_identical(r@p, m@p)
    expect_identical(r@x, m@x)
    expect_false(file.exists(paste0(f, ".part")))
})

fingerprint <- function(path) {
    info <- s1_members_(.s1_read_head(path))
    con <- file(path, "rb")
    on.exit(close(con))
    seek(con, info$off[[1L]])
    h <- pz2_header_(readBin(con, "raw", n = min(256, info$len[[1L]])))
    keep <- c("m", "n", "nnz", "codec", "value_type", "row_order", "chunk_cols", "n_chunks", "row_names_kind",
              "row_names_id", "col_names_kind", "col_names_id", "digest")
    list(sample_id = info$sample_id, name = info$name, kind = info$kind, off = info$off, digest = info$digest, header = h[keep])
}

test_that("write_s1 writes what singlet.write_s1 writes in Python (shared fixture)", {
    fix <- testthat::test_path("fixtures", "s1_write_fixture.s1")
    skip_if_not(file.exists(fix), "fixture missing")
    f <- tempfile(fileext = ".s1")
    write_s1(fixture_matrix(), f)
    expect_identical(fingerprint(f), fingerprint(fix))
    expect_identical(as.matrix(read_s1(f)), as.matrix(fixture_matrix()))
    expect_identical(as.matrix(read_s1(fix)), as.matrix(fixture_matrix()))
})

test_that("threads do not change the bytes, dense input equals sparse", {
    m <- random_counts(400, 2000, 0.05, seed = 2)
    a <- tempfile(fileext = ".s1")
    b <- tempfile(fileext = ".s1")
    d <- tempfile(fileext = ".s1")
    write_s1(m, a, threads = 1L)
    write_s1(m, b, threads = 8L)
    write_s1(as.matrix(m), d)
    expect_identical(readBin(a, "raw", file.size(a)), readBin(b, "raw", file.size(b)))
    expect_identical(readBin(a, "raw", file.size(a)), readBin(d, "raw", file.size(d)))
})

test_that("write_s1 rejects non-counts and unnamed matrices", {
    m <- random_counts(20, 10, 0.3)
    bad <- m
    bad@x[1] <- 0.5
    expect_error(write_s1(bad, tempfile(fileext = ".s1")), "integers")
    neg <- m
    neg@x[1] <- -2
    expect_error(write_s1(neg, tempfile(fileext = ".s1")), "integers")
    un <- m
    dimnames(un) <- NULL
    expect_error(write_s1(un, tempfile(fileext = ".s1")), "row names")
})

# an exon vocabulary pack the Python package ships (mRatBN7.2: 243,603 exon rows, 30,562 genes)
rat_exon <- "94e3bff7460f96e92311ff009efae582"

# An empty cache and a data host (SINGLET_DATA_BASE) that serves the rat pack, so write_s1(gene_pack =) fetches it: a local
# directory with the pack from the Python package of this checkout, else (R CMD check runs a copy without it)
# data.singlet.bio itself. Returns the pack's gene ids.
local_pack_host <- function(env = parent.frame()) {
    skip_if_not_installed("withr")
    src <- test_path("..", "..", "..", "python", "singlet", "s1", "packs")
    pack <- file.path(src, paste0(rat_exon, ".pack"))
    if (file.exists(pack)) {
        host <- withr::local_tempdir(.local_envir = env)
        ref <- file.path(host, "s1", "ref")
        dir.create(ref, recursive = TRUE)
        file.copy(c(pack, file.path(src, "index.json")), ref)
    } else {
        skip_if_no_live()
        host <- "https://data.singlet.bio"
    }
    withr::local_envvar(SINGLET_DATA_BASE = host, SINGLET_CACHE_DIR = withr::local_tempdir(.local_envir = env), .local_envir = env)
    singlet:::.s1_clear_memory()
    withr::defer(singlet:::.s1_clear_memory(), envir = env)
    singlet:::.s1_vocab(list(transport = singlet:::.s1_transport(), root = singlet:::.s1_root()), rat_exon)$gene_id
}

has_meta <- function(path, json) length(grepRaw(json, readBin(path, "raw", file.size(path)), fixed = TRUE)) == 1L

test_that("a gene-level matrix refers to the pack's gene table (names.rows.member \"genes\")", {
    genes <- local_pack_host()
    expect_length(genes, 30562L)
    m <- random_counts(length(genes), 12, 0.002, seed = 3)
    rownames(m) <- genes
    f <- tempfile(fileext = ".s1")
    write_s1(m, f, gene_pack = substr(rat_exon, 1, 16))
    expect_true(has_meta(f, sprintf('{"modality":"counts","names":{"rows":{"member":"genes","pack":"%s"}}}', rat_exon)))
    g <- tempfile(fileext = ".s1")
    write_s1(m, g)
    expect_lt(file.size(f), file.size(g))  # names not stored
    expect_true(has_meta(g, '{"modality":"counts"}'))
    expect_error(read_s1(f), "vocabulary pack")  # R's read_s1 does not resolve packs
    expect_identical(as.matrix(read_s1(f, genes = genes)), as.matrix(m))
})

test_that("gene ids the pack does not hold are refused, not dropped", {
    genes <- local_pack_host()
    m <- random_counts(length(genes), 5, 0.002, seed = 4)
    f <- tempfile(fileext = ".s1")
    expect_error(write_s1(m, f, gene_pack = rat_exon), "neither")  # ids of another vocabulary
    swapped <- genes
    swapped[1:2] <- genes[2:1]
    rownames(m) <- swapped
    expect_error(write_s1(m, f, gene_pack = rat_exon), "gene id 1 is")
    exons <- random_counts(243603, 2, 0.001, seed = 5)  # as many ids as the pack has exon rows, but not its rows
    expect_error(write_s1(exons, f, gene_pack = rat_exon), "not the exon rows of pack")
    expect_error(write_s1(m, f, gene_pack = "0123456789abcdef"), "could not be downloaded")
    expect_error(write_s1(m, f, gene_pack = "0123"), "16 to 32 hex")
    expect_false(file.exists(f))
})

test_that("singlet_data in, singlet_data out, and load() reads the file", {
    m <- random_counts(50, 40, 0.2, seed = 4)
    f <- tempfile(fileext = ".s1")
    d0 <- read_s1(write_s1(m, f), as = "data")
    expect_s3_class(d0, "singlet_data")
    f2 <- tempfile(fileext = ".s1")
    write_s1(d0, f2)
    back <- read_s1(f2, as = "data")
    expect_identical(as.matrix(back$assays$counts), as.matrix(m))
    expect_identical(back$metadata$s1$member, "counts")
    loaded <- load(f2)
    expect_identical(as.matrix(loaded$assays$counts), as.matrix(m))
    expect_identical(dimnames(loaded), dimnames(m))
})

test_that("as = \"sce\" and \"spe\" point to BiocSinglet", {
    m <- random_counts(10, 5, 0.3, seed = 6)
    f <- write_s1(m, tempfile(fileext = ".s1"))
    expect_error(read_s1(f, as = "sce"), class = "singlet_moved_to_bioc")
    expect_error(load(f, as = "sce"), "BiocSinglet::loadSCE")
    expect_error(load(f, as = "spe"), "BiocSinglet::loadSPE")
    expect_error(load(f, as = "bogus"), "must be one of")
})

test_that("load() reads any one-matrix .s1 object, whatever its member is called", {
    m <- random_counts(60, 45, 0.2, seed = 5)
    f <- tempfile(fileext = ".s1")
    write_s1(m, f, member = "rna")
    expect_identical(.s1_user_member(f), "rna")
    loaded <- load(f)
    expect_identical(dimnames(loaded), dimnames(m))
    expect_identical(as.matrix(loaded$assays$counts), as.matrix(m))
})
