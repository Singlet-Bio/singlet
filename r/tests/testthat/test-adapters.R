# SPDX-License-Identifier: MIT
test_that("singlet_dir_data builds a singlet_data object with the right assays", {
    dir <- skip_if_no_fixture()

    d <- singlet_dir_data(dir)
    expect_s3_class(d, "singlet_data")
    expect_true("counts" %in% names(d$assays))
    expect_s4_class(d$assays$counts, "dgCMatrix")
    expect_identical(rownames(d$cells), colnames(d$assays$counts))

    # Metadata should carry the embedded GEO context
    md <- d$metadata
    expect_true(!is.null(md$singlet))
    expect_true("gsm_id" %in% names(md$singlet))
})

test_that("singlet_dir_data attaches per-cell sidecars to the cell table", {
    dir <- skip_if_no_fixture()
    d <- singlet_dir_data(dir)

    # cell_qc_metrics.tsv populates these columns when present
    sidecar_cols <- grep("^cell_qc_metrics__", colnames(d$cells), value = TRUE)
    if (length(sidecar_cols) == 0L) {
        skip("fixture lacks cell_qc_metrics.tsv")
    }
    expect_true("cell_qc_metrics__total_umis" %in% colnames(d$cells))
})

test_that("singlet_dir_data puts per-feature matrices in alt", {
    dir <- skip_if_no_fixture()
    if (!any(file.exists(file.path(dir, c("exon_counts.1pz", "intron_counts.1pz", "sj_counts.1pz"))))) {
        skip("fixture has no per-feature matrices (only the small committed gene_counts.1pz)")
    }
    d <- singlet_dir_data(dir)
    possible <- c("exon_counts", "intron_counts", "sj_counts",
                  "splice_psi", "mt_heteroplasmy", "vdj_gene_usage")
    expect_true(length(intersect(names(d$alt), possible)) > 0L)
})

test_that("as_seurat builds a Seurat object with velocity assays", {
    dir <- skip_if_no_fixture()
    skip_if_not_installed("Seurat")

    if (!any(file.exists(file.path(dir, c("spliced.1pz", "unspliced.1pz"))))) {
        skip("fixture has no spliced/unspliced matrices (only the small committed gene_counts.1pz)")
    }
    obj <- as_seurat(dir)
    expect_s4_class(obj, "Seurat")

    # RNA is the default assay
    expect_true("RNA" %in% Seurat::Assays(obj))

    # spliced / unspliced assays are present (scvelo-compatible)
    # at least one of them must be present; the specific one depends on
    # which matrix was chosen as the primary
    velo_candidates <- intersect(Seurat::Assays(obj),
                                 c("spliced", "unspliced", "ambiguous"))
    # Even if spliced was used as primary, unspliced should still be an
    # extra assay. (Drop-seq has ambiguous nnz=0 which we still attach.)
    expect_true(length(velo_candidates) >= 1L)

    # Embedded metadata is in @misc
    expect_true(!is.null(obj@misc$singlet))
    expect_true("gsm_id" %in% names(obj@misc$singlet))
})
