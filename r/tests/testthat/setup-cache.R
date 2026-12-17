# SPDX-License-Identifier: MIT
# Tests never write to the user's cache: every test run gets its own cache directory under tempdir().
withr::local_envvar(SINGLET_CACHE_DIR = file.path(tempdir(), "singlet-test-cache"), .local_envir = testthat::teardown_env())
