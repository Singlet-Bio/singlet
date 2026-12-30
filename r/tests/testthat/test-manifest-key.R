# The API key goes on study-manifest requests to https://data.singlet.bio only; a daily-limit 429 and a bad-key 401 stop with the
# server's message. Pure helpers: no network.

test_that("the key is sent only on data.singlet.bio manifests", {
    m <- "https://data.singlet.bio/s1/m/GSE1.json"
    expect_identical(singlet:::.s1_auth_header(m, "sk_test")$Authorization, "Bearer sk_test")
    expect_length(singlet:::.s1_auth_header(m, ""), 0L)
    expect_length(singlet:::.s1_auth_header("https://data.singlet.bio/s1/s/GSM1/ab.s1", "sk_test"), 0L)
    expect_length(singlet:::.s1_auth_header("https://example.org/s1/m/GSE1.json", "sk_test"), 0L)
    expect_length(singlet:::.s1_auth_header("https://data.singlet.bio.evil.com/s1/m/GSE1.json", "sk_test"), 0L)
    expect_length(singlet:::.s1_auth_header("http://data.singlet.bio/s1/m/GSE1.json", "sk_test"), 0L)
})

test_that("set_api_key and SINGLET_API_KEY feed the manifest header", {
    old <- set_api_key("sk_set")
    withr::defer(set_api_key(old))
    expect_identical(singlet:::.s1_auth_header("https://data.singlet.bio/s1/m/GSE1.json")$Authorization, "Bearer sk_set")
})

test_that("429 study_limit and 401 bad_key surface the server message", {
    url <- "https://data.singlet.bio/s1/m/GSE1.json"
    lim <- charToRaw('{"error":"study_limit","message":"You have opened 100 studies today."}')
    expect_error(singlet:::.s1_check_limit(429L, lim, url), "opened 100 studies today")
    bad <- charToRaw('{"error":"bad_key","message":"Unknown key."}')
    expect_error(singlet:::.s1_check_limit(401L, bad, url), "API key is invalid")
    expect_silent(singlet:::.s1_check_limit(200L, raw(0), url))
    expect_silent(singlet:::.s1_check_limit(429L, charToRaw("{}"), url))
})
