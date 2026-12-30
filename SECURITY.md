# Security policy

## Supported versions

Fixes go into the latest 1.x release.

## Report a vulnerability

Please report security problems privately through a
[GitHub security advisory](https://github.com/Singlet-Bio/singlet/security/advisories/new), and do not open a public issue. Describe
the affected component, the impact, and how to reproduce the problem. For the singlet.bio website and web API, write to
security@singlet.bio.

## Scope

The policy covers the Python and R packages, the C++ library and pipeline, the MCP server, and the readers of the `.s1`, `.1pz`,
`.1fq`, and `.singlet` formats. Report problems in third-party dependencies to their maintainers.

## Safeguards

- The `.1pz` reader treats files as untrusted input. It checks sizes, offsets, and indexes, and it limits allocations. The test
  suite feeds it truncated and altered files, and `tests/fuzz/` holds a libFuzzer target.
- Downloads use HTTPS and are checked against SHA-256 hashes.
- CI audits the Python dependencies with `pip-audit`.
