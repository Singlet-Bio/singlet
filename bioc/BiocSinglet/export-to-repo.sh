#!/usr/bin/env bash
# Export bioc/BiocSinglet to a repository of its own, as Bioconductor needs
# (the package at the repository root). Keeps the history of this directory.
#
#   bioc/BiocSinglet/export-to-repo.sh <target-repository-url> [branch]
#
# e.g. bioc/BiocSinglet/export-to-repo.sh git@github.com:Singlet-Bio/BiocSinglet.git devel
#
# The target repository must exist (create it empty on GitHub first). The
# branch defaults to "devel", Bioconductor's default branch. Run it again
# after each change here: it pushes the new commits on top. To push to
# Bioconductor's own git server after acceptance, give that URL instead
# (git@git.bioconductor.org:packages/BiocSinglet).
set -euo pipefail

target=${1:?usage: export-to-repo.sh <target-repository-url> [branch]}
branch=${2:-devel}

root=$(git rev-parse --show-toplevel)
cd "$root"
if ! git diff --quiet HEAD -- bioc/BiocSinglet; then
    echo "bioc/BiocSinglet has uncommitted changes; commit them first" >&2
    exit 1
fi

# One commit per commit that touched bioc/BiocSinglet, with paths relative
# to it; the same input always gives the same commits, so pushes add on top.
split=$(git subtree split --prefix=bioc/BiocSinglet HEAD)
echo "exporting $split to $target ($branch)"
git push "$target" "$split:refs/heads/$branch"
