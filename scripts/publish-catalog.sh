#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
#
# Commits the given catalog files and pushes them to main, whatever happened to main since the run began.
#
#   scripts/publish-catalog.sh "<commit message>" catalog.json [mlx.json ...]
#
# The run's checkout is main as it was at the start. A run takes up to an hour, so main may have moved when it ends
# (a run on request, the owner's commit). Then:
#   - main moved only in files that are not the generator (data, docs): the commit is made again on the new main, the
#     catalog files of this run winning over whatever main has of them;
#   - main moved in the generator (src/, tests/, Cargo.*, the choices files, the workflow, scripts): nothing is pushed,
#     because this run's catalog was made under rules main no longer has; the next run builds under the new ones.
# A push that loses a race with another is tried again after fetching main anew.
#
# GITHUB_TOKEN and GITHUB_REPOSITORY are read from the environment; the token is used on the command line only.
set -euo pipefail

message=$1
shift
files=("$@")

if [ -z "$(git status --porcelain -- "${files[@]}")" ]; then
  echo "${files[*]}: not changed."
  exit 0
fi

git config user.name "collm-catalog"
git config user.email "catalog@users.noreply.github.com"
remote="https://x-access-token:${GITHUB_TOKEN}@github.com/${GITHUB_REPOSITORY}.git"

base=$(git rev-parse HEAD)
git add -- "${files[@]}"
git commit --quiet -m "$message"
ours=$(git rev-parse HEAD)

# Paths whose change means the generator is not the one this run was built with.
generator='^(src/|tests/|scripts/|\.github/|Cargo\.toml$|Cargo\.lock$|curated\.toml$|mlx\.toml$)'

for attempt in 1 2 3; do
  git fetch --quiet --no-tags --depth=1 "$remote" main
  tip=$(git rev-parse FETCH_HEAD)
  if [ "$tip" != "$base" ]; then
    changed=$(git diff --name-only "$base" "$tip")
    if printf '%s\n' "$changed" | grep -Eq "$generator"; then
      echo "::warning::main moved with changes to the generator while this run was building; ${files[*]} is not pushed, the next run builds under the new rules."
      printf '%s\n' "$changed" | grep -E "$generator" | sed 's/^/  changed: /'
      exit 0
    fi
    echo "main moved (${base:0:7} -> ${tip:0:7}) without touching the generator; the catalog files of this run go on top of it."
    git checkout --quiet --detach "$tip"
    git checkout --quiet "$ours" -- "${files[@]}"
    git commit --quiet -m "$message"
    base=$tip
  fi
  if git push --quiet "$remote" HEAD:main; then
    echo "Pushed ${files[*]}."
    exit 0
  fi
  echo "The push was refused (main moved again); trying once more."
  base=$(git rev-parse HEAD^)
done

echo "::error::${files[*]} could not be pushed after 3 attempts."
exit 1
