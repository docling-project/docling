#!/bin/sh
set -eu

usage() {
    printf 'Usage: sh %s owner:branch pr-number\n' "$0" >&2
    exit 2
}

[ "$#" -eq 2 ] || usage
FORK_OWNER=${1%%:*}
PR_BRANCH=${1#*:}
PR_NUMBER=$2

[ "$FORK_OWNER" != "$1" ] || usage
case "$FORK_OWNER" in
    ''|*[!a-zA-Z0-9-]*) usage ;;
esac
case "$PR_NUMBER" in
    ''|0*|*[!0-9]*) usage ;;
esac
git check-ref-format "refs/heads/$PR_BRANCH" || usage
FORK_URL="git@github.com:$FORK_OWNER/docling-parse.git"

git fetch origin main
git fetch "$FORK_URL" "refs/heads/$PR_BRANCH"
git switch -c "pr-$PR_NUMBER-regression" FETCH_HEAD
git merge --signoff --no-edit origin/main
uv sync --frozen --all-extras --reinstall-package docling-parse
