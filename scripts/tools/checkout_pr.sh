#!/bin/sh
set -eu

usage() {
    printf 'Usage: sh %s [--merge-with-main] owner:branch pr-number\n' "$0"
    printf '\n  --merge-with-main  Fetch and merge origin/main.\n'
    printf '  -h, --help         Show this help and exit.\n'
}

usage_error() {
    usage >&2
    exit 2
}

case "${1-}" in
    -h|--help)
        usage
        exit 0
        ;;
esac

MERGE_WITH_MAIN=false
if [ "${1-}" = --merge-with-main ]; then
    MERGE_WITH_MAIN=true
    shift
elif [ "$#" -eq 3 ] && [ "$3" = --merge-with-main ]; then
    MERGE_WITH_MAIN=true
    set -- "$1" "$2"
fi

[ "$#" -eq 2 ] || usage_error
FORK_OWNER=${1%%:*}
PR_BRANCH=${1#*:}
PR_NUMBER=$2

[ "$FORK_OWNER" != "$1" ] || usage_error
case "$FORK_OWNER" in
    ''|*[!a-zA-Z0-9-]*) usage_error ;;
esac
case "$PR_NUMBER" in
    ''|0*|*[!0-9]*) usage_error ;;
esac
git check-ref-format "refs/heads/$PR_BRANCH" || usage_error
FORK_URL="git@github.com:$FORK_OWNER/docling.git"

if [ "$MERGE_WITH_MAIN" = true ]; then
    git fetch origin main
fi
git fetch "$FORK_URL" "refs/heads/$PR_BRANCH"
git switch -c "pr-$PR_NUMBER-regression" FETCH_HEAD
if [ "$MERGE_WITH_MAIN" = true ]; then
    git merge --signoff --no-edit origin/main
fi
uv sync --frozen --all-extras --reinstall-package docling
