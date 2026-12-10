#!/bin/sh
set -eu

usage() {
    printf 'Usage: sh %s owner:branch\n' "$0" >&2
    exit 2
}

[ "$#" -eq 1 ] || usage
FORK_OWNER=${1%%:*}
PR_BRANCH=${1#*:}

[ "$FORK_OWNER" != "$1" ] || usage
case "$FORK_OWNER" in
    ''|*[!a-zA-Z0-9-]*) usage ;;
esac
git check-ref-format "refs/heads/$PR_BRANCH" || usage
FORK_URL="git@github.com:$FORK_OWNER/docling-parse.git"

git push "$FORK_URL" "HEAD:refs/heads/$PR_BRANCH"
