#!/bin/sh
set -eu

usage() {
    printf 'Usage: sh %s owner:branch\n' "$0"
    printf '\n  -h, --help  Show this help and exit.\n'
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

[ "$#" -eq 1 ] || usage_error
FORK_OWNER=${1%%:*}
PR_BRANCH=${1#*:}

[ "$FORK_OWNER" != "$1" ] || usage_error
case "$FORK_OWNER" in
    ''|*[!a-zA-Z0-9-]*) usage_error ;;
esac
git check-ref-format "refs/heads/$PR_BRANCH" || usage_error
FORK_URL="git@github.com:$FORK_OWNER/docling.git"

git push "$FORK_URL" "HEAD:refs/heads/$PR_BRANCH"
