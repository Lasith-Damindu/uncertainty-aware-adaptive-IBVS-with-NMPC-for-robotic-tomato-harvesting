#!/usr/bin/env bash
# Run inside the prepared image; dependency installation belongs to image build.
set -eo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export TOMATO_WS="${TOMATO_WS:-$repo_dir}"
exec bash "$repo_dir/docker/build_workspace.sh" "$@"
