#!/usr/bin/env bash
# Sync curated package assets. USAGE: bash scripts/sync_packaged_assets.sh
set -euo pipefail

# --------------------------------------------------------------------------- #
# Asset locations
# --------------------------------------------------------------------------- #
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASSETS_DIR="${ROOT_DIR}/src/numereng/assets"
DOCS_SHARED_SRC="${ROOT_DIR}/docs/assets"
DOCS_SHARED_DST="${ASSETS_DIR}/docs/assets"

# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
mkdir -p "${DOCS_SHARED_DST}"

rm -rf "${ASSETS_DIR}/docs/numereng"
rsync -a --delete "${DOCS_SHARED_SRC}/" "${DOCS_SHARED_DST}/"

rm -rf "${ASSETS_DIR}/docs/numerai"
