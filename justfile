# Numereng developer workflows for validation, packaging, and local operation.
#
# USAGE:
#   just help
#   just dev
#   just kill

set shell := ["sh", "-cu"]

# macOS: LightGBM loads Homebrew's libomp while torch bundles its own; two OpenMP runtimes in one
# process segfault. Point dyld at torch's copy so both share it (set inline: SIP strips DYLD_* from sh).
omp_env := if os() == "macos" { "DYLD_LIBRARY_PATH=\"$(echo " + justfile_directory() + "/.venv/lib/python3*/site-packages/torch/lib)\"" } else { "" }

# List every public command; dev/kill manage the single Numereng dashboard stack.
help:
    @just --list

# --------------------------------------------------------------------------- #
# Development quality
# --------------------------------------------------------------------------- #

# Install the Python development environment and commit hooks.
bootstrap:
    uv sync --extra dev
    uv run pre-commit install --install-hooks

# Format Python code and apply automatic lint fixes.
fmt:
    uv run ruff check --fix-only .
    uv run ruff format .

# Check Python formatting and lint.
lint:
    uv run ruff format --check .
    uv run ruff check .

# Check Python types.
type:
    uv run ty check

# Run lint, types, and the non-slow Python tests with coverage.
test:
    uv run ruff format --check .
    uv run ruff check .
    uv run ty check
    {{omp_env}} uv run pytest -q -m "not slow" --cov=numereng --cov=numereng_viz --cov-report=term-missing

# Run lint, types, and all Python tests with coverage.
test-all:
    uv run ruff format --check .
    uv run ruff check .
    uv run ty check
    {{omp_env}} uv run pytest -q --cov=numereng --cov=numereng_viz --cov-report=term-missing

# Run the HPO smoke workflow.
hpo-smoke:
    ./scripts/hpo_v2_smoke.sh

# Check Python dependency usage.
deps-lint:
    uv run deptry .

# Check package import boundaries.
arch-lint:
    uv run lint-imports

# --------------------------------------------------------------------------- #
# Packaged assets and release readiness
# --------------------------------------------------------------------------- #

# Build the dashboard and update packaged static assets.
sync-packaged-viz:
    cd viz/web && npm run build
    rsync -a --delete viz/web/build/ src/numereng/assets/viz_static/

# Check the packaged dashboard layout.
viz-packaged-smoke:
    cd viz/web && npm run test:packaged

# Check dependencies, architecture, packaged UI, and release files.
readiness:
    just deps-lint
    just arch-lint
    just viz-packaged-smoke
    test -f AGENTS.md
    test -f .python-version
    test -f justfile
    test -f docs/project/public-repo-boundary.md
    test -f docs/numerai/SYNC_POLICY.md
    test -f src/numereng/platform/remotes/profiles/.gitignore
    test -f src/numereng/platform/remotes/profiles/README.md
    find docs/project/runbooks -maxdepth 1 -type f | grep -q .

# Check exportable tracked content (everything outside .oss-exclude) for local artifacts, private paths, and secrets.
oss-preflight:
    #!/usr/bin/env bash
    set -euo pipefail
    echo "Running OSS preflight checks..."
    public=$(mktemp); trap 'rm -f "$public"' EXIT
    if [ -f .oss-exclude ]; then
        git ls-files | grep -vxF -f <(git ls-files -ci --exclude-from=.oss-exclude) > "$public" || true
    else
        git ls-files > "$public"
    fi
    fail() { echo "FAIL: $1"; echo "$2"; exit 1; }
    public_grep() { tr '\n' '\0' < "$public" | xargs -0 grep -nIE "$@" 2>/dev/null || true; }
    hits=$(grep '^src/numereng/features/allocation/custom_allocators/' "$public" | grep -v '/template_allocator.py$' || true)
    [ -z "$hits" ] || fail "private allocators are exportable:" "$hits"
    hits=$(git ls-files --others --exclude-standard | grep -E '^(docs/numerai/forum/|viz/.*\.pid$|.*__pycache__/|.*\.py[co]$)' || true)
    [ -z "$hits" ] || fail "non-ignored generated/local files detected:" "$hits"
    hits=$(grep -E '(^|/)(__pycache__/|\.mypy_cache/|\.pytest_cache/|\.ruff_cache/|.*\.py[co]$|docs/numerai/forum/|docs/numerai/community/numerai-council-of-elders/episodes/|docs/numerai/community/numerai-council-of-elders/shorts/|viz/.*\.pid$|docs/numerai/\.sync-meta\.json$)' "$public" || true)
    [ -z "$hits" ] || fail "generated/cache files are tracked:" "$hits"
    hits=$(grep -E '^src/numereng/platform/remotes/profiles/.*\.ya?ml$' "$public" || true)
    [ -z "$hits" ] || fail "real remote profile YAML files are tracked:" "$hits"
    hits=$(grep -E '(^|/)\.env(\..+)?$' "$public" | grep -Ev '(^|/)\.env\.example$' || true)
    [ -z "$hits" ] || fail ".env-style files are tracked and must remain local-only:" "$hits"
    hits=$(public_grep -e '/Users/[A-Za-z0-9._-]+/' -e '[A-Z]:\\\\Users\\\\[A-Za-z0-9._-]+\\\\' -e "\\b[A-Z][a-z]+'s PC\\b")
    [ -z "$hits" ] || fail "machine-specific absolute paths found in tracked text files:" "$hits"
    hits=$(public_grep -e 'AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}' -e 'gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{60,}' -e 'sk-[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z\-_]{35}' -e '-----BEGIN (RSA|EC|DSA|OPENSSH|PGP|PRIVATE) KEY-----')
    [ -z "$hits" ] || fail "high-confidence secret patterns found in tracked files:" "$hits"
    echo "PASS: OSS preflight checks passed."

# Run OSS preflight and the dependency vulnerability audit.
security:
    just oss-preflight
    uv run pip-audit --ignore-vuln CVE-2026-4539

# Build the numereng wheel.
build:
    uv build --package numereng --wheel --no-build-logs

# --------------------------------------------------------------------------- #
# Local runtime
# --------------------------------------------------------------------------- #

# Stop Numereng's owned dashboard/API processes.
kill:
    ./scripts/dev-stop.sh

# Start or reuse Numereng's dashboard/API at http://numereng.localhost:<web-port>.
dev:
    ./scripts/dev-start.sh

# Run security, readiness, and the default test suite.
ci:
    just security
    just readiness
    just test
