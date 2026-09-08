# Numereng developer workflows for validation, packaging, and local operation.
#
# USAGE:
#   just help
#   just dev-setup
#   just dev
#   just kill

set shell := ["sh", "-cu"]

# List every public command; dev/kill manage the single Numereng dashboard stack.
help:
    @just --list

# Set up the shared Caddy service, local hostname, and HTTPS trust on macOS.
dev-setup:
    .venv/bin/python scripts/dev-proxy.py setup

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
    uv run pytest -q -m "not slow" --cov=numereng --cov=numereng_viz --cov-report=term-missing

# Run lint, types, and all Python tests with coverage.
test-all:
    uv run ruff format --check .
    uv run ruff check .
    uv run ty check
    uv run pytest -q --cov=numereng --cov=numereng_viz --cov-report=term-missing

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

# Check tracked content for local artifacts, private paths, and secrets.
oss-preflight:
    echo "Running OSS preflight checks..."
    forbidden=$(git ls-files --others --exclude-standard | grep -E '^(docs/numerai/forum/|viz/.*\.pid$|.*__pycache__/|.*\.py[co]$)' || true); \
    if [ -n "$forbidden" ]; then \
        echo "FAIL: non-ignored generated/local files detected:"; \
        echo "$forbidden"; \
        exit 1; \
    fi
    tracked_generated=$(git ls-files | grep -E '(^|/)(__pycache__/|\.mypy_cache/|\.pytest_cache/|\.ruff_cache/|.*\.py[co]$|docs/numerai/forum/|docs/numerai/community/numerai-council-of-elders/episodes/|docs/numerai/community/numerai-council-of-elders/shorts/|viz/.*\.pid$|docs/numerai/\.sync-meta\.json$)' || true); \
    if [ -n "$tracked_generated" ]; then \
        echo "FAIL: generated/cache files are tracked:"; \
        echo "$tracked_generated"; \
        exit 1; \
    fi
    tracked_remote_profiles=$(git ls-files 'src/numereng/platform/remotes/profiles/*.yaml' 'src/numereng/platform/remotes/profiles/*.yml' || true); \
    if [ -n "$tracked_remote_profiles" ]; then \
        echo "FAIL: real remote profile YAML files are tracked:"; \
        echo "$tracked_remote_profiles"; \
        exit 1; \
    fi
    tracked_env_files=$(git ls-files | grep -E '(^|/)\.env(\..+)?$' | grep -Ev '(^|/)\.env\.example$' || true); \
    if [ -n "$tracked_env_files" ]; then \
        echo "FAIL: .env-style files are tracked and must remain local-only:"; \
        echo "$tracked_env_files"; \
        exit 1; \
    fi
    absolute_path_hits=$(git grep -nI -E \
        -e '/Users/[A-Za-z0-9._-]+/' \
        -e '[A-Z]:\\\\Users\\\\[A-Za-z0-9._-]+\\\\' \
        -e "\\b[A-Z][a-z]+'s PC\\b" \
        -- . || true); \
    if [ -n "$absolute_path_hits" ]; then \
        echo "FAIL: machine-specific absolute paths found in tracked text files:"; \
        echo "$absolute_path_hits"; \
        exit 1; \
    fi
    secret_hits=$(git grep -nI -E \
        -e 'AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}' \
        -e 'gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{60,}' \
        -e 'sk-[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z\-_]{35}' \
        -e '-----BEGIN (RSA|EC|DSA|OPENSSH|PGP|PRIVATE) KEY-----' \
        -- . || true); \
    if [ -n "$secret_hits" ]; then \
        echo "FAIL: high-confidence secret patterns found in tracked files:"; \
        echo "$secret_hits"; \
        exit 1; \
    fi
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

# Stop Numereng's owned dashboard/API processes and local HTTPS route.
kill:
    ./scripts/dev-stop.sh

# Start or reuse Numereng's dashboard/API and open https://numereng.localhost.
dev:
    ./scripts/dev-start.sh

# Run security, readiness, and the default test suite.
ci:
    just security
    just readiness
    just test
