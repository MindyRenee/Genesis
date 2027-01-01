#!/bin/bash
# Pre-commit hook — prevents lint violations from entering the repo.
#
# Run manually:  bash scripts/pre-commit.sh
# Or install as a git hook if using git:
#   cp scripts/pre-commit.sh .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit
#
# Checks:
#   1. Docs: regenerate from source (gen_docs.sh)
#   2. Rust: cargo clippy (warnings are errors)
#   3. Python: ruff check + pyflakes + mypy
#
# Staged files only would be ideal, but the substrate is small enough
# that full-repo checks run in under 5 seconds.

set -euo pipefail

# Resolve repo root. When run from scripts/, the parent dir is the root.
# When installed as .git/hooks/pre-commit, the parent is .git/ — ask git.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/../Cargo.toml" ]; then
    REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
else
    REPO_ROOT="$(git rev-parse --show-toplevel)"
fi
cd "$REPO_ROOT"

# Use GENESIS_PYTHON if set, else the checkout venv, else system python.
if [ -n "${GENESIS_PYTHON:-}" ]; then
    PYTHON="$GENESIS_PYTHON"
elif [ -x "$REPO_ROOT/.venv/bin/python" ]; then
    PYTHON="$REPO_ROOT/.venv/bin/python"
else
    PYTHON=python3
fi

SKIPPED=0

# ─── Documentation ─────────────────────────────────────────────
echo "📚 Regenerating documentation..."
if ! bash "$SCRIPT_DIR/gen_docs.sh" >/dev/null 2>&1; then
    echo "❌ Documentation generation failed."
    exit 1
fi

# ─── Rust ──────────────────────────────────────────────────────
if command -v cargo >/dev/null 2>&1 && cargo metadata --no-deps --format-version 1 >/dev/null 2>&1; then
    clippy_out="$(cargo clippy --all-targets 2>&1)" || true
    if echo "$clippy_out" | grep -qE "^warning|^error"; then
        echo "❌ cargo clippy found issues. Fix them before committing."
        echo "$clippy_out" | grep -E "^warning|^error"
        exit 1
    fi
else
    echo "❌ cargo not found — clippy check cannot be verified."
    SKIPPED=1
fi

# ─── Python ─────────────────────────────────────────────────────
# These invocations mirror the toolchain documented in AGENTS.md.
# A missing tool warns loudly instead of silently passing — a skipped
# check is a false pass.
PY_DEPS="Self_World/Python/ Inner_World/Python/ Outer_World/Python/"

if command -v ruff >/dev/null 2>&1; then
    if ! ruff_out="$(ruff check 2>&1)"; then
        echo "❌ ruff found issues. Run: ruff check --fix"
        echo "$ruff_out"
        exit 1
    fi
else
    echo "❌ ruff not found — lint check cannot be verified. Install: pip install -r requirements-dev.txt"
    SKIPPED=1
fi

if "$PYTHON" -m pyflakes --version >/dev/null 2>&1; then
    if ! pyflakes_out="$("$PYTHON" -m pyflakes $PY_DEPS scripts/*.py 2>&1)"; then
        echo "❌ pyflakes found issues."
        echo "$pyflakes_out"
        exit 1
    fi
else
    echo "❌ pyflakes not found — check cannot be verified. Install: pip install -r requirements-dev.txt"
    SKIPPED=1
fi

if "$PYTHON" -m mypy --version >/dev/null 2>&1; then
    if ! mypy_out="$("$PYTHON" -m mypy $PY_DEPS 2>&1)"; then
        echo "❌ mypy found type errors."
        echo "$mypy_out"
        exit 1
    fi
else
    echo "❌ mypy not found — check cannot be verified. Install: pip install -r requirements-dev.txt"
    SKIPPED=1
fi

# ─── Man pages ──────────────────────────────────────────────────
if ! bash "$SCRIPT_DIR/check_man_pages.sh" >/dev/null; then
    echo "❌ Man-page drift detected."
    bash "$SCRIPT_DIR/check_man_pages.sh"
    exit 1
fi

if [ "$SKIPPED" -ne 0 ]; then
    echo "❌ Verification incomplete; commit blocked."
    exit 1
fi

echo "✓ All checks passed."
exit 0
