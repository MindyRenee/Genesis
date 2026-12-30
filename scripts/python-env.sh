#!/usr/bin/env bash
# python-env.sh — one definition of where her Python environment lives.
#
# Source this file; do not execute it. The checkout's .venv is the
# canonical environment for development, tests, and the service. Every
# script resolves it through these functions instead of keeping its own
# copy of the path and fallback rules.

# Print the checkout venv directory for a repository root.
genesis_venv_dir() {
    local root="${1:?repository root required}"
    printf '%s\n' "$root/.venv"
}

# Print the checkout venv's Python interpreter path.
genesis_venv_python() {
    local root="${1:?repository root required}"
    printf '%s\n' "$(genesis_venv_dir "$root")/bin/python"
}

# Print the interpreter a script should use: GENESIS_PYTHON if set,
# else the checkout venv, else PATH's python3. The path is returned
# even when it is missing; callers that need an executable check it.
genesis_python() {
    local root="${1:?repository root required}"
    if [ -n "${GENESIS_PYTHON:-}" ]; then
        printf '%s\n' "$GENESIS_PYTHON"
    elif [ -x "$(genesis_venv_python "$root")" ]; then
        genesis_venv_python "$root"
    else
        printf '%s\n' python3
    fi
}

# Ensure the checkout venv exists and has pip. Idempotent: an existing
# healthy venv is left unchanged, a missing venv is created with the
# host's system packages visible, and a venv without pip is seeded.
genesis_ensure_venv() {
    local root="${1:?repository root required}"
    local venv py
    venv="$(genesis_venv_dir "$root")"
    py="$venv/bin/python"

    if [ ! -x "$py" ]; then
        printf '[genesis] Creating venv at %s\n' "$venv" >&2
        python3 -m venv --system-site-packages "$venv"
    fi

    if ! "$py" -m pip --version >/dev/null 2>&1; then
        printf '[genesis] Installing pip into %s\n' "$venv" >&2
        "$py" -m ensurepip --upgrade
    fi

    if ! "$py" -m pip --version >/dev/null 2>&1; then
        printf '[genesis] pip is missing in %s\n' "$venv" >&2
        return 1
    fi
}
