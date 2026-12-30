#!/usr/bin/env bash
# gen_docs.sh — regenerate her reference documentation from source.
#
# The two sides, documented the way each speaks:
#   Rust   — cargo doc renders the /// doc comments (the math side)
#            into docs/rust/
#   Python — pydoc renders the module docstrings (the words side)
#            into docs/python/<module>.html
#
# Generated docs live at root docs/ so GitHub Pages can serve them.
# Linux/ops man pages that generated API docs cannot cover stay
# under docs/man/.
#
# Python modules that refuse to import are skipped with a note —
# pydoc documents by importing, and some modules are not importable
# out of context.

set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=scripts/python-env.sh
. "$SCRIPT_DIR/python-env.sh"
cd "$REPO_ROOT"

DOCS="docs"
RUST_OUT="target/doc"
PY_OUT="$DOCS/python"

echo "==> Rust: cargo doc --no-deps --document-private-items"
cargo doc --no-deps --document-private-items 2>&1 | tail -3
rm -rf "$DOCS/rust"
mkdir -p "$DOCS"
cp -r "$RUST_OUT" "$DOCS/rust"

VENV_PY="${VENV_PY:-$(genesis_venv_python "$REPO_ROOT")}"
[ -x "$VENV_PY" ] || VENV_PY=python3
VENV_PY="$(readlink -f "$VENV_PY")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

echo "==> Python: pydoc -> $PY_OUT"
rm -rf "$PY_OUT"
mkdir -p "$PY_OUT"
# Every .py under the three worlds (plus the top-level eval/ harness)
# becomes a dotted module name. __init__.py documents its package,
# __main__.py is skipped.
cd "$PY_OUT"
find ../../Self_World/Python ../../Inner_World/Python ../../Outer_World/Python ../../eval \
    -name '__pycache__' -prune -o -name '*.py' -print \
    | sed -E -e 's,\.\./\.\./eval/,eval/,' \
          -e 's,.*(Self_World|Inner_World|Outer_World)/Python/,\1.Python/,' \
          -e 's/\.py$//' -e 's|/|.|g' -e 's/\.__init__$//' -e '/__main__$/d' \
    | sort -u \
    | xargs -P"$(nproc)" -I{} sh -c \
        'timeout 15 "'"$VENV_PY"'" -m pydoc -w "{}" 2>/dev/null \
            || echo "SKIP {}"' \
    | sort | uniq -c
cd - >/dev/null

echo "==> done"
echo "    Rust:   $DOCS/rust/genesis/index.html"
echo "    Python: $PY_OUT/ ($(ls "$PY_OUT" | wc -l) modules)"
