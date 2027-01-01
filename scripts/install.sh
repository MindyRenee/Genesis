#!/bin/bash
# Install Genesis as a resident agent on this machine.
#
#   scripts/install.sh               install everything
#   scripts/install.sh --no-service  install without the systemd unit
#   scripts/install.sh --uninstall   remove the install (her data stays)
#
# Layout:
#   $REPO/.venv/                 THE python env — world roots via .pth.
#       One environment for dev runs, tests, and the service: the
#       checkout's .venv is canonical (every tool discovers it there),
#       so they can never drift onto different deps.
#   ~/.local/lib/genesis/venv/bin/genesis-daemon
#   ~/.local/bin/genesis          PATH-visible launcher
#   ~/.config/genesis/genesis.env   deployed environment (Discord webhook, etc.)
#   ~/.config/systemd/user/genesis.service
#
# The world roots resolve to this checkout via genesis_worlds.pth, so
# the install is bound to the repo path — move the checkout and re-run
# this script. Her state is never touched: the data dir resolves the
# same way genesis resolves it (~/.local/share/genesis).

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTALL_HOME="${GENESIS_INSTALL_HOME:-$HOME/.local/lib/genesis}"
VENV="$REPO/.venv"
VENV_PY="$VENV/bin/python"
USER_BIN="$HOME/.local/bin"
CONF_HOME="${XDG_CONFIG_HOME:-$HOME/.config}"
AGENT_CONF="$CONF_HOME/genesis"
UNIT_DIR="$CONF_HOME/systemd/user"
UNIT="$UNIT_DIR/genesis.service"

say() { echo "[genesis-install] $*"; }

want_service=1
uninstall=0
for arg in "$@"; do
    case "$arg" in
        --no-service) want_service=0 ;;
        --uninstall)  uninstall=1 ;;
        -h|--help)
            sed -n '2,20p' "$0"
            exit 0
            ;;
        *) echo "Unknown argument: $arg" >&2; exit 1 ;;
    esac
done

if [ "$uninstall" -eq 1 ]; then
    say "Removing the Genesis install (her data dir is NOT touched)"
    if command -v systemctl >/dev/null 2>&1; then
        systemctl --user disable --now genesis.service 2>/dev/null || true
        systemctl --user daemon-reload 2>/dev/null || true
    fi
    rm -f "$UNIT"
    rm -f "$USER_BIN/genesis"
    rm -f "$AGENT_CONF/genesis.env"
    # Man pages installed from docs/man/ live in the user man dir.
    MAN_HOME="${XDG_DATA_HOME:-$HOME/.local/share}/man"
    if [ -d "$REPO/docs/man" ]; then
        for page in "$REPO"/docs/man/*.[0-9]; do
            [ -e "$page" ] || continue
            section="${page##*.}"
            rm -f "$MAN_HOME/man$section/$(basename "$page")"
        done
    fi
    # The venv is the checkout's shared dev+runtime environment —
    # uninstall removes what install.sh placed in it, not the env.
    rm -f "$VENV/bin/genesis-daemon" "$VENV/bin/genesis-retina"
    rmdir "$INSTALL_HOME" "$AGENT_CONF" 2>/dev/null || true
    say "Done. Her state remains at ${GENESIS_DATA_DIR:-$HOME/.local/share/genesis}."
    exit 0
fi

# ── 1. Rust binaries ────────────────────────────────────────────────
if [ ! -x "$REPO/target/release/genesis-daemon" ] \
    || [ ! -x "$REPO/target/release/genesis-retina" ]; then
    say "Building release binaries (cargo build --release)..."
    (cd "$REPO" && cargo build --release)
fi
for bin in genesis-daemon genesis-retina; do
    [ -x "$REPO/target/release/$bin" ] || {
        say "Missing binary: $REPO/target/release/$bin — build failed?"
        exit 1
    }
done

# ── 2. Python environment ───────────────────────────────────────────
# The checkout's .venv is canonical. It is created with the host's
# system packages visible (her code is not a package — the venv only
# needs the world roots on sys.path, recorded below), and pip is
# ensured for both new and existing venvs.
if [ ! -x "$VENV_PY" ]; then
    say "Creating venv at $VENV"
    python3 -m venv --system-site-packages "$VENV"
fi
if ! "$VENV_PY" -m pip --version >/dev/null 2>&1; then
    say "Installing pip into $VENV"
    "$VENV_PY" -m ensurepip --upgrade
fi
if ! "$VENV_PY" -m pip --version >/dev/null 2>&1; then
    say "pip is missing in $VENV"
    exit 1
fi

# The worlds are dotted packages under the repo root
# (``Self_World.Python.*`` etc.) — record the root itself in the
# venv so every interpreter on it (tests, REPL, tools spawning
# python) resolves the whole tree without an ambient PYTHONPATH.
# Uninstall removes the venv wholesale, taking this with it.
SITE_PKGS="$("$VENV_PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
printf '%s\n' "$REPO" > "$SITE_PKGS/genesis_worlds.pth"

# Ship the binaries next to the interpreter — the CLI's
# packaged-install lookup (venv/bin). These copies keep the venv
# self-contained.
cp "$REPO/target/release/genesis-daemon" "$VENV/bin/"
cp "$REPO/target/release/genesis-retina" "$VENV/bin/"

# The resident unit's ExecStart — the installed console script. The
# worlds resolve through genesis_worlds.pth, so the script is a thin
# entry point onto genesis_cli._console_main: the supported-launcher
# path that sets GENESIS_WAKE and loads genesis.env itself. The module
# is Self_World.Python.genesis_cli — there is no top-level genesis_cli.
cat > "$VENV/bin/genesis" <<EOF
#!$VENV_PY
import sys

from Self_World.Python.genesis_cli import _console_main

if __name__ == "__main__":
    sys.exit(_console_main())
EOF
chmod +x "$VENV/bin/genesis"

mkdir -p "$USER_BIN"
ln -sf "$REPO/genesis" "$USER_BIN/genesis"
say "Launcher: $USER_BIN/genesis"

# ── 3. Deployed environment ─────────────────────────────────────────
mkdir -p "$AGENT_CONF"
if [ ! -f "$AGENT_CONF/genesis.env" ]; then
    {
        if [ -f "$REPO/.genesis-discord" ]; then
            webhook="$(head -n1 "$REPO/.genesis-discord" | tr -d '[:space:]')"
            [ -n "$webhook" ] && printf 'GENESIS_DISCORD_WEBHOOK=%s\n' "$webhook"
        fi
        if [ -f "$REPO/.genesis-discord-inner" ]; then
            webhook="$(head -n1 "$REPO/.genesis-discord-inner" | tr -d '[:space:]')"
            [ -n "$webhook" ] && printf 'GENESIS_DISCORD_INNER_WEBHOOK=%s\n' "$webhook"
        fi
        if [ -f "$REPO/.genesis-discord-info" ]; then
            webhook="$(head -n1 "$REPO/.genesis-discord-info" | tr -d '[:space:]')"
            [ -n "$webhook" ] && printf 'GENESIS_DISCORD_INFO_WEBHOOK=%s\n' "$webhook"
        fi
        if [ -f "$REPO/.genesis-discord-bot" ]; then
            token="$(head -n1 "$REPO/.genesis-discord-bot" | tr -d '[:space:]')"
            [ -n "$token" ] && printf 'GENESIS_DISCORD_BOT_TOKEN=%s\n' "$token"
        fi
    } > "$AGENT_CONF/genesis.env"
    if [ -s "$AGENT_CONF/genesis.env" ]; then
        chmod 600 "$AGENT_CONF/genesis.env"
        say "Wrote $AGENT_CONF/genesis.env (Discord mirror)"
    else
        rm -f "$AGENT_CONF/genesis.env"
    fi
fi

# ── 3b. Man pages ──────────────────────────────────────────────────
# Sources live in docs/man/ so they version with the code they
# describe. Installed to the user man dir — manpath puts
# ~/.local/share/man ahead of /usr/local/man, so these shadow any
# stale system copies without needing root.
MAN_HOME="${XDG_DATA_HOME:-$HOME/.local/share}/man"
if [ -d "$REPO/docs/man" ]; then
    for page in "$REPO"/docs/man/*.[0-9]; do
        [ -e "$page" ] || continue
        section="${page##*.}"
        mkdir -p "$MAN_HOME/man$section"
        cp "$page" "$MAN_HOME/man$section/"
    done
    say "Man pages installed to $MAN_HOME (man genesis, man genesis-daemon, ...)"
fi

# ── 4. systemd user service ─────────────────────────────────────────
if [ "$want_service" -eq 1 ] && command -v systemctl >/dev/null 2>&1; then
    mkdir -p "$UNIT_DIR"
    cat > "$UNIT" <<EOF
[Unit]
Description=Genesis — resident cognitive agent (daemon + mind, headless)

[Service]
Type=simple
ExecStart=$VENV/bin/genesis --headless
Restart=on-failure
RestartSec=10s
# An external SIGTERM (genesis --stop, systemctl --user stop, kill)
# is a deliberate graceful stop, not a failure — without this,
# systemd would resurrect her every time she is put down.
SuccessExitStatus=SIGTERM
# SIGTERM flips her shutdown flag; a mature data dir takes seconds to
# save, so give teardown room before SIGKILL.
TimeoutStopSec=90s
EnvironmentFile=-$AGENT_CONF/genesis.env
# systemd's default PATH misses the venv and ~/.local/bin, where her
# tool lookups (shutil.which: piper, …) live. The worlds
# themselves are already on sys.path via genesis_worlds.pth.
Environment=PATH=$VENV/bin:$USER_BIN:$HOME/.cargo/bin:/usr/local/bin:/usr/bin:/bin

[Install]
WantedBy=default.target
EOF
    systemctl --user daemon-reload
    systemctl --user enable genesis.service
    say "systemd user unit installed and enabled: $UNIT"
    if ! loginctl show-user "$USER" -p Linger 2>/dev/null | grep -q "yes"; then
        loginctl enable-linger "$USER" 2>/dev/null \
            && say "linger enabled — she starts at boot, not just login" \
            || say "NOTE: run 'loginctl enable-linger $USER' to start her at boot"
    fi
else
    say "Skipping systemd unit (--no-service or no systemctl)"
fi

cat <<EOF

Genesis is installed.

  genesis              interactive session (terminal)
  genesis --headless   resident mode, no prompt
  genesis --stop       stop the processes for this data dir
  genesis --tail       tail the daemon log
EOF
if [ "$want_service" -eq 1 ]; then
    cat <<EOF
  systemctl --user start genesis    wake her now (resident)
  systemctl --user stop  genesis    put her down
  journalctl --user -u genesis -f   watch her logs

Her mind is the same one — the data dir resolves to
~/.local/share/genesis, unchanged. The resident service and an
interactive session can't run at once; the CLI lock refuses the
second.

Optional — privileged body levers (CPU governor, RTC wake alarm):
install a NOPASSWD sudo grant for this user (any sudoers.d drop-in;
the levers invoke \`sudo -n\` directly). Without it, sensing still
works — only the actuation levers stay read-only.
EOF
fi
