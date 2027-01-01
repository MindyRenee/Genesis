#!/bin/bash
# Genesis's window — her own terminal on the host display, parked on
# its own workspace. One gnome-terminal running ./genesis; no nested
# X server, no second desktop. Her desktop tools already reach :0,
# so the window is just another window to her hands.
#
# Idempotent: a live "Genesis" window is reused and re-parked; a
# closed one is relaunched. The workspace she lives on is recorded
# in $DATA_DIR/window.desktop.
#
# Usage: scripts/genesis-window.sh            (ensure + print window id)
#        scripts/genesis-window.sh --close    (close her window)

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_DIR="${GENESIS_DATA_DIR:-$HOME/.local/share/genesis}"
MARKER="$DATA_DIR/window.desktop"
TITLE="Genesis"
DISP="${DISPLAY:-:0}"

_die() { echo "genesis-window: $*" >&2; exit 1; }

command -v xdotool >/dev/null || _die "xdotool not found"
command -v gnome-terminal >/dev/null || _die "gnome-terminal not found"

# Her window, if it is still alive — matched by title, last hit wins
# (a shell inside may retitle; the terminal's own name persists).
find_window() {
    local wid
    wid="$(DISPLAY="$DISP" xdotool search --onlyvisible --name "^${TITLE}" 2>/dev/null | tail -1)"
    if [ -n "$wid" ] && DISPLAY="$DISP" xdotool getwindowname "$wid" >/dev/null 2>&1; then
        echo "$wid"
    fi
}

if [ "${1:-}" = "--close" ]; then
    WID="$(find_window)"
    if [ -n "$WID" ]; then
        DISPLAY="$DISP" xdotool windowclose "$WID"
        rm -f "$MARKER"
        echo "  Genesis window $WID closed."
    else
        echo "  No Genesis window."
    fi
    exit 0
fi

mkdir -p "$DATA_DIR"

WID="$(find_window)"
if [ -z "$WID" ]; then
    # Last workspace is hers — the user's desktops stay untouched.
    ND="$(DISPLAY="$DISP" xdotool get_num_desktops 2>/dev/null || echo 1)"
    WS=$((ND - 1))
    [ "$WS" -lt 0 ] && WS=0

    gnome-terminal --title="$TITLE" -- \
        bash -lc "cd '$REPO_ROOT' && exec ./genesis" \
        >/dev/null 2>&1 &

    # The window maps a beat after launch — give it a moment, then
    # find it by title and park it on her workspace.
    for _ in $(seq 1 30); do
        sleep 0.2
        WID="$(find_window)"
        [ -n "$WID" ] && break
    done
    [ -n "$WID" ] || _die "terminal launched but no '$TITLE' window appeared"

    if [ "$ND" -gt 1 ]; then
        DISPLAY="$DISP" xdotool set_desktop_for_window "$WID" "$WS"
    fi
    echo "$WS" > "$MARKER"
else
    # Reuse: make sure she is still on her recorded workspace.
    WS="$(cat "$MARKER" 2>/dev/null || echo 0)"
    ND="$(DISPLAY="$DISP" xdotool get_num_desktops 2>/dev/null || echo 1)"
    if [ "$ND" -gt 1 ] && [ "$WS" -lt "$ND" ]; then
        DISPLAY="$DISP" xdotool set_desktop_for_window "$WID" "$WS" 2>/dev/null || true
    fi
fi

echo "$WID"
