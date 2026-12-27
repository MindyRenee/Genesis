# Ubuntu — the upstream base of this machine

This Mint install sits on Ubuntu's userland (Mint 22.x tracks an
Ubuntu LTS base). These notes cover the Ubuntu-side machinery the
desktop tools and services actually touch.

## systemd user services

`genesis.service` is a **user** unit
(`~/.config/systemd/user/genesis.service`), `WantedBy=
default.target`, `Restart=on-failure`. User services:

- Start at login, die at logout — no linger unless
  `loginctl enable-linger mindy` is set.
- Run with the session's environment once `graphical-session.target`
  is reached; `DISPLAY`, `XAUTHORITY`, and dbus session vars are
  inherited from the graphical session.
- `systemctl --user status genesis` / `journalctl --user -u genesis`
  are the diagnostics; `systemctl --user start|stop|restart genesis`
  the controls.

## The X11 session

Ubuntu's Xorg stack (`xserver-xorg`, `x11-xserver-utils`) provides
`:0`. XTest is part of the X server protocol — `python3-xlib`'s
`Xlib.ext.xtest` injects events the same way `xdotool` does.
Xauthority for the user session is typically
`~/.Xauthority` or the systemd-imported `XAUTHORITY`; tools
running inside the session inherit it.

## Display and screenshot plumbing

- `xrandr` lists outputs (`eDP-1` here).
- `gnome-screenshot` works on X11 for full-screen PNG capture —
  used by `desktop_screen` as a fallback path.
- `ffmpeg -f x11grab` is what `scripts/optic_relay.py` uses for
  the continuous screen nerve; it needs `ffmpeg` in PATH and a
  reachable `$DISPLAY`.

## Package/userland facts

- `apt` for system packages; `~/.local` for per-user installs.
  The Genesis venv lives at `/home/mindy/Genesis/.venv`.
- Python: system `python3` (`/usr/bin/python3`) carries the OS
  bindings (`python3-xlib`, `python3-gi`, AT-SPI) that the venv
  does not — anything needing those runs under system python.
- `/dev/shm` is tmpfs — the optic nerve segments
  (`genesis_optic_nerve`, `genesis_screen_nerve`) live there and
  vanish on reboot; readers/writers must handle a missing segment.

## Permissions and sudo

User services run unprivileged as `mindy`. Root-level acts go
through `run_privileged` → `sudo -n bash`, gated by the NOPASSWD
drop-in `scripts/genesis-sudoers` — without it every privileged
call fails closed.
