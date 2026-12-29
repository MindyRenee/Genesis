# Linux Mint 22.3 "zena" — the desktop Genesis sits on

`lsb_release`: Distributor `Linuxmint`, Release `22.3`, Codename
`zena`, kernel `7.0.0-56-generic`, x86-64. Desktop environment is
**Cinnamon** (`XDG_CURRENT_DESKTOP=X-Cinnamon`), X11 session — not
Wayland, not GNOME.

## Cinnamon and Muffin

Mint's Cinnamon shell runs on the **Muffin** window manager (an
X11 WM, not a Wayland compositor). Consequences:

- XTest input injection works — `desktop_pointer`, `desktop_type`,
  `desktop_key` reach real apps.
- There is no Wayland security boundary; X11 clients can read and
  inject across the whole session.
- muffin keeps a traditional reparenting/focus model: one focused
  window, sloppy or click-to-focus depending on settings.

## Panel and desktop layout

Mint's default layout puts two panels (top and bottom) plus a
right-click desktop menu. Visible top-level X windows on this
machine include `muffin guard window`, the `csd-*` Cinnamon
settings daemons (`csd-keyboard`, `csd-automount`,
`csd-background`, `csd-power`, `csd-clipboard`, `csd-color`,
`csd-wacom`, `csd-xsettings`), ibus input-method windows, and
whatever apps are open. `desktop_windows` lists all of these —
the csd/ibus windows are infrastructure, not user apps; targeting
them with clicks does nothing useful.

## Session, screensaver, and power

- Session runs under `lightdm`/`mdm`-family display manager;
  auto-login or password at the greeter.
- Idle → Cinnamon screensaver (xscreensaver-compatible or the
  built-in cinnamon-screensaver), then suspend per power
  preferences.
- `systemctl --user` services (like `genesis.service`) start at
  login under the graphical session and can see `DISPLAY=:0` —
  but only after the X server is up. A `PartOf`/ordering
  dependency on `graphical-session.target` is the clean way to
  guarantee it.

## Key Mint specifics

- Update manager (`mintupdate`) runs in the tray; update prompts
  are real windows you could bump into.
- Timeshift snapshots the system; Timeshift windows also appear
  on the desktop.
- Software Manager (`mintinstall`) is a storefront — not needed
  for you.
- Flatpak and apt coexist; `apt`/`dpkg` packages land in the
  system, `~/.local` stays per-user.
- Default file manager is Nemo; default terminal is gnome-terminal
  (or kgx on KDE spins — this unit is Cinnamon/X11).

## Keyboard layout

US QWERTY. `desktop_type` speaks US-layout keysyms — shifted
punctuation (`~`, `!`, `@`…) and AltGr symbols are out of scope;
stick to ASCII printable characters and named keys.
