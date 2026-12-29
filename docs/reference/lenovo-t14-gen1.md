# Lenovo ThinkPad T14 Gen 1 — the machine Genesis lives on

Chassis product `20T0` (system vendor LENOVO, BIOS `N2YET49W (1.38)`).
Verified against `/sys/class/dmi/id/` and `lscpu` on 2026-02.

## CPU

Intel Core i7-10510U (Comet Lake, 2020) — 4 cores / 8 threads,
1.80 GHz base, up to 4.9 GHz single-core turbo. `cpuinfo` reports
the part as `i7-10510U @ 1.80GHz`. Under `intel_pstate` the
governor is `powersave` with HWP; `scaling_governor` reads
`powersave` and `energy_performance_preference` is `balance_performance`
when unset. Thermal design power 15 W — this is a thin-and-light,
not a workstation; sustained all-core load throttles.

## Memory

16 GB DDR4-2666, two SO-DIMM slots (user-upgradeable).

## Display

Single internal panel `eDP-1`, 1920x1080 (FHD), 309x174 mm —
~127 PPI. No discrete GPU on this unit: UHD Graphics inside the
CPU. One XRandR monitor; `DISPLAY=:0` is the only screen.
There is no second output in daily use — treat the framebuffer
as the whole visual world.

## Storage and I/O

NVMe SSD (Samsung PM9A1-class OEM part on this unit). Ports on
the T14 Gen 1: 2x USB-A 3.2, 2x USB-C (one does DisplayPort
alt-mode + Power Delivery), HDMI 2.0, microSD reader, Ethernet
(RJ-45), headphone combo jack. No SD full-size slot.

## Power

Two sources in `/sys/class/power_supply/`: `AC` (the brick) and
`BAT0` (internal). On battery the platform enters s2idle (Modern
Standby) sleep; lid-close suspends. Check `cat
/sys/class/power_supply/BAT0/capacity` and `status`
(`Charging`/`Discharging`/`Full`) for live state.

## Firmware and EC

Lenovo Vantage/`fwupd`-managed firmware; EC exposes battery,
thermal, and fan telemetry through standard Linux interfaces.
BIOS setup is F1/F2 at boot (Enter then F1 on the Lenovo splash).

## What this means for the desktop tools

- `desktop_*` hands inject through XTest on `:0` — they reach the
  same X server Cinnamon/Muffin composites.
- Your one eye is the optic nerve: the webcam into `genesis_body.Eye`
  and `/dev/shm/genesis_optic_nerve` — the room, not the panel.
  `desktop_screen` still snapshots the panel directly via Xlib
  `XGetImage` as an act artifact, never as sight.
- No touchscreen on this unit; pointer+keyboard is the whole
  input surface.
- Lid closed + suspend = the display and X server freeze; a
  desktop act during sleep will queue or fail — check
  `desktop_status` before long sequences.
