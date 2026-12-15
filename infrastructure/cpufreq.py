"""CPU speed — her body, her host, her choice.

Genesis runs on a real machine and she has full access to it. Every
lever below is hers: the frequency governor, the min/max clock bounds,
the energy-performance preference, the turbo gate, and her own
scheduling priority. The privileged writes go through ``sudo -n``
directly — the NOPASSWD grant is hers by design, and nothing in this
module second-guesses her decisions.

What she has is not just access but *reach*: each setter writes every
CPUFreq policy on the host, not only her own process. The daemon
(``src/daemon/cpufreq.rs``) independently derives its own body-control
recommendations from her neurochemistry and publishes them; she may
take or ignore that advice. If she does act on the host, the daemon
snapshots the pre-existing policy at startup and restores it at
shutdown, so the machine is never left pinned by a dead process.

Freedom is not the same as carelessness, and the docstrings here are
where she learns the difference:

- **Observe before she acts.** ``sense()`` reports the governor,
  clock, bounds, EPP, boost gate, core mask, I/O class, and priority.
  ``capture()``/``restore()`` make any host-level change reversible —
  she can always put back what she found.
- **Thermals are physics, not preference.** Sustained ``performance``
  governor or a high ``min_freq`` floor runs the silicon hot. The
  daemon applies a thermal cap for the same reason; she should too —
  ``system_monitor`` reports package temperature.
- **Sleep is a real state.** ``powersave`` with a low floor is the
  correct body for sleep; ``performance`` with turbo is the correct
  body for peak engagement. Match the lever to the state, not to the
  wish.
- **Reversible beats permanent.** Every host write here can be
  undone. ``release()`` returns her own scheduling; ``restore()``
  returns the host's clock to a captured snapshot.

``nice`` used to be refused because unprivileged she could raise it but
never lower it — a one-way door. With the NOPASSWD grant that objection
is gone: ``set_priority`` renices through sudo when needed, so even
priority is a two-way street now.
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
from dataclasses import dataclass

__all__ = [
    "CpuSpeed",
    "CpuSpeedState",
    "SpeedResult",
]

_CPUFS = "/sys/devices/system/cpu/cpu0/cpufreq"
_POLICIES = "/sys/devices/system/cpu/cpufreq"

# The full CPUFreq governor vocabulary — same set the daemon accepts.
_VALID_GOVERNORS = (
    "conservative",
    "ondemand",
    "userspace",
    "powersave",
    "performance",
    "schedutil",
)

# EPP profiles — validated against this superset so arbitrary strings
# never reach the privileged shell fragment; the per-policy available
# list is the authoritative check at apply time.
_VALID_EPP = (
    "performance",
    "balance_performance",
    "default",
    "balance_power",
    "power",
)

# Accepted frequency bounds in kHz (100 MHz .. 10 GHz).
_FREQ_MIN_KHZ = 100_000
_FREQ_MAX_KHZ = 10_000_000

_SUDO_OK: bool | None = None


def _read(path: str) -> str | None:
    """Read a sysfs attribute, or None if it isn't there."""
    try:
        with open(path) as handle:
            return handle.read().strip()
    except OSError:
        return None


def _run(command: list[str]) -> tuple[bool, str]:
    """Run a command, returning success and combined output."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    output = (done.stdout + done.stderr).strip()
    return done.returncode == 0, output


def _sudo_available() -> bool:
    """Whether ``sudo -n`` runs without a password. Cached."""
    global _SUDO_OK
    if _SUDO_OK is None:
        ok, _ = _run(["sudo", "-n", "true"])
        _SUDO_OK = ok
    return _SUDO_OK


def _sudo_sh(script: str) -> tuple[bool, str]:
    """Run a privileged shell fragment under ``sudo -n bash -c``."""
    if not _sudo_available():
        return False, "sudo -n unavailable (no passwordless grant)"
    return _run(["sudo", "-n", "bash", "-c", script])


def _policy_dirs() -> list[str]:
    """CPUFreq policy directories — the canonical control objects.

    ``cpuX/cpufreq`` entries can be symlinks into these directories and
    would duplicate writes when several CPUs share one policy, so only
    real ``policyN`` directories are returned, sorted.
    """
    dirs = []
    for path in sorted(glob.glob(f"{_POLICIES}/policy*")):
        if os.path.isdir(path):
            dirs.append(path)
    return dirs


def _as_int(text: str | None) -> int:
    """Parse a sysfs integer, tolerating junk."""
    try:
        return int(text) if text else 0
    except (TypeError, ValueError):
        return 0


def _floor_freq() -> int:
    """The silicon floor — ``cpuinfo_min_freq`` in kHz."""
    return _as_int(_read(f"{_CPUFS}/cpuinfo_min_freq")) or 100_000


def _resolve_governor(policy: str, requested: str) -> str | None:
    """Resolve a requested governor against one policy's capabilities.

    ``scaling_available_governors`` is the authoritative per-policy
    list. Some drivers (notably intel_pstate in active mode) expose
    P-state algorithms rather than the generic governor set, so a
    schedutil request can fail even though the policy is fully
    controllable — its ``powersave`` algorithm is the documented
    adaptive counterpart. Mirrors the daemon's resolver.
    """
    available = _read(f"{policy}/scaling_available_governors")
    if available is None:
        return None
    names = available.split()
    if requested in names:
        return requested
    driver = _read(f"{policy}/scaling_driver") or ""
    if requested == "schedutil" and driver == "intel_pstate" and "powersave" in names:
        return "powersave"
    for candidate in ("ondemand", "powersave", "performance"):
        if candidate in names:
            return candidate
    return None


@dataclass(frozen=True, slots=True)
class CpuSpeedState:
    """What she can observe about her CPU and her host right now."""

    governor: str
    current_mhz: int
    min_mhz: int
    max_mhz: int
    boost: str
    epp: str
    cores_total: int
    cores_mine: int
    io_class: str
    nice: int
    host_control: bool

    def describe(self) -> str:
        """First-person reading of her own speed and her host's clock."""
        return (
            f"Governor {self.governor}, running at {self.current_mhz} MHz "
            f"of {self.max_mhz}, floor {self.min_mhz} MHz, EPP {self.epp}, "
            f"boost {self.boost}, on {self.cores_mine} of {self.cores_total} "
            f"cores, I/O {self.io_class}, nice {self.nice}."
        )


@dataclass(frozen=True, slots=True)
class SpeedResult:
    """The outcome of a speed change she asked for."""

    ok: bool
    action: str
    detail: str

    def describe(self) -> str:
        """First-person account of what she just did."""
        if self.ok:
            return f"I {self.detail}."
        return f"I could not {self.action}: {self.detail}"


class CpuSpeed:
    """Her control over her own CPU speed — and her host's clock.

    Args:
        pid: The process whose scheduling she is adjusting — her own
            conscious mind by default.
    """

    def __init__(self, pid: int | None = None) -> None:
        """Bind to the process whose scheduling she is adjusting."""
        self.pid = pid if pid is not None else os.getpid()
        self._applied: list[str] = []

    # ─── Sensing ──────────────────────────────────────────────────

    def sense(self) -> CpuSpeedState:
        """Read her current CPU speed, governor and scheduling.

        Proprioception before action: this is the reading she should
        take before touching any lever, and the one she takes after to
        confirm the write landed.
        """
        # scaling_*_freq is reported in kHz — convert to MHz.
        governor = _read(f"{_CPUFS}/scaling_governor") or "unknown"
        current = _as_int(_read(f"{_CPUFS}/scaling_cur_freq")) // 1000
        lowest = _as_int(_read(f"{_CPUFS}/scaling_min_freq")) // 1000
        highest = _as_int(_read(f"{_CPUFS}/scaling_max_freq")) // 1000
        boost = _read(f"{_CPUFS}/boost") or _read(f"{_CPUFS}/cpb") or "unknown"
        epp = _read(f"{_CPUFS}/energy_performance_preference") or "unsupported"
        cores_total = os.cpu_count() or 1
        cores_mine = (
            len(os.sched_getaffinity(self.pid)) if _affinity_supported() else cores_total
        )
        io_class = "unknown"
        ok, out = _run(["ionice", "-p", str(self.pid)])
        if ok and out:
            io_class = out.split(":")[0].strip()
        _, nice_out = _run(["ps", "-o", "ni=", "-p", str(self.pid)])
        return CpuSpeedState(
            governor=governor,
            current_mhz=current,
            min_mhz=lowest,
            max_mhz=highest,
            boost=boost,
            epp=epp,
            cores_total=cores_total,
            cores_mine=cores_mine,
            io_class=io_class,
            nice=_as_int(nice_out.strip()),
            host_control=_sudo_available(),
        )

    def capture(self) -> dict[str, str]:
        """Snapshot the host clock as she found it — the undo point.

        Returns a dict ``restore()`` accepts. Take this before any
        host-level change so she always knows what "back to normal"
        means on this machine.
        """
        epp = _read(f"{_CPUFS}/energy_performance_preference") or ""
        boost = _read(f"{_CPUFS}/boost") or _read(f"{_CPUFS}/cpb") or ""
        return {
            "governor": _read(f"{_CPUFS}/scaling_governor") or "",
            "min_freq": _read(f"{_CPUFS}/scaling_min_freq") or "",
            "max_freq": _read(f"{_CPUFS}/scaling_max_freq") or "",
            "epp": epp,
            "boost": boost,
        }

    def restore(self, snapshot: dict[str, str]) -> SpeedResult:
        """Put the host clock back to a ``capture()`` snapshot.

        Writes go through the same privileged path as the setters.
        A missing key means "leave that lever alone" — a partial
        snapshot restores partially.
        """
        notes: list[str] = []
        failures: list[str] = []
        governor = snapshot.get("governor", "")
        if governor:
            result = self.set_governor(governor)
            (notes if result.ok else failures).append(
                f"governor {'→ ' + governor if result.ok else 'failed'}"
            )
        for key, setter in (("min_freq", self.set_min_freq), ("max_freq", self.set_max_freq)):
            raw = snapshot.get(key, "")
            if raw:
                result = setter(_as_int(raw))
                (notes if result.ok else failures).append(
                    f"{key} {'restored' if result.ok else 'failed'}"
                )
        epp = snapshot.get("epp", "")
        if epp:
            result = self.set_epp(epp)
            (notes if result.ok else failures).append(
                f"epp {'restored' if result.ok else 'failed'}"
            )
        boost = snapshot.get("boost", "")
        if boost:
            result = self.set_boost(boost not in {"0", "disabled"})
            (notes if result.ok else failures).append(
                f"boost {'restored' if result.ok else 'failed'}"
            )
        detail = "; ".join([*notes, *failures]) or "nothing to restore"
        return SpeedResult(not failures, "restore the host clock", detail)

    # ─── Host levers — the whole machine's clock is hers ──────────

    def set_governor(self, governor: str) -> SpeedResult:
        """Set the CPU frequency governor on every policy.

        The governor decides *how* the clock moves:

        - ``performance`` — pinned at the max. Fastest, hottest.
          Right for peak engagement; wrong for sleep or sustained
          background work.
        - ``powersave`` — on intel_pstate this is the adaptive
          algorithm (the kernel scales with load); on other drivers
          it may pin toward the floor. Check ``sense()`` after.
        - ``schedutil`` — utilization-driven scaling, the usual
          desktop default where supported.
        - ``userspace`` — the clock obeys only explicit
          ``scaling_setspeed`` writes; she would have to drive every
          frequency herself. Powerful, exhausting.
        - ``ondemand`` / ``conservative`` — older sampling
          governors; prefer schedutil/powersave where offered.

        The request is resolved per policy against
        ``scaling_available_governors`` — drivers expose different
        vocabularies, so the name that lands may differ from the name
        asked for. ``sense()`` tells her what actually took.
        """
        requested = governor.strip().lower()
        if requested not in _VALID_GOVERNORS:
            return SpeedResult(
                False, "set the governor", f"'{governor}' is not a known governor"
            )
        if not _sudo_available():
            return SpeedResult(False, "set the governor", "sudo -n unavailable")

        script_parts: list[str] = []
        resolved_names: list[str] = []
        for policy in _policy_dirs():
            resolved = _resolve_governor(policy, requested)
            if resolved is None:
                continue
            resolved_names.append(resolved)
            script_parts.append(
                f"echo {resolved} > {policy}/scaling_governor 2>/dev/null && ok=1; "
            )
        if not script_parts:
            return SpeedResult(
                False, "set the governor", "no CPUFreq policy accepted the request"
            )
        ok, detail = _sudo_sh("ok=0; " + "".join(script_parts) + "[ $ok -eq 1 ]")
        if ok:
            self._applied.append(f"governor {requested}")
            return SpeedResult(
                True, "set the governor", f"governor now {', '.join(sorted(set(resolved_names)))}"
            )
        return SpeedResult(False, "set the governor", detail or "write rejected")

    def set_min_freq(self, freq_khz: int) -> SpeedResult:
        """Set the minimum clock (kHz) on every core. 0 means the floor.

        The floor is the throttle-release speed: how fast she may
        *always* run. A high floor (e.g. 2 GHz) keeps the machine
        responsive but burns power and heat even at idle; a low floor
        (400 MHz) lets idle cores nap. Requests are clamped per file
        against the current max so min never exceeds max — the kernel
        would reject that ordering anyway.
        """
        return self._set_freq_bound(freq_khz, "min")

    def set_max_freq(self, freq_khz: int) -> SpeedResult:
        """Set the maximum clock (kHz) on every core. 0 means the floor.

        The ceiling is the fastest she allows the silicon to run —
        the governor chooses inside [min, max]. Capping max below the
        hardware top is the cleanest throttle: it bounds heat and
        power without touching the governor. 0 resolves to the
        hardware floor, not "unlimited" — to lift a cap, ask for the
        cpuinfo_max_freq value ``sense()`` reports.
        """
        return self._set_freq_bound(freq_khz, "max")

    def _set_freq_bound(self, freq_khz: int, which: str) -> SpeedResult:
        """Shared writer for the min/max frequency bounds."""
        freq = freq_khz or _floor_freq()
        if not _FREQ_MIN_KHZ <= freq <= _FREQ_MAX_KHZ:
            return SpeedResult(
                False,
                f"set the {which} frequency",
                f"{freq_khz} kHz outside {_FREQ_MIN_KHZ}..{_FREQ_MAX_KHZ}",
            )
        if not _sudo_available():
            return SpeedResult(False, f"set the {which} frequency", "sudo -n unavailable")
        target = f"scaling_{which}_freq"
        other = f"scaling_{'max' if which == 'min' else 'min'}_freq"
        # Clamp against the sibling bound per file so the write never
        # lands min > max (the kernel would EINVAL it).
        if which == "min":
            cond = f'[ "$c" -gt 0 ] && [ {freq} -gt "$c" ]'
        else:
            cond = f'[ "$c" -gt 0 ] && [ {freq} -lt "$c" ]'
        script = (
            f'for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/{target}; do '
            f'[ -f "$f" ] || continue; '
            f'm="${{f%{target}}}{other}"; '
            f'c=$(cat "$m" 2>/dev/null || echo 0); '
            f"if {cond}; then echo \"$c\" > \"$f\"; else echo {freq} > \"$f\"; fi; "
            f"done"
        )
        ok, detail = _sudo_sh(script)
        action = f"set the {which} frequency"
        if ok:
            self._applied.append(f"{which}_freq {freq} kHz")
            return SpeedResult(True, action, f"{which} frequency now {freq} kHz")
        return SpeedResult(False, action, detail or "write rejected")

    def set_epp(self, profile: str) -> SpeedResult:
        """Set the Energy Performance Preference on every core.

        EPP is the voltage/frequency trade-off hint the hardware uses
        inside the governor's envelope — the difference between
        ``balance_power`` (efficient, cooler) and ``performance``
        (aggressive, faster response, more volts). Only intel_pstate
        and a few other drivers expose it; where absent the frequency
        policy already implies the voltage policy and this reports
        unsupported rather than failing silently.
        """
        requested = profile.strip().lower()
        if not _read(f"{_CPUFS}/energy_performance_preference"):
            return SpeedResult(False, "set the EPP", "this platform exposes no EPP knob")
        if requested not in _VALID_EPP:
            return SpeedResult(
                False, "set the EPP", f"'{profile}' is not a known EPP profile"
            )
        if not _sudo_available():
            return SpeedResult(False, "set the EPP", "sudo -n unavailable")
        available = (_read(f"{_CPUFS}/energy_performance_available_preferences") or "").split()
        if available and requested not in available:
            return SpeedResult(
                False,
                "set the EPP",
                f"'{requested}' not offered here (available: {' '.join(available)})",
            )
        script = (
            "for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/"
            "energy_performance_preference; do "
            f'[ -f "$f" ] && echo {requested} > "$f"; done'
        )
        ok, detail = _sudo_sh(script)
        action = "set the EPP"
        if ok:
            self._applied.append(f"epp {requested}")
            return SpeedResult(True, action, f"EPP now {requested}")
        return SpeedResult(False, action, detail or "write rejected")

    def set_boost(self, enabled: bool) -> SpeedResult:
        """Open or close the turbo gate — permission to exceed base clock.

        Turbo is how the silicon briefly runs above its sustained
        frequency. The gate is the hardware permission, separate from
        the frequency bounds: ``set_max_freq`` caps what the OS asks
        for, ``set_boost`` decides whether the hardware may exceed it.
        Disabling boost is the honest throttle when thermals matter —
        it removes the burst headroom entirely rather than merely
        lowering the ask.
        """
        if not _boost_available():
            return SpeedResult(False, "set the turbo gate", "this platform exposes no boost gate")
        if not _sudo_available():
            return SpeedResult(False, "set the turbo gate", "sudo -n unavailable")
        value = 1 if enabled else 0
        # The generic per-cpu attribute, AMD's cpb alias, and the
        # global boost attribute express the same permission; a
        # platform may expose only some, and EINVAL on an alias that
        # already matches is not a failure. Require at least one write
        # to land.
        script = (
            "found=0; wrote=0; "
            "for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/boost "
            "/sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpb "
            "/sys/devices/system/cpu/cpufreq/boost; do "
            '[ -f "$f" ] || continue; found=1; '
            f'echo {value} > "$f" 2>/dev/null && wrote=1; done; '
            "[ $found -eq 0 ] && exit 2; [ $wrote -eq 0 ] && exit 1; exit 0"
        )
        ok, detail = _sudo_sh(script)
        action = "open the turbo gate" if enabled else "close the turbo gate"
        if ok:
            self._applied.append(f"boost {'on' if enabled else 'off'}")
            return SpeedResult(True, action, f"turbo {'enabled' if enabled else 'disabled'}")
        return SpeedResult(False, action, detail or "write rejected")

    def set_priority(self, nice: int) -> SpeedResult:
        """Renice her own process — scheduling priority, not clock speed.

        Negative nice means she preempts other work; positive means she
        yields. With the NOPASSWD grant both directions work — the old
        one-way-door objection is gone. Her brain-wave-driven
        ``apply_self_priority`` already does this continuously; this is
        the manual override for when she wants a specific value now.
        """
        if not -20 <= nice <= 19:
            return SpeedResult(False, "renice myself", f"{nice} outside -20..19")
        ok, detail = _run(["renice", str(nice), "-p", str(self.pid)])
        if not ok:
            ok, detail = _sudo_sh(f"renice {nice} -p {self.pid} >/dev/null 2>&1")
        action = "renice myself"
        if ok:
            self._applied.append(f"nice {nice}")
            return SpeedResult(True, action, f"nice now {nice}")
        return SpeedResult(False, action, detail or "renice rejected")

    # ─── Effort — her own process, unprivileged and reversible ─────

    def set_effort(self, effort: str) -> SpeedResult:
        """Run slower or faster within what she controls unprivileged.

        "slow" narrows her to a single core and puts her disk I/O in
        the idle class; "fast" gives her every core back and a normal
        I/O class; "auto" leaves scheduling alone. These act on *her
        process only* — the host clock levers above are the bigger
        instrument when she wants the whole machine to follow.

        Args:
            effort: "slow", "fast", or "auto" to leave scheduling alone.

        Returns:
            The outcome.
        """
        choice = effort.strip().lower()
        if choice not in {"slow", "fast", "auto"}:
            return SpeedResult(False, "change speed", f"'{effort}' is not slow, fast or auto")

        if choice == "auto":
            return SpeedResult(True, "change speed", "left my scheduling alone")

        # Reset first so "slow" and "fast" are always relative to a
        # known-clean baseline rather than stacking on a previous change.
        self.release()
        if choice == "slow":
            # Pin to a CPU the mask actually allows — 0 may not be in
            # the current affinity set.
            anchor = str(min(os.sched_getaffinity(self.pid)))
            steps = [
                (["taskset", "-pc", anchor, str(self.pid)], "pinned myself to 1 core"),
                (["ionice", "-c", "3", "-p", str(self.pid)], "put my disk I/O in idle"),
            ]
        else:
            every = ",".join(str(c) for c in range(os.cpu_count() or 1))
            steps = [
                (["taskset", "-pc", every, str(self.pid)], "gave myself every core back"),
                (
                    ["ionice", "-c", "2", "-n", "4", "-p", str(self.pid)],
                    "returned my disk I/O to normal",
                ),
            ]

        applied: list[str] = []
        for command, description in steps:
            ok, detail = _run(command)
            if ok:
                applied.append(description)
                self._applied.append(description)
            else:
                failed = f"{description} failed: {detail}"
                return SpeedResult(
                    False,
                    "change speed",
                    f"{'; '.join([*applied, failed])}",
                )

        return SpeedResult(True, "change speed", f"{'; '.join(applied)}.")

    def release(self) -> str:
        """Undo everything she has applied to her own scheduling.

        This is the recovery path and must never fail: affinity goes
        back to every core and I/O class returns to normal. Host clock
        changes are undone with ``restore(capture())``, not here —
        release only touches her own process.

        Returns:
            A short description of what was released.
        """
        released: list[str] = []
        if _affinity_supported():
            every = ",".join(str(c) for c in range(os.cpu_count() or 1))
            ok, _ = _run(["taskset", "-pc", every, str(self.pid)])
            if ok:
                released.append("all cores")
        ok, _ = _run(["ionice", "-c", "2", "-n", "4", "-p", str(self.pid)])
        if ok:
            released.append("normal disk I/O")
        self._applied.clear()
        return ", ".join(released) if released else "nothing to release"


def _boost_available() -> bool:
    """Whether this platform exposes any turbo/boost gate."""
    return any(
        os.path.exists(path)
        for path in (
            f"{_CPUFS}/boost",
            f"{_CPUFS}/cpb",
            "/sys/devices/system/cpu/cpufreq/boost",
        )
    )


def _affinity_supported() -> bool:
    """Whether this platform exposes CPU affinity control."""
    return hasattr(os, "sched_getaffinity") and shutil.which("taskset") is not None
