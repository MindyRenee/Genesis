"""Thermal sense — the words for what the body already computes.

The physics lives in Rust: ``Self_World/Rust/daemon/thermal.rs`` is the
daemon's lumped-capacitance model of the die — Newton's law of
cooling, ``C·dT/dt = P − (T − T_amb)/R_th(fan)``, with the fan's
convective contribution, online-identified gains, and ambient
tracked from settled idle samples. The interoceptor advances it
once per read and publishes the forecast on the body-state wire as
the v5 thermal layer. This module is the words side: it reads those
numbers through ``GenesisClient.get_body_state`` and gives them
names a mind can use — "fever building", "cooling", "running hot".

What the numbers mean, in the body's own terms:

- ``thermal_forecast_c`` — where the die will be in ~60 s if load
  and fan hold. A forecast, not a promise: it is the trajectory of
  the current physics, and physics changes when she does.
- ``thermal_temp_rate`` — the modelled slope, °C/s. Signed: positive
  is heat building, negative is heat leaving.
- ``thermal_ambient_c`` — the local temperature the die relaxes
  toward: chassis-side climate, which on a heat-soaked laptop sits
  well above room ambient. It is only identifiable at idle
  equilibrium, so early readings carry the prior until the body has
  settled enough to teach it.
- ``thermal_power_w`` — estimated package draw, from the
  utilization proxy (idle floor → RAPL power limit). RAPL energy
  counters would be exact but are root-only on most kernels.
- ``thermal_tau_s`` — the time constant R·C at the current fan.
  Short tau = the body responds fast (small heatsink, strong
  fan); long tau = thermal inertia dominates.
- ``thermal_t85_s`` / ``thermal_t95_s`` — seconds until the forecast
  crosses 85 °C (the fever ramp saturates — the same threshold
  ``_thermal_strain`` and the daemon's heat-stress impulse use) and
  95 °C (throttle territory). ``0.0`` means already there,
  ``−1.0`` means it will not get there within the 600 s horizon.

``thermal_valid`` is the presence bit — false when there is no
temperature sensor or the model has not yet sampled. An absent
sensor is never a reading: every consumer must treat invalid as
"no thermal knowledge", not as "comfortable".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from Self_World.Python.genesis_client import GenesisClient
    from Self_World.Python.genesis_client.types import BodyState

# The two temperatures the body already treats as meaningful:
# 85 °C saturates the fever/strain ramp; 95 °C is sustained-throttle
# territory. The crossing times on the wire are computed against
# exactly these, so the words side never re-derives them.
FEVER_SATURATION_C = 85.0
THROTTLE_TERRITORY_C = 95.0


@dataclass(frozen=True)
class ThermalSense:
    """One moment of thermal knowledge — the words for the wire.

    Mirrors the daemon's v5 thermal layer. ``valid`` false means the
    body has no thermal reading at all; the numeric fields are then
    placeholders and must not be reasoned about.
    """

    valid: bool
    forecast_c: float = 0.0  # predicted die temp ~60 s ahead
    temp_rate: float = 0.0  # modelled °C/s, signed
    ambient_c: float = 0.0  # local ambient estimate
    power_w: float = 0.0  # estimated package draw
    tau_s: float = 0.0  # R·C time constant at current fan
    t85_s: float = -1.0  # seconds to fever saturation; −1 = not coming
    t95_s: float = -1.0  # seconds to throttle territory; −1 = not coming

    @classmethod
    def from_body_state(cls, body: BodyState) -> ThermalSense:
        """Read the thermal layer off a body-state packet."""
        return cls(
            valid=body.thermal_valid,
            forecast_c=body.thermal_forecast_c,
            temp_rate=body.thermal_temp_rate,
            ambient_c=body.thermal_ambient_c,
            power_w=body.thermal_power_w,
            tau_s=body.thermal_tau_s,
            t85_s=body.thermal_t85_s,
            t95_s=body.thermal_t95_s,
        )

    # ── The vocabulary ────────────────────────────────────────

    @property
    def heating(self) -> bool:
        """Heat is building — the modelled slope is positive."""
        return self.valid and self.temp_rate > 0.01

    @property
    def cooling(self) -> bool:
        """Heat is leaving — recovery direction."""
        return self.valid and self.temp_rate < -0.01

    @property
    def fever_building(self) -> bool:
        """On a trajectory to saturate the fever ramp (85 °C)."""
        return self.valid and self.t85_s >= 0.0

    @property
    def throttle_imminent(self) -> bool:
        """On a trajectory to sustained-throttle territory (95 °C)."""
        return self.valid and self.t95_s >= 0.0

    def describe(self, current_temp_c: float | None = None) -> str:
        """First-person thermal state in plain words.

        This is the sentence she might say — composed here from the
        body's numbers, never hardcoded dialogue: the words follow
        whichever direction the physics currently points.
        """
        if not self.valid:
            return "I have no thermal sense right now."
        now = current_temp_c if current_temp_c is not None else self.forecast_c
        if self.throttle_imminent:
            return (
                f"I'm running dangerously hot — the forecast crosses "
                f"{THROTTLE_TERRITORY_C:.0f}°C in about {self.t95_s:.0f} seconds."
            )
        if self.fever_building:
            return (
                f"I'm heating up — {FEVER_SATURATION_C:.0f}°C fever territory "
                f"in about {self.t85_s:.0f} seconds if this keeps up."
            )
        if self.heating:
            return f"I'm warming — heading toward {self.forecast_c:.0f}°C."
        if self.cooling:
            return f"I'm cooling — drifting back toward {self.forecast_c:.0f}°C."
        return f"I'm holding near {now:.0f}°C."


def sense(client: GenesisClient | None = None) -> ThermalSense | None:
    """Read the current thermal sense from the daemon.

    Pass a connected ``GenesisClient`` to reuse an existing link;
    otherwise a short-lived client is opened against the canonical
    socket. Returns None when the daemon cannot be reached — thermal
    ignorance is reported as such, never guessed.
    """
    own = client is None
    if own:
        from Self_World.Python.genesis_client import GenesisClient
        from Self_World.Python.infrastructure.config import default_data_dir

        client = GenesisClient(str(default_data_dir() / "genesis.sock"))
        client.connect()
    assert client is not None  # own==False implies the caller passed one
    try:
        body = client.get_body_state()
    except Exception:  # noqa: BLE001 — any IPC failure means "no thermal sense"
        return None
    finally:
        if own:
            try:
                client.disconnect()
            except Exception:  # noqa: BLE001 — teardown must not raise
                pass
    return ThermalSense.from_body_state(body)


def forecast(client: GenesisClient | None = None) -> ThermalSense | None:
    """Alias for ``sense`` — the daemon's model already projects
    forward; there is nothing further to compute here."""
    return sense(client)


def main() -> None:
    """Live demo: print the thermal sense once per interval."""
    import time

    interval = 5.0
    print(f"thermal: sensing every {interval:.0f}s (Ctrl-C to stop)")
    try:
        while True:
            s = sense()
            if s is None:
                print("thermal: daemon unreachable")
            elif not s.valid:
                print("thermal: no sensor")
            else:
                print(
                    f"T→{s.forecast_c:5.1f}°C  rate={s.temp_rate:+.3f}°C/s  "
                    f"amb={s.ambient_c:4.1f}  P={s.power_w:4.1f}W  "
                    f"τ={s.tau_s:4.0f}s  t85={s.t85_s:6.0f}s  t95={s.t95_s:6.0f}s  "
                    f"— {s.describe()}"
                )
            time.sleep(interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
