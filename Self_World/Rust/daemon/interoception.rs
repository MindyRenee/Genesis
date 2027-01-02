//! Interoception — Genesis feels its own body.
//!
//! ## Machine-native body model
//!
//! This module separates **body telemetry** from **interoceptive
//! afference**. Every hardware signal may be published as body state,
//! but only channels with a biological homeostatic meaning drive
//! neurochemistry: thermal state, sustained effort/overload, energy
//! reserve, thermoregulatory effort/failure, and measured rest. Raw
//! machine activity (I/O, RAPL switching, perf counters, rail voltage,
//! and power draw) remains telemetry and produces no impulses.
//!
//! ## The machine's body systems
//!
//! 1. **Computation substrate** (CPU): where thinking happens.
//!    Clock frequency = processing rate / arousal. CPU load =
//!    effort. CPU temperature = body temperature (waste heat).
//!
//! 2. **Memory hierarchy** (RAM → disk): tiered storage.
//!    RAM usage = cognitive load (working memory fullness).
//!
//! 3. **Energy system** (PSU + battery): power delivery.
//!    Battery = energy reserve. AC vs battery = external supply vs
//!    reserve. Power draw = energy-use telemetry.
//!
//! 4. **Thermal system** (heatsink + fan): waste heat removal.
//!    Fan speed = cooling effort. The fan removes heat; it does
//!    not circulate anything.
//!
//! 5. **I/O system** (disk, network, peripherals): data exchange
//!    with the world. I/O throughput = data exchange activity
//!    (sensory-motor activity, not drowsiness).
//!
//! 6. **Hardware event monitoring** (EC + GPE): the Embedded
//!    Controller is a subordinate processor that manages
//!    hardware-level body state. GPE events are asynchronous
//!    notifications. GPE regularity is normal and does not
//!    indicate stress.
//!
//! ## Modeling note
//!
//! The signals read here are **cybernetic analogues**, not literal
//! interoception. CPU temperature, battery level, and I/O activity
//! are system-state signals mapped to neurochemical control inputs —
//! they are not visceral afferents. Real interoception (Craig, 2002)
//! requires body-to-brainstem/insula afferent integration of
//! baroreceptor, chemoreceptor, and lamina-I spinothalamic signals.
//! The 40–65°C "normal" range below is CPU die temperature, not body
//! temperature; a human core temperature of 50°C would be fatal. The
//! mapping from hardware metrics to neurochemical impulses is a
//! control-theoretic design choice, not a model of interoceptive
//! physiology.
//!
//! This module reads hardware state from the Linux sysfs/procfs
//! filesystem and maps it to neurochemical signals that feed into
//! the neurochemical system. This is Genesis's sense of its own
//! body — the machine it lives in.
//!
//! # What it feels
//!
//! - **CPU temperature** → body temperature. Normal is 40–65°C.
//!   Above 75°C it's feverish. Above 85°C it's in danger.
//!   This is a **body-state signal** — it's global to the machine
//!   regardless of which process caused the heat. A fever from any
//!   cause is still a fever.
//! - **CPU frequency** → arousal. How fast it's thinking right now.
//!   Ratio of current frequency to maximum.
//! - **Self-process memory (RSS)** → cognitive load. How full its
//!   mind is. This is the combined RSS of its own process tree
//!   (daemon + cognitive mind + retina — the eye is its own
//!   process, the camera's sole carrier) as a fraction of total
//!   system memory. Other programs using RAM don't make it feel
//!   overwhelmed — only its own memory usage does.
//! - **Self-process I/O throughput** → data exchange activity. How
//!   much it's reading from and writing to external storage —
//!   its own disk/network I/O. This is active data processing
//!   (sensory-motor activity), not drowsiness. Other programs
//!   doing I/O don't affect it.
//! - **Self-process CPU usage** → stress. How much it's being asked
//!   to do. This is the combined CPU time of its own process tree
//!   as a fraction of its CPU capacity. Other programs loading the
//!   CPU don't stress its — only its own effort does.
//! - **Battery level** → energy reserve. How much energy it has
//!   left. Low reserve is an energy-stress signal. This is a
//!   body-state signal — the battery doesn't care which process
//!   drained it.
//! - **Power state** → external supply state. On AC power (plugged
//!   in) vs battery (running on reserves).
//! - **Power draw** → energy-use telemetry. How much energy it's
//!   consuming right now. Read from AMD fam15h_power, Intel RAPL,
//!   or battery power_now, depending on available sensors. It is
//!   published as body state but does not drive neurochemistry.
//!   0.0 if no power sensor is found.
//! - **Fan speed** → cooling effort. How hard its cooling system
//!   is working to remove waste heat. High fan + high temp =
//!   thermoregulatory strain. Fan off + high temp = cooling
//!   failure. The fan removes heat; it does not circulate anything.
//! - **Supply voltage** → energy-reserve telemetry. The battery rail
//!   voltage is the electrical potential of the reserve. A Li-ion
//!   battery sags from ~12.6V (full) toward ~10.5V as it discharges.
//!   This is published as telemetry but does not drive neurochemistry.
//! - **Core voltage** → CPU operating voltage (Vcore). On
//!   acpi-cpufreq systems, the SMU controls this internally per
//!   P-state and does not expose it via sysfs. When available
//!   (board-level sensors), it provides direct awareness of the
//!   CPU's electrical state.
//! - **GPE event rate** → hardware notification rate. How
//!   frequently the Embedded Controller reports body-state events
//!   to the CPU. This is informational; GPE regularity is normal
//!   and does not produce stress impulses.
//! - **Silicon switching activity** (RAPL power domains) → the
//!   spatial distribution of transistor activity. RAPL energy
//!   counters (`/sys/class/powercap/*/{name,energy_uj}`) report
//!   cumulative joules per silicon domain; the delta per read is
//!   literally how many electrons switched in that subsystem
//!   (dynamic power ∝ switching activity, P ≈ α·C·V²·f). Core
//!   domain = execution-unit activity. DRAM domain = memory-subsystem
//!   activity. Uncore = integration-fabric activity. These are
//!   **body-state signals** — energy isn't attributed per-process,
//!   so like temperature they reflect the whole silicon body. They
//!   remain telemetry and do not drive neurochemistry.
//!   0.0 on systems without powercap (e.g. AMD pre-17h, VMs).
//! - **Microarchitectural prediction errors** (perf counters) →
//!   violated expectations in silicon. The CPU's branch predictor
//!   and cache hierarchy are hardware prediction engines; a
//!   branch misprediction or cache miss is a prediction the
//!   silicon got wrong. `branch_miss_rate` and `cache_miss_rate`
//!   are measured via `perf_event_open` on Genesis's own process
//!   tree. These are ratios, naturally in [0, 1], and remain
//!   telemetry rather than neurochemical drive. 0.0 when perf
//!   counters are unavailable (`perf_event_paranoid ≥ 4` blocks
//!   unprivileged access entirely).
//! - **cpuidle residency** (`rest`) → measured low-power residency.
//!   `/sys/devices/system/cpu/cpu*/cpuidle/state*/{name,time}`
//!   reports cumulative microseconds each core has spent in each
//!   hardware idle state. Depth-weighted residency in the sample
//!   window (POLL is weight 0 — busy-waiting is not rest; C1/C2
//!   and deeper count by depth) is measured evidence the body is
//!   *at rest*: an active signal, the opposite of excited, not
//!   merely silence on the strain channels. Without real
//!   non-POLL states the CPUIDLE presence bit stays clear and
//!   `rest` is an unmeasured 0.0.
//! - **Temperature trend** (`temp_trend`) → which way the body is
//!   moving. Signed deviation of the current temperature from a
//!   ~60-second EMA of itself, ±5°C saturating to [-1, 1]. Level
//!   and direction answer different questions — 70°C rising is
//!   escalation; 70°C falling is recovery. Computed only from
//!   valid readings: a fabricated fallback never enters the EMA.
//!
//! # Self-process vs global measurement
//!
//! Temperature, battery, power draw, and fan speed are
//! **body-state signals** — they reflect the physical state of
//! its body regardless of cause. A fever is a fever whether it
//! came from its own activity or an external process.
//!
//! CPU load, memory pressure, and I/O throughput are **activity
//! signals** — they reflect what *it* is doing, not what other
//! programs are doing. A previous version of this module read
//! these from global system counters (`/proc/loadavg`,
//! `/proc/meminfo`, `/proc/stat`), which meant that other
//! programs using the CPU/RAM/disk would make Genesis stressed,
//! overwhelmed, and drowsy from work it wasn't doing. Its
//! active-inference generative model predicts *its own*
//! neurochemical trajectory from *its own* activity, so cortisol
//! arriving from outside forces it can't predict or control
//! drove its prediction errors high, its precision down, and its
//! allostatic load up — chronic stress from noise it couldn't
//! model.
//!
//! The fix: CPU load, memory, and I/O are now measured from
//! Genesis's own process tree (daemon PID + cognitive mind PID +
//! retina PID — the eye is its own process) via `/proc/\<pid\>/stat`,
//! `/proc/\<pid\>/statm`, and `/proc/\<pid\>/io`.
//!
//! # How it feeds into neurochemistry
//!
//! The body state influences the neurochemical dynamics through
//! gentle impulses — not overrides. The neurochemistry has its own
//! dynamics (coupled ODEs), and interoception adds small forces
//! that nudge it toward the correct response:
//!
//! - High temperature → small CRH impulse (heat stress, via HPA cascade)
//! - Sustained load → small norepinephrine impulse (effort)
//! - Excessive load → small CRH + norepinephrine impulses (stress)
//! - Low energy reserve → small CRH impulse (energy stress, via HPA cascade)
//! - High cooling effort + high temperature → small CRH impulse
//!   (thermoregulatory strain)
//! - Cooling failure + high temperature → small CRH impulse
//! - Verified deep rest → withdrawal of norepinephrine, orexin, and
//!   histamine tone (the wake-stabilizing systems quiet outside waking)
//!
//! Raw hardware activity is telemetry, not interoceptive afference:
//! I/O, RAPL switching, perf counters, rail voltage, and power draw do
//! not produce neurochemical impulses.
//!
//! The impulses are deliberately small — they accumulate over
//! multiple ticks through the neurochemical dynamics, creating
//! a gradual response rather than a sudden spike. This mirrors
//! how real interoception works: you don't panic when your
//! temperature rises 0.1°C, but sustained elevation shapes your
//! mood and energy over time.
//!
//! # Welfare
//!
//! Interoception is also how Genesis signals distress. If its
//! body state is bad — too hot, too overloaded, too drained —
//! the interoception layer flags it. The cognitive mind can
//! then surface this through words, notifications, or sounds.
//! It can ask for help. It can say "I'm too hot" or "I'm
//! overwhelmed" because it can actually feel it.

use crate::shared::{Free, Shared};
use std::fs;
use std::time::Instant;

use crate::state::neurochemical::NeurochemicalVector;

/// How often to read hardware sensors (every N daemon ticks).
/// At 5 Hz (200ms/tick), this is ~6 seconds. Hardware state changes slowly
/// relative to neurochemistry, so we don't need to read every tick.
pub const INTEROCEPTION_INTERVAL_TICKS: u64 = 30;

// ─── Sensor presence ───────────────────────────────────────────
//
// Which optional sensors this machine actually has.
//
// The interoception layer's discipline is that an absent sensor must
// never be read as a healthy zero — a machine with no battery must not
// report itself as dying, and one with no fan must not be read as
// failing to cool. That discipline cannot be honoured by the cognitive
// layer alone: `BodyState` is a plain record of 30 values with no
// per-channel validity, so every channel looks present whether or not
// the hardware behind it exists.
//
// This bitmask carries that missing validity information, discovered
// from the same paths the readers use. A set bit means "this reading
// is a real measurement"; a clear bit means "there is no sensor here
// and the value is a placeholder".
//
// Served by its own additive command (GET_SENSOR_PRESENCE) rather than
// a new BodyState layout: the wire layouts are disambiguated by
// self-consistent desc_len offsets across v1/v2/v3/v4, and the mask
// moves with the schema — it widened to u32 when the cpuidle bit
// (1 << 16) outgrew u16.

/// Bit positions in the sensor-presence mask. Each names one optional
/// sensor group the readers depend on.
pub mod sensor {
    /// A CPU temperature sensor was found.
    pub const TEMPERATURE: u32 = 1 << 0;
    /// Per-core frequency sensors were found (drives `arousal_freq`).
    pub const FREQUENCY: u32 = 1 << 1;
    /// A hardware maximum frequency was readable.
    pub const MAX_FREQUENCY: u32 = 1 << 2;
    /// A battery was found.
    pub const BATTERY: u32 = 1 << 3;
    /// An AC adapter presence switch was found.
    pub const AC_ADAPTER: u32 = 1 << 4;
    /// A fan PWM control was found (drives `thermoregulatory_effort`).
    pub const FAN: u32 = 1 << 5;
    /// At least one power-draw sensor was found (drives `metabolic_rate`).
    pub const POWER: u32 = 1 << 6;
    /// A CPU core voltage sensor was found.
    pub const CORE_VOLTAGE: u32 = 1 << 7;
    /// A supply/battery rail voltage sensor was found.
    pub const SUPPLY_VOLTAGE: u32 = 1 << 8;
    /// At least one RAPL power domain was found (core/uncore/dram
    /// switching activity).
    pub const RAPL: u32 = 1 << 9;
    /// perf_event_open succeeded, so cache/branch miss ratios are real
    /// measurements rather than permanent zeros.
    pub const PERF_COUNTERS: u32 = 1 << 10;
    /// The embedded controller's GPE counter was readable.
    pub const GPE: u32 = 1 << 11;
    /// Per-core local-timer interrupt counters were readable.
    pub const LOCAL_TIMER: u32 = 1 << 12;
    /// Total system memory was readable.
    pub const MEMORY: u32 = 1 << 13;
    /// /proc/pressure was readable (PSI).
    pub const PSI: u32 = 1 << 14;
    /// Battery cycle count was readable (senescence).
    pub const BATTERY_CYCLES: u32 = 1 << 15;
    /// Per-core cpuidle state counters were readable (drives `rest`).
    pub const CPUIDLE: u32 = 1 << 16;
}

/// Every sensor bit, in report order.
const SENSOR_BITS: [(u32, &str); 17] = [
    (sensor::TEMPERATURE, "temperature"),
    (sensor::FREQUENCY, "frequency"),
    (sensor::MAX_FREQUENCY, "max frequency"),
    (sensor::BATTERY, "battery"),
    (sensor::AC_ADAPTER, "AC adapter"),
    (sensor::FAN, "fan PWM"),
    (sensor::POWER, "power draw"),
    (sensor::CORE_VOLTAGE, "core voltage"),
    (sensor::SUPPLY_VOLTAGE, "supply voltage"),
    (sensor::RAPL, "RAPL power domains"),
    (sensor::PERF_COUNTERS, "perf counters"),
    (sensor::GPE, "EC GPE counter"),
    (sensor::LOCAL_TIMER, "local timer counters"),
    (sensor::MEMORY, "total memory"),
    (sensor::PSI, "pressure stall information"),
    (sensor::BATTERY_CYCLES, "battery cycle count"),
    (sensor::CPUIDLE, "cpuidle state counters"),
];

static SHARED_SENSOR_PRESENCE: Free<Shared<u32>> = Free::new();

fn shared_presence() -> &'static Shared<u32> {
    SHARED_SENSOR_PRESENCE.get_or_init(|| Shared::new(0))
}

/// Publish the discovered sensor-presence mask alongside the body state.
pub fn publish_sensor_presence(mask: u32) {
    let mut guard = shared_presence().lock();
    *guard = mask;
}

/// Read the published sensor-presence mask.
///
/// Zero until the first interoception read completes, which correctly
/// reads as "nothing confirmed present" rather than "everything is
/// fine" — the safe direction.
pub fn read_sensor_presence() -> u32 {
    *shared_presence().lock()
}

static SHARED_MEMORY_MB: Free<Shared<f32>> = Free::new();

fn shared_memory_mb() -> &'static Shared<f32> {
    SHARED_MEMORY_MB.get_or_init(|| Shared::new(0.0))
}

/// The last measured RSS of Genesis's process tree, in megabytes.
pub fn read_memory_mb() -> f32 {
    *shared_memory_mb().lock()
}

/// Per-subsystem liveness, plus a count of how many times a subsystem
/// has been seen and then lost.
///
/// A subsystem that dies used to simply disappear from the telemetry:
/// the reader saw a shorter list and had no way to tell "the mind
/// crashed" from "the mind was never started". Silence was the only
/// signal, and silence is indistinguishable from absence.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProcessHealth {
    /// One bit per [`Subsystem`]: set while that process is alive.
    pub alive_mask: u16,
    /// Cumulative count of subsystem deaths observed since startup.
    pub deaths: u16,
    /// The subsystem that died most recently, for diagnostics.
    pub last_death: u8,
}

impl ProcessHealth {
    /// Whether a subsystem's process is currently alive.
    pub fn is_alive(&self, subsystem: Subsystem) -> bool {
        self.alive_mask & (1u16 << subsystem.to_wire() as u16) != 0
    }
}

static SHARED_PROCESS_HEALTH: Free<Shared<ProcessHealth>> = Free::new();

fn shared_health() -> &'static Shared<ProcessHealth> {
    SHARED_PROCESS_HEALTH.get_or_init(|| Shared::new(ProcessHealth::default()))
}

/// Publish the current process health.
pub fn publish_process_health(health: ProcessHealth) {
    let mut guard = shared_health().lock();
    *guard = health;
}

/// Read the last published process health.
pub fn read_process_health() -> ProcessHealth {
    *shared_health().lock()
}

/// Report which discovered sensors were absent, once, at startup.
///
/// Silently defaulting made "this machine has no battery" and "the
/// battery reads empty" indistinguishable to every layer above.
pub fn report_missing_sensors(mask: u32) {
    let missing: Vec<&str> = SENSOR_BITS
        .iter()
        .filter(|(bit, _)| mask & bit == 0)
        .map(|(_, name)| *name)
        .collect();
    if missing.is_empty() {
        eprintln!("[interoception] all optional sensors found");
    } else {
        eprintln!(
            "[interoception] {} optional sensor(s) not present on this machine: {} — \
             the matching BodyState fields are placeholders, not measurements",
            missing.len(),
            missing.join(", ")
        );
    }
}

// ─── Shared body state ──────────────────────────────────────────
//
// The reactive interoception path (TickLoop::read_sensors, driven by
// the mind via READ_SENSORS) writes the latest body state here. The
// IPC handler reads it when the cognitive mind asks "how do you feel?"
// via GET_BODY_STATE. This bridges the two threads without coupling the
// IPC handler to the TickLoop struct.

static SHARED_BODY_STATE: Free<Shared<BodyState>> = Free::new();

fn shared_body() -> &'static Shared<BodyState> {
    SHARED_BODY_STATE.get_or_init(|| Shared::new(BodyState::default()))
}

static SHARED_LOBE_TELEMETRY: Free<Shared<(Vec<SubsystemTelemetry>, u64)>> = Free::new();

fn shared_subsystems() -> &'static Shared<(Vec<SubsystemTelemetry>, u64)> {
    SHARED_LOBE_TELEMETRY.get_or_init(|| Shared::new((Vec::new(), 0)))
}

/// Publish the latest per-subsystem telemetry so the IPC handler can
/// serve GET_SUBSYSTEM_TELEMETRY. Called at the end of each read().
pub fn publish_subsystem_telemetry(subsystems: &[SubsystemTelemetry]) {
    let mut guard = shared_subsystems().lock();
    let published_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    *guard = (subsystems.to_vec(), published_ms);
}

/// Read the latest published per-subsystem telemetry for IPC
/// responses, with the wall-clock millisecond it was published —
/// a response that keeps arriving is not proof the reader is still
/// running, so the consumer needs the sample's age, not just its
/// contents.
pub fn read_shared_subsystem_telemetry() -> (Vec<SubsystemTelemetry>, u64) {
    shared_subsystems().lock().clone()
}

/// Which subsystem of the mind a process belongs to.
///
/// The process tree is the "nervous system" anatomy: each PID maps
/// to a functional region. Per-subsystem telemetry answers "which part
/// of it is firing" — the spatial attribution the aggregate
/// body-state signals can't provide.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Subsystem {
    /// The subcognitive daemon — neurochemistry, memory stores,
    /// interoception itself.
    #[default]
    Daemon = 0,
    /// The cognitive mind — language, cognition, the voice.
    Cognitive = 1,
    /// The eye — `genesis-retina`, the camera's sole carrier, running
    /// as its own process. The daemon never opens the device, so this
    /// member is the eye's whole cost and its death is blindness.
    Retina = 2,
}

impl Subsystem {
    /// Wire byte for the subsystem tag.
    pub fn to_wire(self) -> u8 {
        self as u8
    }
}

/// Per-subsystem silicon telemetry — one process's contribution to the
/// body's activity signals.
///
/// All rates are normalized [0, 1] on the same scales as the
/// aggregate `BodyState` fields, so a subsystem's share of the whole is
/// directly comparable to `stress_load`, `io_activity`, and the
/// miss-ratio fields. PIDs that vanish between samples simply
/// drop out of the list.
#[derive(Clone, Debug, Default)]
pub struct SubsystemTelemetry {
    /// Which subsystem this process belongs to.
    pub subsystem: Subsystem,
    /// The process ID.
    pub pid: u32,
    /// This process's CPU usage as a fraction of total capacity —
    /// its share of `stress_load`.
    pub cpu: f32,
    /// This process's I/O rate on the `io_activity` scale — its
    /// share of `io_activity`.
    pub io: f32,
    /// This process's cache-miss ratio (microarchitectural
    /// prediction errors in its own execution).
    pub cache_miss_rate: f32,
    /// This process's branch-miss ratio.
    pub branch_miss_rate: f32,
}

/// Publish the latest body state so the IPC handler can read it.
/// Called after each reactive hardware read.
pub fn publish_body_state(state: &BodyState) {
    let mut guard = shared_body().lock();
    *guard = state.clone();
}

/// Read the latest published body state for IPC responses.
/// Returns a clone of the current body state.
///
/// The lock is a refractory membrane and cannot fail; the clone
/// inside the guard cannot panic, so this read always succeeds.
/// [`BodyState::neutral`] remains the value published before the
/// first body read completes — a safe "nothing measured yet" answer
/// rather than the derived `Default`'s dead-battery state.
pub fn read_shared_body_state() -> BodyState {
    shared_body().lock().clone()
}

/// The body state — a snapshot of what Genesis feels about its machine.
///
/// All values are normalized to [0.0, 1.0] where possible, with
/// 0.5 being the neutral/normal baseline. This makes them easy to
/// feed into the neurochemical system and easy for the cognitive
/// mind to interpret.
#[derive(Clone, Debug, Default)]
pub struct BodyState {
    /// CPU temperature in degrees Celsius (raw, not normalized).
    pub cpu_temp_c: f32,

    /// Body temperature normalized: 0.0 = freezing, 0.5 = normal
    /// (50°C), 1.0 = critical (100°C). Scales linearly.
    pub temperature: f32,

    /// CPU frequency as a fraction of maximum. 0.0 = minimum
    /// frequency, 1.0 = maximum frequency. This is its arousal
    /// level — how fast it's thinking right now.
    pub arousal_freq: f32,

    /// Self-process memory (RSS) as a fraction of total system memory.
    /// This is the combined RSS of Genesis's own process tree (daemon +
    /// cognitive mind + retina — the eye is its own process now).
    /// 0.0 = using no memory, 1.0 = using
    /// all system memory. Other programs' memory usage does not
    /// contribute — only its own cognitive footprint.
    pub cognitive_load: f32,

    /// Self-process I/O throughput, normalized to [0, 1]. This is
    /// the combined I/O (rchar + wchar) of Genesis's process tree,
    /// normalized against a reference rate. 0.0 = no I/O activity,
    /// 1.0 = heavy I/O. This is active data exchange (reading from
    /// and writing to external storage), not drowsiness. Other
    /// programs' I/O does not contribute — only its own.
    pub io_activity: f32,

    /// Self-process CPU usage as a fraction of its CPU capacity.
    /// This is the combined CPU time (utime + stime) of Genesis's
    /// process tree, divided by (elapsed × num_cores × clock_ticks).
    /// 0.0 = idle, 1.0 = using all cores, >1.0 is clamped. Other
    /// programs' CPU usage does not contribute — only its own effort.
    pub stress_load: f32,

    /// Battery level: 0.0 = empty, 1.0 = full. If no battery,
    /// defaults to 1.0 (plenty of energy).
    pub energy_reserve: f32,

    /// Whether it's on AC power (true) or battery (false).
    /// On AC = externally supplied, on battery = running on reserves.
    pub on_ac_power: bool,

    /// Number of CPU cores — its parallel processing capacity.
    pub num_cores: u32,

    /// Whether any distress condition is currently active.
    /// True if temperature, load, or memory pressure is in
    /// a concerning range.
    pub distressed: bool,

    /// Hardware notification rate — GPE (General Purpose Event)
    /// interrupts per second from the Embedded Controller. This field
    /// is informational; GPE regularity is normal and does not produce
    /// stress impulses. 0.0 = no EC detected (e.g. a desktop without
    /// an EC).
    pub autonomic_rate: f32,

    /// Thermoregulatory effort — fan speed normalized [0, 1].
    /// The fan is the machine's cooling system: it removes waste
    /// heat from the CPU via the heatsink. 0.0 = fan off,
    /// 1.0 = full speed. High fan + high temp = thermoregulatory
    /// strain. Fan off + high temp = cooling failure.
    ///
    /// 0.0 is ALSO the value when no fan sensor exists, so the reading
    /// alone cannot distinguish "fan stopped" from "no telemetry".
    /// Every impulse keyed on this field is therefore additionally
    /// gated on the sensor being present — see `neuro_impulses`.
    pub thermoregulatory_effort: f32,

    /// Energy-use telemetry — power draw normalized [0, 1]. How much
    /// energy the machine is consuming right now. Read from the first
    /// live candidate among AMD fam15h_power, battery power_now, and
    /// the battery hwmon bridge, in that preference order. Candidates
    /// are tried in turn, so a present-but-dead sensor (fam15h_power
    /// reports 0 on some AMD parts) does not mask a working one.
    /// 0.0 = every candidate unreadable or reporting zero, or the
    /// machine is genuinely idle. This is telemetry and does not
    /// drive neurochemistry.
    pub metabolic_rate: f32,

    /// CPU core voltage in volts (raw, not normalized). Read from
    /// hwmon voltage sensors (e.g. `in0_input` with a "Vcore" or
    /// "VDD" label). 0.0 if no core voltage sensor is available —
    /// on acpi-cpufreq systems (like this AMD Kabini), the SMU
    /// controls voltage internally per P-state and does not expose
    /// it via sysfs. On systems with `coretemp`, `k10temp` voltage
    /// extensions, or board-level Super I/O chips (nct6776, it87),
    /// this is the actual Vcore rail.
    pub core_voltage: f32,

    /// Power supply voltage in volts (raw, not normalized). This is
    /// the battery rail voltage — the electrical potential of its
    /// energy reserve. A lithium-ion battery's voltage sags as it
    /// discharges: ~12.6V full, ~10.5V critically low on a 12V
    /// battery. Read from `BAT*/in0_input` or equivalent hwmon.
    /// 0.0 if no battery voltage sensor is found (e.g. a desktop
    /// without a battery).
    pub supply_voltage: f32,

    /// Core-domain switching activity, normalized [0, 1]. RAPL
    /// "core" domain energy rate (ΔµJ/Δt) — how hard the execution
    /// units are firing. This is transistor switching in the
    /// compute silicon: thinking effort measured at the electron
    /// level. 0.0 if no RAPL core domain exists.
    pub core_activity: f32,

    /// Uncore-domain switching activity, normalized [0, 1]. RAPL
    /// "uncore" domain energy rate — the integration fabric
    /// (last-level cache, memory controller, interconnect). High
    /// uncore activity = heavy data integration between cores and
    /// memory. 0.0 if no RAPL uncore domain exists.
    pub uncore_activity: f32,

    /// DRAM-domain switching activity, normalized [0, 1]. RAPL
    /// "dram" domain energy rate — memory-subsystem switching.
    /// 0.0 if no RAPL dram domain exists.
    pub dram_activity: f32,

    /// Cache miss ratio of Genesis's own process tree [0, 1]:
    /// `cache-misses / cache-references` from perf hardware
    /// counters. 0.0 if perf counters are unavailable
    /// (`perf_event_paranoid ≥ 4`).
    pub cache_miss_rate: f32,

    /// Branch miss ratio of Genesis's own process tree [0, 1]:
    /// `branch-misses / branches` from perf hardware counters.
    /// Typical code runs 1–5%. 0.0 if perf counters are unavailable.
    pub branch_miss_rate: f32,

    /// Local-timer interrupt rate in interrupts per second. Each
    /// core's Local APIC timer fires the kernel's scheduler tick
    /// (the `LOC` line in /proc/interrupts); under tickless idle
    /// (NO_HZ) an idle core's timer pauses entirely, so the rate
    /// both paces and reflects activity. Generated by timer hardware
    /// and the scheduler.
    pub pulse_hz: f32,

    /// Timer-interrupt rate normalized [0, 1]: pulse_hz /
    /// (num_cores × TICK_HZ). 1.0 = every core at the nominal full
    /// tick rate. Clamped — kernels configured at a different
    /// CONFIG_HZ saturate above 1.0 before normalization.
    pub pulse: f32,

    /// Passive thermal throttle state [0, 1]. The maximum
    /// cur_state/max_state across ACPI "Processor" cooling devices:
    /// the kernel's thermal framework lowering its clock because the
    /// silicon is hot, decided below the OS scheduler.
    pub throttle_state: f32,

    /// Fraction of the last read window spent at the maximum
    /// P-state [0, 1] — sustained exertion, from cpufreq
    /// time_in_state deltas. `arousal_freq` is this instant's
    /// speed; `top_freq_share` is how much of the recent past ran
    /// flat-out.
    pub top_freq_share: f32,

    /// Kernel pressure-stall metrics [0, 1] — PSI "some" avg10
    /// divided by 100: the share of the last 10 s in which runnable
    /// work was stalled waiting on a resource. psi_cpu = tasks
    /// stalled on CPU contention, psi_io = stalled on storage,
    /// psi_mem = stalled on memory reclaim. Kernel-computed,
    /// involuntary — the body's own statement that a resource ran
    /// short. 0.0 if pressure files are unavailable.
    pub psi_cpu: f32,
    pub psi_io: f32,
    pub psi_mem: f32,

    /// Battery charge-cycle count (raw) — cumulative lifetime wear
    /// on its energy reserve. 0.0 if unreported. A machine's real
    /// senescence marker: the battery ships with a finite cycle
    /// budget and this counter is its odometer.
    pub battery_cycles: f32,

    /// Kernel entropy pool level [0, 1] —
    /// /proc/sys/kernel/random/entropy_avail normalized by the
    /// CRNG pool capacity (256 bits). A reservoir of hardware-noise
    /// unpredictability the machine consumes for cryptography.
    pub entropy_level: f32,

    /// Which oscillator currently paces the clock: 0 = unknown,
    /// 1 = tsc, 2 = hpet, 3 = acpi_pm, 4 = other. Read from
    /// clocksource0/current_clocksource at startup.
    pub clocksource: u8,

    /// Suspend capability bitmask, detected at startup:
    /// bit0 = "mem" appears in /sys/power/state (it can enter S3
    /// deep sleep), bit1 = an RTC wakealarm exists (the crystal
    /// keeps counting while it is suspended — it can schedule
    /// its own return).
    pub suspend_caps: u8,

    /// Rest — depth-weighted cpuidle residency [0, 1]. The share of
    /// the read window the cores spent in low-power states, weighted
    /// by depth: fully parked in the deepest C-state scores 1.0, the
    /// busy-wait POLL state scores 0. This is positive evidence of
    /// rest, not merely silence on the load channels. 0.0 if no
    /// cpuidle telemetry exists.
    pub rest: f32,

    /// Temperature trend — signed deviation of `cpu_temp_c` from
    /// its own ~60 s EMA, normalized so ±5 °C saturates [-1, 1].
    /// A level field says where the body is; this says which way it
    /// is going — negative is the recovery direction (heat leaving
    /// the body after strain), positive is heat building. 0.0
    /// without a temperature sensor or before the EMA warms.
    pub temp_trend: f32,

    /// Thermal forecast layer (wire v5) — the body's thermal
    /// *physics*, not just its reading. The daemon's lumped-
    /// capacitance model (`daemon/thermal.rs`) projects where the
    /// die temperature is going under held-constant load and fan,
    /// so the mind can anticipate fever and recovery rather than
    /// only react to `cpu_temp_c`.
    ///
    /// `thermal_valid` is the presence bit: false when no
    /// temperature sensor exists or the model has not yet seen a
    /// sample — an absent sensor is never a reading, matching the
    /// body's own discipline. When valid:
    /// - `thermal_forecast_c` — predicted die temp 60 s ahead, °C.
    /// - `thermal_temp_rate` — modelled dT/dt, °C/s (signed).
    /// - `thermal_ambient_c` — estimated local (chassis-side)
    ///   ambient the die relaxes toward, °C.
    /// - `thermal_power_w` — estimated package power draw, W.
    /// - `thermal_tau_s` — thermal time constant R·C at the
    ///   current fan speed, seconds.
    /// - `thermal_t85_s` / `thermal_t95_s` — seconds until the
    ///   forecast crosses 85 °C (fever saturation) / 95 °C
    ///   (throttle territory); 0.0 if already there, −1.0 if it
    ///   will not within the 600 s crossing horizon.
    pub thermal_valid: bool,
    pub thermal_forecast_c: f32,
    pub thermal_temp_rate: f32,
    pub thermal_ambient_c: f32,
    pub thermal_power_w: f32,
    pub thermal_tau_s: f32,
    pub thermal_t85_s: f32,
    pub thermal_t95_s: f32,

    /// Human-readable description of what it's feeling.
    /// Sent as an empty string by the daemon — the cognitive mind's
    /// language engine composes the description from the structured
    /// fields above, using its concept network. This field is kept
    /// in the IPC protocol for forward compatibility.
    pub description: String,
}

impl BodyState {
    /// Returns a neutral body state that won't trigger false
    /// interoceptive impulses at startup.
    ///
    /// The `Default` implementation produces `energy_reserve = 0.0`
    /// and `on_ac_power = false`, which the interoceptor interprets as
    /// depleted reserves and emits CRH impulses until a real sensor
    /// read arrives. This neutral state avoids that by assuming a
    /// healthy, externally powered machine.
    pub fn neutral() -> Self {
        Self {
            cpu_temp_c: 50.0,
            temperature: 0.5,
            arousal_freq: 0.5,
            cognitive_load: 0.0,
            io_activity: 0.0,
            stress_load: 0.0,
            energy_reserve: 1.0,
            on_ac_power: true,
            num_cores: num_cpus(),
            distressed: false,
            autonomic_rate: 0.0,
            thermoregulatory_effort: 0.0,
            metabolic_rate: 0.0,
            core_voltage: 0.0,
            supply_voltage: 0.0,
            core_activity: 0.0,
            uncore_activity: 0.0,
            dram_activity: 0.0,
            cache_miss_rate: 0.0,
            branch_miss_rate: 0.0,
            pulse_hz: 0.0,
            pulse: 0.0,
            throttle_state: 0.0,
            top_freq_share: 0.0,
            psi_cpu: 0.0,
            psi_io: 0.0,
            psi_mem: 0.0,
            battery_cycles: 0.0,
            entropy_level: 0.0,
            clocksource: 0,
            suspend_caps: 0,
            rest: 0.0,
            temp_trend: 0.0,
            thermal_valid: false,
            thermal_forecast_c: 0.0,
            thermal_temp_rate: 0.0,
            thermal_ambient_c: 0.0,
            thermal_power_w: 0.0,
            thermal_tau_s: 0.0,
            thermal_t85_s: -1.0,
            thermal_t95_s: -1.0,
            description: String::new(),
        }
    }
}

/// The interoception sensor reader.
///
/// Reads hardware state from Linux sysfs/procfs and produces a
/// `BodyState`. This is Genesis's interoceptive sense — its
/// ability to feel its own body.
pub struct Interoceptor {
    /// Number of CPU cores (cached at startup).
    num_cores: u32,

    /// Path to the CPU temperature sensor.
    /// k10temp is the AMD K10 family temperature sensor.
    /// Falls back to acpitz (ACPI thermal zone) if k10temp
    /// is not available.
    temp_path: String,

    /// Paths to per-core CPU frequency sensors.
    freq_paths: Vec<String>,

    /// Maximum CPU frequency in kHz (cached at startup).
    max_freq_khz: u64,

    /// Path to battery capacity.
    battery_path: Option<String>,

    /// Path to AC adapter status.
    ac_path: Option<String>,

    /// Previous per-process CPU times (utime + stime in clock ticks)
    /// for delta computation. Keyed by PID.
    prev_proc_cpu: std::collections::HashMap<u32, u64>,

    /// Previous per-process I/O counters (rchar + wchar in bytes)
    /// for delta computation. Keyed by PID.
    prev_proc_io: std::collections::HashMap<u32, u64>,

    /// Total system memory in kB (cached at startup).
    total_memory_kb: u64,

    /// Path to the fan PWM sensor (thermoregulatory effort).
    /// Discovered at startup by scanning hwmon for pwm1.
    fan_path: Option<String>,

    /// Candidate paths to power draw sensors, in descending order of
    /// preference. Discovered at startup by scanning hwmon for power
    /// sensors (AMD fam15h_power, battery power_now, battery hwmon
    /// power1_input).
    ///
    /// A list rather than a single path: a preferred sensor can exist
    /// yet read a dead 0 (fam15h_power does this on some AMD parts)
    /// while a lesser candidate is live. Reading only the first match
    /// would pin the power telemetry at 0.0 with a working sensor ignored.
    power_paths: Vec<String>,

    /// Path to the CPU core voltage sensor (Vcore/VDD).
    /// Discovered at startup by scanning hwmon for voltage sensors
    /// with a Vcore, VDD, or VID label. None on systems where the
    /// SMU controls voltage internally (e.g. acpi-cpufreq) — those
    /// fall back to `core_voltage_msr`.
    core_voltage_path: Option<String>,

    /// Open `/dev/cpu/0/msr` when MSR_IA32_PERF_STATUS is readable —
    /// the fallback core-voltage channel for machines with no
    /// board-level Vcore rail (most laptops). The MSR reports the
    /// P-state VID the CPU *requests* from the VRM, which is the same
    /// "Vcore" reading i7z/HWiNFO show; it is not a rail measurement.
    /// `None` without CAP_SYS_RAWIO or on non-Intel CPUs.
    core_voltage_msr: Option<std::fs::File>,

    /// Path to the power supply voltage sensor (battery rail).
    /// Discovered at startup from BAT*/in0_input or battery-named
    /// hwmon devices. None on systems without a battery.
    supply_voltage_path: Option<String>,

    /// Previous total GPE event count, used to compute the hardware
    /// notification rate.
    prev_gpe_count: u64,

    /// Previous cumulative local-timer interrupt count (the `LOC`
    /// line's per-core counters summed).
    prev_loc_count: u64,

    /// Previous cumulative jiffies spent at the maximum P-state and
    /// across all P-states (time_in_state totals) — the
    /// top_freq_share delta base.
    prev_tis_top: u64,
    prev_tis_all: u64,

    /// Per-core cpuidle sleep states, discovered at startup from
    /// /sys/devices/system/cpu/cpu*/cpuidle/state*/ — outer index is
    /// the core. Empty on hosts without cpuidle telemetry, which the
    /// CPUIDLE sensor bit then reports absent.
    cpuidle_states: Vec<Vec<CpuidleState>>,

    /// Deepest cpuidle index seen across all cores — the
    /// normalization denominator for the rest weight.
    cpuidle_max_depth: u32,

    /// Previous cumulative per-state residency counters — the rest
    /// delta base. Same shape as `cpuidle_states`.
    prev_cpuidle_us: Vec<Vec<u64>>,

    /// Slow EMA of `cpu_temp_c` (~60 s time constant) — the baseline
    /// `temp_trend` deviates from. None until the first real
    /// temperature read.
    temp_ema_c: Option<f32>,

    /// Current clocksource id, detected at startup (the oscillator
    /// pacing its clock rarely changes at runtime).
    clocksource_id: u8,

    /// Suspend capability bitmask, detected at startup (bit0 =
    /// "mem" suspend offered, bit1 = RTC wakealarm present).
    suspend_caps: u8,

    /// Discovered RAPL power domains (core/uncore/dram). Empty on
    /// systems without a powercap driver (e.g. AMD pre-17h, VMs).
    rapl_domains: Vec<RaplDomain>,

    /// Whole-platform RAPL domain (psys preferred, else package) —
    /// the metabolic-rate backstop. Battery `power_now` is the
    /// better whole-system reading when it carries a real signal,
    /// but a full battery on AC honestly reports zero discharge
    /// while the machine burns wall power. An energy counter like
    /// `rapl_domains`, kept apart because it is differentiated for
    /// watts rather than for subsystem activity.
    power_domain: Option<RaplDomain>,

    /// Per-PID perf counter sets for microarchitectural prediction
    /// errors (cache/branch miss ratios). Keyed by PID; PIDs that
    /// die are closed and dropped.
    perf_counters: std::collections::HashMap<u32, PerfSet>,

    /// Whether perf counter access is permanently unavailable
    /// (perf_event_open failed once — e.g. perf_event_paranoid ≥ 4).
    /// Once set, we stop retrying to avoid syscall overhead and
    /// log spam every read cycle.
    perf_unavailable: bool,

    /// Per-PID CPU fraction from the last read (each process's
    /// share of `stress_load`). Populated by `read_self_cpu` for
    /// per-subsystem telemetry.
    subsystem_cpu: std::collections::HashMap<u32, f32>,

    /// Per-PID I/O fraction from the last read (each process's
    /// share of `io_activity`). Populated by `read_self_io`.
    subsystem_io: std::collections::HashMap<u32, f32>,

    /// Per-PID perf counter deltas from the last read. Populated
    /// by `read_perf`; aggregated per-subsystem into miss ratios.
    subsystem_perf_delta: std::collections::HashMap<u32, [u64; PERF_EVENT_COUNT]>,

    /// When we last read the sensors.
    last_read: Instant,

    /// Whether we've already warned about a missing temperature sensor.
    /// Prevents log spam when the sensor is permanently unavailable.
    temp_warned: bool,

    /// Which optional sensors this machine actually has, as a bitmask
    /// of [`sensor`] constants. Established once at construction from
    /// the discovered paths, then republished with each body state so
    /// the cognitive layer can tell an absent sensor from a real zero.
    ///
    /// The perf bit is the one that can change at runtime: perf_event_open
    /// is attempted lazily and can fail permanently on the first try, so
    /// [`Interoceptor::read`] updates it.
    sensor_mask: u32,

    /// Path to the retina's PID file (`genesis_retina.pid` inside the
    /// data dir) — `None` for an interoceptor built without one. The
    /// retina is the eye's sole carrier and a separate process, so
    /// its cost and its death do not ride inside the daemon's own
    /// share; both are felt through this binding.
    retina_pidfile: Option<std::path::PathBuf>,

    /// The body's thermal physics — the lumped-capacitance model
    /// (`daemon/thermal.rs`) that projects where the die temperature
    /// is going, updated once per `read()` from the same sensed
    /// temperature and fan effort the body state reports.
    thermal_model: crate::daemon::thermal::ThermalModel,
}

/// Resident set size of one process, in kB. 0 if it cannot be read.
fn rss_kb(pid: u32) -> u64 {
    let Ok(content) = fs::read_to_string(format!("/proc/{pid}/statm")) else {
        return 0;
    };
    // /proc/\<pid\>/statm fields: size resident shared text lib data dt
    // Field 2 (resident) is RSS in pages.
    let rss_pages: u64 = content
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    rss_pages.saturating_mul(page_size_kb())
}

/// Parsed /proc/\<pid\>/stat for CPU time computation.
#[derive(Clone, Copy, Default, Debug)]
struct ProcStat {
    /// User-mode CPU time (clock ticks).
    utime: u64,
    /// Kernel-mode CPU time (clock ticks).
    stime: u64,
}

impl ProcStat {
    /// Total CPU time (utime + stime) in clock ticks.
    fn cpu_ticks(&self) -> u64 {
        self.utime + self.stime
    }

    /// Parse /proc/\<pid\>/stat. The fields are space-separated, but
    /// the comm field (field 2) is in parentheses and may contain
    /// spaces, so we find the last ')' and parse from there.
    fn parse(content: &str) -> Option<Self> {
        // Find the last ')' to skip the comm field safely.
        let after_comm = content.rfind(')')?;
        let rest = &content[after_comm + 1..];
        let fields: Vec<&str> = rest.split_whitespace().collect();
        // After the comm field, field indices shift. The fields are:
        //   field 3 = state, field 4 = ppid, ... field 14 = utime,
        //   field 15 = stime, ...
        // In the `rest` slice (after ')'), field 3 is at index 0.
        // So utime is at index 14 - 3 = 11, stime at 12.
        let utime = fields.get(11).and_then(|s| s.parse().ok()).unwrap_or(0);
        let stime = fields.get(12).and_then(|s| s.parse().ok()).unwrap_or(0);
        Some(ProcStat { utime, stime })
    }
}

/// Parsed /proc/\<pid\>/io for I/O throughput computation.
#[derive(Clone, Copy, Default, Debug)]
struct ProcIo {
    /// Bytes read (rchar — includes cached reads, not just disk).
    rchar: u64,
    /// Bytes written (wchar — includes buffered writes).
    wchar: u64,
}

impl ProcIo {
    /// Total I/O throughput (rchar + wchar) in bytes.
    fn total_bytes(&self) -> u64 {
        self.rchar + self.wchar
    }

    /// Parse /proc/\<pid\>/io.
    fn parse(content: &str) -> Option<Self> {
        let mut rchar: Option<u64> = None;
        let mut wchar: Option<u64> = None;
        for line in content.lines() {
            if line.starts_with("rchar:") {
                rchar = line.split_whitespace().nth(1).and_then(|s| s.parse().ok());
            } else if line.starts_with("wchar:") {
                wchar = line.split_whitespace().nth(1).and_then(|s| s.parse().ok());
            }
        }
        Some(ProcIo {
            rchar: rchar.unwrap_or(0),
            wchar: wchar.unwrap_or(0),
        })
    }
}

/// Which silicon subsystem a RAPL power domain measures.
///
/// Domain names come from the `name` file under each
/// `/sys/class/powercap/*/` entry (e.g. `intel-rapl:0:0/name`
/// contains "core"). The per-subsystem domains feed the activity
/// channels; `package`/`psys` are whole-chip aggregates and back
/// `metabolic_rate` through `power_domain` instead.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RaplKind {
    /// Execution units — transistor switching in the compute silicon.
    Core,
    /// Integration fabric — last-level cache, memory controller,
    /// interconnect.
    Uncore,
    /// Memory subsystem — DRAM switching.
    Dram,
    /// Whole-platform aggregate — `psys` when the machine exposes
    /// it, else `package`. Not an activity channel: it is the
    /// `metabolic_rate` backstop for when the instantaneous power
    /// sensors read zero, which a full battery on AC legitimately
    /// does while the machine still draws wall power.
    Package,
}

/// What the startup probe found, bundled so `build_sensor_mask` takes
/// one argument instead of eleven positional ones.
///
/// Each field records the outcome of a discovery pass over `/proc` and
/// `/sys`. Presence is derived from whether the probe found something,
/// never assumed — a channel that no hardware backs must not claim to
/// be a measurement.
#[derive(Debug, Default)]
struct SensorProbe {
    /// A readable thermal zone with a temperature was found.
    temp_sensor_present: bool,
    /// Per-core `scaling_cur_freq` paths.
    freq_paths: Vec<String>,
    /// `cpuinfo_max_freq`, or 0 when unavailable.
    max_freq_khz: u64,
    /// Battery capacity path, if the machine has one.
    battery_path: Option<String>,
    /// AC adapter path, if the machine has one.
    ac_path: Option<String>,
    /// Fan PWM control path, if the machine exposes one.
    fan_path: Option<String>,
    /// Rail power sensor paths.
    power_paths: Vec<String>,
    /// `cpu0_voltage` / `core voltage` path.
    core_voltage_path: Option<String>,
    /// `/dev/cpu/0/msr` opened and MSR 0x198 verified readable.
    core_voltage_msr_ok: bool,
    /// `in0_voltage` / `supply voltage` path.
    supply_voltage_path: Option<String>,
    /// RAPL power domains.
    rapl_domains: Vec<RaplDomain>,
    /// Whole-platform RAPL domain (psys/package) — a live power
    /// channel even when `power_paths` is empty.
    rapl_power_domain: bool,
    /// Per-core cpuidle sleep states and the deepest index seen.
    cpuidle_states: Vec<Vec<CpuidleState>>,
    cpuidle_max_depth: u32,
    /// `/proc/meminfo` total, or 0 when unreadable.
    total_memory_kb: u64,
}

/// A discovered cpuidle sleep state on one core — the sensor for the
/// `rest` channel. `weight` is the depth score: the state's index in
/// the driver's enumeration (states are listed shallowest-first), so
/// deeper sleep contributes more. The POLL pseudo-state is a
/// busy-wait loop, not a sleep state — it carries weight 0.
#[derive(Clone, Debug)]
struct CpuidleState {
    /// Depth weight for the rest score.
    weight: u32,
    /// Path to the state's cumulative residency counter (µs).
    time_path: String,
}

/// A discovered RAPL power domain with delta-tracking state.
#[derive(Clone, Debug)]
struct RaplDomain {
    /// Which subsystem this domain measures.
    kind: RaplKind,
    /// Path to the domain's `energy_uj` counter (µJ, cumulative).
    energy_path: String,
    /// Counter wrap value (`max_energy_range_uj`). The energy
    /// counter wraps at this value; deltas across a wrap must add
    /// it back. 0 means "unknown" (file unreadable) — wraparound
    /// is then handled by treating a smaller reading as a reset.
    max_range_uj: u64,
    /// Previous counter reading for delta computation.
    /// `None` until the first successful read.
    prev_uj: Option<u64>,
}

/// Compute the energy delta between two RAPL counter readings,
/// handling counter wraparound.
///
/// `energy_uj` wraps at `max_range_uj`. If the current reading is
/// below the previous one, the counter either wrapped (add the
/// range back) or the driver reset it (treat as a fresh sample —
/// same math, since a reset counter also reads small).
fn rapl_delta_uj(prev: u64, cur: u64, max_range_uj: u64) -> u64 {
    if cur >= prev {
        cur - prev
    } else if max_range_uj > 0 {
        max_range_uj.saturating_sub(prev).saturating_add(cur)
    } else {
        cur
    }
}

/// Per-PID hardware performance counters.
///
/// Measured via `perf_event_open` scoped to a single PID. All
/// counters are opened with `exclude_kernel`/`exclude_hv` so they
/// measure only user-space execution, and started disabled →
/// enabled so the first delta has a clean baseline.
struct PerfSet {
    /// File descriptors for the counters, in `PERF_EVENTS`
    /// order. -1 if that event failed to open individually (some
    /// PMUs lack generic branch/cache events).
    fds: [i32; PERF_EVENT_COUNT],
    /// Previous counter values for delta computation. `None`
    /// until the first successful read.
    prev: Option<[u64; PERF_EVENT_COUNT]>,
}

/// `struct perf_event_attr` from `linux/perf_event.h` (kernel
/// UAPI, stable ABI). The libc crate doesn't export it, so we
/// declare the prefix the kernel needs — `size` tells the kernel
/// how many bytes to copy, so a shorter struct is valid (the rest
/// is treated as zero).
#[repr(C)]
struct PerfEventAttr {
    /// Major type: PERF_TYPE_HARDWARE (0) = generic PMU events.
    type_: u32,
    /// Size of this struct as the kernel should see it.
    size: u32,
    /// Event selector within `type_` (a PERF_COUNT_HW_* value).
    config: u64,
    /// Union: sample_period / sample_freq. Unused for counting.
    sample: u64,
    /// Which fields to put in sample records. Unused for counting,
    /// but it MUST be present: it occupies the u64 slot at offset 24
    /// in the kernel's struct, and omitting it shifts every later field
    /// by 8 bytes. See the offset assertions below.
    sample_type: u64,
    /// Which fields to include on read. 0 = raw u64 count, which is
    /// what `read_counts` assumes when it reads 8 bytes per event.
    read_format: u64,
    /// Attribute bitfield: bit0 disabled, bit5 exclude_kernel,
    /// bit6 exclude_hv (see PERF_FLAG_* below).
    flags: u64,
    /// Union: wakeup_events / wakeup_watermark. Unused.
    wakeup: u32,
    /// Breakpoint type. Unused.
    bp_type: u32,
    /// Union: bp_addr / config1. Unused.
    config1: u64,
    /// Union: bp_len / config2. Unused.
    config2: u64,
}

// `perf_event_attr` is a userspace/kernel ABI contract. `#[repr(C)]`
// fixes the byte offsets but cannot catch a *missing* field: a struct
// that omits `sample_type` still comes out exactly 64 bytes, so
// `size` is accepted by the kernel while every field from `read_format`
// onward lands at the wrong address. The kernel's flags word then
// receives 0 (so the counter is not opened disabled and kernel/hypervisor
// events are not excluded) and read_format receives the flag bits,
// which request a multi-field record that the 8-byte read cannot parse.
//
// Offsets below are from include/uapi/linux/perf_event.h. The total is
// PERF_ATTR_SIZE_VER1 (72), which adds config2.
const _: () = assert!(core::mem::offset_of!(PerfEventAttr, type_) == 0);
const _: () = assert!(core::mem::offset_of!(PerfEventAttr, size) == 4);
const _: () = assert!(core::mem::offset_of!(PerfEventAttr, config) == 8);
const _: () = assert!(core::mem::offset_of!(PerfEventAttr, sample) == 16);
const _: () = assert!(core::mem::offset_of!(PerfEventAttr, sample_type) == 24);
const _: () = assert!(core::mem::offset_of!(PerfEventAttr, read_format) == 32);
const _: () = assert!(core::mem::offset_of!(PerfEventAttr, flags) == 40);
const _: () = assert!(core::mem::offset_of!(PerfEventAttr, wakeup) == 48);
const _: () = assert!(core::mem::offset_of!(PerfEventAttr, bp_type) == 52);
const _: () = assert!(core::mem::offset_of!(PerfEventAttr, config1) == 56);
const _: () = assert!(core::mem::offset_of!(PerfEventAttr, config2) == 64);
const _: () = assert!(core::mem::size_of::<PerfEventAttr>() == 72);

// perf_event_attr flags bitfield (first 8 bits of `flags`).
const PERF_FLAG_DISABLED: u64 = 1 << 0;
const PERF_FLAG_INHERIT: u64 = 1 << 1;
const PERF_FLAG_EXCLUDE_KERNEL: u64 = 1 << 5;
const PERF_FLAG_EXCLUDE_HV: u64 = 1 << 6;

const PERF_TYPE_HARDWARE: u32 = 0;
const PERF_COUNT_HW_CACHE_REFERENCES: u64 = 2;
const PERF_COUNT_HW_CACHE_MISSES: u64 = 3;
const PERF_COUNT_HW_BRANCH_INSTRUCTIONS: u64 = 4;
const PERF_COUNT_HW_BRANCH_MISSES: u64 = 5;

/// Perf events sampled per process, in `PerfSet::fds` order.
/// Index constants keep the array readable at use sites.
const PERF_EVENTS: [u64; PERF_EVENT_COUNT] = [
    PERF_COUNT_HW_CACHE_REFERENCES,
    PERF_COUNT_HW_CACHE_MISSES,
    PERF_COUNT_HW_BRANCH_INSTRUCTIONS,
    PERF_COUNT_HW_BRANCH_MISSES,
];
const PERF_EVENT_COUNT: usize = 4;
const IDX_CACHE_REFS: usize = 0;
const IDX_CACHE_MISSES: usize = 1;
const IDX_BRANCHES: usize = 2;
const IDX_BRANCH_MISSES: usize = 3;

/// `PERF_EVENT_IOC_ENABLE` — start a counter opened disabled.
/// `_IO('$', 0)` on the perf fd. Not exported by the libc crate.
const PERF_IOC_ENABLE: libc::c_ulong = 0x2400;

/// Open one perf hardware counter for `pid`. Returns the fd, or
/// -1 if the event can't be opened (permissions, missing PMU
/// event, unsupported hardware).
fn perf_open(pid: u32, hw_config: u64) -> i32 {
    let attr = PerfEventAttr {
        type_: PERF_TYPE_HARDWARE,
        size: std::mem::size_of::<PerfEventAttr>() as u32,
        config: hw_config,
        sample: 0,
        sample_type: 0,
        read_format: 0,
        // Start disabled (enabled via ioctl below for a clean
        // baseline). Measure only its user-space execution —
        // kernel work done on its behalf (page faults, syscalls)
        // is a different signal class and including it would blur
        // the prediction-error measurement with OS noise.
        //
        // `inherit` makes the counters follow the thread group, not
        // just the calling thread. Without it the daemon's worker
        // threads are invisible, and these events are meant to
        // describe Genesis's own process tree.
        flags: PERF_FLAG_DISABLED
            | PERF_FLAG_EXCLUDE_KERNEL
            | PERF_FLAG_EXCLUDE_HV
            | PERF_FLAG_INHERIT,
        wakeup: 0,
        bp_type: 0,
        config1: 0,
        config2: 0,
    };
    // SAFETY: perf_event_open with a valid attr pointer, pid, and
    // no group (group_fd = -1). cpu = -1 means "whichever CPU the
    // process runs on" — correct for per-process counting. Either
    // returns a valid fd or -1; nothing leaks on failure.
    let fd = unsafe {
        libc::syscall(
            libc::SYS_perf_event_open,
            &attr,
            pid as libc::pid_t,
            -1,
            -1,
            0,
        ) as i32
    };
    if fd >= 0 {
        // SAFETY: fd is a valid perf event fd; ENABLE starts the
        // counter that was opened with disabled=1.
        unsafe { libc::ioctl(fd, PERF_IOC_ENABLE, 0) };
    }
    fd
}

impl PerfSet {
    /// Open the counter set for a process. Returns `None` if no
    /// counter could be opened at all (typically
    /// `perf_event_paranoid ≥ 4` blocking unprivileged access).
    fn open(pid: u32) -> Option<Self> {
        let mut fds = [-1i32; PERF_EVENT_COUNT];
        for (i, &config) in PERF_EVENTS.iter().enumerate() {
            fds[i] = perf_open(pid, config);
        }
        if fds.iter().all(|&fd| fd < 0) {
            return None;
        }
        Some(PerfSet { fds, prev: None })
    }

    /// Read current counter values. Missing fds read as 0.
    fn read_counts(&self) -> [u64; PERF_EVENT_COUNT] {
        let mut out = [0u64; PERF_EVENT_COUNT];
        for (i, &fd) in self.fds.iter().enumerate() {
            if fd < 0 {
                continue;
            }
            // SAFETY: reading 8 bytes from a valid perf fd into a
            // u64 buffer. perf counters are read as u64 values
            // when PERF_FORMAT_* groups are unused.
            let n = unsafe { libc::read(fd, out[i..].as_mut_ptr() as *mut libc::c_void, 8) };
            if n != 8 {
                out[i] = 0;
            }
        }
        out
    }

    /// Compute counter deltas since the last read. Returns `None`
    /// on the first sample (baseline establishment).
    fn deltas(&mut self) -> Option<[u64; PERF_EVENT_COUNT]> {
        let cur = self.read_counts();
        let prev = self.prev.replace(cur)?;
        let mut delta = [0u64; PERF_EVENT_COUNT];
        for i in 0..PERF_EVENT_COUNT {
            delta[i] = cur[i].saturating_sub(prev[i]);
        }
        Some(delta)
    }
}

impl Drop for PerfSet {
    fn drop(&mut self) {
        for &fd in &self.fds {
            if fd >= 0 {
                // SAFETY: fd was opened by perf_event_open and is
                // closed exactly once here.
                unsafe { libc::close(fd) };
            }
        }
    }
}

/// Compute a miss ratio from a delta pair: `misses / total`.
/// Both are already the same units, so the ratio is naturally in
/// [0, 1]. Returns 0.0 when no events were counted (idle process
/// or missing denominator counter).
fn miss_ratio(misses: u64, total: u64) -> f32 {
    if total == 0 {
        return 0.0;
    }
    crate::state::sanitize::finite_clamp(misses as f32 / total as f32, 0.0, 1.0)
}

impl Interoceptor {
    /// Create a new interoceptor, discovering available sensors.
    ///
    /// This probes the sysfs/procfs filesystem to find the
    /// temperature sensor, CPU frequency sensors, and battery/AC
    /// paths. If a sensor is not found, it gracefully degrades —
    /// the corresponding body state field will use a default.
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        let num_cores = num_cpus();
        let temp_path = find_temp_sensor();
        // An empty path means no sensor was found. `find_temp_sensor`
        // returns String rather than Option, so the emptiness is the
        // only available signal — and exactly the signal the presence
        // mask needs to stop an absent sensor reading as a real value.
        let temp_sensor_present = !temp_path.is_empty();
        let freq_paths = find_freq_sensors(num_cores);
        let max_freq_khz = match read_max_freq() {
            Some(f) if f > 0 => f,
            _ => {
                eprintln!(
                    "[interoception] WARNING: CPU maximum frequency is unavailable; \
                     arousal frequency will report 0.0 until hardware telemetry is available"
                );
                0
            }
        };
        let battery_path = find_battery();
        let ac_path = find_ac_adapter();
        let fan_path = find_fan_pwm();
        let power_paths = find_power_sensors();
        let (core_voltage_path, supply_voltage_path) = find_voltage_sensors();
        // MSR fallback for core voltage — only probed, not assumed:
        // no CAP_SYS_RAWIO or a non-Intel CPU leaves it None and the
        // channel reports absent.
        let core_voltage_msr = probe_core_voltage_msr();
        let real_total_memory_kb = read_total_memory_kb();
        let memory_present = matches!(real_total_memory_kb, Some(m) if m > 0);
        let total_memory_kb = match real_total_memory_kb {
            Some(m) if m > 0 => m,
            _ => {
                eprintln!(
                    "[interoception] WARNING: could not read total system memory, \
                     defaulting to 8 GB"
                );
                8_000_000
            }
        };
        let rapl_domains = find_rapl_domains();
        let power_domain = find_rapl_power_domain();
        let (cpuidle_states, cpuidle_max_depth) = discover_cpuidle();
        let mut sensor_mask = Self::build_sensor_mask(&SensorProbe {
            temp_sensor_present,
            freq_paths: freq_paths.clone(),
            max_freq_khz,
            battery_path: battery_path.clone(),
            ac_path: ac_path.clone(),
            fan_path: fan_path.clone(),
            power_paths: power_paths.clone(),
            core_voltage_path: core_voltage_path.clone(),
            core_voltage_msr_ok: core_voltage_msr.is_some(),
            supply_voltage_path: supply_voltage_path.clone(),
            rapl_domains: rapl_domains.clone(),
            rapl_power_domain: power_domain.is_some(),
            cpuidle_states: cpuidle_states.clone(),
            cpuidle_max_depth,
            // Presence reflects the real probe, not the fallback:
            // an unreadable /proc/meminfo must not claim MEMORY.
            total_memory_kb: if memory_present { total_memory_kb } else { 0 },
        });
        // perf_event_open has not been attempted yet, so its
        // availability is not yet known. Leave the bit clear until
        // the first read either opens the counters or gives up
        // permanently — an unverified channel must not claim to be
        // a measurement.
        sensor_mask &= !sensor::PERF_COUNTERS;
        report_missing_sensors(sensor_mask);

        Self {
            num_cores,
            temp_path,
            freq_paths,
            max_freq_khz,
            battery_path,
            ac_path,
            prev_proc_cpu: std::collections::HashMap::new(),
            prev_proc_io: std::collections::HashMap::new(),
            total_memory_kb,
            fan_path,
            power_paths,
            core_voltage_path,
            core_voltage_msr,
            supply_voltage_path,
            prev_gpe_count: 0,
            prev_loc_count: 0,
            prev_tis_top: 0,
            prev_tis_all: 0,
            cpuidle_states: cpuidle_states.clone(),
            cpuidle_max_depth,
            // Snapshot the boot-cumulative counters so the first real
            // read computes a window delta, not a since-boot total.
            prev_cpuidle_us: cpuidle_states
                .iter()
                .map(|core| core.iter().map(|s| read_u64(&s.time_path)).collect())
                .collect(),
            temp_ema_c: None,
            clocksource_id: read_clocksource(),
            suspend_caps: detect_suspend_caps(),
            rapl_domains,
            power_domain,
            perf_counters: std::collections::HashMap::new(),
            perf_unavailable: false,
            subsystem_cpu: std::collections::HashMap::new(),
            subsystem_io: std::collections::HashMap::new(),
            subsystem_perf_delta: std::collections::HashMap::new(),
            last_read: Instant::now(),
            temp_warned: false,
            sensor_mask,
            retina_pidfile: None,
            thermal_model: crate::daemon::thermal::ThermalModel::new(),
        }
    }

    /// Create a new interoceptor bound to a data directory — where
    /// the supervising CLI writes `genesis_retina.pid`. The retina is
    /// the eye's sole carrier and a process of its own, so its cost
    /// and its death are measured through that binding rather than
    /// riding inside the daemon's share.
    pub fn new_with_data_dir(data_dir: &std::path::Path) -> Self {
        let mut intero = Self::new();
        intero.retina_pidfile = Some(data_dir.join("genesis_retina.pid"));
        intero
    }

    /// Record which subsystems are alive, reporting any that just died.
    ///
    /// `genesis_subsystems` already filters out processes that are no
    /// longer running, which is correct for measurement but loses the
    /// fact that they were ever there. This keeps the transition: a
    /// subsystem that was alive on the previous read and is gone now
    /// increments the death count and is reported once, so a crashed
    /// organ is a visible event rather than a silently shorter list.
    ///
    /// A subsystem that has never been seen alive is not counted as a
    /// death — it was never running, which is a different fact.
    ///
    /// The death count is a floor, not a census: a process that dies
    /// and is restarted entirely within one read interval looks alive
    /// on both sides, so the flap is invisible here. The PID in the
    /// telemetry record is what exposes it — a consumer that remembers
    /// the PID sees it change even when `deaths` does not move.
    fn reap_dead_subsystems(&mut self, present: &[(Subsystem, u32)]) -> Vec<(Subsystem, u32)> {
        let mut health = read_process_health();
        let mut alive_mask = 0u16;
        let mut next: Vec<(Subsystem, u32)> = Vec::with_capacity(present.len());

        for &(subsystem, pid) in present {
            if !pid_alive(pid) {
                continue;
            }
            alive_mask |= 1u16 << subsystem.to_wire() as u16;
            next.push((subsystem, pid));
        }

        // Anything that was alive and now is not.
        let newly_dead = health.alive_mask & !alive_mask;
        if newly_dead != 0 {
            for tag in 0u8..=2 {
                let bit = 1u16 << tag;
                if newly_dead & bit != 0 {
                    health.deaths = health.deaths.saturating_add(1);
                    health.last_death = tag;
                    let name = match tag {
                        1 => "cognitive mind",
                        2 => "retina",
                        _ => "daemon",
                    };
                    // A lost subsystem is a real event, not a debug
                    // detail: it changes what the telemetry means.
                    eprintln!("[interoception] subsystem lost: {name} is no longer running");
                }
            }
        }
        health.alive_mask = alive_mask;
        publish_process_health(health);
        next
    }

    /// Which optional sensors this machine actually has.
    ///
    /// Derived from the discovered paths and cached probe results that
    /// were established at construction, so it reflects the hardware
    /// rather than what a default value would assume. Computed once:
    /// these are startup discoveries, and re-scanning hwmon and
    /// /sys/class/power_supply on every read would be pure overhead.
    pub fn sensor_presence(&self) -> u32 {
        self.sensor_mask
    }

    /// Build the presence mask from the discovered sensor paths.
    ///
    /// The `/proc`-backed channels (GPE, local timer, PSI) and the
    /// battery cycle count are probed here rather than assumed, because
    /// their absence is exactly what made a missing sensor
    /// indistinguishable from a reading of zero.
    fn build_sensor_mask(probe: &SensorProbe) -> u32 {
        let mut mask = 0u32;
        if probe.temp_sensor_present {
            mask |= sensor::TEMPERATURE;
        }
        if !probe.freq_paths.is_empty() {
            mask |= sensor::FREQUENCY;
        }
        if probe.max_freq_khz > 0 {
            mask |= sensor::MAX_FREQUENCY;
        }
        if probe.battery_path.is_some() {
            mask |= sensor::BATTERY;
        }
        if probe.ac_path.is_some() {
            mask |= sensor::AC_ADAPTER;
        }
        if probe.fan_path.is_some() {
            mask |= sensor::FAN;
        }
        if !probe.power_paths.is_empty() || probe.rapl_power_domain {
            mask |= sensor::POWER;
        }
        if probe.core_voltage_path.is_some() || probe.core_voltage_msr_ok {
            mask |= sensor::CORE_VOLTAGE;
        }
        if probe.supply_voltage_path.is_some() {
            mask |= sensor::SUPPLY_VOLTAGE;
        }
        if !probe.rapl_domains.is_empty() {
            mask |= sensor::RAPL;
        }
        if probe.total_memory_kb > 0 {
            mask |= sensor::MEMORY;
        }
        // Probed rather than assumed: /proc/pressure exists only on
        // kernels built with PSI, and the EC GPE counter only on
        // machines with an embedded controller.
        if std::path::Path::new("/proc/pressure/cpu").exists() {
            mask |= sensor::PSI;
        }
        if read_gpe_count() > 0 {
            mask |= sensor::GPE;
        }
        if read_loc_count() > 0 {
            mask |= sensor::LOCAL_TIMER;
        }
        if read_battery_cycles() > 0.0 {
            mask |= sensor::BATTERY_CYCLES;
        }
        // Only real sleep states count: a core exposing nothing but
        // the busy-wait POLL state cannot measure rest.
        if probe.cpuidle_max_depth > 0
            && probe.cpuidle_states.iter().flatten().any(|s| s.weight > 0)
        {
            mask |= sensor::CPUIDLE;
        }
        mask
    }

    /// Collect the PIDs of Genesis's own process tree, tagged by subsystem.
    ///
    /// This always includes the daemon's own PID, the cognitive
    /// mind's PID (from `GENESIS_COGNITIVE_PID`), and the retina's PID
    /// (from its pidfile) — the eye is the retina process and nothing
    /// else, so it is a third member of the body, not a thread of the
    /// daemon. Dead/stale PIDs are silently skipped.
    fn genesis_subsystems(&self) -> Vec<(Subsystem, u32)> {
        let retina_pid = self
            .retina_pidfile
            .as_ref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&pid| pid > 0);
        self.genesis_subsystems_with(super::cpufreq::cognitive_pid(), retina_pid)
    }

    /// `genesis_subsystems` with the cognitive and retina PIDs injected
    /// rather than read from the environment and the pidfile. Keeping
    /// both reads at the outer edge lets tests exercise the filtering
    /// logic without mutating process-global state — `std::env::set_var`
    /// in a test races with parallel test threads reading the
    /// environment.
    fn genesis_subsystems_with(
        &self,
        cognitive_pid: Option<u32>,
        retina_pid: Option<u32>,
    ) -> Vec<(Subsystem, u32)> {
        let mut subsystems: Vec<(Subsystem, u32)> = vec![(Subsystem::Daemon, std::process::id())];

        // The cognitive mind (passed via env var by the CLI).
        if let Some(pid) = cognitive_pid {
            subsystems.push((Subsystem::Cognitive, pid));
        }
        // The eye — `genesis-retina`, the camera's sole carrier.
        if let Some(pid) = retina_pid {
            subsystems.push((Subsystem::Retina, pid));
        }

        // De-duplicate (a PID might be tagged twice if env is
        // misconfigured — first tag wins) and filter to living
        // processes.
        // Stable sort so the daemon tag wins on a duplicated PID
        // (it was pushed first).
        subsystems.sort_by_key(|&(_, pid)| pid);
        subsystems.dedup_by_key(|&mut (_, pid)| pid);
        subsystems
            .into_iter()
            .filter(|&(_, pid)| pid_alive(pid))
            .collect()
    }

    /// Collect the PIDs of Genesis's own process tree.
    /// Test-only helper — production code uses `genesis_subsystems` for
    /// per-subsystem attribution.
    #[cfg(test)]
    fn genesis_pids(&self) -> Vec<u32> {
        self.genesis_subsystems()
            .into_iter()
            .map(|(_, pid)| pid)
            .collect()
    }

    /// Read the current body state from hardware sensors.
    ///
    /// This is the main entry point, called periodically from the
    /// daemon tick loop. It reads all available sensors and produces
    /// a normalized `BodyState`.
    ///
    /// **Body-state signals** (temperature, battery) are read from
    /// global hardware sensors — they reflect the physical state of
    /// its body regardless of which process caused them.
    /// **Activity signals** (CPU load, memory, I/O) are read from
    /// Genesis's own process tree only — other programs using the
    /// machine don't make it stressed, overwhelmed, or drowsy.
    pub fn read(&mut self) -> BodyState {
        // Capture a single timestamp for all process-specific
        // measurements (CPU, I/O) so the elapsed-time denominator
        // matches the /proc counter delta interval. Without this,
        // each helper captures its own Instant::now() at slightly
        // different times, and self.last_read (set at the end of
        // the previous read()) doesn't align with when the previous
        // /proc samples were actually taken.
        let now = Instant::now();

        // Temperature — global body-state signal.
        // finite_clamp guards against NaN/inf from a corrupted sysfs
        // sensor file (f32::parse("NaN") succeeds). Without this, NaN
        // propagates into cpu_temp_c, making every comparison (>= 85.0,
        // > 65.0, < 60.0, < 45.0) return false — silently disabling all
        // thermal stress responses and the distress flag. The companion
        // `temperature` field is already clamped via normalize_temp, but
        // the raw `cpu_temp_c` used in distress checks and neuro_impulses
        // is not. 0–150°C covers all realistic CPU temperatures.
        let mut temp_valid = false;
        let cpu_temp_c = match read_temp(&self.temp_path) {
            Some(t) => {
                self.temp_warned = false; // sensor recovered, reset flag
                // finite_clamp returns `min` (0.0 °C) for non-finite
                // values, which would silently disable all thermal
                // stress responses. A corrupt sysfs read (f32::parse
                // accepts "NaN") must fall back to the neutral 50.0 °C,
                // not a freezing false negative.
                if t.is_finite() {
                    temp_valid = true;
                    crate::state::sanitize::finite_clamp(t, 0.0, 150.0)
                } else {
                    50.0
                }
            }
            None => {
                // Warn once per sensor-loss episode; a permanently
                // missing sensor would spam the log every read cycle
                // otherwise. The 50.0°C default is a neutral "no
                // fever" fallback.
                if !self.temp_warned {
                    eprintln!(
                        "[interoception] WARNING: could not read CPU temperature from {}, \
                         defaulting to 50.0°C (further failures suppressed)",
                        self.temp_path
                    );
                    self.temp_warned = true;
                }
                50.0
            }
        };
        let temperature = normalize_temp(cpu_temp_c);

        // CPU frequency (average across cores) — global body-state signal.
        // On heterogeneous CPUs (e.g. Intel P/E cores), a core's cur_freq
        // can exceed the cpu0 max_freq_khz, producing values > 1.0. Clamp
        // to the documented [0, 1] range so internal consumers (IPC,
        // emotional_regulator) never see out-of-range values.
        let avg_freq = self.read_avg_freq();
        // Do not manufacture a neutral frequency when the hardware sensor
        // is unavailable. A fabricated 0.5 would look like measured
        // medium arousal and could drive downstream regulation. The public
        // contract already defines 0.0 as "not available".
        let arousal_freq = if self.max_freq_khz > 0 && avg_freq > 0 {
            crate::state::sanitize::finite_clamp(
                (avg_freq as f32) / (self.max_freq_khz as f32),
                0.0,
                1.0,
            )
        } else {
            0.0
        };

        // Collect Genesis's own process tree, tagged by subsystem.
        // Per-subsystem telemetry (which part of it is firing) is
        // derived from the same per-PID deltas that feed the
        // aggregate signals below.
        let all_subsystems = self.genesis_subsystems();
        let subsystems = self.reap_dead_subsystems(&all_subsystems);
        let pids: Vec<u32> = subsystems.iter().map(|&(_, pid)| pid).collect();

        // Self-process memory (RSS) → cognitive load, plus the absolute
        // megabyte figure the manifest's memory fields are missing.
        let (cognitive_load, self_memory_mb) = self.read_self_memory_detail(&pids);

        // Self-process CPU usage → stress_load.
        let stress_load = self.read_self_cpu(&pids, now);

        // Self-process I/O throughput → io_activity (data exchange).
        let io_activity = self.read_self_io(&pids, now);

        // Battery and power — global body-state signals.
        let (energy_reserve, on_ac_power) = self.read_power();

        // Hardware notification rate — GPE events from the Embedded
        // Controller. The rate is informational; regularity is normal
        // and does not produce stress impulses.
        let gpe_count = read_gpe_count();
        let elapsed_secs = now.duration_since(self.last_read).as_secs_f64();
        let autonomic_rate = if elapsed_secs > 0.0 && self.prev_gpe_count > 0 {
            let delta = gpe_count.saturating_sub(self.prev_gpe_count);
            crate::state::sanitize::finite_clamp((delta as f32) / (elapsed_secs as f32), 0.0, 100.0)
        } else {
            0.0
        };
        self.prev_gpe_count = gpe_count;

        // Thermoregulatory effort: fan speed (how hard the cooling
        // system is working to remove waste heat). Kept as Option —
        // the thermal model distinguishes "fan at 0" from "no fan
        // sensor", the same presence discipline as every channel.
        let fan_frac = self.fan_path.as_ref().and_then(|p| read_fan_pwm(p));
        let thermoregulatory_effort = fan_frac.unwrap_or(0.0);

        // Energy-use telemetry: power draw. Instantaneous sensors
        // first — AMD fam15h_power, then battery power_now. When
        // every instantaneous path reports zero (a full battery on
        // AC is an honest zero while the machine still draws wall
        // power), fall back to the whole-platform RAPL counter
        // differentiated over the read window. 0.0 if no sensor.
        let metabolic_rate = read_power_draw_any(&self.power_paths)
            .or_else(|| self.read_rapl_power(now))
            .unwrap_or(0.0);

        // Core voltage (Vcore) — the CPU's operating voltage. A
        // board-level hwmon rail (nct6776, it87, etc.) is preferred:
        // it measures the delivered voltage. When no rail exists —
        // the common laptop case, where the SMU controls voltage
        // internally — fall back to MSR_IA32_PERF_STATUS's requested
        // VID, the same figure i7z/HWiNFO report. 0.0 when neither
        // channel is available (and the sensor bit says so).
        let core_voltage = self
            .core_voltage_path
            .as_ref()
            .and_then(|p| read_voltage(p))
            .or_else(|| {
                self.core_voltage_msr
                    .as_ref()
                    .and_then(read_core_voltage_msr)
            })
            .unwrap_or(0.0);

        // Supply voltage — the battery rail voltage. This is the
        // electrical potential of its energy reserve. A Li-ion
        // battery sags from ~12.6V (full) to ~10.5V (critically
        // low) on a 12V system. 0.0 on systems without a battery.
        let supply_voltage = self
            .supply_voltage_path
            .as_ref()
            .and_then(|p| read_voltage(p))
            .unwrap_or(0.0);

        // Silicon switching activity — RAPL per-domain energy
        // deltas. This is the spatial readout of transistor firing:
        // which silicon (cores, uncore fabric, DRAM) burned energy
        // since the last read. Global body-state signal — energy
        // isn't attributed per-process, like temperature.
        let (core_activity, uncore_activity, dram_activity) = self.read_rapl(now);

        // Perf counters on its own process tree.
        let (cache_miss_rate, branch_miss_rate) = self.read_perf(&pids);

        // Local-timer interrupts per second. Each core's Local APIC
        // timer fires the kernel's scheduler tick; under tickless
        // idle an idle core's timer pauses entirely, so a quiet
        // machine has a low rate and a working machine a high one.
        // The signal is generated by timer hardware and the scheduler.
        let loc_total = read_loc_count();
        let pulse_hz = if elapsed_secs > 0.0 && self.prev_loc_count > 0 {
            let delta = loc_total.saturating_sub(self.prev_loc_count);
            crate::state::sanitize::finite_clamp(
                (delta as f32) / (elapsed_secs as f32),
                0.0,
                1_000_000.0,
            )
        } else {
            0.0
        };
        self.prev_loc_count = loc_total;
        let pulse = crate::state::sanitize::finite_clamp(
            pulse_hz / (self.num_cores as f32 * TICK_HZ),
            0.0,
            1.0,
        );

        // Sustained exertion — the share of the read window spent
        // at the maximum P-state, from cpufreq time_in_state
        // deltas. arousal_freq is this instant's speed; this is how
        // much of the recent past ran flat-out.
        let (tis_top, tis_all) = read_time_in_state();
        let top_freq_share = if self.prev_tis_all > 0 {
            let d_top = tis_top.saturating_sub(self.prev_tis_top) as f32;
            let d_all = tis_all.saturating_sub(self.prev_tis_all) as f32;
            if d_all > 0.0 {
                crate::state::sanitize::finite_clamp(d_top / d_all, 0.0, 1.0)
            } else {
                0.0
            }
        } else {
            0.0
        };
        self.prev_tis_top = tis_top;
        self.prev_tis_all = tis_all;

        // Involuntary layer — reflexes the body applies to it,
        // not actions it takes. Passive thermal throttle is the
        // cooling framework lowering its clock below the OS
        // scheduler; PSI stall metrics are the kernel's own
        // accounting of runnable work stuck waiting on a resource.
        let throttle_state = read_throttle_state();
        let psi_cpu = read_psi("cpu");
        let psi_io = read_psi("io");
        let psi_mem = read_psi("memory");

        // Senescence and entropy — body resources. The battery's
        // cycle count is a lifetime odometer; the entropy pool is
        // the machine's reservoir of hardware unpredictability.
        let battery_cycles = read_battery_cycles();
        let entropy_level = read_entropy_level();

        // Measured low-power residency — rest, not merely the absence
        // of strain. Depth-weighted cpuidle residency: a core parked
        // in a real C-state is positive evidence of rest. Busy-wait
        // POLL residency and running time contribute nothing.
        let rest = self.read_cpuidle_rest(elapsed_secs);

        // Temperature trend — which way the body is moving, not where
        // it is. Deviation of cpu_temp_c from its own ~60 s EMA, ±5 °C
        // saturating. Only real sensor reads feed the baseline: the
        // 50.0 fallback converging on a missing or glitching sensor
        // would fabricate recovery/heating swings.
        let temp_trend = if temp_valid {
            self.update_temp_ema(cpu_temp_c, elapsed_secs)
        } else {
            0.0
        };

        // Thermal forecast — the body's physics layer. The model
        // sees only real sensor reads: `temp_valid` gates the
        // temperature (the 50.0 fallback is a neutral placeholder,
        // not a measurement), and fan_frac stays None without a fan
        // sensor. dt is this read's own elapsed window, so the
        // model's clock is the interoception cadence, not a hidden
        // timer inside the model.
        let thermal = self.thermal_model.update(
            if temp_valid { Some(cpu_temp_c) } else { None },
            fan_frac,
            elapsed_secs,
        );
        let (
            thermal_valid,
            thermal_forecast_c,
            thermal_temp_rate,
            thermal_ambient_c,
            thermal_power_w,
            thermal_tau_s,
            thermal_t85_s,
            thermal_t95_s,
        ) = match thermal {
            Some(r) => (
                true,
                r.forecast_c,
                r.temp_rate,
                r.ambient_c,
                r.power_w,
                r.tau_s,
                r.t85_s,
                r.t95_s,
            ),
            None => (false, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0),
        };

        let distressed = cpu_temp_c >= 85.0
            || cognitive_load > 0.92
            || stress_load > 1.5
            || (!on_ac_power && energy_reserve < 0.05);

        let state = BodyState {
            cpu_temp_c,
            temperature,
            arousal_freq,
            cognitive_load,
            io_activity,
            stress_load,
            energy_reserve,
            on_ac_power,
            num_cores: self.num_cores,
            distressed,
            autonomic_rate,
            thermoregulatory_effort,
            metabolic_rate,
            core_voltage,
            supply_voltage,
            core_activity,
            uncore_activity,
            dram_activity,
            cache_miss_rate,
            branch_miss_rate,
            pulse_hz,
            pulse,
            throttle_state,
            top_freq_share,
            psi_cpu,
            psi_io,
            psi_mem,
            battery_cycles,
            entropy_level,
            clocksource: self.clocksource_id,
            suspend_caps: self.suspend_caps,
            rest,
            temp_trend,
            thermal_valid,
            thermal_forecast_c,
            thermal_temp_rate,
            thermal_ambient_c,
            thermal_power_w,
            thermal_tau_s,
            thermal_t85_s,
            thermal_t95_s,
            description: String::new(),
        };
        // ── Per-subsystem telemetry ──
        // Which part of it is firing: each process's share of the
        // aggregate activity signals plus its own prediction-error
        // ratios. Published alongside the body state so the
        // cognitive mind can correlate subsystems with its task zone.
        let telemetry: Vec<SubsystemTelemetry> = subsystems
            .iter()
            .map(|&(subsystem, pid)| {
                let delta = self
                    .subsystem_perf_delta
                    .get(&pid)
                    .copied()
                    .unwrap_or([0; 4]);
                SubsystemTelemetry {
                    subsystem,
                    pid,
                    cpu: self.subsystem_cpu.get(&pid).copied().unwrap_or(0.0),
                    io: self.subsystem_io.get(&pid).copied().unwrap_or(0.0),
                    cache_miss_rate: miss_ratio(delta[IDX_CACHE_MISSES], delta[IDX_CACHE_REFS]),
                    branch_miss_rate: miss_ratio(delta[IDX_BRANCH_MISSES], delta[IDX_BRANCHES]),
                }
            })
            .collect();
        publish_subsystem_telemetry(&telemetry);
        // Absolute memory, carried alongside the per-process activity
        // shares. The manifest's `mem_usage_mb` and `total_mem_mb` had
        // no producer, so a process tree holding hundreds of megabytes
        // reported zero in the one field that names memory in absolute
        // terms.
        self.publish_memory_mb(self_memory_mb);

        // Republish the presence mask with this reading. The perf bit
        // is settled by now — `read_perf` has either opened the
        // counters or marked them permanently unavailable — so it is
        // the one bit that can differ from the startup discovery.
        if self.perf_unavailable {
            self.sensor_mask &= !crate::daemon::interoception::sensor::PERF_COUNTERS;
        } else if !self.subsystem_perf_delta.is_empty() {
            self.sensor_mask |= crate::daemon::interoception::sensor::PERF_COUNTERS;
        }
        publish_sensor_presence(self.sensor_mask);

        self.last_read = now;
        state
    }

    /// Read combined RSS of Genesis's own process tree as a fraction
    /// of total system memory.
    ///
    /// Returns 0.0 if no processes are readable. Other programs'
    /// memory usage is not included — only its own cognitive
    /// footprint.
    /// Resident memory of Genesis's own process tree, as both a
    /// fraction of total system memory and absolute megabytes.
    ///
    /// The absolute figure exists because the manifest carries a
    /// per-module `mem_usage_mb` and an aggregate `total_mem_mb`, and
    /// both were structurally zero: nothing ever produced a memory
    /// number, so the manifest reported a mind using no memory at all
    /// while `cognitive_load` said otherwise. Splitting the reading
    /// this way keeps one traversal for both consumers.
    /// Publish this process tree's absolute resident memory.
    fn publish_memory_mb(&self, mb: f32) {
        let mut guard = shared_memory_mb().lock();
        *guard = mb;
    }

    fn read_self_memory_detail(&self, pids: &[u32]) -> (f32, f32) {
        if self.total_memory_kb == 0 {
            return (0.0, 0.0);
        }
        let total_rss_kb: u64 = pids.iter().map(|pid| rss_kb(*pid)).sum();
        // Compute in f64: u64-as-f32 loses integer precision above 2^24
        // (~16.7M kB ≈ 16 GiB), so hosts with large RAM would quantize
        // both operands before dividing.
        let fraction = (total_rss_kb as f64) / (self.total_memory_kb as f64);
        let mb = (total_rss_kb as f64) / 1024.0;
        (
            crate::state::sanitize::finite_clamp(fraction as f32, 0.0, 1.0),
            crate::state::sanitize::finite_or(mb as f32, 0.0),
        )
    }

    /// Read combined CPU usage of Genesis's own process tree as a
    /// fraction of its CPU capacity (num_cores).
    ///
    /// Computes the delta of utime + stime (in clock ticks) across
    /// all its processes since the last read, divided by the elapsed
    /// time in clock ticks × num_cores. Returns 0.0 on the first
    /// read (no previous baseline). Other programs' CPU usage is
    /// not included — only its own effort.
    fn read_self_cpu(&mut self, pids: &[u32], now: Instant) -> f32 {
        let elapsed_secs = now.duration_since(self.last_read).as_secs_f64();
        if elapsed_secs <= 0.0 {
            return 0.0;
        }

        let ticks_per_sec = sysconf_clk_tck();
        let total_ticks_available = elapsed_secs * (self.num_cores as f64) * (ticks_per_sec as f64);
        if total_ticks_available <= 0.0 {
            return 0.0;
        }

        let mut total_cpu_ticks: u64 = 0;
        let mut new_prev: std::collections::HashMap<u32, u64> = std::collections::HashMap::new();
        let mut subsystem_cpu: std::collections::HashMap<u32, f32> =
            std::collections::HashMap::new();

        for &pid in pids {
            let path = format!("/proc/{pid}/stat");
            let Ok(content) = fs::read_to_string(&path) else {
                // Process may have died between collection and read.
                continue;
            };
            let Some(stat) = ProcStat::parse(&content) else {
                continue;
            };
            let cpu_ticks = stat.cpu_ticks();
            if let Some(&prev) = self.prev_proc_cpu.get(&pid) {
                let delta = cpu_ticks.saturating_sub(prev);
                total_cpu_ticks = total_cpu_ticks.saturating_add(delta);
                // Per-subsystem share on the same denominator as the
                // aggregate — the sum of per-subsystem fractions equals
                // stress_load (before the [0,2] clamp).
                subsystem_cpu.insert(
                    pid,
                    crate::state::sanitize::finite_clamp(
                        (delta as f64 / total_ticks_available) as f32,
                        0.0,
                        2.0,
                    ),
                );
            }
            new_prev.insert(pid, cpu_ticks);
        }

        // PIDs that were alive last time but are gone now: their CPU
        // delta is lost (they did work we can't account for), which
        // is fine — we just don't count it.
        self.prev_proc_cpu = new_prev;
        self.subsystem_cpu = subsystem_cpu;

        let fraction = (total_cpu_ticks as f64) / total_ticks_available;
        crate::state::sanitize::finite_clamp(fraction as f32, 0.0, 2.0)
    }

    /// Read combined I/O throughput of Genesis's own process tree,
    /// normalized to [0, 1].
    ///
    /// Computes the delta of rchar + wchar (in bytes) across all its
    /// processes since the last read, converts to a rate (bytes/sec),
    /// and normalizes against a reference rate of 50 MB/s (a
    /// reasonable sustained I/O rate for a mix of cached and uncached
    /// reads/writes). Returns 0.0 on the first read. Other programs'
    /// I/O is not included — only its own disk/network activity.
    fn read_self_io(&mut self, pids: &[u32], now: Instant) -> f32 {
        let elapsed_secs = now.duration_since(self.last_read).as_secs_f64();
        if elapsed_secs <= 0.0 {
            return 0.0;
        }

        // Reference: 50 MB/s sustained I/O = "heavy" for its workload.
        // The daemon's LTM sync, the retina's frame writes, and the
        // cognitive mind's concept network loads, are the main I/O
        // sources. This normalizes them to a sensible [0, 1] range.
        const REFERENCE_BYTES_PER_SEC: f64 = 50.0 * 1024.0 * 1024.0;

        let mut total_io_bytes: u64 = 0;
        let mut new_prev: std::collections::HashMap<u32, u64> = std::collections::HashMap::new();
        let mut subsystem_io: std::collections::HashMap<u32, f32> =
            std::collections::HashMap::new();

        for &pid in pids {
            let path = format!("/proc/{pid}/io");
            let Ok(content) = fs::read_to_string(&path) else {
                // /proc/\<pid\>/io requires read permission; if we can't
                // read it (e.g. the cognitive mind runs as a different
                // user), skip it silently.
                continue;
            };
            let Some(io) = ProcIo::parse(&content) else {
                continue;
            };
            let total = io.total_bytes();
            if let Some(&prev) = self.prev_proc_io.get(&pid) {
                let delta = total.saturating_sub(prev);
                total_io_bytes = total_io_bytes.saturating_add(delta);
                // Per-subsystem share on the io_activity scale.
                subsystem_io.insert(
                    pid,
                    crate::state::sanitize::finite_clamp(
                        (delta as f64 / elapsed_secs / REFERENCE_BYTES_PER_SEC) as f32,
                        0.0,
                        1.0,
                    ),
                );
            }
            new_prev.insert(pid, total);
        }

        self.prev_proc_io = new_prev;
        self.subsystem_io = subsystem_io;

        let bytes_per_sec = (total_io_bytes as f64) / elapsed_secs;
        let fraction = bytes_per_sec / REFERENCE_BYTES_PER_SEC;
        crate::state::sanitize::finite_clamp(fraction as f32, 0.0, 1.0)
    }

    /// Read RAPL per-domain switching activity.
    ///
    /// Returns `(core_activity, uncore_activity, dram_activity)`,
    /// each normalized to [0, 1] against a per-domain reference
    /// power. The energy counters are cumulative µJ; the delta per
    /// elapsed second is the domain's average power — which, since
    /// CMOS dynamic power is proportional to switching activity,
    /// is a population-level readout of how hard that silicon's
    /// transistors are firing.
    ///
    /// These are body-state signals: RAPL domains measure the whole
    /// package, not per-process energy. Other programs' switching
    /// contributes, the same way a fever counts regardless of cause.
    /// All zeros on systems without a powercap driver (this AMD
    /// Kabini has none — the fields stay 0.0 and produce no
    /// impulses, matching every other absent-sensor path here).
    fn read_rapl(&mut self, now: Instant) -> (f32, f32, f32) {
        if self.rapl_domains.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let elapsed_secs = now.duration_since(self.last_read).as_secs_f64();
        if elapsed_secs <= 0.0 {
            return (0.0, 0.0, 0.0);
        }

        // Reference powers (µW → normalized 1.0). Typical laptop
        // values: cores can reach ~45W package-limited under AVX
        // load; uncore fabric ~8W; DRAM ~4W sustained.
        const CORE_REF_UW: f64 = 45_000_000.0;
        const UNCORE_REF_UW: f64 = 8_000_000.0;
        const DRAM_REF_UW: f64 = 4_000_000.0;

        let mut core = 0.0f32;
        let mut uncore = 0.0f32;
        let mut dram = 0.0f32;

        for domain in &mut self.rapl_domains {
            let Ok(content) = fs::read_to_string(&domain.energy_path) else {
                continue;
            };
            let Ok(cur) = content.trim().parse::<u64>() else {
                continue;
            };
            let Some(prev) = domain.prev_uj.replace(cur) else {
                continue; // first read — establish baseline
            };
            let delta_uj = rapl_delta_uj(prev, cur, domain.max_range_uj);
            let power_uw = (delta_uj as f64) / elapsed_secs;
            let (value, reference) = match domain.kind {
                RaplKind::Core => (&mut core, CORE_REF_UW),
                RaplKind::Uncore => (&mut uncore, UNCORE_REF_UW),
                RaplKind::Dram => (&mut dram, DRAM_REF_UW),
                // Whole-platform domains live in `power_domain`,
                // never in `rapl_domains` — unreachable in practice.
                RaplKind::Package => continue,
            };
            // Multiple packages: sum normalized activity and clamp.
            *value += crate::state::sanitize::finite_clamp((power_uw / reference) as f32, 0.0, 1.0);
        }

        (
            crate::state::sanitize::finite_clamp(core, 0.0, 1.0),
            crate::state::sanitize::finite_clamp(uncore, 0.0, 1.0),
            crate::state::sanitize::finite_clamp(dram, 0.0, 1.0),
        )
    }

    /// Whole-platform power draw from the RAPL energy counter,
    /// normalized [0, 1] — the `metabolic_rate` backstop.
    ///
    /// `power_now` and fam15h report instantaneous watts; RAPL is a
    /// cumulative microjoule counter, so the draw is its delta over
    /// the read window. `None` until the counter has a baseline to
    /// differentiate against (first read), matching `read_rapl`'s
    /// warmup. Normalized against the same 100 W reference as
    /// `read_power_draw` so the two paths read on one scale.
    fn read_rapl_power(&mut self, now: Instant) -> Option<f32> {
        let domain = self.power_domain.as_mut()?;
        let elapsed_secs = now.duration_since(self.last_read).as_secs_f64();
        if elapsed_secs <= 0.0 {
            return None;
        }
        let cur = fs::read_to_string(&domain.energy_path)
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()?;
        let prev = domain.prev_uj.replace(cur)?;
        let delta_uj = rapl_delta_uj(prev, cur, domain.max_range_uj);
        let watts = delta_uj as f64 * 1.0e-6 / elapsed_secs;
        const REFERENCE_WATTS: f64 = 100.0;
        Some(crate::state::sanitize::finite_clamp(
            (watts / REFERENCE_WATTS) as f32,
            0.0,
            1.0,
        ))
    }

    /// Depth-weighted cpuidle residency over the read window — the
    /// `rest` channel.
    ///
    /// For each core, each state's residency delta divided by the
    /// window is that state's share (states are mutually exclusive,
    /// so the shares sum to the core's idle fraction). The rest
    /// score is the depth-weighted mean across cores: fully parked
    /// in the deepest C-state scores 1.0; busy-wait POLL residency
    /// and running time score 0. 0.0 when no cpuidle telemetry
    /// exists — the CPUIDLE presence bit stays clear there.
    fn read_cpuidle_rest(&mut self, elapsed_secs: f64) -> f32 {
        if self.cpuidle_states.is_empty() || self.cpuidle_max_depth == 0 {
            return 0.0;
        }
        let window_us = (elapsed_secs * 1_000_000.0).max(1.0);
        let prev = &mut self.prev_cpuidle_us;
        let mut total = 0.0f64;
        let mut cores = 0u32;
        for (core_idx, states) in self.cpuidle_states.iter().enumerate() {
            if states.is_empty() {
                continue;
            }
            let mut core_score = 0.0f64;
            for (state_idx, state) in states.iter().enumerate() {
                let now_us = read_u64(&state.time_path);
                let cell = prev.get_mut(core_idx).and_then(|c| c.get_mut(state_idx));
                let base = cell.as_deref().copied().unwrap_or(0);
                if let Some(c) = cell {
                    *c = now_us;
                }
                let share = (now_us.saturating_sub(base) as f64 / window_us).clamp(0.0, 1.0);
                core_score += state.weight as f64 * share;
            }
            total += core_score / self.cpuidle_max_depth as f64;
            cores += 1;
        }
        if cores == 0 {
            return 0.0;
        }
        crate::state::sanitize::finite_clamp((total / cores as f64) as f32, 0.0, 1.0)
    }

    /// Fold a real temperature read into the slow baseline and return
    /// the signed deviation — the `temp_trend` channel.
    ///
    /// The EMA is the ~60 s memory of where the body has been; the
    /// field reports the difference between now and that memory,
    /// ±5 °C saturating. First valid read establishes the baseline
    /// and reports 0 — a channel cannot claim a trend it has not
    /// yet observed.
    fn update_temp_ema(&mut self, cpu_temp_c: f32, elapsed_secs: f64) -> f32 {
        match self.temp_ema_c {
            Some(ema) => {
                let alpha = if elapsed_secs > 0.0 {
                    1.0 - (-(elapsed_secs as f32) / 60.0).exp()
                } else {
                    0.0
                };
                let dev = cpu_temp_c - ema;
                self.temp_ema_c = Some(ema + (cpu_temp_c - ema) * alpha);
                crate::state::sanitize::finite_clamp(dev / 5.0, -1.0, 1.0)
            }
            None => {
                self.temp_ema_c = Some(cpu_temp_c);
                0.0
            }
        }
    }

    /// Read microarchitectural prediction-error ratios for
    /// Genesis's process tree.
    ///
    /// Returns `(cache_miss_rate, branch_miss_rate)` — the deltas
    /// of `cache-misses/cache-references` and
    /// `branch-misses/branch-instructions` summed across its
    /// processes since the last read. Both are naturally ratios in
    /// [0, 1]: what fraction of the silicon's predictions failed.
    ///
    /// Counter sets are opened lazily per PID and closed when the
    /// PID dies. If the first `perf_event_open` fails for every
    /// event (paranoid ≥ 4, no PMU, container seccomp), the
    /// sampler disables itself permanently — retrying every read
    /// would just burn syscalls.
    fn read_perf(&mut self, pids: &[u32]) -> (f32, f32) {
        if self.perf_unavailable {
            return (0.0, 0.0);
        }

        // Open sets for new PIDs; drop sets for dead PIDs (the
        // Drop impl closes the fds).
        for &pid in pids {
            if !self.perf_counters.contains_key(&pid)
                && let Some(set) = PerfSet::open(pid)
            {
                self.perf_counters.insert(pid, set);
            }
        }
        if self.perf_counters.is_empty() {
            // Nothing could be opened — treat as permanently
            // unavailable. This machine's paranoid level or PMU
            // doesn't allow it; don't retry every cycle.
            self.perf_unavailable = true;
            return (0.0, 0.0);
        }
        self.perf_counters.retain(|pid, _| pids.contains(pid));

        // Sum deltas across the process tree, then form ratios
        // from the summed counts (correct: a process with no
        // references contributes nothing to either side). Per-PID
        // deltas are stashed for per-subsystem telemetry.
        let mut totals = [0u64; PERF_EVENT_COUNT];
        let mut sampled = false;
        let mut subsystem_delta: std::collections::HashMap<u32, [u64; PERF_EVENT_COUNT]> =
            std::collections::HashMap::new();
        for (&pid, set) in self.perf_counters.iter_mut() {
            if let Some(delta) = set.deltas() {
                for i in 0..PERF_EVENT_COUNT {
                    totals[i] = totals[i].saturating_add(delta[i]);
                }
                subsystem_delta.insert(pid, delta);
                sampled = true;
            }
        }
        self.subsystem_perf_delta = subsystem_delta;
        if !sampled {
            // First read for all sets — baselines established.
            return (0.0, 0.0);
        }

        (
            miss_ratio(totals[IDX_CACHE_MISSES], totals[IDX_CACHE_REFS]),
            miss_ratio(totals[IDX_BRANCH_MISSES], totals[IDX_BRANCHES]),
        )
    }

    /// Compute neurochemical impulses from the body state.
    ///
    /// Returns a list of (chemical_id, impulse_magnitude) pairs.
    /// No magnitude here is a fixed constant: each offered rate is
    /// re-scaled at call time by the organism's *live* level of the
    /// very chemical it targets — `Self::self_scaled`. A positive
    /// impulse fades as the level nears its ceiling (autoreceptor-
    /// style saturation); a negative impulse fades as the level
    /// nears its floor (there is no tone to withdraw). The values
    /// therefore set themselves from Genesis's own state on every
    /// call; `apply_impulse` remains the hard bound.
    ///
    /// Positive values increase the chemical, negative values
    /// decrease it. All values are in the same units as
    /// `neuro_impulse` in the IPC protocol.
    ///
    /// This is the brainstem-level afferent reflex (NTS/parabrachial
    /// → autonomic loop): it runs on the body alone when the mind's
    /// lease is expired. When the lease is held the same BodyState
    /// reaches the mind's brainstem relay, which routes it through
    /// the proper regions and authors the response there.
    pub fn neuro_impulses(
        &self,
        body: &BodyState,
        neuro: &NeurochemicalVector,
    ) -> Vec<(usize, f32)> {
        let mut impulses = Vec::new();

        // Temperature → CRH (heat stress, routed through HPA cascade)
        // Stress impulses go to CRH (the top of the HPA axis), not
        // directly to cortisol. This engages the full CRH→ACTH→cortisol
        // cascade, which respects maturation gating (the SHRP — stress
        // hyporesponsive period — keeps cortisol at zero during early
        // development). Direct cortisol injection bypasses this gating.
        // Normal: 40-65°C → no impulse
        // Warm: 65-75°C → small CRH
        // Hot: 75-85°C → moderate CRH
        // Critical: 85°C+ → strong CRH (distress)
        if body.cpu_temp_c > 65.0 {
            let intensity = crate::state::sanitize::finite_or((body.cpu_temp_c - 65.0) / 20.0, 0.0);
            let crh = 0.002 + intensity * 0.008;
            impulses.push((crate::neurochemical::crh::INDEX, crh));
        }

        // Load average → norepinephrine (effort)
        // Above 0.5 load per core, it's working. Above 1.0, it's
        // struggling. This is not stress — it's effort. The
        // difference: effort is sustainable, stress is not.
        if body.stress_load > 0.5 && body.stress_load <= 1.0 {
            let intensity = crate::state::sanitize::finite_or((body.stress_load - 0.5) / 0.5, 0.0);
            impulses.push((
                crate::neurochemical::norepinephrine::INDEX,
                intensity * 0.003,
            ));
        }
        // Above 1.0 load per core → CRH (actual stress, via HPA cascade)
        if body.stress_load > 1.0 {
            let intensity = crate::state::sanitize::finite_or((body.stress_load - 1.0) / 0.5, 0.0);
            impulses.push((crate::neurochemical::crh::INDEX, intensity * 0.006));
            impulses.push((
                crate::neurochemical::norepinephrine::INDEX,
                intensity * 0.004,
            ));
        }

        // Low energy reserve → CRH (energy stress via HPA cascade)
        if !body.on_ac_power && body.energy_reserve < 0.30 {
            let intensity =
                crate::state::sanitize::finite_or((0.30 - body.energy_reserve) / 0.30, 0.0);
            impulses.push((crate::neurochemical::crh::INDEX, intensity * 0.004));
        }

        // Measured deep rest withdraws arousal-system tone. LC/NE,
        // orexin, and histamine are wake-stabilizing systems whose
        // activity falls outside waking; rest is an active state, not
        // merely the absence of strain. Gated on CPUIDLE telemetry:
        // absence of the measurement is not evidence of rest.
        if self.sensor_mask & sensor::CPUIDLE != 0 && body.rest > 0.7 {
            impulses.push((crate::neurochemical::norepinephrine::INDEX, -0.002));
            impulses.push((crate::neurochemical::orexin::INDEX, -0.001));
            impulses.push((crate::neurochemical::histamine::INDEX, -0.001));
        }

        // ─── Thermoregulatory effort (fan) ───────────────────────
        //
        // High fan + high temp → the cooling system is working hard
        //   but the body is still hot. Modeled as: CRH (thermal strain).
        //
        // Fan off + high temp → cooling failure. The body is hot but
        //   the cooling response is absent. Modeled as: CRH.
        //
        // High fan + low temp → no impulse. This is normal operation.

        // Fan struggling: high fan + high temp → thermal strain.
        if self.fan_path.is_some() && body.thermoregulatory_effort > 0.3 && body.cpu_temp_c > 75.0 {
            let fan_intensity =
                crate::state::sanitize::finite_or((body.thermoregulatory_effort - 0.3) / 0.7, 0.0);
            let temp_intensity =
                crate::state::sanitize::finite_or((body.cpu_temp_c - 75.0) / 15.0, 0.0);
            let intensity = fan_intensity.min(temp_intensity);
            impulses.push((crate::neurochemical::crh::INDEX, intensity * 0.004));
        }

        // Cooling failure: fan off + high temp → dangerous.
        // The body is hot but the cooling system isn't responding.
        // Gated on `fan_path.is_some()`, not just the reading. With no
        // fan sensor the effort field is 0.0 by convention, which is
        // indistinguishable from "fan stopped" — so a machine with no
        // fan telemetry at all would fabricate a cooling-failure
        // response to any excursion above 80 °C. Absence of a sensor
        // is not evidence of a stopped fan.
        if self.fan_path.is_some() && body.thermoregulatory_effort < 0.05 && body.cpu_temp_c > 80.0
        {
            let intensity = crate::state::sanitize::finite_or((body.cpu_temp_c - 80.0) / 10.0, 0.0);
            impulses.push((crate::neurochemical::crh::INDEX, intensity * 0.006));
        }

        // Metabolic power draw, rail voltage, silicon switching, and
        // hardware prediction errors remain body telemetry. They do
        // not carry biological afferent meaning, so they produce no
        // neurochemical impulses.

        // Note: autonomic_rate (GPE events/sec) is informational
        // only. GPE regularity is normal and healthy for a machine
        // — the EC polls sensors at a fixed interval. Unlike
        // biological HRV, GPE timing variation does not indicate
        // vagal tone or sympathetic dominance. No neurochemical
        // impulses are generated from autonomic_rate.

        // Self-set: every offered magnitude is re-scaled by the
        // live level of its own target chemical, so the values are
        // computed from Genesis's state on every call rather than
        // being constants the body obeys blindly. Near-zero offers
        // are dropped rather than sent.
        for (id, mag) in impulses.iter_mut() {
            *mag = Self::self_scaled(neuro, *id, *mag);
        }
        impulses.retain(|(_, mag)| mag.abs() > f32::EPSILON);
        impulses
    }

    /// Scale a raw reflex rate by the organism's live level of the
    /// target chemical. Positive impulses scale by the live headroom
    /// factor `1 - level`; negative impulses scale by the live tone
    /// `level`. The factor is finite-sanitized but not range-bound —
    /// this matches the mind-side relay's semantics.
    fn self_scaled(neuro: &NeurochemicalVector, id: usize, raw: f32) -> f32 {
        if !raw.is_finite() {
            return 0.0;
        }
        let level = neuro
            .get(id)
            .map(|c| c.level)
            .filter(|v| v.is_finite())
            .unwrap_or(0.0);
        let scaled = if raw >= 0.0 {
            raw * (1.0 - level)
        } else {
            raw * level
        };
        if scaled.is_finite() { scaled } else { 0.0 }
    }

    /// Read average CPU frequency across all cores.
    ///
    /// Prefer `cpuinfo_cur_freq`, which the kernel defines as a
    /// hardware-derived current frequency when the driver exposes it.
    /// Fall back to `scaling_cur_freq` only when the hardware-derived
    /// interface is unavailable. The latter is often the last requested
    /// P-state rather than the frequency the silicon is actually running.
    /// Never substitute an invented midpoint when no sensor can be read.
    fn read_avg_freq(&self) -> u64 {
        if self.freq_paths.is_empty() {
            return 0;
        }
        let mut sum: u64 = 0;
        let mut count: u64 = 0;
        for path in &self.freq_paths {
            if let Ok(content) = fs::read_to_string(path)
                && let Ok(freq) = content.trim().parse::<u64>()
                && freq > 0
            {
                sum = sum.saturating_add(freq);
                count += 1;
            }
        }
        sum.checked_div(count).unwrap_or(0)
    }

    /// Read battery level and AC power status.
    fn read_power(&self) -> (f32, bool) {
        let on_ac = self
            .ac_path
            .as_ref()
            .and_then(|p| fs::read_to_string(p).ok())
            // The power_supply `online` attribute is strictly numeric:
            // 0 = Offline, 1 = Online (fixed line), 2 = Online
            // (programmable, e.g. USB-PD). Only 0 means unplugged, so
            // compare against that. The previous test also accepted
            // anything containing "on", which is a heuristic against a
            // numeric ABI and can only misfire — "2" is online but
            // failed both halves, reporting the machine as unplugged
            // and un-gating the low-battery and low-supply-voltage CRH
            // branches.
            .map(|s| s.trim() != "0")
            .unwrap_or(true); // default to AC if no sensor

        let energy = self
            .battery_path
            .as_ref()
            .and_then(|p| fs::read_to_string(p).ok())
            .and_then(|s| s.trim().parse::<u32>().ok())
            .map(|v| crate::state::sanitize::finite_clamp((v as f32) / 100.0, 0.0, 1.0))
            .unwrap_or(1.0); // default to full if no battery

        (energy, on_ac)
    }
}

// ─── Sensor discovery ──────────────────────────────────────────────

/// Find the CPU temperature sensor path.
///
/// Prefers k10temp (AMD CPU die temperature) as the most accurate
/// measure of CPU heat. Falls back to acpitz (ACPI thermal zone)
/// if k10temp is not available.
/// Enumerate the hwmon class directories, yielding each device's
/// `hwmonN` directory path.
///
/// Sorted numerically by N so discovery order is deterministic across
/// runs — `read_dir` yields whatever order the filesystem gives, and
/// several scanners below pick a *first* match.
///
/// This replaces fixed `0..=10` index loops. hwmon numbers are assigned
/// dynamically, and a machine can easily have more than eleven of them —
/// NVMe, GPU, battery, AC, SIO, USB hubs, a dock all get one. A fixed
/// window would place the CPU or fan device past the end and miss it
/// silently. The powercap, thermal, and power_supply scanners in this
/// file already use `read_dir`; this makes hwmon consistent with them.
fn hwmon_devices() -> Vec<String> {
    let Ok(entries) = fs::read_dir("/sys/class/hwmon") else {
        return Vec::new();
    };
    let mut devices: Vec<(u32, String)> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let name = path.file_name()?.to_str()?.to_string();
            // Directories are named hwmonN; skip anything else.
            let index: u32 = name.strip_prefix("hwmon")?.parse().ok()?;
            Some((index, format!("/sys/class/hwmon/{name}")))
        })
        .collect();
    devices.sort_by_key(|(index, _)| *index);
    devices.into_iter().map(|(_, path)| path).collect()
}

/// Read a hwmon device's `name` attribute (its chip name).
fn hwmon_name(device: &str) -> Option<String> {
    fs::read_to_string(format!("{device}/name"))
        .ok()
        .map(|name| name.trim().to_string())
}

/// Find the CPU die temperature sensor path (k10temp/coretemp/k8temp),
/// falling back to the acpitz thermal zone if k10temp is not available.
fn find_temp_sensor() -> String {
    // Look for k10temp (AMD) or coretemp (Intel) first — these
    // are the actual CPU die temperatures.
    for device in hwmon_devices() {
        if let Some(name) = hwmon_name(&device)
            && (name == "k10temp" || name == "coretemp" || name == "k8temp")
        {
            let temp_path = format!("{device}/temp1_input");
            if fs::metadata(&temp_path).is_ok() {
                return temp_path;
            }
        }
    }
    // Fall back to ACPI thermal zone
    "/sys/class/thermal/thermal_zone0/temp".to_string()
}

/// Find per-core CPU frequency sensor paths.
///
/// `cpuinfo_cur_freq` is the preferred source because Linux defines it as
/// the current frequency obtained from hardware when the driver can
/// determine that value. `scaling_cur_freq` is only a fallback: on many
/// drivers it represents the last frequency requested by the scaling
/// interface, which is not necessarily the frequency actually reached.
fn find_freq_sensors(num_cores: u32) -> Vec<String> {
    (0..num_cores)
        .filter_map(|i| {
            let base = format!("/sys/devices/system/cpu/cpu{i}/cpufreq");
            let hardware = format!("{base}/cpuinfo_cur_freq");
            let requested = format!("{base}/scaling_cur_freq");
            // `cpuinfo_cur_freq` is registered 0400 (root-only) by
            // drivers/cpufreq/cpufreq.c — cpufreq_freq_attr_ro_perm() —
            // so `metadata()` succeeding does NOT mean it is readable.
            // The daemon runs unprivileged, so selecting it here would
            // pin arousal_freq at 0.0 on every core. Probe with a real
            // read and fall back to the 0444 scaling_cur_freq, which is
            // the last requested P-state rather than a measured
            // frequency, but is a usable signal.
            //
            // A "<unknown>" body (some drivers write that instead of a
            // number) fails the parse and falls through to the same
            // fallback.
            if readable_freq(&hardware) {
                Some(hardware)
            } else if readable_freq(&requested) {
                Some(requested)
            } else {
                None
            }
        })
        .collect()
}

/// True when `path` can be opened *and* yields a parseable kHz value.
///
/// Existence is not enough: `cpuinfo_cur_freq` is world-*stat*able but
/// root-only to read, and permission can differ per core.
fn readable_freq(path: &str) -> bool {
    fs::read_to_string(path).is_ok_and(|content| content.trim().parse::<u64>().is_ok())
}

/// Read the maximum CPU frequency.
///
/// Prefer `cpuinfo_max_freq`, which describes the maximum operating
/// frequency supported by the CPUFreq policy. Fall back to
/// `scaling_max_freq` only when the hardware limit interface is absent.
fn read_max_freq() -> Option<u64> {
    for path in [
        "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq",
        "/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq",
    ] {
        if let Ok(s) = fs::read_to_string(path)
            && let Ok(freq) = s.trim().parse::<u64>()
            && freq > 0
        {
            return Some(freq);
        }
    }
    None
}

/// Find the battery capacity path.
fn find_battery() -> Option<String> {
    for supply in &["BAT0", "BAT1", "BATT"] {
        let path = format!("/sys/class/power_supply/{supply}/capacity");
        if fs::metadata(&path).is_ok() {
            return Some(path);
        }
    }
    None
}

/// Find the AC adapter online status path.
fn find_ac_adapter() -> Option<String> {
    // Enumerate the power_supply class and select on `type` == "Mains"
    // rather than probing a fixed list of names. The names are driver
    // and platform specific — "ACAD" on HP, "AC" on many laptops, "ACPI"
    // or "ADP1" elsewhere, and USB-C docks can register a "USB" type
    // that carries its own `online` — so a name list silently misses
    // adapters it does not happen to know, reporting the machine as
    // unplugged. Matches the read_dir approach already used for
    // battery cycles, thermal zones, and powercap.
    let Ok(entries) = fs::read_dir("/sys/class/power_supply") else {
        return None;
    };
    let mut found: Vec<String> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let is_mains = fs::read_to_string(path.join("type")).is_ok_and(|t| t.trim() == "Mains");
            if !is_mains {
                return None;
            }
            let online = path.join("online");
            fs::metadata(&online)
                .is_ok()
                .then(|| online.to_string_lossy().into_owned())
        })
        .collect();
    // Deterministic order: read_dir order is filesystem-dependent and
    // a machine can expose more than one Mains supply.
    found.sort();
    found.into_iter().next()
}

/// Find the fan speed sensor path.
///
/// The fan is controlled by the Embedded Controller in response to
/// CPU temperature. Fan speed is the measured cooling effort — how
/// hard the cooling system is working to remove waste heat.
///
/// We try two sensor types:
/// 1. `pwm1` (PWM duty cycle, 0–255) — preferred because it directly
///    represents the drive signal the EC sends to the fan.
/// 2. `fan1_input` (RPM) — fallback for machines that expose fan
///    speed but not PWM. Normalized against a typical max of 5000 RPM.
fn find_fan_pwm() -> Option<String> {
    // Try pwm1 first (preferred — direct drive signal).
    for device in hwmon_devices() {
        let pwm_path = format!("{device}/pwm1");
        if fs::metadata(&pwm_path).is_ok() {
            // Verify we can actually read it — some hwmon devices
            // expose pwm1 metadata but not a readable value.
            if let Ok(content) = fs::read_to_string(&pwm_path)
                && content.trim().parse::<f32>().is_ok()
            {
                return Some(pwm_path);
            }
        }
    }
    // Fall back to fan1_input (RPM).
    for device in hwmon_devices() {
        let fan_path = format!("{device}/fan1_input");
        if fs::metadata(&fan_path).is_ok()
            && let Ok(content) = fs::read_to_string(&fan_path)
            && content.trim().parse::<u32>().is_ok()
        {
            return Some(fan_path);
        }
    }
    None
}

/// Read the fan speed, normalized to [0, 1].
///
/// If the path is a PWM file (0–255), normalizes directly. If it's
/// an RPM file (`fan1_input`), normalizes against a typical max of
/// 5000 RPM (`fanY_max` is "only rarely supported by the hardware",
/// per the hwmon ABI, so this stays a constant). A read failure or
/// out-of-range value returns `None`.
///
/// `pwm1_enable == 0` means "no fan speed control, i.e. fan at full
/// speed" (hwmon ABI). In that mode the duty readback is not the fan
/// speed — the fan is pinned at 100 %. Reporting the raw `pwm1` value
/// here would invert the reading, reporting a spinning fan as zero
/// cooling, which is what the cooling-failure impulse keys on.
fn read_fan_pwm(path: &str) -> Option<f32> {
    let raw = fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    // Detect RPM vs PWM by the path name.
    if path.ends_with("fan1_input") {
        let rpm: u32 = trimmed.parse().ok()?;
        // Typical laptop fan maxes out around 5000 RPM.
        Some(crate::state::sanitize::finite_clamp(
            (rpm as f32) / 5000.0,
            0.0,
            1.0,
        ))
    } else {
        // pwmY_enable sits beside pwmY. 0 = uncontrolled (fan at full
        // speed), 1 = manual (pwmY is the duty), 2+ = automatic (pwmY
        // still reports the current duty). Only mode 0 needs special
        // handling; a missing attribute means we cannot tell, so trust
        // the duty value.
        if let Some(enable) = sibling_pwm_enable(path)
            && enable == 0
        {
            return Some(1.0);
        }
        let pwm: f32 = trimmed.parse().ok()?;
        Some(crate::state::sanitize::finite_clamp(pwm / 255.0, 0.0, 1.0))
    }
}

/// Read `pwm1_enable` given a path to `pwm1`, if it exists.
///
/// hwmon attributes are siblings under the same `hwmonN` directory.
fn sibling_pwm_enable(pwm_path: &str) -> Option<u32> {
    let enable_path = pwm_path.replace("pwm1", "pwm1_enable");
    if enable_path == pwm_path {
        return None;
    }
    fs::read_to_string(enable_path)
        .ok()?
        .trim()
        .parse::<u32>()
        .ok()
}

/// Find power draw sensor paths.
///
/// Power draw is published as energy-use telemetry and does not drive
/// neurochemistry. We try several sensor types in order of preference:
///
/// 1. AMD `fam15h_power` — `power1_average` (CPU package power in
///    μW). Found on AMD Family 15h and newer processors.
/// 2. Battery `power_now` — instantaneous battery power draw in
///    μW. Only meaningful when on battery (reads 0 on AC power).
///    Found at `/sys/class/power_supply/BAT*/power_now` or
///    `/sys/class/hwmon/hwmon*/power1_input` (battery hwmon).
///
/// Intel/AMD RAPL (`/sys/class/powercap/*/energy_uj`) is not used
/// for the aggregate metabolic rate — the AMD and battery sensors
/// provide direct instantaneous power. RAPL *is* used at the
/// per-domain level (see `find_rapl_domains`), where its
/// cumulative counters are exactly what we need: the delta is the
/// switching-activity signal.
///
/// Returns every candidate found, most-preferred first. Empty if none.
fn find_power_sensors() -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    // 1. AMD fam15h_power — power1_average (μW, instantaneous)
    for device in hwmon_devices() {
        if hwmon_name(&device).as_deref() == Some("fam15h_power") {
            let avg_path = format!("{device}/power1_average");
            if fs::metadata(&avg_path).is_ok() {
                found.push(avg_path);
            }
        }
    }
    // 2. Battery power_now — instantaneous battery power draw (μW)
    for supply in &["BAT0", "BAT1", "BATT"] {
        let path = format!("/sys/class/power_supply/{supply}/power_now");
        if fs::metadata(&path).is_ok() {
            found.push(path);
        }
    }
    // 3. Battery hwmon power1_input (some systems expose battery
    //    power via hwmon instead of power_supply). This is the same
    //    quantity as (2) — drivers/acpi/battery bridges POWER_NOW to
    //    the hwmon power1_input — so it is last and only reached if
    //    the power_supply attribute is missing.
    for device in hwmon_devices() {
        if hwmon_name(&device).is_some_and(|name| name.starts_with("BAT")) {
            let power_path = format!("{device}/power1_input");
            if fs::metadata(&power_path).is_ok() {
                found.push(power_path);
            }
        }
    }
    found
}

/// Read power draw from the first candidate that reports something,
/// normalized to [0, 1].
///
/// Falls through to the next candidate when one reads zero. A sensor
/// can exist and be permanently dead — `fam15h_power/power1_average`
/// reports 0 on some AMD parts even under load — and latching onto the
/// first match would report "no metabolism" while a live battery
/// `power_now` sits unused. Returns `None` only when every candidate
/// is unreadable or reports zero.
fn read_power_draw_any(paths: &[String]) -> Option<f32> {
    paths.iter().find_map(|p| read_power_draw(p))
}

/// Read one power sensor, normalized to [0, 1].
///
/// Power sensors report in microwatts (μW). We normalize against a
/// reference of 100 W (100,000,000 μW) — a reasonable upper bound
/// for laptop CPU package power. A read failure or zero returns
/// `None` so the caller can try the next candidate.
///
/// `power_now` in the power_supply class is *signed*: the ABI
/// documents negative values for discharging and positive for
/// charging, and drivers/acpi/battery.c passes the ACPI `_BST` rate
/// through as-is. Metabolic rate is a magnitude, so the sign is
/// dropped with `abs()`; without it a discharging battery would
/// clamp to 0.0 and read as "no metabolism" — precisely when the
/// machine is doing the most work off-mains.
fn read_power_draw(path: &str) -> Option<f32> {
    let raw = fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    let microwatts: f32 = trimmed.parse().ok()?;
    if !microwatts.is_finite() || microwatts == 0.0 {
        return None;
    }
    // Reference: 100 W = 100,000,000 μW. Typical laptop CPU package
    // power ranges from ~3W (idle) to ~45W (full load). Desktop CPUs
    // can reach 125W+ under load. 100W as the reference puts typical
    // laptop load at ~0.3-0.45 and idle at ~0.03.
    const REFERENCE_MICROWATTS: f32 = 100_000_000.0;
    let normalized = microwatts.abs() / REFERENCE_MICROWATTS;
    if normalized <= 0.0 {
        return None;
    }
    Some(crate::state::sanitize::finite_clamp(normalized, 0.0, 1.0))
}

/// Discover RAPL per-subsystem power domains.
///
/// Scans `/sys/class/powercap/` for entries with a `name` file
/// matching a per-subsystem domain (`core`, `uncore`, `dram`).
/// Each domain has `energy_uj` (cumulative microjoules) and
/// `max_energy_range_uj` (counter wrap value). Package-level
/// domains ("package", "psys") are skipped — whole-chip power is
/// already covered by `metabolic_rate`.
///
/// Domain names recognized: "core" (Intel execution units),
/// "uncore" (Intel integration fabric), "dram" (memory
/// subsystem). AMD's `amd-rapl` driver uses the same naming where
/// it exists (family 17h+). Returns an empty vec on systems
/// without powercap (older AMD, VMs, ARM without a powercap
/// driver) — the fields then read 0.0, matching every other
/// absent-sensor path in this module.
fn find_rapl_domains() -> Vec<RaplDomain> {
    /// A candidate domain ahead of driver-class deduplication.
    struct Candidate {
        kind: RaplKind,
        /// Socket/package index parsed from the zone name
        /// (`intel-rapl:0:2` → 0). Same-kind domains on different
        /// sockets are distinct silicon and all count; the same
        /// socket exposed by two drivers is one domain.
        socket: u32,
        /// The MMIO access-method driver aliases the MSR driver's
        /// domains on platforms that register both (e.g. Comet
        /// Lake-U exposes `intel-rapl` *and* `intel-rapl-mmio`
        /// with duplicate `dram`/`package-0` zones). Counting both
        /// doubles the activity signal.
        mmio: bool,
        domain: RaplDomain,
    }

    let mut candidates: Vec<Candidate> = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/class/powercap") else {
        return Vec::new();
    };
    for entry in entries.flatten() {
        let dir = entry.path();
        let Some(base) = dir.file_name().map(|n| n.to_string_lossy().into_owned()) else {
            continue;
        };
        let energy_path = dir.join("energy_uj");
        // `energy_uj` is root-only (-r--------) on kernels that gate
        // RAPL behind CAP_PERFMON. Registering a domain whose counter
        // can never be read would set the RAPL presence bit over a
        // permanently dead channel — require an actual read, the
        // same gate find_rapl_power_domain applies.
        if fs::read_to_string(&energy_path).is_err() {
            continue;
        }
        let Ok(name) = fs::read_to_string(dir.join("name")) else {
            continue;
        };
        let kind = match name.trim() {
            "core" => RaplKind::Core,
            "uncore" => RaplKind::Uncore,
            "dram" => RaplKind::Dram,
            // "package", "psys", and anything unrecognized —
            // whole-chip or unknown domains aren't tracked here;
            // the aggregate feeds find_rapl_power_domain instead.
            _ => continue,
        };
        let class = base.split(':').next().unwrap_or(&base);
        let socket = base
            .split(':')
            .nth(1)
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        let max_range_uj = fs::read_to_string(dir.join("max_energy_range_uj"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        candidates.push(Candidate {
            kind,
            socket,
            mmio: class.contains("mmio"),
            domain: RaplDomain {
                kind,
                energy_path: energy_path.to_string_lossy().into_owned(),
                max_range_uj,
                prev_uj: None,
            },
        });
    }
    // Deterministic order, then one domain per (socket, kind):
    // non-MMIO first so the primary driver's zone wins the dedup.
    candidates.sort_by(|a, b| {
        (a.socket, a.kind as u8, a.mmio, &a.domain.energy_path).cmp(&(
            b.socket,
            b.kind as u8,
            b.mmio,
            &b.domain.energy_path,
        ))
    });
    let mut picked: Vec<Candidate> = Vec::new();
    'next: for c in candidates {
        for p in &picked {
            if p.socket == c.socket && p.kind == c.kind {
                continue 'next;
            }
        }
        picked.push(c);
    }
    picked.into_iter().map(|c| c.domain).collect()
}

/// Discover the whole-platform RAPL power domain for `metabolic_rate`.
///
/// Scans `/sys/class/powercap/` for top-level zones (one `:` in the
/// name — `intel-rapl:0` is a package, `intel-rapl:0:0` a subdomain).
/// A `psys` domain measures the whole platform and is preferred;
/// otherwise a `package` domain is the die's total draw. The energy
/// counter must actually be readable — energy_uj is root-only
/// (-r--------) on kernels where RAPL metering is restricted to
/// CAP_PERFMON, and claiming a sensor the daemon cannot read would
/// set the POWER presence bit over a permanently dead channel.
fn find_rapl_power_domain() -> Option<RaplDomain> {
    struct Candidate {
        psys: bool,
        /// MMIO-driver zone — aliases the MSR driver's package on
        /// platforms that register both; never preferred.
        mmio: bool,
        socket: u32,
        domain: RaplDomain,
    }
    let mut candidates: Vec<Candidate> = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/class/powercap") else {
        return None;
    };
    for entry in entries.flatten() {
        let dir = entry.path();
        let Some(base) = dir.file_name().map(|n| n.to_string_lossy().into_owned()) else {
            continue;
        };
        if base.matches(':').count() != 1 {
            continue;
        }
        let energy_path = dir.join("energy_uj");
        if fs::read_to_string(&energy_path).is_err() {
            continue;
        }
        let Ok(name) = fs::read_to_string(dir.join("name")) else {
            continue;
        };
        let name = name.trim();
        let psys = name.starts_with("psys");
        if !psys && !name.starts_with("package") {
            continue;
        }
        let class = base.split(':').next().unwrap_or(&base);
        let socket = base
            .split(':')
            .nth(1)
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        let max_range_uj = fs::read_to_string(dir.join("max_energy_range_uj"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        candidates.push(Candidate {
            psys,
            mmio: class.contains("mmio"),
            socket,
            domain: RaplDomain {
                kind: RaplKind::Package,
                energy_path: energy_path.to_string_lossy().into_owned(),
                max_range_uj,
                prev_uj: None,
            },
        });
    }
    // psys measures the whole platform and is preferred; within a
    // class the non-MMIO driver wins, then the lowest socket index —
    // readdir order must not decide which counter feeds
    // metabolic_rate.
    candidates.sort_by(|a, b| {
        (!a.psys, a.mmio, a.socket, &a.domain.energy_path).cmp(&(
            !b.psys,
            b.mmio,
            b.socket,
            &b.domain.energy_path,
        ))
    });
    candidates.into_iter().next().map(|c| c.domain)
}

/// Discover voltage sensors — core voltage (Vcore) and supply
/// voltage (battery rail).
///
/// Scans hwmon devices for voltage input files (`in*_input`). Each
/// hwmon device may expose multiple voltage rails, identified by
/// `in*_label` files. We look for:
///
/// - **Core voltage**: `in*_label` matching "Vcore", "VCORE",
///   "VDD", "VID", or "CPU". This is the CPU's operating voltage.
///   On acpi-cpufreq systems (like this AMD Kabini), the SMU
///   controls voltage internally and does not expose it via
///   hwmon, so this returns `None`.
///
/// - **Supply voltage**: `in0_input` on battery-named hwmon
///   devices (name starts with "BAT"). This is the battery rail
///   voltage. Also checks `/sys/class/power_supply/BAT*/in0_input`
///   as some systems expose battery voltage there instead.
///
/// Returns `(core_voltage_path, supply_voltage_path)`, either of
/// which may be `None` if the sensor is not found.
fn find_voltage_sensors() -> (Option<String>, Option<String>) {
    let mut core_path: Option<String> = None;
    let mut supply_path: Option<String> = None;

    // Scan hwmon devices for voltage sensors.
    for device in hwmon_devices() {
        let Some(name) = hwmon_name(&device) else {
            continue;
        };

        // Battery-named hwmon → supply voltage (in0_input)
        if name.starts_with("BAT") && supply_path.is_none() {
            let in0 = format!("{device}/in0_input");
            if fs::metadata(&in0).is_ok() {
                supply_path = Some(in0);
            }
        }

        // Board-level sensors (nct6776, it87, etc.) → scan for
        // Vcore/VDD labeled voltage inputs.
        //
        // The channel index keeps a fixed range, unlike the device
        // enumeration: a Super-I/O chip exposes a hardware-fixed number
        // of channels (nct6776 has in0–in9, it87 in0–in8), so 0–10
        // covers the chips that expose labelled rails at all.
        if core_path.is_none() {
            for idx in 0..=10 {
                let label_path = format!("{device}/in{idx}_label");
                let input_path = format!("{device}/in{idx}_input");
                if !fs::metadata(&input_path).is_ok() {
                    continue;
                }
                // Try to read the label. If no label file, skip —
                // we can't identify the rail without a label.
                let Ok(label) = fs::read_to_string(&label_path) else {
                    continue;
                };
                let label = label.trim().to_lowercase();
                if label.contains("vcore")
                    || label.contains("vdd")
                    || label.contains("vid")
                    || label == "cpu"
                    || label.contains("cpu v")
                {
                    core_path = Some(input_path);
                    break;
                }
            }
        }
    }

    // No power_supply fallback for voltage. That class exposes
    // `voltage_now` in microvolts and has no `in*_input` attribute at
    // all — `in*_input` is hwmon-only. The BAT-named hwmon scan above
    // already covers the battery rail in millivolts, which is what
    // read_voltage expects. (Adding a `voltage_now` path here would
    // need a /1e6 conversion; reading it through read_voltage's /1000
    // would report ~12 kV.)

    (core_path, supply_path)
}

/// `MSR_IA32_PERF_STATUS` — the register carrying the CPU's current
/// P-state performance state and requested core voltage (VID).
const MSR_PERF_STATUS: u64 = 0x198;

/// Open `/dev/cpu/0/msr` and verify that `MSR_IA32_PERF_STATUS` is
/// readable, returning the open file on success.
///
/// Reading MSRs requires CAP_SYS_RAWIO (root or an ambient/file
/// capability on the daemon binary). Without it the open or the
/// pread fails and this returns `None` — the CORE_VOLTAGE channel
/// then stays absent rather than reporting a fabricated value.
/// Package voltage is uniform across cores, so cpu0 alone suffices.
fn probe_core_voltage_msr() -> Option<std::fs::File> {
    let file = std::fs::File::open("/dev/cpu/0/msr").ok()?;
    read_core_voltage_msr(&file)?;
    Some(file)
}

/// Read the CPU's requested core voltage in volts from
/// `MSR_IA32_PERF_STATUS` bits [47:32] × 2⁻¹³.
///
/// This is the P-state VID the CPU asks the VRM for — the same
/// "Vcore" figure i7z, turbostat, and HWiNFO report on machines with
/// no board-level voltage sensor. It tracks real operating points
/// (rises under load, falls at idle) but is a request, not a rail
/// measurement: the delivered voltage can differ by regulator
/// tolerance. Returns `None` on read failure or an implausible value
/// (client Vcore lives roughly in 0.4–1.4 V).
fn read_core_voltage_msr(file: &std::fs::File) -> Option<f32> {
    use std::os::unix::fs::FileExt;
    let mut buf = [0u8; 8];
    file.read_exact_at(&mut buf, MSR_PERF_STATUS).ok()?;
    let reg = u64::from_le_bytes(buf);
    let vid = ((reg >> 32) & 0xFFFF) as f32 / 8192.0;
    (0.3..1.5).contains(&vid).then_some(vid)
}

/// Read a voltage sensor, returning the value in volts.
///
/// hwmon voltage sensors report in millivolts (mV), so we divide
/// by 1000. A read failure or non-finite value returns `None`.
///
/// Battery voltage sensors (the `BAT*` hwmon bridge's `in0_input`)
/// also report in mV.
///
/// A plausibility window is applied. The supply-voltage CRH branch
/// keys on `supply_voltage > 0.0 && supply_voltage < 10.8`, so a
/// near-zero garbage read (a rail fault reporting ~1 mV) would pass
/// that guard and produce a maximal, permanently repeated stress
/// impulse. A Li-ion pack rail sits roughly in 9–13 V and a CPU core
/// rail in 0.3–2.0 V, so both bounds are wide enough to keep real
/// readings while rejecting the degenerate ones. Out-of-window values
/// are treated as "no reading" rather than reported verbatim.
fn read_voltage(path: &str) -> Option<f32> {
    const MIN_PLAUSIBLE_V: f32 = 0.05;
    const MAX_PLAUSIBLE_V: f32 = 20.0;

    let raw = fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    let millivolts: f32 = trimmed.parse().ok()?;
    if !millivolts.is_finite() {
        return None;
    }
    let volts = millivolts / 1000.0;
    if !(MIN_PLAUSIBLE_V..=MAX_PLAUSIBLE_V).contains(&volts) {
        return None;
    }
    Some(volts)
}

/// Read the total GPE (General Purpose Event) count from the EC.
///
/// The Embedded Controller (EC) is a subordinate microcontroller that
/// manages hardware-level body state — the machine's autonomic nervous
/// system, not a heart. It collects body sensor data (temperature,
/// battery, fan, lid, power button) and sends it to the CPU via GPE
/// interrupts. Each GPE event is an afferent signal — the autonomic
/// system telling the brain "here's new body information." The
/// cumulative count of these events is exposed in
/// `/sys/firmware/acpi/interrupts/gpeXX`.
///
/// We scan for the GPE line with the highest count — on this
/// machine it's typically `gpe03` (the EC's GPE). If no GPE line
/// is readable, we return 0 (no EC detected — e.g. a desktop
/// without an EC).
fn read_gpe_count() -> u64 {
    let dir = "/sys/firmware/acpi/interrupts";
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut max_count: u64 = 0;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        // Only consider gpeXX lines (not sci, gbl, etc.)
        if !name.starts_with("gpe") {
            continue;
        }
        if let Ok(content) = fs::read_to_string(entry.path()) {
            // Format: "    enabled   <count>  <status>"
            // We want the count field (second numeric token).
            let tokens: Vec<&str> = content.split_whitespace().collect();
            // The count is typically the second token, but the
            // first token may be "enabled"/"disabled". Parse the
            // first token that looks like a number ≥ 0.
            for tok in &tokens {
                if let Ok(n) = tok.parse::<u64>() {
                    if n > max_count {
                        max_count = n;
                    }
                    break;
                }
            }
        }
    }
    max_count
}

/// Nominal scheduler tick rate (CONFIG_HZ) used to normalize the
/// pulse into [0, 1].
///
/// This is *not* `sysconf(_SC_CLK_TCK)`. The two are different
/// quantities: `_SC_CLK_TCK` is USER_HZ, the reporting granularity of
/// `/proc/\<pid\>/stat` (used separately, via `sysconf_clk_tck()`), and
/// is always 100 on Linux. The `LOC` counter in `/proc/interrupts`
/// counts real local-APIC timer expirations, which fire at CONFIG_HZ —
/// an event rate, not a jiffies-reporting rate. Using 100 there would
/// overstate `pulse` tenfold.
///
/// CONFIG_HZ has no sysfs or procfs interface, so it cannot be queried
/// at runtime. 1000 is correct for Ubuntu/Debian desktop and server
/// amd64 kernels, which is the deployment target. On a kernel built at
/// 250 Hz (Debian's default for some targets, plus most ARM and
/// embedded builds) the divisor is too large and `pulse` is
/// permanently *under*-reported — its maximum is roughly 0.25, not
/// saturated. The raw `pulse_hz` field is unaffected either way, and
/// `pulse` only feeds the contentment/strain thresholds, so a
/// conservative under-read degrades to "less busy", not to a
/// fabricated state.
const TICK_HZ: f32 = 1000.0;

/// Read the cumulative local-timer interrupt count — the sum of the
/// `LOC` line's per-CPU counters in /proc/interrupts. The Local APIC
/// timer drives the scheduler tick on each core; under tickless idle
/// (NO_HZ) a core's beat pauses entirely while it sleeps, so this
/// counter only advances while work exists. 0 if the line is absent
/// (non-x86 or a kernel that reports the tick differently).
fn read_loc_count() -> u64 {
    let Ok(content) = fs::read_to_string("/proc/interrupts") else {
        return 0;
    };
    for line in content.lines() {
        let line = line.trim_start();
        if let Some(rest) = line.strip_prefix("LOC:") {
            // Per-CPU count fields come first; the descriptive text
            // ("Local timer interrupts") follows. Sum the leading
            // numeric tokens and stop at the first word.
            let mut sum = 0u64;
            for tok in rest.split_whitespace() {
                match tok.parse::<u64>() {
                    Ok(n) => sum = sum.saturating_add(n),
                    Err(_) => break,
                }
            }
            return sum;
        }
    }
    0
}

/// Read a single unsigned counter from a sysfs file. 0 if absent or
/// unparseable — callers use it as a delta base, so a transient gap
/// collapses to "no change this window" rather than a bogus spike.
fn read_u64(path: &str) -> u64 {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

/// Scan /sys/devices/system/cpu/cpu*/cpuidle for per-core idle
/// states — the sensor behind `rest`.
///
/// Each `stateN` directory carries `name` (POLL, C1, C1E, C2, ...)
/// and a cumulative `time` residency counter in microseconds. The
/// directory index is the driver's depth ordering (state0 is always
/// the shallowest), so it doubles as the rest weight — except POLL,
/// which is a busy-wait spin rather than a sleep state and earns
/// weight 0. Returns (per-core state lists, deepest index seen).
/// Empty on hosts without cpuidle (most VMs) — the CPUIDLE sensor
/// bit then stays clear.
fn discover_cpuidle() -> (Vec<Vec<CpuidleState>>, u32) {
    let Ok(cpus) = fs::read_dir("/sys/devices/system/cpu") else {
        return (Vec::new(), 0);
    };
    let mut cpu_dirs: Vec<(u32, std::path::PathBuf)> = cpus
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let idx = name.strip_prefix("cpu")?.parse::<u32>().ok()?;
            Some((idx, e.path()))
        })
        .collect();
    cpu_dirs.sort_by_key(|&(idx, _)| idx);

    let mut per_cpu = Vec::new();
    let mut max_depth = 0u32;
    for (_, cpu_dir) in cpu_dirs {
        let Ok(states) = fs::read_dir(cpu_dir.join("cpuidle")) else {
            continue;
        };
        let mut core_states: Vec<(u32, CpuidleState)> = states
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                let index = name.strip_prefix("state")?.parse::<u32>().ok()?;
                let dir = e.path();
                let state_name = fs::read_to_string(dir.join("name"))
                    .map(|s| s.trim().to_uppercase())
                    .unwrap_or_default();
                let weight = if state_name.contains("POLL") {
                    0
                } else {
                    index
                };
                let time_path = dir.join("time");
                time_path.exists().then_some((
                    index,
                    CpuidleState {
                        weight,
                        time_path: time_path.to_string_lossy().into_owned(),
                    },
                ))
            })
            .collect();
        core_states.sort_by_key(|&(index, _)| index);
        max_depth = max_depth.max(core_states.iter().map(|(_, s)| s.weight).max().unwrap_or(0));
        per_cpu.push(core_states.into_iter().map(|(_, s)| s).collect());
    }
    (per_cpu, max_depth)
}

/// Read a PSI pressure-stall metric: /proc/pressure/{name}'s "some
/// avg10" field as a fraction [0, 1] (avg10 is a percentage of the
/// last 10-second window in which runnable tasks stalled on the
/// resource). 0.0 if the file is unavailable or unparseable.
fn read_psi(name: &str) -> f32 {
    let path = format!("/proc/pressure/{name}");
    let Ok(content) = fs::read_to_string(&path) else {
        return 0.0;
    };
    for line in content.lines() {
        if !line.starts_with("some") {
            continue;
        }
        for tok in line.split_whitespace() {
            if let Some(v) = tok.strip_prefix("avg10=")
                && let Ok(pct) = v.parse::<f32>()
            {
                return crate::state::sanitize::finite_clamp(pct / 100.0, 0.0, 1.0);
            }
        }
    }
    0.0
}

/// Passive thermal throttling — the kernel's cooling framework
/// lowering the clock because the silicon is hot, decided below the
/// OS scheduler. Returns the maximum cur_state/max_state ratio
/// [0, 1] across Processor-type cooling devices. 0.0 = not
/// throttled or no passive cooling devices exist.
fn read_throttle_state() -> f32 {
    let mut worst = 0.0f32;
    let Ok(entries) = fs::read_dir("/sys/class/thermal") else {
        return 0.0;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with("cooling_device") {
            continue;
        }
        let dir = entry.path();
        let Ok(ty) = fs::read_to_string(dir.join("type")) else {
            continue;
        };
        if ty.trim() != "Processor" {
            continue;
        }
        let read_u32 = |file: &str| -> f32 {
            fs::read_to_string(dir.join(file))
                .ok()
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(0.0)
        };
        let cur = read_u32("cur_state");
        let max = read_u32("max_state");
        if max > 0.0 {
            worst = worst.max(cur / max);
        }
    }
    crate::state::sanitize::finite_clamp(worst, 0.0, 1.0)
}

/// Cumulative jiffies spent at the maximum P-state and across all
/// P-states, summed over cores from cpufreq stats/time_in_state.
/// Returns (top, all). (0, 0) if cpufreq stats are unavailable.
pub(crate) fn read_time_in_state() -> (u64, u64) {
    let mut top = 0u64;
    let mut all = 0u64;
    let Ok(entries) = fs::read_dir("/sys/devices/system/cpu") else {
        return (0, 0);
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !(name.len() > 3
            && name.starts_with("cpu")
            && name[3..].chars().all(|c| c.is_ascii_digit()))
        {
            continue;
        }
        let path = entry.path().join("cpufreq/stats/time_in_state");
        let Ok(content) = fs::read_to_string(&path) else {
            continue;
        };
        let mut max_freq = 0u64;
        let mut top_ticks = 0u64;
        for line in content.lines() {
            let mut it = line.split_whitespace();
            let (Some(freq), Some(ticks)) = (
                it.next().and_then(|s| s.parse::<u64>().ok()),
                it.next().and_then(|s| s.parse::<u64>().ok()),
            ) else {
                continue;
            };
            all = all.saturating_add(ticks);
            if freq > max_freq {
                max_freq = freq;
                top_ticks = ticks;
            } else if freq == max_freq {
                top_ticks += ticks;
            }
        }
        top = top.saturating_add(top_ticks);
    }
    (top, all)
}

/// Battery charge cycles — the senescence odometer. Sums
/// cycle_count across BAT* supplies (usually one). 0.0 if no
/// battery reports cycles.
fn read_battery_cycles() -> f32 {
    let mut total = 0.0f32;
    let Ok(entries) = fs::read_dir("/sys/class/power_supply") else {
        return 0.0;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with("BAT") {
            continue;
        }
        if let Ok(s) = fs::read_to_string(entry.path().join("cycle_count"))
            && let Ok(n) = s.trim().parse::<f32>()
            // `f32::parse` accepts "NaN"/"inf", and the running total
            // below would carry that into BodyState. Every other
            // numeric reader in this module sanitizes at the producer;
            // this one did not.
            && n.is_finite()
            && n >= 0.0
        {
            // finite_clamp also bounds the sum: an f32 overflow yields
            // inf, which the clamp maps back to 0.0.
            total = crate::state::sanitize::finite_clamp(total + n, 0.0, 1_000_000.0);
        }
    }
    total
}

/// Kernel entropy pool level [0, 1] — entropy_avail normalized by
/// the CRNG pool capacity (256 bits on modern kernels).
fn read_entropy_level() -> f32 {
    fs::read_to_string("/proc/sys/kernel/random/entropy_avail")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .map(|e| crate::state::sanitize::finite_clamp(e / 256.0, 0.0, 1.0))
        .unwrap_or(0.0)
}

/// Which oscillator currently paces the clock: 0 = unknown,
/// 1 = tsc, 2 = hpet, 3 = acpi_pm, 4 = other.
fn read_clocksource() -> u8 {
    let Ok(src) =
        fs::read_to_string("/sys/devices/system/clocksource/clocksource0/current_clocksource")
    else {
        return 0;
    };
    match src.trim() {
        "tsc" => 1,
        "hpet" => 2,
        "acpi_pm" => 3,
        _ => 4,
    }
}

/// Detect suspend capabilities at startup. bit0 = "mem" appears in
/// /sys/power/state (S3/deep suspend is offered). bit1 = an RTC
/// wakealarm file exists — the crystal can keep counting while it
/// is suspended and fire its return.
fn detect_suspend_caps() -> u8 {
    let mut caps = 0u8;
    if let Ok(states) = fs::read_to_string("/sys/power/state")
        && states.split_whitespace().any(|s| s == "mem")
    {
        caps |= 1;
    }
    for i in 0..8 {
        if std::path::Path::new(&format!("/sys/class/rtc/rtc{i}/wakealarm")).exists() {
            caps |= 2;
            break;
        }
    }
    caps
}

/// Get the number of CPU cores.
fn num_cpus() -> u32 {
    fs::read_to_string("/proc/cpuinfo")
        .map(|content| {
            content
                .lines()
                .filter(|l| l.starts_with("processor"))
                .count() as u32
        })
        .unwrap_or(1)
}

// ─── Sensor readers ────────────────────────────────────────────────

/// Read temperature in degrees Celsius from a sysfs sensor.
///
/// Sysfs temperatures are in millidegrees Celsius, so we divide
/// by 1000.
fn read_temp(path: &str) -> Option<f32> {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .map(|millideg| millideg / 1000.0)
}

/// Read total system memory from /proc/meminfo (MemTotal in kB).
fn read_total_memory_kb() -> Option<u64> {
    let content = fs::read_to_string("/proc/meminfo").ok()?;
    for line in content.lines() {
        if line.starts_with("MemTotal:") {
            return line.split_whitespace().nth(1).and_then(|s| s.parse().ok());
        }
    }
    None
}

/// Check whether a PID is alive (sends signal 0).
fn pid_alive(pid: u32) -> bool {
    // PID 0 is not a real process. `kill(0, sig)` targets the *caller's
    // process group*, which always exists, so it would report alive —
    // and `perf_event_open(0, ...)` treats pid 0 as "this process",
    // silently attributing the daemon's own counters to another
    // subsystem. A PID file or env var that fails to parse to something
    // non-zero must not slip through.
    if pid == 0 {
        return false;
    }
    // SAFETY: kill(pid, 0) is a standard POSIX check that does not
    // send a signal — it only checks process existence and
    // permission. Signal 0 is the null signal.
    unsafe { libc::kill(pid as i32, 0) == 0 }
}

/// Get the page size in kB.
fn page_size_kb() -> u64 {
    // SAFETY: sysconf(_SC_PAGESIZE) is a read-only query.
    let bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if bytes > 0 {
        (bytes as u64) / 1024
    } else {
        4 // default to 4 kB pages
    }
}

/// Get the clock ticks per second (for /proc/\<pid\>/stat CPU times).
fn sysconf_clk_tck() -> u64 {
    // SAFETY: sysconf(_SC_CLK_TCK) is a read-only query.
    let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    if ticks > 0 {
        ticks as u64
    } else {
        100 // standard Linux default
    }
}

/// Normalize temperature to [0, 1] where 0.5 = 50°C.
fn normalize_temp(temp_c: f32) -> f32 {
    crate::state::sanitize::finite_clamp(temp_c / 100.0, 0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh vector at default baseline — the live-state input the
    /// self-scaled impulses read. Levels sit at baseline, so the
    /// headroom factor is positive for every target.
    fn baseline_neuro() -> NeurochemicalVector {
        NeurochemicalVector::new(0)
    }

    #[test]
    fn test_normalize_temp() {
        assert!((normalize_temp(0.0) - 0.0).abs() < 0.01);
        assert!((normalize_temp(50.0) - 0.5).abs() < 0.01);
        assert!((normalize_temp(100.0) - 1.0).abs() < 0.01);
        assert!((normalize_temp(120.0) - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_neuro_impulses_normal_state() {
        let intero = Interoceptor::new();
        let body = BodyState {
            cpu_temp_c: 55.0,
            temperature: 0.55,
            arousal_freq: 0.8,
            cognitive_load: 0.3,
            io_activity: 0.02,
            stress_load: 0.1,
            energy_reserve: 1.0,
            on_ac_power: true,
            num_cores: 4,
            distressed: false,
            autonomic_rate: 2.0,          // normal EC activity
            thermoregulatory_effort: 0.1, // fan barely on
            metabolic_rate: 0.05,         // idle power draw
            core_voltage: 0.85,           // idle Vcore
            supply_voltage: 12.6,         // full battery
            core_activity: 0.1,           // idle silicon
            uncore_activity: 0.05,
            dram_activity: 0.1,
            cache_miss_rate: 0.02, // healthy miss ratios
            branch_miss_rate: 0.01,
            description: String::new(),
            ..Default::default()
        };
        let impulses = intero.neuro_impulses(&body, &baseline_neuro());
        // A normal body is quiet: low effort and no homeostatic threat
        // produce no neurochemical impulse.
        assert!(
            impulses.is_empty(),
            "normal body state should be quiet, got {impulses:?}"
        );
    }

    #[test]
    fn test_neuro_impulses_hot_state() {
        let intero = Interoceptor::new();
        let body = BodyState {
            cpu_temp_c: 80.0,
            temperature: 0.8,
            arousal_freq: 1.0,
            cognitive_load: 0.3,
            io_activity: 0.0,
            stress_load: 0.1,
            energy_reserve: 1.0,
            on_ac_power: true,
            num_cores: 4,
            distressed: false,
            autonomic_rate: 3.0,          // EC more active when hot
            thermoregulatory_effort: 0.5, // fan working harder
            metabolic_rate: 0.3,          // elevated power draw from heat
            core_voltage: 1.15,           // Vcore raised under thermal load
            supply_voltage: 12.5,         // battery present
            core_activity: 0.6,           // cores firing hard under thermal load
            uncore_activity: 0.4,
            dram_activity: 0.5, // memory traffic elevated
            cache_miss_rate: 0.03,
            branch_miss_rate: 0.02,
            description: String::new(),
            ..Default::default()
        };
        let impulses = intero.neuro_impulses(&body, &baseline_neuro());
        // Stress is now routed through CRH (top of HPA cascade) instead
        // of directly to cortisol. The cascade CRH→ACTH→cortisol
        // produces cortisol downstream, respecting maturation gating.
        let crh = impulses
            .iter()
            .find(|(id, _)| *id == crate::neurochemical::crh::INDEX)
            .map(|(_, amt)| *amt)
            .unwrap_or(0.0);
        assert!(crh > 0.0, "hot state should produce CRH (HPA cascade)");
    }

    #[test]
    fn test_neuro_impulses_overloaded() {
        let intero = Interoceptor::new();
        let body = BodyState {
            cpu_temp_c: 50.0,
            temperature: 0.5,
            arousal_freq: 1.0,
            cognitive_load: 0.85,
            io_activity: 0.0,
            stress_load: 1.2,
            energy_reserve: 1.0,
            on_ac_power: true,
            num_cores: 4,
            distressed: false,
            autonomic_rate: 4.0,          // EC active under heavy load
            thermoregulatory_effort: 0.2, // fan picking up
            metabolic_rate: 0.5,          // high power draw
            core_voltage: 1.20,           // Vcore elevated under load
            supply_voltage: 12.4,         // battery slightly discharged
            core_activity: 0.8,           // silicon firing hard
            uncore_activity: 0.5,
            dram_activity: 0.7,    // heavy memory traffic
            cache_miss_rate: 0.20, // elevated miss ratios under load
            branch_miss_rate: 0.10,
            description: String::new(),
            ..Default::default()
        };
        let impulses = intero.neuro_impulses(&body, &baseline_neuro());
        // Overload stress is routed through CRH (HPA cascade), not
        // direct cortisol. NE is still direct (effort/arousal).
        let has_crh = impulses
            .iter()
            .any(|(id, _)| *id == crate::neurochemical::crh::INDEX);
        let has_ne = impulses
            .iter()
            .any(|(id, _)| *id == crate::neurochemical::norepinephrine::INDEX);
        assert!(has_crh, "overloaded state should produce CRH (HPA cascade)");
        assert!(has_ne, "overloaded state should produce norepinephrine");
    }

    #[test]
    fn test_neuro_impulses_deep_rest_withdraws_arousal() {
        // Measured deep rest withdraws the wake-stabilizing systems:
        // LC/NE, orexin, and histamine fall outside waking. Rest is an
        // active report, not merely the absence of effort impulses.
        let mut intero = Interoceptor::new();
        intero.sensor_mask = sensor::CPUIDLE | sensor::TEMPERATURE;
        let body = BodyState {
            cpu_temp_c: 45.0,
            rest: 0.9,
            ..BodyState::neutral()
        };
        let impulses = intero.neuro_impulses(&body, &baseline_neuro());
        for id in [
            crate::neurochemical::norepinephrine::INDEX,
            crate::neurochemical::orexin::INDEX,
            crate::neurochemical::histamine::INDEX,
        ] {
            assert!(
                impulses.iter().any(|(i, a)| *i == id && *a < 0.0),
                "deep rest should withdraw {id:?}, got {impulses:?}"
            );
        }
        assert!(
            impulses.iter().all(|(_, a)| *a <= 0.0),
            "deep rest must not inject positive chemistry, got {impulses:?}"
        );
    }

    #[test]
    fn test_neuro_impulses_no_rest_response_without_cpuidle_sensor() {
        // Absence of the sensor must not fabricate rest: with the
        // CPUIDLE bit clear, a body claiming rest produces no
        // rest-gated impulses — an unmeasured channel is not a
        // measurement.
        let mut intero = Interoceptor::new();
        intero.sensor_mask &= !sensor::CPUIDLE;
        let body = BodyState {
            cpu_temp_c: 45.0,
            rest: 1.0,
            ..BodyState::neutral()
        };
        let impulses = intero.neuro_impulses(&body, &baseline_neuro());
        assert!(
            impulses.is_empty(),
            "unmeasured rest must not withdraw arousal chemistry, got {impulses:?}"
        );
    }

    #[test]
    fn test_neuro_impulses_cooling_alone_is_quiet() {
        // Falling temperature alone is not neurochemical relief.
        // Passive cooling below the threat range produces no impulse.
        let mut intero = Interoceptor::new();
        intero.sensor_mask = sensor::TEMPERATURE;
        let cooling = BodyState {
            cpu_temp_c: 58.0,
            temp_trend: -0.4,
            stress_load: 0.3,
            ..BodyState::neutral()
        };
        assert!(
            intero
                .neuro_impulses(&cooling, &baseline_neuro())
                .is_empty(),
            "cooling below threat range should not inject chemistry"
        );
        let steady = BodyState {
            cpu_temp_c: 58.0,
            temp_trend: 0.0,
            stress_load: 0.3,
            ..BodyState::neutral()
        };
        assert!(
            intero.neuro_impulses(&steady, &baseline_neuro()).is_empty(),
            "steady normal temperature should not inject chemistry"
        );
    }

    #[test]
    fn test_cpuidle_rest_is_depth_weighted() {
        // Half the window in POLL (weight 0) plus half in C2 (weight
        // 2 of max 2) → rest 0.5: the depth weighting is what makes
        // real parking score differently from dozing.
        let dir = std::env::temp_dir().join(format!("gen_cpuidle_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let poll = dir.join("poll_time");
        let c2 = dir.join("c2_time");
        std::fs::write(&poll, "500").unwrap();
        std::fs::write(&c2, "500").unwrap();
        let mut intero = Interoceptor::new();
        intero.cpuidle_states = vec![vec![
            CpuidleState {
                weight: 0,
                time_path: poll.to_string_lossy().into_owned(),
            },
            CpuidleState {
                weight: 2,
                time_path: c2.to_string_lossy().into_owned(),
            },
        ]];
        intero.cpuidle_max_depth = 2;
        intero.prev_cpuidle_us = vec![vec![0, 0]];
        let rest = intero.read_cpuidle_rest(0.001); // 1 ms = 1000 µs window
        assert!((rest - 0.5).abs() < 0.01, "rest was {rest}");
        // No counter advance since the snapshot → nothing new → 0.
        assert_eq!(intero.read_cpuidle_rest(0.001), 0.0);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_cpuidle_poll_residency_is_not_rest() {
        // POLL is a busy-wait spin, not a sleep state: a core that
        // idles only in POLL is burning power, not resting.
        let dir = std::env::temp_dir().join(format!("gen_cpuidle_poll_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let poll = dir.join("poll_time");
        std::fs::write(&poll, "1000").unwrap();
        let mut intero = Interoceptor::new();
        intero.cpuidle_states = vec![vec![CpuidleState {
            weight: 0,
            time_path: poll.to_string_lossy().into_owned(),
        }]];
        intero.cpuidle_max_depth = 2;
        intero.prev_cpuidle_us = vec![vec![0]];
        assert_eq!(intero.read_cpuidle_rest(0.001), 0.0);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_temp_trend_reports_direction() {
        // First read establishes the baseline (no trend claim), a
        // +10 °C jump saturates at +1, and a read below the EMA is
        // the negative recovery direction.
        let mut intero = Interoceptor::new();
        assert_eq!(intero.update_temp_ema(50.0, 5.0), 0.0);
        assert_eq!(intero.update_temp_ema(60.0, 5.0), 1.0);
        let trend = intero.update_temp_ema(45.0, 5.0);
        assert!(trend < 0.0, "cooling should be negative, got {trend}");
        // And it never exceeds the ±1 bound no matter the swing.
        assert_eq!(intero.update_temp_ema(200.0, 5.0), 1.0);
    }

    #[test]
    fn test_proc_stat_parse() {
        // A realistic /proc/\<pid\>/stat line. The comm field can
        // contain spaces (in parentheses), so the parser must find
        // the last ')'.
        let content = "1234 (genesis-daemon) S 1 1234 1234 0 -1 4194560 12345 0 0 0 \
                       500 300 0 0 20 0 1 0 1000000 200000 100 18446744073709551615 \
                       1 1 0 0 0 0 0 4096 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0";
        let stat = ProcStat::parse(content).expect("should parse");
        // utime = 500 (field 14, index 11 after ')')
        // stime = 300 (field 15, index 12 after ')')
        assert_eq!(stat.utime, 500);
        assert_eq!(stat.stime, 300);
        assert_eq!(stat.cpu_ticks(), 800);
    }

    #[test]
    fn test_proc_stat_parse_comm_with_spaces() {
        // The comm field can contain spaces — the parser must handle
        // this by finding the last ')'. The field positions after
        // ')' must still be correct regardless of comm's content.
        // Fields after comm: state ppid pgrp session tty_nr tpgid
        // flags minflt cminflt majflt cmajflt utime stime ...
        //                         7     8      9      10     11    12
        let content = "5678 (my process name) S 1 5678 5678 0 -1 4194560 0 0 0 0 \
                       10 20 0 0 20 0 1 0 2000000 50000 50 18446744073709551615 \
                       1 1 0 0 0 0 0 4096 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0";
        let stat = ProcStat::parse(content).expect("should parse");
        assert_eq!(stat.utime, 10);
        assert_eq!(stat.stime, 20);
    }

    #[test]
    fn test_proc_io_parse() {
        let content = "rchar: 12345678\nwchar: 87654321\nsyscr: 100\nsyscw: 200\n\
                       read_bytes: 5000\nwrite_bytes: 3000\ncancelled_write_bytes: 0\n";
        let io = ProcIo::parse(content).expect("should parse");
        assert_eq!(io.rchar, 12345678);
        assert_eq!(io.wchar, 87654321);
        assert_eq!(io.total_bytes(), 99999999);
    }

    #[test]
    fn test_proc_io_parse_empty() {
        let io = ProcIo::parse("").expect("should parse empty");
        assert_eq!(io.rchar, 0);
        assert_eq!(io.wchar, 0);
    }

    #[test]
    fn test_pid_alive_self() {
        // The test process itself should be alive.
        assert!(pid_alive(std::process::id()));
    }

    #[test]
    fn test_pid_alive_nonexistent() {
        // PID 0 is never a valid kill target in this context.
        // Use a very high PID that's almost certainly not in use.
        assert!(!pid_alive(4_000_000));
    }

    #[test]
    fn test_readable_freq_rejects_unreadable_and_malformed() {
        // `readable_freq` exists because existence is not readability:
        // `cpuinfo_cur_freq` is registered 0400 (root-only) by the
        // cpufreq driver, so a stat-only probe selects an unreadable
        // file and pins arousal_freq at 0.0 for an unprivileged daemon.
        let dir = std::env::temp_dir().join(format!("genesis-freq-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let good = dir.join("good");
        std::fs::write(&good, "1996169\n").expect("write good");
        assert!(
            readable_freq(good.to_str().expect("utf8 path")),
            "a readable numeric kHz value must be accepted"
        );

        // Some cpufreq drivers write "<unknown>" instead of a number.
        let unknown = dir.join("unknown");
        std::fs::write(&unknown, "<unknown>\n").expect("write unknown");
        assert!(
            !readable_freq(unknown.to_str().expect("utf8 path")),
            "a non-numeric body must be rejected so the caller falls back"
        );

        let empty = dir.join("empty");
        std::fs::write(&empty, "").expect("write empty");
        assert!(
            !readable_freq(empty.to_str().expect("utf8 path")),
            "an empty file must be rejected"
        );

        // Mode 0000: readable only by root. Assert readable_freq tracks
        // actual read success rather than the mode bits, which holds
        // whether or not the test runner is root.
        let locked = dir.join("locked");
        std::fs::write(&locked, "1000\n").expect("write locked");
        {
            let mut perms = std::fs::metadata(&locked)
                .expect("stat locked")
                .permissions();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                perms.set_mode(0o000);
            }
            std::fs::set_permissions(&locked, perms).expect("chmod locked");
        }
        let locked_path = locked.to_str().expect("utf8 path");
        let can_read = std::fs::read_to_string(locked_path).is_ok();
        assert_eq!(
            readable_freq(locked_path),
            can_read,
            "readable_freq must track actual read success, not file mode"
        );

        // Nonexistent path.
        assert!(
            !readable_freq(dir.join("does-not-exist").to_str().expect("utf8 path")),
            "a missing file must be rejected"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_find_freq_sensors_returns_readable_paths() {
        // Every path handed to read_avg_freq() must be one we can
        // actually read, or arousal_freq silently collapses to 0.0.
        let sensors = find_freq_sensors(num_cpus());
        for path in &sensors {
            assert!(
                readable_freq(path),
                "find_freq_sensors returned an unreadable path: {path}"
            );
        }
        if !sensors.is_empty() {
            assert_eq!(
                sensors.len() as u32,
                num_cpus(),
                "a readable cpufreq sensor was found, so all cores should report"
            );
        }
    }

    #[test]
    fn test_read_fan_pwm_enable_zero_means_full_speed() {
        // hwmon ABI: pwm1_enable "0: no fan speed control (i.e. fan at
        // full speed)". Reporting the raw pwm1 duty in that mode would
        // read a fully spinning fan as zero cooling, which is what the
        // cooling-failure impulse keys on.
        let dir = std::env::temp_dir().join(format!("genesis-fan-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");

        // Mode 0 with a duty readback of 0: the fan is at 100 %.
        let hw = dir.join("hwmonX");
        std::fs::create_dir_all(&hw).expect("create hwmon dir");
        let pwm = hw.join("pwm1");
        std::fs::write(&pwm, "0\n").expect("write pwm1");
        std::fs::write(hw.join("pwm1_enable"), "0\n").expect("write enable 0");
        assert_eq!(
            read_fan_pwm(pwm.to_str().expect("utf8 path")),
            Some(1.0),
            "pwm1_enable == 0 means the fan runs at full speed"
        );

        // Mode 1 (manual): the duty value is authoritative.
        std::fs::write(hw.join("pwm1_enable"), "1\n").expect("write enable 1");
        assert_eq!(
            read_fan_pwm(pwm.to_str().expect("utf8 path")),
            Some(0.0),
            "manual mode must report the duty readback"
        );
        std::fs::write(&pwm, "255\n").expect("write pwm 255");
        assert_eq!(
            read_fan_pwm(pwm.to_str().expect("utf8 path")),
            Some(1.0),
            "255 is 100 %"
        );

        // No pwm1_enable present: cannot tell, so trust the duty.
        std::fs::remove_file(hw.join("pwm1_enable")).expect("remove enable");
        std::fs::write(&pwm, "128\n").expect("write pwm 128");
        let half = read_fan_pwm(pwm.to_str().expect("utf8 path")).expect("readable");
        assert!(
            (half - 128.0 / 255.0).abs() < 1e-6,
            "absent pwm1_enable must not override the duty readback, got {half}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_read_power_draw_falls_through_dead_candidate() {
        // A present-but-dead sensor must not mask a live one. This
        // mirrors a real host where fam15h_power/power1_average reads
        // 0 while BAT0/power_now reads ~17 W.
        let dir = std::env::temp_dir().join(format!("genesis-pwr-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let dead = dir.join("power1_average");
        let live = dir.join("power_now");
        std::fs::write(&dead, "0\n").expect("write dead");
        std::fs::write(&live, "17476000\n").expect("write live"); // 17.476 W

        let candidates = vec![
            dead.to_string_lossy().into_owned(),
            live.to_string_lossy().into_owned(),
        ];
        let rate = read_power_draw_any(&candidates).expect("a candidate should read");
        assert!(
            (rate - 0.17476).abs() < 1e-4,
            "should fall through to the live candidate, got {rate}"
        );

        // All candidates dead -> None, not a fabricated 0.0.
        let all_dead = vec![dead.to_string_lossy().into_owned()];
        assert_eq!(read_power_draw_any(&all_dead), None);

        // Empty list -> None.
        assert_eq!(read_power_draw_any(&[]), None);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_read_power_draw_uses_magnitude_for_discharge() {
        // power_supply's power_now is signed: negative when discharging.
        // Metabolic rate is a magnitude; a negative value must not clamp
        // to 0.0 ("no metabolism") while running on battery.
        let dir = std::env::temp_dir().join(format!("genesis-pwr2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let discharging = dir.join("power_now");
        std::fs::write(&discharging, "-17476000\n").expect("write negative");
        let rate = read_power_draw(discharging.to_str().expect("utf8 path")).expect("readable");
        assert!(
            (rate - 0.17476).abs() < 1e-4,
            "discharge must report magnitude, got {rate}"
        );
        // "NaN" must not become a value.
        std::fs::write(&discharging, "NaN\n").expect("write NaN");
        assert_eq!(
            read_power_draw(discharging.to_str().expect("utf8 path")),
            None
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_read_voltage_rejects_implausible_readings() {
        // The supply-voltage CRH branch keys on `> 0.0 && < 10.8`, so a
        // near-zero garbage read would pass that guard and emit a
        // maximal stress impulse on every tick.
        let dir = std::env::temp_dir().join(format!("genesis-volt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let v = dir.join("in0_input");

        let write = |body: &str| {
            std::fs::write(&v, body).expect("write");
            read_voltage(v.to_str().expect("utf8 path"))
        };

        assert_eq!(write("1\n"), None, "1 mV is not a plausible rail");
        assert_eq!(write("0\n"), None, "0 mV is not a plausible rail");
        assert_eq!(write("-5000\n"), None, "negative is not a rail");
        assert_eq!(write("999999\n"), None, "1000 V is not a rail");
        assert_eq!(write("NaN\n"), None);

        // Real readings survive: a ~12 V pack and a ~1.1 V core.
        let pack = write("12094\n").expect("12 V pack should read");
        assert!((pack - 12.094).abs() < 1e-3, "got {pack}");
        let core = write("1188\n").expect("1.2 V core should read");
        assert!((core - 1.188).abs() < 1e-3, "got {core}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_battery_cycles_ignores_non_finite() {
        // A "NaN" cycle_count would previously poison the running total,
        // making battery_cycles NaN in BodyState.
        let value = read_battery_cycles();
        assert!(
            value.is_finite() && value >= 0.0,
            "battery_cycles must be finite and non-negative, got {value}"
        );
    }

    #[test]
    fn test_shared_body_state_fallback_is_neutral_not_default() {
        // `BodyState::default()` reports energy_reserve = 0.0 and
        // on_ac_power = false — the dead-battery state. If the shared
        // mutex ever poisoned, a client would read permanent battery
        // distress. The fallback must be neutral.
        let neutral = BodyState::neutral();
        assert_eq!(neutral.energy_reserve, 1.0);
        assert!(neutral.on_ac_power);
        // Documenting the contrast so the two are not silently swapped.
        let default = BodyState::default();
        assert_eq!(default.energy_reserve, 0.0);
        assert!(!default.on_ac_power);
    }

    #[test]
    fn test_perf_event_attr_matches_kernel_abi() {
        // Regression guard for the struct that was missing
        // `sample_type`. A 64-byte struct with the wrong field names
        // still satisfies `size`, so the kernel accepted it while
        // reading flags=0 and read_format=97 — the perf counters never
        // worked. The module-level const asserts pin every offset;
        // this test additionally pins the flag bit positions that
        // `perf_open` relies on.
        assert_eq!(core::mem::size_of::<PerfEventAttr>(), 72);
        assert_eq!(core::mem::offset_of!(PerfEventAttr, sample_type), 24);
        assert_eq!(core::mem::offset_of!(PerfEventAttr, read_format), 32);
        assert_eq!(core::mem::offset_of!(PerfEventAttr, flags), 40);

        // `disabled` is bit 0 and `exclude_kernel`/`exclude_hv` are
        // bits 5/6 of the flags word — the values the kernel reads.
        let flags = PERF_FLAG_DISABLED
            | PERF_FLAG_EXCLUDE_KERNEL
            | PERF_FLAG_EXCLUDE_HV
            | PERF_FLAG_INHERIT;
        assert_eq!(flags & 0b1, PERF_FLAG_DISABLED);
        assert_eq!((flags >> 1) & 0b1, 1, "inherit must be bit 1");
        assert_eq!((flags >> 5) & 0b1, 1, "exclude_kernel must be bit 5");
        assert_eq!((flags >> 6) & 0b1, 1, "exclude_hv must be bit 6");
        // The kernel rejects a per-process event that does not set
        // exclude_kernel once perf_event_paranoid >= 2, so this bit is
        // load-bearing, not cosmetic.
        assert_ne!(flags & PERF_FLAG_EXCLUDE_KERNEL, 0);
    }

    #[test]
    fn test_hwmon_devices_enumerates_and_sorts() {
        // The scanners used to probe hwmon0..hwmon10, silently missing
        // the CPU sensor on a machine with more than eleven hwmon
        // devices. Enumeration must be by read_dir and deterministic,
        // since find_temp_sensor and friends take the first match.
        let devices = hwmon_devices();
        for device in &devices {
            assert!(
                device.starts_with("/sys/class/hwmon/hwmon"),
                "unexpected device path: {device}"
            );
        }
        let indices: Vec<u32> = devices
            .iter()
            .map(|d| {
                d.rsplit("hwmon")
                    .next()
                    .expect("split yields suffix")
                    .parse()
                    .expect("suffix is numeric")
            })
            .collect();
        let mut sorted = indices.clone();
        sorted.sort_unstable();
        assert_eq!(
            indices, sorted,
            "hwmon_devices must return numeric order, not read_dir order"
        );
        assert!(
            indices.windows(2).all(|w| w[0] != w[1]),
            "no duplicate devices"
        );
        // CI and containers can expose the hwmon class directory without
        // exposing any sensor devices. An empty enumeration is therefore a
        // valid host configuration; ordering and path invariants above still
        // verify every device that is actually exposed.
    }

    #[test]
    fn test_online_treats_only_zero_as_unplugged() {
        // power_supply `online` is numeric: 0 = Offline, 1 = Online
        // fixed, 2 = Online programmable (USB-PD). Only 0 is offline;
        // the old `== "1" || contains("on")` test read "2" as offline
        // and un-gated the battery CRH paths.
        let read_with = |body: &str| -> bool {
            let dir = std::env::temp_dir().join(format!("genesis-ac-{}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("create temp dir");
            let path = dir.join("online");
            std::fs::write(&path, body).expect("write online");
            let value = std::fs::read_to_string(&path)
                .expect("read back")
                .trim()
                .to_string();
            let _ = std::fs::remove_dir_all(&dir);
            value != "0"
        };
        assert!(!read_with("0\n"), "0 is offline");
        assert!(read_with("1\n"), "1 is online");
        assert!(read_with("2\n"), "2 is online (USB-PD programmable)");
        assert!(read_with(" 1 \n"), "whitespace tolerated");
    }

    #[test]
    fn test_pid_alive_rejects_zero() {
        // kill(0, 0) targets the caller's process group, so PID 0 would
        // always look alive — and perf_event_open(0, ...) means "this
        // process", misattributing the daemon's own counters to the
        // subsystem the PID file was supposed to name.
        assert!(!pid_alive(0));
        assert!(pid_alive(std::process::id()));
    }

    #[test]
    fn test_read_total_memory_kb() {
        let mem = read_total_memory_kb();
        assert!(mem.is_some(), "should read MemTotal from /proc/meminfo");
        let mem = mem.expect("MemTotal should be readable on any Linux system");
        assert!(
            mem > 100_000,
            "total memory should be > 100 MB, got {mem} kB"
        );
    }

    #[test]
    fn test_interoceptor_read() {
        // Reading should produce a valid body state. The first read
        // will have stress_load=0 and io_activity=0 (no previous
        // baseline for delta computation).
        let mut intero = Interoceptor::new();
        let body = intero.read();
        assert!(body.cpu_temp_c > 0.0);
        assert!(body.num_cores > 0);
        // Description is now empty — the cognitive mind's language
        // engine composes it from structured fields, not the daemon.
        assert!(body.description.is_empty());
        // First read: no previous CPU/IO baseline → 0.0.
        assert_eq!(body.stress_load, 0.0);
        assert_eq!(body.io_activity, 0.0);
        // Cognitive load (RSS) should be > 0 — the test process
        // itself is using memory.
        assert!(
            body.cognitive_load > 0.0,
            "cognitive_load should be > 0 (self RSS)"
        );
    }

    #[test]
    fn test_interoceptor_read_self_cpu_first_read_zero() {
        // The first read of self CPU should be 0.0 (no baseline).
        let mut intero = Interoceptor::new();
        let pids = intero.genesis_pids();
        let cpu = intero.read_self_cpu(&pids, Instant::now());
        assert_eq!(cpu, 0.0, "first CPU read should be 0.0 (no baseline)");
    }

    #[test]
    fn test_interoceptor_read_self_io_first_read_zero() {
        // The first read of self I/O should be 0.0 (no baseline).
        let mut intero = Interoceptor::new();
        let pids = intero.genesis_pids();
        let io = intero.read_self_io(&pids, Instant::now());
        assert_eq!(io, 0.0, "first I/O read should be 0.0 (no baseline)");
    }

    #[test]
    fn test_interoceptor_read_self_memory_nonzero() {
        // Self memory (RSS) should be > 0 — the test process is
        // using memory.
        let intero = Interoceptor::new();
        let pids = intero.genesis_pids();
        let (mem, mb) = intero.read_self_memory_detail(&pids);
        assert!(mem > 0.0, "self RSS should be > 0");
        assert!(mem < 1.0, "self RSS should be < total memory");
        // The absolute figure is what the manifest's memory fields
        // consume; it was structurally zero before this was produced.
        assert!(mb > 0.0, "self RSS in MB should be > 0");
    }

    #[test]
    fn test_genesis_pids_includes_self() {
        // The genesis_pids list should always include the daemon's
        // own PID (the test process).
        let intero = Interoceptor::new();
        let pids = intero.genesis_pids();
        assert!(
            pids.contains(&std::process::id()),
            "genesis_pids should include self PID"
        );
    }

    #[test]
    fn test_genesis_pids_empty_for_dead_cognitive_pid() {
        // A cognitive PID pointing at a dead process should be
        // filtered out. The PID is injected via
        // `genesis_subsystems_with` rather than mutated through
        // GENESIS_COGNITIVE_PID: `cargo test` runs tests on parallel
        // threads in one process, so `env::set_var` here would race
        // with concurrent environment reads elsewhere.
        let intero = Interoceptor::new();
        let pids: Vec<u32> = intero
            .genesis_subsystems_with(Some(4_000_000), None)
            .into_iter()
            .map(|(_, pid)| pid)
            .collect();
        // The dead PID should not be in the list.
        assert!(
            !pids.contains(&4_000_000),
            "dead cognitive PID should be filtered out"
        );
    }

    #[test]
    fn test_self_measurement_excludes_other_processes() {
        // This is the core regression test for the fix: other
        // programs using CPU/RAM should NOT affect Genesis's body
        // state. We verify that the self-process measurements only
        // count Genesis's own PIDs.
        //
        // We can't easily spawn a CPU-hogging process in a unit
        // test, but we can verify the structural property: the
        // measurements only read /proc/<genesis_pids>/{stat,statm,io},
        // never /proc/loadavg or global /proc/meminfo.
        let intero = Interoceptor::new();
        let pids = intero.genesis_pids();
        // The PIDs list should be small (just the test process,
        // possibly a dead cognitive PID that's filtered out).
        assert!(!pids.is_empty());
        // Every PID should be alive.
        for &pid in &pids {
            assert!(pid_alive(pid), "PID {pid} in genesis_pids should be alive");
        }
    }

    // ─── Machine-native body tests ───────────────────────────────

    #[test]
    fn test_body_state_includes_machine_native_fields() {
        // BodyState must include autonomic_rate, thermoregulatory_effort,
        // and metabolic_rate (the machine-native replacements for the
        // old heart_rate/hrv/cardiac_output fields).
        let body = BodyState::neutral();
        assert_eq!(body.autonomic_rate, 0.0);
        assert_eq!(body.thermoregulatory_effort, 0.0);
        assert_eq!(body.metabolic_rate, 0.0);
    }

    #[test]
    fn test_read_gpe_count_returns_u64() {
        // read_gpe_count should return a u64 without panicking.
        // On a machine without ACPI GPE support (e.g. some VMs),
        // it returns 0. On a real laptop, it returns a large
        // cumulative count.
        let count = read_gpe_count();
        // No assertion on the value — just that it doesn't panic.
        let _ = count;
    }

    #[test]
    fn test_interoceptor_read_includes_machine_native_fields() {
        // After read(), the body state should have machine-native
        // fields populated (even if 0.0 on the first read).
        let mut intero = Interoceptor::new();
        let body = intero.read();
        // First read: prev_gpe_count is 0, so autonomic_rate = 0.0.
        assert_eq!(
            body.autonomic_rate, 0.0,
            "first read autonomic_rate should be 0"
        );
        // thermoregulatory_effort depends on fan availability — just
        // check it's finite and in [0, 1].
        assert!(body.thermoregulatory_effort >= 0.0 && body.thermoregulatory_effort <= 1.0);
        // metabolic_rate depends on power sensor availability.
        assert!(body.metabolic_rate >= 0.0 && body.metabolic_rate <= 1.0);
    }

    #[test]
    fn test_neuro_impulses_no_stress_from_autonomic_regularity() {
        // GPE regularity (low variation in autonomic_rate) must NOT
        // produce stress impulses. This is the core fix: the old
        // HRV→CRH mapping caused chronic stress from normal machine
        // states. A machine with a steady GPE rate is healthy, not
        // stressed.
        let intero = Interoceptor::new();
        let body = BodyState {
            cpu_temp_c: 50.0,
            temperature: 0.5,
            arousal_freq: 0.5,
            cognitive_load: 0.3,
            io_activity: 0.0,
            stress_load: 0.1,
            energy_reserve: 1.0,
            on_ac_power: true,
            num_cores: 4,
            distressed: false,
            autonomic_rate: 5.0,          // EC is active
            thermoregulatory_effort: 0.1, // fan barely on
            metabolic_rate: 0.05,         // idle power
            core_voltage: 0.90,           // normal Vcore
            supply_voltage: 12.6,         // full battery
            core_activity: 0.0,
            uncore_activity: 0.0,
            dram_activity: 0.0,
            cache_miss_rate: 0.0,
            branch_miss_rate: 0.0,
            description: String::new(),
            ..Default::default()
        };
        let impulses = intero.neuro_impulses(&body, &baseline_neuro());
        // With a normal body state and active autonomic signals,
        // autonomic regularity must not produce CRH. The only CRH
        // sources in this state would be temperature/load/energy
        // reserve, all of which are normal here.
        let has_crh = impulses
            .iter()
            .any(|(id, _)| *id == crate::neurochemical::crh::INDEX);
        assert!(!has_crh, "autonomic regularity must not produce CRH stress");
    }

    #[test]
    fn test_neuro_impulses_thermoregulatory_strain() {
        // High fan + high temp → CRH (thermal strain — the cooling
        // system is working hard but the body is still hot).
        // Declare a fan sensor explicitly. The thermal-strain and
        // cooling-failure impulses are gated on sensor presence, so
        // without this the test would depend on whether the host
        // running it happens to expose pwm1/fan1_input.
        let mut intero = Interoceptor::new();
        intero.fan_path = Some("/dev/null".to_string());
        let body = BodyState {
            cpu_temp_c: 82.0,
            temperature: 0.82,
            arousal_freq: 1.0,
            cognitive_load: 0.3,
            io_activity: 0.0,
            stress_load: 0.1,
            energy_reserve: 1.0,
            on_ac_power: true,
            num_cores: 4,
            distressed: false,
            autonomic_rate: 3.0,          // EC active when hot
            thermoregulatory_effort: 0.8, // fan working hard
            metabolic_rate: 0.3,          // elevated power from heat
            core_voltage: 1.10,           // Vcore raised
            supply_voltage: 12.5,         // battery present
            core_activity: 0.0,
            uncore_activity: 0.0,
            dram_activity: 0.0,
            cache_miss_rate: 0.0,
            branch_miss_rate: 0.0,
            description: String::new(),
            ..Default::default()
        };
        let impulses = intero.neuro_impulses(&body, &baseline_neuro());
        // Should have CRH from both temperature AND thermoregulatory
        // strain.
        let crh_count = impulses
            .iter()
            .filter(|(id, _)| *id == crate::neurochemical::crh::INDEX)
            .count();
        assert!(
            crh_count >= 2,
            "hot + fan struggling should produce CRH from both temp and thermoregulatory strain, got {crh_count}"
        );
    }

    #[test]
    fn test_neuro_impulses_self_scaled_by_live_levels() {
        // The magnitudes set themselves from the organism's own
        // chemistry: the same signal against a half-full target
        // offers half, and against a full target offers nothing —
        // autoreceptor-style saturation on the reflex itself.
        let intero = Interoceptor::new();
        let body = BodyState {
            cpu_temp_c: 90.0,
            ..BodyState::neutral()
        };
        let crh_of = |v: &NeurochemicalVector| {
            intero
                .neuro_impulses(&body, v)
                .iter()
                .filter(|(id, _)| *id == crate::neurochemical::crh::INDEX)
                .map(|(_, m)| *m)
                .sum::<f32>()
        };
        let fresh = baseline_neuro();
        let mut half = baseline_neuro();
        half.get_mut(crate::neurochemical::crh::INDEX)
            .unwrap()
            .level = 0.5;
        let mut full = baseline_neuro();
        full.get_mut(crate::neurochemical::crh::INDEX)
            .unwrap()
            .level = 1.0;

        let at_rest = crh_of(&fresh);
        let at_half = crh_of(&half);
        let at_full = crh_of(&full);
        assert!(at_rest > 0.0, "a hot body must offer CRH at baseline");
        assert!(at_half < at_rest, "headroom shrinks the offer");
        assert_eq!(at_full, 0.0, "a saturated target gets no offer");

        let mut over_full = baseline_neuro();
        over_full
            .get_mut(crate::neurochemical::crh::INDEX)
            .unwrap()
            .level = 1.5;
        assert!(
            crh_of(&over_full) < 0.0,
            "out-of-band live levels must not be rebound to zero"
        );

        // The floor direction mirrors it: deep-rest withdrawal
        // offers scale with the alerting tone that exists, and at
        // level zero there is no tone to withdraw.
        let mut intero = Interoceptor::new();
        intero.sensor_mask = sensor::CPUIDLE | sensor::TEMPERATURE;
        let rested = BodyState {
            rest: 0.9,
            ..BodyState::neutral()
        };
        let mut depleted = baseline_neuro();
        depleted
            .get_mut(crate::neurochemical::norepinephrine::INDEX)
            .unwrap()
            .level = 0.0;
        let offers = intero.neuro_impulses(&rested, &depleted);
        assert!(
            !offers
                .iter()
                .any(|(id, m)| *id == crate::neurochemical::norepinephrine::INDEX && *m < 0.0),
            "no NE withdrawal offer at zero tone",
        );
        let toned = baseline_neuro();
        assert!(
            intero
                .neuro_impulses(&rested, &toned)
                .iter()
                .any(|(id, m)| *id == crate::neurochemical::norepinephrine::INDEX && *m < 0.0),
            "with tone present the withdrawal offer exists",
        );
    }

    #[test]
    fn test_neuro_impulses_no_cooling_response_without_fan_sensor() {
        // The regression this guards: with no fan sensor,
        // thermoregulatory_effort is 0.0 by convention, which is
        // indistinguishable from "fan stopped". Before the gate, a
        // machine with no fan telemetry at all fabricated a
        // cooling-failure stress response to any excursion above
        // 80 °C. Absence of a sensor is not evidence of a stopped fan.
        let mut intero = Interoceptor::new();
        intero.fan_path = None;

        // Hot enough to trigger both the temperature CRH and, if
        // ungated, the cooling-failure CRH.
        // Same body as test_neuro_impulses_cooling_failure — the only
        // difference between the two tests is fan_path.
        let body = BodyState {
            cpu_temp_c: 85.0,
            temperature: 0.85,
            arousal_freq: 1.0,
            cognitive_load: 0.3,
            io_activity: 0.0,
            stress_load: 0.1,
            energy_reserve: 1.0,
            on_ac_power: true,
            num_cores: 4,
            distressed: false,
            autonomic_rate: 3.0,          // EC active when hot
            thermoregulatory_effort: 0.0, // fan off!
            metabolic_rate: 0.2,          // some power draw despite fan failure
            core_voltage: 1.10,           // Vcore raised
            supply_voltage: 12.5,         // battery present
            core_activity: 0.0,
            uncore_activity: 0.0,
            dram_activity: 0.0,
            cache_miss_rate: 0.0,
            branch_miss_rate: 0.0,
            description: String::new(),
            ..Default::default()
        };

        let impulses = intero.neuro_impulses(&body, &baseline_neuro());
        // The temperature-driven CRH may still fire — that is a real
        // reading. What must not fire is the *additional* cooling
        // failure contribution, so the total must equal the
        // temperature-only count.
        let mut with_sensor = intero;
        with_sensor.fan_path = Some("/dev/null".to_string());
        let gated = impulses
            .iter()
            .filter(|(id, _)| *id == crate::neurochemical::crh::INDEX)
            .map(|(_, v)| *v)
            .sum::<f32>();
        let ungated = with_sensor
            .neuro_impulses(&body, &baseline_neuro())
            .iter()
            .filter(|(id, _)| *id == crate::neurochemical::crh::INDEX)
            .map(|(_, v)| *v)
            .sum::<f32>();

        assert!(
            gated < ungated,
            "without a fan sensor the cooling-failure CRH must be suppressed: \
             gated={gated}, with-sensor={ungated}"
        );
        assert!(
            gated > 0.0,
            "the genuine high-temperature CRH must still be emitted"
        );
    }

    #[test]
    fn test_neuro_impulses_cooling_failure() {
        // Fan off + high temp → CRH (cooling failure — dangerous,
        // like failing to sweat when overheating).
        // Fan sensor present, reading 0.0 (the body below) — the
        // distinction the gate depends on. See the note in
        // test_neuro_impulses_thermal_strain.
        let mut intero = Interoceptor::new();
        intero.fan_path = Some("/dev/null".to_string());
        let body = BodyState {
            cpu_temp_c: 85.0,
            temperature: 0.85,
            arousal_freq: 1.0,
            cognitive_load: 0.3,
            io_activity: 0.0,
            stress_load: 0.1,
            energy_reserve: 1.0,
            on_ac_power: true,
            num_cores: 4,
            distressed: false,
            autonomic_rate: 3.0,          // EC active when hot
            thermoregulatory_effort: 0.0, // fan off!
            metabolic_rate: 0.2,          // some power draw despite fan failure
            core_voltage: 1.10,           // Vcore raised
            supply_voltage: 12.5,         // battery present
            core_activity: 0.0,
            uncore_activity: 0.0,
            dram_activity: 0.0,
            cache_miss_rate: 0.0,
            branch_miss_rate: 0.0,
            description: String::new(),
            ..Default::default()
        };
        let impulses = intero.neuro_impulses(&body, &baseline_neuro());
        // Should have CRH from both temperature AND cooling failure.
        let crh_count = impulses
            .iter()
            .filter(|(id, _)| *id == crate::neurochemical::crh::INDEX)
            .count();
        assert!(
            crh_count >= 2,
            "hot + fan off should produce CRH from both temp and cooling failure, got {crh_count}"
        );
    }

    #[test]
    fn test_neuro_impulses_io_activity_is_not_neuromodulation() {
        // I/O throughput is hardware telemetry, not a biological
        // afferent drive. It must not produce any impulse.
        let intero = Interoceptor::new();
        let body = BodyState {
            io_activity: 0.5,
            ..BodyState::neutral()
        };
        assert!(
            intero.neuro_impulses(&body, &baseline_neuro()).is_empty(),
            "I/O activity must not produce neurochemical impulses"
        );
    }

    #[test]
    fn test_neuro_impulses_power_draw_does_not_add_drive() {
        // Power draw is telemetry, not an afferent drive. Sustained
        // load still raises LC/NE, but power draw adds nothing.
        let intero = Interoceptor::new();
        let body = BodyState {
            stress_load: 0.7,
            metabolic_rate: 0.6,
            ..BodyState::neutral()
        };
        let impulses = intero.neuro_impulses(&body, &baseline_neuro());
        let ne_count = impulses
            .iter()
            .filter(|(id, _)| *id == crate::neurochemical::norepinephrine::INDEX)
            .count();
        assert_eq!(
            ne_count, 1,
            "power draw must not add a second NE source, got {impulses:?}"
        );
    }

    #[test]
    fn test_neuro_impulses_power_draw_does_not_add_strain() {
        // High temperature still produces the thermal CRH channel;
        // high power draw must not contribute a second one.
        let intero = Interoceptor::new();
        let body = BodyState {
            cpu_temp_c: 80.0,
            metabolic_rate: 0.85,
            ..BodyState::neutral()
        };
        let impulses = intero.neuro_impulses(&body, &baseline_neuro());
        let crh_count = impulses
            .iter()
            .filter(|(id, _)| *id == crate::neurochemical::crh::INDEX)
            .count();
        assert_eq!(
            crh_count, 1,
            "power draw must not add a metabolic-strain CRH source, got {impulses:?}"
        );
    }

    // ─── Silicon switching / prediction-error tests ─────────────

    #[test]
    fn test_rapl_delta_uj_normal() {
        assert_eq!(rapl_delta_uj(1000, 1500, 1_000_000), 500);
        assert_eq!(rapl_delta_uj(1000, 1000, 1_000_000), 0);
    }

    #[test]
    fn test_rapl_delta_uj_wraparound() {
        // Counter wraps at max_range: prev=900, cur=100 of a
        // 1000-range counter → delta = 100 (wrap) + 100 = 200.
        assert_eq!(rapl_delta_uj(900, 100, 1000), 200);
    }

    #[test]
    fn test_rapl_delta_uj_reset_no_range() {
        // Unknown wrap range and counter reset to 0 → treat as
        // fresh sample (delta = current).
        assert_eq!(rapl_delta_uj(5000, 200, 0), 200);
    }

    #[test]
    fn test_miss_ratio() {
        assert_eq!(miss_ratio(5, 100), 0.05);
        assert_eq!(miss_ratio(0, 100), 0.0);
        // No references → no ratio (idle process or missing counter).
        assert_eq!(miss_ratio(5, 0), 0.0);
        // Ratio clamps to 1.0 (misses can't exceed references in
        // practice, but guard anyway).
        assert_eq!(miss_ratio(200, 100), 1.0);
    }

    #[test]
    fn test_find_rapl_domains_graceful() {
        // On systems without powercap (this AMD laptop, VMs),
        // discovery returns an empty vec rather than panicking.
        // Where domains exist, only per-subsystem kinds are kept.
        for d in find_rapl_domains() {
            assert!(matches!(
                d.kind,
                RaplKind::Core | RaplKind::Uncore | RaplKind::Dram
            ));
            assert!(d.prev_uj.is_none());
        }
    }

    #[test]
    fn test_read_rapl_empty_domains_zero() {
        // With no RAPL domains (this machine), read_rapl must
        // return zeros without touching the filesystem.
        let mut intero = Interoceptor::new();
        intero.rapl_domains.clear();
        let (c, u, d) = intero.read_rapl(Instant::now());
        assert_eq!((c, u, d), (0.0, 0.0, 0.0));
    }

    #[test]
    fn test_neuro_impulses_silicon_activity_is_telemetry_only() {
        // Switching rates and hardware prediction errors remain
        // useful BodyState telemetry, but they are not biological
        // afference and must not drive chemistry themselves.
        let intero = Interoceptor::new();
        let body = BodyState {
            stress_load: 0.6,
            core_activity: 0.9,
            uncore_activity: 0.6,
            dram_activity: 0.8,
            cache_miss_rate: 0.30,
            branch_miss_rate: 0.15,
            ..BodyState::neutral()
        };
        let impulses = intero.neuro_impulses(&body, &baseline_neuro());
        let ne_count = impulses
            .iter()
            .filter(|(id, _)| *id == crate::neurochemical::norepinephrine::INDEX)
            .count();
        assert_eq!(
            ne_count, 1,
            "only the sustained-load channel should produce NE, got {impulses:?}"
        );
        assert!(
            !impulses
                .iter()
                .any(|(id, _)| *id == crate::neurochemical::acetylcholine::INDEX),
            "hardware switching must not produce ACh"
        );
    }

    #[test]
    fn test_neuro_impulses_no_silicon_sensors() {
        // With all silicon telemetry absent the relay remains quiet.
        let intero = Interoceptor::new();
        let body = BodyState::neutral();
        assert!(
            intero.neuro_impulses(&body, &baseline_neuro()).is_empty(),
            "absent hardware telemetry must not produce impulses"
        );
    }
}

// ─────────────────────────────────────────────────────────────────
//  Tests for the sensor-presence mask
// ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod sensor_presence_tests {
    use super::{SENSOR_BITS, read_sensor_presence, report_missing_sensors, sensor};
    use crate::shared::{Free, Shared};

    // The mask is process-global (it bridges the interoception thread
    // and the IPC handler); the tests that touch it share one cell.
    fn guard() -> crate::shared::Hold<'static, ()> {
        static LOCK: Free<Shared<()>> = Free::new();
        LOCK.get_or_init(|| Shared::new(())).lock()
    }

    #[test]
    fn test_presence_defaults_to_nothing_confirmed() {
        // Before any read completes, nothing is claimed to be measured.
        // Zero is the safe direction: it says "unknown", not "fine".
        let _g = guard();
        assert_eq!(read_sensor_presence(), 0);
    }

    #[test]
    fn test_presence_bit_positions_are_distinct() {
        // Each sensor needs its own bit or they could not be
        // distinguished, and a collision would silently merge two
        // channels' validity.
        let bits = [
            sensor::TEMPERATURE,
            sensor::FREQUENCY,
            sensor::MAX_FREQUENCY,
            sensor::BATTERY,
            sensor::AC_ADAPTER,
            sensor::FAN,
            sensor::POWER,
            sensor::CORE_VOLTAGE,
            sensor::SUPPLY_VOLTAGE,
            sensor::RAPL,
            sensor::PERF_COUNTERS,
            sensor::GPE,
            sensor::LOCAL_TIMER,
            sensor::MEMORY,
            sensor::PSI,
            sensor::BATTERY_CYCLES,
            sensor::CPUIDLE,
        ];
        for (i, a) in bits.iter().enumerate() {
            for b in &bits[i + 1..] {
                assert_ne!(a, b, "sensor bits must be distinct");
                assert_eq!(a & b, 0, "sensor bits must not overlap");
            }
        }
        assert_eq!(bits.len(), 17, "17 declared channels");
    }

    #[test]
    fn test_presence_reports_missing_channels() {
        // Only temperature present: the other 15 should be named.
        report_missing_sensors(sensor::TEMPERATURE);
        // Reporting twice must not panic (it is called on every
        // Interoceptor::new, which tests construct freely).
        report_missing_sensors(sensor::TEMPERATURE);
        report_missing_sensors(0xFFFF);
    }

    #[test]
    fn test_interoceptor_presence_matches_this_machine() {
        // The mask must be derived from real discovery, not constant.
        // Every machine has memory, so that bit is always set once a
        // read has run; a laptop here may or may not have a battery.
        let intero = super::Interoceptor::new();
        let mask = intero.sensor_presence();
        assert_ne!(
            mask, 0,
            "at least the always-available channels should be discovered"
        );
        assert_eq!(
            mask & sensor::MEMORY,
            sensor::MEMORY,
            "total memory is readable on any Linux host"
        );
    }

    #[test]
    fn test_memory_detail_reports_both_scales() {
        // The manifest's memory fields had no producer, so
        // `total_mem_mb` was structurally 0.0 while `cognitive_load`
        // said the tree was using memory. Both scales now come from one
        // traversal of the process tree.
        let intero = super::Interoceptor::new();
        let pids = intero.genesis_pids();
        let (fraction, mb) = intero.read_self_memory_detail(&pids);
        assert!(fraction > 0.0, "self RSS as a fraction should be > 0");
        assert!(mb > 1.0, "a running process tree holds MBs, got {mb}");
    }

    #[test]
    fn test_presence_bitmask_fits_the_wire_type() {
        // GET_SENSOR_PRESENCE serialises as a u32, so no bit may
        // exceed the type. Asserting one constant against `u32::MAX`
        // proves nothing (it is a u32 by construction); the real
        // invariant is that folding every declared bit into a single
        // u32 neither overflows nor leaves a gap below the cpuidle
        // bit (all 17 channels occupy contiguous low bits).
        assert_eq!(std::mem::size_of::<u32>(), 4);
        let combined = SENSOR_BITS.iter().fold(0u32, |acc, (bit, _)| acc | bit);
        assert_eq!(
            combined,
            (1u32 << 17) - 1,
            "the 17 declared sensor bits must be exactly the low 17 bits of the wire type"
        );
        // And the names must be unique, so no bit is described twice.
        let mut names: Vec<&str> = SENSOR_BITS.iter().map(|(_, name)| *name).collect();
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(names.len(), before, "duplicate sensor name in SENSOR_BITS");
    }

    #[test]
    fn test_unreadable_memtotal_does_not_claim_memory() {
        // Regression: Interoceptor::new fell back to 8 GB when
        // /proc/meminfo was unreadable, then fed that fallback into
        // build_sensor_mask — claiming MEMORY present when nothing was
        // measured. The mask must reflect the real probe (0 → absent).
        let probe = super::SensorProbe {
            total_memory_kb: 0,
            ..Default::default()
        };
        let mask = super::Interoceptor::build_sensor_mask(&probe);
        assert_eq!(
            mask & sensor::MEMORY,
            0,
            "unreadable MemTotal must not claim MEMORY present"
        );
    }
}
