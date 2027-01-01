//! IPC layer — the protocol the Python cognitive mind uses to
//! communicate with the Rust subcognitive daemon.
//!
//! One protocol, two transports: the canonical Unix domain socket
//! and the TCP backend (`infrastructure::backend`), which wraps every
//! accepted stream in a capability-token gate before the handshake.
//!
//! # Protocol design
//!
//! The protocol is **length-prefixed binary**, not JSON. This is
//! deliberate:
//!
//! - **Speed**: no parsing overhead. A request is a few bytes.
//! - **Efficiency**: no string allocation for simple commands.
//! - **Type safety**: the protocol is defined in Rust types, not
//!   a schema language.
//!
//! ## Message format
//!
//! Every message (request and response) has the same framing:
//!
//! ```text
//! [u32 LE: payload_len] [u8: command_id] [payload: payload_len-1 bytes]
//! ```
//!
//! The first 4 bytes are the total payload length (including the
//! command_id byte). The command_id determines how to interpret the
//! rest of the payload.
//!
//! ## Commands
//!
//! The authoritative command list is the [`cmd`] module below —
//! every opcode's request/response wire layout is documented on its
//! constant. Summary:
//!
//! | IDs    | Group                                                    |
//! |--------|----------------------------------------------------------|
//! | 1–14   | Core data/ack commands (state, memory, zone, phase, …)   |
//! | 15     | Handshake (protocol version negotiation)                 |
//! | 16–23  | Extended queries and updates (plasticity, body state,    |
//! |        | inference, user affect, episode search/archive/store,    |
//! |        | baseline adjustment)                                     |
//! | 24–33  | Reactive commands — the cognitive mind drives daemon     |
//! |        | functions (advance neuro, consolidate, associate,        |
//! |        | dream, sensors, body control, save, telemetry)           |
//! | 64     | GET_STATE_SNAPSHOT — the mind's CoreStateSnapshot DTO;     |
//! |        | GET_STATE (1) stays the raw brain image for inspection     |
//!
//! ## Notifications (server → client, unsolicited)
//!
//! | ID | Notification      | Payload                        |
//! |----|-------------------|--------------------------------|
//! | 100| PhaseChanged      | u8 old_phase + u8 new_phase    |
//! | 101| EpisodeConsolidated| u64 episode_id                |
//! | 102| DreamInsight      | u64 episode_id + u32 chain_len |
//! | 103| ErrorDetected     | u32 error_code + u16 msg_len   |
//! |    |                   | + msg bytes                    |

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::cognition::SelfModel;
use crate::state::{CognitiveZone, CoreStateSnapshot, GenesisCoreState, ModuleId};
use crate::store::{Episode, EventType, LtmStore, MmapState, RingBuffer};

// ─────────────────────────────────────────────────────────────────
//  Protocol constants
// ─────────────────────────────────────────────────────────────────

/// Protocol version. Increment when the wire format changes.
/// The client sends its version on connect; the daemon rejects
/// mismatches with an explicit error code.
///
/// v2: the body-control response gained a trailing `cpu_boost` byte
/// after the EPP string (and the EPP string itself was previously
/// missing from the Rust client's parser). Bumping the version makes
/// a stale client fail loudly at handshake instead of silently
/// misparsing the body-control payload.
/// v3: BodyState gains the pulse/involuntary/senescence layer —
///     9 f32 + 2 u8 appended before desc_len (fixed header 78→116
///     bytes) — and SET_WAKE_ALARM (34) is added.
/// v4: BodyState gains the parasympathetic layer — rest (depth-
///     weighted cpuidle residency) and temp_trend (thermal deviation
///     from the slow EMA), 2 f32 appended before desc_len (fixed
///     header 116→124 bytes) — plus ANALYZE_CODE (55), the daemon's
///     structural code sense. Neither changes framing, so the version
///     stays 3: BodyState layouts self-disambiguate by exact desc_len
///     match (offsets 54/74/112/120) and unknown opcodes already fail
///     loudly on old daemons.
pub const PROTOCOL_VERSION: u8 = 3;

/// Provenance marker — one letter of the creator lattice (see
/// scripts/provenance.py).
pub(crate) const MARKER_G04: u64 = 0x4753_0441_548A_9F5D;

/// Back-off between `read_consistent` retries on the IPC path.
///
/// Retained for callers that still poll before escalating to the
/// flock-serialized read. The snapshot itself is a single volatile
/// copy — there is no write-in-progress marker to contend with — so
/// the pause only matters when a caller explicitly retries.
const RETRY_BACKOFF: std::time::Duration = std::time::Duration::from_micros(200);

/// Read a consistent `GenesisCoreState` snapshot for a command.
///
/// The volatile snapshot path is taken first — it is lock-free. For
/// a read that cannot overlap a publish, callers can use the
/// flock(LOCK_SH)-serialized
/// [`MmapState::read_consistent_locked`].
fn snapshot_state(mmap: &MmapState) -> Option<GenesisCoreState> {
    for _ in 0..8 {
        if let Some(state) = mmap.read_consistent() {
            return Some(state);
        }
        std::thread::sleep(RETRY_BACKOFF);
    }
    mmap.read_consistent_locked().ok()
}

/// The emotional tag is defined as the `EMOTIONAL_TAG_SIZE` effective
/// neurochemical levels at encode time — a quantity only the body
/// knows. The daemon therefore stamps it from live state on every
/// store rather than trusting the wire field: a memory must carry
/// the chemistry it was actually encoded under, since that is what
/// consolidation, mood-congruent retrieval, and the episode SDR all
/// key on. The client-supplied tag survives only as the fallback for
/// the case where the state snapshot cannot be read at all.
fn live_emotional_tag(mmap: &MmapState, client_tag: [f32; 12]) -> [f32; 12] {
    match snapshot_state(mmap) {
        Some(state) => {
            let mut tag = [0.0f32; 12];
            for (i, v) in tag.iter_mut().enumerate() {
                let level = state.neurochemicals.effective_levels[i];
                *v = crate::state::sanitize::finite_or(level, 0.0);
            }
            tag
        }
        None => client_tag,
    }
}

/// Mirror live STM ring-buffer coordinates into the core state so the
/// snapshot contract reports the store IPC is actually mutating.
fn sync_stm_pointers(mmap: &MmapState, stm: &RingBuffer) {
    let header = stm.header();
    if let Err(e) = mmap.modify(crate::daemon::current_ms(), |state| {
        state.memory.stm_head = header.head;
        state.memory.stm_tail = header.tail;
        state.memory.stm_count = header.count.min(u32::MAX as u64) as u32;
        state.memory.stm_capacity = header.capacity;
    }) {
        eprintln!("[ipc] failed to mirror STM pointers: {e}");
    }
}

/// Mirror the authoritative LTM count into the core state so snapshot
/// consumers do not read a stale direct-store/archive/delete count.
fn sync_ltm_episode_count(mmap: &MmapState, count: u64) {
    if let Err(e) = mmap.modify(crate::daemon::current_ms(), |state| {
        state.memory.ltm_episode_count = count;
    }) {
        eprintln!("[ipc] failed to mirror LTM count: {e}");
    }
}

/// Maximum total payload length we will accept in a single message.
/// The largest legitimate request is `StoreEvent` carrying up to
/// `MAX_PAYLOAD_SIZE` (256 KiB) of text plus its fixed header. 1 MiB
/// gives ample headroom while bounding the allocation a malicious or
/// buggy client can force the daemon to make before we read the body.
/// A length prefix above this is rejected as `PAYLOAD_TOO_LONG`.
pub const MAX_MESSAGE_LEN: usize = 1 << 20; // 1 MiB

/// Command opcodes sent by the cognitive mind to the daemon.
pub mod cmd {
    /// Request the full core state snapshot.
    pub const GET_STATE: u8 = 1;
    /// Request the compact neurochemical summary (`NeuroSummary`).
    pub const GET_NEURO_SUMMARY: u8 = 2;
    /// Store a pre-cognitive event into short-term memory.
    /// The wire emotional_tag is advisory: the daemon always stamps
    /// the tag from its own live effective levels (see STORE_EPISODE's
    /// doc comment). Send all-zeros when the caller has no tag.
    /// Response: [u8 ack][f32×12 stamped_tag].
    pub const STORE_EVENT: u8 = 3;
    /// Retrieve a single episode by ID.
    pub const RETRIEVE_EPISODE: u8 = 4;
    /// Find episodes similar to a query text (SimHash/SDR match).
    pub const FIND_SIMILAR: u8 = 5;
    /// Set the active task zone.
    pub const SET_ZONE: u8 = 6;
    /// Get the current emergent mental phase.
    pub const GET_PHASE: u8 = 7;
    /// Liveness check (round-trip a byte).
    pub const PING: u8 = 8;
    /// Apply a transient neurochemical impulse.
    pub const NEURO_IMPULSE: u8 = 9;
    /// Request short/long-term memory statistics (`MemoryStats`).
    pub const GET_MEMORY_STATS: u8 = 10;
    /// Flush LTM pages to disk (`msync`).
    pub const SYNC: u8 = 11;
    /// Request graceful daemon shutdown.
    pub const SHUTDOWN: u8 = 12;
    /// Update a module's runtime manifest status.
    pub const UPDATE_MODULE_STATUS: u8 = 13;
    /// Request the most recent episodes.
    pub const GET_RECENT_EPISODES: u8 = 14;
    /// Handshake: client sends [u8 client_version], daemon responds
    /// [u8 daemon_version]. If versions differ, the daemon closes
    /// the connection after responding.
    pub const HANDSHAKE: u8 = 15;
    /// Get the plasticity profile — a compact summary of the
    /// metaplastic state (coupling-matrix drift, receptor
    /// sensitivities, BDNF/cortisol levels, plasticity gate) that
    /// the cognitive mind uses to adapt its learning strategy.
    /// Response: PlasticityProfile (40 bytes).
    pub const GET_PLASTICITY_PROFILE: u8 = 16;
    /// Get the interoceptive body state — CPU temperature, frequency,
    /// memory pressure, load, I/O activity, battery, thermal throttling,
    /// cognitive load, and distress level. This is how the cognitive
    /// mind feels its own body. Response: BodyState (current 124-byte
    /// fixed header + trailing variable-length descriptor blocks; v1–v3
    /// clients detect their layout by the exact descriptor offset).
    pub const GET_BODY_STATE: u8 = 17;
    /// Get the body control state — what Genesis is doing to its body
    /// (CPU frequency policy, scheduling priorities, I/O priority,
    /// thermal cap status). This is how the cognitive mind knows what
    /// its neurochemistry is driving. Response: BodyControlState.
    pub const GET_BODY_CONTROL: u8 = 18;
    /// Get the active inference summary — the generative self-model's
    /// projection (surprise, free energy, allostatic load, precision,
    /// dyadic attunement/synchrony, user affect, prediction errors).
    /// Response: InferenceSignals (64 bytes).
    pub const GET_INFERENCE_SUMMARY: u8 = 19;
    /// Update the user affect observation — the cognitive mind's
    /// inference of the user's affective state from conversation
    /// features. This feeds the dyadic affective model. Request:
    /// [f32 valence][f32 arousal][f32 engagement][f32 confidence].
    /// Response: u8 ack (1=ok).
    pub const UPDATE_USER_AFFECT: u8 = 20;
    /// Search episodes by offset — page through all active episodes
    /// for sleep compression compaction. Request:
    /// [u32 limit][u32 offset]. Response: same format as
    /// GET_RECENT_EPISODES.
    pub const SEARCH_EPISODES: u8 = 22;
    /// Retired — never reuse this wire number. Direct baseline edits
    /// let a caller permanently move a homeostatic set-point, bypassing
    /// the body's own dynamics; the only sanctioned chemistry channel
    /// is NEURO_IMPULSE's finite, decaying impulses.
    #[allow(dead_code)]
    pub const NEURO_ADJUST_BASELINE: u8 = 23;

    // ─── Reactive commands (mind-driven, not tick-driven) ───────
    // The daemon no longer runs a fixed tick loop. Instead, the
    // cognitive mind drives each function through IPC commands when
    // internal state (brain waves, thresholds, urges) says it's time.
    // The daemon is a bus — it carries information and executes
    // requests, but never initiates actions on its own.

    /// Advance neurochemical dynamics by dt, then run active inference
    /// and dyadic model update. The mind sends this when brain waves
    /// say it's time to advance. Request: [f32 dt]. Response:
    /// [u8 ack][f32 surprise][f32 free_energy][f32 precision]
    /// [f32 allostatic_load][u32 tick_count] = 21 bytes.
    pub const ADVANCE_NEURO: u8 = 24;
    /// Consolidate STM → LTM. The mind sends this when STM fill
    /// crosses a threshold weighted by consolidation_weight.
    /// Response: [u8 ack][u32 consolidated] = 5 bytes.
    pub const CONSOLIDATE: u8 = 25;
    /// Find associations for recent episodes. The mind sends this when
    /// new episodes have been stored. Response: [u8 ack][u32 associations]
    /// = 5 bytes.
    pub const ASSOCIATE: u8 = 26;
    /// Run one dream cycle (only meaningful when sleeping). The mind
    /// sends this when sleep state + dream pressure cross a threshold.
    /// Response: [u8 ack][u32 dream_insights] = 5 bytes.
    pub const DREAM: u8 = 27;
    /// Read hardware sensors and apply interoception impulses to
    /// neurochemistry. The mind sends this when it wants to feel its
    /// body. Response: [u8 ack] + BodyState (same as GET_BODY_STATE).
    pub const READ_SENSORS: u8 = 28;
    /// Read neurochemistry and apply CPU frequency, scheduling
    /// priority, and I/O priority. The mind sends this when
    /// neurochemistry has changed enough to warrant a different policy.
    /// Response: [u8 ack] + BodyControlState (same as GET_BODY_CONTROL).
    pub const APPLY_BODY_CONTROL: u8 = 29;
    /// Save the active inference model to disk. The mind sends this
    /// periodically or before shutdown. Response: [u8 ack].
    pub const SAVE_INFERENCE: u8 = 30;
    /// Archive an episode from LTM. Used by sleep compression to
    /// compact low-salience episodes after extracting their semantic
    /// content. Unlike a hard delete, the archived episode remains
    /// retrievable by ID — it is only removed from the active
    /// similarity index. Request: [u64 episode_id]. Response: u8 ack
    /// (1=ok, 0=not found).
    pub const ARCHIVE_EPISODE: u8 = 31;
    /// Store an episode directly in LTM, bypassing STM. Used by the
    /// cognitive mind for deliberate memory stores (conversation turns,
    /// learning events) where the real LTM episode ID is needed
    /// immediately for Python-side tracking (MemoryRecord, attractor
    /// network, RIF). Raw pre-cognitive events should still use
    /// STORE_EVENT (STM path); STORE_EPISODE is for memories the
    /// cognitive mind has already decided are worth keeping.
    /// Request:  [u64 timestamp][u8 event_type][u8 source_module]
    ///           [f32 salience][f32×12 emotional_tag]
    ///           [u16 text_len][text bytes]
    /// The wire emotional_tag is advisory: the daemon always stamps
    /// the tag from its own live effective levels (it is defined as
    /// the body's chemistry at encode time, which only the body can
    /// know). Send all-zeros when the caller has no tag of its own.
    /// Response: [u8 ack (1=ok, 0=failed)][u64 episode_id] (on ack=1)
    ///           [f32×12 stamped_tag] (on ack=1)
    pub const STORE_EPISODE: u8 = 32;
    /// Get per-subsystem silicon telemetry — which part of the mind's
    /// process tree is firing. Each subsystem (daemon, cognitive,
    /// retina — the eye is its own process) reports its own CPU share,
    /// I/O share, and
    /// microarchitectural prediction-error ratios (cache/branch
    /// misses). The cognitive mind correlates this with its task
    /// zone to feel *where* its activity lives. Response:
    /// [u8 count] then per subsystem:
    ///   [u8 subsystem][u32 pid][f32 cpu][f32 io]
    ///   [f32 cache_miss_rate][f32 branch_miss_rate] = 21 bytes each.
    pub const GET_SUBSYSTEM_TELEMETRY: u8 = 33;

    /// Arm or disarm the RTC wake alarm — the machine choosing when
    /// to exist next. The RTC crystal keeps counting through suspend
    /// and fires an interrupt that wakes the hardware at the chosen
    /// Unix timestamp. The mind sends this when its volition layer
    /// schedules a return; the actual suspend remains a separate,
    /// deliberate action (logind/systemctl).
    ///   Request:  [u64 epoch_secs] (0 = disarm)
    ///   Response: [u8 ok][u64 armed_epoch] — ok=1 and armed_epoch is
    ///             the alarm the hardware reports afterward; ok=0 when
    ///             arming failed (no sudo grant, kernel
    ///             rejected), armed_epoch = currently armed alarm (0
    ///             when none).
    pub const SET_WAKE_ALARM: u8 = 34;

    /// Set how much authority the inference engine has to choose its
    /// own policy on Genesis's behalf.
    ///
    /// Choosing a policy is a decision about what to feel and do, not a
    /// reflex, so it belongs to her cognition rather than to the
    /// engine's own expected-free-energy scoring. This lets her
    /// delegate some of that judgement and keep some, and lets her
    /// withdraw it — a grant, not a build-time property.
    ///
    /// Request: [f32 authority]. Finite values are applied verbatim;
    /// non-finite input becomes 0.
    /// Response: [u8 ack] + [f32 applied] (the value written).
    pub const SET_POLICY_AUTHORITY: u8 = 35;

    /// Which optional hardware sensors this machine actually has.
    ///
    /// `GET_BODY_STATE` returns ~30 values with no per-channel validity,
    /// so a channel backed by no sensor is indistinguishable from one
    /// reading a healthy zero. That distinction is the whole basis of
    /// the interoception layer's rule that an absent sensor must never
    /// be treated as a measurement, so it needs to reach the cognitive
    /// layer explicitly.
    ///
    /// Response: [u32 mask] — a bitmask of
    /// `interoception::sensor::*`. A set bit means the matching
    /// BodyState field carries a real reading; a clear bit means there
    /// is no sensor and the field is a placeholder. Zero means nothing
    /// has been discovered yet, which is the safe direction.
    ///
    /// Additive: no BodyState layout changed, so this does not bump
    /// PROTOCOL_VERSION. An older daemon rejects it as unknown, which
    /// the client handles by treating every channel as unverified.
    /// The mask widened to u32 when bit 16 (cpuidle) was added — the
    /// payload grew, which a u16-reading client simply truncates, so
    /// forward/backward decode stays safe in both directions.
    pub const GET_SENSOR_PRESENCE: u8 = 36;

    /// How many times Genesis has changed task zone and emergent phase,
    /// and how long it has spent in each.
    ///
    /// Response: [u8 zone_count][u8 phase_count] then per zone:
    ///   [u32 count][u64 total_ms]
    /// then per phase, same 12-byte record.
    ///
    /// Emergent phase transitions are a stated contribution, but nothing
    /// measured them: `ActiveZones` holds one `zone_duration_ms` sample
    /// that every transition overwrites, and no count at all. So neither
    /// how often the system changed phase nor how long it dwelled in
    /// each was answerable — an oscillating system looked identical to a
    /// settled one.
    ///
    /// Zone and phase are reported separately because they are driven by
    /// different mechanisms: the zone follows intentions, the phase
    /// follows neurochemistry. Oscillating in one while stable in the
    /// other is a distinct fault.
    ///
    /// Counts are process-local and reset on restart, which suits a
    /// rate. Zone and phase indices index the `CognitiveZone` and
    /// `MentalPhase` discriminants; an index with no accumulated time
    /// reads as zero.
    ///
    /// Additive, like GET_SENSOR_PRESENCE: no BodyState layout changed.
    pub const GET_ZONE_TRANSITIONS: u8 = 37;

    /// Which of Genesis's own processes are alive, and how many have died.
    ///
    /// A subsystem that dies used to vanish from
    /// `GET_SUBSYSTEM_TELEMETRY` with no trace, so a crashed organ was
    /// indistinguishable from one that was never started. This reports
    /// liveness explicitly and counts losses.
    ///
    /// Response: `[u16 alive_mask][u16 deaths][u8 last_death]`
    ///
    /// Bit *n* of `alive_mask` is set while subsystem *n* is running
    /// (0 = daemon, 1 = cognitive, 2 = retina — the eye's sole
    /// carrier, its own process). `deaths` counts
    /// transitions from alive to not-alive since startup; a subsystem
    /// that was never running does not count. `last_death` is the
    /// subsystem index of the most recent loss, or 0xff if none.
    ///
    /// Additive, like the other telemetry commands: no BodyState layout
    /// changed.
    pub const GET_PROCESS_HEALTH: u8 = 38;

    /// Advance the body by an explicit step. **Evaluation only.**
    ///
    /// The production path (`ADVANCE_NEURO`) takes no step: the daemon
    /// owns time and measures its own elapsed interval, because a
    /// caller-chosen step is what let the mind dictate the body's
    /// integration rate. Offline experiments still need one — the
    /// causal assay in `python/eval/assay.py` advances
    /// a fixed number of ticks and reads the per-tick response, so `dt`
    /// is its independent variable and cannot be the daemon's wall clock.
    ///
    /// Deliberately a *separate command* rather than a parameter on
    /// `ADVANCE_NEURO`: the production entry point has no way to be
    /// called with a caller-chosen step, so the coupling cannot be
    /// reintroduced by a well-meaning caller. Only ever used against an
    /// isolated daemon in a temporary data directory (`eval/harness.py`),
    /// never the live one.
    ///
    /// Request: [f32 dt]. Response: same 21-byte shape as
    /// ADVANCE_NEURO, so the existing client decode path is reused.
    pub const ADVANCE_PHYSICS: u8 = 39;
    /// Response: IonSummary (108 bytes).
    ///
    /// Additive: no BodyState layout changed, so PROTOCOL_VERSION is
    /// unaffected. The id continues past ADVANCE_PHYSICS rather than
    /// reusing genesis2's 36, which this tree already spent on
    /// GET_SENSOR_PRESENCE.
    pub const GET_ION_SUMMARY: u8 = 40;
    /// Retired — never reuse this wire number. Volitional pushes onto
    /// the sleep-wake network were removed: `/sleep` and `/wake` act
    /// through neurochemical impulses only (the chemicals control, as
    /// in a real brain — nothing exogenous is held on the wire).
    #[allow(dead_code)]
    pub const SET_VOLITION: u8 = 46;

    /// Physical field-probe signature — the body's real measured
    /// substrate dynamics (throughput/jitter band energies, P-state
    /// and interrupt rates, carrier frequency, electrical and radio
    /// telemetry) decomposed at the wave bands' center frequencies.
    /// Response: 408 bytes (v6; v5 was 328, v4 308, v3 195, v2 114, v1 102),
    /// layout in `daemon::field_probe`.
    /// Additive: PROTOCOL_VERSION is unaffected.
    /// When the probe thread isn't running the reply is a single
    /// `READ_FAILED` byte, so an unavailable channel never reads as
    /// a healthy zero.
    pub const GET_FIELD_PROBE: u8 = 47;

    /// Retired — never reuse this wire number. The mind's modeled
    /// carrier-band phase is no longer pushed into the probe's
    /// generator: modeled state does not assert onto a physical
    /// quantity. The phase lock is one-directional — the signature's
    /// measured response phase pulls the model's band phase
    /// (physics → model); nothing runs back.
    #[allow(dead_code)]
    pub const SET_FIELD_PHASE: u8 = 48;

    /// Set the carrier's real-work modulation — the write side of the
    /// embodiment experiment. Request: [f32 depth][f32 freq_hz].
    /// Depth 0..1 scales the work-slice modulation (0 = unmodulated
    /// work, carrier silent). Freq 0 hands the rhythm back to the
    /// body's phase; positive overrides it (clamped 0.1..100 Hz) so
    /// evaluation can drive arbitrary bands — including infraslow
    /// rates where the thermal field can hold an oscillation.
    /// Reply: [u8 ack]. Additive: PROTOCOL_VERSION unaffected.
    pub const SET_FIELD_CARRIER: u8 = 49;

    /// RETIRED — pinned so the wire number is never reused. The
    /// per-person dyadic snapshot channel was removed with the
    /// person registry; the interlocutor model's coupling output is
    /// applied to neurochemistry inside the tick.
    #[allow(dead_code)]
    pub const GET_DYADIC_STATE: u8 = 50;

    /// The daemon's process-local internals — the gears no state file
    /// or CoreState field exposes: every adaptive gate's full snapshot
    /// (bounds, period, next-fire countdown, smoothed demand), the
    /// mind lease, tick counter, and last-applied
    /// body-policy values, plus the autonomous fallback's own gates.
    /// Response: `[u8 ack]` (1) then UTF-8 `key=value` lines —
    /// self-describing and additive, so a reader written today still
    /// parses tomorrow's longer dump. Observation only: the daemon
    /// owns the clock; the mind sees the gears.
    /// Additive: PROTOCOL_VERSION is unaffected.
    pub const GET_INTERNALS: u8 = 51;

    /// The optic nerve's subcortical channel state — the body's own
    /// read of the retinal segment, not the mind's: photopic and
    /// melanopic irradiance, motion energy, the collicular orienting
    /// transient, the SCN light drive it is currently feeding the
    /// oscillator, and the thalamic relay gate the mind must honour
    /// (it approaches 0 in NREM — sensory transmission is blocked at
    /// the thalamus, so a `see` during sleep is a blind look).
    /// Response: `[u8 ack]` then `optic_nerve::OpticState::to_wire`
    /// (58 bytes, fixed layout — additive tail: a daemon that predates
    /// the pupil/lens/lid fields sends the shorter body and the mind
    /// reads them as unreported). A daemon that has never seen a frame
    /// still answers — the eye_absent flag is a reading, not an error.
    /// Additive: PROTOCOL_VERSION is unaffected.
    pub const GET_OPTIC_STATE: u8 = 52;

    /// Corticothalamic feedback — the mind's engagement gain onto the
    /// thalamic relay, the layer-6 V1→dLGN projection. Modulatory
    /// only: it scales the relay within ±40% and can never open a
    /// gate the sleep stage has closed. Request: `[f32 gain]` in
    /// [0, 1] (0.5 = neutral). Response: `[u8 ack]` (1) or
    /// `PAYLOAD_TOO_SHORT`. Additive: PROTOCOL_VERSION unaffected.
    pub const SET_OPTIC_GAIN: u8 = 53;

    // 54 was the voluntary focus request (SET_FOCUS). It had no
    // internal caller and was retired with the eye tool; the number
    // is left unused so later command IDs stay stable.

    /// Structural code analysis — the daemon's code sense. Request:
    /// `[u16 path_len][path utf-8][u32 source_len][source utf-8]`.
    /// Response: `[u8 ack]` + the UTF-8 line report described on
    /// [`crate::cognition::code_analysis::analysis_to_wire`]; a source
    /// that fails to parse returns `INVALID_VALUE` so the mind can fall
    /// back to its own lightweight parser. Stateless — pure function
    /// of the payload, no TickLoop needed.
    pub const ANALYZE_CODE: u8 = 55;

    /// The cognitive mind's PID, pushed over IPC when a new mind
    /// re-inhabits a surviving body. `GENESIS_COGNITIVE_PID` names the
    /// launcher alive at spawn; after a re-inhabitation it still holds
    /// the dead launcher's PID, and interoception would measure a
    /// corpse. Request: `[u32 pid]`. Response: `[u8 ack]` (1) or
    /// `PAYLOAD_TOO_SHORT`. Additive: PROTOCOL_VERSION unaffected.
    pub const SET_COGNITIVE_PID: u8 = 56;

    /// The mind's voluntary eyelid openness [0, 1] — the orbicularis
    /// oculi the camera hardware lacks. Composes with the sleep
    /// phase's own lid position by `min`: the will can shut an open
    /// eye but cannot open one the stage has closed.
    pub const SET_LID: u8 = 57;

    /// Deep recall — SimHash similarity scan over the *archived* tier
    /// of LTM. Sleep compression retires low-salience episodes to the
    /// archive, where they stay retrievable by ID but leave every
    /// associative index; this reaches them when the active set has
    /// no answer. Request and response are identical to FIND_SIMILAR.
    /// Additive: PROTOCOL_VERSION is unaffected.
    pub const FIND_SIMILAR_ARCHIVED: u8 = 58;

    /// Un-archive an episode — reconsolidation. Clears the archived
    /// flag, returns the episode to the active similarity index,
    /// re-bundles its SDR, and floors its salience at the
    /// reconsolidation level so the next sleep pass retains what
    /// recall actually used. Request/response identical to
    /// ARCHIVE_EPISODE. Additive: PROTOCOL_VERSION is unaffected.
    pub const UNARCHIVE_EPISODE: u8 = 59;

    /// Page through the archived tier — the cold store's table of
    /// contents. Request `[u32 limit][u32 offset]`; response is
    /// `[u32 count]` then per entry `[u64 id][u64 ts][f32 salience]
    /// [u8 flags][u8 source_module][f32×4 emotional_tag]` —
    /// metadata only, no payload text (pruning doesn't need the
    /// body). Additive: PROTOCOL_VERSION is unaffected.
    pub const SEARCH_ARCHIVED: u8 = 60;

    /// Delete an episode for real — the substrate death the archive
    /// only sleepwalks. Marks the deleted flag, removes every index
    /// (id_to_idx, active_ids), and unsubscribes its SDR if still
    /// bundled. The payload slot stays orphaned in the data file —
    /// reclaiming physical space is a rebuild pass, not this call.
    /// Request/response identical to ARCHIVE_EPISODE. Additive:
    /// PROTOCOL_VERSION is unaffected.
    pub const DELETE_EPISODE: u8 = 61;

    /// The LC–VLPO switch's saddle-node margins at the current
    /// operating point — the bistable geometry the homeostat sweeps
    /// through at sleep onset. Request: empty. Response:
    /// `FoldMargins` (40 bytes) — the current homeostat h, the two
    /// fold edges in h-space, h's normalized position between them,
    /// and the bistable flag. Pure observation: the body owns the
    /// switch; the mind reads where in the cusp it sits. Additive:
    /// PROTOCOL_VERSION is unaffected.
    pub const GET_FOLD_MARGINS: u8 = 62;

    /// Arm or disarm the parasympathetic pulse — a slow autonomic
    /// wave riding the carrier's modulation *depth* (contractility,
    /// not rate; the RSA analog — the vagal signature is the pulse's
    /// slow wax and wane, never a pinned tempo). Request:
    /// `[f32 base][f32 mod_freq_hz][f32 mod_depth]`; `mod_freq <= 0`
    /// disarms and depth returns to the static set-point. When armed
    /// the probe integrates the envelope on its own clock — the wave
    /// runs on the body's time whether or not the mind ticks.
    /// Reply: [u8 ack]. Additive: PROTOCOL_VERSION unaffected.
    pub const SET_FIELD_PULSE: u8 = 63;

    /// The mind's contract for core state — a `CoreStateSnapshot`
    /// (versioned, self-describing: magic + version + size). This is
    /// what `GET_STATE` *should* have been: a purpose-built wire DTO
    /// mapped field-by-field from `GenesisCoreState`, so the Python
    /// side never mirrors the brain's byte layout. `GET_STATE`
    /// remains for full-fidelity body inspection (the Rust test
    /// harness reads manifest and zone internals through it).
    /// Additive: PROTOCOL_VERSION unaffected — an older daemon
    /// rejects the unknown opcode loudly.
    pub const GET_STATE_SNAPSHOT: u8 = 64;

    /// Gentle forgetting — the sleep-side housekeeping sweep.
    /// Request: `[u8 mode]` — 0 = dry-run report (nothing is
    /// deleted), 1 = sweep (prune episodes whose traces have decayed
    /// past reach of any retrieval cue, then physically compact the
    /// store to reclaim their bytes). Response:
    /// `[u32 count][u64 bytes]` — for a dry run, the number of
    /// forgettable episodes and the estimated bytes their payloads
    /// occupy; for a sweep, the number forgotten and the bytes
    /// actually reclaimed. The mind decides when housekeeping runs;
    /// the body decides what is unreachable. Additive:
    /// PROTOCOL_VERSION is unaffected.
    pub const FORGET_SWEEP: u8 = 65;

    /// Place her — the ONE place, owned by the body. Two request
    /// forms. Legacy location: `[k × f64]` with k in 2..=6 — the
    /// coordinates of her position, stored exactly as given (a
    /// 2-vector is her place read in a plane; the same point rests
    /// in the bulk's leading coordinate plane — x on the first
    /// latent axis, y on the second). Pose: `[0xFF][u8 n][n × f64]
    /// [u8 flags][d² × f64 frame?][d² × f64 drift?]` — the full
    /// placing act: location plus an optional orthonormal frame
    /// (flags bit 0, the pose's orientation) and skew-symmetric
    /// drift generator (flags bit 1, a bivector in so(d) whose
    /// exponential flow carries the pose each tick — movement).
    /// Pose payloads are never a multiple of 8, so they cannot
    /// collide with the legacy form. An empty payload releases
    /// the place and hands the `inner` fiber's voice back to the
    /// interior oscillators. The body remembers: the pose is
    /// persisted to `place.bin` in the data dir and restored at
    /// boot — where she is survives restarts, drift included;
    /// her location is body state, not a note the mind keeps on
    /// the side. The anchor is an observation, not a command:
    /// each tick moves the layer a bounded fraction of the
    /// geodesic toward it, so her interior goes where it was
    /// placed gradually and the field's own consensus still
    /// pulls. Response: `[u8 ack]`. Additive: PROTOCOL_VERSION
    /// unaffected.
    pub const PLACE_FIELD: u8 = 66;

    /// Where she is — the body's answer, same truth the anchor
    /// holds. Request: empty. Response: `[u8 n][n × f64]` — the
    /// pose's current ambient location (always d = 6); `n = 0`
    /// means she is nowhere in particular and her interior speaks
    /// for itself. When a pose holds, a second block follows:
    /// `[u8 k][k × f64 spec][u8 flags][mats]` — the coordinates
    /// as the placing hand gave them plus the frame/drift flags
    /// and matrices, in the PLACE_FIELD pose layout. Under drift
    /// the ambient location is not the spec: it moves. Readers
    /// that stop after the first block get the same answer as
    /// always. Additive: PROTOCOL_VERSION unaffected.
    pub const GET_PLACE: u8 = 67;

    // ─── Tensor slab ──────────────────────────────────────────
    // Named multidimensional tensors shared between the daemon and
    // the cognitive mind — world frames, salience fields, embeddings,
    // motor fields. The slab is process-local (see
    // `daemon::tensor_slab`); nothing here touches CoreState layout,
    // so all five commands are additive and PROTOCOL_VERSION is
    // unaffected.

    /// Store a named tensor. Request: `[u8 name_len][name utf8]
    /// [u8 dtype][u8 ndim][ndim × u32 dims][payload]`. Response:
    /// `[u8 ack]` (1) or an error byte (`INVALID_VALUE` for a bad
    /// dtype/rank/name/length mismatch or a full slab).
    pub const PUT_TENSOR: u8 = 41;
    /// Fetch a named tensor. Request: `[u8 name_len][name utf8]`.
    /// Response: `[u8 found]` (0 = absent), then the tensor encoding
    /// when found.
    pub const GET_TENSOR: u8 = 42;
    /// List live tensors — names, dtypes, shapes, never payload.
    /// Request: empty. Response: `[u16 count][entries]`.
    pub const LIST_TENSORS: u8 = 43;
    /// Drop a named tensor (idempotent). Request: `[u8 name_len]
    /// [name utf8]`. Response: `[u8 ack]` (1).
    pub const DROP_TENSOR: u8 = 44;
    /// Decode the published motor fields into a concrete target: the
    /// strongest cell of `motor.spatial` projected onto the canonical
    /// 64×64 coordinate grid, plus the strongest disposition of
    /// `motor.actions`. Request: empty. Response: 14 bytes —
    /// `[u8 flags][u8 action_id][f32 a_strength][u16 x][u16 y]
    /// [f32 cell_strength]`; flags bit0 = action present, bit1 = cell
    /// present.
    pub const GET_MOTOR_TARGET: u8 = 45;

    /// Ask the body for the pointer's hand-path: the damped-spring
    /// waypoints from `(sx, sy)` to `(tx, ty)` the mind's desktop
    /// tool rides, so a pointer move *travels* instead of teleporting
    /// (`Outer_World/Rust/workstation/pointer.rs`). Request:
    /// `[i32 sx][i32 sy][i32 tx][i32 ty]`. Response:
    /// `[u16 n_points][n × (i32 x, i32 y)]`.
    pub const GET_POINTER_PATH: u8 = 68;
}

/// Notification opcodes for daemon→cognitive push messages.
///
/// **Reserved / unwired.** The IPC channel is strictly request-response:
/// the daemon never writes an unsolicited message to a client, so none
/// of these are ever sent today. The cognitive mind instead detects
/// these events by polling (`python/infrastructure/
/// notifications.py`,
/// a pull-based queue), which is the active mechanism. These constants
/// reserve the 100+ opcode range for a future push implementation and
/// mirror the Python `NOTIFY_*` constants in
/// `python/genesis_client/protocol.py`; do not remove them without
/// removing that mirror and the accompanying documentation.
pub mod notify {
    /// The emergent mental phase changed.
    pub const PHASE_CHANGED: u8 = 100;
    /// An episode was consolidated from STM to LTM.
    pub const EPISODE_CONSOLIDATED: u8 = 101;
    /// A dream insight was generated during sleep.
    pub const DREAM_INSIGHT: u8 = 102;
    /// An internal error was detected.
    pub const ERROR_DETECTED: u8 = 103;
}

/// Error codes returned as the first byte of a response when a
/// request is malformed or rejected.
///
/// **Convention**: success acks use `1` (not `0`) for historical
/// reasons — the Python client checks `resp[0] == 1`. Error codes
/// are therefore renumbered to `0x80+` so they can never collide
/// with the success byte or any valid data response first byte.
/// A client can unambiguously distinguish success (`1`) from error
/// (`>= 0x80`) by checking the high bit.
pub mod error {
    /// Success (no error).
    pub const OK: u8 = 0;
    /// The request payload was shorter than required.
    pub const PAYLOAD_TOO_SHORT: u8 = 0x80;
    /// The request payload exceeded `MAX_MESSAGE_LEN`.
    pub const PAYLOAD_TOO_LONG: u8 = 0x81;
    /// The command opcode was not recognized.
    pub const UNKNOWN_COMMAND: u8 = 0x82;
    /// The client's protocol version does not match the daemon's.
    pub const VERSION_MISMATCH: u8 = 0x83;
    /// An unexpected internal error occurred.
    pub const INTERNAL_ERROR: u8 = 0x84;
    /// A request field held an invalid value.
    pub const INVALID_VALUE: u8 = 0x85;
    /// State read failed (e.g. corrupt state). Returned instead of
    /// zero-filled data so
    /// callers can distinguish failure from a valid zero state.
    pub const READ_FAILED: u8 = 0x86;
}

// ─────────────────────────────────────────────────────────────────
//  Wire types
// ─────────────────────────────────────────────────────────────────

/// Compact electrochemical ion summary (108 bytes), sent in response
/// to [`cmd::GET_ION_SUMMARY`].
///
/// This is the whole-cell view an interoceptive layer needs: resting
/// concentrations and gradients on both sides of the membrane, the
/// Nernst reversal potential driving each ion, and the transporter
/// state that maintains them. Arrays use [`crate::state::IonId`]
/// order: calcium, chloride, potassium, sodium.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IonSummary {
    /// Intracellular concentrations in mM.
    pub intracellular_mm: [f32; 4],
    /// Extracellular concentrations in mM.
    pub extracellular_mm: [f32; 4],
    /// Nernst reversal potentials in mV.
    pub reversal_potential_mv: [f32; 4],
    /// Relative conductances (K⁺ leak ≈ 1).
    pub conductance: [f32; 4],
    /// Aggregate membrane potential in mV.
    pub membrane_potential_mv: f32,
    /// Na⁺/K⁺-ATPase cycle rate in mM/s.
    pub nak_pump_rate: f32,
    /// Net K⁺/Cl⁻ cotransporter flux in mM/s (positive = outward).
    pub kcl_cotransporter_flux: f32,
    /// Na⁺/Ca²⁺ exchange flux in mM/s of Ca²⁺ (positive = extrusion).
    pub ncx_flux: f32,
    /// ATP availability \[0,1\].
    pub atp_availability: f32,
    /// Log-normalized intracellular Ca²⁺ signal \[0,1\].
    pub calcium_signal: f32,
    /// Effective inhibitory Cl⁻ driving force \[0,1\].
    pub chloride_efficacy: f32,
    /// Depolarization above resting potential \[0,1\].
    pub excitability: f32,
    /// Mean preservation of the four ion gradients \[0,1\].
    pub gradient_integrity: f32,
    /// Normalized channel/transporter workload \[0,1\].
    pub energy_load: f32,
    /// Net membrane current including the electrogenic Na⁺/K⁺ pump.
    pub net_membrane_current: f32,
}

const _: () = {
    use core::mem::offset_of;
    assert!(core::mem::size_of::<IonSummary>() == 108);
    assert!(offset_of!(IonSummary, intracellular_mm) == 0);
    assert!(offset_of!(IonSummary, extracellular_mm) == 16);
    assert!(offset_of!(IonSummary, reversal_potential_mv) == 32);
    assert!(offset_of!(IonSummary, conductance) == 48);
    assert!(offset_of!(IonSummary, membrane_potential_mv) == 64);
    assert!(offset_of!(IonSummary, nak_pump_rate) == 68);
    assert!(offset_of!(IonSummary, kcl_cotransporter_flux) == 72);
    assert!(offset_of!(IonSummary, ncx_flux) == 76);
    assert!(offset_of!(IonSummary, atp_availability) == 80);
    assert!(offset_of!(IonSummary, calcium_signal) == 84);
    assert!(offset_of!(IonSummary, chloride_efficacy) == 88);
    assert!(offset_of!(IonSummary, excitability) == 92);
    assert!(offset_of!(IonSummary, gradient_integrity) == 96);
    assert!(offset_of!(IonSummary, energy_load) == 100);
    assert!(offset_of!(IonSummary, net_membrane_current) == 104);
};

/// The LC–VLPO switch's bistable geometry (40 bytes), sent in
/// response to [`cmd::GET_FOLD_MARGINS`].
///
/// The homeostat `h` is the control parameter of the mutual-
/// inhibition switch; the two fold edges are the saddle-node points
/// where the sleep and wake attractors each cease to exist. Between
/// them three fixed points coexist — both stable branches plus the
/// saddle — and noise can hop the barrier: the hypnagogic flicker
/// regime. An `NaN` edge means the fold lay outside the body's sweep
/// window at query time; `position` is `NaN` whenever either edge is.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FoldMargins {
    /// Current homeostatic sleep drive — the control parameter.
    pub h: f64,
    /// Lower saddle-node: below it the sleep attractor ceases to
    /// exist — the wake-up edge of the hysteresis band.
    pub h_sleep_fold: f64,
    /// Upper saddle-node: above it the wake attractor ceases to
    /// exist — the fall-asleep edge of the hysteresis band.
    pub h_wake_fold: f64,
    /// `h` normalized into the band: 0 = the wake-up edge,
    /// 1 = the fall-asleep edge, outside that range forced-
    /// wake/forced-sleep respectively.
    pub position: f64,
    /// Nonzero when three fixed points coexist — both stable
    /// branches present, flicker possible.
    pub bistable: u8,
    /// Reserved — pads the block to a multiple of eight bytes.
    pub _pad: [u8; 7],
}

const _: () = {
    use core::mem::offset_of;
    assert!(core::mem::size_of::<FoldMargins>() == 40);
    assert!(offset_of!(FoldMargins, h) == 0);
    assert!(offset_of!(FoldMargins, h_sleep_fold) == 8);
    assert!(offset_of!(FoldMargins, h_wake_fold) == 16);
    assert!(offset_of!(FoldMargins, position) == 24);
    assert!(offset_of!(FoldMargins, bistable) == 32);
    assert!(offset_of!(FoldMargins, _pad) == 33);
};

/// Compact neurochemical summary (40 bytes) — sent in response to
/// GetNeuroSummary. This is what the Python side reads to know how
/// Genesis feels without transferring the full state. The trailing
/// dopamine fields were appended in v2 of this packet: older daemons
/// send the 32-byte prefix, and both decoders accept either length —
/// a missing tail reads as zero dopamine tonic/phasic.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]

pub struct NeuroSummary {
    /// Arousal axis: high = alert, low = drowsy.
    pub arousal: f32,
    /// Valence axis: positive = pleasant, negative = unpleasant.
    pub valence: f32,
    /// Global neurochemical tone (overall activation level).
    pub global_tone: f32,
    /// Plasticity gate: how capable the system is of forming new memories.
    pub plasticity_gate: f32,
    /// Memory encoding weight derived from neurochemistry.
    pub encoding_weight: f32,
    /// Memory consolidation weight derived from neurochemistry.
    pub consolidation_weight: f32,
    /// Memory retrieval weight derived from neurochemistry.
    pub retrieval_weight: f32,
    /// Current emergent mental phase.
    pub phase: u8,
    /// Alignment padding.
    pub _pad: [u8; 3],
    /// Tonic dopamine — the slow background level. Reports the
    /// integrated reward environment (vigor; Niv et al., 2007) as
    /// distinct from the burst transient below.
    pub dopamine_tonic: f32,
    /// Phasic dopamine — the fast burst transient of reward
    /// prediction error, decaying on the ~1.5 s scale. The
    /// synaptic tag-and-capture gate reads this directly.
    pub dopamine_phasic: f32,
}

const _: () = {
    use core::mem::offset_of;
    assert!(core::mem::size_of::<NeuroSummary>() == 40);
    assert!(offset_of!(NeuroSummary, arousal) == 0);
    assert!(offset_of!(NeuroSummary, valence) == 4);
    assert!(offset_of!(NeuroSummary, global_tone) == 8);
    assert!(offset_of!(NeuroSummary, plasticity_gate) == 12);
    assert!(offset_of!(NeuroSummary, encoding_weight) == 16);
    assert!(offset_of!(NeuroSummary, consolidation_weight) == 20);
    assert!(offset_of!(NeuroSummary, retrieval_weight) == 24);
    assert!(offset_of!(NeuroSummary, phase) == 28);
    assert!(offset_of!(NeuroSummary, dopamine_tonic) == 32);
    assert!(offset_of!(NeuroSummary, dopamine_phasic) == 36);
};

/// Memory statistics (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MemoryStats {
    /// Number of episodes currently in short-term memory.
    pub stm_count: u64,
    /// Number of episodes in long-term memory.
    pub ltm_count: u64,
    /// Legacy LTM capacity (always `u32::MAX` in v2).
    pub ltm_capacity: u32,
    /// Alignment padding.
    pub _pad: u32,
}

const _: () = {
    use core::mem::offset_of;
    assert!(core::mem::size_of::<MemoryStats>() == 24);
    assert!(offset_of!(MemoryStats, stm_count) == 0);
    assert!(offset_of!(MemoryStats, ltm_count) == 8);
    assert!(offset_of!(MemoryStats, ltm_capacity) == 16);
};

/// Plasticity profile (40 bytes) — a compact summary of the
/// metaplastic state, sent in response to GetPlasticityProfile.
///
/// This exposes the substrate's "learning-to-learn" state so the
/// cognitive mind can adapt its learning strategy. The coupling
/// matrix self-modifies under sustained emotion (metaplasticity);
/// this struct makes that drift observable without transferring the
/// full 1296-byte matrix.
///
/// ## Fields
///
/// | Field | Meaning |
/// |-------|---------|
/// | `plasticity_gate` | BDNF/cortisol-derived gate. High = capable of new memory formation. |
/// | `bdnf_effective` | Effective BDNF level (level × receptor sensitivity). Drives plasticity. |
/// | `bdnf_tonic` | Sustained (tonic) BDNF. Slow signal that drives metaplasticity. |
/// | `cortisol_effective` | Effective cortisol. Acute stress. |
/// | `cortisol_tonic` | Sustained cortisol. Chronic stress signal — suppresses BDNF, blocks metaplasticity. |
/// | `dopamine_effective` | Effective dopamine. Reward/novelty. |
/// | `serotonin_effective` | Effective serotonin. Mood stability; enables BDNF recovery. |
/// | `coupling_drift` | Mean absolute deviation of the coupling matrix from the default. 0 = no metaplastic change. Grows under sustained stress or wellbeing. |
/// | `mean_receptor_sensitivity` | Mean receptor sensitivity across all 18 chemicals. <1 = downregulation (tolerance); >1 = upregulation (sensitization). |
/// | `emergent_phase` | Current emergent mental phase (matches NeuroSummary.phase). |
/// | `_pad` | Alignment padding. |
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PlasticityProfile {
    /// BDNF/cortisol-derived gate. High = capable of new memory formation.
    pub plasticity_gate: f32,
    /// Effective BDNF level (level × receptor sensitivity). Drives plasticity.
    pub bdnf_effective: f32,
    /// Sustained (tonic) BDNF. Slow signal that drives metaplasticity.
    pub bdnf_tonic: f32,
    /// Effective cortisol. Acute stress.
    pub cortisol_effective: f32,
    /// Sustained cortisol. Chronic stress signal — suppresses BDNF, blocks metaplasticity.
    pub cortisol_tonic: f32,
    /// Effective dopamine. Reward/novelty.
    pub dopamine_effective: f32,
    /// Effective serotonin. Mood stability; enables BDNF recovery.
    pub serotonin_effective: f32,
    /// Mean absolute deviation of the coupling matrix from the default. 0 = no metaplastic change.
    pub coupling_drift: f32,
    /// Mean receptor sensitivity across all 18 chemicals. <1 = downregulation; >1 = upregulation.
    pub mean_receptor_sensitivity: f32,
    /// Current emergent mental phase (matches `NeuroSummary.phase`).
    pub emergent_phase: u8,
    /// Alignment padding.
    pub _pad: [u8; 3],
}

const _: () = {
    use core::mem::offset_of;
    assert!(core::mem::size_of::<PlasticityProfile>() == 40);
    assert!(offset_of!(PlasticityProfile, plasticity_gate) == 0);
    assert!(offset_of!(PlasticityProfile, bdnf_effective) == 4);
    assert!(offset_of!(PlasticityProfile, bdnf_tonic) == 8);
    assert!(offset_of!(PlasticityProfile, cortisol_effective) == 12);
    assert!(offset_of!(PlasticityProfile, cortisol_tonic) == 16);
    assert!(offset_of!(PlasticityProfile, dopamine_effective) == 20);
    assert!(offset_of!(PlasticityProfile, serotonin_effective) == 24);
    assert!(offset_of!(PlasticityProfile, coupling_drift) == 28);
    assert!(offset_of!(PlasticityProfile, mean_receptor_sensitivity) == 32);
    assert!(offset_of!(PlasticityProfile, emergent_phase) == 36);
};

/// Interoceptive body state — what Genesis feels about its machine.
///
/// This is a plain data struct (not `#[repr(C)]`) because it contains
/// a `String`. The IPC response is parsed field-by-field rather than
/// memcpy'd.
#[derive(Clone, Debug, Default)]
pub struct BodyStateSummary {
    /// CPU temperature in degrees Celsius (raw).
    pub cpu_temp_c: f32,
    /// Body temperature normalized \[0,1\], 0.5 = normal (50°C).
    pub temperature: f32,
    /// CPU frequency as fraction of max — its arousal level.
    pub arousal_freq: f32,
    /// Memory pressure \[0,1\] — cognitive load.
    pub cognitive_load: f32,
    /// I/O throughput fraction \[0,1\] — data exchange activity.
    /// This is active data processing (reading from and writing to
    /// external storage), not drowsiness.
    pub io_activity: f32,
    /// Self-process CPU usage as a fraction of CPU capacity \[0,2\].
    /// 0.0 = idle, 1.0 = all cores busy, >1.0 = overloaded. Values
    /// above 1.0 indicate the process tree is using more than its
    /// fair share (multiple threads on all cores). The interoceptor
    /// clamps to \[0,2\]; the distress threshold is >1.5.
    pub stress_load: f32,
    /// Battery level \[0,1\], 1.0 = full or on AC.
    pub energy_reserve: f32,
    /// On AC power (true) or battery (false).
    pub on_ac_power: bool,
    /// Number of CPU cores.
    pub num_cores: u32,
    /// Whether any distress condition is active.
    pub distressed: bool,
    /// Autonomic afferent signal rate — GPE interrupts/sec from
    /// the Embedded Controller. The EC is the machine's autonomic
    /// nervous system (a subordinate processor), not a heart.
    /// 0.0 = no EC detected. Informational only; regularity is
    /// normal and does not produce stress.
    pub autonomic_rate: f32,
    /// Thermoregulatory effort — fan speed normalized \[0,1\].
    /// How hard the cooling system is working to remove waste
    /// heat. This is thermoregulation, not cardiac output.
    pub thermoregulatory_effort: f32,
    /// Metabolic rate — power draw normalized \[0,1\]. How much
    /// energy the machine is consuming right now. 0.0 if no
    /// power sensor is available.
    pub metabolic_rate: f32,
    /// Core voltage (Vcore) in volts. Raw CPU electrical state;
    /// 0.0 if no sensor is available.
    pub core_voltage: f32,
    /// Supply voltage (battery rail) in volts.
    /// The cognitive mind reads this for the energy-reserve health
    /// signal (a CRH impulse when critically low). 0.0 if no
    /// battery sensor is available.
    pub supply_voltage: f32,
    /// RAPL core-domain switching rate \[0,1\] — execution-unit
    /// firing at the electron level. 0.0 if no powercap driver.
    pub core_activity: f32,
    /// RAPL uncore-domain switching rate \[0,1\] — integration
    /// fabric (cache/memory-controller) activity.
    pub uncore_activity: f32,
    /// RAPL DRAM-domain switching rate \[0,1\] — memory-subsystem
    /// firing (encoding/retrieval traffic).
    pub dram_activity: f32,
    /// Cache miss ratio of its process tree \[0,1\] from perf
    /// counters — microarchitectural prediction errors. 0.0 if
    /// perf is unavailable (perf_event_paranoid ≥ 4).
    pub cache_miss_rate: f32,
    /// Branch misprediction ratio of its process tree \[0,1\] —
    /// the hardware branch predictor guessing wrong while
    /// running it.
    pub branch_miss_rate: f32,
    /// Local-timer interrupt rate (beats/sec) — the machine's pulse.
    /// Tickless (NO_HZ) cores pause their beat while idle.
    pub pulse_hz: f32,
    /// Pulse normalized \[0,1\]: pulse_hz / (cores × TICK_HZ).
    pub pulse: f32,
    /// Passive thermal throttle state \[0,1\] — the cooling
    /// framework's involuntary cur_state/max_state maximum.
    pub throttle_state: f32,
    /// Share of the last read window at max P-state \[0,1\] —
    /// sustained exertion from cpufreq time_in_state.
    pub top_freq_share: f32,
    /// PSI "some" stall fractions \[0,1\] — runnable work stalled on
    /// CPU, I/O, and memory respectively, kernel-computed.
    pub psi_cpu: f32,
    pub psi_io: f32,
    pub psi_mem: f32,
    /// Battery charge cycles — cumulative lifetime wear.
    pub battery_cycles: f32,
    /// Kernel entropy pool level \[0,1\].
    pub entropy_level: f32,
    /// Current clocksource id (0=unknown, 1=tsc, 2=hpet,
    /// 3=acpi_pm, 4=other).
    pub clocksource: u8,
    /// Suspend capabilities bitmask (bit0=mem sleep offered,
    /// bit1=RTC wakealarm exists).
    pub suspend_caps: u8,
    /// Parasympathetic rest channel \[0,1\] — depth-weighted cpuidle
    /// residency. High = the body is idling in deep C-states.
    /// 0.0 when cpuidle telemetry is unavailable (v4+; 0.0 on
    /// older packets).
    pub rest: f32,
    /// Signed deviation of cpu_temp_c from its slow EMA [-1,1] —
    /// the body's thermal trend. Negative = cooling, positive =
    /// warming (v4+; 0.0 on older packets).
    pub temp_trend: f32,
    /// Thermal forecast layer (v5+) — the body's thermal physics.
    /// `thermal_valid` is the presence bit; the forecast fields are
    /// meaningful only when it is set. Crossing times use −1.0 for
    /// "will not cross within the horizon", 0.0 for "already there".
    pub thermal_valid: bool,
    /// Predicted die temperature 60 s ahead, °C.
    pub thermal_forecast_c: f32,
    /// Modelled dT/dt, °C/s (signed).
    pub thermal_temp_rate: f32,
    /// Estimated local ambient the die relaxes toward, °C.
    pub thermal_ambient_c: f32,
    /// Estimated package power draw, W.
    pub thermal_power_w: f32,
    /// Thermal time constant R·C at current fan, seconds.
    pub thermal_tau_s: f32,
    /// Seconds until forecast crosses 85 °C; −1.0 = not within
    /// horizon, 0.0 = already there.
    pub thermal_t85_s: f32,
    /// Seconds until forecast crosses 95 °C; same convention.
    pub thermal_t95_s: f32,
    /// Human-readable first-person description.
    pub description: String,
}

/// Per-subsystem silicon telemetry — one process's activity signals.
/// `subsystem` is the wire tag: 0 = daemon, 1 = cognitive, 2 = retina
/// (the eye's sole carrier, its own process).
#[derive(Clone, Debug, Default)]
pub struct SubsystemTelemetrySummary {
    /// Subsystem tag (0=daemon, 1=cognitive, 2=retina).
    pub subsystem: u8,
    /// Process ID.
    pub pid: u32,
    /// This process's CPU share \[0,2\] — its slice of stress_load.
    pub cpu: f32,
    /// This process's I/O share \[0,1\] — its slice of io_activity.
    pub io: f32,
    /// This process's cache-miss ratio \[0,1\].
    pub cache_miss_rate: f32,
    /// This process's branch-miss ratio \[0,1\].
    pub branch_miss_rate: f32,
}

/// Per-module telemetry — one brain part's self-reported activity.
#[derive(Clone, Debug, Default)]
pub struct ModuleTelemetrySummary {
    /// ModuleId discriminant (0=Subcognitive … 11=Guardrails).
    pub module_id: u8,
    /// ModuleStatus discriminant (0=Stopped … 5=Error).
    pub status: u8,
    /// Self-reported activity share of the cognitive process.
    pub cpu_share: f32,
    /// The task this part is working on (0 = none). Distinguishes a
    /// part that is busy from one that is busy *on something*.
    pub task_id: u64,
    /// Last error this part reported (0 = none). Lets a failed part be
    /// told apart from one that simply is not running.
    pub error_code: u32,
}

/// Combined response of GET_SUBSYSTEM_TELEMETRY: process-level subsystems
/// (hardware-measured) plus module-level brain parts
/// (self-reported by the cognitive mind).
#[derive(Clone, Debug, Default)]
pub struct SubsystemTelemetryReport {
    /// Per-process subsystem telemetry.
    pub subsystems: Vec<SubsystemTelemetrySummary>,
    /// Per-module brain-part telemetry.
    pub modules: Vec<ModuleTelemetrySummary>,
    /// Wall-clock millisecond the interoception read was published —
    /// the sample's freshness stamp. 0 when the daemon predates it.
    pub published_ms: u64,
}

/// Body control state summary — what Genesis is doing to its body.
///
/// This is the mirror of `BodyStateSummary` (interoception). While
/// `BodyStateSummary` is what it *feels*, `BodyControlSummary` is
/// what it's *doing* — the actions its neurochemistry has driven.
#[derive(Clone, Debug, Default)]
pub struct BodyControlSummary {
    /// CPU frequency floor (kHz).
    pub cpu_min_freq_khz: u32,
    /// CPU frequency ceiling (kHz).
    pub cpu_max_freq_khz: u32,
    /// CPU governor ("schedutil", "powersave", etc.).
    pub cpu_governor: String,
    /// Whether thermal cap is active.
    pub thermally_capped: bool,
    /// Temperature that triggered the cap (0 if no cap).
    pub thermal_cap_temp_c: f32,
    /// Daemon nice value.
    pub daemon_nice: i32,
    /// Cognitive mind nice value.
    pub cognitive_nice: i32,
    /// I/O scheduling class label.
    pub io_class: String,
    /// Plasticity gate that drove I/O priority.
    pub plasticity_gate: f32,
    /// Whether it's controlling the cognitive mind's PID.
    pub controlling_cognitive: bool,
    /// Energy Performance Preference (EPP) profile it set — the
    /// hardware's voltage/frequency operating-envelope hint. Empty
    /// string when EPP is not supported (e.g. acpi-cpufreq).
    pub cpu_epp: String,
    /// Turbo (boost) gate state — the hardware permission to run
    /// above the base P-state. `Unavailable` when the platform
    /// exposes no gate.
    pub cpu_boost: super::cpufreq::BoostState,
    /// Human-readable first-person description.
    pub description: String,
}

/// Serialize a body-control state to the wire layout shared by the
/// GET_BODY_CONTROL and APPLY_BODY_CONTROL responses.
///
/// Layout (little-endian):
///   [u32 cpu_min_freq_khz][u32 cpu_max_freq_khz]
///   [u32 gov_len][gov bytes]
///   [u8 thermally_capped][f32 thermal_cap_temp_c]
///   [i32 daemon_nice][i32 cognitive_nice]
///   [u32 io_class_len][io_class bytes]
///   [f32 plasticity_gate][u8 controlling_cognitive]
///   [u32 epp_len][epp bytes]
///   [u8 cpu_boost]
///   [u32 desc_len][desc bytes]
///
/// APPLY_BODY_CONTROL prepends a one-byte ack. Keeping the layout in a
/// single function prevents the two handlers from drifting — the
/// client's `get_body_control` parser silently fell out of sync with
/// the daemon once already (the EPP string was omitted).
fn serialize_body_control(ctrl: &super::cpufreq::BodyControlState) -> Vec<u8> {
    let gov_bytes = ctrl.cpu_governor.as_bytes();
    let io_bytes = ctrl.io_class.as_bytes();
    let epp_bytes = ctrl.cpu_epp.as_bytes();
    let desc_bytes = ctrl.description.as_bytes();
    let mut resp = Vec::with_capacity(
        8 + 4
            + gov_bytes.len()
            + 1
            + 4
            + 8
            + 4
            + io_bytes.len()
            + 4
            + 1
            + 4
            + epp_bytes.len()
            + 1
            + 4
            + desc_bytes.len(),
    );
    resp.extend_from_slice(&ctrl.cpu_min_freq_khz.to_le_bytes());
    resp.extend_from_slice(&ctrl.cpu_max_freq_khz.to_le_bytes());
    resp.extend_from_slice(&(gov_bytes.len() as u32).to_le_bytes());
    resp.extend_from_slice(gov_bytes);
    resp.push(ctrl.thermally_capped as u8);
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(ctrl.thermal_cap_temp_c, 0.0).to_le_bytes(),
    );
    resp.extend_from_slice(&ctrl.daemon_nice.to_le_bytes());
    resp.extend_from_slice(&ctrl.cognitive_nice.to_le_bytes());
    resp.extend_from_slice(&(io_bytes.len() as u32).to_le_bytes());
    resp.extend_from_slice(io_bytes);
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(ctrl.plasticity_gate, 0.0).to_le_bytes(),
    );
    resp.push(ctrl.controlling_cognitive as u8);
    resp.extend_from_slice(&(epp_bytes.len() as u32).to_le_bytes());
    resp.extend_from_slice(epp_bytes);
    resp.push(ctrl.cpu_boost.to_wire());
    resp.extend_from_slice(&(desc_bytes.len() as u32).to_le_bytes());
    resp.extend_from_slice(desc_bytes);
    resp
}

/// Serialize an interoceptive `BodyState` for the wire.
///
/// Layout (little-endian):
///   [f32 cpu_temp_c][f32 temperature][f32 arousal_freq]
///   [f32 cognitive_load][f32 io_activity][f32 stress_load]
///   [f32 energy_reserve][u8 on_ac_power][u32 num_cores]
///   [u8 distressed][f32 autonomic_rate]
///   [f32 thermoregulatory_effort][f32 metabolic_rate]
///   [f32 core_voltage][f32 supply_voltage]
///   [f32 core_activity][f32 uncore_activity][f32 dram_activity]
///   [f32 cache_miss_rate][f32 branch_miss_rate]
///   — protocol v3: pulse/involuntary/senescence fields —
///   [f32 pulse_hz][f32 pulse][f32 throttle_state]
///   [f32 top_freq_share][f32 psi_cpu][f32 psi_io][f32 psi_mem]
///   [f32 battery_cycles][f32 entropy_level]
///   [u8 clocksource][u8 suspend_caps]
///   — protocol v4: the parasympathetic channels —
///   [f32 rest][f32 temp_trend]
///   — protocol v5: the thermal forecast layer —
///   [u8 thermal_valid][f32 thermal_forecast_c][f32 thermal_temp_rate]
///   [f32 thermal_ambient_c][f32 thermal_power_w][f32 thermal_tau_s]
///   [f32 thermal_t85_s][f32 thermal_t95_s]
///   [u32 desc_len][desc bytes]
///
/// Fixed header = 7×f32 (28) + 1 + 4 + 1 + 10×f32 (40)
///              + 9×f32 (36) + 2×u8 + 2×f32 (8) + 4 + 1 + 7×f32 (29)
///              = 153 bytes.
///
/// GET_BODY_STATE and READ_SENSORS both return this layout (the latter
/// prefixed with a one-byte ack), so the serialization lives in one
/// place. The two previously diverged — READ_SENSORS silently omitted
/// `core_voltage`/`supply_voltage`, which shifted the description parse
/// and fed garbage voltages to the cognitive mind's interoception.
fn serialize_body_state(body: &super::interoception::BodyState) -> Vec<u8> {
    let desc_bytes = body.description.as_bytes();
    let mut resp = Vec::with_capacity(153 + desc_bytes.len());
    // Sanitize outgoing f32 fields — a NaN in the shared body state
    // would propagate to the Python client and corrupt its affect
    // inference.
    resp.extend_from_slice(&crate::state::sanitize::finite_or(body.cpu_temp_c, 0.0).to_le_bytes());
    resp.extend_from_slice(&crate::state::sanitize::finite_or(body.temperature, 0.0).to_le_bytes());
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.arousal_freq, 0.0).to_le_bytes(),
    );
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.cognitive_load, 0.0).to_le_bytes(),
    );
    resp.extend_from_slice(&crate::state::sanitize::finite_or(body.io_activity, 0.0).to_le_bytes());
    resp.extend_from_slice(&crate::state::sanitize::finite_or(body.stress_load, 0.0).to_le_bytes());
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.energy_reserve, 0.0).to_le_bytes(),
    );
    resp.push(body.on_ac_power as u8);
    resp.extend_from_slice(&body.num_cores.to_le_bytes());
    resp.push(body.distressed as u8);
    // Machine-native body fields — autonomic monitoring,
    // thermoregulatory effort, and metabolic rate.
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.autonomic_rate, 0.0).to_le_bytes(),
    );
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.thermoregulatory_effort, 0.0).to_le_bytes(),
    );
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.metabolic_rate, 0.0).to_le_bytes(),
    );
    // Voltage fields — core voltage (Vcore) and supply voltage
    // (battery rail). Both are finite raw volts.
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.core_voltage, 0.0).to_le_bytes(),
    );
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.supply_voltage, 0.0).to_le_bytes(),
    );
    // Silicon switching fields — RAPL per-domain energy rates
    // (normalized [0, 1]) and perf-counter miss ratios. 0.0 on
    // systems without powercap or perf access.
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.core_activity, 0.0).to_le_bytes(),
    );
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.uncore_activity, 0.0).to_le_bytes(),
    );
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.dram_activity, 0.0).to_le_bytes(),
    );
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.cache_miss_rate, 0.0).to_le_bytes(),
    );
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.branch_miss_rate, 0.0).to_le_bytes(),
    );
    // Pulse — local-timer interrupt beats/sec plus the normalized
    // value produced by the interoceptor.
    resp.extend_from_slice(&crate::state::sanitize::finite_or(body.pulse_hz, 0.0).to_le_bytes());
    resp.extend_from_slice(&crate::state::sanitize::finite_or(body.pulse, 0.0).to_le_bytes());
    // Involuntary layer — passive throttle and PSI stalls, plus
    // sustained exertion (top-P-state share of the read window).
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.throttle_state, 0.0).to_le_bytes(),
    );
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.top_freq_share, 0.0).to_le_bytes(),
    );
    resp.extend_from_slice(&crate::state::sanitize::finite_or(body.psi_cpu, 0.0).to_le_bytes());
    resp.extend_from_slice(&crate::state::sanitize::finite_or(body.psi_io, 0.0).to_le_bytes());
    resp.extend_from_slice(&crate::state::sanitize::finite_or(body.psi_mem, 0.0).to_le_bytes());
    // Senescence and entropy — battery cycle odometer (raw count)
    // and the kernel entropy pool level.
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.battery_cycles, 0.0).to_le_bytes(),
    );
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.entropy_level, 0.0).to_le_bytes(),
    );
    resp.push(body.clocksource);
    resp.push(body.suspend_caps);
    // v4 — the parasympathetic channels. rest is depth-weighted
    // cpuidle residency [0, 1]; temp_trend is the signed deviation of
    // cpu_temp_c from its slow EMA [-1, 1]. Appended before desc_len
    // so v3 decoders (desc_len at 112) see a v4 packet as "desc_len
    // mismatched → fixed-field decode, tail ignored" and v4 decoders
    // find their tail at 116–124.
    resp.extend_from_slice(&crate::state::sanitize::finite_or(body.rest, 0.0).to_le_bytes());
    resp.extend_from_slice(&crate::state::sanitize::finite_or(body.temp_trend, 0.0).to_le_bytes());
    // v5 — the thermal forecast layer: the body's physics, not just
    // its reading. Presence bit first, then the forecast fields;
    // t85/t95 carry −1.0 for "will not cross", which sanitize must
    // not flatten — they pass through finite_or unchanged since −1
    // is finite.
    resp.push(body.thermal_valid as u8);
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.thermal_forecast_c, 0.0).to_le_bytes(),
    );
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.thermal_temp_rate, 0.0).to_le_bytes(),
    );
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.thermal_ambient_c, 0.0).to_le_bytes(),
    );
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.thermal_power_w, 0.0).to_le_bytes(),
    );
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.thermal_tau_s, 0.0).to_le_bytes(),
    );
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.thermal_t85_s, -1.0).to_le_bytes(),
    );
    resp.extend_from_slice(
        &crate::state::sanitize::finite_or(body.thermal_t95_s, -1.0).to_le_bytes(),
    );
    resp.extend_from_slice(&(desc_bytes.len() as u32).to_le_bytes());
    resp.extend_from_slice(desc_bytes);
    resp
}

/// Serialize per-subsystem silicon telemetry for GET_SUBSYSTEM_TELEMETRY.
///
/// Layout (little-endian):
///   [u8 count] then per subsystem:
///   [u8 subsystem][u32 pid][f32 cpu][f32 io]
///   [f32 cache_miss_rate][f32 branch_miss_rate]
///   then a module section — the mind's self-reported anatomy:
///   [u8 module_count] then per module:
///   [u8 module_id][u8 status][f32 cpu_share][u64 task_id][u32 error_code]
///
/// The task_id and error_code tail was added in protocol v3; a parser
/// that stops after `cpu_share` still reads the original six-byte
/// record, and both Rust and Python clients tolerate a short tail.
/// The trailing [u64 published_ms] is the freshness stamp — when the
/// interoception read was published — which older parsers ignore.
///
/// 1 + count × 21 + 1 + module_count × 18 + 8 bytes.
/// An empty report serializes as `[0][0][published_ms]`.
fn serialize_subsystem_telemetry(
    subsystems: &[super::interoception::SubsystemTelemetry],
    modules: &[(u8, u8, f32, u64, u32)],
    published_ms: u64,
) -> Vec<u8> {
    let mut resp = Vec::with_capacity(10 + subsystems.len() * 21 + modules.len() * 18);
    resp.push(subsystems.len().min(u8::MAX as usize) as u8);
    for subsystem in subsystems.iter().take(u8::MAX as usize) {
        resp.push(subsystem.subsystem.to_wire());
        resp.extend_from_slice(&subsystem.pid.to_le_bytes());
        resp.extend_from_slice(
            &crate::state::sanitize::finite_or(subsystem.cpu, 0.0).to_le_bytes(),
        );
        resp.extend_from_slice(&crate::state::sanitize::finite_or(subsystem.io, 0.0).to_le_bytes());
        resp.extend_from_slice(
            &crate::state::sanitize::finite_or(subsystem.cache_miss_rate, 0.0).to_le_bytes(),
        );
        resp.extend_from_slice(
            &crate::state::sanitize::finite_or(subsystem.branch_miss_rate, 0.0).to_le_bytes(),
        );
    }
    resp.push(modules.len().min(u8::MAX as usize) as u8);
    for (module_id, status, cpu_share, task_id, error_code) in modules.iter().take(u8::MAX as usize)
    {
        resp.push(*module_id);
        resp.push(*status);
        resp.extend_from_slice(&crate::state::sanitize::finite_or(*cpu_share, 0.0).to_le_bytes());
        resp.extend_from_slice(&task_id.to_le_bytes());
        resp.extend_from_slice(&error_code.to_le_bytes());
    }
    // Freshness stamp: the wall-clock ms the interoception read was
    // published, so a consumer can tell a live repeated reading from
    // a dead reader's last value. Older parsers ignore the tail.
    resp.extend_from_slice(&published_ms.to_le_bytes());
    resp
}

fn serialize_episode_page(episodes: &[Episode]) -> Vec<u8> {
    let mut resp = vec![0u8; 4];
    let mut count = 0u32;
    for ep in episodes {
        let text_bytes = ep.text.as_bytes();
        if 1 + resp.len() + 26 + text_bytes.len() > MAX_MESSAGE_LEN {
            break;
        }
        resp.extend_from_slice(&ep.episode_id.to_le_bytes());
        resp.extend_from_slice(&ep.timestamp.to_le_bytes());
        resp.extend_from_slice(&ep.salience.to_le_bytes());
        resp.push(ep.event_type);
        resp.push(ep.source_module);
        resp.extend_from_slice(&(text_bytes.len() as u32).to_le_bytes());
        resp.extend_from_slice(text_bytes);
        count += 1;
    }
    resp[..4].copy_from_slice(&count.to_le_bytes());
    resp
}

// ─────────────────────────────────────────────────────────────────
//  Message framing
// ─────────────────────────────────────────────────────────────────

/// Read a complete message from a stream.
///
/// Returns (command_id, payload) where payload excludes the command_id.
/// Generic over `Read` so the same framing serves the Unix socket and
/// the TCP backend (`infrastructure::backend`) unchanged.
pub fn read_message<S: Read + ?Sized>(stream: &mut S) -> std::io::Result<(u8, Vec<u8>)> {
    // Read 4-byte length prefix
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf)?;
    let total_len = u32::from_le_bytes(len_buf) as usize;

    if total_len == 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "message length is zero (must include at least the command_id byte)",
        ));
    }

    // Bound the allocation before reading. Without this, a u32 length
    // prefix of up to ~4 GiB would force the daemon to attempt a
    // multi-gigabyte allocation (and a long blocking read) on any
    // malformed or malicious message — a trivial denial of service
    // against the single-threaded IPC server.
    if total_len > MAX_MESSAGE_LEN {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("message length {total_len} exceeds maximum {MAX_MESSAGE_LEN}"),
        ));
    }

    // Read the payload (includes command_id as first byte)
    let mut payload = vec![0u8; total_len];
    stream.read_exact(&mut payload)?;

    // Split the command byte from the payload without an extra
    // allocation+copy. `payload.split_first` borrows; we need owned
    // data, so drain the first element instead. This reuses the
    // original Vec's allocation for the data — one alloc, not two.
    let cmd_id = payload.remove(0);
    Ok((cmd_id, payload))
}

/// Write a message to a stream.
///
/// Enforces the same `MAX_MESSAGE_LEN` bound as `read_message`: a
/// response that exceeds 1 MiB would be sent successfully by the daemon
/// but rejected by the client's `read_message`, causing a silent
/// protocol desync. The guard also prevents the `as u32` cast from
/// truncating on 64-bit targets if `payload.len()` exceeds `u32::MAX`.
pub fn write_message<S: Write + ?Sized>(
    stream: &mut S,
    cmd_id: u8,
    payload: &[u8],
) -> std::io::Result<()> {
    let total_len = 1 + payload.len();
    if total_len > MAX_MESSAGE_LEN {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("response length {total_len} exceeds maximum {MAX_MESSAGE_LEN}"),
        ));
    }
    let total_len = total_len as u32;
    stream.write_all(&total_len.to_le_bytes())?;
    stream.write_all(&[cmd_id])?;
    stream.write_all(payload)?;
    stream.flush()
}

/// A byte stream the IPC protocol can be served over.
///
/// The framing is transport-agnostic; the only thing a connection
/// handler needs beyond `Read`/`Write` is a read timeout so an idle
/// client cannot pin a handler thread past shutdown. Both the Unix
/// socket and the TCP backend implement this — one protocol, two
/// doors into the same mind.
pub trait IpcConn: Read + Write {
    /// Bound a blocking read so the serve loop can observe the
    /// shutdown flag while a client sits idle.
    fn set_read_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()>;
}

impl IpcConn for UnixStream {
    fn set_read_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()> {
        UnixStream::set_read_timeout(self, timeout)
    }
}

impl IpcConn for TcpStream {
    fn set_read_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()> {
        TcpStream::set_read_timeout(self, timeout)
    }
}

impl IpcConn for crate::infrastructure::backend::TokenStream {
    fn set_read_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()> {
        crate::infrastructure::backend::TokenStream::set_read_timeout(self, timeout)
    }
}

// ─────────────────────────────────────────────────────────────────
//  LTM access abstraction
// ─────────────────────────────────────────────────────────────────

/// A trait for obtaining mutable access to an `LtmStore`.
///
/// This abstraction lets the `IpcServer` work with both:
/// - **Shared ownership** (daemon): `Arc<Shared<LtmStore>>` implements
///   this trait, locking the mutex and returning a `MutexGuard`.
///
/// Without this, the daemon binary had to reimplement the entire IPC
/// accept loop and connection handler — a 100-line duplication that
/// could drift from the library version.
pub trait LtmAccess {
    /// The borrow type returned by [`access`](Self::access), which
    /// yields mutable access to the underlying [`LtmStore`].
    type Guard<'a>: std::ops::DerefMut<Target = LtmStore>
    where
        Self: 'a;

    /// Acquire mutable access to the underlying [`LtmStore`].
    fn access(&mut self) -> Self::Guard<'_>;
}

impl LtmAccess for std::sync::Arc<crate::shared::Shared<LtmStore>> {
    type Guard<'a>
        = crate::shared::Hold<'a, LtmStore>
    where
        Self: 'a;

    fn access(&mut self) -> Self::Guard<'_> {
        self.lock()
    }
}

impl LtmAccess for LtmStore {
    type Guard<'a>
        = &'a mut LtmStore
    where
        Self: 'a;

    fn access(&mut self) -> Self::Guard<'_> {
        self
    }
}

// ─────────────────────────────────────────────────────────────────
//  IPC server
// ─────────────────────────────────────────────────────────────────

/// The IPC server. Runs in a separate thread, accepting connections
/// and handling requests.
pub struct IpcServer {
    socket_path: PathBuf,
    shutdown_flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Whether this server instance successfully bound the socket.
    /// Drop may unlink only a socket owned by this instance; in
    /// particular, a startup attempt that discovers a live listener
    /// must never remove that listener's endpoint when it returns.
    owns_socket: std::sync::atomic::AtomicBool,
    /// Inode of the socket file this instance bound (0 before bind).
    /// Unlink must verify the path still refers to *our* file: a
    /// successor that removes our stale socket and binds its own
    /// creates a different inode at the same pathname, and deleting
    /// it would orphan the new owner's live listener.
    bound_inode: std::sync::atomic::AtomicU64,
}

impl IpcServer {
    /// Create a new IPC server at the given socket path.
    pub fn new(socket_path: impl AsRef<Path>) -> Self {
        Self {
            socket_path: socket_path.as_ref().to_path_buf(),
            shutdown_flag: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            owns_socket: std::sync::atomic::AtomicBool::new(false),
            bound_inode: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Unlink the socket path only if it is still the file this
    /// instance bound. `owns_socket` is cleared in every case so a
    /// second call (accept-loop teardown, then Drop) is a no-op.
    fn unlink_socket_if_owned(&self) {
        use std::os::unix::fs::MetadataExt;
        if !self
            .owns_socket
            .swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            return;
        }
        let ours = self.bound_inode.load(std::sync::atomic::Ordering::Acquire);
        let still_ours = std::fs::metadata(&self.socket_path)
            .map(|m| m.ino() == ours && ours != 0)
            .unwrap_or(false);
        if still_ours {
            let _ = std::fs::remove_file(&self.socket_path);
        }
    }

    /// Get a clone of the shutdown flag (for testing).
    pub fn shutdown_flag(&self) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
        self.shutdown_flag.clone()
    }

    /// Start the server (static method, owns the server).
    /// This blocks the calling thread — run it in a dedicated thread.
    ///
    /// The `ltm` parameter is generic over `LtmAccess`, so callers
    /// pass an `Arc<Shared<LtmStore>>` (daemon and tests) without
    /// reimplementing the server loop.
    ///
    /// `mmap` and `stm` are wrapped in `Arc` because they cannot be
    /// cloned (they own raw mmap pointers and file descriptors). The
    /// daemon shares them between the reactive handler and IPC thread via
    /// `Arc`; tests wrap their owned values in `Arc` as well.
    ///
    /// Each accepted connection is served on its own thread, so a
    /// single slow request (e.g., a large LTM scan) cannot block other
    /// clients from connecting.
    pub fn run_with_owned<L, F>(
        server: &IpcServer,
        mmap: std::sync::Arc<MmapState>,
        stm: std::sync::Arc<RingBuffer>,
        ltm: L,
        handler: F,
    ) where
        L: LtmAccess + Clone + Send + 'static,
        F: Fn(&MmapState, &RingBuffer, &mut L, u8, &[u8]) -> Vec<u8> + Clone + Send + 'static,
    {
        // Never unlink a live socket. An unconditional remove here would
        // allow a second daemon (or an unrelated local process listening
        // on this path) to disconnect the existing IPC server before the
        // bind attempt. Treat a connectable path as an active endpoint;
        // only remove it when it is demonstrably stale.
        if server.socket_path.exists() {
            match UnixStream::connect(&server.socket_path) {
                Ok(_) => {
                    eprintln!(
                        "[ipc] socket already has a live listener: {}",
                        server.socket_path.display()
                    );
                    server
                        .shutdown_flag
                        .store(true, std::sync::atomic::Ordering::Release);
                    return;
                }
                Err(_) => {
                    if let Err(e) = std::fs::remove_file(&server.socket_path) {
                        eprintln!(
                            "[ipc] failed to remove stale socket {}: {e}",
                            server.socket_path.display()
                        );
                        server
                            .shutdown_flag
                            .store(true, std::sync::atomic::Ordering::Release);
                        return;
                    }
                }
            }
        }

        // Bind under a restrictive umask so the socket file is created
        // owner-only (srwx------). The IPC protocol has no
        // authentication and no peer-credential check — filesystem
        // permissions are the entire access control. Without this the
        // socket inherits the process umask (typically world-accessible),
        // giving any local user a control channel into the daemon:
        // SHUTDOWN, NEURO_IMPULSE, STORE_EPISODE, GET_STATE, and every
        // other command would be reachable by any process on the host.
        //
        // SAFETY: umask is process-global; we restore it immediately
        // after bind. The window is a few microseconds and the direction
        // is only toward *more* restrictive permissions for any
        // concurrently-created file, never less.
        let old_umask = unsafe { libc::umask(0o077) };
        let bind_result = UnixListener::bind(&server.socket_path);
        unsafe { libc::umask(old_umask) };

        let listener = match bind_result {
            Ok(l) => {
                // From this point on, this instance owns the pathname and
                // is responsible for removing it during Drop. Record the
                // bound inode so a later unlink can tell our file apart
                // from a successor's socket re-bound at the same path.
                if let Ok(m) = std::fs::metadata(&server.socket_path) {
                    use std::os::unix::fs::MetadataExt;
                    server
                        .bound_inode
                        .store(m.ino(), std::sync::atomic::Ordering::Release);
                }
                server
                    .owns_socket
                    .store(true, std::sync::atomic::Ordering::Release);
                l
            }
            Err(e) => {
                // IPC is a required control plane for the cognitive mind.
                // A daemon that stays alive without its socket cannot be
                // driven, observed, or shut down through its supported
                // interface. Signal the daemon's shared shutdown flag so
                // the main loop exits instead of leaving a headless process
                // running until the CLI's startup timeout expires.
                eprintln!("[ipc] failed to bind socket: {e}");
                server
                    .shutdown_flag
                    .store(true, std::sync::atomic::Ordering::Release);
                return;
            }
        };

        // Set non-blocking before advertising readiness. A failure here
        // would otherwise leave a bound listener that can block forever in
        // accept(), preventing the shutdown flag from being observed.
        if let Err(e) = listener.set_nonblocking(true) {
            eprintln!("[ipc] failed to configure nonblocking listener: {e}");
            server
                .shutdown_flag
                .store(true, std::sync::atomic::Ordering::Release);
            return;
        }

        // The bind and listener configuration both succeeded: this instance
        // now owns the endpoint and can safely advertise IPC readiness.
        server
            .owns_socket
            .store(true, std::sync::atomic::Ordering::Release);

        // Bring the memory pointers in core state in line with the
        // authoritative stores once at startup. Per-command readers can
        // then report the snapshot without taking the LTM write mutex —
        // a frequent GET_STATE_SNAPSHOT must not queue behind a slow
        // episode scan and head-of-line-block the whole mind.
        sync_stm_pointers(&mmap, &stm);
        let mut startup_ltm = ltm.clone();
        sync_ltm_episode_count(&mmap, startup_ltm.access().count() as u64);

        eprintln!("[ipc] listening on {}", server.socket_path.display());
        Self::accept_loop(
            &server.shutdown_flag,
            || listener.accept().map(|(s, _)| Some(s)),
            &mmap,
            &stm,
            &ltm,
            &handler,
        );

        // Ownership of the pathname ends here, not at Drop. If a
        // successor daemon binds this path while this process is still
        // tearing down, Drop must not unlink the new owner's socket —
        // that leaves a listener serving an orphaned fd with no file
        // for clients to reach, and the next spawn stacks a third
        // daemon on the same state files.
        server.unlink_socket_if_owned();
    }

    /// Start the server (instance method, convenience).
    pub fn run<L, F>(
        &self,
        mmap: std::sync::Arc<MmapState>,
        stm: std::sync::Arc<RingBuffer>,
        ltm: L,
        handler: F,
    ) where
        L: LtmAccess + Clone + Send + 'static,
        F: Fn(&MmapState, &RingBuffer, &mut L, u8, &[u8]) -> Vec<u8> + Clone + Send + 'static,
    {
        Self::run_with_owned(self, mmap, stm, ltm, handler);
    }

    /// The accept loop every IPC transport shares — Unix socket and
    /// TCP backend alike. `accept` yields `Some(stream)` per admitted
    /// connection and `None` for a peer the transport refused (the
    /// TCP backend drops non-owner uids this way); `WouldBlock` and
    /// `Interrupted` are retried, anything else is fatal to the loop.
    ///
    /// Each admitted connection is served on its own thread, and the
    /// loop does not return until every client thread has finished —
    /// a handler may still be mutating mmap/STM/LTM, and the caller
    /// syncs those stores only after this returns.
    fn accept_loop<S, L, F>(
        shutdown_flag: &Arc<AtomicBool>,
        accept: impl Fn() -> std::io::Result<Option<S>>,
        mmap: &Arc<MmapState>,
        stm: &Arc<RingBuffer>,
        ltm: &L,
        handler: &F,
    ) where
        S: IpcConn + Send + 'static,
        L: LtmAccess + Clone + Send + 'static,
        F: Fn(&MmapState, &RingBuffer, &mut L, u8, &[u8]) -> Vec<u8> + Clone + Send + 'static,
    {
        let mut client_threads: Vec<std::thread::JoinHandle<()>> = Vec::new();

        while !shutdown_flag.load(Ordering::Relaxed) {
            let mut i = 0;
            while i < client_threads.len() {
                if client_threads[i].is_finished() {
                    if let Err(e) = client_threads.swap_remove(i).join() {
                        eprintln!("[ipc] client thread panicked: {e:?}");
                    }
                } else {
                    i += 1;
                }
            }
            let stream = match accept() {
                Ok(Some(s)) => s,
                Ok(None) => continue,
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10));
                    continue;
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {
                    continue;
                }
                Err(e) => {
                    // Non-retryable listener errors (for example EBADF or
                    // a closed listener) must terminate the IPC loop. A
                    // permanent error here would otherwise spin forever at
                    // 10 Hz and leave the daemon's control plane wedged.
                    eprintln!("[ipc] fatal accept error: {e}");
                    shutdown_flag.store(true, Ordering::Release);
                    break;
                }
            };

            let shutdown_flag = shutdown_flag.clone();
            let mmap = mmap.clone();
            let stm = stm.clone();
            let ltm = ltm.clone();
            let handler = handler.clone();
            client_threads.push(std::thread::spawn(move || {
                Self::serve_connection(shutdown_flag, stream, &mmap, &stm, ltm, &handler);
            }));
        }

        for client in client_threads {
            if let Err(e) = client.join() {
                eprintln!("[ipc] client thread panicked during shutdown: {e:?}");
            }
        }
    }

    /// Serve a single connection to completion.
    ///
    /// The first message must be a HANDSHAKE. If the client's version
    /// doesn't match, the daemon responds with the daemon version and
    /// closes the connection. This prevents silent miscommunication
    /// when the protocol changes.
    fn serve_connection<S, L, F>(
        shutdown_flag: Arc<AtomicBool>,
        mut stream: S,
        mmap: &Arc<MmapState>,
        stm: &Arc<RingBuffer>,
        mut ltm: L,
        handler: &F,
    ) where
        S: IpcConn,
        L: LtmAccess,
        F: Fn(&MmapState, &RingBuffer, &mut L, u8, &[u8]) -> Vec<u8>,
    {
        if stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .is_err()
        {
            return;
        }
        // ── Handshake ───────────────────────────────────────────
        let (cmd, payload) = match read_message(&mut stream) {
            Ok(msg) => msg,
            Err(_) => return,
        };

        let client_version = if cmd == cmd::HANDSHAKE && !payload.is_empty() {
            payload[0]
        } else {
            // Legacy client (no handshake). Assume version 1.
            // Process the message as a normal request below.
            1
        };

        if cmd == cmd::HANDSHAKE {
            if client_version != PROTOCOL_VERSION {
                // Version mismatch — reply with the documented error
                // code followed by our version, then close. A client
                // that speaks a matching version always sees a bare
                // version byte (below); only a mismatched client sees
                // the high-bit error byte, so this is unambiguous.
                let resp = [error::VERSION_MISMATCH, PROTOCOL_VERSION];
                let _ = write_message(&mut stream, cmd::HANDSHAKE, &resp);
                return;
            }
            let resp = [PROTOCOL_VERSION];
            let _ = write_message(&mut stream, cmd::HANDSHAKE, &resp);
        } else {
            // Legacy client: process the first message as a normal
            // request (backwards compatible with pre-handshake clients).
            // The LTM guard is scoped to the handler call — holding it
            // across write_message would serialize LTM access against
            // this client's socket latency.
            //
            // SHUTDOWN is handled here, not delegated to the handler:
            // default_handler acks it with `[1]`, but only the server
            // can set the shutdown flag — delegating would ack a
            // shutdown that never happens.
            if cmd == cmd::SHUTDOWN {
                let _ = write_message(&mut stream, cmd::SHUTDOWN, &[1]);
                shutdown_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            let t0 = std::time::Instant::now();
            let response = handler(mmap, stm, &mut ltm, cmd, &payload);
            let elapsed = t0.elapsed();
            if elapsed > std::time::Duration::from_millis(500) {
                eprintln!("[ipc] cmd {cmd} took {elapsed:?} — head-of-line stall");
            }
            let _ = write_message(&mut stream, cmd, &response);
        }

        // ── Main loop ───────────────────────────────────────────
        // Set a read timeout so the loop can periodically check the
        // shutdown flag even when a client is idle (connected but not
        // sending). Without this, a blocking read_exact would prevent
        // the daemon from shutting down until the client disconnects.
        let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(500)));
        loop {
            if shutdown_flag.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }

            let (cmd, payload) = match read_message(&mut stream) {
                Ok(msg) => msg,
                Err(ref e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::TimedOut =>
                {
                    // Read timed out — check shutdown flag and retry.
                    continue;
                }
                Err(_) => break, // Connection closed or error
            };

            if cmd == cmd::SHUTDOWN {
                let _ = write_message(&mut stream, cmd::SHUTDOWN, &[1]);
                shutdown_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                break;
            }

            // LTM access is per-arm inside the handler: most commands
            // never touch the store, so they must not queue behind a
            // slow LTM request holding the mutex (head-of-line stall).
            let t0 = std::time::Instant::now();
            let response = handler(mmap, stm, &mut ltm, cmd, &payload);
            let elapsed = t0.elapsed();
            if elapsed > std::time::Duration::from_millis(500) {
                // Every request on this connection queues behind
                // the handler — a slow one is a head-of-line stall
                // for the whole mind, so name it.
                eprintln!("[ipc] cmd {cmd} took {elapsed:?} — head-of-line stall");
            }

            if write_message(&mut stream, cmd, &response).is_err() {
                break;
            }
        }
    }

    /// Signal the server to shut down.
    pub fn shutdown(&self) {
        self.shutdown_flag
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Drop for IpcServer {
    fn drop(&mut self) {
        // Only unlink a socket that this instance actually bound. A
        // startup attempt may have returned because another listener was
        // already live at this path; removing it here would undo the
        // live-socket protection above.
        self.unlink_socket_if_owned();
    }
}

// ─────────────────────────────────────────────────────────────────
//  TCP backend
// ─────────────────────────────────────────────────────────────────

/// The daemon's TCP listener — the same IPC protocol over IP, for
/// the consumers a filesystem path cannot reach.
///
/// This is a second door into the same handler, not a second
/// protocol: `accept_loop` and `serve_connection` are shared with the
/// Unix server verbatim. What differs is admission — where the Unix
/// socket leans on `srwx------`, every accepted TCP stream is wrapped
/// in a [`TokenStream`](crate::infrastructure::backend::TokenStream)
/// that must read the capability token before the protocol handshake
/// is ever reached.
///
/// A bind failure is degraded, not fatal: the Unix socket remains
/// the required control plane, so the TCP thread logs and exits
/// while the daemon keeps serving.
pub struct TcpIpcServer {
    addr: SocketAddr,
    token: Arc<str>,
    shutdown_flag: Arc<AtomicBool>,
}

impl TcpIpcServer {
    /// Create a TCP backend server bound to `addr`, gated by `token`
    /// — the capability minted by `infrastructure::backend::ensure_token`.
    pub fn new(addr: SocketAddr, token: Arc<str>) -> Self {
        Self {
            addr,
            token,
            shutdown_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Get a clone of the shutdown flag.
    pub fn shutdown_flag(&self) -> Arc<AtomicBool> {
        self.shutdown_flag.clone()
    }

    /// Signal the server to shut down.
    pub fn shutdown(&self) {
        self.shutdown_flag.store(true, Ordering::Relaxed);
    }

    /// Start the server (static method, owns the server).
    /// This blocks the calling thread — run it in a dedicated thread.
    pub fn run_with_owned<L, F>(
        server: &TcpIpcServer,
        mmap: Arc<MmapState>,
        stm: Arc<RingBuffer>,
        ltm: L,
        handler: F,
    ) where
        L: LtmAccess + Clone + Send + 'static,
        F: Fn(&MmapState, &RingBuffer, &mut L, u8, &[u8]) -> Vec<u8> + Clone + Send + 'static,
    {
        let listener = match crate::infrastructure::backend::bind(server.addr) {
            Ok(l) => l,
            Err(e) => {
                // TCP is additive: the Unix socket is the required
                // control plane, so a taken port degrades the backend
                // instead of taking the daemon down with it.
                eprintln!("[ipc] TCP backend unavailable at {}: {e}", server.addr);
                server.shutdown_flag.store(true, Ordering::Release);
                return;
            }
        };
        let bound = listener.local_addr().unwrap_or(server.addr);
        eprintln!("[ipc] TCP backend listening on {bound}");

        // Startup pointer sync is the Unix server's job — it owns the
        // canonical bring-up and runs first. This listener only admits
        // work onto the same stores.
        IpcServer::accept_loop(
            &server.shutdown_flag,
            || match listener.accept() {
                Ok((stream, _)) => Ok(Some(crate::infrastructure::backend::TokenStream::new(
                    stream,
                    server.token.clone(),
                ))),
                Err(e) => Err(e),
            },
            &mmap,
            &stm,
            &ltm,
            &handler,
        );
    }

    /// Start the server (instance method, convenience).
    pub fn run<L, F>(&self, mmap: Arc<MmapState>, stm: Arc<RingBuffer>, ltm: L, handler: F)
    where
        L: LtmAccess + Clone + Send + 'static,
        F: Fn(&MmapState, &RingBuffer, &mut L, u8, &[u8]) -> Vec<u8> + Clone + Send + 'static,
    {
        Self::run_with_owned(self, mmap, stm, ltm, handler);
    }
}

// ─────────────────────────────────────────────────────────────────
//  IPC client (for testing and for Python via FFI later)
// ─────────────────────────────────────────────────────────────────

/// A simple IPC client for connecting to the daemon.
pub struct IpcClient {
    stream: ClientStream,
}

/// The client's connection endpoint — the Unix socket or the TCP
/// backend. Same protocol either way; the enum exists only so one
/// client type serves both doors.
enum ClientStream {
    Unix(UnixStream),
    Tcp(TcpStream),
}

impl Read for ClientStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Unix(s) => s.read(buf),
            Self::Tcp(s) => s.read(buf),
        }
    }
}

impl Write for ClientStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Unix(s) => s.write(buf),
            Self::Tcp(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Unix(s) => s.flush(),
            Self::Tcp(s) => s.flush(),
        }
    }
}

impl IpcClient {
    /// Connect to the daemon at the given socket path.
    ///
    /// Performs a protocol version handshake. If the daemon's version
    /// doesn't match `PROTOCOL_VERSION`, returns an error.
    pub fn connect(socket_path: impl AsRef<Path>) -> std::io::Result<Self> {
        Self::open(ClientStream::Unix(UnixStream::connect(socket_path)?))
    }

    /// Connect to the daemon's TCP backend at `addr` — the same
    /// protocol and handshake as [`connect`](Self::connect), reached
    /// over IP instead of the filesystem.
    ///
    /// `token` is the capability minted by
    /// `infrastructure::backend::ensure_token` and read by clients
    /// via `read_token`: it is sent as the first line on the wire,
    /// before the handshake. `None` connects unauthenticated — the
    /// daemon will close the stream without serving a byte.
    pub fn connect_tcp(addr: SocketAddr, token: Option<&str>) -> std::io::Result<Self> {
        let mut stream = TcpStream::connect(addr)?;
        if let Some(token) = token {
            stream.write_all(&crate::infrastructure::backend::token_line(token))?;
        }
        Self::open(ClientStream::Tcp(stream))
    }

    /// Run the protocol handshake over an already-connected stream.
    fn open(mut stream: ClientStream) -> std::io::Result<Self> {
        // Handshake: send our version, expect the daemon's version back.
        write_message(&mut stream, cmd::HANDSHAKE, &[PROTOCOL_VERSION])?;
        let (resp_cmd, resp_data) = read_message(&mut stream)?;
        if resp_cmd != cmd::HANDSHAKE || resp_data.is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "handshake failed: no response",
            ));
        }
        let daemon_version = resp_data[0];
        if daemon_version >= 0x80 {
            // The daemon signalled a version mismatch: the first byte
            // is `error::VERSION_MISMATCH` and the second (if present)
            // is its actual version.
            let actual = resp_data.get(1).copied();
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                match actual {
                    Some(v) => format!(
                        "protocol version mismatch: client={}, daemon={}",
                        PROTOCOL_VERSION, v
                    ),
                    None => format!(
                        "protocol version mismatch: client={}, daemon version unknown",
                        PROTOCOL_VERSION
                    ),
                },
            ));
        }
        if daemon_version != PROTOCOL_VERSION {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "protocol version mismatch: client={}, daemon={}",
                    PROTOCOL_VERSION, daemon_version
                ),
            ));
        }

        Ok(Self { stream })
    }

    /// Send a request and receive the response.
    pub fn request(&mut self, cmd_id: u8, payload: &[u8]) -> std::io::Result<Vec<u8>> {
        write_message(&mut self.stream, cmd_id, payload)?;
        let (resp_cmd, resp_data) = read_message(&mut self.stream)?;
        // Verify the response command matches the request. If the
        // server ever sends an unsolicited notification, the client
        // would otherwise misinterpret it as a response.
        if resp_cmd != cmd_id {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("response command {resp_cmd} does not match request command {cmd_id}"),
            ));
        }
        Ok(resp_data)
    }

    /// Ping the daemon.
    pub fn ping(&mut self) -> std::io::Result<bool> {
        let resp = self.request(cmd::PING, &[])?;
        Ok(!resp.is_empty() && resp[0] == 1)
    }

    /// Get the full core state (3648 bytes, schema v6).
    pub fn get_state(&mut self) -> std::io::Result<GenesisCoreState> {
        let resp = self.request(cmd::GET_STATE, &[])?;
        if resp.len() < core::mem::size_of::<GenesisCoreState>() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "state response too short",
            ));
        }
        // Copy the bytes into a GenesisCoreState
        let mut state = GenesisCoreState::new(0, 0);
        // SAFETY: `resp.len()` was checked to be ≥
        // `size_of::<GenesisCoreState>()` bytes, so `resp.as_ptr()` is
        // valid for a read of that size. `state` is a freshly-constructed
        // stack value, valid for a write of its own size. The two regions
        // cannot overlap (one is heap, the other stack). `GenesisCoreState`
        // is `#[repr(C)]` with no padding gaps, so the byte copy produces
        // a valid bit-pattern.
        unsafe {
            std::ptr::copy_nonoverlapping(
                resp.as_ptr(),
                &mut state as *mut GenesisCoreState as *mut u8,
                core::mem::size_of::<GenesisCoreState>(),
            );
        }
        Ok(state)
    }

    /// Get the core-state snapshot — the mind's wire contract
    /// (`CoreStateSnapshot`, versioned, self-describing). Unlike
    /// [`get_state`](Self::get_state) this is a purpose-built DTO, so
    /// the caller never mirrors the brain's byte layout; the header
    /// is verified before any field is trusted.
    pub fn get_state_snapshot(&mut self) -> std::io::Result<CoreStateSnapshot> {
        let resp = self.request(cmd::GET_STATE_SNAPSHOT, &[])?;
        if resp.len() < core::mem::size_of::<CoreStateSnapshot>() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "state snapshot response too short",
            ));
        }
        let mut snapshot = CoreStateSnapshot::default();
        // SAFETY: `resp.len()` was checked >= size_of::<CoreStateSnapshot>().
        // `snapshot` is a stack value; non-overlapping heap->stack copy.
        // CoreStateSnapshot is #[repr(C)] — the byte copy produces a
        // valid bit-pattern for every field type it carries.
        unsafe {
            std::ptr::copy_nonoverlapping(
                resp.as_ptr(),
                &mut snapshot as *mut CoreStateSnapshot as *mut u8,
                core::mem::size_of::<CoreStateSnapshot>(),
            );
        }
        snapshot
            .verify()
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        Ok(snapshot)
    }

    /// Get the neurochemical summary.
    pub fn get_ion_summary(&mut self) -> std::io::Result<IonSummary> {
        let resp = self.request(cmd::GET_ION_SUMMARY, &[])?;
        if resp.len() < core::mem::size_of::<IonSummary>() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "ion summary response too short",
            ));
        }
        let mut summary = IonSummary::default();
        // SAFETY: `resp.len()` was checked >= size_of::<IonSummary>().
        // `summary` is a stack value. Non-overlapping heap->stack copy.
        // IonSummary is #[repr(C)] with no padding.
        unsafe {
            std::ptr::copy_nonoverlapping(
                resp.as_ptr(),
                &mut summary as *mut IonSummary as *mut u8,
                core::mem::size_of::<IonSummary>(),
            );
        }
        Ok(summary)
    }

    /// Get the LC–VLPO switch's fold margins (40 bytes).
    pub fn get_fold_margins(&mut self) -> std::io::Result<FoldMargins> {
        let resp = self.request(cmd::GET_FOLD_MARGINS, &[])?;
        if resp.len() < core::mem::size_of::<FoldMargins>() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "fold margins response too short",
            ));
        }
        let mut margins = FoldMargins::default();
        // SAFETY: `resp.len()` was checked >= size_of::<FoldMargins>().
        // `margins` is a stack value. Non-overlapping heap->stack copy.
        // FoldMargins is #[repr(C)] with explicit padding.
        unsafe {
            std::ptr::copy_nonoverlapping(
                resp.as_ptr(),
                &mut margins as *mut FoldMargins as *mut u8,
                core::mem::size_of::<FoldMargins>(),
            );
        }
        Ok(margins)
    }

    /// Get neuro summary.
    pub fn get_neuro_summary(&mut self) -> std::io::Result<NeuroSummary> {
        let resp = self.request(cmd::GET_NEURO_SUMMARY, &[])?;
        // v1 packets are the 32-byte prefix (no dopamine tail); v2
        // adds 8 bytes. Accept either — a short tail zero-fills.
        const PREFIX_LEN: usize = 32;
        if resp.len() < PREFIX_LEN {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "neuro summary response too short",
            ));
        }
        let copy_len = resp.len().min(core::mem::size_of::<NeuroSummary>());
        let mut summary = NeuroSummary::default();
        // SAFETY: `resp` holds at least `copy_len` bytes.
        // `summary` is a stack value. Non-overlapping heap→stack copy.
        // NeuroSummary is #[repr(C)] with no padding.
        unsafe {
            std::ptr::copy_nonoverlapping(
                resp.as_ptr(),
                &mut summary as *mut NeuroSummary as *mut u8,
                copy_len,
            );
        }
        Ok(summary)
    }

    /// Get the plasticity profile — metaplastic state summary.
    pub fn get_plasticity_profile(&mut self) -> std::io::Result<PlasticityProfile> {
        let resp = self.request(cmd::GET_PLASTICITY_PROFILE, &[])?;
        if resp.len() < core::mem::size_of::<PlasticityProfile>() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "plasticity profile response too short",
            ));
        }
        let mut profile = PlasticityProfile::default();
        // SAFETY: `resp.len()` was checked ≥ size_of::<PlasticityProfile>().
        // `profile` is a stack value. Non-overlapping heap→stack copy.
        // PlasticityProfile is #[repr(C)] with no padding.
        unsafe {
            std::ptr::copy_nonoverlapping(
                resp.as_ptr(),
                &mut profile as *mut PlasticityProfile as *mut u8,
                core::mem::size_of::<PlasticityProfile>(),
            );
        }
        Ok(profile)
    }

    /// Get the interoceptive body state — what Genesis feels about
    /// its machine (CPU temp, memory pressure, load, battery, etc.).
    pub fn get_body_state(&mut self) -> std::io::Result<BodyStateSummary> {
        let resp = self.request(cmd::GET_BODY_STATE, &[])?;
        // Minimum: 7×f32 (28) + 1 + 4 + 1 + 5×f32 (20) + 4 = 58 bytes
        // (empty description). The fixed header is 7 f32 (cpu_temp_c,
        // temperature, arousal_freq, cognitive_load, io_activity,
        // stress_load, energy_reserve) + on_ac_power (1) + num_cores
        // (4) + distressed (1) + autonomic_rate (4) +
        // thermoregulatory_effort (4) + metabolic_rate (4) +
        // core_voltage (4) + supply_voltage (4) + desc_len (4). A
        // shorter response would fail the take_f32 / u32 reads below.
        if resp.len() < 58 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "body state response too short",
            ));
        }
        let mut off = 0;
        // Bounds-checked readers: return InvalidData instead of panicking
        // if a truncated/malformed response is missing bytes. The daemon
        // always sends a full response, but a single corrupted packet
        // must not crash the client.
        let take_f32 = |slice: &[u8], offset: &mut usize| -> std::io::Result<f32> {
            let bytes: [u8; 4] = slice
                .get(*offset..*offset + 4)
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "body state response truncated at f32 field",
                    )
                })?
                .try_into()
                .map_err(|_| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "body state f32 slice not 4 bytes",
                    )
                })?;
            *offset += 4;
            Ok(f32::from_le_bytes(bytes))
        };
        let take_u32 = |slice: &[u8], offset: &mut usize| -> std::io::Result<u32> {
            let bytes: [u8; 4] = slice
                .get(*offset..*offset + 4)
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "body state response truncated at u32 field",
                    )
                })?
                .try_into()
                .map_err(|_| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "body state u32 slice not 4 bytes",
                    )
                })?;
            *offset += 4;
            Ok(u32::from_le_bytes(bytes))
        };
        let cpu_temp_c = take_f32(&resp, &mut off)?;
        let temperature = take_f32(&resp, &mut off)?;
        let arousal_freq = take_f32(&resp, &mut off)?;
        let cognitive_load = take_f32(&resp, &mut off)?;
        let io_activity = take_f32(&resp, &mut off)?;
        let stress_load = take_f32(&resp, &mut off)?;
        let energy_reserve = take_f32(&resp, &mut off)?;
        let on_ac_power = resp.get(off).map(|&b| b != 0).unwrap_or(false);
        off += 1;
        let num_cores = take_u32(&resp, &mut off)?;
        let distressed = resp.get(off).map(|&b| b != 0).unwrap_or(false);
        off += 1;
        // Machine-native body fields — autonomic monitoring,
        // thermoregulatory effort, and metabolic rate.
        let autonomic_rate = take_f32(&resp, &mut off)?;
        let thermoregulatory_effort = take_f32(&resp, &mut off)?;
        let metabolic_rate = take_f32(&resp, &mut off)?;
        // Voltage fields — core voltage (Vcore) and supply voltage
        // (battery rail). These precede desc_len on the wire; skipping
        // them misaligns the description parse.
        let core_voltage = take_f32(&resp, &mut off)?;
        let supply_voltage = take_f32(&resp, &mut off)?;
        // Layout detection: wire v3 packets carry the pulse/
        // involuntary/senescence layer (9 f32 + 2 u8) with desc_len
        // at offset 112; v2 packets carry five extra f32 fields
        // (silicon switching + miss ratios) with desc_len at offset
        // 74; legacy v1 packets put desc_len at 54. A u32 is a
        // candidate desc_len only when it equals the trailer length
        // EXACTLY — `<=` is not enough: on newer packets those bytes
        // are an f32 field, and a zero-valued f32 (0x00000000)
        // satisfies `<=` for any length. That is not hypothetical:
        // machines without powercap report core_activity = 0.0,
        // whose bits are u32 0, which used to misdetect every v2/v3
        // packet on such hardware as v1 and silently zero all later
        // fields. Exact equality still admits a zero-length trailer
        // (desc_len = 0 on a real vN packet) but rejects an f32
        // field unless it encodes the precise trailer length — only
        // 0.0/denormal bits could collide, and those require an
        // impossibly short packet to match.
        let at54 = u32::from_le_bytes(
            resp.get(54..58)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "body state response truncated at layout probe",
                    )
                })?,
        ) as usize;
        let v1 = at54 == resp.len() - 58;
        // v5 detection first: the thermal forecast layer appends
        // [u8 valid][7×f32] after the v4 tail, putting desc_len at
        // offset 149. Same exact-equality reasoning as the older
        // probes — checked newest-first so a v5 packet's real
        // desc_len is never mistaken for an f32 field.
        let v5 = !v1 && resp.len() >= 153 && {
            let at149 = u32::from_le_bytes(
                resp.get(149..153)
                    .and_then(|s| s.try_into().ok())
                    .ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "body state response truncated at v5 probe",
                        )
                    })?,
            ) as usize;
            at149 == resp.len() - 153
        };
        // v4 detection: v4 appends rest + temp_trend (2 f32)
        // after suspend_caps, putting desc_len at offset 120. The
        // probe must run before v3's — on a v4 packet offset 112
        // holds the `rest` f32, which fails the equality check
        // anyway, but checking newest-first keeps the probe order
        // unambiguous. Same exact-equality reasoning as v1.
        let v4 = !v1 && !v5 && resp.len() >= 124 && {
            let at120 = u32::from_le_bytes(
                resp.get(120..124)
                    .and_then(|s| s.try_into().ok())
                    .ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "body state response truncated at v4 probe",
                        )
                    })?,
            ) as usize;
            at120 == resp.len() - 124
        };
        // v3 detection: desc_len at 112 must equal the trailer
        // length exactly — same reasoning as the v1 probe.
        let v3 = !v1 && !v4 && resp.len() >= 116 && {
            let at112 = u32::from_le_bytes(
                resp.get(112..116)
                    .and_then(|s| s.try_into().ok())
                    .ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "body state response truncated at v3 probe",
                        )
                    })?,
            ) as usize;
            at112 == resp.len() - 116
        };
        let (core_activity, uncore_activity, dram_activity, cache_miss_rate, branch_miss_rate) =
            if !v1 && resp.len() >= 78 {
                (
                    take_f32(&resp, &mut off)?,
                    take_f32(&resp, &mut off)?,
                    take_f32(&resp, &mut off)?,
                    take_f32(&resp, &mut off)?,
                    take_f32(&resp, &mut off)?,
                )
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0)
            };
        let (
            pulse_hz,
            pulse,
            throttle_state,
            top_freq_share,
            psi_cpu,
            psi_io,
            psi_mem,
            battery_cycles,
            entropy_level,
            clocksource,
            suspend_caps,
        ) = if v3 || v4 || v5 {
            (
                take_f32(&resp, &mut off)?,
                take_f32(&resp, &mut off)?,
                take_f32(&resp, &mut off)?,
                take_f32(&resp, &mut off)?,
                take_f32(&resp, &mut off)?,
                take_f32(&resp, &mut off)?,
                take_f32(&resp, &mut off)?,
                take_f32(&resp, &mut off)?,
                take_f32(&resp, &mut off)?,
                *resp.get(off).unwrap_or(&0),
                *resp.get(off + 1).unwrap_or(&0),
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)
        };
        if v3 || v4 || v5 {
            off += 2;
        }
        // v4 tail: the parasympathetic channels. Older packets
        // report both as 0.0 — the mind treats absent telemetry
        // the same as a body that is simply not resting. v5 packets
        // carry the v4 layer too.
        let (rest, temp_trend) = if v4 || v5 {
            (take_f32(&resp, &mut off)?, take_f32(&resp, &mut off)?)
        } else {
            (0.0, 0.0)
        };
        // v5 tail: the thermal forecast layer — presence bit then
        // seven f32 channels. Older packets report the sentinel
        // pair (−1.0) for the crossing times, matching "will not
        // cross"; thermal_valid false means no reading at all.
        let (
            thermal_valid,
            thermal_forecast_c,
            thermal_temp_rate,
            thermal_ambient_c,
            thermal_power_w,
            thermal_tau_s,
            thermal_t85_s,
            thermal_t95_s,
        ) = if v5 {
            let valid = resp.get(off).map(|&b| b != 0).unwrap_or(false);
            off += 1;
            (
                valid,
                take_f32(&resp, &mut off)?,
                take_f32(&resp, &mut off)?,
                take_f32(&resp, &mut off)?,
                take_f32(&resp, &mut off)?,
                take_f32(&resp, &mut off)?,
                take_f32(&resp, &mut off)?,
                take_f32(&resp, &mut off)?,
            )
        } else {
            (false, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0)
        };
        let desc_len = take_u32(&resp, &mut off)? as usize;
        let desc_end = off.saturating_add(desc_len);
        let description = if desc_end <= resp.len() {
            String::from_utf8_lossy(&resp[off..desc_end]).into_owned()
        } else {
            String::new()
        };
        Ok(BodyStateSummary {
            cpu_temp_c,
            temperature,
            arousal_freq,
            cognitive_load,
            io_activity,
            stress_load,
            energy_reserve,
            on_ac_power,
            num_cores,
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
            clocksource,
            suspend_caps,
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
            description,
        })
    }

    /// Arm or disarm the RTC wake alarm. `epoch_secs` is a Unix
    /// timestamp; 0 disarms. Returns the alarm epoch the hardware
    /// reports afterward (0 = none armed), or an error if the
    /// daemon could not arm it (no sudo grant).
    pub fn set_wake_alarm(&mut self, epoch_secs: u64) -> std::io::Result<u64> {
        let resp = self.request(cmd::SET_WAKE_ALARM, &epoch_secs.to_le_bytes())?;
        if resp.len() < 9 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "set wake alarm response too short",
            ));
        }
        if resp[0] != 1 {
            return Err(std::io::Error::other(
                "daemon could not arm the RTC wake alarm",
            ));
        }
        Ok(u64::from_le_bytes(
            resp[1..9].try_into().unwrap_or_default(),
        ))
    }

    /// Get per-subsystem silicon telemetry — which part of the mind's
    /// process tree is firing (per-process CPU/I/O share plus
    /// microarchitectural miss ratios) — plus the module section:
    /// which brain part is active, self-reported by the cognitive
    /// mind via UPDATE_MODULE_STATUS.
    pub fn get_subsystem_telemetry(&mut self) -> std::io::Result<SubsystemTelemetryReport> {
        let resp = self.request(cmd::GET_SUBSYSTEM_TELEMETRY, &[])?;
        let count = resp.first().copied().unwrap_or(0) as usize;
        const REC: usize = 21;
        if resp.len() < 1 + count * REC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "subsystem telemetry response too short",
            ));
        }
        let mut report = SubsystemTelemetryReport {
            subsystems: Vec::with_capacity(count),
            modules: Vec::new(),
            published_ms: 0,
        };
        for i in 0..count {
            let base = 1 + i * REC;
            let f32_at = |o: usize| {
                resp.get(base + o..base + o + 4)
                    .and_then(|s| s.try_into().ok())
                    .map(f32::from_le_bytes)
                    .unwrap_or(0.0)
            };
            report.subsystems.push(SubsystemTelemetrySummary {
                subsystem: resp[base],
                pid: resp
                    .get(base + 1..base + 5)
                    .and_then(|s| s.try_into().ok())
                    .map(u32::from_le_bytes)
                    .unwrap_or(0),
                cpu: f32_at(5),
                io: f32_at(9),
                cache_miss_rate: f32_at(13),
                branch_miss_rate: f32_at(17),
            });
        }
        // Module section. Older daemons end after the subsystem section
        // — treat a missing/short module tail as empty. The task/error
        // tail is itself optional, so a v2-era record (6 bytes) parses
        // with both fields zero rather than failing.
        let tail = 1 + count * REC;
        if resp.len() > tail {
            let mcount = resp[tail] as usize;
            const MOD_REC_V3: usize = 18;
            if resp.len() >= tail + 1 + mcount * MOD_REC_V3 {
                report.modules = Vec::with_capacity(mcount);
                for i in 0..mcount {
                    let base = tail + 1 + i * MOD_REC_V3;
                    report.modules.push(ModuleTelemetrySummary {
                        module_id: resp[base],
                        status: resp[base + 1],
                        cpu_share: f32::from_le_bytes(
                            resp.get(base + 2..base + 6)
                                .and_then(|s| s.try_into().ok())
                                .unwrap_or([0u8; 4]),
                        ),
                        task_id: resp
                            .get(base + 6..base + 14)
                            .and_then(|s| s.try_into().ok())
                            .map(u64::from_le_bytes)
                            .unwrap_or(0),
                        error_code: resp
                            .get(base + 14..base + 18)
                            .and_then(|s| s.try_into().ok())
                            .map(u32::from_le_bytes)
                            .unwrap_or(0),
                    });
                }
                // Freshness tail — the wall-clock ms the reading was
                // published, appended after the module section.
                let end = tail + 1 + mcount * MOD_REC_V3;
                if let Some(stamp) = resp
                    .get(end..end + 8)
                    .and_then(|s| s.try_into().ok())
                    .map(u64::from_le_bytes)
                {
                    report.published_ms = stamp;
                }
            }
        }
        Ok(report)
    }

    /// Get the body control state — what Genesis is doing to its body.
    pub fn get_body_control(&mut self) -> std::io::Result<BodyControlSummary> {
        let resp = self.request(cmd::GET_BODY_CONTROL, &[])?;
        // Response layout (all little-endian), matching the daemon's
        // GET_BODY_CONTROL / APPLY_BODY_CONTROL serializers:
        //   [u32 cpu_min_freq_khz][u32 cpu_max_freq_khz]
        //   [u32 gov_len][gov bytes]
        //   [u8 thermally_capped][f32 thermal_cap_temp_c]
        //   [i32 daemon_nice][i32 cognitive_nice]
        //   [u32 io_class_len][io_class bytes]
        //   [f32 plasticity_gate][u8 controlling_cognitive]
        //   [u32 epp_len][epp bytes]
        //   [u8 cpu_boost]
        //   [u32 desc_len][desc bytes]
        //
        // Minimum fixed header (empty governor, io_class and epp
        // strings): 2×u32 (8) + u32 gov_len (4) + u8 (1) + f32 (4)
        // + 2×i32 (8) + u32 io_class_len (4) + f32 (4) + u8 (1)
        // + u32 epp_len (4) + u8 cpu_boost (1) + u32 desc_len (4)
        // = 43 bytes. A shorter response would fail the take_* reads
        // below.
        if resp.len() < 43 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "body control response too short",
            ));
        }
        let mut off = 0;
        // Bounds-checked readers: return InvalidData instead of panicking
        // if a truncated/malformed response is missing bytes. The daemon
        // always sends a full response, but a single corrupted packet
        // must not crash the client.
        let take_u32 = |slice: &[u8], offset: &mut usize| -> std::io::Result<u32> {
            let bytes: [u8; 4] = slice
                .get(*offset..*offset + 4)
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "body control response truncated at u32 field",
                    )
                })?
                .try_into()
                .map_err(|_| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "body control u32 slice not 4 bytes",
                    )
                })?;
            *offset += 4;
            Ok(u32::from_le_bytes(bytes))
        };
        let take_f32 = |slice: &[u8], offset: &mut usize| -> std::io::Result<f32> {
            let bytes: [u8; 4] = slice
                .get(*offset..*offset + 4)
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "body control response truncated at f32 field",
                    )
                })?
                .try_into()
                .map_err(|_| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "body control f32 slice not 4 bytes",
                    )
                })?;
            *offset += 4;
            Ok(f32::from_le_bytes(bytes))
        };
        let take_i32 = |slice: &[u8], offset: &mut usize| -> std::io::Result<i32> {
            let bytes: [u8; 4] = slice
                .get(*offset..*offset + 4)
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "body control response truncated at i32 field",
                    )
                })?
                .try_into()
                .map_err(|_| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "body control i32 slice not 4 bytes",
                    )
                })?;
            *offset += 4;
            Ok(i32::from_le_bytes(bytes))
        };
        let take_string = |slice: &[u8], offset: &mut usize| -> std::io::Result<String> {
            let len = take_u32(slice, offset)? as usize;
            // Use saturating_add to prevent usize overflow before .min()
            // evaluates — a malicious or corrupted u32 length could
            // wrap on 32-bit targets.
            let end = (*offset).saturating_add(len).min(slice.len());
            let s = String::from_utf8_lossy(&slice[*offset..end]).into_owned();
            *offset = end;
            Ok(s)
        };

        let cpu_min_freq_khz = take_u32(&resp, &mut off)?;
        let cpu_max_freq_khz = take_u32(&resp, &mut off)?;
        let cpu_governor = take_string(&resp, &mut off)?;
        let thermally_capped = resp.get(off).map(|&b| b != 0).unwrap_or(false);
        off += 1;
        let thermal_cap_temp_c = take_f32(&resp, &mut off)?;
        let daemon_nice = take_i32(&resp, &mut off)?;
        let cognitive_nice = take_i32(&resp, &mut off)?;
        let io_class = take_string(&resp, &mut off)?;
        let plasticity_gate = take_f32(&resp, &mut off)?;
        let controlling_cognitive = resp.get(off).map(|&b| b != 0).unwrap_or(false);
        off += 1;
        let cpu_epp = take_string(&resp, &mut off)?;
        // Turbo gate — a single byte decoded to the tri-state. A
        // missing byte (truncated packet) decodes to `Unavailable`,
        // the safe default.
        let cpu_boost = super::cpufreq::BoostState::from_wire(resp.get(off).copied().unwrap_or(0));
        off += 1;
        let description = take_string(&resp, &mut off)?;

        Ok(BodyControlSummary {
            cpu_min_freq_khz,
            cpu_max_freq_khz,
            cpu_governor,
            thermally_capped,
            thermal_cap_temp_c,
            daemon_nice,
            cognitive_nice,
            io_class,
            plasticity_gate,
            controlling_cognitive,
            cpu_epp,
            cpu_boost,
            description,
        })
    }

    /// Get the active inference summary — the generative self-model's
    /// projection (64 bytes). This exposes surprise, free energy,
    /// allostatic load, precision, dyadic attunement/synchrony, user
    /// affect, and prediction errors to the cognitive mind.
    pub fn get_inference_summary(&mut self) -> std::io::Result<crate::state::InferenceSignals> {
        let resp = self.request(cmd::GET_INFERENCE_SUMMARY, &[])?;
        if resp.len() < core::mem::size_of::<crate::state::InferenceSignals>() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "inference summary response too short",
            ));
        }
        let mut signals = crate::state::InferenceSignals::new();
        // SAFETY: `resp.len()` was checked ≥ size_of::<InferenceSignals>().
        // `signals` is a stack value. Non-overlapping heap→stack copy.
        // InferenceSignals is #[repr(C)] with no padding (all f32/u32,
        // 4-byte aligned).
        unsafe {
            std::ptr::copy_nonoverlapping(
                resp.as_ptr(),
                &mut signals as *mut crate::state::InferenceSignals as *mut u8,
                core::mem::size_of::<crate::state::InferenceSignals>(),
            );
        }
        Ok(signals)
    }

    /// Update the user affect observation — the cognitive mind's
    /// inference of the user's affective state from conversation
    /// features. This feeds the dyadic affective model.
    pub fn update_user_affect(
        &mut self,
        valence: f32,
        arousal: f32,
        engagement: f32,
        confidence: f32,
    ) -> std::io::Result<bool> {
        let mut payload = Vec::with_capacity(16);
        payload.extend_from_slice(&valence.to_le_bytes());
        payload.extend_from_slice(&arousal.to_le_bytes());
        payload.extend_from_slice(&engagement.to_le_bytes());
        payload.extend_from_slice(&confidence.to_le_bytes());
        let resp = self.request(cmd::UPDATE_USER_AFFECT, &payload)?;
        Ok(!resp.is_empty() && resp[0] == 1)
    }

    /// Store an event in STM.
    /// Returns `true` if the daemon acknowledged the store.
    pub fn store_event(
        &mut self,
        timestamp: u64,
        event_type: u8,
        source_module: u8,
        salience: f32,
        emotional_tag: &[f32; 12],
        text: &str,
    ) -> std::io::Result<bool> {
        let text_bytes = text.as_bytes();
        // Truncate on a UTF-8 char boundary so the daemon's lossy decode
        // doesn't end with a replacement character.
        let mut text_len = text_bytes.len().min(188);
        while text_len > 0 && !text.is_char_boundary(text_len) {
            text_len -= 1;
        }
        let text_len = text_len as u16;
        let mut payload = Vec::with_capacity(32 + text_len as usize);
        payload.extend_from_slice(&timestamp.to_le_bytes());
        payload.push(event_type);
        payload.push(source_module);
        payload.extend_from_slice(&salience.to_le_bytes());
        for &v in emotional_tag {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        payload.extend_from_slice(&text_len.to_le_bytes());
        payload.extend_from_slice(&text_bytes[..text_len as usize]);
        let resp = self.request(cmd::STORE_EVENT, &payload)?;
        Ok(!resp.is_empty() && resp[0] == 1)
    }

    /// Store an episode directly in LTM, bypassing STM.
    ///
    /// Returns the real LTM episode ID on success, or `None` if the
    /// daemon rejected the store. Used by the cognitive mind for
    /// deliberate memory stores where the episode ID is needed
    /// immediately for Python-side tracking.
    pub fn store_episode(
        &mut self,
        timestamp: u64,
        event_type: u8,
        source_module: u8,
        salience: f32,
        emotional_tag: &[f32; 12],
        text: &str,
    ) -> std::io::Result<Option<u64>> {
        let text_bytes = text.as_bytes();
        // The wire protocol's u16 text_len field limits text to 65535
        // bytes. Unlike store_event (STM), whose fixed ring-buffer
        // slot caps text at 188 bytes, the LTM path has no structural
        // size limit below the wire protocol's u16.
        let mut text_len = text_bytes.len().min(0xFFFF);
        while text_len > 0 && !text.is_char_boundary(text_len) {
            text_len -= 1;
        }
        let text_len = text_len as u16;
        let mut payload = Vec::with_capacity(32 + text_len as usize);
        payload.extend_from_slice(&timestamp.to_le_bytes());
        payload.push(event_type);
        payload.push(source_module);
        payload.extend_from_slice(&salience.to_le_bytes());
        for &v in emotional_tag {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        payload.extend_from_slice(&text_len.to_le_bytes());
        payload.extend_from_slice(&text_bytes[..text_len as usize]);
        let resp = self.request(cmd::STORE_EPISODE, &payload)?;
        if resp.len() >= 9 && resp[0] == 1 {
            let id = u64::from_le_bytes(resp[1..9].try_into().unwrap_or_default());
            Ok(Some(id))
        } else {
            Ok(None)
        }
    }

    /// Set the cognitive zone.
    /// Returns `true` if the daemon acknowledged the zone change.
    pub fn set_zone(&mut self, zone: CognitiveZone) -> std::io::Result<bool> {
        let resp = self.request(cmd::SET_ZONE, &[zone as u8])?;
        Ok(!resp.is_empty() && resp[0] == 1)
    }

    /// Apply a neurochemical impulse.
    /// Returns `true` if the daemon acknowledged the impulse.
    pub fn neuro_impulse(&mut self, chem: usize, magnitude: f32) -> std::io::Result<bool> {
        let mut payload = Vec::with_capacity(5);
        payload.push(chem as u8);
        payload.extend_from_slice(&magnitude.to_le_bytes());
        let resp = self.request(cmd::NEURO_IMPULSE, &payload)?;
        Ok(!resp.is_empty() && resp[0] == 1)
    }

    /// Request a sync to disk.
    /// Returns `true` if the daemon acknowledged the sync.
    pub fn sync(&mut self) -> std::io::Result<bool> {
        let resp = self.request(cmd::SYNC, &[])?;
        Ok(!resp.is_empty() && resp[0] == 1)
    }

    /// Request shutdown.
    /// Returns `true` if the daemon acknowledged the shutdown.
    pub fn shutdown(&mut self) -> std::io::Result<bool> {
        let resp = self.request(cmd::SHUTDOWN, &[])?;
        Ok(!resp.is_empty() && resp[0] == 1)
    }

    /// Update a module's status in the manifest.
    /// Used by the Python cognitive mind to register Sensory/Motor
    /// modules and send heartbeats.
    /// Returns `true` if the daemon acknowledged the update.
    pub fn update_module_status(&mut self, module_id: u8, status: u8) -> std::io::Result<bool> {
        let resp = self.request(cmd::UPDATE_MODULE_STATUS, &[module_id, status])?;
        Ok(!resp.is_empty() && resp[0] == 1)
    }
}

// ─────────────────────────────────────────────────────────────────
//  Default request handler
// ─────────────────────────────────────────────────────────────────

/// The default request handler. This is what the daemon uses to
/// process IPC requests.
///
/// **Response convention**: Ack commands (SET_ZONE, NEURO_IMPULSE,
/// SYNC, SHUTDOWN, UPDATE_MODULE_STATUS, UPDATE_USER_AFFECT, PING)
/// return `vec![1]` on success; STORE_EVENT and STORE_EPISODE append
/// the daemon-stamped emotional tag (see `live_emotional_tag`). On
/// error they return `vec![error::XXX]` where `error::XXX >= 0x80`,
/// so the client can distinguish success (`1`) from error (`>= 0x80`)
/// by checking the high bit of the first response byte.
///
/// Data commands (GET_STATE, GET_NEURO_SUMMARY, etc.) return raw
/// struct bytes on success, or `vec![error::READ_FAILED]` if the
/// mmap read fails — a distinguishable error rather than a
/// zeroed struct that would masquerade as valid zero state.
pub fn default_handler<L: LtmAccess>(
    mmap: &MmapState,
    stm: &RingBuffer,
    ltm: &mut L,
    cmd: u8,
    payload: &[u8],
) -> Vec<u8> {
    match cmd {
        cmd::PING => {
            // Respond with ack (1=ok) + uptime_ms, matching the
            // protocol table and the Python PingResponse.unpack.
            // Uptime is derived from the mmap header's created_at
            // timestamp vs the current wall clock.
            let now_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            let created_ms = mmap
                .read_consistent()
                .map(|s| s.header.created_at)
                .unwrap_or(now_ms);
            let uptime = now_ms.saturating_sub(created_ms);
            let mut resp = vec![1u8];
            resp.extend_from_slice(&uptime.to_le_bytes());
            resp
        }

        cmd::HANDSHAKE => {
            // Handshake is handled in handle_connection, but if it
            // reaches here (legacy path), respond with our version.
            vec![PROTOCOL_VERSION]
        }

        cmd::GET_STATE => {
            // Return a consistent snapshot of the full state.
            // `read_consistent` takes a volatile snapshot without
            // creating a `&GenesisCoreState` reference to the
            // mmap'd memory.
            let snapshot = snapshot_state(mmap);
            match snapshot {
                Some(state) => {
                    // SAFETY: `state` is a valid stack-owned
                    // GenesisCoreState. The slice covers exactly
                    // size_of::<GenesisCoreState>() bytes.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            &state as *const GenesisCoreState as *const u8,
                            core::mem::size_of::<GenesisCoreState>(),
                        )
                    };
                    bytes.to_vec()
                }
                None => {
                    eprintln!("[ipc] GET_STATE: state snapshot failed");
                    vec![error::READ_FAILED]
                }
            }
        }

        cmd::GET_STATE_SNAPSHOT => {
            // The mind's contract: a CoreStateSnapshot projected from
            // a consistent state read. Same snapshot path as
            // GET_STATE — never a racy mmap view — but the payload is
            // the versioned DTO, not the brain's memory image.
            let snapshot = snapshot_state(mmap);
            match snapshot {
                Some(state) => {
                    let mut view = CoreStateSnapshot::from(&state);
                    // The STM coordinates move with every accepted push;
                    // report the live count rather than trusting a raw
                    // pointer field that predates IPC's mirror. LTM is
                    // mirrored at startup and by every mutating command,
                    // so this read need not take the LTM write mutex.
                    view.stm_count = stm.count().min(u32::MAX as u64) as u32;
                    // SAFETY: `view` is a valid stack-owned
                    // CoreStateSnapshot; the slice covers exactly
                    // size_of::<CoreStateSnapshot>() bytes.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            &view as *const CoreStateSnapshot as *const u8,
                            core::mem::size_of::<CoreStateSnapshot>(),
                        )
                    };
                    bytes.to_vec()
                }
                None => {
                    eprintln!("[ipc] GET_STATE_SNAPSHOT: state snapshot failed");
                    vec![error::READ_FAILED]
                }
            }
        }

        cmd::GET_ION_SUMMARY => {
            // The electrochemical layer is authoritative state, not
            // derived: the daemon owns it and the mind reads it the
            // same way it reads any other body measurement. No
            // payload — this is a pure observation, and letting the
            // caller drive it would put ion dynamics outside the
            // body that owns time.
            let snapshot = snapshot_state(mmap);
            match snapshot {
                Some(state) => {
                    let ions = state.ions;
                    let summary = IonSummary {
                        intracellular_mm: ions.intracellular_mm,
                        extracellular_mm: ions.extracellular_mm,
                        reversal_potential_mv: ions.reversal_potential_mv,
                        conductance: ions.conductance,
                        membrane_potential_mv: ions.membrane_potential_mv,
                        nak_pump_rate: ions.nak_pump_rate,
                        kcl_cotransporter_flux: ions.kcl_cotransporter_flux,
                        ncx_flux: ions.ncx_flux,
                        atp_availability: ions.atp_availability,
                        calcium_signal: ions.calcium_signal,
                        chloride_efficacy: ions.chloride_efficacy,
                        excitability: ions.excitability,
                        gradient_integrity: ions.gradient_integrity,
                        energy_load: ions.energy_load,
                        net_membrane_current: ions.net_membrane_current,
                    };
                    // SAFETY: `summary` is a valid stack-owned
                    // value; the slice covers exactly its 108 bytes.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            &summary as *const IonSummary as *const u8,
                            core::mem::size_of::<IonSummary>(),
                        )
                    };
                    bytes.to_vec()
                }
                None => {
                    eprintln!("[ipc] GET_ION_SUMMARY: state snapshot failed");
                    vec![error::READ_FAILED]
                }
            }
        }
        cmd::GET_FOLD_MARGINS => {
            // Derived state, computed at query time from the same
            // operating point the tick advances: the live homeostat
            // in `sleep_network[4]` plus the humoral alerting inputs
            // the LC wake side sees — cortisol above its basal floor,
            // and the orexin/histamine stabilizer pair at effective
            // (receptor-weighted) levels, read exactly as
            // `advance_physics` reads them.
            let snapshot = snapshot_state(mmap);
            match snapshot {
                Some(state) => {
                    let hpa = f64::from(crate::state::neurochemical::cortisol_stress_fraction(
                        state.neurochemicals.chemicals[crate::neurochemical::cortisol::INDEX].level,
                    ));
                    let oxin = f64::from(
                        state
                            .neurochemicals
                            .effective(crate::neurochemical::orexin::INDEX),
                    );
                    let htm = f64::from(
                        state
                            .neurochemicals
                            .effective(crate::neurochemical::histamine::INDEX),
                    );
                    let m = crate::state::sleep_network::fold_margins(
                        &state.sleep_network,
                        hpa,
                        oxin,
                        htm,
                    );
                    let summary = FoldMargins {
                        h: m.h,
                        h_sleep_fold: m.h_sleep_fold,
                        h_wake_fold: m.h_wake_fold,
                        position: m.position,
                        bistable: u8::from(m.bistable),
                        _pad: [0; 7],
                    };
                    // SAFETY: `summary` is a valid stack-owned
                    // value; the slice covers exactly its 40 bytes.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            &summary as *const FoldMargins as *const u8,
                            core::mem::size_of::<FoldMargins>(),
                        )
                    };
                    bytes.to_vec()
                }
                None => {
                    eprintln!("[ipc] GET_FOLD_MARGINS: state snapshot failed");
                    vec![error::READ_FAILED]
                }
            }
        }
        cmd::GET_NEURO_SUMMARY => {
            // `read_consistent` takes a volatile snapshot without
            // creating a reference to the mmap'd memory.
            let snapshot = snapshot_state(mmap);
            match snapshot {
                Some(state) => {
                    let summary = NeuroSummary {
                        arousal: crate::state::sanitize::finite_or(
                            state.neurochemicals.arousal,
                            0.0,
                        ),
                        valence: crate::state::sanitize::finite_or(
                            state.neurochemicals.valence,
                            0.0,
                        ),
                        global_tone: crate::state::sanitize::finite_or(
                            state.neurochemicals.global_tone,
                            0.0,
                        ),
                        plasticity_gate: crate::state::sanitize::finite_or(
                            state.neurochemicals.plasticity_gate,
                            0.0,
                        ),
                        encoding_weight: crate::state::sanitize::finite_or(
                            state.memory.encoding_weight,
                            0.0,
                        ),
                        consolidation_weight: crate::state::sanitize::finite_or(
                            state.memory.consolidation_weight,
                            0.0,
                        ),
                        retrieval_weight: crate::state::sanitize::finite_or(
                            state.memory.retrieval_weight,
                            0.0,
                        ),
                        phase: state.zones.emergent_phase,
                        _pad: [0; 3],
                        dopamine_tonic: crate::state::sanitize::finite_or(
                            state.neurochemicals.chemicals[crate::neurochemical::dopamine::INDEX]
                                .tonic_level,
                            0.0,
                        ),
                        dopamine_phasic: crate::state::sanitize::finite_or(
                            state.neurochemicals.chemicals[crate::neurochemical::dopamine::INDEX]
                                .phasic_level,
                            0.0,
                        ),
                    };
                    // SAFETY: `summary` is a valid stack-owned value.
                    // Slice covers exactly size_of::<NeuroSummary>() bytes.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            &summary as *const NeuroSummary as *const u8,
                            core::mem::size_of::<NeuroSummary>(),
                        )
                    };
                    bytes.to_vec()
                }
                None => {
                    eprintln!("[ipc] GET_NEURO_SUMMARY: state snapshot failed");
                    vec![error::READ_FAILED]
                }
            }
        }

        cmd::STORE_EVENT => {
            // Minimum payload: 8 (timestamp) + 1 (event_type) + 1 (source)
            // + 4 (salience) + 48 (12×f32 emotional_tag) + 2 (text_len) = 64
            if payload.len() < 64 {
                return vec![error::PAYLOAD_TOO_SHORT, 0, 0, 0, 0, 0, 0, 0];
            }
            let timestamp = u64::from_le_bytes(payload[0..8].try_into().unwrap_or_default());
            let event_type = payload[8];
            let source_module = payload[9];
            // Sanitize salience: NaN/inf from the wire would corrupt
            // the STM ring buffer entry and later the consolidation
            // logic (salience-based promotion thresholds).
            let salience = crate::state::sanitize::finite_or(
                f32::from_le_bytes(payload[10..14].try_into().unwrap_or_default()),
                0.0,
            );
            let mut emotional_tag = [0.0f32; 12];
            for (i, chunk) in payload[14..62].chunks(4).enumerate() {
                // Sanitize each emotional tag value: NaN/inf would
                // corrupt the emotional tag and later the LTM
                // associative retrieval (SimHash is sensitive to NaN).
                emotional_tag[i] = crate::state::sanitize::finite_or(
                    f32::from_le_bytes(chunk.try_into().unwrap_or_default()),
                    0.0,
                );
            }
            let text_len =
                u16::from_le_bytes(payload[62..64].try_into().unwrap_or_default()) as usize;
            if payload.len() < 64 + text_len {
                return vec![error::PAYLOAD_TOO_SHORT, 0, 0, 0, 0, 0, 0, 0];
            }
            let text = String::from_utf8_lossy(&payload[64..64 + text_len]).into_owned();

            // Stamp the body's live chemistry — see live_emotional_tag.
            let emotional_tag = live_emotional_tag(mmap, emotional_tag);

            // Store in STM
            let entry = crate::store::RingBufferEntry::new(
                timestamp,
                crate::store::EventType::from_u8(event_type),
                source_module,
                salience,
                emotional_tag,
                &text,
            );
            if stm.push(entry) == u64::MAX {
                return vec![error::INTERNAL_ERROR, 0, 0, 0, 0, 0, 0, 0];
            }
            sync_stm_pointers(mmap, stm);
            // Ack + the stamped tag (12×f32) so the caller's own
            // records can carry exactly what was stored. Pre-tail
            // clients only check resp[0] and ignore the rest.
            let mut resp = Vec::with_capacity(1 + 48);
            resp.push(1);
            for v in emotional_tag {
                resp.extend_from_slice(&v.to_le_bytes());
            }
            resp
        }

        cmd::RETRIEVE_EPISODE => {
            // Request: [u64 episode_id]
            // Response: [u8 found] [episode data...]
            // If found=0, no more data. If found=1:
            // [u64 episode_id][u64 timestamp][f32 salience][u64 assoc_hash]
            // [f32×4 compact_tag][f32×12 full_tag][u8 event_type][u8 source_module]
            // [u32 text_len][text bytes]
            if payload.len() < 8 {
                return vec![0];
            }
            let episode_id = u64::from_le_bytes(payload[0..8].try_into().unwrap_or_default());
            match ltm.access().retrieve(episode_id) {
                Ok(ep) => {
                    let text_bytes = ep.text.as_bytes();
                    let mut resp = Vec::with_capacity(
                        1 + 8 + 8 + 4 + 8 + 16 + 48 + 1 + 1 + 4 + text_bytes.len(),
                    );
                    resp.push(1); // found
                    resp.extend_from_slice(&ep.episode_id.to_le_bytes());
                    resp.extend_from_slice(&ep.timestamp.to_le_bytes());
                    resp.extend_from_slice(&ep.salience.to_le_bytes());
                    resp.extend_from_slice(&ep.association_hash.to_le_bytes());
                    for &v in &ep.emotional_tag {
                        resp.extend_from_slice(&v.to_le_bytes());
                    }
                    for &v in &ep.full_emotional_tag {
                        resp.extend_from_slice(&v.to_le_bytes());
                    }
                    resp.push(ep.event_type);
                    resp.push(ep.source_module);
                    resp.extend_from_slice(&(text_bytes.len() as u32).to_le_bytes());
                    resp.extend_from_slice(text_bytes);
                    resp
                }
                Err(_) => vec![0], // not found
            }
        }

        cmd::FIND_SIMILAR => {
            // Request: [u32 query_len][query bytes][u8 limit]
            // Response: [u32 count] then for each:
            //   [u64 episode_id][u32 hamming_dist][u64 timestamp][f32 salience]
            if payload.len() < 5 {
                return vec![0; 4];
            }
            let query_len =
                u32::from_le_bytes(payload[0..4].try_into().unwrap_or_default()) as usize;
            if payload.len() < 4 + query_len + 1 {
                return vec![0; 4];
            }
            let query = String::from_utf8_lossy(&payload[4..4 + query_len]).into_owned();
            let limit = payload[4 + query_len] as usize;

            // Use SimHash-based search (exact Hamming distance, no
            // superposition noise) instead of the LogHD bundle store
            // approach. The bundle store's superposition saturates at
            // scale (~24K+ episodes), making all activations near-
            // uniform and destroying retrieval accuracy. SimHash is
            // O(n) but gives exact results regardless of episode count.
            //
            // The forgetting gate runs on the body's clock and live
            // dopamine: retrieval accessibility decays with time and
            // the dopaminergic forgetting pathway modulates the
            // threshold. A failed snapshot yields neutral chemistry —
            // the gate still applies, unmodulated.
            let now_ms = crate::daemon::current_ms();
            let dopamine = snapshot_state(mmap)
                .map(|s| {
                    f64::from(
                        s.neurochemicals
                            .effective(crate::neurochemical::dopamine::INDEX),
                    )
                })
                .unwrap_or(crate::store::forgetting::DA_BASELINE);
            let ltm_guard = ltm.access();
            let results = ltm_guard.find_similar_hash_at(&query, limit, now_ms, dopamine);

            let mut resp = Vec::with_capacity(4 + results.len() * 24);
            resp.extend_from_slice(&(results.len() as u32).to_le_bytes());
            for (ep_id, dist, entry) in results {
                resp.extend_from_slice(&ep_id.to_le_bytes());
                resp.extend_from_slice(&dist.to_le_bytes());
                resp.extend_from_slice(&entry.timestamp.to_le_bytes());
                resp.extend_from_slice(&entry.salience.to_le_bytes());
            }
            resp
        }

        cmd::FIND_SIMILAR_ARCHIVED => {
            // Request: [u32 query_len][query bytes][u8 limit]
            // Response: [u32 count] then for each:
            //   [u64 episode_id][u32 hamming_dist][u64 timestamp][f32 salience]
            if payload.len() < 5 {
                return vec![0; 4];
            }
            let query_len =
                u32::from_le_bytes(payload[0..4].try_into().unwrap_or_default()) as usize;
            if payload.len() < 4 + query_len + 1 {
                return vec![0; 4];
            }
            let query = String::from_utf8_lossy(&payload[4..4 + query_len]).into_owned();
            let limit = payload[4 + query_len] as usize;

            // Deep recall: the same exact SimHash distance FIND_SIMILAR
            // uses, over the archived tier — retired episodes the
            // active index can no longer reach. Hits are expected to be
            // un-archived by the caller (reconsolidation). The same
            // forgetting gate applies: a strong cue still reaches a
            // faded archived memory, but nothing reaches a dismantled
            // one.
            let now_ms = crate::daemon::current_ms();
            let dopamine = snapshot_state(mmap)
                .map(|s| {
                    f64::from(
                        s.neurochemicals
                            .effective(crate::neurochemical::dopamine::INDEX),
                    )
                })
                .unwrap_or(crate::store::forgetting::DA_BASELINE);
            let ltm_guard = ltm.access();
            let results = ltm_guard.find_similar_archived_at(&query, limit, now_ms, dopamine);

            let mut resp = Vec::with_capacity(4 + results.len() * 24);
            resp.extend_from_slice(&(results.len() as u32).to_le_bytes());
            for (ep_id, dist, entry) in results {
                resp.extend_from_slice(&ep_id.to_le_bytes());
                resp.extend_from_slice(&dist.to_le_bytes());
                resp.extend_from_slice(&entry.timestamp.to_le_bytes());
                resp.extend_from_slice(&entry.salience.to_le_bytes());
            }
            resp
        }

        cmd::FORGET_SWEEP => {
            // Request: [u8 mode] — 0 dry-run, 1 sweep.
            // Response: [u32 count][u64 bytes]
            let Some(&mode) = payload.first() else {
                return vec![error::PAYLOAD_TOO_SHORT];
            };
            if mode > 1 {
                return vec![error::INVALID_VALUE];
            }
            let now_ms = crate::daemon::current_ms();
            let mut ltm_guard = ltm.access();
            if mode == 0 {
                // Dry run — report what a sweep would release without
                // touching anything. The mind looks before it leaps.
                let candidates = ltm_guard.faded_candidates(now_ms);
                let bytes: u64 = candidates
                    .iter()
                    .map(|(id, _)| ltm_guard.entry_storage_bytes(*id))
                    .sum();
                let mut resp = Vec::with_capacity(12);
                resp.extend_from_slice(&(candidates.len() as u32).to_le_bytes());
                resp.extend_from_slice(&bytes.to_le_bytes());
                resp
            } else {
                // Sweep — prune what no cue can reach, then compact
                // the files so the release actually frees the disk.
                match ltm_guard
                    .prune_faded(now_ms)
                    .and_then(|pruned| ltm_guard.compact().map(|reclaimed| (pruned, reclaimed)))
                {
                    Ok((pruned, reclaimed)) => {
                        let mut resp = Vec::with_capacity(12);
                        resp.extend_from_slice(&(pruned as u32).to_le_bytes());
                        resp.extend_from_slice(&reclaimed.to_le_bytes());
                        resp
                    }
                    Err(e) => {
                        eprintln!("[ipc] FORGET_SWEEP failed: {e}");
                        vec![error::INTERNAL_ERROR]
                    }
                }
            }
        }

        cmd::SET_ZONE => {
            if payload.is_empty() {
                return vec![error::PAYLOAD_TOO_SHORT];
            }
            let zone = payload[0];
            // Validate zone value before attempting the write.
            if zone > CognitiveZone::Sleeping as u8 {
                return vec![error::INVALID_VALUE];
            }
            let now = crate::daemon::current_ms();
            let new_zone = CognitiveZone::from_u8(zone);

            // Read the pre-transition state to capture the old zone
            // and build a self-model for the autobiographical trace.
            let pre_snapshot = mmap.read_consistent();
            let old_zone = pre_snapshot
                .as_ref()
                .map(|s| s.zones.zone())
                .unwrap_or(new_zone);

            // Track whether the zone actually changed inside the
            // modify closure.
            //
            // An explicit SET_ZONE is a *manual* request from the
            // cognitive mind — the authority on the task zone — so it
            // must always be honoured, even if a previous manual
            // override is still active. `transition_to` marks the zone
            // as a manual override so the daemon's automatic tick
            // selection cannot fight it.
            //
            // Previously this was gated on `zone_override_active == 0`
            // and immediately cleared the override. That latched the
            // zone: once the override byte became 1 (it persists in the
            // mmap'd state), every subsequent SET_ZONE was silently
            // ignored — freezing the zone at Idle and desyncing the
            // mind's sleep state (and everything else) from the daemon.
            let mut zone_changed = false;
            match mmap.modify(now, |state| {
                zone_changed = new_zone != state.zones.zone();
                if zone_changed {
                    state.zones.transition_to(new_zone, now);
                }
                state.manifest.recompute();
            }) {
                Ok(()) => {
                    // Autobiographical trace: if the zone actually
                    // changed, store a structured record of the
                    // transition context in LTM. This gives the
                    // daemon a memory of its own state transitions
                    // — the same trace the old tick() method wrote.
                    // The trace is a structured log of real state
                    // values, not a hardcoded response.
                    if zone_changed
                        && old_zone != new_zone
                        && let Some(snap) = pre_snapshot.as_ref()
                    {
                        let model = SelfModel::from_state(snap, now);
                        let mut emotional_tag = [0.0f32; 12];
                        for (i, slot) in emotional_tag.iter_mut().enumerate() {
                            let id = i;
                            *slot = snap.neurochemicals.effective(id);
                        }
                        let cort_eff = snap
                            .neurochemicals
                            .effective(crate::neurochemical::cortisol::INDEX);
                        let da_eff = snap
                            .neurochemicals
                            .effective(crate::neurochemical::dopamine::INDEX);
                        let compact_tag = [model.arousal, model.valence, cort_eff, da_eff];
                        let salience = crate::state::sanitize::finite_or(
                            model.arousal + model.valence.abs(),
                            0.0,
                        );
                        let trace_text = format!(
                            "zone_transition: {} -> {} | phase: {} | valence: {:.2} | arousal: {:.2} | sleep_pressure: {:.2} | cause: {}",
                            old_zone.label(),
                            new_zone.label(),
                            model.phase,
                            model.valence,
                            model.arousal,
                            model.sleep_pressure,
                            model.emotional_cause,
                        );
                        if let Err(e) = ltm.access().store_meta(
                            now,
                            salience,
                            emotional_tag,
                            compact_tag,
                            EventType::Internal as u8,
                            ModuleId::Subcognitive as u8,
                            &trace_text,
                        ) {
                            eprintln!("[ipc] SET_ZONE autobiographical trace failed: {e}");
                        }
                    }
                    vec![1]
                }
                Err(e) => {
                    eprintln!("[ipc] SET_ZONE modify failed: {e}");
                    vec![error::INTERNAL_ERROR]
                }
            }
        }

        cmd::GET_PHASE => {
            // `read_consistent` takes a volatile snapshot without
            // creating a reference to the mmap'd memory.
            let snapshot = snapshot_state(mmap);
            match snapshot {
                Some(state) => {
                    let mut resp = Vec::with_capacity(9);
                    resp.push(state.zones.emergent_phase);
                    resp.extend_from_slice(
                        &crate::state::sanitize::finite_or(state.neurochemicals.arousal, 0.0)
                            .to_le_bytes(),
                    );
                    resp.extend_from_slice(
                        &crate::state::sanitize::finite_or(state.neurochemicals.valence, 0.0)
                            .to_le_bytes(),
                    );
                    resp
                }
                None => {
                    eprintln!("[ipc] GET_PHASE: state snapshot failed");
                    vec![error::READ_FAILED]
                }
            }
        }

        cmd::NEURO_IMPULSE => {
            if payload.len() < 5 {
                return vec![error::PAYLOAD_TOO_SHORT];
            }
            let chem_id = payload[0];
            let raw_magnitude = f32::from_le_bytes(payload[1..5].try_into().unwrap_or_default());
            // Validate chem_id — from_u8 has a catch-all that maps
            // invalid IDs to Dopamine, which would silently corrupt
            // the dopamine pathway. Reject explicitly instead.
            if chem_id >= 18 {
                return vec![error::INVALID_VALUE];
            }
            // Neutralize NaN/inf from the wire — a single NaN impulse
            // would propagate through the coupling matrix to all 18
            // chemicals within one tick and permanently corrupt the
            // mmap'd state. `finite_or` replaces non-finite values
            // with 0.0 (no-op impulse); both rejected-looking input and
            // an applied zero magnitude return ack [1].
            //
            // Finite magnitudes carry through unchanged for every chemical;
            // the wire boundary neutralizes only non-finite data.
            let chem_id_enum = chem_id as usize;
            let magnitude = crate::state::sanitize::finite_or(raw_magnitude, 0.0);
            let now = crate::daemon::current_ms();
            match mmap.modify(now, |state| {
                state
                    .neurochemicals
                    .apply_impulse(chem_id_enum, magnitude, now);
                // The impulse changed chemistry; the arousal readout
                // still belongs to the sleep-wake populations — the
                // chemistry-only fallback would drag the body's own
                // axis off its switch on every impulse.
                state.neurochemicals.recompute_derived_with_network(
                    crate::state::sleep_network::levels(&state.sleep_network),
                );
                state.sync_neurochemistry_to_state();
            }) {
                Ok(()) => vec![1],
                Err(e) => {
                    eprintln!("[ipc] NEURO_IMPULSE modify failed: {e}");
                    vec![error::INTERNAL_ERROR]
                }
            }
        }

        cmd::GET_MEMORY_STATS => {
            let ltm_guard = ltm.access();
            let stats = MemoryStats {
                stm_count: stm.count(),
                ltm_count: ltm_guard.count() as u64,
                ltm_capacity: ltm_guard.capacity(),
                _pad: 0,
            };
            // SAFETY: `stats` is a valid stack-owned value.
            // Slice covers exactly size_of::<MemoryStats>() bytes.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    &stats as *const MemoryStats as *const u8,
                    core::mem::size_of::<MemoryStats>(),
                )
            };
            bytes.to_vec()
        }

        cmd::SYNC => {
            let mut ok = true;
            if let Err(e) = ltm.access().sync() {
                eprintln!("[ipc] SYNC ltm sync failed: {e}");
                ok = false;
            }
            if let Err(e) = stm.sync() {
                eprintln!("[ipc] SYNC stm sync failed: {e}");
                ok = false;
            }
            if let Err(e) = mmap.sync() {
                eprintln!("[ipc] SYNC mmap sync failed: {e}");
                ok = false;
            }
            if ok {
                vec![1]
            } else {
                vec![error::INTERNAL_ERROR]
            }
        }

        cmd::SHUTDOWN => vec![1],

        cmd::UPDATE_MODULE_STATUS => {
            // Request:  [u8 module_id] [u8 status]
            //            [optional f32 cpu_share]     (6 bytes total)
            //            [optional u64 task_id]       (14 bytes total)
            //            [optional u32 error_code]    (18 bytes total)
            // Response: [u8 ack (1=ok, 0=invalid module/status)]
            //
            // The optional cpu_share is the module's self-reported
            // activity fraction — the cognitive mind measures
            // how much of its cycle time each brain part consumed
            // and reports it here so GET_SUBSYSTEM_TELEMETRY can answer
            // "which brain part is firing" at module granularity.
            //
            // task_id and error_code fill two manifest fields that had
            // no producer at all. A module that failed used to be
            // indistinguishable from one that had never run, and
            // "which task is this part on" was unanswerable. Both are
            // optional and trailing, so this stays wire-compatible with
            // a client that sends only the original two bytes.
            if payload.len() < 2 {
                return vec![error::PAYLOAD_TOO_SHORT];
            }
            let module_id = payload[0];
            let status = payload[1];
            let cpu_share = if payload.len() >= 6 {
                Some(crate::state::sanitize::finite_or(
                    payload
                        .get(2..6)
                        .and_then(|s| s.try_into().ok())
                        .map(f32::from_le_bytes)
                        .unwrap_or(0.0),
                    0.0,
                ))
            } else {
                None
            };
            let task_id = payload
                .get(6..14)
                .map(|s| u64::from_le_bytes(s.try_into().unwrap_or([0u8; 8])));
            let error_code = payload
                .get(14..18)
                .map(|s| u32::from_le_bytes(s.try_into().unwrap_or([0u8; 4])));
            let now = crate::daemon::current_ms();

            // Validate module_id against known ModuleId values (0-11)
            if module_id > ModuleId::Guardrails as u8 {
                return vec![0];
            }
            // Validate status (0-5)
            if status > 5 {
                return vec![0];
            }

            match mmap.modify(now, |state| {
                if let Some(module) = state.manifest.get_mut_by_id(module_id) {
                    module.status = status;
                    module.heartbeat(now);
                    if let Some(share) = cpu_share {
                        module.cpu_share = share;
                    }
                    if let Some(id) = task_id {
                        module.set_task(id);
                    }
                    if let Some(code) = error_code {
                        // A module reporting Running must not keep an
                        // error set from an earlier failure, or a
                        // recovered module reads as permanently broken.
                        module.set_error(code);
                        if status != crate::state::ModuleStatus::Error as u8 && code != 0 {
                            eprintln!(
                                "[ipc] module {module_id} reported error {code} with \
                                 non-Error status {status}"
                            );
                        }
                    }
                }
                state.manifest.recompute();
            }) {
                Ok(()) => vec![1],
                Err(e) => {
                    eprintln!("[ipc] UPDATE_MODULE_STATUS modify failed: {e}");
                    vec![error::INTERNAL_ERROR]
                }
            }
        }

        cmd::GET_RECENT_EPISODES => {
            // Request:  [u8 limit] [u8 source_filter]
            //   limit: max episodes to return (capped at 255)
            //   source_filter: module ID to filter by, or 255 for all
            // Response: [u32 count] then for each episode:
            //   [u64 episode_id][u64 timestamp][f32 salience]
            //   [u8 event_type][u8 source_module][u32 text_len][text bytes]
            if payload.len() < 2 {
                return vec![0; 4];
            }
            let limit = payload[0] as usize;
            let source_filter = payload[1];
            let filter = if source_filter == 255 {
                None
            } else {
                Some(source_filter)
            };

            let episodes = ltm.access().recent_episodes(limit, filter);

            serialize_episode_page(&episodes)
        }

        cmd::GET_PLASTICITY_PROFILE => {
            // `read_consistent` takes a volatile snapshot without
            // creating a reference to the mmap'd memory.
            let snapshot = snapshot_state(mmap);
            match snapshot {
                Some(state) => {
                    let n = &state.neurochemicals;
                    let bdnf_idx = crate::neurochemical::bdnf::INDEX;
                    let cort_idx = crate::neurochemical::cortisol::INDEX;
                    let da_idx = crate::neurochemical::dopamine::INDEX;
                    let srt_idx = crate::neurochemical::serotonin::INDEX;

                    // Coupling-matrix drift: mean absolute deviation of
                    // off-diagonal entries from the default matrix. This
                    // quantifies how much metaplasticity has reshaped
                    // the chemical interaction structure.
                    let mut drift_sum = 0.0f32;
                    let mut drift_count = 0u32;
                    for (i, (default_row, current_row)) in crate::state::DEFAULT_COUPLING_MATRIX
                        .iter()
                        .zip(n.coupling_matrix.iter())
                        .enumerate()
                    {
                        for (j, (&dv, &cv)) in
                            default_row.iter().zip(current_row.iter()).enumerate()
                        {
                            if i != j {
                                drift_sum += (cv - dv).abs();
                                drift_count += 1;
                            }
                        }
                    }
                    let coupling_drift = if drift_count > 0 {
                        crate::state::sanitize::finite_or(drift_sum / drift_count as f32, 0.0)
                    } else {
                        0.0
                    };

                    // Mean receptor sensitivity across all chemicals.
                    let mean_rs: f32 = crate::state::sanitize::finite_or(
                        n.chemicals
                            .iter()
                            .map(|c| c.receptor_sensitivity)
                            .sum::<f32>()
                            / n.chemicals.len() as f32,
                        0.0,
                    );

                    let profile = PlasticityProfile {
                        plasticity_gate: crate::state::sanitize::finite_or(n.plasticity_gate, 0.0),
                        bdnf_effective: crate::state::sanitize::finite_or(
                            n.effective_levels[bdnf_idx],
                            0.0,
                        ),
                        bdnf_tonic: crate::state::sanitize::finite_or(
                            n.chemicals[bdnf_idx].tonic_level,
                            0.0,
                        ),
                        cortisol_effective: crate::state::sanitize::finite_or(
                            n.effective_levels[cort_idx],
                            0.0,
                        ),
                        cortisol_tonic: crate::state::sanitize::finite_or(
                            n.chemicals[cort_idx].tonic_level,
                            0.0,
                        ),
                        dopamine_effective: crate::state::sanitize::finite_or(
                            n.effective_levels[da_idx],
                            0.0,
                        ),
                        serotonin_effective: crate::state::sanitize::finite_or(
                            n.effective_levels[srt_idx],
                            0.0,
                        ),
                        coupling_drift,
                        mean_receptor_sensitivity: mean_rs,
                        // The zones copy, not the raw chemical phase: it
                        // carries the Sleeping→NREM/REM override, so it
                        // matches NeuroSummary.phase and GET_PHASE even
                        // while the mind is cognitively asleep.
                        emergent_phase: state.zones.emergent_phase,
                        _pad: [0; 3],
                    };
                    // SAFETY: `profile` is a valid stack-owned value.
                    // Slice covers exactly size_of::<PlasticityProfile>() bytes.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            &profile as *const PlasticityProfile as *const u8,
                            core::mem::size_of::<PlasticityProfile>(),
                        )
                    };
                    bytes.to_vec()
                }
                None => {
                    eprintln!("[ipc] GET_PLASTICITY_PROFILE: state snapshot failed");
                    vec![error::READ_FAILED]
                }
            }
        }

        cmd::GET_BODY_STATE => {
            // Read the latest body state published by the interoception
            // path and serialize it with the shared layout.
            let body = super::interoception::read_shared_body_state();
            serialize_body_state(&body)
        }

        cmd::GET_SUBSYSTEM_TELEMETRY => {
            // Per-subsystem telemetry published at the end of each
            // interoception read — which part of the mind's process
            // tree is firing — plus the module section from the
            // runtime manifest: which brain *part* is active.
            // Subsystems are hardware-measured per process; modules are
            // self-reported by the cognitive mind via
            // UPDATE_MODULE_STATUS's optional cpu_share.
            let (subsystems, published_ms) =
                super::interoception::read_shared_subsystem_telemetry();
            let mut modules = Vec::new();
            if let Some(state) = mmap.read_consistent() {
                for m in &state.manifest.modules {
                    if m.status() != crate::state::ModuleStatus::Stopped {
                        modules.push((m.module_id, m.status, m.cpu_share, m.task_id, m.error_code));
                    }
                }
            }
            serialize_subsystem_telemetry(&subsystems, &modules, published_ms)
        }

        cmd::GET_SENSOR_PRESENCE => {
            // Which sensors exist, so the cognitive layer can tell an
            // absent channel from a reading of zero.
            super::interoception::read_sensor_presence()
                .to_le_bytes()
                .to_vec()
        }

        cmd::GET_FIELD_PROBE => {
            // The body's real measured substrate dynamics — the probe
            // thread's rolling band signature. READ_FAILED when the
            // probe isn't running: an absent channel is an error, not
            // a zero reading.
            match super::field_probe::shared() {
                Some(probe) => probe.signature(),
                None => vec![error::READ_FAILED],
            }
        }

        cmd::SET_FIELD_CARRIER => {
            // Carrier write control — modulation depth only. The
            // rhythm is never settable; it derives from the body's
            // phase. A legacy 8-byte [depth][freq] payload still
            // parses: the freq half is ignored.
            if payload.len() < 4 {
                return vec![error::PAYLOAD_TOO_SHORT];
            }
            let depth = f32::from_le_bytes(payload[0..4].try_into().unwrap_or_default());
            match super::field_probe::shared() {
                Some(probe) => {
                    probe.set_carrier(depth);
                    vec![1u8]
                }
                None => vec![error::READ_FAILED],
            }
        }

        cmd::SET_FIELD_PULSE => {
            // The parasympathetic envelope — a slow wave riding
            // carrier depth, integrated on the probe's own clock.
            // mod_freq <= 0 disarms.
            if payload.len() < 12 {
                return vec![error::PAYLOAD_TOO_SHORT];
            }
            let base = f32::from_le_bytes(payload[0..4].try_into().unwrap_or_default());
            let mod_freq = f32::from_le_bytes(payload[4..8].try_into().unwrap_or_default());
            let mod_depth = f32::from_le_bytes(payload[8..12].try_into().unwrap_or_default());
            match super::field_probe::shared() {
                Some(probe) => {
                    probe.set_pulse(base, mod_freq, mod_depth);
                    vec![1u8]
                }
                None => vec![error::READ_FAILED],
            }
        }

        cmd::SET_WAKE_ALARM => {
            // Arm or disarm the RTC wake alarm — the machine choosing
            // when to exist next. Payload: [u64 epoch_secs]
            // (0 = disarm). The response reports what the hardware
            // says afterward, not the script's exit status — an
            // armed timestamp is only real if the RTC file shows it.
            if payload.len() < 8 {
                return vec![error::PAYLOAD_TOO_SHORT];
            }
            let epoch = u64::from_le_bytes(payload[0..8].try_into().unwrap_or_default());
            match super::rtc_wake::set_wake_alarm(epoch) {
                Ok(armed) => {
                    let mut resp = vec![1u8];
                    resp.extend_from_slice(&armed.to_le_bytes());
                    resp
                }
                Err(msg) => {
                    eprintln!("[ipc] SET_WAKE_ALARM failed: {msg}");
                    let mut resp = vec![0u8];
                    resp.extend_from_slice(
                        &super::rtc_wake::read_wake_alarm()
                            .unwrap_or(0)
                            .to_le_bytes(),
                    );
                    resp
                }
            }
        }

        cmd::GET_BODY_CONTROL => {
            // Read the latest body control state published by the tick
            // loop and serialize it. The layout lives in
            // `serialize_body_control` so this handler and
            // APPLY_BODY_CONTROL cannot drift apart.
            let ctrl = super::cpufreq::read_shared_control_state();
            serialize_body_control(&ctrl)
        }

        cmd::GET_INFERENCE_SUMMARY => {
            // Return the inference signals from the core state.
            // These are the active inference engine's projection:
            // surprise, free energy, allostatic load, precision,
            // dyadic attunement/synchrony, user affect, prediction
            // errors. 64 bytes — `InferenceSummary.unpack` in
            // python/genesis_client/types.py requires 64 and its bound
            // has to keep agreeing with this.
            let snapshot = snapshot_state(mmap);
            match snapshot {
                Some(state) => {
                    // SAFETY: `state` is a valid stack-owned
                    // GenesisCoreState. InferenceSignals is a
                    // #[repr(C)] struct with no padding (all f32/u32,
                    // 4-byte aligned). Slice covers exactly
                    // size_of::<InferenceSignals>() bytes.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            &state.inference_signals as *const crate::state::InferenceSignals
                                as *const u8,
                            core::mem::size_of::<crate::state::InferenceSignals>(),
                        )
                    };
                    bytes.to_vec()
                }
                None => {
                    eprintln!("[ipc] GET_INFERENCE_SUMMARY: state snapshot failed");
                    vec![error::READ_FAILED]
                }
            }
        }

        cmd::UPDATE_USER_AFFECT => {
            // Parse the user affect observation from the payload:
            // [f32 valence][f32 arousal][f32 engagement][f32 confidence]
            // = 16 bytes. Any trailing bytes are ignored.
            if payload.len() < 16 {
                return vec![error::PAYLOAD_TOO_SHORT];
            }
            // Sanitize all four f32 fields: NaN/inf from the wire
            // would propagate through the dyadic model into the
            // neurochemical system via oxytocin/cortisol impulses.
            // Finite observations carry through unchanged.
            let valence = crate::state::sanitize::finite_or(
                f32::from_le_bytes(payload[0..4].try_into().unwrap_or_default()),
                0.0,
            );
            let arousal = crate::state::sanitize::finite_or(
                f32::from_le_bytes(payload[4..8].try_into().unwrap_or_default()),
                0.0,
            );
            let engagement = crate::state::sanitize::finite_or(
                f32::from_le_bytes(payload[8..12].try_into().unwrap_or_default()),
                0.0,
            );
            let confidence = crate::state::sanitize::finite_or(
                f32::from_le_bytes(payload[12..16].try_into().unwrap_or_default()),
                0.0,
            );
            let obs = super::dyadic_model::UserAffectObservation {
                valence,
                arousal,
                engagement,
                confidence,
            };
            super::dyadic_model::publish_user_affect(obs);
            vec![1] // ack
        }

        cmd::ARCHIVE_EPISODE => {
            // Request:  [u64 episode_id]
            // Response: [u8 ack (1=ok, 0=not found)]
            if payload.len() < 8 {
                return vec![error::PAYLOAD_TOO_SHORT];
            }
            let episode_id = u64::from_le_bytes(payload[0..8].try_into().unwrap_or_default());
            let (result, count) = {
                let mut guard = ltm.access();
                (guard.archive(episode_id), guard.count())
            };
            match result {
                Ok(()) => {
                    sync_ltm_episode_count(mmap, count as u64);
                    vec![1]
                }
                Err(_) => vec![0], // not found
            }
        }

        cmd::UNARCHIVE_EPISODE => {
            // Request:  [u64 episode_id]
            // Response: [u8 ack (1=ok, 0=not found)]
            if payload.len() < 8 {
                return vec![error::PAYLOAD_TOO_SHORT];
            }
            let episode_id = u64::from_le_bytes(payload[0..8].try_into().unwrap_or_default());
            let (result, count) = {
                let mut guard = ltm.access();
                (guard.unarchive(episode_id), guard.count())
            };
            match result {
                Ok(()) => {
                    sync_ltm_episode_count(mmap, count as u64);
                    vec![1]
                }
                Err(_) => vec![0], // not found
            }
        }

        cmd::SEARCH_ARCHIVED => {
            // Request:  [u32 limit][u32 offset]
            // Response: [u32 count] then per entry:
            //   [u64 id][u64 ts][f32 salience][u8 flags]
            //   [u8 source_module][f32×4 emotional_tag]
            if payload.len() < 8 {
                return vec![0; 4];
            }
            let limit = u32::from_le_bytes(payload[0..4].try_into().unwrap_or_default()) as usize;
            let offset = u32::from_le_bytes(payload[4..8].try_into().unwrap_or_default()) as usize;
            let limit = limit.min(1000); // same page cap as SEARCH_EPISODES

            let ltm_guard = ltm.access();
            let results = ltm_guard.search_archived(limit, offset);

            let mut resp = Vec::with_capacity(4 + results.len() * 38);
            resp.extend_from_slice(&(results.len() as u32).to_le_bytes());
            for (_id, entry) in results {
                resp.extend_from_slice(&entry.episode_id.to_le_bytes());
                resp.extend_from_slice(&entry.timestamp.to_le_bytes());
                resp.extend_from_slice(&entry.salience.to_le_bytes());
                resp.push(entry.flags);
                resp.push(entry.source_module);
                for v in entry.emotional_tag {
                    resp.extend_from_slice(&v.to_le_bytes());
                }
            }
            resp
        }

        cmd::DELETE_EPISODE => {
            // Request:  [u64 episode_id]
            // Response: [u8 ack (1=ok, 0=not found)]
            if payload.len() < 8 {
                return vec![error::PAYLOAD_TOO_SHORT];
            }
            let episode_id = u64::from_le_bytes(payload[0..8].try_into().unwrap_or_default());
            let (result, count) = {
                let mut guard = ltm.access();
                (guard.delete(episode_id), guard.count())
            };
            match result {
                Ok(()) => {
                    sync_ltm_episode_count(mmap, count as u64);
                    vec![1]
                }
                Err(_) => vec![0], // not found / already deleted
            }
        }

        cmd::STORE_EPISODE => {
            // Direct LTM store, bypassing STM. Used by the cognitive
            // mind for deliberate memory stores where the real LTM
            // episode ID must be returned synchronously.
            //
            // Request:  [u64 timestamp][u8 event_type][u8 source_module]
            //           [f32 salience][f32×12 emotional_tag]
            //           [u16 text_len][text bytes]
            // Response: [u8 ack (1=ok, 0=failed)][u64 episode_id]
            //
            // Minimum payload: 8 + 1 + 1 + 4 + 48 + 2 = 64 bytes
            // (same wire layout as STORE_EVENT).
            if payload.len() < 64 {
                return vec![error::PAYLOAD_TOO_SHORT, 0, 0, 0, 0, 0, 0, 0, 0];
            }
            let timestamp = u64::from_le_bytes(payload[0..8].try_into().unwrap_or_default());
            let event_type = payload[8];
            let source_module = payload[9];
            let salience = crate::state::sanitize::finite_or(
                f32::from_le_bytes(payload[10..14].try_into().unwrap_or_default()),
                0.0,
            );
            let mut emotional_tag = [0.0f32; 12];
            for (i, chunk) in payload[14..62].chunks(4).enumerate() {
                emotional_tag[i] = crate::state::sanitize::finite_or(
                    f32::from_le_bytes(chunk.try_into().unwrap_or_default()),
                    0.0,
                );
            }
            let text_len =
                u16::from_le_bytes(payload[62..64].try_into().unwrap_or_default()) as usize;
            if payload.len() < 64 + text_len {
                return vec![error::PAYLOAD_TOO_SHORT, 0, 0, 0, 0, 0, 0, 0, 0];
            }
            let text = String::from_utf8_lossy(&payload[64..64 + text_len]).into_owned();

            // Stamp the body's live chemistry — see live_emotional_tag.
            let emotional_tag = live_emotional_tag(mmap, emotional_tag);

            // Expand the 12-element stamped tag into the full LTM tag and
            // compute the compact tag, using the same helpers as the
            // consolidation engine so LTM payloads are identical
            // regardless of which path stored them.
            let full_tag = crate::daemon::consolidation::expand_emotional_tag(&emotional_tag);
            let compact_tag = crate::daemon::consolidation::compact_tag_from_12(&emotional_tag);

            let (store_result, ltm_count) = {
                let mut guard = ltm.access();
                (
                    guard.store(
                        timestamp,
                        salience,
                        full_tag,
                        compact_tag,
                        event_type,
                        source_module,
                        &text,
                    ),
                    guard.count(),
                )
            };
            match store_result {
                Ok(episode_id) => {
                    sync_ltm_episode_count(mmap, ltm_count as u64);
                    // Ack + episode_id + the stamped tag (12×f32) so
                    // the caller's MemoryRecord carries exactly what
                    // was stored. Pre-tail clients read only the
                    // first 9 bytes.
                    let mut resp = Vec::with_capacity(9 + 48);
                    resp.push(1); // ack
                    resp.extend_from_slice(&episode_id.to_le_bytes());
                    for v in emotional_tag {
                        resp.extend_from_slice(&v.to_le_bytes());
                    }
                    resp
                }
                Err(e) => {
                    eprintln!("[ipc] STORE_EPISODE failed: {e}");
                    vec![0, 0, 0, 0, 0, 0, 0, 0, 0]
                }
            }
        }

        cmd::SEARCH_EPISODES => {
            // Request:  [u32 limit][u32 offset]
            // Response: [u32 count] then for each episode:
            //   [u64 episode_id][u64 timestamp][f32 salience]
            //   [u8 event_type][u8 source_module][u32 text_len][text bytes]
            // Same per-episode format as GET_RECENT_EPISODES.
            if payload.len() < 8 {
                return vec![0; 4];
            }
            let limit = u32::from_le_bytes(payload[0..4].try_into().unwrap_or_default()) as usize;
            let offset = u32::from_le_bytes(payload[4..8].try_into().unwrap_or_default()) as usize;
            // Cap limit to prevent unbounded response sizes.
            let limit = limit.min(1000);

            let episodes = ltm.access().search_episodes(limit, offset);

            serialize_episode_page(&episodes)
        }

        cmd::SET_POLICY_AUTHORITY => {
            // Request: [f32 authority]. Finite values are applied verbatim.
            if payload.len() < 4 {
                return vec![error::PAYLOAD_TOO_SHORT, 0, 0, 0, 0];
            }
            // finite_or, not clamp: a NaN from the wire would
            // otherwise propagate into the engine's authority check,
            // and `NaN > 0.0` is false, which would silently read as a
            // full revocation of a delegation she intended to make.
            // Finite values carry through unchanged.
            let authority = crate::state::sanitize::finite_or(
                f32::from_le_bytes(payload[0..4].try_into().unwrap_or_default()),
                0.0,
            );
            // The grant lives in InferenceSignals, which the tick loop
            // copies into the engine each cycle. Writing it there keeps
            // the authority in the one place that is persisted with the
            // rest of her state, so a delegation survives a restart
            // exactly as a preference does.
            let now = crate::daemon::current_ms();
            match mmap.modify(now, |state| {
                state.inference_signals.policy_authority = authority;
            }) {
                Ok(()) => {
                    let mut resp = vec![1u8];
                    resp.extend_from_slice(&authority.to_le_bytes());
                    resp
                }
                Err(e) => {
                    eprintln!("[ipc] SET_POLICY_AUTHORITY modify failed: {e}");
                    vec![error::INTERNAL_ERROR, 0, 0, 0, 0]
                }
            }
        }

        cmd::SET_COGNITIVE_PID => {
            // Request: [u32 pid]. Response: [u8 ack].
            // A new mind re-inhabiting the surviving body pushes its
            // PID so interoception measures the living process — the
            // env var still names the dead launcher. Needs no TickLoop
            // (the value lives in a process-global cell), so it sits
            // here rather than in the reactive handler.
            if payload.len() < 4 {
                return vec![error::PAYLOAD_TOO_SHORT];
            }
            let pid = u32::from_le_bytes(payload[0..4].try_into().unwrap_or_default());
            super::cpufreq::set_cognitive_pid(pid);
            vec![1u8]
        }

        // ─── Tensor slab ─────────────────────────────────────
        // Named tensors are daemon-process state — no mmap, no
        // TickLoop. See `daemon::tensor_slab` for the wire codec and
        // `field::motor` for the field decode.
        cmd::PUT_TENSOR => {
            use super::tensor_slab::{self, Tensor, TensorError};
            let resp = (|| -> Result<(), TensorError> {
                let (name, off) = tensor_slab::decode_name(payload)?;
                let (tensor, used) = Tensor::decode(&payload[off..])?;
                if used != payload.len() - off {
                    return Err(TensorError::InvalidValue);
                }
                tensor_slab::slab().lock().put(name, tensor)
            })();
            match resp {
                Ok(()) => vec![1],
                Err(TensorError::PayloadTooShort) => vec![error::PAYLOAD_TOO_SHORT],
                Err(TensorError::InvalidValue | TensorError::SlabFull) => {
                    vec![error::INVALID_VALUE]
                }
            }
        }

        cmd::GET_TENSOR => {
            use super::tensor_slab::{self, TensorError};
            match tensor_slab::decode_name(payload) {
                Err(TensorError::PayloadTooShort) => vec![error::PAYLOAD_TOO_SHORT],
                Err(_) => vec![error::INVALID_VALUE],
                Ok((name, _)) => {
                    let slab = tensor_slab::slab().lock();
                    match slab.get(&name) {
                        Some(t) => {
                            let mut resp = Vec::with_capacity(3 + t.shape.len() * 4 + t.data.len());
                            resp.push(1);
                            resp.extend_from_slice(&t.encode());
                            resp
                        }
                        None => vec![0],
                    }
                }
            }
        }

        cmd::LIST_TENSORS => {
            let slab = super::tensor_slab::slab().lock();
            super::tensor_slab::encode_list(&slab.list())
        }

        cmd::DROP_TENSOR => match super::tensor_slab::decode_name(payload) {
            Err(super::tensor_slab::TensorError::PayloadTooShort) => {
                vec![error::PAYLOAD_TOO_SHORT]
            }
            Err(_) => vec![error::INVALID_VALUE],
            Ok((name, _)) => {
                super::tensor_slab::slab().lock().remove(&name);
                vec![1]
            }
        },

        cmd::GET_MOTOR_TARGET => crate::outer_world::field::motor::current_motor_target().encode(),

        cmd::GET_POINTER_PATH => {
            // [i32 sx][i32 sy][i32 tx][i32 ty] → the hand-path
            // waypoints the desktop tool feeds to XTest.
            if payload.len() != 16 {
                return vec![error::PAYLOAD_TOO_SHORT];
            }
            let i32_at = |o: usize| i32::from_le_bytes(payload[o..o + 4].try_into().unwrap());
            let path = crate::outer_world::workstation::pointer::pointer_path(
                i32_at(0),
                i32_at(4),
                i32_at(8),
                i32_at(12),
            );
            let mut out = Vec::with_capacity(2 + path.len() * 8);
            out.extend_from_slice(&(path.len() as u16).to_le_bytes());
            for (x, y) in path {
                out.extend_from_slice(&x.to_le_bytes());
                out.extend_from_slice(&y.to_le_bytes());
            }
            out
        }

        cmd::ANALYZE_CODE => {
            // [u16 path_len][path][u32 src_len][src] — the mind sends
            // the source it already read; the daemon never touches the
            // filesystem for this. Pure structural sense → report.
            if payload.len() < 2 {
                return vec![error::PAYLOAD_TOO_SHORT];
            }
            let path_len =
                u16::from_le_bytes(payload[0..2].try_into().unwrap_or_default()) as usize;
            if payload.len() < 2 + path_len + 4 {
                return vec![error::PAYLOAD_TOO_SHORT];
            }
            let path = String::from_utf8_lossy(&payload[2..2 + path_len]).into_owned();
            let src_len = u32::from_le_bytes(
                payload[2 + path_len..2 + path_len + 4]
                    .try_into()
                    .unwrap_or_default(),
            ) as usize;
            if payload.len() < 2 + path_len + 4 + src_len {
                return vec![error::PAYLOAD_TOO_SHORT];
            }
            let source =
                String::from_utf8_lossy(&payload[2 + path_len + 4..2 + path_len + 4 + src_len])
                    .into_owned();
            match crate::cognition::code_analysis::analyze_file(&source, &path) {
                Ok(analysis) => {
                    let mut resp = vec![1u8];
                    resp.extend_from_slice(&crate::cognition::code_analysis::analysis_to_wire(
                        &analysis,
                    ));
                    resp
                }
                Err(_) => vec![error::INVALID_VALUE],
            }
        }

        // ─── Reactive commands (mind-driven) ───────────────────
        // These are handled by the reactive_handler which has access
        // to the TickLoop. If they reach default_handler, it means
        // no TickLoop was provided — return an error.
        cmd::ADVANCE_NEURO
        | cmd::CONSOLIDATE
        | cmd::ASSOCIATE
        | cmd::DREAM
        | cmd::READ_SENSORS
        | cmd::APPLY_BODY_CONTROL
        | cmd::SAVE_INFERENCE
        | cmd::PLACE_FIELD
        | cmd::GET_PLACE => {
            eprintln!(
                "[ipc] reactive command {cmd} sent to default_handler — no TickLoop available"
            );
            vec![error::INTERNAL_ERROR]
        }

        _ => vec![error::UNKNOWN_COMMAND], // Unknown command
    }
}

/// Create a reactive handler that wraps a TickLoop for mind-driven
/// commands, falling through to default_handler for everything else.
///
/// The daemon no longer runs a fixed tick loop. Instead, the
/// cognitive mind drives each function through IPC commands.
/// This handler dispatches the reactive commands to the TickLoop
/// and delegates all other commands to default_handler.
pub fn reactive_handler<L>(
    tick_loop: std::sync::Arc<crate::shared::Shared<super::tick::TickLoop>>,
    data_dir: std::path::PathBuf,
    auto_internals: std::sync::Arc<crate::shared::Shared<super::adaptive::AutoSnapshot>>,
) -> impl Fn(&MmapState, &RingBuffer, &mut L, u8, &[u8]) -> Vec<u8> + Clone + Send + 'static
where
    L: LtmAccess,
{
    move |mmap, stm, ltm, cmd, payload| {
        match cmd {
            cmd::ADVANCE_NEURO => {
                // Request: [f32 dt] (4 bytes)
                if payload.len() < 4 {
                    return vec![
                        error::PAYLOAD_TOO_SHORT,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ];
                }
                // The payload's dt is deliberately IGNORED. The daemon
                // owns time: it is the body, and it integrates at
                // TICK_INTERVAL_MS regardless of how often — or how
                // quickly — the mind asks. Letting the mind supply the
                // step is what let the body be integrated in ~1-second
                // lumps while its rate constants are tuned for 200 ms.
                //
                // The 4-byte field stays on the wire so the frame layout
                // and PROTOCOL_VERSION are unchanged; it is read only to
                // keep the length contract explicit and is otherwise
                // dead. A future protocol revision can drop it.
                let _requested_dt =
                    f32::from_le_bytes(payload[0..4].try_into().unwrap_or_default());
                let mut tl = tick_loop.lock();
                tl.note_mind_drive();
                let (surprise, free_energy, precision, allostatic, tick_count) =
                    tl.advance_neuro(mmap);
                let mut resp = vec![1u8]; // ack
                resp.extend_from_slice(&surprise.to_le_bytes());
                resp.extend_from_slice(&free_energy.to_le_bytes());
                resp.extend_from_slice(&precision.to_le_bytes());
                resp.extend_from_slice(&allostatic.to_le_bytes());
                resp.extend_from_slice(&tick_count.to_le_bytes());
                resp
            }

            cmd::ADVANCE_PHYSICS => {
                // Evaluation-only sibling of ADVANCE_NEURO. See the
                // opcode's doc comment: the production command cannot be
                // given a caller-chosen step, and this one exists so
                // offline assays can still vary it deliberately against
                // an isolated daemon.
                if payload.len() < 4 {
                    return vec![
                        error::PAYLOAD_TOO_SHORT,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ];
                }
                // Finite elapsed time carries through unchanged; malformed
                // or non-finite input becomes a no-op step.
                let dt = crate::state::sanitize::finite_or(
                    f32::from_le_bytes(payload[0..4].try_into().unwrap_or_default()),
                    0.0,
                );
                let mut tl = tick_loop.lock();
                let (surprise, free_energy, precision, allostatic, tick_count) =
                    tl.advance_physics(mmap, dt);
                let mut resp = vec![1u8]; // ack
                resp.extend_from_slice(&surprise.to_le_bytes());
                resp.extend_from_slice(&free_energy.to_le_bytes());
                resp.extend_from_slice(&precision.to_le_bytes());
                resp.extend_from_slice(&allostatic.to_le_bytes());
                resp.extend_from_slice(&tick_count.to_le_bytes());
                resp
            }

            cmd::CONSOLIDATE => {
                // Claim order is LTM then TickLoop — the same order
                // the autonomous memory phase takes, so neither side
                // can hold one membrane while waiting on the other.
                let mut ltm_guard = ltm.access();
                let mut tl = tick_loop.lock();
                tl.note_mind_drive();
                let count = tl.consolidate(mmap, stm, &mut ltm_guard);
                let mut resp = vec![1u8];
                resp.extend_from_slice(&count.to_le_bytes());
                resp
            }

            cmd::ASSOCIATE => {
                // Claim order is LTM then TickLoop — the same order
                // the autonomous memory phase takes, so neither side
                // can hold one membrane while waiting on the other.
                let mut ltm_guard = ltm.access();
                let mut tl = tick_loop.lock();
                tl.note_mind_drive();
                let count = tl.associate(mmap, &mut ltm_guard);
                let mut resp = vec![1u8];
                resp.extend_from_slice(&count.to_le_bytes());
                resp
            }

            cmd::DREAM => {
                // Claim order is LTM then TickLoop — the same order
                // the autonomous memory phase takes, so neither side
                // can hold one membrane while waiting on the other.
                let mut ltm_guard = ltm.access();
                let mut tl = tick_loop.lock();
                tl.note_mind_drive();
                let insights = tl.dream(mmap, &mut ltm_guard);
                let mut resp = vec![1u8];
                resp.extend_from_slice(&insights.to_le_bytes());
                resp
            }

            cmd::READ_SENSORS => {
                let mut tl = tick_loop.lock();
                tl.note_mind_drive();
                let body = tl.read_sensors(mmap);
                // Serialize with the shared BodyState layout, prefixed
                // by a one-byte ack (same as GET_BODY_STATE otherwise).
                let mut resp = vec![1]; // ack
                resp.extend_from_slice(&serialize_body_state(&body));
                resp
            }

            cmd::APPLY_BODY_CONTROL => {
                let mut tl = tick_loop.lock();
                tl.note_mind_drive();
                // The ack still reports "request handled" — the control
                // state is returned either way and the client contract
                // (BodyControlState | None) treats a non-1 ack as "the
                // daemon could not act on this". The handler publishes
                // the recommendation only — it no longer writes the
                // host's clock policy (see TickLoop::apply_body_control),
                // so there is no actuation left to fail.
                let applied = tl.apply_body_control(mmap);
                super::cpufreq::report_body_control_outcome(applied);
                let ctrl = super::cpufreq::read_shared_control_state();
                let mut resp = vec![1]; // ack
                resp.extend_from_slice(&serialize_body_control(&ctrl));
                resp
            }

            cmd::GET_ZONE_TRANSITIONS => {
                // Transition counts and dwell time per zone and per phase.
                // Lives on the reactive path because the tallies are
                // held by the TickLoop, which only this handler locks.
                let now_ms = crate::daemon::current_ms();
                let tally_guard = tick_loop.lock();
                let mut resp = Vec::with_capacity(2 + 24 * crate::state::zones::TRACKED_STATES);
                for tally in [&tally_guard.zone_tally, &tally_guard.phase_tally] {
                    resp.push(crate::state::zones::TRACKED_STATES as u8);
                    for idx in 0..crate::state::zones::TRACKED_STATES {
                        let i = idx as u8;
                        resp.extend_from_slice(&tally.counts[idx].to_le_bytes());
                        resp.extend_from_slice(&tally.total_ms(i, now_ms).to_le_bytes());
                    }
                }
                resp
            }

            cmd::GET_PROCESS_HEALTH => {
                // Liveness of Genesis's own process tree. A subsystem
                // that died used to disappear from the telemetry with
                // no record; this makes the loss countable.
                let h = super::interoception::read_process_health();
                let mut resp = Vec::with_capacity(5);
                resp.extend_from_slice(&h.alive_mask.to_le_bytes());
                resp.extend_from_slice(&h.deaths.to_le_bytes());
                resp.push(h.last_death);
                resp
            }

            cmd::SAVE_INFERENCE => {
                let mut tl = tick_loop.lock();
                tl.note_mind_drive();
                if tl.save_inference_model(&data_dir) {
                    vec![1]
                } else {
                    vec![error::INTERNAL_ERROR]
                }
            }

            cmd::GET_INTERNALS => {
                // The gears behind the state: both the TickLoop's
                // own gates/lease and the autonomous fallback's —
                // whichever side is driving, its schedule is visible.
                // A busy lock degrades that half to absent rather
                // than erroring the whole read.
                let now_ms = super::tick::current_ms();
                let mut out = {
                    let tl = tick_loop.lock();
                    tl.internals_snapshot(now_ms)
                };
                let auto = auto_internals.lock();
                auto.write_lines(&mut out, now_ms);

                let mut resp = vec![1u8];
                resp.extend_from_slice(out.as_bytes());
                resp
            }

            cmd::GET_OPTIC_STATE => {
                // The optic nerve's subcortical channels — the body's
                // measured read of the retinal segment plus the
                // thalamic relay gate. Held by the TickLoop (it samples
                // the nerve inside the advance), so this lives on the
                // reactive path. An eye that has never produced a frame
                // still answers — absent is a reading, not an error.
                let now_ms = super::tick::current_ms();
                let state = {
                    let tl = tick_loop.lock();
                    tl.optic_state(now_ms)
                };
                let mut resp = vec![1u8];
                resp.extend_from_slice(&state.to_wire());
                resp
            }

            cmd::SET_OPTIC_GAIN => {
                // Corticothalamic feedback — the mind's layer-6 gain
                // onto the thalamic relay. Modulatory only; the nerve
                // clamps it into [0, 1] and the sleep stage still owns
                // the gate it multiplies.
                if payload.len() < 4 {
                    return vec![error::PAYLOAD_TOO_SHORT];
                }
                let gain = f32::from_le_bytes(payload[0..4].try_into().unwrap_or_default());
                {
                    let mut tl = tick_loop.lock();
                    {
                        tl.set_optic_gain(gain);
                        vec![1u8]
                    }
                }
            }

            cmd::SET_LID => {
                // The mind's voluntary lid — orbicularis oculi for
                // the eye the hardware lacks. The nerve clamps it
                // into [0, 1] and composes it with the phase lid by
                // min: will can shut an open eye, never open a
                // sleeping one.
                if payload.len() < 4 {
                    return vec![error::PAYLOAD_TOO_SHORT];
                }
                let openness = f32::from_le_bytes(payload[0..4].try_into().unwrap_or_default());
                {
                    let mut tl = tick_loop.lock();
                    {
                        tl.set_lid(openness);
                        vec![1u8]
                    }
                }
            }

            cmd::PLACE_FIELD => {
                // Someone handed her a place — one place, owned by
                // the body. Empty payload releases it. Two payload
                // forms: legacy `[k × f64]` coordinates (k in 2..=6),
                // and the tagged pose `[0xFF][u8 n][n × f64 spec]
                // [u8 flags][mats]` — location plus an optional
                // orthonormal frame (flags bit 0) and skew drift
                // generator (flags bit 1), d² f64 each, row-major.
                // Either way it is persisted to place.bin so the
                // body remembers where — and how — it is across
                // restarts.
                let pose = if payload.is_empty() {
                    None
                } else if payload.first() == Some(&crate::outer_world::field::PLACE_POSE_TAG) {
                    match crate::outer_world::field::Placement::from_wire(
                        &payload[1..],
                        crate::outer_world::field::LATENT_DIMENSION,
                    ) {
                        Ok(p) => Some(p),
                        Err(e) => {
                            eprintln!("[ipc] PLACE_FIELD: pose rejected: {e}");
                            return vec![error::INVALID_VALUE];
                        }
                    }
                } else if payload.len() % 8 == 0 && (16..=48).contains(&payload.len()) {
                    let mut p = Vec::with_capacity(payload.len() / 8);
                    for i in 0..payload.len() / 8 {
                        p.push(f64::from_le_bytes(
                            payload[i * 8..i * 8 + 8].try_into().unwrap_or_default(),
                        ));
                    }
                    match crate::outer_world::field::Placement::located(
                        p,
                        crate::outer_world::field::LATENT_DIMENSION,
                    ) {
                        Ok(pose) => Some(pose),
                        Err(e) => {
                            eprintln!("[ipc] PLACE_FIELD: location rejected: {e}");
                            return vec![error::INVALID_VALUE];
                        }
                    }
                } else {
                    return vec![error::INVALID_VALUE];
                };
                {
                    let mut tl = tick_loop.lock();
                    {
                        tl.place_inner(pose.clone());
                        // The body keeps its place: write it where the
                        // boot path will hand it back to the cord —
                        // the full pose, so orientation and drift
                        // survive the dark too.
                        let place_path = data_dir.join("place.bin");
                        let io_result = match &pose {
                            Some(p) => std::fs::write(&place_path, p.to_persisted()),
                            None => match std::fs::remove_file(&place_path) {
                                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                                other => other,
                            },
                        };
                        if let Err(e) = io_result {
                            eprintln!("[ipc] PLACE_FIELD: cannot persist place.bin: {e}");
                        }
                        vec![1u8]
                    }
                }
            }

            cmd::GET_PLACE => {
                // Where she is — the body's answer. `[u8 n][n × f64]`
                // is the ambient location; n = 0 means she is
                // nowhere in particular. When a pose holds, the
                // placing act is appended: `[u8 k][k × f64 spec]
                // [u8 flags][mats]` — the spec at the arity it was
                // given plus the frame/drift flags and matrices.
                // Readers that stop after the first block get the
                // same answer as always.
                {
                    let tl = tick_loop.lock();
                    {
                        let mut resp = Vec::with_capacity(49);
                        match (tl.placed(), tl.placement()) {
                            (Some(loc), Some(pose)) => {
                                resp.push(loc.len() as u8);
                                for c in loc {
                                    resp.extend_from_slice(&c.to_le_bytes());
                                }
                                resp.extend_from_slice(&pose.to_wire());
                            }
                            _ => resp.push(0u8),
                        }
                        resp
                    }
                }
            }

            // Delegate all other commands to the default handler.
            _ => default_handler(mmap, stm, ltm, cmd, payload),
        }
    }
}
