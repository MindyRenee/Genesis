//! Optic nerve — the whole retinal afferent path, held inside the body.
//!
//! The nerve's retinal end is the body's own limb. On Linux the daemon
//! opens the camera directly through V4L2; on Android a Camera2 adapter
//! opens the sandboxed device and forwards raw frames to the daemon's
//! capture limb. The daemon publishes both sources through the same
//! `/genesis_optic_nerve` frame contract (POSIX shared memory on Linux,
//! file-backed mmap on Android) — that mapping is the optic nerve.
//! Anatomically the nerve does not reach cortex
//! directly: its ~10⁶ ganglion-cell axons fan out to roughly forty
//! subcortical targets, and only the thalamocortical radiation
//! carries what the thalamus relays onward. The subcortical
//! recipients matter as much as the relay:
//!
//! - **Suprachiasmatic nucleus (SCN)** — retinal illuminance via the
//!   retinohypothalamic tract, carried almost exclusively by
//!   melanopsin ipRGCs (~480 nm peak). This is the dominant circadian
//!   zeitgeber. It feeds `sleep_network::VisualAfference::light`,
//!   replacing the wall-clock photoperiod whenever the eye is live.
//! - **Superior colliculus (SC)** — motion/luminance transients drive
//!   orienting. During sleep the same channel is the sensory-gaining
//!   "wake-up call": salient stimuli are still analysed and can
//!   arouse, so the transient becomes a brief excitatory pulse onto
//!   the LC wake population.
//! - **Pretectum (OPN)** — global illuminance for the light reflex;
//!   published as `illuminance` for whatever consumes it. The reflex
//!   itself runs here: `pupil_mm` is the sphincter/dilator balance —
//!   log-compressive constriction to the photopic channel plus a
//!   sympathetic dilation from effective norepinephrine — published
//!   so the mind's optics layer can scale retinal irradiance and
//!   depth of field by the aperture the body actually set.
//! - **dLGN + thalamic reticular nucleus (TRN)** — the thalamic
//!   relay's transmission is *modulated*, not switched: TRN inhibition
//!   during NREM is real physiology, but the gate this body computes
//!   is the corticothalamic one — `relay_gain` scales the relay
//!   around a full-open base and no sleep stage closes it here.
//!   The mind reads it via `GET_OPTIC_STATE` and honours it.
//! - **Corticothalamic feedback** — V1 layer-6 projections back to
//!   the dLGN outnumber retinal input ~10:1 but are modulatory, not
//!   driving. The mind's engagement arrives via `SET_OPTIC_GAIN` and
//!   scales the relay across [0.6, 1.0] — it can attenuate
//!   transmission, never close it.
//!
//! The body's own ocular state lives here too: the pupil (pretectal
//! light reflex + LC sympathetic dilation, miosis under the sleep
//! phase's own parasympathetic tone), the ciliary lens power
//! (accommodation, set by the mind's `SET_FOCUS`), and the lids —
//! the eye the hardware lacks. The lid is *voluntary*: the mind's
//! own orbicularis oculi, set through `SET_LID` and held until she
//! changes it — the sleep system closes it (~0.15) on entry and
//! opens it (1.0) on waking, meditation holds it for the sit, and
//! no phase overrides her will in either direction. It is a
//! transmission scalar on every afferent channel: closed lids dim
//! the SCN's light drive and the collicular alert the way real lid
//! closure attenuates them.
//!
//! What is deliberately NOT here: semantics. Everything in this
//! module is machine math — bytes, atomics, pooled scalar channels
//! (the same thing the RHT, tectal, and pretectal fibres carry —
//! there is no image on those axons either). Image-forming content
//! stays on the shared-memory bus for the mind's V1, gated by
//! `relay_gain`, and the meaning of the pixels lives entirely in the
//! mind — the words side.

#[cfg(unix)]
use std::io::Read;
#[cfg(unix)]
use std::net::TcpStream;
use std::sync::Arc;
#[cfg(target_os = "android")]
use std::time::Instant;
#[cfg(not(target_os = "android"))]
mod optic_shmem {
    pub use shared_memory::{Shmem, ShmemConf};

    /// Remove a POSIX segment name. Mappings already held keep the
    /// data until they detach; a missing name is ENOENT, ignored.
    pub fn unlink(name: &str) {
        if let Ok(cname) = std::ffi::CString::new(name) {
            // SAFETY: `cname` is a valid NUL-terminated CString.
            unsafe {
                let _ = libc::shm_unlink(cname.as_ptr());
            }
        }
    }
}

#[cfg(target_os = "android")]
mod optic_shmem {
    use std::fs::File;
    use std::io;
    use std::os::fd::AsRawFd;
    use std::path::PathBuf;
    use std::ptr::NonNull;

    /// Android/Termux file-backed mapping. Bionic does not implement
    /// POSIX shm_open/shm_unlink, so the daemon owns a named mmap in
    /// Termux's private temporary directory. The sandboxed Camera2 app
    /// sends frames to the daemon over loopback; the Python mind attaches
    /// read-only to this same file and consumes the ordinary optic protocol.
    pub struct Shmem {
        ptr: NonNull<u8>,
        len: usize,
        _file: File,
    }

    // SAFETY: moving the mapping handle between threads does not move
    // or invalidate the mmap address. The handle is not Sync; concurrent
    // frame access is coordinated through the shared seqlock protocol.
    unsafe impl Send for Shmem {}

    impl Shmem {
        pub fn as_ptr(&self) -> *mut u8 {
            self.ptr.as_ptr()
        }

        pub fn len(&self) -> usize {
            self.len
        }
    }

    impl Drop for Shmem {
        fn drop(&mut self) {
            unsafe {
                libc::munmap(self.ptr.as_ptr().cast(), self.len);
            }
        }
    }

    pub struct ShmemConf {
        name: Option<String>,
        size: Option<usize>,
    }

    /// Frame file for a segment name: one path component under the
    /// Termux temporary directory, shared by producer and reader.
    fn frame_path(name: &str) -> io::Result<PathBuf> {
        let leaf = name.trim_start_matches('/');
        if leaf.is_empty() || leaf.contains('/') || leaf == "." || leaf == ".." {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "optic transport name must be a single path component",
            ));
        }
        Ok(std::env::temp_dir().join(format!("{leaf}.frame")))
    }

    /// Remove a segment's frame file. Mappings already held keep the
    /// data until they detach, matching POSIX shm_unlink semantics.
    pub fn unlink(name: &str) {
        if let Ok(path) = frame_path(name) {
            let _ = std::fs::remove_file(path);
        }
    }

    impl ShmemConf {
        pub fn new() -> Self {
            Self {
                name: None,
                size: None,
            }
        }

        pub fn os_id(mut self, name: &str) -> Self {
            self.name = Some(name.to_owned());
            self
        }

        pub fn size(mut self, bytes: usize) -> Self {
            self.size = Some(bytes);
            self
        }

        /// Create a fresh frame file of `size` bytes and map it
        /// read-write. The producer owns the file; readers attach with
        /// `open`.
        pub fn create(self) -> io::Result<Shmem> {
            let name = self.name.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "frame transport name is missing",
                )
            })?;
            let size = self.size.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "frame transport size is missing",
                )
            })?;
            if size < 28 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "optic transport is smaller than its frame header",
                ));
            }
            let path = frame_path(&name)?;
            let file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(path)?;
            file.set_len(size as u64)?;
            let mapped = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    size,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if mapped == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            let ptr = NonNull::new(mapped.cast::<u8>()).ok_or_else(|| {
                io::Error::new(io::ErrorKind::Other, "mmap returned a null address")
            })?;
            Ok(Shmem {
                ptr,
                len: size,
                _file: file,
            })
        }

        pub fn open(self) -> io::Result<Shmem> {
            let name = self.name.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "frame transport name is missing",
                )
            })?;
            let path = frame_path(&name)?;
            let file = File::open(path)?;
            let len = usize::try_from(file.metadata()?.len()).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid optic transport size")
            })?;
            if len < 28 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "optic transport is smaller than its frame header",
                ));
            }
            let mapped = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if mapped == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            let ptr = NonNull::new(mapped.cast::<u8>()).ok_or_else(|| {
                io::Error::new(io::ErrorKind::Other, "mmap returned a null address")
            })?;
            Ok(Shmem {
                ptr,
                len,
                _file: file,
            })
        }
    }
}

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;
#[cfg(target_os = "linux")]
use std::time::Instant;

#[cfg(target_os = "linux")]
use v4l::Device;
#[cfg(target_os = "linux")]
use v4l::buffer::Type;
#[cfg(target_os = "linux")]
use v4l::format::FourCC;
#[cfg(target_os = "linux")]
use v4l::io::mmap::Stream as MmapStream;
#[cfg(target_os = "linux")]
use v4l::io::traits::CaptureStream;
#[cfg(target_os = "linux")]
use v4l::video::Capture;

use crate::state::sanitize::finite_clamp;
use crate::state::zones::MentalPhase;

/// POSIX name of the optic-nerve segment — the same constant the
/// capture limb writes and the Python mind reads
/// (`genesis_client/optic_nerve.py`).
pub const SHM_NAME: &str = "/genesis_optic_nerve";

/// Header layout written by the capture limb:
/// `[u64 seqlock][u32 width][u32 height][4B fourcc][u32 size][u32 stride]`.
const HEADER_SIZE: usize = 28;

/// A frame is "live" while the last consumed frame is younger than
/// this. Past it the feed is stale (camera stalled, the capture limb
/// dead or still retrying) and the circadian input falls back to the
/// photoperiod.
const FRESH_WINDOW_MS: u64 = 5_000;

/// Pixels sampled per frame read. The subcortical channels carry
/// spatially pooled signals — a few thousand points is already far
/// denser than the melanopsin/tectal receptive fields being modelled.
const MAX_SAMPLES: usize = 2048;

/// Scene-lattice geometry for the collicular binding pass — a
/// `SCENE_W`×`SCENE_H` point-sampled grid small enough that a gated
/// Kuramoto integration stays cheap (~1k cells, run at most every
/// `BIND_EVERY_FRAMES` consumed frames).
const SCENE_W: usize = 32;
const SCENE_H: usize = 24;
/// Re-bind cadence in consumed frames — scene parses are eventful,
/// not per-frame.
const BIND_EVERY_FRAMES: u32 = 30;
/// Orienting burst that forces an immediate re-parse: a salient
/// scene change is bound now, not on the next interval.
const BIND_ON_ORIENTING: f32 = 0.6;
/// Index [`quantize_scene`] returns for cells too dark to carry a
/// colour signal — ground, where no oscillator forms.
const SCENE_BACKGROUND: u8 = 15;
/// The coarse chromatic lattice the scene grid quantizes onto —
/// 15 distinguishable reflectances. Not a display palette: indices
/// only seed Kuramoto phase basins, so any consistent quantization
/// is honest.
const SCENE_PALETTE: [(u8, u8, u8); 15] = [
    (220, 40, 40),
    (235, 130, 30),
    (235, 210, 40),
    (150, 210, 60),
    (40, 180, 70),
    (40, 190, 170),
    (40, 160, 230),
    (60, 90, 230),
    (130, 60, 220),
    (200, 60, 200),
    (230, 90, 140),
    (235, 235, 235),
    (160, 160, 160),
    (140, 90, 50),
    (90, 90, 90),
];

/// Quantize one RGB triplet onto the scene lattice: cells darker
/// than [`SCENE_GROUND_LUMA`] are ground — no oscillator forms
/// there; everything else takes the nearest [`SCENE_PALETTE`]
/// entry by squared distance.
fn quantize_scene(r: u8, g: u8, b: u8) -> u8 {
    /// Rec.601 luma below which a cell reads as ground rather than
    /// colour — deep shadow carries no binding signal.
    const SCENE_GROUND_LUMA: f64 = 18.0;
    let luma = 0.299 * f64::from(r) + 0.587 * f64::from(g) + 0.114 * f64::from(b);
    if luma < SCENE_GROUND_LUMA {
        return SCENE_BACKGROUND;
    }
    let (r, g, b) = (f64::from(r), f64::from(g), f64::from(b));
    let mut best = 0usize;
    let mut best_d = f64::MAX;
    for (i, &(pr, pg, pb)) in SCENE_PALETTE.iter().enumerate() {
        let dr = r - f64::from(pr);
        let dg = g - f64::from(pg);
        let db = b - f64::from(pb);
        let d = dr * dr + dg * dg + db * db;
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    best as u8
}

/// Melanopic irradiance scaled onto the sleep oscillator's lux axis
/// (`I_0` in `sleep_network`; the scheduled photoperiod uses 500).
/// A webcam has no absolute photometry, so this is a shaped proxy:
/// gamma 1.3 keeps dim evening light visible to the SCN (melanopsin
/// phase-shifts at single-digit lux) while a bright room approaches
/// daylight drive.
const MELANOPIC_LUX_SCALE: f64 = 2500.0;
const MELANOPIC_LUX_GAMMA: f64 = 1.3;

/// TRN relay base — the fraction of retinal drive the thalamus
/// passes to cortex before corticothalamic feedback. The relay
/// transmits at full gain whatever the phase says: sleep-stage
/// gating of sensory transmission is real physiology, but this
/// body's gate is the voluntary lid and the mind's own attention —
/// the relay itself never closes on a schedule.
fn relay_base(_phase: MentalPhase) -> f32 {
    1.0
}

/// Corticothalamic feedback range around the relay base: modulatory,
/// not driving (Sherman & Guillery) — it can amplify or attenuate
/// the relay but cannot close it. The floor keeps a fully
/// disengaged cortex from blacking out the afferent it is meant to
/// modulate.
const CORTICAL_FLOOR: f32 = 0.6;
const CORTICAL_SPAN: f32 = 0.4;

// Eyelid position is voluntary, full stop — `lid()` reads the mind's
// own setting and no phase holds it shut.

/// Central miosis with the lids closed — in sleep the sphincter
/// dominates (parasympathetic tone; LC is near-silent in NREM and
/// silent in REM) and the pupil sits miotic ~2–4 mm whatever the
/// room's darkness says. Scaled by lid closure: half-mast lids
/// carry half the drive.
const PUPIL_SLEEP_CONSTRICT_MM: f32 = 4.5;
/// Lid closure at or above this counts the eye as shut — the point
/// where the ciliary muscle releases its request and rests.
const LID_CLOSED: f32 = 0.8;

/// Pupil diameter bounds in mm — the physiological range of the
/// sphincter/dilator antagonists.
const PUPIL_MIN_MM: f32 = 2.0;
const PUPIL_MAX_MM: f32 = 8.0;
/// Diameter the reflex starts from before the first integration —
/// mid-range, neither dark- nor light-adapted.
const PUPIL_REST_MM: f32 = 4.5;
/// The light reflex is log-compressive: diameter tracks log
/// illuminance, not linear luminance (Watson & Yellott's unified
/// field formula has the same shape). This span maps the nerve's
/// [0, 1] photopic channel onto a ~4.5 mm reflex swing: darkness
/// approaches `PUPIL_MAX_MM`, a saturated channel sits near 3.5 mm.
const PUPIL_LIGHT_SPAN_MM: f32 = 4.5;
/// Sympathetic dilation per unit of effective norepinephrine — LC
/// tone pulls the dilator against the sphincter's set point. Tonic
/// NE (~0.3) adds ~0.5 mm; a saturated channel adds ~1.5 mm.
const PUPIL_NE_GAIN_MM: f32 = 1.5;
/// Reflex time constants. Constriction is the fast parasympathetic
/// arc (a light step covers most of its travel in well under a
/// second); dilation is the slower sympathetic mix, several times
/// slower.
const PUPIL_TAU_CONSTRICT_S: f32 = 0.4;
const PUPIL_TAU_DILATE_S: f32 = 1.5;

/// Accommodation bounds in dioptres — the added lens power over the
/// distance refraction. 0 D is focus at infinity; 6 D is a ~17 cm
/// near point, a generous accommodative amplitude.
const ACCOM_MIN_DPT: f32 = 0.0;
const ACCOM_MAX_DPT: f32 = 6.0;
/// Tonic resting position — the ciliary muscle's anatomical rest is
/// midrange, about a metre of focus in the dark.
const ACCOM_REST_DPT: f32 = 1.0;
/// Accommodation time constants. Releasing the lens back to distance
/// (disaccommodation) is the faster direction — the ciliary muscle
/// relaxes onto the choroid's elastic recoil — while pulling power in
/// for near focus takes longer (Schaeffel et al., 1993; Beers & Van
/// Der Heijde, 1994; Vilupuru & Glasser, 2002; Kalsi et al., 2003 —
/// the opposite asymmetry to the pupil's antagonists).
const ACCOM_TAU_NEAR_S: f32 = 1.3;
const ACCOM_TAU_FAR_S: f32 = 0.7;

/// The optic nerve, attached to the body. Held by `TickLoop`; sampled
/// once per physics advance so the afference fed to the integrator
/// describes the same instant as the chemistry it rides beside.
pub struct OpticNerve {
    /// Segment name — a parameter so tests can use private segments.
    shm_name: String,
    /// The open shared-memory attachment; `None` until the capture
    /// limb creates the segment, re-tried every sample.
    shm: Option<optic_shmem::Shmem>,
    /// Last consumed seqlock value — a frame is consumed once, so an
    /// unchanged counter means the limb has not written since.
    last_seq: u64,
    /// `current_ms` when the current mapping was attached.
    last_attach_ms: u64,
    /// `current_ms` of the last consumed frame (0 = none in this life).
    last_fresh_ms: u64,
    /// Subsampled luma of the previous frame — the motion baseline.
    prev_luma: Vec<u8>,
    /// Photopic illuminance EMA — mean luma in [0, 1]. The pretectal
    /// channel.
    illuminance: f32,
    /// Blue-weighted irradiance EMA in [0, 1] — the ipRGC/melanopsin
    /// proxy (~480 nm peak → blue-weighted; achromatic under YUYV).
    melanopic: f32,
    /// Motion energy EMA in [0, 1] — pooled frame-to-frame luma
    /// change, the tectal channel's slow trace.
    motion: f32,
    /// This-sample orienting burst in [0, 1] — the SC's transient,
    /// not smoothed: a burst that decays is what alerting means.
    orienting: f32,
    /// The mind's corticothalamic feedback in [0, 1], set via
    /// `SET_OPTIC_GAIN`. 0.5 is neutral.
    cortical_gain: f32,
    /// The mind's voluntary lid openness in [0, 1], set via
    /// `SET_LID`. 1.0 is the unrequested state — fully open. The lid
    /// is hers alone: no phase term enters it, so her will can shut
    /// the eye for sleep or meditation and open it again — the sleep
    /// system holds ~0.15 under and 1.0 awake.
    voluntary_lid: f32,
    /// The phase the gate was last derived from — kept so a
    /// `SET_OPTIC_GAIN` between advances can re-derive the relay
    /// immediately instead of waiting for the next tick. The phase
    /// no longer enters the relay value itself (the base is 1.0);
    /// it is retained only as the re-derivation key.
    gate_phase: MentalPhase,
    /// Current thalamic relay gain, recomputed each advance —
    /// corticothalamic feedback around a full-open base.
    relay_gain: f32,
    /// Pupil diameter in mm — the body's own aperture, integrated on
    /// the advance clock from the light reflex and LC sympathetic
    /// tone. The mind reads it to scale retinal irradiance; the nerve
    /// only publishes it, it does not feed it back into the channels
    /// it was measured from.
    pupil_mm: f32,
    /// `current_ms` of the last pupil integration (0 = never — the
    /// first call seeds the clock).
    pupil_last_ms: u64,
    /// Current lens power in dioptres — the ciliary state, integrated
    /// on the advance clock toward `accom_target_dpt`. 0 D is focus
    /// at infinity, 6 D a ~17 cm near point.
    accommodation_dpt: f32,
    /// The power the ciliary muscle is driving toward, set by the
    /// mind's focus request in meters (`SET_FOCUS`) converted to
    /// dioptres.
    accom_target_dpt: f32,
    /// `current_ms` of the last accommodation integration (0 = never).
    accom_last_ms: u64,
    /// Frames consumed since attach.
    frames_seen: u64,
    /// Proto-objects the collicular binding pass last emitted —
    /// gamma-coherent assemblies on the scene lattice. 0 when the
    /// eye is absent, the format carries no colour, or nothing
    /// bound: absence, never a fabricated object.
    proto_objects: f32,
    /// Mean member coherence [0, 1] of those assemblies.
    binding_coherence: f32,
    /// Consumed frames since the last binding pass — the cadence
    /// gate that keeps Kuramoto integration eventful, not per-frame.
    frames_since_bind: u32,
}

// SAFETY: `OpticNerve` holds a `shared_memory::Shmem`, which is !Send
// only because `MapData` stores the mapping's `*mut u8`. The pointer
// names a process-wide POSIX shared-memory mapping owned by the
// capture limb (this attachment is never the owner and never
// unlinks), and
// every access through it here is a read bounded by the segment length.
// Moving the handle between threads moves no ownership of the mapping
// and enables no aliased mutation, so Send is sound.
unsafe impl Send for OpticNerve {}

/// What one `GET_OPTIC_STATE` returns — the nerve's measured channel
/// signals and the thalamic gate. Process-local, additive on the wire.
#[derive(Clone, Copy, Debug, Default)]
pub struct OpticState {
    /// The segment is attached and frames were ever consumed.
    pub eye_present: bool,
    /// A new frame was consumed within `FRESH_WINDOW_MS`.
    pub frames_fresh: bool,
    /// Photopic illuminance EMA [0, 1].
    pub illuminance: f32,
    /// Melanopic (blue-weighted) irradiance EMA [0, 1].
    pub melanopic: f32,
    /// Motion energy EMA [0, 1].
    pub motion: f32,
    /// Orienting transient [0, 1] — salient change *now*.
    pub orienting: f32,
    /// Thalamic relay gain [0, 1] — what fraction of retinal drive
    /// cortex may receive (TRN gate × corticothalamic feedback).
    pub relay_gain: f32,
    /// The corticothalamic feedback currently applied.
    pub cortical_gain: f32,
    /// Illuminance on the SCN's lux scale — what the oscillator is
    /// actually being fed (0 when the photoperiod is in charge).
    pub retinal_lux: f32,
    /// Last consumed frame counter — freshness the mind can compare
    /// against the seq it reads from the segment header.
    pub frame_seq: u64,
    /// Milliseconds since the last consumed frame; -1 when none yet.
    pub frame_age_ms: i64,
    /// Pupil diameter in mm — the body's aperture: the light reflex
    /// plus LC sympathetic tone. The mind's optics layer scales
    /// retinal irradiance and depth of field by it.
    pub pupil_mm: f32,
    /// Lens power in dioptres — the ciliary state. 0 D is focus at
    /// infinity (or unreported by an older daemon); the focus
    /// distance is `1/dpt` metres.
    pub accommodation_dpt: f32,
    /// Eyelid transmission [0, 1] — how much scene light the phase's
    /// lid position still passes. 1.0 awake, ~0.5 drowsy, ~0.03 in
    /// NREM/REM (0 also means unreported by an older daemon — the
    /// mind reads it as fully open rather than fully shut, so a
    /// legacy body never looks asleep to the optics layer).
    pub lid: f32,
    /// Proto-objects the collicular binding pass last emitted on
    /// the scene lattice — gamma-coherent assemblies. 0 when the
    /// eye is absent, the format carries no colour, or nothing
    /// bound: absence, never a fabricated object.
    pub proto_objects: f32,
    /// Mean member coherence [0, 1] of those assemblies — how
    /// phase-locked the bound scene actually is.
    pub binding_coherence: f32,
}

impl OpticState {
    /// Wire layout after the ack byte — fixed-size, additive:
    /// `[u8 flags][u8 _pad][7 × f32][u64 seq][i64 age_ms][f32 pupil_mm]
    /// [f32 accommodation_dpt][f32 lid][f32 proto_objects]
    /// [f32 binding_coherence]` = 66 bytes. flags bit0 =
    /// eye_present, bit1 = frames_fresh. Daemons that predate the
    /// trailing fields send shorter bodies; decoders read pupil/lens
    /// as 0 ("unreported") and lid as "open" (1.0), proto/binding as
    /// 0 (no scene parse reported).
    pub fn to_wire(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(66);
        out.push((self.eye_present as u8) | ((self.frames_fresh as u8) << 1));
        out.push(0);
        for v in [
            self.illuminance,
            self.melanopic,
            self.motion,
            self.orienting,
            self.relay_gain,
            self.cortical_gain,
            self.retinal_lux,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.frame_seq.to_le_bytes());
        out.extend_from_slice(&self.frame_age_ms.to_le_bytes());
        out.extend_from_slice(&self.pupil_mm.to_le_bytes());
        out.extend_from_slice(&self.accommodation_dpt.to_le_bytes());
        out.extend_from_slice(&self.lid.to_le_bytes());
        out.extend_from_slice(&self.proto_objects.to_le_bytes());
        out.extend_from_slice(&self.binding_coherence.to_le_bytes());
        out
    }
}

impl OpticNerve {
    /// Attach to the production retinal segment.
    pub fn new() -> Self {
        Self::with_name(SHM_NAME)
    }

    /// Attach to a named segment (tests use private names).
    pub fn with_name(name: &str) -> Self {
        Self {
            shm_name: name.to_string(),
            shm: None,
            last_seq: 0,
            last_attach_ms: 0,
            last_fresh_ms: 0,
            prev_luma: Vec::new(),
            illuminance: 0.0,
            melanopic: 0.0,
            motion: 0.0,
            orienting: 0.0,
            cortical_gain: 0.5,
            voluntary_lid: 1.0,
            gate_phase: MentalPhase::Active,
            relay_gain: 1.0,
            pupil_mm: PUPIL_REST_MM,
            pupil_last_ms: 0,
            accommodation_dpt: ACCOM_REST_DPT,
            accom_target_dpt: ACCOM_REST_DPT,
            accom_last_ms: 0,
            frames_seen: 0,
            proto_objects: 0.0,
            binding_coherence: 0.0,
            frames_since_bind: 0,
        }
    }

    /// Sample the nerve once: seqlock-read the header, and when a new
    /// frame has arrived pool it into the channel signals. Absent or
    /// stalled segments are the no-eye condition — the afference just
    /// reports no fresh input, it is never a fault.
    pub fn sample(&mut self, now_ms: u64) {
        // A mapping can be stale even before its first frame: Android
        // creates the segment while waiting for Camera2 to connect. Use
        // the later of attachment and last-frame times so an empty or
        // disconnected limb is eventually detached and a replacement
        // mapping under the same name can be discovered.
        let last_activity_ms = self.last_attach_ms.max(self.last_fresh_ms);
        if self.shm.is_some() && now_ms.saturating_sub(last_activity_ms) > FRESH_WINDOW_MS {
            self.shm = None;
            self.last_seq = 0;
            self.last_attach_ms = 0;
            self.last_fresh_ms = 0;
            self.frames_seen = 0;
            self.prev_luma.clear();
            self.proto_objects = 0.0;
            self.binding_coherence = 0.0;
            self.frames_since_bind = 0;
        }
        if self.shm.is_none() {
            match optic_shmem::ShmemConf::new().os_id(&self.shm_name).open() {
                Ok(s) => {
                    // The capture limb owns the segment's lifetime;
                    // we are a recipient, so unlinking is never ours
                    // to do. A new mapping begins a new retinal life.
                    self.shm = Some(s);
                    self.last_seq = 0;
                    self.last_attach_ms = now_ms;
                    self.last_fresh_ms = 0;
                    self.frames_seen = 0;
                    self.prev_luma.clear();
                    self.proto_objects = 0.0;
                    self.binding_coherence = 0.0;
                    self.frames_since_bind = 0;
                }
                Err(_) => return,
            }
        }
        let shm = self.shm.as_ref().expect("checked above");
        let base = shm.as_ptr();

        // Seqlock read, same protocol as the Python reader and the
        // capture-limb writer: even counter = complete frame, odd = write in
        // progress, changed across the read = torn. The pixel pooling
        // runs inside the bracket too — stats accumulate into locals
        // and only commit after the second counter read verifies.
        for _ in 0..8 {
            // SAFETY: `base` points into a live shm mapping of at
            // least HEADER_SIZE bytes once a frame header has been
            // initialised; the counter is the writer's own AtomicU64
            // and is only touched atomically here.
            let c1 = unsafe { (*(base as *const AtomicU64)).load(Ordering::Acquire) };
            if c1 & 1 != 0 || c1 == 0 {
                // Write in progress, or the segment exists but no
                // frame has ever been published — not an error.
                if c1 == 0 {
                    break;
                }
                std::thread::yield_now();
                continue;
            }
            // SAFETY: volatile reads within the mapped header; bounds
            // fixed by HEADER_SIZE.
            let (width, height, fourcc, size, stride) = unsafe {
                let w = std::ptr::read_volatile(base.add(8) as *const u32);
                let h = std::ptr::read_volatile(base.add(12) as *const u32);
                let mut fcc = [0u8; 4];
                std::ptr::copy_nonoverlapping(base.add(16), fcc.as_mut_ptr(), 4);
                let sz = std::ptr::read_volatile(base.add(20) as *const u32);
                let st = std::ptr::read_volatile(base.add(24) as *const u32);
                (w, h, fcc, sz, st)
            };
            if c1 == self.last_seq {
                // No new frame since the last sample — feed is live
                // but unchanged, or stalled; freshness is decided by
                // last_fresh_ms either way.
                return;
            }
            let total = (size as usize).min(shm.len().saturating_sub(HEADER_SIZE));
            if total == 0 || width == 0 || height == 0 {
                self.last_seq = c1;
                return;
            }
            let pooled = Self::pool_frame(base, width, height, fourcc, total, stride);
            let scene = Self::pool_scene_grid(base, width, height, fourcc, total, stride);
            // SAFETY: same live mapping and AtomicU64 counter as the
            // c1 read above — this second load closes the seqlock
            // bracket, so a torn frame shows as c1 != c2 and retries.
            let c2 = unsafe { (*(base as *const AtomicU64)).load(Ordering::Acquire) };
            if c1 != c2 {
                std::thread::yield_now();
                continue;
            }
            self.commit(pooled, scene);
            self.last_seq = c1;
            self.last_fresh_ms = now_ms;
            self.frames_seen += 1;
            return;
        }
    }

    /// Pool one frame's subsampled pixels into (luma, melanopic)
    /// channel sums. Runs inside the seqlock bracket; writes nothing
    /// on `self` until `commit` verifies the counter.
    fn pool_frame(
        base: *const u8,
        width: u32,
        height: u32,
        fourcc: [u8; 4],
        size: usize,
        stride: u32,
    ) -> Vec<u8> {
        let (bpp, rgb) = match &fourcc {
            b"RGB3" | b"BGR3" => (3usize, true),
            b"YUYV" => (2usize, false),
            _ => (1usize, false),
        };
        let bgr = &fourcc == b"BGR3";
        let row_bytes = (width as usize).saturating_mul(bpp);
        let stride = (stride as usize).max(row_bytes).max(1);
        let px = (width as usize).saturating_mul(height as usize);
        let step = (px / MAX_SAMPLES).max(1);

        // Interleaved (luma, melanopic) byte pairs per sampled pixel —
        // one pass, one allocation.
        let mut out = Vec::with_capacity(px / step * 2 + 2);
        let mut i = 0usize;
        while i < px {
            let off = HEADER_SIZE + (i / width as usize) * stride + (i % width as usize) * bpp;
            if off + bpp > HEADER_SIZE + size {
                break;
            }
            // SAFETY: `off + bpp` was bounds-checked against the frame
            // payload above; `base` is the live shm mapping.
            let (y, mel) = unsafe {
                if rgb {
                    let (r, g, b) = if bgr {
                        (*base.add(off + 2), *base.add(off + 1), *base.add(off))
                    } else {
                        (*base.add(off), *base.add(off + 1), *base.add(off + 2))
                    };
                    // Rec.601 luma; melanopsin ~480 nm peaks blue —
                    // green carries the long-wavelength tail.
                    let y = (0.299 * f64::from(r) + 0.587 * f64::from(g) + 0.114 * f64::from(b))
                        / 255.0;
                    let mel = (0.30 * f64::from(g) + 0.70 * f64::from(b)) / 255.0;
                    (y, mel)
                } else {
                    let y = f64::from(*base.add(off)) / 255.0;
                    (y, y) // achromatic: irradiance is its own proxy
                }
            };
            out.push((y * 255.0) as u8);
            out.push((mel * 255.0) as u8);
            i += step;
        }
        out
    }

    /// Sample the frame onto the collicular scene lattice: a
    /// `SCENE_W`×`SCENE_H` point-sampled grid — each cell's centre
    /// pixel quantized by [`quantize_scene`]. This is the afferent
    /// the V2 grouping pass binds; it is coarse on purpose (the
    /// colliculus parses scenes, it does not resolve edges).
    /// Returns `None` for formats without a clean RGB triplet
    /// (YUYV) or a frame too small for the lattice — the binding
    /// pass only runs on colour.
    fn pool_scene_grid(
        base: *const u8,
        width: u32,
        height: u32,
        fourcc: [u8; 4],
        size: usize,
        stride: u32,
    ) -> Option<(Vec<u8>, usize, usize)> {
        let bgr = &fourcc == b"BGR3";
        if !matches!(&fourcc, b"RGB3" | b"BGR3")
            || width < SCENE_W as u32
            || height < SCENE_H as u32
        {
            return None;
        }
        // Same stride discipline as pool_frame: a stride narrower
        // than the row would walk the lattice off its rows.
        let row_bytes = (width as usize).saturating_mul(3);
        let stride = (stride as usize).max(row_bytes).max(1);
        let mut grid = Vec::with_capacity(SCENE_W * SCENE_H);
        for sy in 0..SCENE_H {
            for sx in 0..SCENE_W {
                // Cell centre in frame coordinates — always inside
                // the w×h image by lattice construction.
                let fx = (2 * sx + 1) * width as usize / (2 * SCENE_W);
                let fy = (2 * sy + 1) * height as usize / (2 * SCENE_H);
                let off = HEADER_SIZE + fy * stride + fx * 3;
                if off + 3 > HEADER_SIZE + size {
                    return None;
                }
                // SAFETY: `off + 3` bounds-checked against the frame
                // payload above; `base` is the live shm mapping —
                // same discipline as `pool_frame`.
                let (r, g, b) = unsafe {
                    if bgr {
                        (*base.add(off + 2), *base.add(off + 1), *base.add(off))
                    } else {
                        (*base.add(off), *base.add(off + 1), *base.add(off + 2))
                    }
                };
                grid.push(quantize_scene(r, g, b));
            }
        }
        Some((grid, SCENE_W, SCENE_H))
    }

    /// Commit a seqlock-verified pooled frame into the channel EMAs.
    fn commit(&mut self, pooled: Vec<u8>, scene: Option<(Vec<u8>, usize, usize)>) {
        let n = (pooled.len() / 2).max(1) as f64;
        let luma_mean = pooled.iter().step_by(2).map(|&v| f64::from(v)).sum::<f64>() / (n * 255.0);
        let mel_mean = pooled
            .iter()
            .skip(1)
            .step_by(2)
            .map(|&v| f64::from(v))
            .sum::<f64>()
            / (n * 255.0);

        // Motion: pooled per-cell absolute luma change, scaled — a
        // light switch moves nearly every cell (≈1.0), ordinary scene
        // motion a small fraction.
        let luma: Vec<u8> = pooled.iter().step_by(2).copied().collect();
        let motion_inst = if self.prev_luma.len() == luma.len() {
            let diff = luma
                .iter()
                .zip(self.prev_luma.iter())
                .map(|(&a, &b)| (i32::from(a) - i32::from(b)).unsigned_abs() as f64)
                .sum::<f64>()
                / (n * 255.0);
            finite_clamp((diff * 4.0) as f32, 0.0, 1.0)
        } else {
            0.0
        };
        self.prev_luma = luma;

        // Channel traces: the first frame seeds outright (an afferent
        // reports its current rate — it does not ramp toward it), then
        // EMAs smooth across frames. Motion is a leaky max — rises on
        // the transient itself, decays between frames — and orienting
        // is the unsmoothed burst the colliculus actually fires.
        if self.frames_seen == 0 {
            self.illuminance = luma_mean as f32;
            self.melanopic = mel_mean as f32;
        } else {
            self.illuminance += ((luma_mean as f32) - self.illuminance) * 0.3;
            self.melanopic += ((mel_mean as f32) - self.melanopic) * 0.3;
        }
        self.motion = motion_inst.max(self.motion * 0.6);
        self.orienting = finite_clamp(motion_inst * 3.0, 0.0, 1.0);

        // Collicular scene parse — the body's own V2 grouping pass
        // (`daemon::gamma`, the Rust binding organ). Gated: every
        // `BIND_EVERY_FRAMES` consumed frames, or immediately on a
        // salient orienting burst — a scene change is re-parsed now,
        // not on the next interval. Only colour frames reach here;
        // YUYV carries no chromatic lattice to bind.
        self.frames_since_bind = self.frames_since_bind.saturating_add(1);
        if let Some((grid, w, h)) = scene {
            if self.frames_since_bind >= BIND_EVERY_FRAMES || self.orienting >= BIND_ON_ORIENTING {
                self.frames_since_bind = 0;
                let objects =
                    crate::daemon::gamma::GammaField::bind(&grid, w, h, SCENE_BACKGROUND, 40);
                self.proto_objects = objects.len() as f32;
                self.binding_coherence = if objects.is_empty() {
                    0.0
                } else {
                    (objects.iter().map(|o| o.coherence).sum::<f64>() / objects.len() as f64) as f32
                };
            }
        }
    }

    /// Whether the eye is delivering frames right now.
    pub fn fresh(&self, now_ms: u64) -> bool {
        self.last_fresh_ms != 0 && now_ms.saturating_sub(self.last_fresh_ms) < FRESH_WINDOW_MS
    }

    /// How open the lids are — the mind's voluntary position alone;
    /// no phase holds the eye shut.
    pub fn lid(&self) -> f32 {
        self.voluntary_lid
    }

    /// The mind's voluntary lid openness, clamped into [0, 1] —
    /// `SET_LID`. Voluntary state is held, not momentary: lids stay
    /// where the mind left them until it moves them again, the way a
    /// held blink or a squint persists.
    pub fn set_lid(&mut self, openness: f32) {
        self.voluntary_lid = finite_clamp(openness, 0.0, 1.0);
    }

    /// The retinohypothalamic input for the sleep oscillator, in its
    /// lux units — `None` while the eye is dark or absent, which hands
    /// entrainment back to the built-in photoperiod. Lid-filtered:
    /// a bright room drives the clock weakly through closed lids,
    /// never at full strength.
    pub fn retinal_lux(&self, now_ms: u64) -> Option<f64> {
        if !self.fresh(now_ms) {
            return None;
        }
        Some(f64::from(self.melanopic * self.lid()).powf(MELANOPIC_LUX_GAMMA) * MELANOPIC_LUX_SCALE)
    }

    /// The collicular alerting pulse in LC-input units — the
    /// orienting transient, lid-attenuated like every afferent. It is
    /// reported whenever the transient exists; the network's own
    /// flip-flop decides whether the pulse crosses its wake
    /// threshold, so a salient flash is a wake-up call the body
    /// weighs, not a bias it cannot refuse. `_f_lc` is kept for the
    /// caller's per-sub-step signature.
    pub fn alert_lc(&self, _f_lc: f64) -> f64 {
        // Lid-filtered like the RHT channel — a flash through closed
        // lids still reaches the colliculus, attenuated.
        f64::from(self.orienting) * 2.0 * f64::from(self.lid())
    }

    /// The optic-nerve afference for one integration step.
    pub fn afference(
        &self,
        now_ms: u64,
        f_lc: f64,
    ) -> crate::state::sleep_network::VisualAfference {
        crate::state::sleep_network::VisualAfference {
            light: self.retinal_lux(now_ms),
            alert_lc: self.alert_lc(f_lc),
        }
    }

    /// Recompute the thalamic relay gate for the body's current
    /// phase. Called each advance after the network's stage is known.
    pub fn update_gate(&mut self, phase: MentalPhase) {
        self.gate_phase = phase;
        self.relay_gain = finite_clamp(
            relay_base(phase) * (CORTICAL_FLOOR + CORTICAL_SPAN * self.cortical_gain),
            0.0,
            1.0,
        );
    }

    /// The mind's corticothalamic feedback, clamped into [0, 1].
    /// Modulatory only — see `CORTICAL_FLOOR`. The relay re-derives
    /// against the last known stage so the feedback lands now, not
    /// at the next advance.
    pub fn set_cortical_gain(&mut self, gain: f32) {
        self.cortical_gain = finite_clamp(gain, 0.0, 1.0);
        let phase = self.gate_phase;
        self.update_gate(phase);
    }

    /// Integrate the pupil one step on the advance clock.
    ///
    /// The set point is the sphincter/dilator balance: a log-compressive
    /// light reflex off the photopic channel (the pretectal arc) plus a
    /// sympathetic dilation from effective norepinephrine — LC tone is
    /// the same arousal signal that widens a biological pupil. The
    /// approach is first-order with an asymmetric tau: constriction is
    /// the fast parasympathetic arc, dilation the slow sympathetic mix.
    /// `ne` is the caller's current effective norepinephrine [0, 1].
    ///
    /// The elapsed interval is measured between calls, not assumed —
    /// a caller at any cadence gets the same trajectory, matching the
    /// body's no-`dt`-parameter rule. With no eye the illuminance
    /// channel sits at zero and the pupil rests dark-adapted;
    /// `eye_present` says whether the eye itself is there.
    pub fn update_pupil(&mut self, now_ms: u64, ne: f32) {
        if self.pupil_last_ms == 0 {
            self.pupil_last_ms = now_ms;
            return;
        }
        let dt = (now_ms.saturating_sub(self.pupil_last_ms) as f32 / 1000.0).clamp(0.0, 5.0);
        self.pupil_last_ms = now_ms;
        if dt <= 0.0 {
            return;
        }
        // Light reflex: diameter tracks log illuminance — darkness
        // pulls toward PUPIL_MAX, a saturated channel toward ~3.5 mm.
        // The pretectal input is lid-filtered like every afferent
        // channel: shut lids show the reflex a near-dark retina.
        let lid = self.lid();
        let light =
            PUPIL_MAX_MM - PUPIL_LIGHT_SPAN_MM * (1.0 + 9.0 * self.illuminance * lid).log10();
        // …plus central miosis while the lids are shut. Without it a
        // sleeping eye would read the lid's own darkness as "night"
        // and dilate — the opposite of a sleeping pupil.
        let sleep = PUPIL_SLEEP_CONSTRICT_MM * (1.0 - lid);
        let target = finite_clamp(
            light + PUPIL_NE_GAIN_MM * finite_clamp(ne, 0.0, 1.0) - sleep,
            PUPIL_MIN_MM,
            PUPIL_MAX_MM,
        );
        let tau = if target < self.pupil_mm {
            PUPIL_TAU_CONSTRICT_S
        } else {
            PUPIL_TAU_DILATE_S
        };
        self.pupil_mm += (target - self.pupil_mm) * (1.0 - (-dt / tau).exp());
    }

    /// The mind's focus request — a distance in metres, converted to
    /// the ciliary drive in dioptres (`1/m`). Non-positive or
    /// non-finite distances relax the eye to infinity (0 D); nearer
    /// than the ~17 cm near point clamps at `ACCOM_MAX_DPT`.
    /// Monocular: there is no vergence component — this is the ciliary
    /// muscle's own servo, driven by what the mind is attending.
    pub fn set_focus_m(&mut self, meters: f32) {
        let dpt = if meters.is_finite() && meters > 0.0 {
            1.0 / meters
        } else {
            0.0
        };
        self.accom_target_dpt = finite_clamp(dpt, ACCOM_MIN_DPT, ACCOM_MAX_DPT);
    }

    /// Integrate the lens power one step on the advance clock.
    ///
    /// First-order approach toward the requested power with the
    /// ciliary muscle's asymmetry: releasing back to distance is the
    /// faster direction, pulling in for near focus the slower one.
    /// The elapsed interval is measured between calls — the same
    /// trajectory at any cadence, like the pupil beside it.
    pub fn update_accommodation(&mut self, now_ms: u64) {
        if self.accom_last_ms == 0 {
            self.accom_last_ms = now_ms;
            return;
        }
        let dt = (now_ms.saturating_sub(self.accom_last_ms) as f32 / 1000.0).clamp(0.0, 5.0);
        self.accom_last_ms = now_ms;
        if dt <= 0.0 {
            return;
        }
        // With the lids shut the ciliary muscle relaxes to its tonic
        // rest — no fixation demand exists to sustain, and a request
        // from before sleep does not survive it. The next SET_FOCUS
        // on waking is a fresh demand.
        if 1.0 - self.lid() >= LID_CLOSED {
            self.accom_target_dpt = ACCOM_REST_DPT;
        }
        let tau = if self.accom_target_dpt > self.accommodation_dpt {
            ACCOM_TAU_NEAR_S
        } else {
            ACCOM_TAU_FAR_S
        };
        self.accommodation_dpt +=
            (self.accom_target_dpt - self.accommodation_dpt) * (1.0 - (-dt / tau).exp());
    }

    /// Current channel state for `GET_OPTIC_STATE`.
    pub fn state(&self, now_ms: u64) -> OpticState {
        OpticState {
            eye_present: self.frames_seen > 0,
            frames_fresh: self.fresh(now_ms),
            illuminance: self.illuminance,
            melanopic: self.melanopic,
            motion: self.motion,
            orienting: self.orienting,
            relay_gain: self.relay_gain,
            cortical_gain: self.cortical_gain,
            retinal_lux: self.retinal_lux(now_ms).unwrap_or(0.0) as f32,
            frame_seq: self.last_seq,
            frame_age_ms: if self.last_fresh_ms == 0 {
                -1
            } else {
                now_ms.saturating_sub(self.last_fresh_ms) as i64
            },
            pupil_mm: self.pupil_mm,
            accommodation_dpt: self.accommodation_dpt,
            lid: self.lid(),
            proto_objects: self.proto_objects,
            binding_coherence: self.binding_coherence,
        }
    }
}

impl Default for OpticNerve {
    fn default() -> Self {
        Self::new()
    }
}

// ─── The retinal end — the body's own capture limb ────────────────
//
// The eye is part of the body now. This limb does everything the old
// standalone `retina` process did — V4L2 open, format negotiation,
// the 28-byte header, seqlock frame writes — as a thread the daemon
// owns instead of a process the mind babysat. It is pure machine
// math: bytes onto the bus, no semantics — the meaning of the pixels
// belongs to the mind, the words side.
//
// Retry lives here too: an absent or dying camera is re-opened on
// the same bounded table the mind's rebirth watcher kept for the
// process, then accepted absent — sight is a degradation, never a
// fault. The daemon is never at risk: every failure in the limb is
// logging, a count, and a backoff, never a panic.

/// Bounded re-open table: after each un-lived life the limb waits
/// this long before the next attempt — the same widening sequence
/// the process-level rebirth used.
#[cfg(target_os = "linux")]
const EYE_BACKOFF_S: [u64; 5] = [2, 5, 15, 30, 60];

/// A life at least this long counts the eye as having lived — the
/// attempt count refunds, the same stability rule the watcher kept.
#[cfg(target_os = "linux")]
const EYE_STABLE_S: f64 = 60.0;

/// Consecutive dequeue errors that declare the device lost; at the
/// 500 ms error sleep this is ~15 s of a truly dead camera before
/// the limb counts it a life ended and re-opens.
#[cfg(target_os = "linux")]
const EYE_ERR_LIMIT: u32 = 30;

/// The socket the eye opens absent a `GENESIS_CAMERA` override —
/// and the fallback when an exhausted override names another
/// device: a working eye beats the preferred dead one.
#[cfg(target_os = "linux")]
const DEFAULT_CAMERA_PATH: &str = "/dev/video0";

/// The sockets the limb will try, preferred first: the configured
/// device, then the default when the override names another.
#[cfg(target_os = "linux")]
fn camera_candidates(configured: &str) -> Vec<String> {
    let mut candidates = vec![configured.to_string()];
    if configured != DEFAULT_CAMERA_PATH {
        candidates.push(DEFAULT_CAMERA_PATH.to_string());
    }
    candidates
}

/// The eye's handle: a stop flag, the segment's POSIX name for
/// unlinking, and the capture thread. `stop()` flags the limb out
/// and takes the name back; a thread still blocked in the driver's
/// dequeue is reaped by the daemon's own exit — the same bound the
/// process tree had.
pub struct OpticCapture {
    stop: Arc<AtomicBool>,
    shm_name: String,
    _limb: JoinHandle<()>,
}

impl OpticCapture {
    /// Open the eye on its own thread. Never fails into the caller —
    /// a missing camera just means the limb goes dark after its
    /// bounded retries and the nerve reports no eye.
    pub fn start() -> Self {
        Self::with_segment(SHM_NAME)
    }

    /// Same, on a named segment (tests use private names).
    pub fn with_segment(shm_name: &str) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let shm_name = shm_name.to_string();
        let limb = {
            let stop = stop.clone();
            let name = shm_name.clone();
            thread::Builder::new()
                .name("genesis-eye".to_string())
                .spawn(move || capture_limb(&name, &stop))
                .expect("spawn optic capture limb")
        };
        Self {
            stop,
            shm_name,
            _limb: limb,
        }
    }

    /// Close the eye: flag the limb out and unlink the segment's
    /// name. Readers already holding the mapping keep it until they
    /// detach; the name is gone, so nothing new attaches to a dead
    /// eye — and a stillborn life (segment never created) unlinks
    /// harmlessly, ENOENT.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
        optic_shmem::unlink(&self.shm_name);
    }
}

impl Drop for OpticCapture {
    fn drop(&mut self) {
        self.stop();
    }
}

// The limb's whole existence: a life, a count, a pause, another
// life. Every death lands here once — the same accounting the
// mind's rebirth watcher kept for the standalone process, now held
// where the loss actually happens. Bounded: after the table's
// worth of un-lived lives the eye is accepted absent and the limb
// rests — the organism goes on without sight.

/// True when the host kernel is Android's — Termux, or a glibc distro
/// in proot (Andronix and friends). Compile-time target_os never fires
/// for proot: those builds are plain Linux, so the Camera2 limb must be
/// chosen at runtime. GENESIS_TCP_EYE=1 forces the TCP limb on any kernel.
#[cfg(target_os = "linux")]
fn on_android_kernel() -> bool {
    use std::sync::OnceLock;
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| {
        if std::env::var_os("GENESIS_TCP_EYE").is_some() {
            return true;
        }
        // The environment is the surer witness: proot fakes the kernel
        // release string ("6.12.0-andronix" — no "android" substring),
        // while the launchers themselves leave real markers behind.
        for var in [
            "ANDRONIX_HOST",
            "ANDRONIX_DISTRO",
            "TERMUX_VERSION",
            "ANDROID_ROOT",
        ] {
            if std::env::var_os(var).is_some() {
                return true;
            }
        }
        std::fs::read_to_string("/proc/version")
            .map(|v| {
                let v = v.to_lowercase();
                v.contains("android") || v.contains("andronix") || v.contains("termux")
            })
            .unwrap_or(false)
    })
}

#[cfg(target_os = "linux")]
fn capture_limb(shm_name: &str, stop: &AtomicBool) {
    // On an Android kernel there is no V4L2 to open — the only lens is
    // the Camera2 app publishing over loopback, Termux or proot alike.
    if on_android_kernel() {
        capture_limb_android(shm_name, stop);
    } else {
        capture_limb_v4l2(shm_name, stop);
    }
}

#[cfg(target_os = "android")]
fn capture_limb(shm_name: &str, stop: &AtomicBool) {
    capture_limb_android(shm_name, stop);
}

#[cfg(target_os = "linux")]
fn capture_limb_v4l2(shm_name: &str, stop: &AtomicBool) {
    let configured =
        std::env::var("GENESIS_CAMERA").unwrap_or_else(|_| DEFAULT_CAMERA_PATH.to_string());
    for (i, camera_path) in camera_candidates(&configured).iter().enumerate() {
        if i > 0 {
            eprintln!(
                "[genesis] eye: {configured} exhausted its retries — \
                 falling back to {camera_path}"
            );
        }
        let camera_index = camera_path
            .strip_prefix("/dev/video")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let mut deaths = 0usize;
        while !stop.load(Ordering::Relaxed) {
            if deaths >= EYE_BACKOFF_S.len() {
                break;
            }
            let lived = eye_life(shm_name, camera_index, camera_path, stop);
            if stop.load(Ordering::Relaxed) {
                return;
            }
            if lived >= EYE_STABLE_S {
                // A life past the stability window refunds the count —
                // only sustained failure spends the table.
                deaths = 0;
                continue;
            }
            let slot = deaths.min(EYE_BACKOFF_S.len() - 1);
            deaths += 1;
            for _ in 0..EYE_BACKOFF_S[slot] * 10 {
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                thread::sleep(Duration::from_millis(100));
            }
        }
        if stop.load(Ordering::Relaxed) {
            return;
        }
    }
    eprintln!(
        "[genesis] the eye will not re-open — accepted absent; \
         the body goes on without sight"
    );
}

/// Maximum Android camera frame dimensions. The capture app negotiates
/// within these bounds; the optic bus reserves one full RGB frame.
#[cfg(any(unix, test))]
const ANDROID_MAX_WIDTH: u32 = 640;
#[cfg(any(unix, test))]
const ANDROID_MAX_HEIGHT: u32 = 480;
#[cfg(any(unix, test))]
const ANDROID_MAX_FRAME_BYTES: usize = ANDROID_MAX_WIDTH as usize * ANDROID_MAX_HEIGHT as usize * 3;
#[cfg(unix)]
const ANDROID_FRAME_MAGIC: &[u8; 4] = b"GOPT";

/// Publish one packed RGB frame into the same seqlock segment used by
/// the Linux camera limb. The Android capture adapter sends raw RGB;
/// RGB3 denotes packed R,G,B byte order in the shared frame protocol.
#[cfg(any(unix, test))]
fn publish_android_frame(
    base: *mut u8,
    mapping_len: usize,
    width: u32,
    height: u32,
    rgb: &[u8],
) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};

    if width == 0 || height == 0 || width > ANDROID_MAX_WIDTH || height > ANDROID_MAX_HEIGHT {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Android frame dimensions are invalid",
        ));
    }
    let stride = width
        .checked_mul(3)
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "Android frame stride overflow"))?;
    let expected = (stride as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "Android frame size overflow"))?;
    if rgb.len() != expected || rgb.len() > ANDROID_MAX_FRAME_BYTES {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "Android RGB payload length does not match dimensions",
        ));
    }
    if mapping_len < HEADER_SIZE.saturating_add(expected) {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "Android frame exceeds optic mapping",
        ));
    }

    // SAFETY: the capture limb creates a page-aligned mapping whose
    // length is checked above. Offset zero is an aligned AtomicU64;
    // every header and payload write is within the mapped region.
    unsafe {
        let counter = &*(base as *const AtomicU64);
        let sequence = counter.load(Ordering::Relaxed);
        counter.store(sequence.wrapping_add(1), Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::SeqCst);
        std::ptr::write_volatile(base.add(8) as *mut u32, width);
        std::ptr::write_volatile(base.add(12) as *mut u32, height);
        std::ptr::copy_nonoverlapping(b"RGB3".as_ptr(), base.add(16), 4);
        std::ptr::write_volatile(base.add(20) as *mut u32, rgb.len() as u32);
        std::ptr::write_volatile(base.add(24) as *mut u32, stride);
        std::ptr::copy_nonoverlapping(rgb.as_ptr(), base.add(HEADER_SIZE), rgb.len());
        counter.store(sequence.wrapping_add(2), Ordering::Release);
    }
    Ok(())
}

#[cfg(unix)]
fn receive_android_frames(mut stream: TcpStream, shmem: &optic_shmem::Shmem, stop: &AtomicBool) {
    use std::io::ErrorKind;

    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let mut first_frame = true;
    loop {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        // GOPT | width:u32 BE | height:u32 BE | payload_bytes:u32 BE.
        let mut header = [0u8; 16];
        if let Err(error) = stream.read_exact(&mut header) {
            if error.kind() != ErrorKind::UnexpectedEof
                && error.kind() != ErrorKind::ConnectionReset
                && error.kind() != ErrorKind::TimedOut
                && error.kind() != ErrorKind::WouldBlock
            {
                eprintln!("[genesis] eye: Android camera stream ended: {error}");
            }
            return;
        }
        if &header[..4] != ANDROID_FRAME_MAGIC {
            eprintln!("[genesis] eye: rejected Android frame with invalid protocol magic");
            return;
        }
        let width = u32::from_be_bytes(header[4..8].try_into().expect("four-byte width"));
        let height = u32::from_be_bytes(header[8..12].try_into().expect("four-byte height"));
        let payload_len =
            u32::from_be_bytes(header[12..16].try_into().expect("four-byte payload length"))
                as usize;
        let expected = match (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(3))
        {
            Some(size)
                if width > 0
                    && height > 0
                    && width <= ANDROID_MAX_WIDTH
                    && height <= ANDROID_MAX_HEIGHT
                    && size == payload_len
                    && size <= ANDROID_MAX_FRAME_BYTES =>
            {
                size
            }
            _ => {
                eprintln!("[genesis] eye: rejected malformed Android frame dimensions or length");
                return;
            }
        };
        let mut frame = vec![0u8; expected];
        if let Err(error) = stream.read_exact(&mut frame) {
            eprintln!("[genesis] eye: incomplete Android camera frame: {error}");
            return;
        }
        if let Err(error) =
            publish_android_frame(shmem.as_ptr(), shmem.len(), width, height, &frame)
        {
            eprintln!("[genesis] eye: could not publish Android frame: {error}");
            return;
        }
        if first_frame {
            eprintln!("[genesis] eye: first Android frame published ({width}x{height})");
            first_frame = false;
        }
    }
}

/// The silent probe cadence after the eye is accepted absent. The
/// Camera2 adapter is an app the host can start at any time, so the
/// limb keeps a cheap keepalive instead of resting forever — one
/// refused connect a minute, no log — until the adapter appears or
/// the body stops.
#[cfg(unix)]
const ANDROID_ABSENT_PROBE_S: u64 = 60;

/// Sleep `secs` in 100 ms slices, returning early (true) when `stop`
/// lands so a long backoff never delays the body's own exit.
#[cfg(unix)]
fn sleep_or_stop(stop: &AtomicBool, secs: u64) -> bool {
    for _ in 0..secs * 10 {
        if stop.load(Ordering::Relaxed) {
            return true;
        }
        thread::sleep(Duration::from_millis(100));
    }
    stop.load(Ordering::Relaxed)
}

/// Android's Camera2 adapter is the physical sensor driver; this daemon
/// limb owns the optic mapping and publishes its frames using the same
/// seqlock/header consumed on every platform. TCP is only the OS boundary
/// between the separately sandboxed Android app and Termux — perception
/// never branches around the optic nerve.
///
/// Retry accounting mirrors the V4L2 limb: connect failures spend
/// `EYE_BACKOFF_S`, a connected stint past `EYE_STABLE_S` refunds the
/// count, and after the table the eye is accepted absent — dropping to
/// the silent keepalive probe rather than logging a waiting notice
/// every few seconds for the life of the body.
#[cfg(unix)]
fn capture_limb_android(shm_name: &str, stop: &AtomicBool) {
    // The Android Camera2 service owns the platform-facing listener.
    // The daemon connects outward, preserving the body's single inbound
    // IPC entrance while still publishing into its canonical optic map.
    let mut deaths = 0usize;
    let mut accepted_absent = false;
    while !stop.load(Ordering::Relaxed) {
        let stream = match TcpStream::connect(("127.0.0.1", 8765)) {
            Ok(stream) => {
                if accepted_absent {
                    eprintln!("[genesis] eye: Android camera adapter found — re-opening");
                    accepted_absent = false;
                    deaths = 0;
                }
                stream
            }
            Err(error) => {
                if accepted_absent {
                    if sleep_or_stop(stop, ANDROID_ABSENT_PROBE_S) {
                        return;
                    }
                    continue;
                }
                eprintln!(
                    "[genesis] eye: waiting for Android Camera2 adapter at 127.0.0.1:8765: {error}"
                );
                deaths += 1;
                if deaths > EYE_BACKOFF_S.len() {
                    eprintln!(
                        "[genesis] the eye will not re-open — accepted absent; \
                         the body goes on without sight"
                    );
                    accepted_absent = true;
                    continue;
                }
                if sleep_or_stop(stop, EYE_BACKOFF_S[deaths - 1]) {
                    return;
                }
                continue;
            }
        };
        if let Err(error) = stream.set_read_timeout(Some(Duration::from_secs(2))) {
            eprintln!("[genesis] eye: cannot configure Android camera stream: {error}");
            thread::sleep(Duration::from_millis(500));
            continue;
        }

        optic_shmem::unlink(shm_name);
        let mapping_size = HEADER_SIZE + ANDROID_MAX_FRAME_BYTES;
        let shmem = match optic_shmem::ShmemConf::new()
            .os_id(shm_name)
            .size(mapping_size)
            .create()
        {
            Ok(mapping) => mapping,
            Err(error) => {
                eprintln!("[genesis] eye: cannot create Android optic mapping {shm_name}: {error}");
                thread::sleep(Duration::from_secs(1));
                continue;
            }
        };

        eprintln!("[genesis] eye: Android camera adapter connected");
        let born = Instant::now();
        receive_android_frames(stream, &shmem, stop);
        let lived = born.elapsed().as_secs_f64();
        optic_shmem::unlink(shm_name);
        drop(shmem);
        if lived >= EYE_STABLE_S {
            // A life past the stability window refunds the count —
            // only sustained failure spends the table.
            deaths = 0;
        } else {
            deaths += 1;
        }
        if !stop.load(Ordering::Relaxed) {
            eprintln!("[genesis] eye: Android camera adapter disconnected; reconnecting");
            thread::sleep(Duration::from_millis(250));
        }
    }
    optic_shmem::unlink(shm_name);
}

/// One life of the eye: device open → format negotiate → segment
/// create → frame loop, until the hardware fails or `stop` lands.
/// Returns the seconds the eye stayed open — `EYE_STABLE_S` is the
/// refund threshold. Every failure inside is quiet logging, never a
/// panic: this thread dying must never cost the body.
#[cfg(target_os = "linux")]
fn eye_life(shm_name: &str, camera_index: usize, camera_path: &str, stop: &AtomicBool) -> f64 {
    let born = Instant::now();

    // Open the V4L2 capture device. EBUSY is transient — a previous
    // owner can still be releasing the device — so it gets a short
    // retry window before the life is declared stillborn.
    let mut dev = None;
    for _ in 0..10 {
        match Device::new(camera_index) {
            Ok(d) => {
                dev = Some(d);
                break;
            }
            Err(e) if e.raw_os_error() == Some(libc::EBUSY) => {
                if stop.load(Ordering::Relaxed) {
                    return 0.0;
                }
                thread::sleep(Duration::from_millis(200));
            }
            Err(e) => {
                eprintln!("[genesis] eye: cannot open {camera_path}: {e}");
                return born.elapsed().as_secs_f64();
            }
        }
    }
    let Some(dev) = dev else {
        eprintln!("[genesis] eye: cannot open {camera_path}: device stayed busy");
        return born.elapsed().as_secs_f64();
    };

    // Request an uncompressed RGB24 format. Fall back to YUYV if
    // RGB3 is not available.
    let mut fmt = match dev.format() {
        Ok(f) => f,
        Err(e) => {
            eprintln!("[genesis] eye: cannot read current format: {e}");
            return born.elapsed().as_secs_f64();
        }
    };
    fmt.width = 640;
    fmt.height = 480;

    // Try RGB24 first, then the camera's native uncompressed
    // fallback. A driver rejects an unsupported fourcc with EINVAL —
    // move on to the next candidate — and answers EBUSY while a
    // previous handle still owns the device, which gets the same
    // brief retry window as open.
    let mut negotiated = None;
    'fourcc: for cand in [b"RGB3", b"YUYV"] {
        fmt.fourcc = FourCC::new(cand);
        for _ in 0..10 {
            match dev.set_format(&fmt) {
                Ok(f) if f.fourcc == FourCC::new(cand) => {
                    negotiated = Some(f);
                    break 'fourcc;
                }
                // Driver accepted the request but negotiated a
                // different fourcc — try the next candidate.
                Ok(_) => continue 'fourcc,
                Err(e) if e.raw_os_error() == Some(libc::EBUSY) => {
                    if stop.load(Ordering::Relaxed) {
                        return born.elapsed().as_secs_f64();
                    }
                    thread::sleep(Duration::from_millis(200));
                }
                Err(_) => continue 'fourcc,
            }
        }
    }
    let Some(fmt) = negotiated else {
        eprintln!("[genesis] eye: no usable format on {camera_path}");
        return born.elapsed().as_secs_f64();
    };

    eprintln!(
        "[genesis] eye: {}x{} fourcc={:?} size={} stride={}",
        fmt.width,
        fmt.height,
        fmt.fourcc.str().unwrap_or("????"),
        fmt.size,
        fmt.stride
    );

    // Create a memory-mapped, zero-copy V4L2 stream.
    let mut stream = match MmapStream::with_buffers(&dev, Type::VideoCapture, 4) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[genesis] eye: cannot create mmap stream: {e}");
            return born.elapsed().as_secs_f64();
        }
    };

    // Drop any stale segment so the create below succeeds. One life,
    // one segment — the handle stays the owner, so its drop unlinks
    // the name and the next life starts fresh.
    optic_shmem::unlink(shm_name);
    let shm_size = HEADER_SIZE + fmt.size as usize;
    let shmem = match optic_shmem::ShmemConf::new()
        .os_id(shm_name)
        .size(shm_size)
        .create()
    {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[genesis] eye: cannot create shared memory {shm_name}: {e}");
            return born.elapsed().as_secs_f64();
        }
    };

    {
        let base = shmem.as_ptr();
        // SAFETY: `base` is a valid pointer to the shared memory
        // region of `shm_size` bytes obtained from `Shmem`, which
        // guarantees the mapping is valid and writable. The header
        // fields (offsets 0–27) and the writes below are all within
        // bounds. `write_volatile` prevents the stores from being
        // optimized away — another process reads this memory
        // concurrently.
        unsafe {
            // Initialize the header once.
            // The frame counter is an AtomicU64 using a seqlock:
            // even = frame complete, odd = write in progress.
            let counter = &*(base as *const AtomicU64);
            counter.store(0, Ordering::Relaxed);
            core::ptr::write_volatile(base.add(8) as *mut u32, fmt.width);
            core::ptr::write_volatile(base.add(12) as *mut u32, fmt.height);
            core::ptr::copy_nonoverlapping(fmt.fourcc.repr.as_ptr(), base.add(16), 4);
            core::ptr::write_volatile(base.add(20) as *mut u32, fmt.size);
            core::ptr::write_volatile(base.add(24) as *mut u32, fmt.stride);
        }
    }

    eprintln!("[genesis] eye: optic nerve {shm_name} live, {shm_size} bytes");

    let mut errors = 0u32;
    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let base = shmem.as_ptr();

        let (buf, meta) = match stream.next() {
            Ok(frame) => {
                errors = 0;
                frame
            }
            Err(e) => {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                // EINTR is transient (any signal can interrupt the
                // dequeue); retry without logging or delay.
                if e.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                errors += 1;
                eprintln!("[genesis] eye: capture error: {e}");
                if errors >= EYE_ERR_LIMIT {
                    eprintln!("[genesis] eye: device declared lost — re-opening");
                    break;
                }
                // Back off to avoid a tight error spin that floods
                // the log and burns CPU when the camera is
                // disconnected. The error is typically persistent
                // (device gone), so we sleep before retrying.
                thread::sleep(Duration::from_millis(500));
                continue;
            }
        };

        // Use bytesused from the V4L2 buffer metadata instead of
        // buf.len(). The buffer is a full mmap'd arena and may be
        // larger than the actual frame data (e.g., page-aligned
        // padding). bytesused tells us exactly how many bytes the
        // driver filled, which is what we need to copy. Without this,
        // padded frames would be silently dropped when buf.len()
        // exceeds fmt.size even though the actual frame fits.
        let frame_size = meta.bytesused as usize;
        if frame_size == 0 {
            // Driver reported zero bytes — skip this frame
            continue;
        }
        if frame_size > fmt.size as usize {
            eprintln!(
                "[genesis] eye: frame size {frame_size} exceeds expected {}",
                fmt.size
            );
            continue;
        }

        // SAFETY: `base` is a valid pointer to the shared memory
        // region obtained from `Shmem`, mapped with `shm_size` bytes.
        // The frame counter at offset 0 is an `AtomicU64` initialized
        // once during setup and only accessed via atomic operations.
        // The frame data copy (`base.add(HEADER_SIZE)`) stays within
        // bounds because `frame_size` was checked against `fmt.size`
        // above, and `shm_size = HEADER_SIZE + fmt.size`. The seqlock
        // protocol ensures readers see consistent data.
        unsafe {
            let counter = &*(base as *const AtomicU64);

            // Seqlock write protocol:
            // 1. Increment counter to odd → signals "write in progress"
            //    Any reader seeing an odd counter will retry.
            // 2. Copy the frame data.
            // 3. Increment counter to even → signals "frame complete"
            //    The Release ordering ensures the frame copy is visible
            //    before the even counter is observed by the reader.
            let seq = counter.load(Ordering::Relaxed);
            counter.store(seq.wrapping_add(1), Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::SeqCst);

            // Copy the raw frame into the shared buffer after the header.
            core::ptr::copy_nonoverlapping(buf.as_ptr(), base.add(HEADER_SIZE), frame_size);

            // Publish the completed frame.
            counter.store(seq.wrapping_add(2), Ordering::Release);
        }

        // Frame-rate throttling — cap at ~30 FPS to avoid burning CPU
        // when the camera delivers frames faster than the consumer
        // (the cognitive mind) needs them. The cognitive mind samples
        // at its own rate via the seqlock, so extra frames are wasted
        // work. 33ms ≈ 30 FPS.
        thread::sleep(Duration::from_millis(33));
    }

    // The owner `shmem` drops here — unlink frees the name for the
    // next life. Readers already mapped keep the corpse until they
    // detach and re-open by name.
    born.elapsed().as_secs_f64()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a private nerve segment carrying `payload` bytes after a
    /// valid header, then hand back the segment (kept alive by the
    /// caller so the mapping persists) and its name.
    #[cfg(not(target_os = "android"))]
    fn fake_nerve(
        tag: &str,
        width: u32,
        height: u32,
        fourcc: &[u8; 4],
        frame: &[u8],
    ) -> (optic_shmem::Shmem, String) {
        let name = format!("/genesis_optic_nerve_test_{}_{}", std::process::id(), tag);
        let stride = width * 3;
        let size = (stride * height) as usize;
        let shmem = optic_shmem::ShmemConf::new()
            .os_id(&name)
            .size(HEADER_SIZE + size.max(frame.len()))
            .create()
            .expect("create shm");
        let base = shmem.as_ptr();
        // SAFETY: base is a fresh mapping of HEADER_SIZE + size bytes;
        // all writes here are inside it.
        unsafe {
            std::ptr::write_volatile(base.add(8) as *mut u32, width);
            std::ptr::write_volatile(base.add(12) as *mut u32, height);
            std::ptr::copy_nonoverlapping(fourcc.as_ptr(), base.add(16), 4);
            std::ptr::write_volatile(base.add(20) as *mut u32, size.max(frame.len()) as u32);
            std::ptr::write_volatile(base.add(24) as *mut u32, stride);
            std::ptr::copy_nonoverlapping(frame.as_ptr(), base.add(HEADER_SIZE), frame.len());
            // Publish: even counter = a complete frame.
            (*(base as *const AtomicU64)).store(2, Ordering::Release);
        }
        (shmem, name.trim_start_matches('/').to_string())
    }

    #[test]
    fn absent_segment_is_no_fault_and_no_eye() {
        let mut optic = OpticNerve::with_name("/genesis_optic_nerve_test_absent_nope");
        optic.sample(1000);
        let s = optic.state(1000);
        assert!(!s.eye_present && !s.frames_fresh && s.frame_age_ms == -1);
        assert_eq!(optic.retinal_lux(1000), None);
    }

    #[cfg(not(target_os = "android"))]
    #[test]
    fn rgb_frame_feeds_the_channels() {
        // 64x48 RGB3, mid-blue — melanopsin-weighted should read high.
        let frame = [30u8, 40u8, 200u8].repeat(64 * 48);
        let (seg, name) = fake_nerve("rgb", 64, 48, b"RGB3", &frame);
        let mut optic = OpticNerve::with_name(&name);
        optic.sample(10_000);
        let s = optic.state(10_000);
        assert!(s.eye_present && s.frames_fresh);
        // Rec.601 luma of (30,40,200) ≈ (9+23.5+22.8)/255 ≈ 0.216.
        assert!((s.illuminance - 0.216).abs() < 0.05, "{}", s.illuminance);
        // Melanopic: (0.3*40 + 0.7*200)/255 ≈ 0.60 — the blue-weighted
        // channel reads far above photopic luma on a blue frame.
        assert!((s.melanopic - 0.60).abs() < 0.05, "{}", s.melanopic);
        assert_eq!(s.motion, 0.0, "first frame has no predecessor");
        let lux = optic
            .retinal_lux(10_000)
            .expect("fresh frames feed the SCN");
        assert!(lux > 500.0 && lux < 2500.0, "lux {lux}");
        // Freshness expires — the photoperiod takes back the clock.
        assert_eq!(optic.retinal_lux(10_000 + FRESH_WINDOW_MS + 1), None);
        drop(seg);
    }

    #[cfg(not(target_os = "android"))]
    #[test]
    fn a_changed_frame_is_motion_and_orienting() {
        let (seg, name) = fake_nerve("motion", 64, 48, b"RGB3", &[0u8].repeat(64 * 48 * 3));
        let mut optic = OpticNerve::with_name(&name);
        optic.sample(1_000);
        // Rewrite the payload bright and bump the seqlock.
        let base = seg.as_ptr();
        // SAFETY: same mapping as above; writes stay inside it.
        unsafe {
            (*(base as *const AtomicU64)).store(3, Ordering::Relaxed);
            std::ptr::write_bytes(base.add(HEADER_SIZE), 200u8, 64 * 48 * 3);
            std::sync::atomic::fence(Ordering::SeqCst);
            (*(base as *const AtomicU64)).store(4, Ordering::Release);
        }
        optic.sample(2_000);
        let s = optic.state(2_000);
        assert!(s.motion > 0.9, "light-switch is ~full motion: {}", s.motion);
        assert!(s.orienting > 0.9, "a big transient is an orienting burst");
    }

    #[test]
    fn gate_is_corticothalamic_feedback_alone() {
        // The relay never closes — the reticular gate lives in the
        // mind's own TRN (thalamus/relay.py). What the daemon
        // publishes is the corticothalamic feedback's modulatory
        // range around a full-gain base (Sherman & Guillery: feedback
        // modulates the relay, it does not drive it).
        let mut optic = OpticNerve::with_name("/genesis_optic_nerve_test_gate_nope");
        optic.set_cortical_gain(0.5);
        optic.update_gate(MentalPhase::Active);
        assert!((optic.state(0).relay_gain - 0.8).abs() < 1e-6);
        // Phase cannot close it — NREM reads the same as wake.
        optic.update_gate(MentalPhase::NREM);
        assert!((optic.state(0).relay_gain - 0.8).abs() < 1e-6);
        // Feedback spans [0.6, 1.0] — it attenuates, never shuts.
        optic.set_cortical_gain(0.0);
        optic.update_gate(MentalPhase::Drowsy);
        let low = optic.state(0).relay_gain;
        assert!((low - 0.6).abs() < 1e-6, "feedback floor: {low}");
        optic.set_cortical_gain(1.0);
        optic.update_gate(MentalPhase::Drowsy);
        assert!((optic.state(0).relay_gain - 1.0).abs() < 1e-6);
    }

    #[test]
    fn alert_is_orienting_times_the_lid() {
        // The collicular pulse is the orienting transient attenuated
        // by the lid — what to do with it is the body's own arousal
        // problem downstream, so the afferent reports it ungated.
        let mut optic = OpticNerve::with_name("/genesis_optic_nerve_test_alert_nope");
        optic.orienting = 0.5;
        assert_eq!(optic.alert_lc(0.0), 1.0);
        assert_eq!(
            optic.alert_lc(1.0),
            1.0,
            "arousal does not gate the afferent"
        );
        optic.set_lid(0.5);
        assert_eq!(optic.alert_lc(1.0), 0.5, "shut lids attenuate the pulse");
        optic.orienting = 0.0;
        assert_eq!(optic.alert_lc(1.0), 0.0, "no transient, no pulse");
    }

    #[test]
    fn pupil_constricts_to_light_and_dilates_to_dark() {
        let mut optic = OpticNerve::with_name("/genesis_optic_nerve_test_pupil_nope");
        // First call only seeds the clock — the resting diameter holds.
        optic.update_pupil(1_000, 0.3);
        assert_eq!(optic.state(1_000).pupil_mm, PUPIL_REST_MM);
        // Five seconds in darkness (illuminance channel at zero):
        // the reflex approaches the dark-adapted end of the range.
        for t in 1..=10 {
            optic.update_pupil(1_000 + t * 500, 0.0);
        }
        let dark = optic.state(6_000).pupil_mm;
        assert!(dark > 6.5, "dark-adapted pupil opens: {dark}");
        // Five seconds at a saturated photopic channel: fast
        // constriction toward ~3.5 mm.
        optic.illuminance = 1.0;
        for t in 1..=10 {
            optic.update_pupil(6_000 + t * 500, 0.0);
        }
        let bright = optic.state(11_000).pupil_mm;
        assert!(bright < 4.0, "light-adapted pupil closes: {bright}");
    }

    #[test]
    fn pupil_dilates_with_norepinephrine() {
        let mut optic = OpticNerve::with_name("/genesis_optic_nerve_test_pupil_ne_nope");
        optic.illuminance = 0.5;
        optic.update_pupil(1_000, 0.0);
        for t in 1..=20 {
            optic.update_pupil(1_000 + t * 250, 0.0);
        }
        let baseline = optic.state(6_000).pupil_mm;
        // The same light with LC tone saturated: the dilator pulls
        // against the sphincter's set point.
        for t in 1..=20 {
            optic.update_pupil(6_000 + t * 250, 1.0);
        }
        let aroused = optic.state(11_000).pupil_mm;
        assert!(
            aroused > baseline + 0.5,
            "NE widens the same scene's pupil: {baseline} -> {aroused}"
        );
    }

    #[test]
    fn pupil_constriction_outruns_dilation() {
        // Both nerves start at rest; one steps toward a bright target,
        // the other toward darkness. Same elapsed step: the
        // parasympathetic arc covers more of its travel.
        let mut constricting = OpticNerve::with_name("/genesis_optic_nerve_test_pc_nope");
        let mut dilating = OpticNerve::with_name("/genesis_optic_nerve_test_pd_nope");
        constricting.illuminance = 1.0;
        dilating.illuminance = 0.0;
        constricting.update_pupil(1_000, 0.0);
        dilating.update_pupil(1_000, 0.0);
        constricting.update_pupil(1_250, 0.0);
        dilating.update_pupil(1_250, 0.0);
        let target_c = PUPIL_MAX_MM - PUPIL_LIGHT_SPAN_MM * (1.0f32 + 9.0).log10();
        let target_d = PUPIL_MAX_MM;
        let frac_c =
            (PUPIL_REST_MM - constricting.state(1_250).pupil_mm) / (PUPIL_REST_MM - target_c);
        let frac_d = (dilating.state(1_250).pupil_mm - PUPIL_REST_MM) / (target_d - PUPIL_REST_MM);
        assert!(frac_c > 0.0 && frac_d > 0.0);
        assert!(
            frac_c > frac_d,
            "constriction covers more of its travel: {frac_c} vs {frac_d}"
        );
    }

    #[test]
    fn wire_is_sixty_six_bytes_and_carries_the_ocular_and_scene_state() {
        let mut optic = OpticNerve::with_name("/genesis_optic_nerve_test_wire_nope");
        optic.pupil_mm = 5.25;
        optic.accommodation_dpt = 2.5;
        optic.proto_objects = 4.0;
        optic.binding_coherence = 0.75;
        // The lid is voluntary state — the mind's own setting, not a
        // phase readout — so the wire test drives it through the
        // same setter the IPC command uses.
        optic.set_lid(0.5);
        let wire = optic.state(0).to_wire();
        assert_eq!(wire.len(), 66);
        let pupil = f32::from_le_bytes(wire[46..50].try_into().unwrap());
        assert!((pupil - 5.25).abs() < 1e-6, "pupil rides the wire: {pupil}");
        let dpt = f32::from_le_bytes(wire[50..54].try_into().unwrap());
        assert!((dpt - 2.5).abs() < 1e-6, "lens power rides the wire: {dpt}");
        let lid = f32::from_le_bytes(wire[54..58].try_into().unwrap());
        assert!((lid - 0.5).abs() < 1e-6, "the lid rides the wire: {lid}");
        let proto = f32::from_le_bytes(wire[58..62].try_into().unwrap());
        assert!(
            (proto - 4.0).abs() < 1e-6,
            "proto-objects ride the wire: {proto}"
        );
        let coh = f32::from_le_bytes(wire[62..66].try_into().unwrap());
        assert!(
            (coh - 0.75).abs() < 1e-6,
            "binding coherence rides the wire: {coh}"
        );
    }

    #[test]
    fn focus_distance_maps_to_dioptres() {
        let mut optic = OpticNerve::with_name("/genesis_optic_nerve_test_accom_nope");
        optic.set_focus_m(1.0);
        assert_eq!(optic.accom_target_dpt, 1.0);
        optic.set_focus_m(0.5);
        assert_eq!(optic.accom_target_dpt, 2.0);
        // Nearer than the ~17 cm near point clamps at the amplitude.
        optic.set_focus_m(0.05);
        assert_eq!(optic.accom_target_dpt, ACCOM_MAX_DPT);
        // Non-positive and non-finite distances relax to infinity.
        optic.set_focus_m(0.0);
        assert_eq!(optic.accom_target_dpt, 0.0);
        optic.set_focus_m(f32::NAN);
        assert_eq!(optic.accom_target_dpt, 0.0);
        optic.set_focus_m(f32::INFINITY);
        assert_eq!(optic.accom_target_dpt, 0.0);
    }

    #[test]
    fn accommodation_slews_toward_the_requested_power() {
        let mut optic = OpticNerve::with_name("/genesis_optic_nerve_test_slew_nope");
        // First call seeds the clock at the tonic rest position.
        optic.update_accommodation(1_000);
        assert_eq!(optic.state(1_000).accommodation_dpt, ACCOM_REST_DPT);
        // Request a 25 cm near point (4 D) and hold for three
        // seconds — the ciliary muscle covers most of the travel.
        optic.set_focus_m(0.25);
        for t in 1..=12 {
            optic.update_accommodation(1_000 + t * 250);
        }
        let dpt = optic.state(4_000).accommodation_dpt;
        assert!(dpt > 3.0, "near focus pulled in: {dpt}");
        // Release to infinity — the faster direction, so five seconds
        // brings the lens comfortably back near rest.
        optic.set_focus_m(f32::INFINITY);
        for t in 1..=20 {
            optic.update_accommodation(4_000 + t * 250);
        }
        let dpt = optic.state(9_000).accommodation_dpt;
        assert!(dpt < 1.5, "released back toward distance: {dpt}");
    }

    #[test]
    fn accommodation_releases_faster_than_it_pulls_in() {
        let mut near = OpticNerve::with_name("/genesis_optic_nerve_test_an_nope");
        let mut far = OpticNerve::with_name("/genesis_optic_nerve_test_af_nope");
        // Equal distances from target: near starts at rest (1 D) and
        // pulls toward 3 D; far starts at 5 D and releases toward 3 D.
        near.accom_target_dpt = 3.0;
        far.accommodation_dpt = 5.0;
        far.accom_target_dpt = 3.0;
        near.update_accommodation(1_000);
        far.update_accommodation(1_000);
        near.update_accommodation(1_250);
        far.update_accommodation(1_250);
        let frac_near = (near.state(1_250).accommodation_dpt - ACCOM_REST_DPT) / 2.0;
        let frac_far = (5.0 - far.state(1_250).accommodation_dpt) / 2.0;
        assert!(
            frac_far > frac_near,
            "release outruns pull-in: {frac_far} vs {frac_near}"
        );
    }

    #[cfg(not(target_os = "android"))]
    #[test]
    fn closed_lids_dim_the_oscillator_but_do_not_black_it_out() {
        // A bright blue frame — the melanopic channel reads high.
        let frame = [30u8, 40u8, 200u8].repeat(64 * 48);
        let (seg, name) = fake_nerve("lids", 64, 48, b"RGB3", &frame);
        let mut optic = OpticNerve::with_name(&name);
        optic.sample(10_000);
        optic.set_lid(1.0);
        let awake = optic.retinal_lux(10_000).expect("fresh frame");
        // Same bright room through the ~3% lid she sets herself for
        // sleep: the SCN drive collapses to a few percent —
        // entrained weakly, not abolished.
        optic.set_lid(0.03);
        let asleep = optic.retinal_lux(10_000).expect("still a reading");
        assert!(asleep > 0.0, "lids leak light, they do not black it out");
        assert!(
            asleep < awake * 0.1,
            "closed lids attenuate the RHT drive: {asleep} vs {awake}"
        );
        // Half-mast sits between.
        optic.set_lid(0.5);
        let drowsy = optic.retinal_lux(10_000).expect("still a reading");
        assert!(drowsy > asleep && drowsy < awake);
        drop(seg);
    }

    #[test]
    fn a_flash_through_closed_lids_still_reaches_the_colliculus() {
        let mut optic = OpticNerve::with_name("/genesis_optic_nerve_test_lidalert_nope");
        optic.orienting = 0.5;
        optic.set_lid(1.0);
        let awake = optic.alert_lc(1.0);
        // The sleep lid — the voluntary ~3% she sets herself.
        optic.set_lid(0.03);
        let asleep = optic.alert_lc(1.0);
        assert!(asleep > 0.0, "a transient leaks through shut lids");
        assert!(asleep < awake * 0.1, "but it is a whisper, not a shout");
    }

    #[test]
    fn sleep_pulls_the_pupil_to_miosis_not_dilation() {
        // Dark room, no NE — an awake pupil dark-adapts toward 8 mm;
        // the sleeping pupil constricts despite the same darkness.
        let mut optic = OpticNerve::with_name("/genesis_optic_nerve_test_miosis_nope");
        optic.illuminance = 0.0;
        optic.set_lid(1.0);
        optic.update_pupil(1_000, 0.0);
        for t in 1..=20 {
            optic.update_pupil(1_000 + t * 250, 0.0);
        }
        let awake_dark = optic.state(6_000).pupil_mm;
        assert!(awake_dark > 6.5, "awake in the dark dilates: {awake_dark}");
        // She closes the lid herself for sleep — central miosis
        // follows the lid, not the phase.
        optic.set_lid(0.03);
        for t in 1..=20 {
            optic.update_pupil(6_000 + t * 250, 0.0);
        }
        let asleep = optic.state(11_000).pupil_mm;
        assert!(
            (2.5..4.5).contains(&asleep),
            "the sleeping pupil is miotic, not dark-adapted: {asleep}"
        );
    }

    #[test]
    fn accommodation_relaxes_to_rest_in_sleep() {
        let mut optic = OpticNerve::with_name("/genesis_optic_nerve_test_accomsleep_nope");
        optic.update_accommodation(1_000);
        // Awake: a 25 cm near point pulls the lens to ~4 D.
        optic.set_focus_m(0.25);
        for t in 1..=12 {
            optic.update_accommodation(1_000 + t * 250);
        }
        assert!(optic.state(4_000).accommodation_dpt > 3.0);
        // Sleep is the lid she sets herself — below the closed
        // threshold the ciliary releases the pre-sleep demand.
        optic.set_lid(0.15);
        for t in 1..=20 {
            optic.update_accommodation(4_000 + t * 250);
        }
        assert_eq!(optic.accom_target_dpt, ACCOM_REST_DPT);
        let dpt = optic.state(9_000).accommodation_dpt;
        assert!(
            (dpt - ACCOM_REST_DPT).abs() < 0.3,
            "the lens relaxes to tonic rest: {dpt}"
        );
    }

    #[test]
    fn the_will_holds_the_lid_where_it_is_put() {
        let mut optic = OpticNerve::with_name("/genesis_optic_nerve_test_willlid_nope");
        optic.update_gate(MentalPhase::Active);
        // The lid is the mind's own setting — held, not momentary.
        assert!((optic.lid() - 1.0).abs() < 1e-6);
        optic.set_lid(0.05);
        assert!((optic.lid() - 0.05).abs() < 1e-6);
        // No phase owns a floor: sleep does not close the eye — she
        // does, through the same setter, and she can open it again.
        optic.update_gate(MentalPhase::NREM);
        assert!((optic.lid() - 0.05).abs() < 1e-6);
        optic.set_lid(1.0);
        assert!((optic.lid() - 1.0).abs() < 1e-6);
        // Held shut is held — requests clamp into [0, 1].
        optic.set_lid(0.0);
        assert_eq!(optic.lid(), 0.0);
        optic.set_lid(1.7);
        assert!((optic.lid() - 1.0).abs() < 1e-6);
    }

    #[cfg(not(target_os = "android"))]
    #[test]
    fn a_voluntary_close_dims_the_oscillator_too() {
        // The voluntary lid rides the same afference as the phase
        // lid — a bright room through held-shut lids feeds the SCN
        // weakly, like sleep.
        let frame = [30u8, 40u8, 200u8].repeat(64 * 48);
        let (seg, name) = fake_nerve("willlux", 64, 48, b"RGB3", &frame);
        let mut optic = OpticNerve::with_name(&name);
        optic.sample(10_000);
        optic.update_gate(MentalPhase::Active);
        let open = optic.retinal_lux(10_000).expect("fresh frame");
        optic.set_lid(0.05);
        let shut = optic.retinal_lux(10_000).expect("still a reading");
        assert!(shut > 0.0, "held lids leak light like sleeping lids");
        assert!(
            shut < open * 0.1,
            "a voluntary close attenuates the RHT drive: {shut} vs {open}"
        );
        drop(seg);
    }

    #[test]
    fn android_rgb_publication_uses_the_shared_optic_frame_contract() {
        // u64 storage gives the test buffer the alignment required by
        // the atomic seqlock word at offset zero.
        let mut storage = vec![0u64; (HEADER_SIZE + 8 * 6 * 3).div_ceil(8)];
        let base = storage.as_mut_ptr().cast::<u8>();
        let rgb: Vec<u8> = (0..8 * 6 * 3).map(|value| value as u8).collect();
        publish_android_frame(base, storage.len() * 8, 8, 6, &rgb)
            .expect("publish a valid Android RGB frame");

        // SAFETY: the test buffer is aligned u64 storage and contains
        // the full header and payload written by publish_android_frame.
        unsafe {
            let sequence = (*(base as *const AtomicU64)).load(Ordering::Acquire);
            assert_eq!(sequence, 2);
            assert_eq!(std::ptr::read_volatile(base.add(8) as *const u32), 8);
            assert_eq!(std::ptr::read_volatile(base.add(12) as *const u32), 6);
            let mut fourcc = [0u8; 4];
            std::ptr::copy_nonoverlapping(base.add(16), fourcc.as_mut_ptr(), 4);
            assert_eq!(&fourcc, b"RGB3");
            assert_eq!(
                std::ptr::read_volatile(base.add(20) as *const u32),
                rgb.len() as u32
            );
            assert_eq!(std::ptr::read_volatile(base.add(24) as *const u32), 24);
            assert_eq!(
                std::slice::from_raw_parts(base.add(HEADER_SIZE), rgb.len()),
                rgb.as_slice()
            );
        }
    }

    #[test]
    fn android_rgb_publication_rejects_bad_dimensions_and_payloads() {
        let mut storage = vec![0u64; (HEADER_SIZE + 64).div_ceil(8)];
        let base = storage.as_mut_ptr().cast::<u8>();
        assert!(publish_android_frame(base, storage.len() * 8, 0, 2, &[0; 12]).is_err());
        assert!(publish_android_frame(base, storage.len() * 8, 2, 2, &[0; 11]).is_err());
        assert!(publish_android_frame(base, HEADER_SIZE + 8, 2, 2, &[0; 12]).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_default_socket_is_the_only_candidate_unless_overridden() {
        // No override — one candidate, the default itself.
        assert_eq!(camera_candidates("/dev/video0"), vec!["/dev/video0"]);
        // An override leads, the default follows as fallback.
        assert_eq!(
            camera_candidates("/dev/video2"),
            vec!["/dev/video2", "/dev/video0"]
        );
    }
}
