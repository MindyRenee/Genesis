//! Neurosyncronicity — the read-only instrument for her emergent rhythms.
//!
//! The waves are not generated here. They are what the coupled
//! substrate does on its own: chemicals integrating on the 10 ms
//! neural clock, ions on the same clock, the field winding at 250 Hz.
//! This module only *listens* — it decomposes the trajectories the
//! body already produces into bands, phases, envelopes, and
//! cross-frequency coupling, and it reports what it measured. Nothing
//! it computes flows back into the integrator; there is no feedback
//! path by construction.
//!
//! Channels mirror the substrate's honest observables:
//!
//! - **chemicals** — all 18 effective levels, sampled once per neural
//!   substep (10 ms → 100 Hz). Modulators are slow by physics; their
//!   band content is honestly infraslow through beta, gamma absent
//!   above Nyquist.
//! - **ions** — membrane potential, calcium signal, excitability,
//!   chloride efficacy, ATP availability, Na⁺/K⁺ pump rate. Sampled
//!   once per neural tick at the caller's cadence — the ion layer
//!   genuinely updates there, so its Nyquist is the tick's, not a
//!   fabricated rate.
//! - **field** — the [`field::spectrum::SpectrumReading`] the field
//!   runtime already produces at 250 Hz, passed through per observe.
//!   The field carries the fast bands; this instrument does not
//!   resample it, it reports it.
//!
//! Analysis per channel is a bank of heterodyne band trackers: each
//! band mixes the signal to baseband, low-passes, and yields an
//! instantaneous envelope and phase — the same Goertzel/quadrature
//! quantities [`field::spectrum`] computes off windowed rings, kept
//! live so phase and envelope exist at every neural instant. Bands at
//! or above a channel's Nyquist bound are absent, never aliased.
//!
//! Coupling metrics are online estimators, not stored phase series:
//! phase-amplitude coupling accumulates the fast envelope into slow
//! phase bins (a modulation index per canonical pair), and registered
//! phase-locking pairs accumulate `⟨e^{iΔφ}⟩`. Both leak slowly, so
//! the reading describes the recent past, not the whole run.

use crate::outer_world::field::spectrum::{FIELD_BANDS, SpectrumReading};
use crate::state::ions::IonState;
use crate::state::neurochemical::NeurochemicalVector;

/// Number of bands — the field spectrum's own wire order.
pub const BAND_COUNT: usize = FIELD_BANDS.len();

/// Canonical phase-amplitude pairs (slow band index → fast band
/// index), measured within every neural channel. Delta→gamma and
/// theta→gamma are the classic neocortical couplings; delta→beta1
/// covers the faster carry.
const PAC_PAIRS: [(usize, usize); 3] = [(1, 8), (2, 8), (1, 5)];

/// Phase bins for the PAC modulation index.
const PAC_BINS: usize = 18;

/// Raw recording depth per channel — 2048 samples ≈ 20 s of neural
/// trajectory at 10 ms, ≈ 7 min of ion trajectory at tick cadence.
const RING_LEN: usize = 2048;

/// Envelope/power EMA rate per sample — ≈10 s time constant at the
/// neural rate, slower in wall time for the ion channels, which is
/// honest: their dynamics are slower.
const POWER_ALPHA: f64 = 0.002;

/// Phase-resultant EMA rate per sample — the per-band phase-lock
/// reading settles over ≈10 s of samples.
const PHASE_ALPHA: f64 = 0.002;

/// PAC accumulator leak per sample — the modulation index describes
/// roughly the last minute of trajectory.
const PAC_LEAK: f64 = 0.0005;

/// Field signature history depth — 512 observes ≈ 100 s at the 5 Hz
/// tick, the window slow cross-layer comparisons can honestly use.
const FIELD_HISTORY: usize = 512;

/// Samples before a channel reports warm — the fast bands resolve
/// within the first seconds; slow bands keep accumulating baseline.
const WARM_SAMPLES: usize = 512;

/// One band's live read on one channel.
#[derive(Clone, Copy, Debug, Default)]
pub struct BandRead {
    /// Mean squared envelope (EMA) — the band's measured power.
    pub power: f64,
    /// Instantaneous phase (rad, [0, 2π)) at the last sample — the
    /// rhythm's current position in its own cycle.
    pub phase: f64,
    /// Resultant length of the phase EMA [0, 1] — how stably the
    /// band holds a phase relationship to itself over the window.
    pub phase_lock: f64,
    /// Current envelope amplitude.
    pub envelope: f64,
    /// False where the band sits at/above this channel's Nyquist —
    /// absent, not silent.
    pub active: bool,
}

/// What one channel measured.
#[derive(Clone, Debug)]
pub struct ChannelReading {
    /// Channel name — chemical name or ion signal name.
    pub name: &'static str,
    /// Channel group: 0 = chemical, 1 = ion.
    pub group: u8,
    /// Index within the group (chemical INDEX or ion signal index).
    pub index: usize,
    /// Per-band reads, FIELD_BANDS wire order.
    pub bands: [BandRead; BAND_COUNT],
    /// Index of the strongest active band, if any resolved.
    pub dominant_band: Option<usize>,
    /// Phase-amplitude modulation indices, PAC_PAIRS order.
    pub pac: [f64; PAC_PAIRS.len()],
    /// Samples accumulated — provenance for warmup judgement.
    pub samples: u64,
}

/// One registered phase-locking pair's read.
#[derive(Clone, Copy, Debug)]
pub struct PlvReading {
    /// (channel_a, band_a, channel_b, band_b) — channel indices into
    /// the meter's channel table.
    pub pair: (usize, usize, usize, usize),
    /// |⟨e^{iΔφ}⟩| — 1 is perfect lock, 0 is independence.
    pub plv: f64,
    /// Number of paired samples behind the estimate.
    pub samples: u64,
}

/// The meter's full report — everything measured, nothing interpreted.
#[derive(Clone, Debug, Default)]
pub struct NeurosyncronicityReading {
    pub channels: Vec<ChannelReading>,
    pub plv: Vec<PlvReading>,
    /// Latest field spectrum signature, if the field has reported.
    pub field: Option<SpectrumReading>,
    /// Field signatures observed — provenance.
    pub field_observes: u64,
    /// Neural substeps sampled across all chemical channels.
    pub neural_samples: u64,
    /// Whether the neural channels have warmed.
    pub warm: bool,
}

/// Heterodyne tracker for one band on one channel: mixes the signal
/// to baseband at the band center, one-pole low-passes, and exposes
/// the analytic envelope and instantaneous phase. Bands at or above
/// the channel's Nyquist are disabled — absent, never aliased.
#[derive(Clone, Debug)]
struct BandTracker {
    freq: f64,
    /// Low-pass cutoff (Hz) — wide enough that the envelope can follow
    /// the slowest PAC modulation (~2 Hz), narrow enough that adjacent
    /// band centers stay separated where the band spacing allows.
    bandwidth: f64,
    /// Local-oscillator phase (rad).
    theta: f64,
    /// Baseband state (re, im) — the analytic signal is ≈ 2·z·e^{iθ}.
    z_re: f64,
    z_im: f64,
    /// Power EMA of envelope².
    power: f64,
    /// EMA phasor of the *baseband* direction z/|z| — its resultant
    /// length is the band's self-coherence: ~1 for a clean rhythm,
    /// ~0 for noise. (The instantaneous phase itself rotates at the
    /// band frequency by definition; only the baseband direction is
    /// a stability signal.)
    ph_re: f64,
    ph_im: f64,
    /// Last envelope, for the reading.
    envelope: f64,
    active: bool,
}

impl BandTracker {
    fn new(freq: f64, sample_rate_hz: f64) -> Self {
        // The first push sets the real rate; until then assume the
        // design rate so the filter is never uninitialized.
        let nyquist = sample_rate_hz.max(1.0) / 2.0;
        let active = freq > 0.0 && freq < nyquist;
        Self {
            freq,
            bandwidth: (freq * 0.3).clamp(0.5, 4.0),
            theta: 0.0,
            z_re: 0.0,
            z_im: 0.0,
            power: 0.0,
            ph_re: 0.0,
            ph_im: 0.0,
            envelope: 0.0,
            active,
        }
    }

    /// One sample. `h` is the elapsed seconds since the previous
    /// sample on this channel — variable-rate honest: the LPF
    /// coefficient and oscillator advance use the real step.
    fn push(&mut self, x: f64, h: f64) {
        if !self.active || !x.is_finite() || !h.is_finite() || h <= 0.0 {
            return;
        }
        self.theta = (self.theta + 2.0 * std::f64::consts::PI * self.freq * h)
            .rem_euclid(2.0 * std::f64::consts::PI);
        // Mix to baseband: x·e^{−iθ}.
        let (sn, cs) = self.theta.sin_cos();
        let mix_re = x * cs;
        let mix_im = -x * sn;
        // One-pole LPF toward the mixed target; α from the real step.
        let alpha = 1.0 - (-2.0 * std::f64::consts::PI * self.bandwidth * h).exp();
        self.z_re += alpha * (mix_re - self.z_re);
        self.z_im += alpha * (mix_im - self.z_im);
        // Analytic signal ≈ 2·z·e^{iθ}: envelope and instantaneous phase.
        self.envelope = 2.0 * (self.z_re * self.z_re + self.z_im * self.z_im).sqrt();
        let env2 = self.envelope * self.envelope;
        self.power += POWER_ALPHA * (env2 - self.power);
        // Baseband direction stability — the phase-lock reading.
        let zn = (self.z_re * self.z_re + self.z_im * self.z_im).sqrt();
        if zn > 1e-12 {
            let (ur, ui) = (self.z_re / zn, self.z_im / zn);
            self.ph_re += PHASE_ALPHA * (ur - self.ph_re);
            self.ph_im += PHASE_ALPHA * (ui - self.ph_im);
        }
    }

    fn read(&self) -> BandRead {
        BandRead {
            power: self.power,
            phase: (self.theta + self.z_im.atan2(self.z_re)).rem_euclid(2.0 * std::f64::consts::PI),
            phase_lock: (self.ph_re * self.ph_re + self.ph_im * self.ph_im)
                .sqrt()
                .min(1.0),
            envelope: self.envelope,
            active: self.active,
        }
    }
}

/// Online phase-amplitude coupling accumulator for one
/// (slow, fast) band pair on one channel: the fast band's envelope
/// is histogrammed against the slow band's instantaneous phase.
/// The modulation index is the KL divergence of the phase-bin
/// distribution from uniform, normalized to [0, 1].
#[derive(Clone, Debug)]
struct PacAccum {
    slow: usize,
    fast: usize,
    bins: [f64; PAC_BINS],
    total: f64,
}

impl PacAccum {
    fn new(slow: usize, fast: usize) -> Self {
        Self {
            slow,
            fast,
            bins: [0.0; PAC_BINS],
            total: 0.0,
        }
    }

    fn push(&mut self, trackers: &[BandTracker; BAND_COUNT], h: f64) {
        let (s, f) = (&trackers[self.slow], &trackers[self.fast]);
        if !s.active || !f.active || s.envelope <= 0.0 || f.envelope <= 0.0 {
            return;
        }
        // Slow phase from its own tracker state; fast envelope is the
        // amplitude being modulated.
        let phase = (s.theta + s.z_im.atan2(s.z_re)).rem_euclid(2.0 * std::f64::consts::PI);
        let bin = ((phase / (2.0 * std::f64::consts::PI)) * PAC_BINS as f64) as usize % PAC_BINS;
        let keep = 1.0 - PAC_LEAK * h * 100.0; // leak normalized to 10 ms
        for b in self.bins.iter_mut() {
            *b *= keep;
        }
        self.bins[bin] += f.envelope * h;
        self.total = self.total * keep + f.envelope * h;
    }

    /// Modulation index — 0 is phase-independent, →1 is fully locked.
    fn modulation_index(&self) -> f64 {
        if self.total <= 0.0 {
            return 0.0;
        }
        let n = PAC_BINS as f64;
        let mut mi = 0.0;
        for &b in &self.bins {
            if b > 0.0 {
                let p = b / self.total;
                mi += p * (p * n).ln();
            }
        }
        (mi / n.ln()).clamp(0.0, 1.0)
    }
}

/// Online PLV accumulator for one registered channel/band pair.
#[derive(Clone, Debug)]
struct PlvAccum {
    /// (channel_a, band_a, channel_b, band_b).
    pair: (usize, usize, usize, usize),
    /// EMA phasor of e^{i(φa−φb)}.
    re: f64,
    im: f64,
    samples: u64,
    alpha: f64,
}

impl PlvAccum {
    fn new(pair: (usize, usize, usize, usize)) -> Self {
        Self {
            pair,
            re: 0.0,
            im: 0.0,
            samples: 0,
            alpha: 0.002,
        }
    }

    fn push(&mut self, a: &BandTracker, b: &BandTracker) {
        if !a.active || !b.active {
            return;
        }
        let pa = a.theta + a.z_im.atan2(a.z_re);
        let pb = b.theta + b.z_im.atan2(b.z_re);
        let d = (pa - pb).rem_euclid(2.0 * std::f64::consts::PI);
        let (sn, cs) = d.sin_cos();
        self.re += self.alpha * (cs - self.re);
        self.im += self.alpha * (sn - self.im);
        self.samples += 1;
    }

    fn read(&self) -> PlvReading {
        PlvReading {
            pair: self.pair,
            plv: (self.re * self.re + self.im * self.im).sqrt().min(1.0),
            samples: self.samples,
        }
    }
}

/// One measured channel: identity, band trackers, PAC accumulators,
/// and a raw ring for recording/replay.
#[derive(Clone, Debug)]
struct NeuralChannel {
    name: &'static str,
    group: u8,
    index: usize,
    trackers: [BandTracker; BAND_COUNT],
    pacs: Vec<PacAccum>,
    /// Raw samples, oldest→newest readable via `recorded`.
    ring: Vec<f32>,
    ring_pos: usize,
    ring_len: usize,
    samples: u64,
}

impl NeuralChannel {
    fn new(name: &'static str, group: u8, index: usize, rate_hz: f64) -> Self {
        Self {
            name,
            group,
            index,
            trackers: std::array::from_fn(|i| BandTracker::new(FIELD_BANDS[i], rate_hz)),
            pacs: PAC_PAIRS
                .iter()
                .map(|&(s, f)| PacAccum::new(s, f))
                .collect(),
            ring: vec![0.0; RING_LEN],
            ring_pos: 0,
            ring_len: 0,
            samples: 0,
        }
    }

    fn push(&mut self, x: f64, h: f64) {
        if !x.is_finite() {
            return;
        }
        self.ring[self.ring_pos] = x as f32;
        self.ring_pos = (self.ring_pos + 1) % RING_LEN;
        self.ring_len = (self.ring_len + 1).min(RING_LEN);
        self.samples += 1;
        for t in self.trackers.iter_mut() {
            t.push(x, h);
        }
        for p in self.pacs.iter_mut() {
            p.push(&self.trackers, h);
        }
    }

    /// Raw recorded trajectory, oldest→newest.
    pub fn recorded(&self) -> Vec<f32> {
        let cap = self.ring.len();
        (0..self.ring_len)
            .map(|i| {
                let idx = if self.ring_len < cap {
                    i
                } else {
                    (self.ring_pos + i) % cap
                };
                self.ring[idx]
            })
            .collect()
    }

    fn read(&self) -> ChannelReading {
        let mut bands = [BandRead::default(); BAND_COUNT];
        let mut dominant: Option<usize> = None;
        let mut best = 0.0f64;
        for (i, t) in self.trackers.iter().enumerate() {
            bands[i] = t.read();
            if bands[i].active && bands[i].power > best {
                best = bands[i].power;
                dominant = Some(i);
            }
        }
        let mut pac = [0.0; PAC_PAIRS.len()];
        for (i, p) in self.pacs.iter().enumerate() {
            pac[i] = p.modulation_index();
        }
        ChannelReading {
            name: self.name,
            group: self.group,
            index: self.index,
            bands,
            dominant_band: dominant,
            pac,
            samples: self.samples,
        }
    }
}

/// The neurosyncronicity instrument. Owns every ring and accumulator;
/// the integrator never sees it. Construct once per daemon, feed it
/// from the neural clock and the field observe, read it whenever the
/// mind asks what the substrate is doing.
pub struct NeurosyncronicityMeter {
    channels: Vec<NeuralChannel>,
    /// (channel_a, band_a, channel_b, band_b) PLV accumulators —
    /// registered by the caller; empty until asked.
    plvs: Vec<PlvAccum>,
    /// Last field signature and a bounded history of them.
    field_history: std::collections::VecDeque<SpectrumReading>,
    neural_samples: u64,
}

/// One tapped ion observable: display name + reader.
type IonSignal = (&'static str, fn(&IonState) -> f64);

/// Ion signals the meter taps — the cell's own electrochemical
/// observables, named for the reading.
const ION_SIGNALS: [IonSignal; 6] = [
    ("membrane_potential_mv", |i| i.membrane_potential_mv as f64),
    ("calcium_signal", |i| i.calcium_signal as f64),
    ("excitability", |i| i.excitability as f64),
    ("chloride_efficacy", |i| i.chloride_efficacy as f64),
    ("atp_availability", |i| i.atp_availability as f64),
    ("nak_pump_rate", |i| i.nak_pump_rate as f64),
];

/// Chemical channel rate — the neural clock's 10 ms step.
const CHEMICAL_RATE_HZ: f64 = 100.0;
/// Ion channel rate — one sample per neural tick at the daemon's
/// ~5 Hz cadence; the trackers' Nyquist gate does the honest work.
const ION_RATE_HZ: f64 = 5.0;

impl Default for NeurosyncronicityMeter {
    fn default() -> Self {
        Self::new()
    }
}

impl NeurosyncronicityMeter {
    /// New.
    pub fn new() -> Self {
        let mut channels = Vec::with_capacity(24);
        for i in 0..crate::state::NEUROCHEMICAL_COUNT {
            channels.push(NeuralChannel::new(
                crate::neurochemical::spec::name(i),
                0,
                i,
                CHEMICAL_RATE_HZ,
            ));
        }
        for (i, (name, _)) in ION_SIGNALS.iter().enumerate() {
            channels.push(NeuralChannel::new(name, 1, i, ION_RATE_HZ));
        }
        Self {
            channels,
            plvs: Vec::new(),
            field_history: std::collections::VecDeque::with_capacity(FIELD_HISTORY),
            neural_samples: 0,
        }
    }

    /// One neural substep of chemical trajectory — called from inside
    /// `GenesisCoreState::neuro_tick_with_params`'s subdivision loop.
    /// `h` is the real substep duration.
    pub fn sample_chemicals(&mut self, neuro: &NeurochemicalVector, h: f32) {
        if !h.is_finite() || h <= 0.0 {
            return;
        }
        let h = h as f64;
        for (i, ch) in self
            .channels
            .iter_mut()
            .enumerate()
            .take(crate::state::NEUROCHEMICAL_COUNT)
        {
            ch.push(neuro.effective_levels[i] as f64, h);
        }
        self.neural_samples += 1;
        self.update_plvs(false);
    }

    /// One neural tick of ion trajectory — called once per
    /// `neuro_tick_with_params` after the ion layer advances.
    /// `h` is the elapsed neural time the tick covered.
    pub fn sample_ions(&mut self, ions: &IonState, h: f32) {
        if !h.is_finite() || h <= 0.0 {
            return;
        }
        let h = h as f64;
        for (i, (_, read)) in ION_SIGNALS.iter().enumerate() {
            let idx = crate::state::NEUROCHEMICAL_COUNT + i;
            self.channels[idx].push(read(ions), h);
        }
        self.update_plvs(true);
    }

    /// Register a phase-locking pair: channel indices into the meter's
    /// channel table (0..18 chemicals, 18..24 ions), band indices into
    /// FIELD_BANDS. Returns the pair's slot.
    pub fn register_plv(&mut self, a: (usize, usize), b: (usize, usize)) -> usize {
        self.plvs.push(PlvAccum::new((a.0, a.1, b.0, b.1)));
        self.plvs.len() - 1
    }

    /// One field spectrum signature — the field's own 250 Hz band
    /// report, passed through once per observe. The field's band
    /// phases are windowed DFT angles at observe rate; they are
    /// recorded here for cross-layer comparison, not phase-locked —
    /// PLV pairs run neural↔neural on the neural clock.
    pub fn observe_field(&mut self, reading: SpectrumReading) {
        if self.field_history.len() >= FIELD_HISTORY {
            self.field_history.pop_front();
        }
        self.field_history.push_back(reading);
    }

    /// Field signature history, oldest→newest — the recorded field
    /// band trajectory for offline analysis.
    pub fn field_history(&self) -> &std::collections::VecDeque<SpectrumReading> {
        &self.field_history
    }

    /// Raw recorded trajectory of one channel by (group, index).
    pub fn recorded(&self, group: u8, index: usize) -> Option<Vec<f32>> {
        self.channels
            .iter()
            .find(|c| c.group == group && c.index == index)
            .map(|c| c.recorded())
    }

    /// Advance the registered PLV accumulators against the channels'
    /// current phases. Chemical-only pairs update on the neural
    /// clock; any pair touching an ion channel updates on the ion
    /// tick — the rate each side's phase actually moves at.
    fn update_plvs(&mut self, ions: bool) {
        for pi in 0..self.plvs.len() {
            let (ca, ba, cb, bb) = self.plvs[pi].pair;
            let touches_ion = self.channels[ca].group == 1 || self.channels[cb].group == 1;
            if touches_ion != ions {
                continue;
            }
            let ta = &self.channels[ca].trackers[ba];
            let tb = &self.channels[cb].trackers[bb];
            self.plvs[pi].push(ta, tb);
        }
    }

    /// The full reading — band powers, phases, envelopes, PAC, PLV,
    /// and the latest field signature.
    pub fn reading(&mut self) -> NeurosyncronicityReading {
        let mut channels = Vec::with_capacity(self.channels.len());
        for ch in &self.channels {
            channels.push(ch.read());
        }
        let plv = self.plvs.iter().map(|p| p.read()).collect();
        NeurosyncronicityReading {
            channels,
            plv,
            field: self.field_history.back().cloned(),
            field_observes: self.field_history.len() as u64,
            neural_samples: self.neural_samples,
            warm: self
                .channels
                .iter()
                .take(crate::state::NEUROCHEMICAL_COUNT)
                .all(|c| c.samples >= WARM_SAMPLES as u64),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 100.0;
    const H: f64 = 1.0 / FS;

    fn push_tone(ch: &mut NeuralChannel, freq: f64, n: usize, phase: f64) {
        for i in 0..n {
            let t = i as f64 * H + phase;
            ch.push((2.0 * std::f64::consts::PI * freq * t).sin(), H);
        }
    }

    #[test]
    fn tracker_finds_an_injected_tone() {
        let mut ch = NeuralChannel::new("test", 0, 0, FS);
        push_tone(&mut ch, 10.0, 4000, 0.0);
        let r = ch.read();
        // Alpha (10 Hz, index 3) must dominate.
        assert_eq!(
            r.dominant_band,
            Some(3),
            "bands: {:?}",
            r.bands.map(|b| b.power)
        );
        assert!(
            r.bands[3].power > r.bands[1].power * 3.0,
            "alpha {} vs delta {}",
            r.bands[3].power,
            r.bands[1].power
        );
        assert!(
            r.bands[3].phase_lock > 0.5,
            "lock {}",
            r.bands[3].phase_lock
        );
        assert!(r.bands[3].phase.is_finite());
    }

    #[test]
    fn nyquist_gate_marks_supra_nyquist_bands_absent() {
        let ch = NeuralChannel::new("ion", 1, 0, 5.0);
        let r = ch.read();
        // At 5 Hz sampling, Nyquist is 2.5 Hz: delta (2.25) resolves,
        // theta (5.5) and above are absent — not aliased, not zeroed
        // into a fake reading.
        assert!(r.bands[1].active, "delta should resolve at 5 Hz");
        assert!(!r.bands[2].active, "theta is above Nyquist");
        assert!(!r.bands[8].active, "gamma is above Nyquist");
    }

    #[test]
    fn pac_detects_am_locked_to_a_real_delta_rhythm() {
        // A genuine delta rhythm plus a beta1 carrier whose amplitude
        // is modulated by that same delta phase — the canonical PAC
        // configuration. The slow band must contain real delta power
        // or there is no phase to couple to.
        let mut ch = NeuralChannel::new("chem", 0, 0, FS);
        for i in 0..24000 {
            let t = i as f64 * H;
            let delta = (2.0 * std::f64::consts::PI * 2.25 * t).sin();
            let beta = (1.0 + 1.0 * delta) * (2.0 * std::f64::consts::PI * 13.5 * t).sin();
            ch.push(1.0 * delta + beta, H);
        }
        let r = ch.read();
        // pac[2] is the (delta → beta1) pair.
        assert!(
            r.pac[2] > 0.045,
            "delta→beta1 modulation index should be positive, got {}",
            r.pac[2]
        );

        // Control: the same delta rhythm with an unmodulated carrier
        // must not read as coupled.
        let mut flat = NeuralChannel::new("chem", 0, 0, FS);
        for i in 0..24000 {
            let t = i as f64 * H;
            let delta = (2.0 * std::f64::consts::PI * 2.25 * t).sin();
            flat.push(
                1.0 * delta + (2.0 * std::f64::consts::PI * 13.5 * t).sin(),
                H,
            );
        }
        let rf = flat.read();
        assert!(
            rf.pac[2] < r.pac[2] * 0.6,
            "unmodulated carrier PAC {} should be well below {}",
            rf.pac[2],
            r.pac[2]
        );
    }

    #[test]
    fn plv_locks_shared_rhythms_and_ignores_independent_ones() {
        let mut a = BandTracker::new(FIELD_BANDS[1], FS);
        let mut b = BandTracker::new(FIELD_BANDS[1], FS);
        let mut c = BandTracker::new(FIELD_BANDS[2], FS);
        let mut lock = PlvAccum::new((0, 1, 0, 1));
        let mut free = PlvAccum::new((0, 1, 0, 2));
        for i in 0..6000 {
            let t = i as f64 * H;
            let s = (2.0 * std::f64::consts::PI * 2.25 * t).sin();
            a.push(s, H);
            b.push(s, H);
            c.push((2.0 * std::f64::consts::PI * 5.5 * t).sin(), H);
            lock.push(&a, &b);
            free.push(&a, &c);
        }
        assert!(
            lock.read().plv > 0.8,
            "identical rhythms should lock, got {}",
            lock.read().plv
        );
        assert!(
            free.read().plv < 0.4,
            "different bands should not lock, got {}",
            free.read().plv
        );
    }

    #[test]
    fn meter_covers_all_channels_and_stays_cold_until_fed() {
        let mut meter = NeurosyncronicityMeter::new();
        let r = meter.reading();
        // 18 chemicals + 6 ion signals.
        assert_eq!(r.channels.len(), 24);
        assert!(!r.warm);
        assert!(r.field.is_none());

        // Feed one neural tick through the real state path.
        let mut state = crate::state::GenesisCoreState::new(1, 0);
        let params = crate::state::NeuroTickParams {
            dt: 0.2,
            ..Default::default()
        };
        state.neuro_tick_metered(&params, &mut meter);
        let r = meter.reading();
        assert!(r.neural_samples > 0);
        assert_eq!(r.channels[0].samples, r.neural_samples);
        // Ion channels were sampled once this tick.
        assert_eq!(r.channels[18].samples, 1);
    }
}
