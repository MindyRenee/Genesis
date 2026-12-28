//! Glutamate — primary excitatory neurotransmitter (E/I balance).
//! Paired with `Self_World/frontal_lobe/glutamate.py`.

pub const INDEX: usize = 5;
pub const NAME: &str = "glutamate";
pub const BASELINE: f32 = 0.60;
/// Physiological floor for `level`. Ambient extracellular glutamate
/// is the tightest-clamped signal in the brain — high-affinity
/// astrocytic/neuronal uptake holds it in a ~2–4× band
/// (~0.5–5 μM microdialysis range). It cannot deplete: even "low"
/// states sit well above the thermodynamic floor. 0.35 sits under
/// the lowest attested ambient band.
pub const LEVEL_MIN: f32 = 0.35;
/// Physiological ceiling for `level`. Above ~10–20 μM ambient,
/// glutamate leaves signaling and enters excitotoxicity — astrocytic
/// uptake fails first. That pathological boundary, not the rail, is
/// the real cap; 0.90 keeps the scalar in the signaling regime with
/// headroom for bursts.
pub const LEVEL_MAX: f32 = 0.90;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 1.0;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];
