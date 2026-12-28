//! Cortisol — HPA axis stress-drive state and MR/GR plasticity modulation.
//! Paired with `Self_World/hypothalamus/cortisol.py`.

pub const INDEX: usize = 6;
pub const NAME: &str = "cortisol";
pub const BASELINE: f32 = 0.0;
/// Physiological floor for `level`. The scalar models the stress
/// increment above the machine's resting operating state — its
/// documented baseline is literal zero, matching the circadian
/// nadir (~1–3 µg/dL ≈ trace). No positive floor: the nadir IS a
/// real physiological state, and pinning it would fabricate stress.
pub const LEVEL_MIN: f32 = 0.0;
/// Physiological ceiling for `level`. Normal diurnal peak is
/// ~5–25 µg/dL with stress surges to ~40; Cushing's (~50+) is
/// pathological, not a state to cap toward. The normalized rail
/// overstates the reachable range — 0.85 keeps the scalar in the
/// signaling regime.
pub const LEVEL_MAX: f32 = 0.85;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.5;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];
