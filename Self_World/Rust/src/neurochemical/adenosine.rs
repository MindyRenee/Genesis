//! Adenosine — sleep pressure, metabolic fatigue accumulation.
//! Paired with `Self_World/basal_forebrain/adenosine.py`.

pub const INDEX: usize = 10;
pub const NAME: &str = "adenosine";
pub const BASELINE: f32 = 0.20;
/// Physiological floor for `level`. Process S clears toward its
/// lower asymptote across sleep — a well-rested brain still carries
/// residual adenosine tone (~30 nM awake baseline in the literature),
/// and A1 receptors need ligand to read. 0.05 sits under the
/// glymphatic floor without permitting literal zero.
pub const LEVEL_MIN: f32 = 0.05;
/// Physiological ceiling for `level`. The model's own homeostat
/// (`h_from_adenosine`) defines adenosine's range as resting 0.20
/// to upper asymptote 0.95 — the saturating exponential of Process S
/// cannot exceed it. 0.95 IS the documented biological ceiling.
pub const LEVEL_MAX: f32 = 0.95;
/// A1 receptors resist rapid downregulation (several-hour half-life).
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.3;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];
