//! Dopamine — reward prediction error, motivation, salience.
//! Paired with `Self_World/basal_ganglia/dopamine.py`.

pub const INDEX: usize = 0;
pub const NAME: &str = "dopamine";
pub const BASELINE: f32 = 0.35;
/// Physiological floor for `level`. Extracellular dopamine never
/// reaches absolute zero in vivo — residual tonic firing and glial
/// release maintain trace tone even in depletion states (Parkinson's,
/// reserpine), and autoreceptors need some ligand to read. 0.02 keeps
/// a measurable trace without letting the scalar collapse.
pub const LEVEL_MIN: f32 = 0.02;
/// Physiological ceiling for `level`. Reward-saturating phasic bursts
/// are the largest physiological excursions (~2–3× tonic), far below
/// the normalized rail — a level pinned at 1.0 is a supraphysiological
/// dose, not a state. 0.92 leaves headroom so the dynamics never
/// saturate against the cap.
pub const LEVEL_MAX: f32 = 0.92;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 1.2;
/// [D1 (excitatory, Gs-coupled), D2 (inhibitory, Gi-coupled)]
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [0.50, 0.50];
