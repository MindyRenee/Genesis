//! Acetylcholine — attention, encoding, cortical activation.
//! Paired with `Self_World/basal_forebrain/acetylcholine.py`.

pub const INDEX: usize = 3;
pub const NAME: &str = "acetylcholine";
pub const BASELINE: f32 = 0.35;
/// Physiological floor for `level`. Cortical/basal-forebrain ACh is
/// lowest in NREM (~0.34 pmol/10 min vs ~0.77 in REM — roughly a
/// 2.3× state swing) but never absent: tonically active cholinergic
/// neurons and incomplete AChE clearance keep a measurable floor.
/// 0.05 sits under the NREM trough.
pub const LEVEL_MIN: f32 = 0.05;
/// Physiological ceiling for `level`. REM and active waking reach
/// ~2–4× the NREM baseline (hippocampal REM up to ~4× SWS); AChE
/// hydrolysis is among the fastest clearance pathways in the brain,
/// capping sustained levels well below the rail. 0.85 leaves
/// headroom for phasic arousal bursts.
pub const LEVEL_MAX: f32 = 0.85;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 1.2;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];
