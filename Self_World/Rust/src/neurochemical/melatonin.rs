//! Melatonin — circadian sleep-onset hormone.
//! Paired with `Self_World/hypothalamus/melatonin.py`.

pub const INDEX: usize = 17;
pub const NAME: &str = "melatonin";
pub const BASELINE: f32 = 0.10;
/// Physiological floor for `level`. Daytime melatonin is ~3–5 pg/mL
/// vs ~18–200 pg/mL at the 3 AM peak — a ~10–20× circadian swing,
/// the largest rhythmic range in the panel. The floor admits the
/// daytime nadir without literal zero (pineal output never fully
/// stops).
pub const LEVEL_MIN: f32 = 0.01;
/// Physiological ceiling for `level`. The nocturnal peak is the
/// top of the endogenous range; anything higher is a pharmacological
/// dose, not a state. 0.80 admits peak secretion while keeping the
/// scalar in the signaling regime.
pub const LEVEL_MAX: f32 = 0.80;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.4;
/// [MT1 (sleep onset), MT2 (circadian phase-shift)]
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [0.50, 0.50];
