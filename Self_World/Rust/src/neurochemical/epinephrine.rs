//! Epinephrine — adrenaline; fast sympathetic stress response.
//! Paired with `Self_World/brainstem/epinephrine.py`.

pub const INDEX: usize = 16;
pub const NAME: &str = "epinephrine";
pub const BASELINE: f32 = 0.15;
/// Physiological floor for `level`. Resting plasma epinephrine is
/// ~10–80 pg/mL — frequently near the assay floor, effectively
/// absent until the adrenal medulla is recruited. 0.01 admits the
/// quiescent state.
pub const LEVEL_MIN: f32 = 0.01;
/// Physiological ceiling for `level`. Fight-or-flight surges raise
/// epinephrine ~10–50× over rest — the largest fold-change in the
/// panel — but they are brief sympathetic events. 0.80 admits the
/// surge while staying sub-rail.
pub const LEVEL_MAX: f32 = 0.80;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 1.1;
/// [alpha-AR (vasoconstriction), beta-AR (cardiac)]
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [0.50, 0.50];
