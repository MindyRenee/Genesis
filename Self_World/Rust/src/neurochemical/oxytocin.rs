//! Oxytocin — social bonding, trust, stress buffering.
//! Paired with `Self_World/hypothalamus/oxytocin.py`.

pub const INDEX: usize = 7;
pub const NAME: &str = "oxytocin";
pub const BASELINE: f32 = 0.25;
/// Physiological floor for `level`. Basal plasma oxytocin is
/// ~1–4 pmol/L — low but never zero (constitutive magnocellular
/// firing persists). 0.05 sits under basal tone without permitting
/// literal depletion.
pub const LEVEL_MIN: f32 = 0.05;
/// Physiological ceiling for `level`. Bonding/orgasm/lactation
/// surges reach ~10–20× basal — the widest dynamic range among the
/// peptides here — but are brief pulsatile events, not sustained
/// states. 0.85 admits the surge while staying sub-rail.
pub const LEVEL_MAX: f32 = 0.85;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.7;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];
