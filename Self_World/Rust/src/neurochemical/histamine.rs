//! Histamine — wake promotion, tuberomammillary arousal drive.
//! Paired with `Self_World/hypothalamus/histamine.py`.

pub const INDEX: usize = 9;
pub const NAME: &str = "histamine";
pub const BASELINE: f32 = 0.30;
/// Physiological floor for `level`. TMN histamine neurons are
/// wake-active and reach minimum firing in REM — but CSF histamine
/// stays measurable (it does not convey sleep pressure; it marks
/// vigilance). 0.02 admits the sleep trough without literal zero.
pub const LEVEL_MIN: f32 = 0.02;
/// Physiological ceiling for `level`. CSF histamine rises with
/// sustained wakefulness and sleep deprivation but plateaus —
/// histamine encodes the wake STATE, not homeostatic pressure, so
/// it does not climb without bound the way adenosine does. 0.85
/// admits peak vigilance without pinning.
pub const LEVEL_MAX: f32 = 0.85;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 1.0;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];
