//! Orexin — hypocretin; wake-state stabilization and arousal drive.
//! Paired with `Self_World/hypothalamus/orexin.py`.

pub const INDEX: usize = 15;
pub const NAME: &str = "orexin";
pub const BASELINE: f32 = 0.30;
/// Physiological floor for `level`. Orexin neurons are wake-active
/// and SILENT during sleep — narcolepsy is literally their loss.
/// CSF hypocretin-1 stays measurable at trace levels, so the scalar
/// keeps a small floor rather than literal zero.
pub const LEVEL_MIN: f32 = 0.02;
/// Physiological ceiling for `level`. CSF hypocretin-1 shows modest
/// diurnal variation with stable high wake tone — it stabilizes the
/// flip-flop, it does not surge. 0.85 admits peak arousal without
/// permitting runaway excitation.
pub const LEVEL_MAX: f32 = 0.85;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.9;
/// [OX1R (excitatory), OX2R (wake-promoting)]
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [0.50, 0.50];
