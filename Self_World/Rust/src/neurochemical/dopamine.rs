//! Dopamine — reward prediction error, motivation, salience.
//! Paired with `Self_World/basal_ganglia/dopamine.py`.

pub const INDEX: usize = 0;
pub const NAME: &str = "dopamine";
pub const BASELINE: f32 = 0.35;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 1.2;
/// [D1 (excitatory, Gs-coupled), D2 (inhibitory, Gi-coupled)]
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [0.50, 0.50];
