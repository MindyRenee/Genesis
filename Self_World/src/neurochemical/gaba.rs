//! GABA — primary inhibitory neurotransmitter (E/I balance).
//! Paired with `Self_World/basal_ganglia/gaba.py`.

pub const INDEX: usize = 4;
pub const NAME: &str = "gaba";
pub const BASELINE: f32 = 0.50;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.9;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];
