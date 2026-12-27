//! Glutamate — primary excitatory neurotransmitter (E/I balance).
//! Paired with `Self_World/frontal_lobe/glutamate.py`.

pub const INDEX: usize = 5;
pub const NAME: &str = "glutamate";
pub const BASELINE: f32 = 0.60;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 1.0;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];
