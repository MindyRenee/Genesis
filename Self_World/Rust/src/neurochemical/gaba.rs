//! GABA — primary inhibitory neurotransmitter (E/I balance).
//! Paired with `Self_World/basal_ganglia/gaba.py`.

pub const INDEX: usize = 4;
pub const NAME: &str = "gaba";
pub const BASELINE: f32 = 0.50;
/// Physiological floor for `level`. Ambient extracellular GABA
/// (~0.1–2 μM) is the substrate of tonic inhibition — it is never
/// absent; it IS the brain's baseline conductance. State swings are
/// modest (~2–3× across sleep/wake, region-dependent). 0.20 sits
/// under the lowest attested ambient level.
pub const LEVEL_MIN: f32 = 0.20;
/// Physiological ceiling for `level`. Sustained ambient GABA rises
/// ~2–3× over baseline in deep sleep; beyond ~3× the extrasynaptic
/// tonic conductance saturates and phasic spillover dominates —
/// more is anesthetic, not signaling. 0.90 stays sub-rail.
pub const LEVEL_MAX: f32 = 0.90;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 0.9;
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [1.0, 1.0];
