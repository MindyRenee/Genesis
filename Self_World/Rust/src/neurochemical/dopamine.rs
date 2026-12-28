//! Dopamine — reward prediction error, motivation, salience.
//! Paired with `Self_World/basal_ganglia/dopamine.py`.

pub const INDEX: usize = 0;
pub const NAME: &str = "dopamine";
/// Native unit of the physical concentration this scalar maps to.
pub const UNIT: &str = "nM";
/// Physical concentration at `level == 0.0` — the biological floor.
/// Vesicular depletion (reserpine, Parkinsonian degeneration) leaves
/// only trace extrasynaptic dopamine; ~0.5 nM is below the lowest
/// reliably measured ambient level (~7–20 nM striatal tonic,
/// ~10–20 nM PFC) but nonzero — the transporter still reads ligand.
pub const CONC_MIN: f32 = 0.5;
/// Physical concentration at `level == 1.0` — the biological ceiling.
/// Phasic burst firing in the accumbens/striatum peaks near 1 µM
/// (synaptic cleft transients ~0.25 µM per pulse, summating across
/// bursts); beyond that is excitotoxic/pharmacological, not physiology.
pub const CONC_MAX: f32 = 1000.0;
pub const BASELINE: f32 = 0.35;
pub const RECEPTOR_ADAPTATION_MULTIPLIER: f32 = 1.2;
/// [D1 (excitatory, Gs-coupled), D2 (inhibitory, Gi-coupled)]
pub const RECEPTOR_SUBTYPE_BALANCE: [f32; 2] = [0.50, 0.50];
