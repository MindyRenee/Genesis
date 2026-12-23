//! Probe: resting stability of the ion electrochemistry layer and the
//! dormant-HPA cortisol floor. Run with `cargo run --example chem_math_probe`.

use genesis::state::ions::{IonId, IonState};
use genesis::state::neurochemical::{NeuroTickParams, NeurochemicalId, NeurochemicalVector};

fn main() {
    // Ion resting stability: tick 10 simulated minutes at 100 ms.
    let neuro = NeurochemicalVector::new(0);
    let mut ions = IonState::new();
    println!(
        "t(s)   Vm      Ca_i(mM)   Cl_i    K_i     Na_i    E_Ca    ca_sig  nak      ncx      kcl"
    );
    for step in 0..6000 {
        ions.tick(&neuro, 0.1);
        if step % 600 == 0 || step == 5999 {
            println!(
                "{:5.1} {:7.2} {:9.6} {:7.3} {:7.2} {:7.3} {:8.2} {:6.3} {:8.5} {:8.5} {:8.5}",
                step as f32 * 0.1,
                ions.membrane_potential_mv,
                ions.intracellular(IonId::Calcium),
                ions.intracellular(IonId::Chloride),
                ions.intracellular(IonId::Potassium),
                ions.intracellular(IonId::Sodium),
                ions.reversal_potential(IonId::Calcium),
                ions.calcium_signal,
                ions.nak_pump_rate,
                ions.ncx_flux,
                ions.kcl_cotransporter_flux,
            );
        }
    }

    // Neurochemical: dormant HPA axis (maturation 0) — cortisol should
    // sit at its floor, not be pulled toward a phantom set-point.
    for maturation in [0.0, 1.0] {
        let mut n = NeurochemicalVector::new(0);
        let mut p = NeuroTickParams::DEFAULT;
        p.maturation_level = maturation;
        p.noise_amplitude = 0.0;
        p.noise_seed = 0;
        for _ in 0..36000 {
            n.tick_with_params(&p); // 1 h at 100 ms
        }
        println!(
            "after 1h maturation={maturation}: cortisol={:.5} crh={:.5} acth={:.5}",
            n.chemicals[NeurochemicalId::Cortisol as usize].level_equiv(),
            n.chemicals[NeurochemicalId::CRH as usize].level_equiv(),
            n.acth_equiv()
        );
    }
}
