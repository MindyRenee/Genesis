//! Faithful coupled reproduction of the daemon's sleep/wake loop:
//! NeurochemicalVector + sleep_network advanced together exactly as
//! daemon/tick.rs does (0.1 s sub-steps, network_levels feed, h from
//! adenosine, hpa/oxin/htm alerting inputs, stage -> emergent_phase).
//!
//! Scenario A: run ~3 simulated days from INITIAL, log sleep/wake
//! transitions (natural entrainment).
//! Scenario B: once asleep, fire the mind's wake cascade
//! (_send_wake_neuro_impulses: OX+0.10, HIST+0.10, NE+0.05, DA+0.05,
//! MEL-0.10, renewed every 120 s) and see whether the network crosses.

use genesis::state::ions::IonState;
use genesis::state::neurochemical::{NeuroTickParams, NeurochemicalVector};
use genesis::state::sleep_network::{
    self, INITIAL as SLEEP_INIT, State as SleepState, VisualAfference,
};
use genesis::state::zones::MentalPhase;

const DT: f32 = 0.1; // daemon integration step (neurochemical::DT)
const SLEEP_BDNF_MULT: f32 = 5.0;
const SLEEP_RESENSITIZE: f32 = 0.001;

fn is_sleep_phase(p: MentalPhase) -> bool {
    p == MentalPhase::NREM || p == MentalPhase::REM
}

/// Mirror of `state::neurochemical::cortisol_stress_fraction`
/// (pub(crate) in the crate; tests are an external crate).
fn cortisol_stress_fraction(cort: f32) -> f32 {
    ((cort - 0.02) / (0.08 - 0.02)).max(0.0)
}

fn step(
    vec: &mut NeurochemicalVector,
    ions: &mut IonState,
    x: &mut SleepState,
    t_min: f64,
    sleeping: bool,
) {
    let mut p = NeuroTickParams::DEFAULT;
    p.dt = DT;
    p.maturation_level = 1.0; // mature her
    p.network_levels = Some(sleep_network::levels(x));
    if sleeping {
        p.bdnf_recovery_rate *= SLEEP_BDNF_MULT;
        p.receptor_resensitization_rate = SLEEP_RESENSITIZE;
    }
    // Production wires the ion layer's metabolic load into Process-S
    // production (r'); apply_ion_drive no longer touches adenosine.
    p.adenosine_metabolic_load = ions.chemical_drive().adenosine_load;
    vec.tick_with_params(&p);
    ions.tick(vec, DT); // core_state::neuro_tick runs ions on the same sub-step
    let adn = vec.chemicals[genesis::neurochemical::adenosine::INDEX].level;
    x[4] = sleep_network::h_from_adenosine(adn);
    let hpa = f64::from(cortisol_stress_fraction(
        vec.chemicals[genesis::neurochemical::cortisol::INDEX].level,
    ));
    let oxin = f64::from(vec.effective(genesis::neurochemical::orexin::INDEX));
    let htm = f64::from(vec.effective(genesis::neurochemical::histamine::INDEX));
    *x = sleep_network::advance_with_afference(
        t_min,
        x,
        f64::from(DT) / 60.0,
        VisualAfference::NONE,
        hpa,
        oxin,
        htm,
    );
    let ph = sleep_network::stage(x, vec.phase());
    vec.emergent_phase = ph as u8;
}

fn wake_cascade(vec: &mut NeurochemicalVector, now_ms: u64) {
    use genesis::neurochemical as nc;
    vec.chemicals[nc::orexin::INDEX].apply_impulse(0.10, now_ms);
    vec.chemicals[nc::histamine::INDEX].apply_impulse(0.10, now_ms);
    vec.chemicals[nc::norepinephrine::INDEX].apply_impulse(0.05, now_ms);
    vec.chemicals[nc::dopamine::INDEX].apply_impulse(0.05, now_ms);
    vec.chemicals[nc::melatonin::INDEX].apply_impulse(-0.10, now_ms);
}

fn snapshot(vec: &NeurochemicalVector, ions: &IonState, x: &SleepState, tag: &str, t_min: f64) {
    let adn = vec.chemicals[genesis::neurochemical::adenosine::INDEX].level;
    let drive = ions.chemical_drive();
    let mel = vec.effective(genesis::neurochemical::melatonin::INDEX);
    let ox = vec.effective(genesis::neurochemical::orexin::INDEX);
    let his = vec.effective(genesis::neurochemical::histamine::INDEX);
    let ne = vec.effective(genesis::neurochemical::norepinephrine::INDEX);
    let cort = vec.chemicals[genesis::neurochemical::cortisol::INDEX].level;
    let hpa = cortisol_stress_fraction(cort);
    println!(
        "{tag} t={t_min:8.1}m ({:02}:{:02}) f_lc={:.2} f_vlpo={:.2} f_r={:.2} h={:.1} \
         adn={adn:.3} load={:.3} atp={:.2} eload={:.2} mel={mel:.2} ox={ox:.3} his={his:.3} ne={ne:.3} cort={cort:.3} hpa={hpa:.3}",
        (t_min as i64 % 1440) / 60,
        (t_min as i64 % 60),
        x[0],
        x[1],
        x[2],
        x[4],
        drive.adenosine_load,
        ions.atp_availability,
        ions.energy_load,
    );
}

#[test]
fn coupled_sleep_wake_probe() {
    let mut vec = NeurochemicalVector::new(0);
    let mut ions = IonState::new();
    let mut x = SLEEP_INIT;
    // Start at 08:00 local; scheduled_light gives 500 lux 07:00-21:00.
    let mut t_min = 480.0;
    let mut last_phase = MentalPhase::Active;
    let mut asleep_since: Option<f64> = None;
    let mut wake_impulse_next = f64::INFINITY;
    let mut cascade_on = false;

    // ~3.5 simulated days at 0.1 s steps.
    let total_steps = (3.5 * 24.0 * 3600.0 / f64::from(DT)) as u64;
    let mut next_report = 0.0;

    for step_i in 0..total_steps {
        let now_ms = (t_min * 60_000.0) as u64;
        let sleeping = is_sleep_phase(vec.phase());
        step(&mut vec, &mut ions, &mut x, t_min, sleeping);
        // apply_ion_drive runs once per advance_neuro call (~1 Hz in
        // production); here once per simulated second.
        if step_i % 10 == 0 {
            let drive = ions.chemical_drive();
            vec.apply_ion_drive(drive, 1.0);
        }
        t_min += f64::from(DT) / 60.0;

        let ph = vec.phase();
        if ph != last_phase {
            println!(
                "=== t={t_min:8.1}m ({:02}:{:02}) phase {last_phase:?} -> {ph:?}  f_lc={:.2} adn={:.3} ox={:.3} his={:.3} mel={:.2}",
                (t_min as i64 % 1440) / 60,
                (t_min as i64 % 60),
                x[0],
                vec.chemicals[genesis::neurochemical::adenosine::INDEX].level,
                vec.effective(genesis::neurochemical::orexin::INDEX),
                vec.effective(genesis::neurochemical::histamine::INDEX),
                vec.effective(genesis::neurochemical::melatonin::INDEX),
            );
            last_phase = ph;
        }
        if is_sleep_phase(ph) && asleep_since.is_none() {
            asleep_since = Some(t_min);
        }
        if !is_sleep_phase(ph) && asleep_since.is_some() {
            println!(
                ">>> NATURAL/other wake at t={t_min:.1} after {:.1} min asleep",
                t_min - asleep_since.unwrap()
            );
            asleep_since = None;
            cascade_on = false;
            wake_impulse_next = f64::INFINITY;
        }

        // Scenario B: 30 min into the first sleep episode, start the
        // mind's wake cascade (renewed every 120 s of sim time).
        if let Some(since) = asleep_since {
            if !cascade_on && t_min - since > 30.0 {
                cascade_on = true;
                wake_impulse_next = t_min;
                println!(
                    "--- starting wake cascade at t={t_min:.1} ({:02}:{:02})",
                    (t_min as i64 % 1440) / 60,
                    t_min as i64 % 60
                );
            }
        }
        if cascade_on {
            if t_min >= wake_impulse_next {
                wake_cascade(&mut vec, now_ms);
                wake_impulse_next = t_min + 120.0 / 60.0; // _WAKE_RENEW_INTERVAL_S = 120 s
            }
            if step_i % 18_000 == 0 {
                snapshot(&vec, &ions, &x, "cascade", t_min);
            }
        }

        if t_min >= next_report {
            next_report += 360.0; // hourly
            if step_i % 100_000 == 0 {
                snapshot(&vec, &ions, &x, "hb", t_min);
            }
        }
        let _ = step_i;
    }
    snapshot(&vec, &ions, &x, "final", t_min);
}
