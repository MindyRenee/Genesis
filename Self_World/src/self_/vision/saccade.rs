//! Saccadic eye movements: Listing's-law kinematics + main sequence.
//! Port of eye/saccade.py.

use rand::{Rng, RngExt};

/// Listing's-law torsion (cyclotorsion) for a gaze direction, degrees.
pub fn listing_torsion(azimuth_deg: f64, elevation_deg: f64) -> f64 {
    let az = azimuth_deg.to_radians();
    let el = elevation_deg.to_radians();
    -(az * el / 2.0).to_degrees()
}

/// Main-sequence kinematics: (duration_s, peak_velocity_deg_s).
pub fn main_sequence(amplitude_deg: f64) -> (f64, f64) {
    let a = amplitude_deg.abs();
    let duration_ms = 21.0 + 2.2 * a;
    let vmax = 500.0;
    let theta = 15.0;
    let peak_v = vmax * (1.0 - (-a / theta).exp());
    (duration_ms / 1000.0, peak_v)
}

pub struct SaccadeTrajectory {
    pub t: Vec<f64>,
    pub azimuth: Vec<f64>,
    pub elevation: Vec<f64>,
    pub torsion: Vec<f64>,
    pub duration: f64,
    pub peak_velocity: f64,
}

/// Minimum-jerk saccade trajectory under Listing's law.
pub fn saccade_trajectory(
    amplitude_deg: f64,
    direction_deg: f64,
    dt: f64,
    start_pos: (f64, f64, f64),
) -> SaccadeTrajectory {
    let (t_dur, v_peak) = main_sequence(amplitude_deg);
    let n = ((t_dur / dt) as usize + 1).max(3);
    let th = direction_deg.to_radians();
    let d_az = amplitude_deg * th.cos();
    let d_el = amplitude_deg * th.sin();
    let (az0, el0, tors0) = start_pos;

    let mut t = Vec::with_capacity(n);
    let mut az = Vec::with_capacity(n);
    let mut el = Vec::with_capacity(n);
    let mut tors = Vec::with_capacity(n);
    let mut tors_raw = Vec::with_capacity(n);
    for i in 0..n {
        let ti = i as f64 * dt;
        let tau = (ti / t_dur).min(1.0);
        let s = 10.0 * tau.powi(3) - 15.0 * tau.powi(4) + 6.0 * tau.powi(5);
        let a = az0 + d_az * s;
        let e = el0 + d_el * s;
        t.push(ti);
        az.push(a);
        el.push(e);
        tors_raw.push(listing_torsion(a, e));
    }
    let t0 = tors_raw[0];
    for &tr in tors_raw.iter().take(n) {
        tors.push(tr - t0 + tors0);
    }
    SaccadeTrajectory {
        t,
        azimuth: az,
        elevation: el,
        torsion: tors,
        duration: t_dur,
        peak_velocity: v_peak,
    }
}

/// Pulse-step signal driving the plant.
/// Returns (t, command) — normalized motor command.
pub fn pulse_step(amplitude_deg: f64, hold_time: f64, dt: f64) -> (Vec<f64>, Vec<f64>) {
    let (t_sac, _) = main_sequence(amplitude_deg);
    let n = ((t_sac + hold_time) / dt).round() as usize;
    let mut t = Vec::with_capacity(n);
    let mut cmd = Vec::with_capacity(n);
    for i in 0..n {
        let ti = i as f64 * dt;
        t.push(ti);
        cmd.push(if ti < t_sac {
            amplitude_deg * 0.5 * (1.0 - (2.0 * std::f64::consts::PI * ti / t_sac).cos())
        } else {
            amplitude_deg
        });
    }
    (t, cmd)
}

/// First-passage-time model of saccade latency.
/// Accumulator: dV = drift*dt + sigma*sqrt(dt)*N(0,1); fire at V >= theta.
/// Returns latency (s) or f64::NAN.
pub fn saccade_latency<R: Rng>(
    rng: &mut R,
    drift_rate: f64,
    noise_sigma: f64,
    threshold: f64,
    dt: f64,
    t_max: f64,
) -> f64 {
    let n = (t_max / dt) as usize;
    let mut v = 0.0;
    let sqrt_dt = dt.sqrt();
    for i in 0..n {
        v += drift_rate * dt + noise_sigma * sqrt_dt * standard_normal(rng);
        if v >= threshold {
            return i as f64 * dt;
        }
    }
    f64::NAN
}

/// Box-Muller standard normal.
fn standard_normal<R: Rng>(rng: &mut R) -> f64 {
    let u1: f64 = rng.random::<f64>().max(1e-12);
    let u2: f64 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Lévy-flight scanpath: heavy-tailed saccade amplitudes.
/// Chambers-Mallows-Stuck for symmetric alpha-stable (beta=0) jumps.
/// Returns (positions (n+1)x2, amplitudes).
pub fn scanpath_levy<R: Rng>(
    rng: &mut R,
    n_steps: usize,
    mu: f64,
    scale: f64,
) -> (Vec<(f64, f64)>, Vec<f64>) {
    let a = mu;
    let mut pos = vec![(0.0f64, 0.0f64)];
    let mut amps = Vec::with_capacity(n_steps);
    let mut cx = 0.0;
    let mut cy = 0.0;
    for _ in 0..n_steps {
        let v: f64 = rng.random_range(-std::f64::consts::FRAC_PI_2..std::f64::consts::FRAC_PI_2);
        let w = standard_normal(rng);
        let term1 = (a * (v + std::f64::consts::FRAC_PI_2)).sin() / v.cos().powf(1.0 / a);
        let term2 = (v - a * (v + std::f64::consts::FRAC_PI_2)).cos() / w.abs().max(1e-12);
        let jump = scale * term1 * term2.powf((1.0 - a) / a);
        let angle: f64 = rng.random_range(0.0..2.0 * std::f64::consts::PI);
        cx += jump * angle.cos();
        cy += jump * angle.sin();
        pos.push((cx, cy));
        amps.push(jump.abs());
    }
    (pos, amps)
}
