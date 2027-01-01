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

/// SaccadeTrajectory.
pub struct SaccadeTrajectory {
    pub t: Vec<f64>,
    pub azimuth: Vec<f64>,
    pub elevation: Vec<f64>,
    pub torsion: Vec<f64>,
    pub duration: f64,
    pub peak_velocity: f64,
}

/// Minimum-jerk interpolation fraction at normalized time ``tau``
/// (0→1 over the saccade). The live eye's gaze integrator and the
/// batch trajectory generator share this one kinematic law.
pub fn min_jerk(tau: f64) -> f64 {
    let t = tau.clamp(0.0, 1.0);
    10.0 * t.powi(3) - 15.0 * t.powi(4) + 6.0 * t.powi(5)
}

/// Minimum-jerk saccade trajectory under Listing's law.
pub fn saccade_trajectory(
    amplitude_deg: f64,
    direction_deg: f64,
    dt: f64,
    start_pos: (f64, f64, f64),
) -> SaccadeTrajectory {
    let dt = dt.max(1e-4);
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
        let s = min_jerk(tau);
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
    let dt = dt.max(1e-4);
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
    let dt = dt.max(1e-4);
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

/// Chambers-Mallows-Stuck scale variable ``W ~ Exp(1)``.
/// ``-ln U`` for ``U`` uniform on ``(0, 1]`` is exponential with mean one.
fn exponential_unit<R: Rng>(rng: &mut R) -> f64 {
    let u: f64 = rng.random::<f64>().max(1e-12);
    -u.ln()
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
        // Chambers-Mallows-Stuck needs W ~ Exp(1), not a normal draw.
        let w = exponential_unit(rng);
        let term1 = (a * (v + std::f64::consts::FRAC_PI_2)).sin() / v.cos().powf(1.0 / a);
        let term2 = (v - a * (v + std::f64::consts::FRAC_PI_2)).cos() / w;
        let jump = scale * term1 * term2.powf((1.0 - a) / a);
        let angle: f64 = rng.random_range(0.0..2.0 * std::f64::consts::PI);
        cx += jump * angle.cos();
        cy += jump * angle.sin();
        pos.push((cx, cy));
        amps.push(jump.abs());
    }
    (pos, amps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn levy_scale_variable_is_unit_exponential() {
        let mut rng = StdRng::seed_from_u64(7);
        let n = 20_000usize;
        let mut sum = 0.0;
        let mut above_one = 0usize;
        for _ in 0..n {
            let w = exponential_unit(&mut rng);
            assert!(w > 0.0 && w.is_finite());
            sum += w;
            if w > 1.0 {
                above_one += 1;
            }
        }
        let mean = sum / n as f64;
        assert!((mean - 1.0).abs() < 0.05, "mean={mean}");
        // P(W > 1) = e^{-1} ≈ 0.368; |N(0,1)| would give ≈ 0.317 and
        // a normal draw would give ≈ 0.159 for W > 1.
        let tail = above_one as f64 / n as f64;
        assert!((tail - (-1.0f64).exp()).abs() < 0.02, "tail={tail}");
    }

    #[test]
    fn scanpath_levy_produces_finite_heavy_tailed_jumps() {
        let mut rng = StdRng::seed_from_u64(11);
        let (pos, amps) = scanpath_levy(&mut rng, 200, 0.7, 1.0);
        assert_eq!(pos.len(), 201);
        assert_eq!(amps.len(), 200);
        assert!(amps.iter().all(|a| a.is_finite()));
        let mut sorted = amps.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median = sorted[sorted.len() / 2];
        let max = *sorted.last().unwrap();
        // Heavy tail: the largest jump far exceeds the median jump.
        assert!(max > median * 20.0, "median={median} max={max}");
    }
}
