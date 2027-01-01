//! Precorneal tear film: lubrication-theory thin-film PDE with evaporation.
//! Port of eye/tearfilm.py — explicit Euler on a 1-D grid.

/// TearFilm.
pub struct TearFilm {
    pub l: f64,
    pub h0: f64,
    pub mu: f64,
    pub sigma: f64,
    /// Evaporation rate field (m/s), one value per grid point.
    pub j_evap: Vec<f64>,
    pub osmotic_strength: f64,
    pub nx: usize,
    pub dt: f64,
    pub dx: f64,
    pub h: Vec<f64>,
    pub t: f64,
}

/// TearFilmRun.
pub struct TearFilmRun {
    pub times: Vec<f64>,
    pub h: Vec<Vec<f64>>,
    pub breakup_time: f64,
}

impl TearFilm {
    /// New.
    pub fn new(
        j_evap: f64,
        osmotic_strength: f64,
        nx: usize,
        dt: f64,
        h0_perturb: Option<&[f64]>,
    ) -> Self {
        let l = 0.02;
        let h0 = 16e-6;
        let nx = nx.max(2);
        let dt = dt.max(1e-6);
        let dx = 2.0 * l / nx as f64;
        let mut h = vec![h0; nx];
        if let Some(p) = h0_perturb {
            for i in 0..nx.min(p.len()) {
                h[i] += p[i];
            }
        }
        Self {
            l,
            h0,
            mu: 0.89e-3,
            sigma: 0.045,
            j_evap: vec![j_evap; nx],
            osmotic_strength,
            nx,
            dt,
            dx,
            h,
            t: 0.0,
        }
    }

    /// p = -sigma * h_xx (discrete Laplacian).
    fn capillary_pressure(&self, h: &[f64]) -> Vec<f64> {
        let mut p = vec![0.0; self.nx];
        for i in 1..self.nx - 1 {
            let lap = (h[i - 1] - 2.0 * h[i] + h[i + 1]) / self.dx.powi(2);
            p[i] = -self.sigma * lap;
        }
        p
    }

    /// Volumetric flux q = -h^3/(12 mu) * dp/dx.
    fn flux(&self, h: &[f64], p: &[f64]) -> Vec<f64> {
        let mut q = vec![0.0; self.nx];
        for i in 1..self.nx - 1 {
            let dpdx = (p[i + 1] - p[i - 1]) / (2.0 * self.dx);
            q[i] = -(h[i].powi(3)) / (12.0 * self.mu) * dpdx;
        }
        q
    }

    /// Osmotic influx: J_osm ~ strength * (H0/h - 1), clipped at 0.
    fn osmotic_influx(&self, h: &[f64]) -> Vec<f64> {
        h.iter()
            .map(|&hi| self.osmotic_strength * (self.h0 / hi.max(1e-9) - 1.0).max(0.0))
            .collect()
    }

    /// One explicit Euler step of the thin-film PDE.
    pub fn step(&mut self) {
        let p = self.capillary_pressure(&self.h);
        let q = self.flux(&self.h, &p);
        let j_osm = self.osmotic_influx(&self.h);
        let mut dhdt = vec![0.0; self.nx];
        for i in 1..self.nx - 1 {
            let dqdx = (q[i + 1] - q[i - 1]) / (2.0 * self.dx);
            dhdt[i] = -dqdx - self.j_evap[i] + j_osm[i];
        }
        for i in 0..self.nx {
            self.h[i] = (self.h[i] + self.dt * dhdt[i]).max(0.0);
        }
        self.t += self.dt;
    }

    /// Run to t_max; record snapshots every record_every seconds.
    /// Breaks at first h < 1% of H0 (tear film breakup).
    pub fn run(&mut self, t_max: f64, record_every: f64) -> TearFilmRun {
        let mut times = Vec::new();
        let mut snaps = Vec::new();
        times.push(0.0);
        snaps.push(self.h.clone());
        let mut t_next = record_every;
        let mut breakup = f64::NAN;
        let steps = (t_max / self.dt.max(1e-6)) as usize;
        for _ in 0..steps {
            self.step();
            if self.t >= t_next {
                times.push(self.t);
                snaps.push(self.h.clone());
                t_next += record_every;
            }
            if self.h.iter().any(|&v| v < 0.01 * self.h0) {
                breakup = self.t;
                break;
            }
        }
        TearFilmRun {
            times,
            h: snaps,
            breakup_time: breakup,
        }
    }

    /// Mean thickness.
    pub fn mean_thickness(&self) -> f64 {
        self.h.iter().sum::<f64>() / self.nx as f64
    }
}

/// Integrate breakup with spatially heterogeneous evaporation (lipid spots).
/// Returns (times, h_snapshots, breakup_time).
pub fn integrate_breakup(
    j_evap: f64,
    osmotic_strength: f64,
    t_max: f64,
    nx: usize,
    seed: u64,
    n_hotspots: usize,
    hotspot_factor: f64,
) -> TearFilmRun {
    use rand::RngExt;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    let nx = nx.max(2);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut j = vec![j_evap; nx];
    for _ in 0..n_hotspots {
        let center = rng.random_range(0..nx);
        let width = rng.random_range(3..12);
        let start = center.saturating_sub(width);
        let end = (center + width).min(nx);
        for v in j.iter_mut().skip(start).take(end.saturating_sub(start)) {
            *v *= hotspot_factor;
        }
    }
    // small thickness perturbation to seed instability
    // (normal, sigma = 0.3 um, via Box-Muller)
    let mut perturb = vec![0.0; nx];
    for p in perturb.iter_mut() {
        let u1: f64 = rng.random::<f64>().max(1e-12);
        let u2: f64 = rng.random::<f64>();
        *p = 0.3e-6 * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
    }
    let mut tf = TearFilm::new(j_evap, osmotic_strength, nx, 5e-5, Some(&perturb));
    tf.j_evap = j;
    tf.run(t_max, 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_clamps_dimensions_and_applies_perturbation() {
        let tf = TearFilm::new(1e-8, 0.0, 1, 0.0, Some(&[1e-6, 2e-6]));
        assert_eq!(tf.nx, 2);
        assert_eq!(tf.dt, 1e-6);
        assert_eq!(tf.j_evap.len(), 2);
        assert!((tf.h[0] - (tf.h0 + 1e-6)).abs() < 1e-15);
        assert!((tf.h[1] - (tf.h0 + 2e-6)).abs() < 1e-15);
        assert!((tf.mean_thickness() - (tf.h0 + 1.5e-6)).abs() < 1e-15);
    }

    #[test]
    fn evaporation_thins_interior_and_reports_breakup() {
        let mut tf = TearFilm::new(1e-4, 0.0, 3, 0.01, None);
        tf.sigma = 0.0;
        let run = tf.run(0.2, 0.05);

        assert_eq!(run.times.first().copied(), Some(0.0));
        assert_eq!(run.times.len(), run.h.len());
        assert!(run.h.iter().flatten().all(|v| *v >= 0.0));
        assert!(run.breakup_time.is_finite());
        assert!(run.breakup_time > 0.0 && run.breakup_time <= 0.2);
    }

    #[test]
    fn osmotic_influx_and_capillary_pressure_follow_thickness() {
        let tf = TearFilm::new(0.0, 0.2, 5, 1e-4, None);
        let h = vec![tf.h0 * 0.5, tf.h0, tf.h0 * 2.0, tf.h0 * 0.5, tf.h0];
        let influx = tf.osmotic_influx(&h);
        assert!(influx[0] > 0.0);
        assert_eq!(influx[1], 0.0);
        assert_eq!(influx[2], 0.0);
        assert!(influx[3] > 0.0);
        assert_eq!(influx[4], 0.0);

        let bump = vec![0.0, 0.0, 1e-6, 0.0, 0.0];
        let pressure = tf.capillary_pressure(&bump);
        assert!(pressure[2] > 0.0);
        assert_eq!(pressure[0], 0.0);
        assert_eq!(pressure[4], 0.0);
    }

    #[test]
    fn integrate_breakup_is_seeded_and_reports_breakup() {
        let a = integrate_breakup(1e-2, 0.0, 0.01, 8, 7, 1, 3.0);
        let b = integrate_breakup(1e-2, 0.0, 0.01, 8, 7, 1, 3.0);

        assert!(!a.breakup_time.is_nan());
        assert!(a.breakup_time > 0.0 && a.breakup_time <= 0.01);
        assert_eq!(a.breakup_time, b.breakup_time);
        assert_eq!(a.times.len(), a.h.len());
        assert_eq!(a.times[0], 0.0);
        assert!(a.h.iter().flatten().all(|v| *v >= 0.0));
    }
}
