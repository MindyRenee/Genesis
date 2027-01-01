//! Ocular accommodation: dual-mode, delay-compensated control system.
//! Port of eye/accommodation.py — Smith predictor + dual integrator.

/// (t, value) history with linear interpolation lookup.
struct History {
    t: Vec<f64>,
    v: Vec<f64>,
}

impl History {
    fn new(t0: f64, v0: f64) -> Self {
        Self {
            t: vec![t0],
            v: vec![v0],
        }
    }
    fn push(&mut self, t: f64, v: f64) {
        self.t.push(t);
        self.v.push(v);
    }
    /// Value at t_now - tau_delay, linearly interpolated; clamps to
    /// the boundary entries outside the recorded range.
    fn delayed(&self, t_now: f64, tau: f64) -> f64 {
        let t_target = t_now - tau;
        if t_target <= self.t[0] {
            return self.v[0];
        }
        let last = self.t.len() - 1;
        if t_target >= self.t[last] {
            return self.v[last];
        }
        // i = last index with t <= t_target; interpolate to i+1.
        let i = self.t.partition_point(|&t| t <= t_target) - 1;
        let a = if self.t[i + 1] > self.t[i] {
            (t_target - self.t[i]) / (self.t[i + 1] - self.t[i])
        } else {
            0.0
        };
        self.v[i] + a * (self.v[i + 1] - self.v[i])
    }

    /// Drop entries the delay line can no longer read.
    fn prune(&mut self, cutoff: f64) {
        let drop = self.t.partition_point(|&t| t < cutoff);
        if drop > 0 {
            self.t.drain(..drop);
            self.v.drain(..drop);
        }
    }
}

/// Accommodation controller: fast phasic + slow tonic integrators with
/// a Smith-predictor delay compensator.
pub struct AccommodationSystem {
    pub tau_plant: f64,
    pub tau_delay: f64,
    pub dt: f64,
    pub kp: f64,
    pub ki: f64,
    pub k_fast: f64,
    pub lens_rest: f64,
    pub lens_max_add: f64,
    p_lens: f64,
    integral: f64,
    history: History,
    model_history: History,
    p_model: f64,
}

/// AccommodationTrace.
pub struct AccommodationTrace {
    pub t: Vec<f64>,
    pub lens_power: Vec<f64>,
    pub error: Vec<f64>,
    pub control: Vec<f64>,
    pub model_power: Vec<f64>,
}

impl AccommodationSystem {
    /// New.
    pub fn new() -> Self {
        Self {
            tau_plant: 0.5,
            tau_delay: 0.30,
            dt: 0.005,
            kp: 8.0,
            ki: 4.0,
            k_fast: 15.0,
            lens_rest: 19.0,
            lens_max_add: 10.0,
            p_lens: 19.0,
            integral: 0.0,
            history: History::new(0.0, 19.0),
            model_history: History::new(0.0, 19.0),
            p_model: 19.0,
        }
    }

    /// Plant tuned to a specific eye: resting lens power, accommodation
    /// range above it, plant time constant, and neural delay. The
    /// closed-loop `Eye` builds its controller this way.
    pub fn with_params(lens_rest: f64, lens_max_add: f64, tau_plant: f64, tau_delay: f64) -> Self {
        let mut s = Self::new();
        s.lens_rest = lens_rest;
        s.lens_max_add = lens_max_add;
        s.tau_plant = tau_plant;
        s.tau_delay = tau_delay;
        s.p_lens = lens_rest;
        s.p_model = lens_rest;
        s.integral = 0.0;
        s.history = History::new(0.0, lens_rest);
        s.model_history = History::new(0.0, lens_rest);
        s
    }

    fn lens_power_from_command(&mut self, u: f64, dt: f64) -> f64 {
        let target = (self.lens_rest + u * self.lens_max_add / 10.0)
            .clamp(self.lens_rest, self.lens_rest + self.lens_max_add);
        let alpha = (dt / self.tau_plant).min(1.0);
        self.p_lens += alpha * (target - self.p_lens);
        self.p_lens
    }

    /// One controller tick: Smith-predictor error, dual-mode control,
    /// plant + internal-model update, history push.
    /// Returns (lens_power, error, control, model_power).
    fn iterate(&mut self, ti: f64, dem: f64, dt: f64) -> (f64, f64, f64, f64) {
        // Smith predictor: correct error by model's prediction
        let p_lens_delayed = self.history.delayed(ti, self.tau_delay);
        let p_model_now = self.p_model;
        let p_model_delayed = self.model_history.delayed(ti, self.tau_delay);
        let p_believed = p_lens_delayed - p_model_delayed + p_model_now;
        let e = dem - p_believed;

        // dual-mode control
        let err_mag = e.abs();
        let w_fast = 1.0 / (1.0 + (-(err_mag - 0.5) / 0.2).exp());
        let u_fast = self.k_fast * e * w_fast;
        self.integral = (self.integral + e * dt).clamp(-50.0, 50.0);
        let u_slow = self.kp * e + self.ki * self.integral * (1.0 - w_fast);
        let u = u_fast + u_slow;

        self.p_lens = self.lens_power_from_command(u, dt);

        // internal model: perfect copy of plant, same command
        let alpha_m = (dt / self.tau_plant).min(1.0);
        let target_m = (self.lens_rest + u * self.lens_max_add / 10.0)
            .clamp(self.lens_rest, self.lens_rest + self.lens_max_add);
        self.p_model += alpha_m * (target_m - self.p_model);

        self.history.push(ti, self.p_lens);
        self.model_history.push(ti, self.p_model);
        (self.p_lens, dem - self.p_lens, u, self.p_model)
    }

    /// Advance the live lens one tick toward ``demand`` (diopters of
    /// lens power). ``t`` is the eye's clock. Returns the new lens
    /// power. History is pruned to what the delay line can read.
    pub fn step(&mut self, t: f64, demand: f64, dt: f64) -> f64 {
        let dt = dt.max(1e-4);
        let (p, _, _, _) = self.iterate(t, demand, dt);
        let cutoff = t - self.tau_delay - 1.0;
        self.history.prune(cutoff);
        self.model_history.prune(cutoff);
        p
    }

    /// Integrate accommodation toward a demand trace (diopters).
    pub fn respond(&mut self, t: &[f64], demand: &[f64]) -> AccommodationTrace {
        let n = t.len();
        let dt = if t.len() > 1 { t[1] - t[0] } else { self.dt };
        self.p_lens = self.lens_rest;
        self.integral = 0.0;
        self.history = History::new(t[0], self.p_lens);
        self.model_history = History::new(t[0], self.p_model);

        let mut p = Vec::with_capacity(n);
        let mut e_out = Vec::with_capacity(n);
        let mut u_out = Vec::with_capacity(n);
        let mut pm = Vec::with_capacity(n);

        for (i, &ti) in t.iter().enumerate() {
            // Hold the final demand if the trace runs long — a short
            // demand vector must not panic the controller.
            let dem = demand
                .get(i)
                .copied()
                .or_else(|| demand.last().copied())
                .unwrap_or(0.0);
            let (pl, e, u, pmodel) = self.iterate(ti, dem, dt);
            p.push(pl);
            e_out.push(e);
            u_out.push(u);
            pm.push(pmodel);
        }
        AccommodationTrace {
            t: t.to_vec(),
            lens_power: p,
            error: e_out,
            control: u_out,
            model_power: pm,
        }
    }

    /// Current lens power (for introspection).
    pub fn lens_power(&self) -> f64 {
        self.p_lens
    }
}

impl Default for AccommodationSystem {
    fn default() -> Self {
        Self::new()
    }
}

/// Step demand: resting power before t_step, rest+amp after.
pub fn demand_step(t: &[f64], amp: f64, t_step: f64, lens_rest: f64) -> Vec<f64> {
    t.iter()
        .map(|&ti| {
            if ti >= t_step {
                lens_rest + amp
            } else {
                lens_rest
            }
        })
        .collect()
}

/// Sinusoidal demand around a resting power (diopters).
pub fn demand_sinusoid(t: &[f64], amp: f64, freq: f64, offset: f64) -> Vec<f64> {
    t.iter()
        .map(|&ti| offset + amp * (2.0 * std::f64::consts::PI * freq * ti).sin())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_moves_lens_toward_demand() {
        let mut sys = AccommodationSystem::with_params(18.0, 17.0, 0.4, 0.3);
        let mut p = sys.lens_power();
        for i in 0..400 {
            p = sys.step(i as f64 * 0.01, 26.0, 0.01);
        }
        assert!(
            (p - 26.0).abs() < 1.5,
            "p={p} should approach the 26 D demand"
        );
        assert!(p > 18.0);
    }

    #[test]
    fn step_respects_plant_range() {
        let mut sys = AccommodationSystem::with_params(18.0, 17.0, 0.4, 0.3);
        let mut p = sys.lens_power();
        for i in 0..2000 {
            p = sys.step(i as f64 * 0.01, 5.0, 0.01);
        }
        assert!((18.0 - 1e-9..=35.0 + 1e-9).contains(&p), "p={p}");
    }

    #[test]
    fn step_history_stays_bounded() {
        let mut sys = AccommodationSystem::with_params(18.0, 17.0, 0.4, 0.3);
        for i in 0..5000 {
            sys.step(i as f64 * 0.01, 22.0, 0.01);
        }
        // 50 s of history at 0.3 s delay + 1 s margin ≈ 130 entries max.
        assert!(sys.history.t.len() < 300, "len={}", sys.history.t.len());
    }
}
