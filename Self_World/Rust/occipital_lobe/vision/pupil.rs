//! Pupillary light reflex as a delayed negative-feedback control system.
//! Port of eye/pupil.py — same DDE ring-buffer model.

/// PLR with discrete neural delay (~200-250 ms latency, first-order iris).
pub struct PupilLightReflex {
    pub tau_delay: f64,
    pub tau_m: f64,
    pub gain: f64,
    pub d_min: f64,
    pub d_max: f64,
    pub dark_diam: f64,
    pub light_diam: f64,
    pub parasymp_gain: f64,
    pub symp_gain: f64,
    /// Live diameter, the (time, target) delay line used by `step`,
    /// and the clock time of the first `step` call — targets before
    /// it read as the dark-adapted diameter, matching `respond`'s
    /// pre-filled ring buffer.
    d: f64,
    hist: Vec<(f64, f64)>,
    origin: f64,
    init: bool,
}

impl Default for PupilLightReflex {
    fn default() -> Self {
        Self {
            tau_delay: 0.22,
            tau_m: 0.08,
            gain: 1.0,
            d_min: 1.5,
            d_max: 8.0,
            dark_diam: 7.0,
            light_diam: 2.0,
            parasymp_gain: 1.0,
            symp_gain: 0.6,
            d: 0.0,
            hist: Vec::new(),
            origin: 0.0,
            init: false,
        }
    }
}

impl PupilLightReflex {
    /// New.
    pub fn new() -> Self {
        Self::default()
    }

    /// Retinal illuminance ~ scene luminance x pupil area (log-compressed).
    fn retinal_signal(&self, luminance: f64, pupil_area: f64) -> f64 {
        (luminance * pupil_area + 1.0).ln()
    }

    /// Brainstem integrator: saturating response to log illuminance.
    fn neural_drive(&self, signal: f64) -> f64 {
        1.0 / (1.0 + (-(signal - 3.0)).exp())
    }

    /// Target diameter (mm) for the current luminance and diameter —
    /// the saturating brainstem integrator shared by `respond`/`step`.
    fn target_diameter(&self, luminance: f64, pupil_area: f64) -> f64 {
        let sig = self.retinal_signal(luminance, pupil_area);
        let drive = self.neural_drive(sig);
        let target = (self.light_diam * self.parasymp_gain * drive
            + self.dark_diam * self.symp_gain * (1.0 - drive))
            / (self.parasymp_gain * drive + self.symp_gain * (1.0 - drive));
        target.clamp(self.d_min, self.d_max)
    }

    /// Advance the live pupil one tick — the same delayed first-order
    /// iris as `respond`, carried as state. ``t`` is the eye's clock;
    /// ``near_miosis`` is the accommodation-driven constriction (mm)
    /// subtracted from the target, as in the near triad. Returns the
    /// new diameter (mm).
    pub fn step(&mut self, t: f64, luminance: f64, near_miosis: f64, dt: f64) -> f64 {
        let dt = dt.max(1e-4);
        if !self.init {
            self.d = self.dark_diam;
            self.origin = t;
            self.init = true;
        }
        let area = std::f64::consts::PI * (self.d / 2.0).powi(2);
        let target = (self.target_diameter(luminance.max(0.0), area) - near_miosis)
            .clamp(self.d_min, self.d_max);
        self.hist.push((t, target));
        // The delay line only reads tau_delay back — drop the rest.
        let cutoff = t - self.tau_delay - 1.0;
        let drop = self.hist.partition_point(|&(ht, _)| ht < cutoff);
        if drop > 0 {
            self.hist.drain(..drop);
        }
        let delayed = self.delayed_target(t - self.tau_delay);
        let alpha = (dt / self.tau_m).min(1.0);
        self.d = (self.d + alpha * (delayed - self.d)).clamp(self.d_min, self.d_max);
        self.d
    }

    /// Interpolated target at ``t_target``; clamps to the boundary
    /// entries when the target predates or postdates the history.
    fn delayed_target(&self, t_target: f64) -> f64 {
        // Before the first recorded target the delay line holds the
        // dark-adapted diameter — `respond` pre-fills its ring with
        // exactly this, so the live step must not interpolate toward
        // a target the reflex has not yet seen.
        if t_target < self.origin {
            return self.dark_diam;
        }
        let h = &self.hist;
        if t_target <= h[0].0 {
            return h[0].1;
        }
        let last = h.len() - 1;
        if t_target >= h[last].0 {
            return h[last].1;
        }
        // i = last index with t <= t_target; interpolate to i+1.
        let i = h.partition_point(|&(t, _)| t <= t_target) - 1;
        let (ta, va) = h[i];
        let (tb, vb) = h[i + 1];
        let a = if tb > ta {
            (t_target - ta) / (tb - ta)
        } else {
            0.0
        };
        va + a * (vb - va)
    }

    /// Integrate pupil diameter over time for a luminance trace.
    /// Returns diameter trace (mm); ring buffer implements the delay.
    pub fn respond(&self, t: &[f64], luminance: &[f64], dt: f64) -> Vec<f64> {
        let n_delay = ((self.tau_delay / dt).round() as usize).max(1);
        let mut buf = vec![self.dark_diam; n_delay];
        let mut d = vec![0.0; t.len()];
        d[0] = self.dark_diam;
        for i in 1..t.len() {
            let area = std::f64::consts::PI * (d[i - 1] / 2.0).powi(2);
            let target = self
                .target_diameter(luminance[i], area)
                .clamp(self.d_min, self.d_max);
            let delayed = buf[i % n_delay];
            buf[i % n_delay] = target;
            let alpha = (dt / self.tau_m).min(1.0);
            d[i] = (d[i - 1] + alpha * (delayed - d[i - 1])).clamp(self.d_min, self.d_max);
        }
        d
    }

    /// Light flash experiment: dark -> bright -> dark.
    /// Returns (t, diameter_mm, luminance).
    pub fn step_response(
        &self,
        flash_on: f64,
        flash_off: f64,
        pre: f64,
        post: f64,
        dt: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let total = pre + (flash_off - flash_on) + post;
        let n = (total / dt).round() as usize;
        let mut t = Vec::with_capacity(n);
        let mut lum = Vec::with_capacity(n);
        for i in 0..n {
            let ti = i as f64 * dt;
            t.push(ti);
            lum.push(if ti >= pre && ti < pre + (flash_off - flash_on) {
                100.0
            } else {
                0.0
            });
        }
        let d = self.respond(&t, &lum, dt);
        (t, d, lum)
    }
}

/// Pupil as an LTI readout of cognitive state.
pub struct CognitionPupil {
    pub tau_m: f64,
    pub delay: f64,
}

impl CognitionPupil {
    /// New.
    pub fn new(tau_m: f64, delay: f64) -> Self {
        Self { tau_m, delay }
    }

    /// Canonical PLR impulse response: delayed exponential (constriction <0).
    pub fn impulse_response(&self, t: &[f64]) -> Vec<f64> {
        t.iter()
            .map(|&ti| {
                if ti >= self.delay {
                    -(1.0 - (-(ti - self.delay) / self.tau_m).exp())
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// Convolve a neural input signal with the PLR impulse response.
    pub fn forward(&self, t: &[f64], neural_input: &[f64]) -> Vec<f64> {
        let h = self.impulse_response(t);
        let dt = if t.len() > 1 { t[1] - t[0] } else { 0.0 };
        let mut out = vec![0.0; t.len()];
        for i in 0..t.len() {
            let mut acc = 0.0;
            for j in 0..=i {
                acc += neural_input[i - j] * h[j];
            }
            out[i] = acc * dt;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(plr: &mut PupilLightReflex, lum: f64, secs: f64, dt: f64) -> f64 {
        let mut d = 0.0;
        let n = (secs / dt).round() as usize;
        for i in 0..n {
            d = plr.step(i as f64 * dt, lum, 0.0, dt);
        }
        d
    }

    #[test]
    fn step_constricts_in_bright_and_dilates_in_dark() {
        let mut plr = PupilLightReflex::new();
        let bright = run(&mut plr, 50.0, 3.0, 0.01);
        let mut dark = PupilLightReflex::new();
        let dim = run(&mut dark, 0.001, 3.0, 0.01);
        assert!(bright < 4.0, "bright={bright}");
        assert!(dim > 5.0, "dim={dim}");
        assert!(bright < dim);
    }

    #[test]
    fn step_respects_neural_delay() {
        let mut plr = PupilLightReflex::new();
        plr.tau_delay = 0.2;
        plr.tau_m = 0.05;
        // Bright scene from t=0: nothing should move before ~tau_delay.
        let d_early = run(&mut plr, 50.0, 0.1, 0.01);
        assert!(
            (d_early - plr.dark_diam).abs() < 0.2,
            "d_early={d_early} dark={}",
            plr.dark_diam
        );
        let d_late = run(&mut plr, 50.0, 1.0, 0.01);
        assert!(d_late < d_early, "d_late={d_late} d_early={d_early}");
    }

    #[test]
    fn step_near_miosis_shrinks_target() {
        let mut plr = PupilLightReflex::new();
        let plain = run(&mut plr, 1.0, 2.0, 0.01);
        let mut miotic = PupilLightReflex::new();
        let mut d = 0.0;
        for i in 0..200 {
            d = miotic.step(i as f64 * 0.01, 1.0, 0.5, 0.01);
        }
        assert!(d < plain, "miotic={d} plain={plain}");
    }

    #[test]
    fn step_stays_in_diameter_bounds() {
        let mut plr = PupilLightReflex::new();
        for i in 0..2000 {
            let lum = if i % 2 == 0 { 1e6 } else { 0.0 };
            let d = plr.step(i as f64 * 0.005, lum, 0.0, 0.005);
            assert!((plr.d_min..=plr.d_max).contains(&d), "d={d}");
        }
    }
}
