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
        }
    }
}

impl PupilLightReflex {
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

    /// Integrate pupil diameter over time for a luminance trace.
    /// Returns diameter trace (mm); ring buffer implements the delay.
    pub fn respond(&self, t: &[f64], luminance: &[f64], dt: f64) -> Vec<f64> {
        let n_delay = ((self.tau_delay / dt).round() as usize).max(1);
        let mut buf = vec![self.dark_diam; n_delay];
        let mut d = vec![0.0; t.len()];
        d[0] = self.dark_diam;
        for i in 1..t.len() {
            let area = std::f64::consts::PI * (d[i - 1] / 2.0).powi(2);
            let sig = self.retinal_signal(luminance[i], area);
            let drive = self.neural_drive(sig);
            let mut target = (self.light_diam * self.parasymp_gain * drive
                + self.dark_diam * self.symp_gain * (1.0 - drive))
                / (self.parasymp_gain * drive + self.symp_gain * (1.0 - drive));
            target = target.clamp(self.d_min, self.d_max);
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
