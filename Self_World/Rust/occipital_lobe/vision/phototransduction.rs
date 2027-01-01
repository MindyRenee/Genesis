//! Rod phototransduction cascade: biochemical kinetics.
//! Port of eye/phototransduction.py — same rate equations and defaults.
//!
//! Includes the approved optimization: steady-state photocurrent vs.
//! light is a smooth monotonic function, so we precompute a LUT once and
//! interpolate per frame instead of running 60-iteration bisection per
//! pixel. `steady_state_current_exact` remains for parity tests.

use ndarray::{Array1, Array2};

/// Phototransduction.
pub struct Phototransduction {
    pub k_act: f64,
    pub k_roff: f64,
    pub k_g: f64,
    pub k_goff: f64,
    pub k_p: f64,
    pub k_poff: f64,
    pub k_syn: f64,
    pub k_hyd: f64,
    pub k_leak: f64,
    pub g_max: f64,
    pub k_cgmp: f64,
    pub adapt: bool,
    pub k_adapt: f64,
}

impl Default for Phototransduction {
    fn default() -> Self {
        Self {
            k_act: 1.0,
            k_roff: 2.0,
            k_g: 5.0,
            k_goff: 10.0,
            k_p: 2.0,
            k_poff: 1.0,
            k_syn: 80.0,
            k_hyd: 0.05,
            k_leak: 0.02,
            g_max: 1.0,
            k_cgmp: 0.5,
            adapt: true,
            k_adapt: 0.5,
        }
    }
}

impl Phototransduction {
    /// New.
    pub fn new() -> Self {
        Self::default()
    }

    fn rhs(&self, _t: f64, y: &[f64; 4], flash: f64) -> [f64; 4] {
        let [r, g, pde, cg] = *y;
        let d_r = self.k_act * flash - self.k_roff * r;
        let d_g = self.k_g * r - self.k_goff * g;
        let d_pde = self.k_p * g - self.k_poff * pde;
        let cg_pos = cg.max(0.0);
        let k_syn_eff = if self.adapt {
            self.k_syn * (1.0 + self.k_adapt * self.k_cgmp / (cg_pos + self.k_cgmp))
        } else {
            self.k_syn
        };
        let d_cg = k_syn_eff - self.k_hyd * pde * cg_pos - self.k_leak * cg_pos;
        [d_r, d_g, d_pde, d_cg]
    }

    /// CNG channel current, normalized to dark-adapted level.
    /// I = g_max * cn / (K_cGMP + cn), cn = cGMP / cG_dark.
    pub fn current(&self, cgmp: f64, cg_dark: Option<f64>) -> f64 {
        let cgd = cg_dark.unwrap_or(self.k_syn / self.k_leak);
        let cn = cgmp.max(0.0) / cgd;
        self.g_max * cn / (self.k_cgmp + cn)
    }

    /// Integrate response to a brief flash (RK4, fixed step).
    /// flash_amplitude: photon flux during [flash_start, flash_start+dur).
    pub fn respond(
        &self,
        t: &[f64],
        flash_amplitude: f64,
        flash_start: f64,
        flash_duration: f64,
    ) -> FlashResponse {
        if t.is_empty() {
            return FlashResponse {
                t: Vec::new(),
                r_star: Vec::new(),
                g_star: Vec::new(),
                pde_star: Vec::new(),
                cgmp: Vec::new(),
                current: Vec::new(),
            };
        }
        let c_g_dark = self.k_syn / self.k_leak;
        let mut y = [0.0, 0.0, 0.0, c_g_dark];
        let dt = if t.len() > 1 { t[1] - t[0] } else { 0.001 };
        // resolve flash edges: cap step at duration/5 like Python max_step
        let h = dt.min(flash_duration / 5.0).min(0.02);
        // A zero/negative flash duration (or degenerate sampling) must
        // not stall the integrator — ti would never advance.
        let h = if h.is_finite() && h > 0.0 { h } else { 0.001 };
        let mut r_star = Vec::with_capacity(t.len());
        let mut g_star = Vec::with_capacity(t.len());
        let mut pde_star = Vec::with_capacity(t.len());
        let mut cgmp = Vec::with_capacity(t.len());
        let mut current = Vec::with_capacity(t.len());

        let mut ti = t[0];
        let mut next_out = 0usize;
        // record the initial state for the first sample time(s)
        while next_out < t.len() && t[next_out] <= ti + 1e-12 {
            r_star.push(y[0]);
            g_star.push(y[1]);
            pde_star.push(y[2]);
            cgmp.push(y[3]);
            current.push(self.current(y[3], Some(c_g_dark)));
            next_out += 1;
        }
        let flash = |tt: f64| {
            if tt >= flash_start && tt < flash_start + flash_duration {
                flash_amplitude
            } else {
                0.0
            }
        };
        while next_out < t.len() {
            // RK4 step of size h (may subdivide dt for output sampling)
            let f = flash(ti);
            let k1 = self.rhs(ti, &y, f);
            let y2 = std::array::from_fn(|i| y[i] + 0.5 * h * k1[i]);
            let k2 = self.rhs(ti + 0.5 * h, &y2, flash(ti + 0.5 * h));
            let y3 = std::array::from_fn(|i| y[i] + 0.5 * h * k2[i]);
            let k3 = self.rhs(ti + 0.5 * h, &y3, flash(ti + 0.5 * h));
            let y4 = std::array::from_fn(|i| y[i] + h * k3[i]);
            let k4 = self.rhs(ti + h, &y4, flash(ti + h));
            for i in 0..4 {
                y[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
            ti += h;
            while next_out < t.len() && t[next_out] <= ti + 1e-12 {
                r_star.push(y[0]);
                g_star.push(y[1]);
                pde_star.push(y[2]);
                cgmp.push(y[3]);
                current.push(self.current(y[3], Some(c_g_dark)));
                next_out += 1;
            }
        }
        FlashResponse {
            t: t.to_vec(),
            r_star,
            g_star,
            pde_star,
            cgmp,
            current,
        }
    }

    /// Exact steady-state photocurrent under constant illumination
    /// (scalar bisection — the reference the LUT is checked against).
    pub fn steady_state_current_exact(&self, light: f64) -> f64 {
        let hnu = light.max(0.0);
        let r = self.k_act * hnu / self.k_roff;
        let g = self.k_g * r / self.k_goff;
        let pde = self.k_p * g / self.k_poff;
        let k = self.k_cgmp;
        let c_g_dark = self.k_syn / self.k_leak;
        let mut lo = 0.0f64;
        let mut hi = (4.0 * c_g_dark + self.k_syn / self.k_leak).max(
            (self.k_syn * (1.0 + self.k_adapt) + 1.0) / (self.k_leak + self.k_hyd * pde).max(1e-12),
        );
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            let ksyn = if self.adapt {
                self.k_syn * (1.0 + self.k_adapt * k / (mid + k))
            } else {
                self.k_syn
            };
            let f = ksyn - (self.k_hyd * pde + self.k_leak) * mid;
            if f > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let c_g = 0.5 * (lo + hi);
        let cn = c_g / c_g_dark;
        self.g_max * cn / (self.k_cgmp + cn)
    }

    /// Build the steady-state LUT: log-spaced light grid -> current.
    /// One-time cost ~ LUT_POINTS bisections; per-frame cost is interp.
    pub fn build_lut(&self, n_points: usize) -> SuppressionLut {
        SuppressionLut::new(self, n_points)
    }

    /// Steady-state photocurrent, vectorized over an image via the LUT.
    /// Returns I_ss(light) array in \[0,1\]-ish (1 = dark-adapted max).
    pub fn steady_state_image(&self, lut: &SuppressionLut, light: &Array2<f64>) -> Array2<f64> {
        light.mapv(|l| lut.current(l))
    }
}

/// FlashResponse.
pub struct FlashResponse {
    pub t: Vec<f64>,
    pub r_star: Vec<f64>,
    pub g_star: Vec<f64>,
    pub pde_star: Vec<f64>,
    pub cgmp: Vec<f64>,
    pub current: Vec<f64>,
}

/// Lookup table for steady_state_current: uniform grid in log10(light).
pub struct SuppressionLut {
    /// log10(light) grid, ascending; first entry covers light <= grid_min.
    pub log_grid: Vec<f64>,
    /// I_ss at each grid point.
    pub currents: Vec<f64>,
    /// I_ss at light = 0 (the dark-adapted reference).
    pub i_dark: f64,
}

impl SuppressionLut {
    const LOG_MIN: f64 = -9.0;
    const LOG_MAX: f64 = 9.0;

    /// New.
    pub fn new(pt: &Phototransduction, n_points: usize) -> Self {
        let n = n_points.max(2);
        let mut log_grid = Vec::with_capacity(n);
        let mut currents = Vec::with_capacity(n);
        for i in 0..n {
            let lg = Self::LOG_MIN + (Self::LOG_MAX - Self::LOG_MIN) * i as f64 / (n - 1) as f64;
            log_grid.push(lg);
            currents.push(pt.steady_state_current_exact(10f64.powf(lg)));
        }
        let i_dark = pt.steady_state_current_exact(0.0);
        Self {
            log_grid,
            currents,
            i_dark,
        }
    }

    /// I_ss(light): linear interpolation in log10(light); clamps outside.
    #[inline]
    pub fn current(&self, light: f64) -> f64 {
        if light <= 0.0 {
            return self.i_dark;
        }
        let lg = light.log10();
        if lg <= Self::LOG_MIN {
            return self.currents[0];
        }
        if lg >= Self::LOG_MAX {
            return *self.currents.last().unwrap();
        }
        // binary search for bracket
        let n = self.log_grid.len();
        let mut lo = 0usize;
        let mut hi = n - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.log_grid[mid] <= lg {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let x0 = self.log_grid[lo];
        let x1 = self.log_grid[hi];
        let a = (lg - x0) / (x1 - x0);
        self.currents[lo] * (1.0 - a) + self.currents[hi] * a
    }

    /// Suppression signal = 1 - I_ss/I_dark in \[0,1\], vectorized.
    pub fn suppression_image(&self, light: &Array2<f64>, gain: f64) -> Array2<f64> {
        light.mapv(|l| {
            let i = self.current(l * gain);
            (1.0 - i / self.i_dark).clamp(0.0, 1.0)
        })
    }

    /// Scalar suppression for tests/parity checks.
    pub fn suppression(&self, light: f64, gain: f64) -> f64 {
        let i = self.current(light * gain);
        (1.0 - i / self.i_dark).clamp(0.0, 1.0)
    }
}

#[allow(dead_code)]
fn _unused(_: Array1<f64>) {}

#[cfg(test)]
mod tests {
    use super::*;

    /// A zero-duration flash must not stall the integrator: the step
    /// cap `duration/5` collapses to 0 and `ti` would never advance.
    #[test]
    fn respond_survives_zero_flash_duration() {
        let pt = Phototransduction::new();
        let t: Vec<f64> = (0..100).map(|i| i as f64 * 0.001).collect();
        let out = pt.respond(&t, 1.0, 0.01, 0.0);
        assert_eq!(out.t.len(), t.len());
        assert_eq!(out.cgmp.len(), t.len());
        assert!(out.cgmp.iter().all(|c| c.is_finite()));
    }

    #[test]
    fn respond_survives_empty_time_base() {
        let pt = Phototransduction::new();
        let out = pt.respond(&[], 1.0, 0.0, 0.01);
        assert!(out.t.is_empty() && out.cgmp.is_empty());
    }

    #[test]
    fn lut_matches_exact_steady_state() {
        let pt = Phototransduction::new();
        let lut = pt.build_lut(256);
        for &light in &[0.0, 1e-6, 1e-3, 0.1, 1.0, 10.0, 1e4] {
            let exact = pt.steady_state_current_exact(light);
            let approx = lut.current(light);
            assert!(
                (exact - approx).abs() < 0.01,
                "light={light}: lut={approx} exact={exact}"
            );
        }
    }
}
