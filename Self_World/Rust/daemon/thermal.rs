//! Thermal model — the physics of heat leaving a body that is working.
//!
//! The interoceptor *feels* thermals: die temperature, fan effort,
//! throttle state. This module is the body's thermal *physics* — a
//! model of where the temperature is going, not just where it is,
//! so the mind can anticipate fever and recovery instead of only
//! reacting to the instantaneous reading.
//!
//! The physics is the standard lumped-capacitance treatment of a
//! processor (Newton's law of cooling + Fourier conduction + the
//! first law of thermodynamics):
//!
//! ```text
//! C · dT/dt = P(t) − (T − T_amb) / R_th(fan)
//! ```
//!
//! - `C` is the thermal capacitance of die + heatsink — how much
//!   energy a degree costs. `τ = R·C` is the time constant.
//! - `P(t)` is package power. RAPL `energy_uj` would be exact but is
//!   root-only on most kernels, so the input is the utilization
//!   proxy `P_idle + (P_limit − P_idle) · load`, with `P_limit`
//!   read live from the readable `constraint_0_power_limit_uw`
//!   sysfs node. The load is *system-wide* on purpose: unlike the
//!   self-process activity channels, heat does not care which
//!   process caused it — the die feels every watt.
//! - `R_th` falls with fan speed: forced convection gives
//!   `h ∝ v^0.6–0.8`, so `R_th(fan) = R0 / (1 + β·u^γ)` with
//!   priors β = 3, γ = 0.75. These are priors, not constants —
//!   different coolers have different β, γ.
//!
//! The model does not assume the priors are right. Two gains are
//! identified online by recursive least squares on observed `dT/dt`
//! (`a = 1/C`, `c = 1/(R0·C)`), and ambient is tracked only from
//! near-equilibrium idle samples, where `T − P·R = T_amb` is
//! identifiable. A machine with a weak cooler or a hot room
//! converges to *its* physics, not a generic laptop's.

use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

// Fan priors — see module docs. β: full-speed fan conducts ~4×
// better than natural convection; γ: airflow→heat-transfer exponent.
const FAN_GAIN_PRIOR: f64 = 3.0;
const FAN_EXPONENT: f64 = 0.75;

// Idle/boost power priors (watts) for the utilization fallback.
const POWER_IDLE_W: f64 = 8.0;
const POWER_LIMIT_FALLBACK_W: f64 = 35.0;

// Online identification rates — the RLS gains adapt on the scale of
// minutes: fast enough to track a dusty heatsink, slow enough that
// sensor noise cannot yank the model.
const RLS_FORGETTING: f64 = 0.9995;
const RLS_P_MAX: f64 = 1.0;
const AMBIENT_TRACK_RATE: f64 = 0.002;

// Ambient is only identifiable at idle equilibrium: low load AND a
// settled die (|dT/dt| small). A hot die climbing would otherwise
// poison the estimate — a 90 °C sample at idle load once latched
// ambient at its clamp ceiling.
const AMBIENT_LOAD_MAX: f64 = 0.05;
const AMBIENT_SETTLED_DT: f64 = 0.05; // °C/s

// Sanity clamps on the identified gains and effective thermal
// resistance — prevents pathological RLS excursions from corrupting
// ambient or forecast horizons.
const A_MIN: f64 = 0.002;
const A_MAX: f64 = 0.2;
const C_MIN: f64 = 0.001;
const C_MAX: f64 = 0.1;
const R_EFF_MIN_K_PER_W: f64 = 0.05;
const R_EFF_MAX_K_PER_W: f64 = 12.0;

/// Forecast horizon for the published sense — one minute is the
/// span over which "she is heating up" is a useful warning rather
/// than noise.
const FORECAST_HORIZON_S: f64 = 60.0;
/// Crossing-time horizon — long enough to matter for thermoregulatory
/// decisions, short enough that held-constant inputs stay honest.
const CROSSING_HORIZON_S: f64 = 600.0;

fn clamp_f64(v: f64, lo: f64, hi: f64) -> f64 {
    if v.is_finite() { v.clamp(lo, hi) } else { lo }
}

/// Read a sysfs/proc file to string, trimmed.
fn read_trimmed(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

/// Package power limit in watts, from the readable RAPL constraint.
///
/// `constraint_0_power_limit_uw` is world-readable even where
/// `energy_uj` is root-only — it is the PL1 the firmware will let
/// the package draw, which is exactly the ceiling the utilization
/// proxy ramps toward.
pub fn find_power_limit_w() -> Option<f32> {
    let mut dirs: Vec<_> = fs::read_dir("/sys/class/powercap")
        .ok()?
        .flatten()
        .map(|e| e.path())
        .collect();
    dirs.sort();

    for dir in dirs {
        if read_trimmed(&dir.join("name")).as_deref() != Some("package-0") {
            continue;
        }
        for suffix in ["constraint_0_power_limit_uw", "constraint_1_power_limit_uw"] {
            if let Some(raw) = read_trimmed(&dir.join(suffix))
                && let Ok(uw) = raw.parse::<u64>()
                && uw > 0
            {
                let watts = (uw as f64) / 1_000_000.0;
                if watts.is_finite() && watts > 0.0 {
                    return Some(watts as f32);
                }
            }
        }
    }
    None
}

/// System-wide CPU busy fraction from `/proc/stat` deltas.
///
/// Whole-system, not per-process: heat is generated by every watt,
/// and attributing it to "her" processes would under-report exactly
/// when the rest of the machine is also working. This is the one
/// place a global counter belongs — the die does not distinguish
/// whose electrons are moving.
fn system_busy_fraction(prev: Option<(u64, u64)>) -> (f64, (u64, u64)) {
    let content = match fs::read_to_string("/proc/stat") {
        Ok(c) => c,
        Err(_) => return (0.0, prev.unwrap_or((0, 0))),
    };
    let Some(line) = content.lines().next() else {
        return (0.0, prev.unwrap_or((0, 0)));
    };
    let mut parts = [0u64; 8];
    let mut n = 0usize;
    for (i, tok) in line.split_whitespace().skip(1).enumerate() {
        if i >= 8 {
            break;
        }
        match tok.parse::<u64>() {
            Ok(v) => {
                parts[i] = v;
                n += 1;
            }
            Err(_) => break,
        }
    }
    if n == 0 {
        return (0.0, prev.unwrap_or((0, 0)));
    }
    // user nice system idle iowait irq softirq steal
    let idle = parts[3].saturating_add(parts[4]);
    let total: u64 = parts[..n].iter().copied().sum();
    let snap = (idle, total);
    let Some((pi, pt)) = prev else {
        return (0.0, snap);
    };
    if total <= pt {
        return (0.0, snap);
    }
    let dt = total - pt;
    let idle_delta = idle.saturating_sub(pi).min(dt);
    let frac = 1.0 - (idle_delta as f64 / dt as f64);
    (clamp_f64(frac, 0.0, 1.0), snap)
}

/// Estimated package power draw — idle floor plus a linear ramp to
/// the package power limit. DVFS makes actual draw sublinear at the
/// top end, which the ramp slightly overestimates: conservative for
/// a thermal model (predicting hotter is safer than cooler).
pub fn power_proxy_w(load_frac: f64, power_limit_w: f64) -> f64 {
    let limit = if power_limit_w.is_finite() && power_limit_w > POWER_IDLE_W {
        power_limit_w
    } else {
        POWER_LIMIT_FALLBACK_W
    };
    POWER_IDLE_W + clamp_f64(load_frac, 0.0, 1.0) * (limit - POWER_IDLE_W)
}

/// Multiplicative cooling conductance at a fan fraction.
///
/// `1 + β·u^γ`: 1.0 at fan-off (natural convection only), ~4.0 at
/// full tilt with the priors. `None` (no sensor) returns 1.0 — the
/// base-convection path only, the same presence discipline the body
/// uses: an absent sensor is never a reading.
pub fn fan_conductance_factor(fan_frac: Option<f64>) -> f64 {
    match fan_frac.filter(|u| u.is_finite()) {
        None => 1.0,
        Some(u) => {
            let u = u.clamp(0.0, 1.0);
            1.0 + FAN_GAIN_PRIOR * u.powf(FAN_EXPONENT)
        }
    }
}

/// What the body feels after one update — the published sense.
#[derive(Clone, Copy, Debug, Default)]
pub struct ThermalReading {
    /// Estimated local ambient (chassis-side) temperature, °C.
    pub ambient_c: f32,
    /// Estimated package power draw, W.
    pub power_w: f32,
    /// Heat leaving the die, W (negative when the gradient reverses).
    pub heat_out_w: f32,
    /// Net heat into the die, W.
    pub net_w: f32,
    /// Modelled temperature rate of change, °C/s (signed).
    pub temp_rate: f32,
    /// Thermal time constant τ = R·C at current fan, seconds.
    pub tau_s: f32,
    /// Predicted die temperature FORECAST_HORIZON_S ahead, °C.
    pub forecast_c: f32,
    /// Seconds until the forecast crosses 85 °C (fever saturation);
    /// 0.0 if already there, −1.0 if it will not within the horizon.
    pub t85_s: f32,
    /// Seconds until the forecast crosses 95 °C (throttle territory);
    /// same sentinel convention as `t85_s`.
    pub t95_s: f32,
}

/// The adaptive lumped-capacitance model — see module docs.
///
/// State is the two RLS-identified gains plus the ambient estimate
/// and the previous sample. Priors make an unidentified model behave
/// like a typical thin laptop (τ ≈ 90 s at mid fan).
#[derive(Debug)]
pub struct ThermalModel {
    /// a = 1/C — °C/s per watt of heat in.
    a_heat: f64,
    /// c = 1/(R0·C) — base cooling rate per second per kelvin of
    /// gradient at fan = 0, before the conductance factor.
    c_cool: f64,
    ambient_c: f64,
    ambient_initialized: bool,
    last_temp_c: Option<f64>,
    last_instant: Option<Instant>,
    /// (idle, total) jiffies snapshot for /proc/stat deltas.
    proc_prev: Option<(u64, u64)>,
    /// Diagonal RLS covariance — the regression has two regressors
    /// and they are weakly correlated in practice, so the diagonal
    /// approximation stays stable without matrix inversion.
    rls_p11: f64,
    rls_p22: f64,
    /// Package power limit (W) — probed once at construction; an
    /// absent powercap falls back to the prior rather than
    /// re-scanning sysfs every update.
    power_limit_w: f64,
}

impl Default for ThermalModel {
    fn default() -> Self {
        Self::new()
    }
}

impl ThermalModel {
    /// New.
    pub fn new() -> Self {
        Self {
            a_heat: 0.02,  // C ≈ 50 J/K
            c_cool: 0.011, // τ ≈ 90 s at fan = 0
            ambient_c: 25.0,
            ambient_initialized: false,
            last_temp_c: None,
            last_instant: None,
            proc_prev: None,
            rls_p11: 1e-3,
            rls_p22: 1e-3,
            power_limit_w: find_power_limit_w()
                .map(|v| v as f64)
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(POWER_LIMIT_FALLBACK_W),
        }
    }

    /// Advance the model with one sensed sample.
    pub fn update(
        &mut self,
        temp_c: Option<f32>,
        fan_frac: Option<f32>,
        dt: f64,
    ) -> Option<ThermalReading> {
        let temp_c = temp_c.filter(|t| t.is_finite())? as f64;
        let (load_frac, snap) = system_busy_fraction(self.proc_prev);
        self.proc_prev = Some(snap);
        let fan_frac = fan_frac.filter(|f| f.is_finite()).map(|f| f as f64);
        let power_w = power_proxy_w(load_frac, self.power_limit_w);
        let fan_factor = fan_conductance_factor(fan_frac);
        let dt = if dt.is_finite() {
            dt.clamp(0.0, 10.0)
        } else {
            0.0
        };

        let Some(prev_temp) = self.last_temp_c else {
            self.last_temp_c = Some(temp_c);
            self.last_instant = Some(Instant::now());
            return Some(self.reading(temp_c, power_w, fan_factor, 0.0));
        };
        if dt <= 0.0 {
            self.last_instant = Some(Instant::now());
            return Some(self.reading(temp_c, power_w, fan_factor, 0.0));
        }

        let gradient = temp_c - self.ambient_c;
        let measured = ((temp_c - prev_temp) / dt).clamp(-2.0, 2.0);

        // Regression: dT/dt = a·P − c·g(fan)·(T − T_amb) + ε.
        let phi0 = power_w;
        let phi1 = -fan_factor * gradient;
        let inv_lambda = 1.0 / RLS_FORGETTING;
        let p11_prior = (self.rls_p11 * inv_lambda).min(RLS_P_MAX);
        let p22_prior = (self.rls_p22 * inv_lambda).min(RLS_P_MAX);
        let denom = 1.0 + phi0 * (p11_prior * phi0) + phi1 * (p22_prior * phi1);
        if denom.is_finite() && denom > 0.0 {
            let k1 = p11_prior * phi0 / denom;
            let k2 = p22_prior * phi1 / denom;
            let err = measured - (self.a_heat * phi0 + self.c_cool * phi1);
            let t1 = self.a_heat + k1 * err;
            let t2 = self.c_cool + k2 * err;
            self.a_heat = clamp_f64(t1, A_MIN, A_MAX);
            self.c_cool = clamp_f64(t2, C_MIN, C_MAX);
            self.rls_p11 = (p11_prior - k1 * phi0 * p11_prior).clamp(1e-8, RLS_P_MAX);
            self.rls_p22 = (p22_prior - k2 * phi1 * p22_prior).clamp(1e-8, RLS_P_MAX);
        }

        self.track_ambient(
            temp_c,
            load_frac,
            power_w,
            fan_factor,
            measured.abs() < AMBIENT_SETTLED_DT,
        );
        self.last_temp_c = Some(temp_c);
        self.last_instant = Some(Instant::now());

        let gradient = temp_c - self.ambient_c;
        let temp_rate = self.a_heat * power_w - self.c_cool * fan_factor * gradient;
        Some(self.reading(temp_c, power_w, fan_factor, temp_rate))
    }

    /// Ambient = the temperature the die relaxes toward with no heat
    /// input: T_amb ≈ T − P·R. Only near-equilibrium idle samples
    /// qualify — off-equilibrium readings are transient states, not
    /// climate.
    fn track_ambient(
        &mut self,
        temp_c: f64,
        load_frac: f64,
        power_w: f64,
        fan_factor: f64,
        settled: bool,
    ) {
        if !settled || load_frac > AMBIENT_LOAD_MAX {
            return;
        }
        let r_eff = if self.c_cool > 0.0 && fan_factor > 0.0 {
            (self.a_heat / (self.c_cool * fan_factor)).clamp(R_EFF_MIN_K_PER_W, R_EFF_MAX_K_PER_W)
        } else {
            0.0
        };
        let sample = temp_c - power_w * r_eff;
        if !sample.is_finite() {
            return;
        }
        if self.ambient_initialized {
            self.ambient_c += AMBIENT_TRACK_RATE * (sample - self.ambient_c);
        } else {
            self.ambient_c = sample;
            self.ambient_initialized = true;
        }
        self.ambient_c = clamp_f64(self.ambient_c, -20.0, 50.0);
    }

    /// Assemble the published reading from current state.
    fn reading(
        &self,
        temp_c: f64,
        power_w: f64,
        fan_factor: f64,
        temp_rate: f64,
    ) -> ThermalReading {
        let gradient = temp_c - self.ambient_c;
        let heat_out = self.c_cool * fan_factor * gradient / self.a_heat.max(1e-9);
        let tau = 1.0 / (self.c_cool * fan_factor).max(1e-6);
        let (forecast, t85, t95) = self.forecast(temp_c, power_w, fan_factor);
        ThermalReading {
            ambient_c: self.ambient_c as f32,
            power_w: power_w as f32,
            heat_out_w: heat_out as f32,
            net_w: (power_w - heat_out) as f32,
            temp_rate: temp_rate as f32,
            tau_s: tau as f32,
            forecast_c: forecast as f32,
            t85_s: t85 as f32,
            t95_s: t95 as f32,
        }
    }

    /// Closed-form projection: T(t) = T_ss + (T0 − T_ss)·e^(−t/τ),
    /// monotonic toward T_ss, so each threshold crosses at most once
    /// and the crossing time solves analytically.
    fn forecast(&self, temp_c: f64, power_w: f64, fan_factor: f64) -> (f64, f64, f64) {
        let tau = 1.0 / (self.c_cool * fan_factor).max(1e-6);
        let t_ss = self.ambient_c + self.a_heat * power_w / (self.c_cool * fan_factor).max(1e-9);
        let horizon = FORECAST_HORIZON_S;
        let final_t = t_ss + (temp_c - t_ss) * (-horizon / tau).exp();

        let crossing = |threshold: f64| -> f64 {
            if temp_c >= threshold {
                return 0.0;
            }
            if t_ss <= threshold {
                return -1.0;
            }
            let denom = temp_c - t_ss;
            if denom.abs() < 1e-9 {
                return -1.0;
            }
            let ratio = (threshold - t_ss) / denom;
            if !ratio.is_finite() || ratio <= 0.0 {
                return -1.0;
            }
            let t_hit = -tau * ratio.ln();
            if t_hit.is_finite() && (0.0..=CROSSING_HORIZON_S).contains(&t_hit) {
                t_hit
            } else {
                -1.0
            }
        };
        (final_t, crossing(85.0), crossing(95.0))
    }

    /// Seconds since construction/last update — diagnostic only.
    pub fn last_update_age(&self) -> Option<Duration> {
        self.last_instant.map(|i| i.elapsed())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(model: &mut ThermalModel, temps: &[f64], dt: f64, fan: Option<f32>) {
        for &t in temps {
            model.update(Some(t as f32), fan, dt);
        }
    }

    #[test]
    fn test_first_sample_initializes_without_derivative() {
        let mut m = ThermalModel::new();
        let r = m.update(Some(50.0), Some(0.5), 1.0).expect("reading");
        assert_eq!(r.temp_rate, 0.0);
        assert!(!m.ambient_initialized);
    }

    #[test]
    fn test_no_sensor_is_no_reading() {
        let mut m = ThermalModel::new();
        assert!(m.update(None, Some(0.5), 1.0).is_none());
        assert!(m.update(Some(f32::NAN), Some(0.5), 1.0).is_none());
    }

    #[test]
    fn test_cooling_when_hot_and_idle() {
        let mut m = ThermalModel::new();
        m.ambient_c = 25.0;
        m.ambient_initialized = true;
        m.a_heat = 0.02;
        m.c_cool = 0.011;
        feed(&mut m, &[90.0, 89.0, 88.0], 1.0, Some(1.0));
        let r = m.reading(88.0, 10.0, fan_conductance_factor(Some(1.0)), 0.0);
        assert!(r.tau_s > 0.0);
        assert!(
            r.forecast_c < 88.0,
            "hot die must forecast cooling: {}",
            r.forecast_c
        );
    }

    #[test]
    fn test_forecast_matches_closed_form() {
        let mut m = ThermalModel::new();
        m.ambient_c = 25.0;
        m.ambient_initialized = true;
        m.a_heat = 0.02;
        m.c_cool = 0.011;
        let fan = Some(0.5f32);
        let g = fan_conductance_factor(fan.map(|f| f as f64));
        let p = 30.0;
        let tau = 1.0 / (0.011 * g);
        let t_ss = 25.0 + 0.02 * p / (0.011 * g);
        let expected = t_ss + (50.0 - t_ss) * (-60.0 / tau).exp();
        let r = m.reading(50.0, p, g, 0.0);
        assert!((r.forecast_c as f64 - expected).abs() < 0.01);
        assert!((r.tau_s as f64 - tau).abs() < 0.01);
    }

    #[test]
    fn test_crossing_times() {
        let mut m = ThermalModel::new();
        m.ambient_c = 25.0;
        m.ambient_initialized = true;
        m.a_heat = 0.02;
        m.c_cool = 0.011;
        let r = m.reading(80.0, 51.0, fan_conductance_factor(Some(0.0)), 0.0);
        let t_ss = 25.0 + 0.02 * 51.0 / 0.011;
        assert!(t_ss > 95.0);
        assert!(r.t85_s >= 0.0 && r.t85_s <= 600.0);
        assert!(r.t95_s >= 0.0 && r.t95_s <= 600.0);
        assert!(r.t85_s < r.t95_s, "85 must be reached before 95");
        let r2 = m.reading(96.0, 51.0, fan_conductance_factor(Some(0.0)), 0.0);
        assert_eq!(r2.t85_s, 0.0);
        assert_eq!(r2.t95_s, 0.0);
        let r3 = m.reading(50.0, 8.0, fan_conductance_factor(Some(1.0)), 0.0);
        assert_eq!(r3.t85_s, -1.0);
        assert_eq!(r3.t95_s, -1.0);
    }

    #[test]
    fn test_ambient_waits_for_settled_idle() {
        let mut m = ThermalModel::new();
        m.a_heat = 0.02;
        m.c_cool = 0.011;
        m.track_ambient(60.0, 0.01, 8.0, 4.0, false);
        assert!(!m.ambient_initialized);
        m.track_ambient(45.0, 0.01, 8.0, 4.0, true);
        assert!(m.ambient_initialized);
        assert!((m.ambient_c - 41.4).abs() < 0.5, "ambient {}", m.ambient_c);
    }

    #[test]
    fn test_rls_gains_stay_in_bounds() {
        let mut m = ThermalModel::new();
        for i in 0..50 {
            let t = 50.0 + (i as f64 % 7.0);
            m.update(Some(t as f32), Some(1.0), 0.05);
        }
        assert!((A_MIN..=A_MAX).contains(&m.a_heat));
        assert!((C_MIN..=C_MAX).contains(&m.c_cool));
    }

    #[test]
    fn test_fan_conductance_bounds() {
        assert_eq!(fan_conductance_factor(None), 1.0);
        assert_eq!(fan_conductance_factor(Some(f64::NAN)), 1.0);
        let off = fan_conductance_factor(Some(0.0));
        let full = fan_conductance_factor(Some(1.0));
        assert!((off - 1.0).abs() < 1e-9);
        assert!(full > 3.5 && full < 4.5);
        let mut m = ThermalModel::new();
        m.ambient_c = 25.0;
        m.ambient_initialized = true;
        let r_off = m.reading(60.0, 20.0, fan_conductance_factor(Some(0.0)), 0.0);
        let r_full = m.reading(60.0, 20.0, fan_conductance_factor(Some(1.0)), 0.0);
        assert!(r_full.tau_s < r_off.tau_s);
    }

    #[test]
    fn test_power_proxy_bounds() {
        let idle = power_proxy_w(0.0, 50.0);
        let full = power_proxy_w(1.0, 50.0);
        assert!(idle < full);
        assert!((idle - POWER_IDLE_W).abs() < 1e-9);
        assert!((full - 50.0).abs() < 1e-9);
        assert!((power_proxy_w(2.0, 50.0) - 50.0).abs() < 1e-9);
    }
}
