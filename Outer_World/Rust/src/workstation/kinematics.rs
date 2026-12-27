//! Pointer kinematics — the physics of a hand reaching for a target.
//!
//! Two models cover what a desktop pointer actually does:
//!
//! - **Minimum-jerk trajectories** (Flash & Hogan, 1985): the
//!   smoothest possible motion between two points in a fixed time —
//!   what trained human aiming looks like, and what a believable
//!   synthetic pointer should imitate.
//! - **Critically damped springs**: the pointer as a mass on a
//!   spring with no oscillation — how real cursor physics and UI
//!   animation settle onto a target without overshoot.
//!
//! Both are closed-form; no simulation loop required.

/// Minimum-jerk profile: position fraction at normalized time `t`.
/// `10t³ − 15t⁴ + 6t⁵` — zero velocity *and* zero acceleration at
/// both ends, the mathematical definition of "smooth aim".
pub fn min_jerk(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
}

/// Minimum-jerk *velocity* profile — the bell-shaped speed curve of
/// a human flick: slow start, fast middle, gentle arrival.
pub fn min_jerk_velocity(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    30.0 * t * t * (1.0 - t) * (1.0 - t)
}

/// Smoothstep easing `3t² − 2t³` — the cheap cousin of min-jerk for
/// UI transitions that don't need the full hand-model.
pub fn smoothstep(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Position of a critically damped spring at time `t`, closed form.
/// The ODE `x'' + 2ωx' + ω²x = ω²·target` (damping ratio ζ = 1, the
/// boundary between oscillation and sluggishness) solves to
/// `(C₁ + C₂t)e^(−ωt) + target` with `C₁ = x₀ − target`,
/// `C₂ = v₀ + ω(x₀ − target)`.
pub fn damped_spring_position(x0: f64, v0: f64, target: f64, omega: f64, t: f64) -> f64 {
    let c1 = x0 - target;
    let c2 = v0 + omega * c1;
    let e = (-omega * t).exp();
    (c1 + c2 * t) * e + target
}

/// Velocity of the same spring — the derivative of the position
/// law: `(C₂ − ω(C₁ + C₂t))e^(−ωt)`.
pub fn damped_spring_velocity(x0: f64, v0: f64, target: f64, omega: f64, t: f64) -> f64 {
    let c1 = x0 - target;
    let c2 = v0 + omega * c1;
    let e = (-omega * t).exp();
    (c2 - omega * (c1 + c2 * t)) * e
}

/// One semi-implicit Euler step of the same spring — for callers
/// that want to *simulate* (variable frame rates, interruptions)
/// rather than evaluate the closed form.
pub fn damped_spring_step(x: &mut f64, v: &mut f64, target: f64, omega: f64, dt: f64) {
    let accel = omega * omega * (target - *x) - 2.0 * omega * *v;
    *v += accel * dt;
    *x += *v * dt;
}

/// Time for the spring to get within `tolerance` of target from
/// rest at `x0` — inverts the envelope numerically (bisection),
/// because the closed form has no elementary inverse in `t`.
pub fn damped_spring_settling_time(x0: f64, target: f64, omega: f64, tolerance: f64) -> f64 {
    let mut lo = 0.0;
    let mut hi = 1.0;
    while (damped_spring_position(x0, 0.0, target, omega, hi) - target).abs() > tolerance {
        hi *= 2.0;
        if hi > 1e6 {
            return f64::INFINITY;
        }
    }
    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        if (damped_spring_position(x0, 0.0, target, omega, mid) - target).abs() > tolerance {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_jerk_endpoints_and_midpoint() {
        assert_eq!(min_jerk(0.0), 0.0);
        assert_eq!(min_jerk(1.0), 1.0);
        assert!((min_jerk(0.5) - 0.5).abs() < 1e-12);
        // Symmetric: the profile mirrors around t=0.5.
        assert!((min_jerk(0.25) + min_jerk(0.75) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn min_jerk_velocity_is_bell() {
        assert_eq!(min_jerk_velocity(0.0), 0.0);
        assert_eq!(min_jerk_velocity(1.0), 0.0);
        // Peak at t=0.5.
        assert!(min_jerk_velocity(0.5) > min_jerk_velocity(0.2));
        assert!(min_jerk_velocity(0.5) > min_jerk_velocity(0.8));
        // Integral ≈ 1 (position travels the full distance).
        let n = 1000;
        let area: f64 = (0..n)
            .map(|i| min_jerk_velocity(i as f64 / n as f64))
            .sum::<f64>()
            / n as f64;
        assert!((area - 1.0).abs() < 0.01, "area={area}");
    }

    #[test]
    fn spring_settles_without_overshoot() {
        // Critically damped: approach from below, never cross.
        let mut prev = damped_spring_position(0.0, 0.0, 10.0, 4.0, 0.0);
        for i in 1..=200 {
            let x = damped_spring_position(0.0, 0.0, 10.0, 4.0, i as f64 * 0.02);
            assert!(x >= prev - 1e-9, "overshot at step {i}: {x} < {prev}");
            assert!(x <= 10.0 + 1e-9, "exceeded target at step {i}");
            prev = x;
        }
        assert!((prev - 10.0).abs() < 0.01);
    }

    #[test]
    fn spring_step_matches_closed_form() {
        // Semi-implicit Euler with small dt should track the exact
        // solution closely.
        let (x0, v0, target, omega) = (0.0, 0.0, 5.0, 3.0);
        let mut x = x0;
        let mut v = v0;
        let dt = 0.001;
        for i in 1..=500 {
            damped_spring_step(&mut x, &mut v, target, omega, dt);
            let t = i as f64 * dt;
            let exact = damped_spring_position(x0, v0, target, omega, t);
            assert!((x - exact).abs() < 0.01, "t={t} x={x} exact={exact}");
        }
    }

    #[test]
    fn settling_time_is_finite_and_grows_with_distance() {
        let near = damped_spring_settling_time(0.0, 1.0, 4.0, 0.001);
        let far = damped_spring_settling_time(0.0, 10.0, 4.0, 0.001);
        assert!(near.is_finite() && far.is_finite());
        assert!(far > near);
    }
}
