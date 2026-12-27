//! Curve geometry — the mathematics of the hand's path.
//!
//! Bezier and Catmull-Rom splines turn a handful of control points
//! into a continuous stroke; arc length turns that stroke into a
//! measurable distance. All of it is Bernstein-weighted polynomial
//! evaluation and numerical quadrature — no imagery, only numbers.

/// A point in the plane.
pub type Point = (f64, f64);

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

fn lerp_pt(a: Point, b: Point, t: f64) -> Point {
    (lerp(a.0, b.0, t), lerp(a.1, b.1, t))
}

/// Evaluate a cubic Bézier at parameter `t ∈ [0, 1]` by de Casteljau
/// subdivision — numerically stable for all `t`, unlike the raw
/// Bernstein expansion.
pub fn cubic_bezier(p: [Point; 4], t: f64) -> Point {
    let ab = lerp_pt(p[0], p[1], t);
    let bc = lerp_pt(p[1], p[2], t);
    let cd = lerp_pt(p[2], p[3], t);
    let abc = lerp_pt(ab, bc, t);
    let bcd = lerp_pt(bc, cd, t);
    lerp_pt(abc, bcd, t)
}

/// Evaluate a quadratic Bézier at `t` (a cubic with coincident
/// control points degenerates to this; kept separate for clarity).
pub fn quadratic_bezier(p: [Point; 3], t: f64) -> Point {
    let ab = lerp_pt(p[0], p[1], t);
    let bc = lerp_pt(p[1], p[2], t);
    lerp_pt(ab, bc, t)
}

/// Split a cubic Bézier at `t` into left and right halves — the
/// same de Casteljau lattice that evaluates the curve also yields
/// the two control polygons of the subdivision.
pub fn cubic_bezier_subdivide(p: [Point; 4], t: f64) -> ([Point; 4], [Point; 4]) {
    let ab = lerp_pt(p[0], p[1], t);
    let bc = lerp_pt(p[1], p[2], t);
    let cd = lerp_pt(p[2], p[3], t);
    let abc = lerp_pt(ab, bc, t);
    let bcd = lerp_pt(bc, cd, t);
    let m = lerp_pt(abc, bcd, t);
    ([p[0], ab, abc, m], [m, bcd, cd, p[3]])
}

/// Sample a cubic Bézier into `n + 1` evenly spaced points in
/// parameter space.
pub fn sample_cubic(p: [Point; 4], n: usize) -> Vec<Point> {
    (0..=n)
        .map(|i| cubic_bezier(p, i as f64 / n as f64))
        .collect()
}

/// Catmull-Rom spline through `points`: the curve passes *through*
/// every control point (interpolating, unlike Bézier). `t` is the
/// global parameter in `[0, points.len() - 1]`.
pub fn catmull_rom(points: &[Point], t: f64) -> Point {
    if points.is_empty() {
        return (0.0, 0.0);
    }
    if points.len() == 1 {
        return points[0];
    }
    let i = (t.floor() as usize).min(points.len() - 2);
    let u = t - i as f64;
    // Phantom endpoints: duplicate the boundary points so the curve
    // doesn't overshoot off the ends.
    let p0 = points[i.saturating_sub(1).min(points.len() - 1)];
    let p1 = points[i];
    let p2 = points[(i + 1).min(points.len() - 1)];
    let p3 = points[(i + 2).min(points.len() - 1)];
    let u2 = u * u;
    let u3 = u2 * u;
    (
        0.5 * (2.0 * p1.0
            + (-p0.0 + p2.0) * u
            + (2.0 * p0.0 - 5.0 * p1.0 + 4.0 * p2.0 - p3.0) * u2
            + (-p0.0 + 3.0 * p1.0 - 3.0 * p2.0 + p3.0) * u3),
        0.5 * (2.0 * p1.1
            + (-p0.1 + p2.1) * u
            + (2.0 * p0.1 - 5.0 * p1.1 + 4.0 * p2.1 - p3.1) * u2
            + (-p0.1 + 3.0 * p1.1 - 3.0 * p2.1 + p3.1) * u3),
    )
}

/// Euclidean length of a polyline.
pub fn polyline_length(points: &[Point]) -> f64 {
    points
        .windows(2)
        .map(|w| ((w[1].0 - w[0].0).powi(2) + (w[1].1 - w[0].1).powi(2)).sqrt())
        .sum()
}

/// Arc length of a cubic Bézier by Simpson's rule — `n` panels,
/// `n` even. The speed `|dB/dt|` is itself a degree-4 polynomial's
/// square root, so there is no closed form worth having; quadrature
/// is the honest answer.
pub fn cubic_bezier_arc_length(p: [Point; 4], n: usize) -> f64 {
    debug_assert!(n % 2 == 0 && n > 0, "Simpson needs a positive even n");
    let speed = |t: f64| {
        // B'(t) = 3(1-t)²(P1-P0) + 6(1-t)t(P2-P1) + 3t²(P3-P2)
        let mt = 1.0 - t;
        let dx = 3.0 * mt * mt * (p[1].0 - p[0].0)
            + 6.0 * mt * t * (p[2].0 - p[1].0)
            + 3.0 * t * t * (p[3].0 - p[2].0);
        let dy = 3.0 * mt * mt * (p[1].1 - p[0].1)
            + 6.0 * mt * t * (p[2].1 - p[1].1)
            + 3.0 * t * t * (p[3].1 - p[2].1);
        (dx * dx + dy * dy).sqrt()
    };
    let h = 1.0 / n as f64;
    let mut sum = speed(0.0) + speed(1.0);
    for i in 1..n {
        sum += if i % 2 == 1 { 4.0 } else { 2.0 } * speed(i as f64 * h);
    }
    sum * h / 3.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bezier_endpoints_and_midpoint() {
        // Straight line disguised as a curve: all control points
        // collinear and evenly spaced → the curve IS the line.
        let line = [(0.0, 0.0), (1.0 / 3.0, 0.0), (2.0 / 3.0, 0.0), (1.0, 0.0)];
        for i in 0..=10 {
            let t = i as f64 / 10.0;
            let (x, y) = cubic_bezier(line, t);
            assert!((x - t).abs() < 1e-9, "t={t} x={x}");
            assert!(y.abs() < 1e-12);
        }
    }

    #[test]
    fn bezier_subdivision_recomposes() {
        let p = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)];
        let (left, right) = cubic_bezier_subdivide(p, 0.5);
        // The join point of the two halves is the curve's midpoint.
        let mid_left = cubic_bezier(left, 1.0);
        let mid_right = cubic_bezier(right, 0.0);
        let direct = cubic_bezier(p, 0.5);
        assert_eq!(mid_left, direct);
        assert_eq!(mid_right, direct);
    }

    #[test]
    fn arc_length_straight_line() {
        let line = [(0.0, 0.0), (1.0 / 3.0, 0.0), (2.0 / 3.0, 0.0), (1.0, 0.0)];
        let len = cubic_bezier_arc_length(line, 100);
        assert!((len - 1.0).abs() < 1e-10, "len={len}");
    }

    #[test]
    fn arc_length_quarter_circle_approx() {
        // A cubic Bézier can approximate a quarter circle; its arc
        // length should land near π/2 · r, not the chord length 1.
        let k = 0.552_284_749; // circle-approximation constant
        let p = [(1.0, 0.0), (1.0, k), (k, 1.0), (0.0, 1.0)];
        let len = cubic_bezier_arc_length(p, 200);
        let quarter = std::f64::consts::FRAC_PI_2;
        assert!((len - quarter).abs() < 0.001, "len={len} want≈{quarter}");
    }

    #[test]
    fn catmull_rom_interpolates() {
        let pts = [(0.0, 0.0), (1.0, 2.0), (2.0, -1.0), (3.0, 0.0)];
        // At integer parameters the spline passes through the points.
        for (i, &p) in pts.iter().enumerate().skip(1).take(2) {
            let q = catmull_rom(&pts, i as f64);
            assert!((q.0 - p.0).abs() < 1e-9 && (q.1 - p.1).abs() < 1e-9);
        }
    }
}
