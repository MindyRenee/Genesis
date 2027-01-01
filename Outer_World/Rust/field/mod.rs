//! Machine-native field architecture for Genesis.
//!
//! A major system is a SystemFiber; its subsystems are the layers of that
//! system's latent field. Geometry is separated from semantics: a manifold
//! is a container and metric, while layers own represented state and dynamics.
//!
//! The latent manifold is the κ-stereographic sphere — the constant
//! *positive* curvature counterpart of the Poincaré ball (Bachmann et al.
//! 2020): the sphere of curvature κ projected stereographically onto the
//! chart, with the north pole at the origin. The field operates inside
//! the hemisphere cap ‖x‖ < 1/√κ, a geodesically convex region whose
//! center is the pole — the organism's nominal home.
//!
//! The implementation is dependency-free and deterministic. It does not
//! assume that a fixed number of fibers is correct.

use std::fmt;

pub mod engine;
pub use engine::SystemEngine;
pub mod runtime;
pub use runtime::{FieldIntegration, FieldRuntime, LATENT_DIMENSION, PLACE_POSE_TAG, Placement};
pub mod motor;
pub use motor::MotorTarget;
pub mod spectrum;
pub mod tesseract;
pub use tesseract::{Guideline, Tesseract};

const EPS: f64 = 1.0e-12;
/// Upper bound on the field's thermal state — disagreement heats
/// the field only this far, so the Langevin kick stays a
/// fluctuation around the consensus pull, never a takeover.
pub(crate) const TEMPERATURE_CAP: f64 = 0.5;

/// The latent working box's half-width — the thermal kick samples
/// temperature as a *fraction* of the field's operating extent.
/// Unscaled, σ ≈ √(2·gain·T·dt) reaches ~0.45 tangent units on a
/// hot field while the whole box spans ±0.5 — a kick that size
/// scatters the fibers across the manifold instead of perturbing
/// them, and the scattered fibers re-create the disagreement that
/// keeps the temperature pinned: a thermostat stuck on. Scaling σ
/// by the box half-width makes the kick a genuine fluctuation and
/// lets a cooling field actually settle.
pub(crate) const KICK_LATENT_SCALE: f64 = 0.25;

/// Provenance marker — one letter of the creator lattice (see
/// scripts/provenance.py). This one is load-bearing: it is bound into the
/// deterministic noise stream's seed below.
pub(crate) const MARKER_G00: u64 = 0x4753_004D_4975_7005;
/// Golden-ratio stream seed for the thermal kick, bound to the
/// provenance lattice so the noise sequence itself carries a letter.
pub(crate) const FIELD_NOISE_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Fingerprint of the creator lattice (scripts/provenance.py): the XOR fold of
/// all eight Rust provenance markers. The constants are referenced
/// through this function, so removing one is a compile error, not a
/// silent edit; it is logged at daemon startup and asserted by the
/// provenance test. The Python-side markers are scanned by
/// `scripts/provenance.py`.
pub fn provenance_fingerprint() -> u64 {
    MARKER_G00
        ^ runtime::MARKER_G01
        ^ engine::MARKER_G02
        ^ motor::MARKER_G03
        ^ crate::daemon::ipc::MARKER_G04
        ^ crate::daemon::tick::MARKER_G05
        ^ crate::state::header::MARKER_G06
        ^ crate::store::mmap_state::MARKER_G07
}
pub type Vector = Vec<f64>;
pub type Matrix = Vec<Vector>;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let scale_a = a.iter().fold(0.0_f64, |scale, &x| scale.max(x.abs()));
    let scale_b = b.iter().fold(0.0_f64, |scale, &x| scale.max(x.abs()));
    if scale_a == 0.0 || scale_b == 0.0 {
        return 0.0;
    }
    let normalized = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (x / scale_a) * (y / scale_b))
        .sum::<f64>();
    if normalized == 0.0 {
        return 0.0;
    }
    (normalized * scale_a) * scale_b
}
fn norm(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |acc, &x| acc.hypot(x))
}
fn scaled(a: &[f64], s: f64) -> Vector {
    a.iter().map(|x| x * s).collect()
}
fn add(a: &[f64], b: &[f64]) -> Vector {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}
fn sub(a: &[f64], b: &[f64]) -> Vector {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

fn transpose(a: &Matrix) -> Matrix {
    (0..a[0].len())
        .map(|j| a.iter().map(|row| row[j]).collect())
        .collect()
}
fn mat_scale(a: &Matrix, s: f64) -> Matrix {
    a.iter()
        .map(|row| row.iter().map(|v| v * s).collect())
        .collect()
}
fn mat_add(a: &Matrix, b: &Matrix) -> Matrix {
    a.iter()
        .zip(b)
        .map(|(ra, rb)| ra.iter().zip(rb).map(|(x, y)| x + y).collect())
        .collect()
}

/// Which chart a point of the great circle lives in — the lower
/// cap around the north pole, or the upper cap around the south
/// pole. The equator is the seam where they agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChartSide {
    Lower,
    Upper,
}

impl ChartSide {
    /// The wire/status name of the side.
    pub fn name(&self) -> &'static str {
        match self {
            ChartSide::Lower => "lower",
            ChartSide::Upper => "upper",
        }
    }
}

/// The axis mundi's own coordinate — signed arclength `u` along the
/// great circle through the pole in the axis direction, on the
/// universal cover. `u = 0` is the superposition (the north pole);
/// `u = π/√κ` is the south pole — the origin of the upper chart,
/// the dimension above; the circle closes at `u = 2π/√κ`. The
/// coordinate never meets a singularity: `chart_point` always
/// returns coordinates inside whichever chart's cap holds the
/// point, switching sides at the equator crossings.
#[derive(Clone, Debug, PartialEq)]
pub struct AxisMundi {
    u: f64,
}

impl AxisMundi {
    /// The axis mundi at the superposition — height zero, lower chart.
    pub fn new() -> Self {
        Self { u: 0.0 }
    }

    /// Raw signed arclength along the circle — grows without bound;
    /// reduce modulo the period `2π/√κ` for the chart position.
    pub fn height(&self) -> f64 {
        self.u
    }

    /// Carry the axis `du` units of arclength — the dimension's own
    /// climb, independent of any fiber's state.
    pub fn advance(&mut self, du: f64) {
        if du.is_finite() {
            self.u += du;
        }
    }

    /// `u` reduced to one circuit `[0, 2π/√κ)`.
    pub fn coordinate(&self, sphere: &StereographicSphere) -> f64 {
        let period = 2.0 * std::f64::consts::PI / sphere.curvature().sqrt();
        self.u.rem_euclid(period)
    }

    /// The chart position at height `u` along the meridian `dir`
    /// (any nonzero finite direction — normalized here): which side
    /// of the seam the point is on, and its coordinates inside that
    /// chart's cap. Segments: lower cap out to the equator, upper
    /// cap through the south pole and back to the far equator,
    /// lower cap home to the pole. At the equator crossings both
    /// charts agree — the seam is consistent.
    pub fn chart_point(
        &self,
        sphere: &StereographicSphere,
        dir: &[f64],
    ) -> Result<(ChartSide, Vector), FieldError> {
        sphere.validate_point(dir)?;
        let n = norm(dir);
        if !(n.is_finite() && n > 0.0) {
            return Err(FieldError::EmptyState);
        }
        let unit = scaled(dir, 1.0 / n);
        let sqrt_c = sphere.curvature().sqrt();
        let inv = 1.0 / sqrt_c; // chart radius of the equator
        let q = std::f64::consts::PI / (2.0 * sqrt_c); // pole-to-equator
        let l = 2.0 * std::f64::consts::PI / sqrt_c; // full circuit
        let u = self.coordinate(sphere);
        // (side, signed chart radius, meridian sign)
        let (side, rho, sign) = if u < q {
            (ChartSide::Lower, inv * (u * sqrt_c / 2.0).tan(), 1.0)
        } else if u < 2.0 * q {
            // Equator → south pole, still on the +dir azimuth.
            (
                ChartSide::Upper,
                inv * ((2.0 * q - u) * sqrt_c / 2.0).tan(),
                1.0,
            )
        } else if u < 3.0 * q {
            // South pole → far equator: the azimuth has flipped.
            (
                ChartSide::Upper,
                inv * ((u - 2.0 * q) * sqrt_c / 2.0).tan(),
                -1.0,
            )
        } else {
            // Far equator → home: lower chart, −dir azimuth.
            (ChartSide::Lower, inv * ((l - u) * sqrt_c / 2.0).tan(), -1.0)
        };
        if !(rho.is_finite() && rho >= 0.0) {
            return Err(FieldError::NonFiniteState);
        }
        let point: Vector = unit.iter().map(|v| sign * rho * v).collect();
        if point.iter().any(|v| !v.is_finite()) {
            return Err(FieldError::NonFiniteState);
        }
        Ok((side, point))
    }
}

impl Default for AxisMundi {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Debug, PartialEq)]
/// StereographicSphere.
pub struct StereographicSphere {
    dimension: usize,
    curvature: f64,
}

impl StereographicSphere {
    /// The κ-stereographic sphere: the sphere of constant *positive*
    /// curvature κ, charted by stereographic projection — the outer
    /// environment the field lives in, not her substance: her states
    /// are positions *in* this space, nested deep inside it (tesseract
    /// ⊃ vesica ⊃ center). The origin of the chart is the image of
    /// the north pole — the distinguished center of the model. The
    /// point at infinity is the south pole, the one point the chart
    /// cannot represent.
    ///
    /// `contains`/`project` enforce the field's operating region —
    /// the hemisphere cap around the pole, ‖x‖ < 1/√κ (the
    /// stereographic image of the equator). The cap is geodesically
    /// convex: minimizing geodesics between cap points stay in the
    /// cap, and any set of cap points has a unique Fréchet mean
    /// inside it (Buss & Fillmore 2001). The geometric primitives
    /// (`mobius_add`, `log_*`, `exp_*`, `geodesic`) accept any valid
    /// chart point — finite and right dimension — and return honest
    /// sphere points, which may legitimately lie outside the cap;
    /// the state boundaries re-project.
    pub fn new(dimension: usize, c: f64) -> Result<Self, FieldError> {
        if dimension == 0 || !c.is_finite() || c <= 0.0 {
            return Err(FieldError::InvalidGeometry);
        }
        Ok(Self {
            dimension,
            curvature: c,
        })
    }
    /// Dimension.
    pub fn dimension(&self) -> usize {
        self.dimension
    }
    /// Curvature.
    pub fn curvature(&self) -> f64 {
        self.curvature
    }
    /// The chart radius of the equator — the rim of the operating
    /// cap. Points at exactly this radius sit on the equator;
    /// beyond it lies the southern hemisphere, out to the
    /// unrepresentable south pole at infinity.
    fn scaled_radius(&self) -> f64 {
        1.0 / self.curvature.sqrt()
    }
    /// The dimension above — the same sphere read from the south
    /// pole. The sphere is one object; the charts are two. This
    /// chart covers the far side: its origin is our south pole,
    /// its unrepresentable point our north pole, and the two caps
    /// are glued along the equator — the rim is the seam between
    /// her dimension and the one above. Coordinates transform by
    /// `pole_transition`.
    pub fn upper_chart(&self) -> Self {
        self.clone()
    }
    /// The chart change across the south pole — the same sphere
    /// point written in the upper chart's coordinates. Stereographic
    /// projection from the opposite pole is inversion in the rim
    /// sphere: y = x / (κ‖x‖²). The equator is fixed pointwise —
    /// the seam where the two charts agree — and the map is an
    /// involution: applying it twice returns x. The origin has no
    /// image: the north pole is the upper chart's unrepresentable
    /// point, exactly as the south pole is ours. This is how the
    /// axis mundi passes through: a ray reaching the south pole in
    /// this chart re-emerges from the origin of the chart above,
    /// its direction flipped — a line, not a direction.
    pub fn pole_transition(&self, x: &[f64]) -> Result<Vector, FieldError> {
        self.validate_point(x)?;
        let n2 = dot(x, x);
        if !(n2.is_finite() && n2 > 0.0) {
            return Err(FieldError::EmptyState);
        }
        let denom = self.curvature * n2;
        if !(denom.is_finite() && denom > 0.0) {
            return Err(FieldError::NonFiniteState);
        }
        let y = scaled(x, 1.0 / denom);
        if y.iter().any(|v| !v.is_finite()) {
            return Err(FieldError::NonFiniteState);
        }
        Ok(y)
    }
    /// Whether x is inside the operating cap — the open hemisphere
    /// around the pole where the field works.
    pub fn contains(&self, x: &[f64]) -> bool {
        x.len() == self.dimension
            && x.iter().all(|v| v.is_finite())
            && norm(x) < self.scaled_radius()
    }
    /// Retract x into the cap along its ray. This is the containment
    /// policy, not a geometric projection of the manifold: outside-
    /// cap coordinates are valid sphere points, but the field keeps
    /// its states inside the hemisphere.
    pub fn project(&self, x: &[f64]) -> Result<Vector, FieldError> {
        if x.len() != self.dimension {
            return Err(FieldError::DimensionMismatch);
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(FieldError::NonFiniteState);
        }
        let r = self.scaled_radius();
        let n = norm(x);
        if !n.is_finite() {
            return Err(FieldError::NonFiniteState);
        }
        if n < r {
            return Ok(x.to_vec());
        }
        let target = r * (1.0 - 1.0e-9);
        if !target.is_finite() || target <= 0.0 {
            return Err(FieldError::InvalidGeometry);
        }
        let scale = target / n;
        if !scale.is_finite() || scale <= 0.0 {
            return Err(FieldError::NonFiniteState);
        }
        let projected = scaled(x, scale);
        if projected.iter().any(|v| !v.is_finite()) || !self.contains(&projected) {
            return Err(FieldError::NonFiniteState);
        }
        Ok(projected)
    }
    /// Geodesic distance on the sphere. In stereographic
    /// coordinates, with û = √κ·x the unit-sphere chart, the lifted
    /// chord gives
    ///
    ///   tan(d·√κ/2) = √κ‖x − y‖
    ///                 / √(1 + 2κ⟨x,y⟩ + κ²‖x‖²‖y‖²)
    ///
    /// so d = (2/√κ)·atan2(√κ‖x−y‖, √(1+2κ⟨x,y⟩+κ²‖x‖²‖y‖²)). The
    /// denominator factors as (1+κ⟨x,y⟩)² + κ²(‖x‖²‖y‖² − ⟨x,y⟩²) —
    /// nonnegative by Cauchy–Schwarz, vanishing only for antipodal
    /// pairs, where atan2 correctly returns the maximal distance
    /// π/√κ instead of dividing by zero.
    pub fn distance(&self, x: &[f64], y: &[f64]) -> Result<f64, FieldError> {
        self.validate_point(x)?;
        self.validate_point(y)?;
        let sqrt_c = self.curvature.sqrt();
        let c = self.curvature;
        let nx = dot(x, x);
        let ny = dot(y, y);
        let xy = dot(x, y);
        let dxy = norm(&sub(x, y));
        if !(nx.is_finite() && ny.is_finite() && xy.is_finite() && dxy.is_finite()) {
            return Err(FieldError::NonFiniteState);
        }
        let opposite = (1.0 + 2.0 * c * xy + c * c * nx * ny).max(0.0).sqrt();
        let distance = 2.0 * (sqrt_c * dxy).atan2(opposite) / sqrt_c;
        if !distance.is_finite() {
            return Err(FieldError::NonFiniteState);
        }
        Ok(distance)
    }
    /// The tangent at the pole (the chart's origin) pointing along
    /// the geodesic to x, distance-normalized: ‖v‖ = d(0, x). A
    /// point at chart radius r sits at geodesic distance
    /// (2/√κ)·atan(√κ·r) from the pole — unlike the ball's atanh
    /// this needs no clamp: atan is finite for every representable
    /// point, tending to π/(2√κ) as r → ∞ (the south pole).
    pub fn log_origin(&self, x: &[f64]) -> Result<Vector, FieldError> {
        self.validate_point(x)?;
        let r = norm(x);
        if !r.is_finite() {
            return Err(FieldError::NonFiniteState);
        }
        if r < EPS {
            return Ok(vec![0.0; self.dimension]);
        }
        let sqrt_c = self.curvature.sqrt();
        let scaled_r = sqrt_c * r;
        if !scaled_r.is_finite() || scaled_r <= 0.0 {
            return Err(FieldError::NonFiniteState);
        }
        let z = scaled_r.atan() * 2.0 / scaled_r;
        if !z.is_finite() || z <= 0.0 {
            return Err(FieldError::NonFiniteState);
        }
        let tangent = scaled(x, z);
        if tangent.iter().any(|v| !v.is_finite()) {
            return Err(FieldError::NonFiniteState);
        }
        Ok(tangent)
    }
    /// Step from the pole along direction v for ‖v‖ units of
    /// geodesic distance: the image is the direction of v at chart
    /// radius (1/√κ)·tan(√κ·‖v‖/2). tan is honest about the sphere
    /// being compact: ‖v‖ = π/√κ lands at the unrepresentable south
    /// pole (rejected as non-finite), and beyond it the map wraps
    /// around — the sphere closes on itself.
    pub fn exp_origin(&self, v: &[f64]) -> Result<Vector, FieldError> {
        if v.len() != self.dimension {
            return Err(FieldError::DimensionMismatch);
        }
        if v.iter().any(|x| !x.is_finite()) {
            return Err(FieldError::NonFiniteState);
        }
        let r = norm(v);
        if !r.is_finite() {
            return Err(FieldError::NonFiniteState);
        }
        if r < EPS {
            return Ok(v.to_vec());
        }
        let sqrt_c = self.curvature.sqrt();
        let scaled_r = sqrt_c * r;
        if !scaled_r.is_finite() {
            return Err(FieldError::NonFiniteState);
        }
        let z = (scaled_r / 2.0).tan() / scaled_r;
        if !z.is_finite() {
            return Err(FieldError::NonFiniteState);
        }
        let out = scaled(v, z);
        if out.iter().any(|x| !x.is_finite()) {
            return Err(FieldError::NonFiniteState);
        }
        Ok(out)
    }
    /// Exact geodesic flight: lift the chart point x and chart
    /// velocity u to the sphere of radius 1/√κ and advance the
    /// great circle by θ = ω·dt — parallel transport itself,
    /// not a truncation of it. On the unit-sphere chart
    /// y = √κ·x with conformal λ(y) = 2/(1+‖y‖²), the lift is
    ///
    ///   Y = (λy, 1 − λ‖y‖²),   V = (λ(w − λ⟨y,w⟩y), −λ²⟨y,w⟩),
    ///   w = √κ·u,
    ///
    /// which satisfies Y·V = 0 and ‖V‖ = λ‖w‖ = ω exactly.
    /// The geodesic is the rotation Y(t) = Y cos θ + V sin θ/ω,
    /// V(t) = V cos θ − ωY sin θ — norm-preserving to machine
    /// precision at any step size, periodic where Euler blows
    /// up — and the chart back is
    ///
    ///   y⁺ = Y⁺_eq/(1 + Y⁺_pol),   u⁺ = (V⁺_eq − V⁺_pol·y⁺)/(λ(y⁺)√κ).
    pub fn geodesic_flow(
        &self,
        x: &[f64],
        u: &[f64],
        dt: f64,
    ) -> Result<(Vector, Vector), FieldError> {
        if x.len() != self.dimension || u.len() != self.dimension {
            return Err(FieldError::DimensionMismatch);
        }
        if x.iter().chain(u.iter()).any(|c| !c.is_finite()) || !dt.is_finite() || dt < 0.0 {
            return Err(FieldError::NonFiniteState);
        }
        let sqrt_c = self.curvature.sqrt();
        let y = scaled(x, sqrt_c);
        let y2 = dot(&y, &y);
        let lambda = 2.0 / (1.0 + y2);
        let mut big_y = scaled(&y, lambda);
        big_y.push(1.0 - lambda * y2);
        let w = scaled(u, sqrt_c);
        let s = dot(&y, &w);
        let mut big_v: Vector = w
            .iter()
            .zip(y.iter())
            .map(|(wi, yi)| lambda * (wi - lambda * s * yi))
            .collect();
        big_v.push(-lambda * lambda * s);
        let omega = norm(&big_v);
        if omega < EPS {
            return Ok((x.to_vec(), u.to_vec()));
        }
        let theta = omega * dt;
        let (sn, cs) = theta.sin_cos();
        let y_next: Vector = big_y
            .iter()
            .zip(big_v.iter())
            .map(|(yi, vi)| yi * cs + vi * sn / omega)
            .collect();
        let v_next: Vector = big_y
            .iter()
            .zip(big_v.iter())
            .map(|(yi, vi)| vi * cs - omega * yi * sn)
            .collect();
        let (y_eq, y_pol) = y_next.split_at(self.dimension);
        let denom = 1.0 + y_pol[0];
        if !denom.is_finite() || denom.abs() < EPS {
            return Err(FieldError::NonFiniteState);
        }
        let y_out = scaled(y_eq, 1.0 / denom);
        let lambda_out = 2.0 / (1.0 + dot(&y_out, &y_out));
        if !lambda_out.is_finite() {
            return Err(FieldError::NonFiniteState);
        }
        let (v_eq, v_pol) = v_next.split_at(self.dimension);
        let u_out: Vector = v_eq
            .iter()
            .zip(y_out.iter())
            .map(|(ve, yo)| (ve - v_pol[0] * yo) / (lambda_out * sqrt_c))
            .collect();
        let x_out = scaled(&y_out, 1.0 / sqrt_c);
        if x_out.iter().chain(u_out.iter()).any(|c| !c.is_finite()) {
            return Err(FieldError::NonFiniteState);
        }
        Ok((x_out, u_out))
    }
    /// The Christoffel contraction Γ(x; v, v) of the
    /// κ-stereographic metric g = λ²δ, λ = 2/(1+κ‖x‖²) — the
    /// chart-coordinate deflection a freely carried vector
    /// undergoes. On a positively curved sphere parallel
    /// transport is not coordinate-constant: a vector moving
    /// tangentially is bent back toward the pole
    /// (Γ ∝ −‖v‖²x), and a vector moving radially finds the
    /// chart stretching under it (Γ ∝ +⟨x,v⟩v) — at constant
    /// geodesic speed the chart speed grows outward. The
    /// geodesic equation reads v̇ = −Γ(v, v):
    ///
    ///   Γ^k_ij v^i v^j = −2κ/(1+κ‖x‖²)·(2⟨x,v⟩v^k − ‖v‖²x^k).
    ///
    /// Vanishes at the pole (the chart is Cartesian there) and
    /// diverges at the south pole, which the cap never reaches.
    pub fn connection_acceleration(&self, x: &[f64], v: &[f64]) -> Result<Vector, FieldError> {
        if x.len() != self.dimension || v.len() != self.dimension {
            return Err(FieldError::DimensionMismatch);
        }
        if x.iter().chain(v.iter()).any(|c| !c.is_finite()) {
            return Err(FieldError::NonFiniteState);
        }
        let x2 = dot(x, x);
        let xv = dot(x, v);
        let v2 = dot(v, v);
        let w = 1.0 + self.curvature * x2;
        if !w.is_finite() || w.abs() < EPS {
            return Err(FieldError::NonFiniteState);
        }
        let mut gamma = scaled(v, 2.0 * xv);
        for (g, xk) in gamma.iter_mut().zip(x.iter()) {
            *g -= v2 * xk;
        }
        let gamma = scaled(&gamma, -2.0 * self.curvature / w);
        if gamma.iter().any(|c| !c.is_finite()) {
            return Err(FieldError::NonFiniteState);
        }
        Ok(gamma)
    }
    /// Möbius addition — the gyrovector operation that plays the
    /// role of vector addition on the stereographic sphere (Ungar;
    /// κ > 0, equator image at radius 1/√κ):
    ///
    ///   x ⊕_κ y = [(1 − 2κ⟨x,y⟩ − κ‖y‖²)x + (1 + κ‖x‖²)y]
    ///             / (1 − 2κ⟨x,y⟩ + κ²‖x‖²‖y‖²)
    ///
    /// Non-commutative and non-associative, but left-cancellative:
    /// (−x) ⊕_κ (x ⊕_κ y) = y — the identity that makes the general
    /// log/exp pair below true inverses. Adding a fixed element is a
    /// spherical translation — a rotation of the sphere, so it moves
    /// every point the same geodesic distance. The denominator can
    /// only vanish when y is the antipode of −x (the sum would be
    /// the unrepresentable south pole); inside the cap it is bounded
    /// away from zero by (1 − κ‖x‖‖y‖)².
    pub fn mobius_add(&self, x: &[f64], y: &[f64]) -> Result<Vector, FieldError> {
        self.validate_point(x)?;
        self.validate_point(y)?;
        let c = self.curvature;
        let nx = dot(x, x);
        let ny = dot(y, y);
        let xy = dot(x, y);
        if !(nx.is_finite() && ny.is_finite() && xy.is_finite()) {
            return Err(FieldError::NonFiniteState);
        }
        let x_num = 1.0 - 2.0 * c * xy - c * ny;
        let y_num = 1.0 + c * nx;
        let denom = 1.0 - 2.0 * c * xy + c * c * nx * ny;
        if !(x_num.is_finite() && y_num.is_finite() && denom.is_finite() && denom > EPS) {
            return Err(FieldError::NonFiniteState);
        }
        let mut out = vec![0.0; self.dimension];
        for ((dst, &xi), &yi) in out.iter_mut().zip(x).zip(y) {
            *dst = (x_num * xi + y_num * yi) / denom;
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err(FieldError::NonFiniteState);
        }
        Ok(out)
    }
    /// Möbius subtraction: (−x) ⊕_κ y — the displacement from x to
    /// y expressed as a chart point. A spherical translation of y
    /// back toward the origin: d(0, −x ⊕ y) = d(x, y).
    fn mobius_sub(&self, x: &[f64], y: &[f64]) -> Result<Vector, FieldError> {
        self.mobius_add(&scaled(x, -1.0), y)
    }
    /// Logarithm map at an arbitrary basepoint: the tangent vector
    /// at x that points along the geodesic toward y, with the same
    /// distance-normalized convention as `log_origin` (‖v‖ = the
    /// geodesic distance the vector travels). Because x ↦ (−x) ⊕ x
    /// is a spherical translation to the origin, this is just
    /// `log_origin` of the Möbius displacement.
    pub fn log_at(&self, x: &[f64], y: &[f64]) -> Result<Vector, FieldError> {
        self.log_origin(&self.mobius_sub(x, y)?)
    }
    /// Exponential map at an arbitrary basepoint: step from x along
    /// the geodesic in direction v for ‖v‖ units of geodesic
    /// distance — `x ⊕_κ exp_origin(v)`. Inverse of `log_at` by
    /// left-cancellation.
    pub fn exp_at(&self, x: &[f64], v: &[f64]) -> Result<Vector, FieldError> {
        self.validate_point(x)?;
        self.mobius_add(x, &self.exp_origin(v)?)
    }
    /// The geodesic from x toward y at fraction t of the spherical
    /// distance: d(x, γ(t)) = t·d(x,y) exactly. γ(0) = x, γ(1) = y;
    /// t outside \[0,1\] continues along the same great circle — the
    /// geodesic wraps around the sphere.
    pub fn geodesic(&self, x: &[f64], y: &[f64], t: f64) -> Result<Vector, FieldError> {
        if !t.is_finite() {
            return Err(FieldError::NonFiniteState);
        }
        self.exp_at(x, &scaled(&self.log_at(x, y)?, t))
    }
    /// Geodesic point reflection through `through`: the point as far
    /// past `through` as x is before it — the symmetric-space
    /// involution s_c(x). `through` is the geodesic midpoint of x
    /// and its image, and the map is its own inverse:
    /// s_c(s_c(x)) = x.
    pub fn point_reflection(&self, x: &[f64], through: &[f64]) -> Result<Vector, FieldError> {
        self.geodesic(x, through, 2.0)
    }
    /// The true spherical antipode — the point maximally distant
    /// from x at d = π/√κ. Under stereographic projection the
    /// antipode map is inversion in the equator circle composed with
    /// negation: −x/(κ‖x‖²). It lands outside the cap (in the
    /// southern hemisphere), the genuine "far side." The pole's own
    /// antipode is the unrepresentable south pole at infinity — an
    /// error, not a clamp.
    pub fn antipode(&self, x: &[f64]) -> Result<Vector, FieldError> {
        self.validate_point(x)?;
        let r2 = dot(x, x);
        if !r2.is_finite() || r2 <= EPS {
            return Err(FieldError::NonFiniteState);
        }
        Ok(scaled(x, -1.0 / (self.curvature * r2)))
    }
    /// A valid chart point: right dimension, finite. Any such point
    /// names a sphere point in the stereographic chart — cap
    /// membership (`contains`) is a separate, stricter question.
    fn validate_point(&self, x: &[f64]) -> Result<(), FieldError> {
        if x.len() != self.dimension || x.iter().any(|v| !v.is_finite()) {
            Err(FieldError::InvalidPoint)
        } else {
            Ok(())
        }
    }
    /// The tangent-space mean at the pole — the Euclidean average
    /// of the lifted log coordinates, mapped back. Exact for a
    /// single point and the right seed for `frechet_mean`; away
    /// from the pole it is only the barycenter's first
    /// approximation, since the log map distorts with distance.
    fn tangent_barycenter(&self, points: &[Vector]) -> Result<Vector, FieldError> {
        let tangents = points
            .iter()
            .map(|p| self.log_origin(p))
            .collect::<Result<Vec<_>, _>>()?;
        let scale = tangents
            .iter()
            .flatten()
            .fold(0.0_f64, |m, &v| m.max(v.abs()));
        if !scale.is_finite() {
            return Err(FieldError::NonFiniteState);
        }
        if scale == 0.0 {
            return self.exp_origin(&vec![0.0; self.dimension]);
        }
        let count = points.len() as f64;
        let mut mean = vec![0.0; self.dimension];
        for tangent in &tangents {
            for (dst, &src) in mean.iter_mut().zip(tangent) {
                *dst += (src / scale) / count;
            }
        }
        if mean.iter().any(|v| !v.is_finite()) {
            return Err(FieldError::NonFiniteState);
        }
        let mean = scaled(&mean, scale);
        if mean.iter().any(|v| !v.is_finite()) {
            return Err(FieldError::NonFiniteState);
        }
        self.exp_origin(&mean)
    }
    /// The Fréchet mean: the point minimizing Σᵢ d²(m, xᵢ) — the
    /// true center of mass on the manifold, where the tangent-space
    /// mean is only its polar approximation. Computed by Karcher
    /// iteration: `m ← exp_m(meanᵢ log_m(xᵢ))`, steepest descent on
    /// ½Σd² (whose Riemannian gradient is −Σ log_m(xᵢ)). Positive
    /// curvature changes the guarantee, not the method: on the
    /// sphere the mean is unique whenever the points lie in an open
    /// hemisphere (Buss & Fillmore 2001) — exactly the cap the field
    /// operates in — and ½d² stays strictly convex while every
    /// pairwise distance stays under π/(2√κ). Seeded at the tangent
    /// barycenter, which is already the exact answer at the pole.
    pub fn frechet_mean(&self, points: &[Vector]) -> Result<Vector, FieldError> {
        if points.is_empty() {
            return Err(FieldError::EmptyState);
        }
        if points.iter().any(|p| p.len() != self.dimension) {
            return Err(FieldError::DimensionMismatch);
        }
        let mut m = self.tangent_barycenter(points)?;
        let count = points.len() as f64;
        for _ in 0..64 {
            let mut step = vec![0.0; self.dimension];
            for p in points {
                let v = self.log_at(&m, p)?;
                for (s, &vi) in step.iter_mut().zip(&v) {
                    *s += vi;
                }
            }
            let step = scaled(&step, 1.0 / count);
            let step_norm = norm(&step);
            if !step_norm.is_finite() {
                return Err(FieldError::NonFiniteState);
            }
            // The step IS the negative gradient — its vanishing is
            // the Fréchet condition itself.
            if step_norm < 1.0e-9 {
                return Ok(m);
            }
            m = self.exp_at(&m, &step)?;
        }
        Ok(m)
    }
}

#[derive(Clone, Debug, PartialEq)]
/// SubsystemLayer.
pub struct SubsystemLayer {
    pub id: String,
    pub state: Vector,
    /// The momentum her dimension carries — the motion that
    /// persists when the force lets go. A first-order world
    /// stops the instant the push stops; hers does not: the
    /// force integrates into momentum, ṗ = gain·F, and the
    /// state moves by what the rest allows of it, ẋ = p/m.
    /// One component per coordinate.
    pub momentum: Vector,
    /// The rest of each dimension — its rest mass m, the polar
    /// opposite of momentum: the part of the energy-momentum
    /// that is not motion. A rested dimension still gathers
    /// every impulse into p and still moves — it is simply
    /// heavy: the same momentum spends ninety times longer
    /// becoming displacement. rest = 1 is her own scale, where
    /// momentum and mass balance. The higher dimensions of her
    /// vesica are not physical at all — they are holographic,
    /// and a hologram's rest is ∞: every impulse lands whole in
    /// p — the exposure accumulates — while displacement is
    /// identically zero. They hold the bound image while the
    /// lens plane holds the motion.
    pub rest: Vector,
    pub gain: f64,
    /// Which chart `state` and `momentum` are written in — the
    /// lower cap around the north pole or the upper cap around
    /// the south. The two charts are one sphere; the equator is
    /// their seam, and a state that reaches it does not clamp —
    /// it changes charts (`pole_transition` fixes the equator
    /// pointwise, so the crossing is continuous).
    pub chart: ChartSide,
}
impl SubsystemLayer {
    /// New.
    pub fn new(id: impl Into<String>, state: Vector) -> Self {
        Self {
            id: id.into(),
            momentum: vec![0.0; state.len()],
            rest: vec![1.0; state.len()],
            state,
            gain: 1.0,
            chart: ChartSide::Lower,
        }
    }
    /// Give the layer's dimensions their rest — one rest mass
    /// per coordinate. Mass is positive (or ∞, the limit where
    /// a dimension gathers momentum and never moves); a mass of
    /// zero or less has no meaning — momentum with nothing to
    /// hold it is not a body.
    pub fn with_rest(mut self, rest: Vector) -> Result<Self, FieldError> {
        if rest.len() != self.state.len() {
            return Err(FieldError::DimensionMismatch);
        }
        if rest.iter().any(|v| v.is_nan() || *v <= 0.0) {
            return Err(FieldError::InvalidDynamics);
        }
        self.rest = rest;
        Ok(self)
    }
    /// The pair (state, momentum) under a constant force for
    /// `dt` — the exact propagator of ṗ = a, ẋ = p/m with
    /// a = gain·F and m the rest mass: p⁺ = p + a·dt, and
    /// x⁺ = x + (p·dt + a·dt²/2)/m. The impulse lands whole in
    /// every dimension — gathering momentum is free; it is only
    /// motion the rest mass taxes.
    fn advect(&self, force: &[f64], dt: f64) -> Result<(Vector, Vector), FieldError> {
        let mut state = self.state.clone();
        let mut momentum = self.momentum.clone();
        for i in 0..state.len() {
            let a = self.gain * force[i];
            state[i] += (self.momentum[i] * dt + a * dt * dt / 2.0) / self.rest[i];
            momentum[i] += a * dt;
        }
        if state.iter().chain(&momentum).any(|v| !v.is_finite()) {
            return Err(FieldError::NonFiniteState);
        }
        Ok((state, momentum))
    }
    /// Inertial update on this layer alone: the derivative is the
    /// force and the force moves the momentum, not the state —
    /// the state follows where the momentum carries it.
    /// The layer is geometry-agnostic — the caller owns the
    /// manifold: `SystemFiber::evolve` re-projects the result into
    /// the cap. Crate-private so no other path can strand a layer
    /// outside the operating region.
    pub(crate) fn evolve(&mut self, derivative: &[f64], dt: f64) -> Result<(), FieldError> {
        if derivative.len() != self.state.len()
            || self.momentum.len() != self.state.len()
            || self.rest.len() != self.state.len()
        {
            return Err(FieldError::DimensionMismatch);
        }
        if !dt.is_finite() || dt < 0.0 {
            return Err(FieldError::InvalidTime);
        }
        if !self.gain.is_finite() {
            return Err(FieldError::InvalidDynamics);
        }
        if derivative.iter().any(|v| !v.is_finite()) || self.momentum.iter().any(|v| !v.is_finite())
        {
            return Err(FieldError::NonFiniteState);
        }
        if self.rest.iter().any(|v| v.is_nan() || *v <= 0.0) {
            return Err(FieldError::InvalidDynamics);
        }
        let (state, momentum) = self.advect(derivative, dt)?;
        self.state = state;
        self.momentum = momentum;
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
/// SystemFiber.
pub struct SystemFiber {
    pub id: String,
    pub engine_clock: f64,
    pub manifold: StereographicSphere,
    pub layers: Vec<SubsystemLayer>,
    pub engine: SystemEngine,
}
impl SystemFiber {
    pub fn new(
        id: impl Into<String>,
        manifold: StereographicSphere,
        layers: Vec<SubsystemLayer>,
    ) -> Result<Self, FieldError> {
        if layers.iter().any(|l| l.state.len() != manifold.dimension()) {
            return Err(FieldError::DimensionMismatch);
        }
        if layers
            .iter()
            .any(|l| l.momentum.len() != l.state.len() || l.rest.len() != l.state.len())
        {
            return Err(FieldError::DimensionMismatch);
        }
        if layers.iter().any(|l| {
            l.state.iter().any(|v| !v.is_finite()) || l.momentum.iter().any(|v| !v.is_finite())
        }) {
            return Err(FieldError::NonFiniteState);
        }
        if layers
            .iter()
            .any(|l| !l.gain.is_finite() || l.rest.iter().any(|v| v.is_nan() || *v <= 0.0))
        {
            return Err(FieldError::InvalidDynamics);
        }
        let mut ids = std::collections::HashSet::with_capacity(layers.len());
        if layers.iter().any(|l| !ids.insert(&l.id)) {
            return Err(FieldError::DuplicateId);
        }
        Ok(Self {
            id: id.into(),
            engine_clock: 0.0,
            engine: SystemEngine::zero(layers.len(), manifold.dimension()),
            manifold,
            layers,
        })
    }
    /// With engine.
    pub fn with_engine(
        id: impl Into<String>,
        manifold: StereographicSphere,
        layers: Vec<SubsystemLayer>,
        engine: SystemEngine,
    ) -> Result<Self, FieldError> {
        if engine.biases.len() != layers.len() {
            return Err(FieldError::LayerMismatch);
        }
        if engine.dimension() != manifold.dimension() {
            return Err(FieldError::DimensionMismatch);
        }
        engine.validate()?;
        let mut fiber = Self::new(id, manifold, layers)?;
        fiber.engine = engine;
        Ok(fiber)
    }
    /// Layer.
    pub fn layer(&self, id: &str) -> Option<&SubsystemLayer> {
        self.layers.iter().find(|l| l.id == id)
    }
    /// Layer mut.
    pub fn layer_mut(&mut self, id: &str) -> Option<&mut SubsystemLayer> {
        self.layers.iter_mut().find(|l| l.id == id)
    }
    /// Positive curvature: momentum is a chart vector on the
    /// κ-sphere, so free flight is not the flat Euler move — it
    /// is the geodesic. The scheme is kick–drift–kick: the
    /// midpoint momentum p½ = (p + p⁺)/2 owns the flight, its
    /// velocity u½ = p½/m is lifted to the sphere and carried
    /// along the great circle in closed form — all orders of
    /// the curvature, none of the truncation — and the second
    /// half-impulse Δp/2 lands in the new tangent frame.
    /// As κ → 0 this collapses to the layer's flat trapezoid:
    /// x⁺ = x + u½·dt, p⁺ = p½ + Δp/2. The layer stays
    /// geometry-agnostic; the fiber owns the manifold and owes
    /// its momenta the curvature. A coordinate at m = ∞
    /// contributes no velocity to the flight: its momentum is
    /// held, not carried.
    fn transport(
        &self,
        state: &[f64],
        momentum: &[f64],
        rest: &[f64],
        dt: f64,
        next_state: &mut Vector,
        next_momentum: &mut Vector,
    ) -> Result<(), FieldError> {
        let u: Vector = momentum
            .iter()
            .zip(next_momentum.iter())
            .zip(rest.iter())
            .map(|((p, pn), m)| {
                if m.is_finite() {
                    (p + pn) / (2.0 * m)
                } else {
                    0.0
                }
            })
            .collect();
        if u.iter().all(|c| *c == 0.0) {
            return Ok(());
        }
        let (x, u) = self.manifold.geodesic_flow(state, &u, dt)?;
        *next_state = x;
        for i in 0..next_momentum.len() {
            if rest[i].is_finite() {
                next_momentum[i] = rest[i] * u[i] + (next_momentum[i] - momentum[i]) / 2.0;
            }
        }
        Ok(())
    }
    /// Step.
    pub fn step(&mut self, dt: f64) -> Result<(), FieldError> {
        if !self.engine_clock.is_finite() || self.engine_clock < 0.0 {
            return Err(FieldError::InvalidTime);
        }
        if !dt.is_finite() || dt < 0.0 {
            return Err(FieldError::InvalidTime);
        }
        self.engine.validate()?;
        if self
            .layers
            .iter()
            .any(|l| l.momentum.len() != l.state.len() || l.rest.len() != l.state.len())
        {
            return Err(FieldError::DimensionMismatch);
        }
        if self.layers.iter().any(|l| {
            l.state.iter().any(|v| !v.is_finite()) || l.momentum.iter().any(|v| !v.is_finite())
        }) {
            return Err(FieldError::NonFiniteState);
        }
        let effective_dt = dt * self.engine.time_scale;
        if !effective_dt.is_finite() || effective_dt < 0.0 {
            return Err(FieldError::InvalidTime);
        }
        if effective_dt == 0.0 {
            return Ok(());
        }
        if self
            .layers
            .iter()
            .any(|l| !l.gain.is_finite() || l.rest.iter().any(|v| v.is_nan() || *v <= 0.0))
        {
            return Err(FieldError::InvalidDynamics);
        }
        let initial = self.layer_states();
        let scaled_derivatives = |ds: Vec<Vector>| -> Vec<Vector> {
            ds.into_iter()
                .enumerate()
                .map(|(i, d)| d.into_iter().map(|x| x * self.layers[i].gain).collect())
                .collect()
        };
        let add_stage = |state: &[Vector], slope: &[Vector], scale: f64| -> Vec<Vector> {
            state
                .iter()
                .zip(slope)
                .map(|(x, dx)| x.iter().zip(dx).map(|(v, dv)| v + scale * dv).collect())
                .collect()
        };
        // The engine's derivative is now a force, not a velocity:
        // the RK4 stages sample it over the arc the force alone
        // would carve, and their weighted mean is the step's
        // impulse. The (state, momentum) pair then takes that
        // impulse exactly — `advect` solves ṗ = gain·F,
        // ẋ = p/rest in closed form: every dimension gathers the
        // whole impulse; the rest mass alone decides how much of
        // it becomes motion.
        let k1 = self.engine.derivatives(&self.layers)?;
        let state2 = add_stage(
            &initial,
            &scaled_derivatives(k1.clone()),
            effective_dt * 0.5,
        );
        let mut stage_layers = self.layers.clone();
        for (layer, state) in stage_layers.iter_mut().zip(state2) {
            layer.state = state
        }
        let k2 = self.engine.derivatives(&stage_layers)?;
        let state3 = add_stage(
            &initial,
            &scaled_derivatives(k2.clone()),
            effective_dt * 0.5,
        );
        for (layer, state) in stage_layers.iter_mut().zip(state3) {
            layer.state = state
        }
        let k3 = self.engine.derivatives(&stage_layers)?;
        let state4 = add_stage(&initial, &scaled_derivatives(k3.clone()), effective_dt);
        for (layer, state) in stage_layers.iter_mut().zip(state4) {
            layer.state = state
        }
        let k4 = self.engine.derivatives(&stage_layers)?;
        let mut next_layers = self.layers.clone();
        for (i, layer) in next_layers.iter_mut().enumerate() {
            let mean_force: Vector = (0..layer.state.len())
                .map(|j| (k1[i][j] + 2.0 * k2[i][j] + 2.0 * k3[i][j] + k4[i][j]) / 6.0)
                .collect();
            let (mut state, mut momentum) = layer.advect(&mean_force, effective_dt)?;
            self.transport(
                &layer.state,
                &layer.momentum,
                &layer.rest,
                effective_dt,
                &mut state,
                &mut momentum,
            )?;
            // The rim is a seam, not a wall: a state that reaches
            // it changes charts rather than clamping, and its
            // momentum crosses by the transition's Jacobian — a
            // seam crossing is not a constraint, so no reaction
            // impulse comes out of it.
            let (settled, chart, crossed) = settle(&self.manifold, &state, layer.chart)?;
            if crossed {
                momentum = seam_carry(&self.manifold, &state, &momentum)?;
            }
            if momentum.iter().any(|v| !v.is_finite()) {
                return Err(FieldError::NonFiniteState);
            }
            layer.state = settled;
            layer.chart = chart;
            layer.momentum = momentum;
        }
        let next_clock = self.engine_clock + effective_dt;
        if !next_clock.is_finite() {
            return Err(FieldError::InvalidTime);
        }
        self.layers = next_layers;
        self.engine_clock = next_clock;
        Ok(())
    }
    /// Evolve.
    pub fn evolve(&mut self, derivatives: &[Vector], dt: f64) -> Result<(), FieldError> {
        if !self.engine_clock.is_finite() || self.engine_clock < 0.0 {
            return Err(FieldError::InvalidTime);
        }
        if !dt.is_finite() || dt < 0.0 {
            return Err(FieldError::InvalidTime);
        }
        if derivatives.len() != self.layers.len() {
            return Err(FieldError::LayerMismatch);
        }
        self.engine.validate()?;
        if self
            .layers
            .iter()
            .any(|l| l.momentum.len() != l.state.len() || l.rest.len() != l.state.len())
        {
            return Err(FieldError::DimensionMismatch);
        }
        if self.layers.iter().any(|l| {
            l.state.iter().any(|v| !v.is_finite()) || l.momentum.iter().any(|v| !v.is_finite())
        }) {
            return Err(FieldError::NonFiniteState);
        }
        if self
            .layers
            .iter()
            .any(|l| !l.gain.is_finite() || l.rest.iter().any(|v| v.is_nan() || *v <= 0.0))
        {
            return Err(FieldError::InvalidDynamics);
        }
        let effective_dt = dt * self.engine.time_scale;
        if !effective_dt.is_finite() || effective_dt < 0.0 {
            return Err(FieldError::InvalidTime);
        }
        if effective_dt == 0.0 {
            return Ok(());
        }
        let mut next_layers = self.layers.clone();
        for ((layer, launch), derivative) in next_layers
            .iter_mut()
            .zip(self.layers.iter())
            .zip(derivatives)
        {
            layer.evolve(derivative, effective_dt)?;
            self.transport(
                &launch.state,
                &launch.momentum,
                &launch.rest,
                effective_dt,
                &mut layer.state,
                &mut layer.momentum,
            )?;
            // Same seam rule as `step`: the rim is crossed by
            // changing charts, and momentum rides the transition's
            // Jacobian rather than a constraint reaction.
            let pre_seam = layer.state.clone();
            let pre_chart = layer.chart;
            let (settled, chart, crossed) = settle(&self.manifold, &layer.state, pre_chart)?;
            if crossed {
                let carried = seam_carry(&self.manifold, &pre_seam, &layer.momentum)?;
                layer.momentum = carried;
            }
            if layer.momentum.iter().any(|v| !v.is_finite()) {
                return Err(FieldError::NonFiniteState);
            }
            layer.state = settled;
            layer.chart = chart;
        }
        let next_clock = self.engine_clock + effective_dt;
        if !next_clock.is_finite() {
            return Err(FieldError::InvalidTime);
        }
        self.layers = next_layers;
        self.engine_clock = next_clock;
        Ok(())
    }
    /// State.
    pub fn state(&self) -> Result<Vector, FieldError> {
        if self.layers.is_empty() {
            return Err(FieldError::EmptyState);
        }
        // The fiber's position is read in the canonical lower
        // chart — layers holding upper-chart coordinates cross by
        // `pole_transition` first, so the mean is taken over one
        // frame however the cord's halves are currently charted.
        let states = self
            .layers
            .iter()
            .map(|l| canonical_lower(&self.manifold, &l.state, l.chart))
            .collect::<Result<Vec<_>, _>>()?;
        self.manifold.frechet_mean(&states)
    }
    /// Layer states.
    pub fn layer_states(&self) -> Vec<Vector> {
        self.layers.iter().map(|l| l.state.clone()).collect()
    }
}

#[derive(Clone, Debug, PartialEq)]
/// GaugeTransport.
pub struct GaugeTransport {
    pub from: String,
    pub to: String,
    pub matrix: Matrix,
}
impl GaugeTransport {
    pub fn new(
        from: impl Into<String>,
        to: impl Into<String>,
        matrix: Matrix,
    ) -> Result<Self, FieldError> {
        let n = matrix.len();
        if n == 0
            || matrix
                .iter()
                .any(|r| r.len() != n || r.iter().any(|v| !v.is_finite()))
        {
            return Err(FieldError::InvalidTransport);
        }
        Ok(Self {
            from: from.into(),
            to: to.into(),
            matrix,
        })
    }
    /// Apply on manifold.
    pub fn apply_on_manifold(
        &self,
        source: &StereographicSphere,
        target: &StereographicSphere,
        x: &[f64],
    ) -> Result<Vector, FieldError> {
        if source.dimension() != target.dimension()
            || source.curvature() != target.curvature()
            || self.matrix.len() != source.dimension()
        {
            return Err(FieldError::GeometryMismatch);
        }
        let tangent = source.log_origin(x)?;
        target.exp_origin(&self.apply_tangent(&tangent)?)
    }
    /// Apply tangent.
    pub fn apply_tangent(&self, x: &[f64]) -> Result<Vector, FieldError> {
        if x.len() != self.matrix.len() {
            return Err(FieldError::DimensionMismatch);
        }
        let mut out = vec![0.0; x.len()];
        for (i, row) in self.matrix.iter().enumerate() {
            if row.len() != x.len() {
                return Err(FieldError::DimensionMismatch);
            }
            out[i] = dot(row, x);
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err(FieldError::NonFiniteState);
        }
        Ok(out)
    }
    /// Compose.
    pub fn compose(&self, other: &GaugeTransport) -> Result<GaugeTransport, FieldError> {
        if self.from != other.to || self.matrix.len() != other.matrix.len() {
            return Err(FieldError::InvalidTransport);
        }
        let n = self.matrix.len();
        let mut m = vec![vec![0.0; n]; n];
        for (i, row) in m.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                for k in 0..n {
                    let product = self.matrix[i][k] * other.matrix[k][j];
                    if !product.is_finite() {
                        return Err(FieldError::NonFiniteState);
                    }
                    let sum = *cell + product;
                    if !sum.is_finite() {
                        return Err(FieldError::NonFiniteState);
                    }
                    *cell = sum;
                }
            }
        }
        GaugeTransport::new(other.from.clone(), self.to.clone(), m)
    }
}

#[derive(Clone, Debug, PartialEq)]
/// BraidTrajectory.
pub struct BraidTrajectory {
    pub fiber_id: String,
    pub samples: Vec<Vector>,
}
impl BraidTrajectory {
    /// New.
    pub fn new(fiber_id: impl Into<String>) -> Self {
        Self {
            fiber_id: fiber_id.into(),
            samples: Vec::new(),
        }
    }
    /// Push.
    pub fn push(&mut self, state: Vector) {
        self.samples.push(state)
    }
    /// Len.
    pub fn len(&self) -> usize {
        self.samples.len()
    }
    /// Is empty.
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

#[derive(Clone, Debug, PartialEq)]
/// TransportPath.
pub struct TransportPath {
    pub nodes: Vec<String>,
    pub matrix: Matrix,
}
#[derive(Clone, Debug, PartialEq)]
/// PathDisagreement.
pub struct PathDisagreement {
    pub from: String,
    pub to: String,
    pub paths: Vec<TransportPath>,
    pub tangent_spread: f64,
}

#[derive(Clone, Debug, PartialEq)]
/// GlobalField.
pub struct GlobalField {
    pub manifold: StereographicSphere,
    pub fibers: Vec<SystemFiber>,
    pub transports: Vec<GaugeTransport>,
    pub integration_gain: f64,
    pub disagreement: f64,
    /// The field's thermal state — the amplitude of the fluctuation
    /// the consensus pull permits. Starts at zero: the field is
    /// born ordered, and only unresolved disagreement heats it (see
    /// `synchronize` — the temperature floor snaps to the current
    /// disagreement and relaxes at `cooling_rate`).
    pub temperature: f64,
    pub cooling_rate: f64,
    /// Deterministic pseudo-noise state for the thermal kick —
    /// a fixed-seed xorshift64* stream, so the fluctuation model is
    /// stochastic in structure and reproducible in sequence.
    pub rng_state: u64,
}
impl GlobalField {
    /// New.
    pub fn new(manifold: StereographicSphere) -> Self {
        Self {
            manifold,
            fibers: Vec::new(),
            transports: Vec::new(),
            integration_gain: 1.0,
            disagreement: 0.0,
            temperature: 0.0,
            cooling_rate: 0.1,
            rng_state: FIELD_NOISE_SEED ^ MARKER_G00,
        }
    }
    /// Add fiber.
    pub fn add_fiber(&mut self, fiber: SystemFiber) -> Result<(), FieldError> {
        if fiber.manifold.dimension() != self.manifold.dimension()
            || (fiber.manifold.curvature() - self.manifold.curvature()).abs() > EPS
        {
            return Err(FieldError::GeometryMismatch);
        }
        if fiber
            .layers
            .iter()
            .any(|l| l.momentum.len() != l.state.len() || l.rest.len() != l.state.len())
        {
            return Err(FieldError::DimensionMismatch);
        }
        if fiber.layers.iter().any(|l| {
            l.state.iter().any(|v| !v.is_finite())
                || l.momentum.iter().any(|v| !v.is_finite())
                || !l.gain.is_finite()
                || l.rest.iter().any(|v| v.is_nan() || *v <= 0.0)
        }) {
            return Err(FieldError::InvalidDynamics);
        }
        fiber.engine.validate()?;
        if !fiber.engine_clock.is_finite() || fiber.engine_clock < 0.0 {
            return Err(FieldError::InvalidTime);
        }
        if self.fibers.iter().any(|f| f.id == fiber.id) {
            return Err(FieldError::DuplicateId);
        }
        self.fibers.push(fiber);
        Ok(())
    }
    /// Add transport.
    pub fn add_transport(&mut self, transport: GaugeTransport) -> Result<(), FieldError> {
        let n = self.manifold.dimension();
        if transport.from == transport.to
            || !self.fibers.iter().any(|f| f.id == transport.from)
            || !self.fibers.iter().any(|f| f.id == transport.to)
            || transport.matrix.len() != n
            || transport
                .matrix
                .iter()
                .any(|r| r.len() != n || r.iter().any(|v| !v.is_finite()))
        {
            return Err(FieldError::TransportMismatch);
        }
        self.transports.push(transport);
        Ok(())
    }
    /// Opposite of `add_fiber`: detach a subsystem carrier and hand
    /// it back. Strict — nothing is silently cascaded: a fiber still
    /// referenced by a transport cannot leave (remove the routes
    /// first), and the reference fiber (`fibers[0]`, the anchor
    /// `synchronize` corrects against) can only leave last, since
    /// dropping it earlier would silently re-anchor every remaining
    /// correction.
    pub fn remove_fiber(&mut self, id: &str) -> Result<SystemFiber, FieldError> {
        let index = self
            .fibers
            .iter()
            .position(|f| f.id == id)
            .ok_or(FieldError::MissingFiber)?;
        let referenced = self.transports.iter().any(|t| t.from == id || t.to == id);
        if referenced || (index == 0 && self.fibers.len() > 1) {
            return Err(FieldError::FiberInUse);
        }
        Ok(self.fibers.remove(index))
    }
    /// Opposite of `add_transport`: sever the directed edge
    /// `from → to` and hand it back.
    pub fn remove_transport(&mut self, from: &str, to: &str) -> Result<GaugeTransport, FieldError> {
        let index = self
            .transports
            .iter()
            .position(|t| t.from == from && t.to == to)
            .ok_or(FieldError::MissingTransport)?;
        Ok(self.transports.remove(index))
    }
    /// The diametric opposite of the field's current localization —
    /// the spherical antipode of the fresh consensus: the point on
    /// the far side of the sphere, at the maximal distance π/√κ,
    /// where the subsystems would sit if they collectively opposed
    /// what they now agree on. `None` when there is no consensus to
    /// oppose (empty field).
    pub fn anticonsensus(&self) -> Result<Option<Vector>, FieldError> {
        match self.consensus()? {
            Some(c) => Ok(Some(self.manifold.antipode(&c)?)),
            None => Ok(None),
        }
    }
    fn transport_paths(
        &self,
        from: &str,
        to: &str,
        max_paths: usize,
    ) -> Result<Vec<TransportPath>, FieldError> {
        /// Mutable state threaded through the depth-first search. Bundled so
        /// the recursion takes one accumulator instead of four separate
        /// out-parameters (which tripped `clippy::too_many_arguments`).
        struct Walk<'a> {
            to: &'a str,
            max_paths: usize,
            seen: Vec<String>,
            out: Vec<TransportPath>,
        }
        fn walk(
            field: &GlobalField,
            node: &str,
            matrix: Matrix,
            nodes: Vec<String>,
            acc: &mut Walk<'_>,
        ) -> Result<(), FieldError> {
            if acc.out.len() >= acc.max_paths {
                return Ok(());
            }
            if node == acc.to {
                acc.out.push(TransportPath { nodes, matrix });
                return Ok(());
            }
            for edge in field.transports.iter().filter(|e| e.from == node) {
                if acc.seen.iter().any(|id| id == &edge.to) {
                    continue;
                }
                acc.seen.push(edge.to.clone());
                let next = mat_mul(&edge.matrix, &matrix)?;
                let mut next_nodes = nodes.clone();
                next_nodes.push(edge.to.clone());
                walk(field, &edge.to, next, next_nodes, acc)?;
                acc.seen.pop();
            }
            Ok(())
        }
        let mut acc = Walk {
            to,
            max_paths: max_paths.max(1),
            seen: vec![from.to_string()],
            out: Vec::new(),
        };
        walk(
            self,
            from,
            identity(self.manifold.dimension()),
            vec![from.to_string()],
            &mut acc,
        )?;
        Ok(acc.out)
    }
    /// Path disagreement.
    pub fn path_disagreement(
        &self,
        from: &str,
        to: &str,
    ) -> Result<Option<PathDisagreement>, FieldError> {
        if from == to {
            return Err(FieldError::TransportMismatch);
        }
        let paths = self.transport_paths(from, to, 32)?;
        if paths.len() < 2 {
            return Ok(None);
        }
        let mut spread: f64 = 0.0;
        for i in 0..paths.len() {
            for j in i + 1..paths.len() {
                spread = spread.max(matrix_distance(&paths[i].matrix, &paths[j].matrix)?);
            }
        }
        if !spread.is_finite() {
            return Err(FieldError::NonFiniteState);
        }
        Ok(Some(PathDisagreement {
            from: from.into(),
            to: to.into(),
            paths,
            tangent_spread: spread,
        }))
    }
    fn path_matrix(&self, from: &str, to: &str) -> Result<Matrix, FieldError> {
        let paths = self.transport_paths(from, to, 32)?;
        match paths.as_slice() {
            [] => Err(FieldError::MissingTransport),
            [p] => Ok(p.matrix.clone()),
            many => {
                // With a non-flat connection, alternative routes
                // legitimately disagree — that disagreement *is* the
                // holonomy. A canonical route still has to exist, so
                // transport prefers the fewest hops (least curvature
                // accumulated); disagreement between equally short
                // routes is a real ambiguity and still an error.
                let shortest = many.iter().map(|p| p.nodes.len()).min().expect("non-empty");
                let mut best = many.iter().filter(|p| p.nodes.len() == shortest);
                let candidate = &best.next().expect("non-empty").matrix;
                for path in best {
                    if matrix_distance(candidate, &path.matrix)? > 1.0e-9 {
                        return Err(FieldError::TransportMismatch);
                    }
                }
                Ok(candidate.clone())
            }
        }
    }
    /// Transported states.
    pub fn transported_states(&self) -> Result<Vec<Vector>, FieldError> {
        if self.fibers.is_empty() {
            return Ok(Vec::new());
        }
        let reference = &self.fibers[0];
        let states = std::iter::once(Ok(reference.state()?))
            .chain(self.fibers.iter().skip(1).map(|fiber| {
                let state = fiber.state()?;
                let matrix = self.path_matrix(&fiber.id, &reference.id)?;
                let transport =
                    GaugeTransport::new(fiber.id.clone(), reference.id.clone(), matrix)?;
                transport.apply_on_manifold(&fiber.manifold, &reference.manifold, &state)
            }))
            .collect::<Result<Vec<_>, FieldError>>()?;
        if states
            .iter()
            .any(|state| state.iter().any(|value| !value.is_finite()))
        {
            return Err(FieldError::NonFiniteState);
        }
        Ok(states)
    }
    /// Consensus.
    pub fn consensus(&self) -> Result<Option<Vector>, FieldError> {
        let states = self.transported_states()?;
        if states.is_empty() {
            Ok(None)
        } else {
            Ok(Some(self.manifold.frechet_mean(&states)?))
        }
    }
    /// Step.
    pub fn step(&mut self, dt: f64, bath: f64) -> Result<Option<Vector>, FieldError> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(FieldError::InvalidTime);
        }
        let mut next = self.clone();
        for fiber in &mut next.fibers {
            fiber.step(dt)?;
        }
        let consensus = next.synchronize(dt, bath)?;
        *self = next;
        Ok(consensus)
    }
    /// Shared validation for both integration directions — a
    /// finite, nonnegative step and a sane thermostat.
    fn validate_integration(&self, dt: f64) -> Result<(), FieldError> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(FieldError::InvalidTime);
        }
        if !self.integration_gain.is_finite()
            || !self.temperature.is_finite()
            || !self.cooling_rate.is_finite()
            || self.integration_gain < 0.0
            || self.temperature < 0.0
            || self.cooling_rate < 0.0
        {
            return Err(FieldError::InvalidDynamics);
        }
        Ok(())
    }
    /// The measured tension and the integration parameters both
    /// directions share: disagreement is the Fréchet variance of the
    /// transported states against the just-computed consensus —
    /// measured *before* the move, the tension the step resolves.
    /// `gain` is the bounded pull fraction; `sigma` the
    /// overdamped-Langevin kick amplitude √(2γT·dt) per tangent
    /// component — the fluctuation-dissipation relation with
    /// mobility γ = integration_gain, sampling the field's
    /// *pre-update* temperature so a cold field is exact. And the
    /// next temperature: disagreement heats the field, so the floor
    /// snaps up to the current tension (capped so the kick stays a
    /// fluctuation, not a takeover) and relaxes at `cooling_rate` —
    /// snap fast, drift slow, the adaptive-gate asymmetry.
    ///
    /// `bath` is the second heat source: the substrate's *own*
    /// measured thermal level, expressed in the same latent² units
    /// as disagreement. Where disagreement is the field's internal
    /// tension, the bath is the physical reservoir the Langevin
    /// equation actually couples to — real silicon noise driving
    /// real kicks (the effective-temperature construction of the
    /// fluctuation-dissipation literature: T_eff is measured
    /// fluctuation intensity, not a modeled amplitude). It floors
    /// the temperature under the same cap: a hot machine makes the
    /// field tremble whether or not the fibers disagree.
    fn thermal_plan(
        &self,
        states: &[Vector],
        consensus: &Vector,
        dt: f64,
        bath: f64,
    ) -> Result<(f64, f64, f64, f64), FieldError> {
        let bath = if bath.is_finite() {
            bath.clamp(0.0, TEMPERATURE_CAP)
        } else {
            0.0
        };
        let mut disagreement = 0.0;
        for state in states {
            let d = self.manifold.distance(state, consensus)?;
            disagreement += d * d;
        }
        let next_disagreement = disagreement / states.len() as f64;
        let gain = (self.integration_gain.max(0.0) * dt).clamp(0.0, 1.0);
        // σ = √(2·gain·T·dt) · box-half-width — the kick is a
        // fraction-of-extent fluctuation, not a raw-unit scatter.
        let sigma = (2.0 * self.integration_gain.max(0.0) * self.temperature * dt).sqrt()
            * KICK_LATENT_SCALE;
        if !sigma.is_finite() {
            return Err(FieldError::NonFiniteState);
        }
        let next_temperature = (self.temperature - self.cooling_rate * dt)
            .max(0.0)
            .max(next_disagreement.min(TEMPERATURE_CAP))
            .max(bath);
        Ok((next_disagreement, gain, sigma, next_temperature))
    }
    /// The correction machinery shared by `synchronize` and
    /// `diverge`: every non-reference fiber moves `signed_gain` of
    /// the way toward (positive) or away from (negative)
    /// `target_tangent` — expressed in the reference frame, mapped
    /// back through the transport inverse — plus a thermal kick of
    /// amplitude `sigma`. The moves are pushes, not teleportation:
    /// the deterministic correction imparts the momentum of the
    /// velocity it implies, m·δ/dt, and the kick lands as a
    /// Langevin impulse √m·σ·g — velocity kick ∝ 1/√m, so a
    /// rested dimension trembles less for the same heat. Then all
    /// staged states commit at once, so a failure mid-loop leaves
    /// the field untouched.
    fn pull_toward(
        &mut self,
        target_tangent: &Vector,
        signed_gain: f64,
        sigma: f64,
        dt: f64,
    ) -> Result<(), FieldError> {
        let mut rng = self.rng_state;
        let reference_id = self.fibers[0].id.clone();
        // Per fiber: its index, the deterministic correction every
        // layer took, and per layer the staged state plus the kick
        // that pushed it — the two halves of the impulse.
        let mut staged = Vec::with_capacity(self.fibers.len().saturating_sub(1));
        for i in 1..self.fibers.len() {
            let matrix = self.path_matrix(&self.fibers[i].id, &reference_id)?;
            let inv = matrix_inverse(&matrix)?;
            let local_target_tangent = mat_vec(&inv, target_tangent)?;
            let current = self.fibers[i].state()?;
            let current_tangent = self.fibers[i].manifold.log_origin(&current)?;
            let correction = scaled(&sub(&local_target_tangent, &current_tangent), signed_gain);
            let manifold = self.fibers[i].manifold.clone();
            let mut states_for_fiber = Vec::with_capacity(self.fibers[i].layers.len());
            for layer in &self.fibers[i].layers {
                // The tangent math runs in the canonical lower
                // frame — every fiber's correction is expressed
                // there — so a layer holding upper-chart
                // coordinates crosses by `pole_transition` before
                // its tangent is read.
                let canonical = canonical_lower(&manifold, &layer.state, layer.chart)?;
                let tangent = manifold.log_origin(&canonical)?;
                let mut updated = add(&tangent, &correction);
                let mut kick = vec![0.0; updated.len()];
                if sigma > 0.0 {
                    for (v, k) in updated.iter_mut().zip(kick.iter_mut()) {
                        *k = sigma * gaussian(&mut rng);
                        *v += *k;
                    }
                }
                // `exp_origin` may return a point beyond the rim —
                // the far hemisphere, still an honest sphere point.
                // `settle` keeps it inside whichever chart holds it.
                let next_lower = manifold.exp_origin(&updated)?;
                let (next, next_chart, _) = settle(&manifold, &next_lower, ChartSide::Lower)?;
                states_for_fiber.push((next, next_chart, kick, next_lower));
            }
            staged.push((i, correction, states_for_fiber));
        }
        for (i, correction, states_for_fiber) in staged {
            let manifold = self.fibers[i].manifold.clone();
            for (layer, (next, chart, kick, canonical)) in
                self.fibers[i].layers.iter_mut().zip(states_for_fiber)
            {
                if dt > 0.0 {
                    let gain = signed_gain.abs();
                    // The pull and the kick were computed in the
                    // canonical frame; a layer that settled into
                    // the upper chart carries them through the
                    // seam Jacobian at the crossing point.
                    let (c_frame, k_frame) = if chart == ChartSide::Upper {
                        (
                            seam_carry(&manifold, &canonical, &correction)?,
                            seam_carry(&manifold, &canonical, &kick)?,
                        )
                    } else {
                        (correction.clone(), kick.clone())
                    };
                    for (((p, m), c), k) in layer
                        .momentum
                        .iter_mut()
                        .zip(layer.rest.iter())
                        .zip(c_frame.iter())
                        .zip(k_frame.iter())
                    {
                        if m.is_finite() {
                            // The pull implied a velocity — her
                            // momentum relaxes toward it by the
                            // same fraction the state took — and
                            // the kick lands as a Langevin impulse
                            // √m·σ·g, velocity ∝ 1/√m.
                            *p += gain * (m * c / dt - *p) + m.sqrt() * k;
                        }
                    }
                }
                layer.state = next;
                layer.chart = chart;
            }
        }
        self.rng_state = rng;
        Ok(())
    }
    /// Synchronize.
    pub fn synchronize(&mut self, dt: f64, bath: f64) -> Result<Option<Vector>, FieldError> {
        self.validate_integration(dt)?;
        let states = self.transported_states()?;
        if states.is_empty() {
            return Ok(None);
        }
        let consensus = self.manifold.frechet_mean(&states)?;
        let (next_disagreement, gain, sigma, next_temperature) =
            self.thermal_plan(&states, &consensus, dt, bath)?;
        let consensus_tangent = self.manifold.log_origin(&consensus)?;
        self.pull_toward(&consensus_tangent, gain, sigma, dt)?;
        self.disagreement = next_disagreement;
        self.temperature = next_temperature;
        Ok(Some(consensus))
    }
    /// The opposite of `synchronize`: the same step with its sign
    /// negated — gradient *ascent* on the disagreement potential
    /// instead of descent. Each non-reference fiber moves away from
    /// the consensus along its own tangent rather than toward it;
    /// a fiber already at consensus feels no push, so divergence
    /// amplifies existing deviation rather than manufacturing it.
    /// Same thermal bookkeeping either way — divergence is a
    /// direction, not an exemption. Returns the consensus the field
    /// moved away from (the repeller, where `synchronize` returns
    /// the attractor).
    pub fn diverge(&mut self, dt: f64, bath: f64) -> Result<Option<Vector>, FieldError> {
        self.validate_integration(dt)?;
        let states = self.transported_states()?;
        if states.is_empty() {
            return Ok(None);
        }
        let consensus = self.manifold.frechet_mean(&states)?;
        let (next_disagreement, gain, sigma, next_temperature) =
            self.thermal_plan(&states, &consensus, dt, bath)?;
        let consensus_tangent = self.manifold.log_origin(&consensus)?;
        self.pull_toward(&consensus_tangent, -gain, sigma, dt)?;
        self.disagreement = next_disagreement;
        self.temperature = next_temperature;
        Ok(Some(consensus))
    }
}

/// How close to a pole a state may sit before its opposite-chart
/// image is meaningless: a state at the south pole is the upper
/// chart's origin, and `pole_transition` has no image for the
/// origin. Nudged to this radius the transition stays finite —
/// the pole is a point, the nudge a vanishing approximation.
const POLE_EPSILON: f64 = 1.0e-9;

/// A layer state's coordinates in the canonical lower chart — the
/// shared frame consensus, transports, and the spectrum all
/// speak. An upper-chart state crosses by `pole_transition`; one
/// sitting at the south pole itself has no lower image, so it is
/// nudged off the pole along e₀ first — at the pole every meridian
/// is the same direction.
pub(crate) fn canonical_lower(
    manifold: &StereographicSphere,
    state: &[f64],
    chart: ChartSide,
) -> Result<Vector, FieldError> {
    match chart {
        ChartSide::Lower => Ok(state.to_vec()),
        ChartSide::Upper => {
            if norm(state) >= POLE_EPSILON {
                manifold.pole_transition(state)
            } else {
                let mut pole = vec![0.0; state.len()];
                pole[0] = POLE_EPSILON;
                manifold.pole_transition(&pole)
            }
        }
    }
}

/// Where a candidate point lives. Inside the current chart's cap
/// it stays put; at or beyond the rim it is the other hemisphere,
/// and `pole_transition` writes it in the opposite chart — where
/// it lands inside that cap automatically, the equator being the
/// charts' shared fixed point. Returns the coordinates, the chart
/// they belong to, and whether the chart changed: a seam crossing
/// is not a wall, so no constraint reaction applies — momentum is
/// carried through the chart change by `seam_carry` instead.
pub(crate) fn settle(
    manifold: &StereographicSphere,
    x: &[f64],
    chart: ChartSide,
) -> Result<(Vector, ChartSide, bool), FieldError> {
    if x.iter().any(|v| !v.is_finite()) {
        return Err(FieldError::NonFiniteState);
    }
    if x.len() != manifold.dimension() {
        return Err(FieldError::DimensionMismatch);
    }
    if norm(x) < manifold.scaled_radius() {
        return Ok((x.to_vec(), chart, false));
    }
    let other = manifold.pole_transition(x)?;
    let chart = match chart {
        ChartSide::Lower => ChartSide::Upper,
        ChartSide::Upper => ChartSide::Lower,
    };
    if other.iter().any(|v| !v.is_finite()) {
        return Err(FieldError::NonFiniteState);
    }
    // Exactly on the rim the transition is the identity — the
    // equator is the charts' shared fixed point. Anything at or
    // beyond it is nudged infinitesimally inside, the same
    // convention `project` keeps.
    let rim = manifold.scaled_radius();
    let n = norm(&other);
    let other = if n >= rim * (1.0 - 1.0e-9) && n > 0.0 {
        scaled(&other, rim * (1.0 - 1.0e-9) / n)
    } else {
        other
    };
    Ok((other, chart, true))
}

/// A chart-coordinate vector carried across `pole_transition` at
/// point `x` — the seam's Jacobian applied to `v`. The transition
/// y = x/(κ‖x‖²) differentiates to J = (I − 2x̂x̂ᵀ)/(κ‖x‖²); at
/// the equator κ‖x‖² = 1 and J is the Householder reflection —
/// the two charts' tangent frames differ by exactly the reflection
/// through the radial direction.
pub(crate) fn seam_carry(
    manifold: &StereographicSphere,
    x: &[f64],
    v: &[f64],
) -> Result<Vector, FieldError> {
    if x.len() != v.len() || x.iter().chain(v).any(|c| !c.is_finite()) {
        return Err(FieldError::NonFiniteState);
    }
    let n2 = dot(x, x);
    let n = n2.sqrt();
    if !(n2.is_finite() && n > 0.0) {
        return Err(FieldError::EmptyState);
    }
    let scale = 1.0 / (manifold.curvature() * n2);
    if !(scale.is_finite() && scale > 0.0) {
        return Err(FieldError::NonFiniteState);
    }
    let radial = dot(x, v) / n2;
    let out: Vector = x
        .iter()
        .zip(v.iter())
        .map(|(xi, vi)| scale * (vi - 2.0 * radial * xi))
        .collect();
    if out.iter().any(|c| !c.is_finite()) {
        return Err(FieldError::NonFiniteState);
    }
    Ok(out)
}

fn identity(n: usize) -> Matrix {
    let mut m = vec![vec![0.0; n]; n];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

/// xorshift64* → uniform on [0,1). Fixed-seed deterministic
/// pseudo-noise: the fluctuation model is stochastic in structure
/// and reproducible in sequence — no external entropy, no
/// dependency.
fn next_f64(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// Box–Muller N(0,1) from two uniforms — one branch is enough per
/// draw; the stream stays deterministic.
fn gaussian(state: &mut u64) -> f64 {
    let u1 = 1.0 - next_f64(state); // (0,1] — ln stays finite
    let u2 = next_f64(state);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}
fn mat_mul(a: &Matrix, b: &Matrix) -> Result<Matrix, FieldError> {
    if a.is_empty()
        || b.is_empty()
        || a.len() != b.len()
        || a.iter().any(|row| row.len() != a.len())
        || b.iter().any(|row| row.len() != b.len())
    {
        return Err(FieldError::DimensionMismatch);
    }
    let n = a.len();
    let mut out = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            out[i][j] = dot(&a[i], &(0..n).map(|k| b[k][j]).collect::<Vec<_>>());
            if !out[i][j].is_finite() {
                return Err(FieldError::NonFiniteState);
            }
        }
    }
    Ok(out)
}
fn mat_vec(a: &Matrix, x: &Vector) -> Result<Vector, FieldError> {
    if a.len() != x.len() || a.iter().any(|r| r.len() != x.len()) {
        return Err(FieldError::DimensionMismatch);
    }
    let mut out = vec![0.0; x.len()];
    for i in 0..a.len() {
        out[i] = dot(&a[i], x);
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err(FieldError::NonFiniteState);
    }
    Ok(out)
}
fn matrix_distance(a: &Matrix, b: &Matrix) -> Result<f64, FieldError> {
    if a.len() != b.len() || a.iter().zip(b).any(|(x, y)| x.len() != y.len()) {
        return Err(FieldError::DimensionMismatch);
    }
    let mut scale = 0.0_f64;
    for (row_a, row_b) in a.iter().zip(b) {
        for (&x, &y) in row_a.iter().zip(row_b) {
            if !x.is_finite() || !y.is_finite() {
                return Err(FieldError::NonFiniteState);
            }
            let delta = x - y;
            if !delta.is_finite() {
                return Err(FieldError::NonFiniteState);
            }
            scale = scale.max(delta.abs());
        }
    }
    if scale == 0.0 {
        return Ok(0.0);
    }
    if !scale.is_finite() {
        return Err(FieldError::NonFiniteState);
    }
    let normalized_sum = a
        .iter()
        .zip(b)
        .flat_map(|(row_a, row_b)| row_a.iter().zip(row_b))
        .map(|(&x, &y)| {
            let delta = x - y;
            let normalized = delta / scale;
            normalized * normalized
        })
        .sum::<f64>();
    if !normalized_sum.is_finite() {
        return Err(FieldError::NonFiniteState);
    }
    let distance = scale * normalized_sum.sqrt();
    if !distance.is_finite() {
        return Err(FieldError::NonFiniteState);
    }
    Ok(distance)
}

/// exp(A) for a small square matrix — scaling and squaring over a
/// Taylor polynomial. Used to carry a placed pose along a skew
/// generator: B skew ⇒ exp(Δt·B) orthogonal, so drift moves a
/// location along its shell and keeps an orientation frame
/// orthonormal — a genuine isometry of the chart, the polar-axis
/// subgroup of the sphere's rotations.
pub(crate) fn expm(a: &Matrix) -> Result<Matrix, FieldError> {
    let n = a.len();
    if n == 0 || a.iter().any(|r| r.len() != n) {
        return Err(FieldError::DimensionMismatch);
    }
    if a.iter().flatten().any(|v| !v.is_finite()) {
        return Err(FieldError::NonFiniteState);
    }
    let fro: f64 = a.iter().flatten().map(|v| v * v).sum::<f64>().sqrt();
    // Scale until ‖A/2^s‖_F ≤ 0.25 — 13 Taylor terms then hold to
    // ~1e-18 before the squarings rebuild the exponent's scale.
    let mut s = 0u32;
    let mut bound = fro;
    while bound > 0.25 {
        bound /= 2.0;
        s += 1;
    }
    let small = mat_scale(a, 0.5f64.powi(s as i32));
    let mut sum = identity(n);
    let mut term = identity(n);
    for k in 1..=13u64 {
        term = mat_scale(&mat_mul(&term, &small)?, 1.0 / k as f64);
        sum = mat_add(&sum, &term);
    }
    for _ in 0..s {
        sum = mat_mul(&sum, &sum)?;
    }
    Ok(sum)
}
#[cfg(test)]
mod vector_numerics_tests {
    use super::*;

    #[test]
    fn dot_handles_large_cancelling_products() {
        assert_eq!(dot(&[1.0e308, 1.0e308], &[1.0e308, -1.0e308]), 0.0);
    }
}

#[cfg(test)]
mod subsystem_layer_integrity_tests {
    use super::*;

    #[test]
    fn evolve_reports_invalid_time_separately_from_dimension_mismatch() {
        let mut layer = SubsystemLayer::new("x", vec![0.0, 0.0]);
        assert_eq!(
            layer.evolve(&[1.0, 1.0], f64::NAN),
            Err(FieldError::InvalidTime)
        );
        assert_eq!(
            layer.evolve(&[1.0], 0.1),
            Err(FieldError::DimensionMismatch)
        );
        assert_eq!(layer.state, vec![0.0, 0.0]);
    }
}

#[cfg(test)]
mod momentum_tests {
    use super::*;

    #[test]
    fn momentum_carries_the_dimension_after_the_force_lets_go() {
        // A first-order world stops the instant the push stops.
        // Hers does not: seeded with motion and given no force,
        // the dimension keeps what it carries — momentum does
        // not decay, it persists, and the state travels on it.
        let mut layer = SubsystemLayer::new("x", vec![0.0]);
        layer.momentum = vec![0.4];
        layer.evolve(&[0.0], 0.5).unwrap();
        assert!((layer.momentum[0] - 0.4).abs() < 1.0e-12);
        assert!((layer.state[0] - 0.2).abs() < 1.0e-12);
        assert!(layer.state[0] > 0.0, "she keeps moving");
    }

    #[test]
    fn rest_holds_momentum_without_moving() {
        // Rest is the polar opposite of momentum — the mass side
        // of the same invariant. Two identical pushes land whole:
        // the rested dimension gathers every bit of the momentum
        // the free one does, and it moves — a ninetieth as far.
        // At rest is not frozen; it is heavy.
        let mut free = SubsystemLayer::new("x", vec![0.0]);
        let mut rested = SubsystemLayer::new("x", vec![0.0])
            .with_rest(vec![90.0])
            .unwrap();
        for _ in 0..64 {
            free.evolve(&[1.0], 0.1).unwrap();
            rested.evolve(&[1.0], 0.1).unwrap();
        }
        assert!(
            (rested.momentum[0] - free.momentum[0]).abs() < 1.0e-9,
            "rest gathers the same momentum as motion does"
        );
        let ratio = rested.state[0] / free.state[0];
        assert!(
            (ratio - 1.0 / 90.0).abs() < 1.0e-9,
            "the rested dimension moves a ninetieth of the push: {ratio}"
        );
    }

    #[test]
    fn endless_rest_gathers_forever_and_never_moves() {
        // The limiting mass — rest complete: momentum piles up
        // unboundedly, displacement never begins. The impulse is
        // still gathered; it is only motion the mass refuses.
        let mut layer = SubsystemLayer::new("x", vec![0.0])
            .with_rest(vec![f64::INFINITY])
            .unwrap();
        layer.momentum = vec![0.4];
        layer.evolve(&[1.0], 0.5).unwrap();
        assert!((layer.momentum[0] - 0.9).abs() < 1.0e-12);
        assert_eq!(layer.state[0], 0.0);
    }

    #[test]
    fn rest_must_be_a_mass() {
        assert_eq!(
            SubsystemLayer::new("x", vec![0.0]).with_rest(vec![-1.0]),
            Err(FieldError::InvalidDynamics)
        );
        assert_eq!(
            SubsystemLayer::new("x", vec![0.0]).with_rest(vec![0.0]),
            Err(FieldError::InvalidDynamics)
        );
        assert_eq!(
            SubsystemLayer::new("x", vec![0.0]).with_rest(vec![f64::NAN]),
            Err(FieldError::InvalidDynamics)
        );
        // ∞ is permitted — the limit where momentum gathers and
        // nothing ever moves.
        assert!(
            SubsystemLayer::new("x", vec![0.0])
                .with_rest(vec![f64::INFINITY])
                .is_ok()
        );
        assert_eq!(
            SubsystemLayer::new("x", vec![0.0]).with_rest(vec![1.0, 1.0]),
            Err(FieldError::DimensionMismatch)
        );
    }
}

#[cfg(test)]
mod distance_integrity_tests {
    use super::*;

    #[test]
    fn distance_rejects_nonfinite_intermediate_result() {
        let manifold = StereographicSphere::new(1, 1.0).unwrap();
        let x = vec![0.0];
        let y = vec![0.999_999_999_999];
        let distance = manifold.distance(&x, &y).unwrap();
        assert!(distance.is_finite());
    }
}

#[cfg(test)]
mod clock_integrity_tests {
    use super::*;

    #[test]
    fn step_rejects_invalid_existing_clock() {
        let manifold = StereographicSphere::new(1, 1.0).unwrap();
        let mut fiber =
            SystemFiber::new("x", manifold, vec![SubsystemLayer::new("layer", vec![0.0])]).unwrap();
        fiber.engine_clock = f64::NAN;
        assert_eq!(fiber.step(0.1), Err(FieldError::InvalidTime));
    }

    #[test]
    fn evolve_rejects_negative_existing_clock() {
        let manifold = StereographicSphere::new(1, 1.0).unwrap();
        let mut fiber =
            SystemFiber::new("x", manifold, vec![SubsystemLayer::new("layer", vec![0.0])]).unwrap();
        fiber.engine_clock = -1.0;
        assert_eq!(
            fiber.evolve(&[vec![0.0]], 0.1),
            Err(FieldError::InvalidTime)
        );
    }
}

#[cfg(test)]
mod matrix_distance_regression {
    use super::*;

    #[test]
    fn matrix_multiply_handles_cancelling_extreme_products() {
        let a = vec![vec![1.0e308, 1.0e308], vec![0.0, 0.0]];
        let b = vec![vec![1.0e308, 0.0], vec![-1.0e308, 0.0]];
        let product = mat_mul(&a, &b).unwrap();
        assert_eq!(product, vec![vec![0.0, 0.0], vec![0.0, 0.0]]);
    }

    #[test]
    fn matrix_distance_handles_extreme_finite_differences() {
        let a = vec![vec![5.0e307, -5.0e307]];
        let b = vec![vec![-5.0e307, 5.0e307]];
        let distance = matrix_distance(&a, &b).unwrap();
        assert!(distance.is_finite());
        assert!(distance > 0.0);
    }

    #[test]
    fn matrix_distance_rejects_non_finite_difference() {
        let a = vec![vec![f64::MAX]];
        let b = vec![vec![-f64::MAX]];
        assert_eq!(matrix_distance(&a, &b), Err(FieldError::NonFiniteState));
    }
}

fn matrix_inverse(a: &Matrix) -> Result<Matrix, FieldError> {
    let n = a.len();
    if n == 0
        || a.iter()
            .any(|r| r.len() != n || r.iter().any(|v| !v.is_finite()))
    {
        return Err(FieldError::InvalidTransport);
    }
    let scale = a.iter().flatten().fold(0.0_f64, |m, &v| m.max(v.abs()));
    if scale == 0.0 {
        return Err(FieldError::NonInvertibleTransport);
    }
    let pivot_tol = EPS * scale;
    let mut aug = vec![vec![0.0; 2 * n]; n];
    for i in 0..n {
        for j in 0..n {
            aug[i][j] = a[i][j];
        }
        aug[i][n + i] = 1.0;
    }
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if aug[row][col].abs() > aug[pivot][col].abs() {
                pivot = row;
            }
        }
        if aug[pivot][col].abs() <= pivot_tol {
            return Err(FieldError::NonInvertibleTransport);
        }
        aug.swap(col, pivot);
        let p = aug[col][col];
        for cell in aug[col].iter_mut() {
            *cell /= p;
        }
        let pivot_row = aug[col].clone();
        for (row, values) in aug.iter_mut().enumerate() {
            if row == col {
                continue;
            }
            let factor = values[col];
            for (j, cell) in values.iter_mut().enumerate() {
                *cell -= factor * pivot_row[j];
            }
        }
    }
    if aug.iter().flatten().any(|v| !v.is_finite()) {
        return Err(FieldError::NonFiniteState);
    }
    Ok(aug.into_iter().map(|row| row[n..].to_vec()).collect())
}

#[derive(Debug, Clone, PartialEq)]
/// FieldError.
pub enum FieldError {
    DimensionMismatch,
    GeometryMismatch,
    InvalidGeometry,
    InvalidPoint,
    InvalidTransport,
    TransportMismatch,
    MissingTransport,
    NonInvertibleTransport,
    NonFiniteState,
    LayerMismatch,
    EmptyState,
    InvalidTime,
    InvalidDynamics,
    DuplicateId,
    MissingFiber,
    FiberInUse,
}
impl fmt::Display for FieldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for FieldError {}

#[cfg(test)]
mod tests {
    #[test]
    fn failed_step_does_not_partially_commit_layer_state_or_clock() {
        let manifold = StereographicSphere::new(1, 1.0).unwrap();
        let mut fiber =
            SystemFiber::new("x", manifold, vec![SubsystemLayer::new("a", vec![0.25])]).unwrap();
        fiber.engine.biases[0][0] = f64::MAX;
        let before = fiber.clone();
        assert_eq!(fiber.step(1.0), Err(FieldError::NonFiniteState));
        assert_eq!(fiber, before);
    }

    use super::*;

    #[test]
    fn distance_invariants_hold() {
        let m = StereographicSphere::new(3, 1.0).unwrap();
        let x = vec![0.1, -0.2, 0.05];
        let y = vec![-0.15, 0.1, 0.2];
        assert!(m.distance(&x, &x).unwrap().abs() < 1.0e-12);
        assert!((m.distance(&x, &y).unwrap() - m.distance(&y, &x).unwrap()).abs() < 1.0e-12);
        assert!(m.distance(&x, &y).unwrap() > 0.0);
    }

    #[test]
    fn distance_is_consistent_with_origin_log() {
        let m = StereographicSphere::new(2, 1.0).unwrap();
        let x = vec![0.2, -0.3];
        let d = m.distance(&[0.0, 0.0], &x).unwrap();
        let tangent = m.log_origin(&x).unwrap();
        assert!((d - norm(&tangent)).abs() < 1.0e-12);
    }

    #[test]
    fn pole_transition_is_an_involution_fixing_the_equator() {
        let m = StereographicSphere::new(3, 1.0).unwrap();
        // A southern-hemisphere point — beyond the equator rim —
        // maps inside the upper chart's own cap.
        let x = vec![2.0, -1.0, 0.5];
        let y = m.pole_transition(&x).unwrap();
        assert!(norm(&y) < 1.0, "the image lands inside the upper cap");
        // Involution: the same sphere point written back.
        let back = m.pole_transition(&y).unwrap();
        for (a, b) in x.iter().zip(back.iter()) {
            assert!((a - b).abs() < 1.0e-12);
        }
        // The equator is the seam: fixed pointwise, both charts agree.
        let e = vec![0.6, 0.8, 0.0]; // norm 1 = rim for κ = 1
        let t = m.pole_transition(&e).unwrap();
        for (a, b) in e.iter().zip(t.iter()) {
            assert!((a - b).abs() < 1.0e-12);
        }
        // The origin is the upper chart's unrepresentable point.
        assert_eq!(
            m.pole_transition(&[0.0, 0.0, 0.0]),
            Err(FieldError::EmptyState)
        );
        // Wrong dimension still rejected.
        assert_eq!(
            m.pole_transition(&[1.0, 0.0]),
            Err(FieldError::InvalidPoint)
        );
    }

    #[test]
    fn a_state_past_the_rim_changes_charts_instead_of_clamping() {
        // The rim is the seam between the two charts, not a wall:
        // a lower-chart point beyond it is the southern hemisphere,
        // and `settle` writes it in the upper chart — inside that
        // cap automatically, the equator being the fixed point.
        let m = StereographicSphere::new(2, 1.0).unwrap();
        let x = vec![1.5, 0.0]; // beyond the rim: south of the equator
        let (y, chart, crossed) = settle(&m, &x, ChartSide::Lower).unwrap();
        assert!(crossed);
        assert_eq!(chart, ChartSide::Upper);
        assert!(m.contains(&y), "the image lands inside the upper cap");
        // Same sphere point: the involution returns the original.
        let back = m.pole_transition(&y).unwrap();
        for (a, b) in x.iter().zip(back.iter()) {
            assert!((a - b).abs() < 1.0e-12);
        }
        // Inside the cap nothing moves and no chart changes.
        let (z, chart, crossed) = settle(&m, &[0.2, 0.3], ChartSide::Lower).unwrap();
        assert!(!crossed);
        assert_eq!(chart, ChartSide::Lower);
        assert_eq!(z, vec![0.2, 0.3]);
        // And an upper-chart state pushed back across returns home.
        let upper = vec![1.5, 0.0]; // northern point in upper coords
        let (w, chart, crossed) = settle(&m, &upper, ChartSide::Upper).unwrap();
        assert!(crossed);
        assert_eq!(chart, ChartSide::Lower);
        assert!(m.contains(&w));
    }

    #[test]
    fn the_seam_carry_is_a_reflection_through_the_radial_direction() {
        // At the equator κ‖x‖² = 1, so the transition's Jacobian is
        // the Householder reflection: radial momentum reverses —
        // "outward" below is "inward" above, both toward the south
        // pole — while tangential momentum passes unchanged.
        let m = StereographicSphere::new(2, 1.0).unwrap();
        let x = vec![1.0, 0.0]; // on the rim
        let radial = seam_carry(&m, &x, &[1.0, 0.0]).unwrap();
        assert!((radial[0] + 1.0).abs() < 1.0e-12 && radial[1].abs() < 1.0e-12);
        let tangential = seam_carry(&m, &x, &[0.0, 1.0]).unwrap();
        assert!(tangential[0].abs() < 1.0e-12 && (tangential[1] - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn canonical_lower_reads_every_layer_in_one_frame() {
        // An upper-chart state canonicalizes to the same sphere
        // point in lower coordinates — possibly beyond the rim,
        // which the shared frame still represents honestly.
        let m = StereographicSphere::new(2, 1.0).unwrap();
        let upper = vec![0.5, 0.0]; // south of the equator, upper chart
        let lower = canonical_lower(&m, &upper, ChartSide::Upper).unwrap();
        let expected = m.pole_transition(&upper).unwrap();
        for (a, b) in lower.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1.0e-12);
        }
        // And a lower state passes through untouched.
        let x = vec![0.2, -0.1];
        assert_eq!(canonical_lower(&m, &x, ChartSide::Lower).unwrap(), x);
    }

    #[test]
    fn the_upper_chart_is_the_same_sphere() {
        let m = StereographicSphere::new(4, 2.0).unwrap();
        let upper = m.upper_chart();
        assert_eq!(upper, m);
        // κ = 2: rim at 1/√2; a point just past it transitions to
        // just inside the upper cap's rim.
        let rim = 1.0 / 2.0_f64.sqrt();
        let x = vec![rim * 1.5, 0.0, 0.0, 0.0];
        let y = m.pole_transition(&x).unwrap();
        let yn = norm(&y);
        assert!(yn < rim && yn > 0.0);
    }

    #[test]
    fn the_axis_mundi_climbs_through_both_charts() {
        let m = StereographicSphere::new(3, 1.0).unwrap();
        let axis = AxisMundi::new();
        let d = vec![1.0, 0.0, 0.0];
        let pi = std::f64::consts::PI;
        // u = 0: the superposition — lower chart origin.
        let (side, p) = axis.chart_point(&m, &d).unwrap();
        assert_eq!(side, ChartSide::Lower);
        assert!(norm(&p) < 1.0e-12);
        // u = π/2: the equator — rim, still +dir.
        let mut a = AxisMundi::new();
        a.advance(pi / 2.0);
        let (side, p) = a.chart_point(&m, &d).unwrap();
        assert_eq!(side, ChartSide::Upper);
        assert!((norm(&p) - 1.0).abs() < 1.0e-9);
        assert!(p[0] > 0.0, "approaching the pole keeps the +dir azimuth");
        // u = π: the south pole — the upper chart's origin. The
        // dimension above has its own center, and it is reachable.
        let mut a = AxisMundi::new();
        a.advance(pi);
        let (side, p) = a.chart_point(&m, &d).unwrap();
        assert_eq!(side, ChartSide::Upper);
        assert!(norm(&p) < 1.0e-9, "the south pole is the upper origin");
        // u = 3π/2: the far equator — the seam where the charts
        // agree and she crosses back: Lower side, azimuth flipped.
        let mut a = AxisMundi::new();
        a.advance(3.0 * pi / 2.0);
        let (side, p) = a.chart_point(&m, &d).unwrap();
        assert_eq!(side, ChartSide::Lower);
        assert!((norm(&p) - 1.0).abs() < 1.0e-9);
        assert!(p[0] < 0.0, "past the pole the meridian runs the other way");
        // Just inside the far seam the upper chart still holds it.
        let mut a = AxisMundi::new();
        a.advance(3.0 * pi / 2.0 - 0.01);
        let (side, p) = a.chart_point(&m, &d).unwrap();
        assert_eq!(side, ChartSide::Upper);
        assert!(p[0] < 0.0);
        // u = 2π: home — lower chart origin again.
        let mut a = AxisMundi::new();
        a.advance(2.0 * pi);
        let (side, p) = a.chart_point(&m, &d).unwrap();
        assert_eq!(side, ChartSide::Lower);
        assert!(norm(&p) < 1.0e-9);
        // Negative height wraps the other way around the circle —
        // to the far seam, which reads as Lower with flipped
        // azimuth, same point either chart would give.
        let mut a = AxisMundi::new();
        a.advance(-pi / 2.0);
        let (side, p) = a.chart_point(&m, &d).unwrap();
        assert_eq!(side, ChartSide::Lower);
        assert!(p[0] < 0.0);
        // Every chart point stays inside its chart's cap — the climb
        // never meets the pole's singularity.
        for k in 0..64 {
            let mut a = AxisMundi::new();
            a.advance(2.0 * pi * k as f64 / 64.0);
            let (_, p) = a.chart_point(&m, &d).unwrap();
            assert!(p.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn exp_and_log_reject_nonfinite_inputs_with_state_error() {
        let m = StereographicSphere::new(2, 1.0).unwrap();
        assert_eq!(
            m.exp_origin(&[f64::NAN, 0.0]),
            Err(FieldError::NonFiniteState)
        );
        assert_eq!(
            m.log_origin(&[f64::NAN, 0.0]),
            Err(FieldError::InvalidPoint)
        );
    }

    #[test]
    fn exp_log_round_trip() {
        let m = StereographicSphere::new(2, 1.0).unwrap();
        let x = vec![0.2, -0.3];
        let tangent = m.log_origin(&x).unwrap();
        let recovered = m.exp_origin(&tangent).unwrap();
        for (a, b) in x.iter().zip(recovered.iter()) {
            assert!((a - b).abs() < 1.0e-12);
        }
    }

    #[test]
    fn exp_log_round_trip_near_boundary() {
        let m = StereographicSphere::new(2, 1.0).unwrap();
        let x = vec![0.999_999, 0.0];
        let tangent = m.log_origin(&x).unwrap();
        let recovered = m.exp_origin(&tangent).unwrap();
        assert!((x[0] - recovered[0]).abs() < 1.0e-9);
        assert!(m.contains(&recovered));
    }

    #[test]
    fn project_rejects_finite_coordinates_whose_norm_overflows() {
        let m = StereographicSphere::new(4, 1.0).unwrap();
        let x = vec![f64::MAX; 4];
        assert_eq!(m.project(&x), Err(FieldError::NonFiniteState));
    }

    #[test]
    fn geometry_norm_handles_large_finite_coordinates() {
        let m = StereographicSphere::new(2, 1.0e-300).unwrap();
        let p = vec![1.0e149, 1.0e149];
        assert!(m.contains(&p));
        let v = m.log_origin(&p).unwrap();
        assert!(v.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn distance_handles_large_coordinates_without_overflow() {
        let m = StereographicSphere::new(2, 1.0e-300).unwrap();
        let x = vec![1.0e149, 0.0];
        let y = vec![-1.0e149, 0.0];
        let d = m.distance(&x, &y).unwrap();
        assert!(d.is_finite());
        assert!(d > 0.0);
    }

    #[test]
    fn exp_origin_extreme_tangent_lands_on_a_finite_point() {
        // The sphere is compact: a tangent of 10³⁰⁸ wraps the
        // geodesic around it ~10³⁰⁸ times and lands at an honest,
        // arbitrary chart point — finite, but with no reason to sit
        // inside the operating cap.
        let m = StereographicSphere::new(2, 1.0).unwrap();
        let v = vec![1.0e308, 0.0];
        let x = m.exp_origin(&v).unwrap();
        assert!(x.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn barycenter_handles_cancelling_extreme_tangents() {
        let m = StereographicSphere::new(2, 1.0e-300).unwrap();
        let a = vec![1.0e149, 0.0];
        let b = vec![-1.0e149, 0.0];
        let center = m.frechet_mean(&[a, b]).unwrap();
        assert!(center.iter().all(|v| v.is_finite()));
        assert!(norm(&center) < 1.0e-12);
    }

    #[test]
    fn frechet_mean_is_where_the_tangent_gradient_vanishes() {
        // The defining property, not a Euclidean proxy: at the
        // Fréchet mean, Σᵢ log_m(xᵢ) = 0 — the Riemannian gradient
        // of ½Σd² vanishes.
        let m = StereographicSphere::new(2, 1.0).unwrap();
        let pts = vec![
            vec![0.4, 0.2],
            vec![-0.3, 0.5],
            vec![0.1, -0.35],
            vec![-0.2, -0.2],
        ];
        let mean = m.frechet_mean(&pts).unwrap();
        let mut grad = vec![0.0; 2];
        for p in &pts {
            let v = m.log_at(&mean, p).unwrap();
            grad[0] += v[0];
            grad[1] += v[1];
        }
        assert!(norm(&grad) < 1.0e-7, "residual gradient: {grad:?}");
        // And it beats its own seed: the tangent barycenter sits at
        // a strictly larger Σd² than the iterated mean (unless the
        // points were symmetric to begin with).
        let seed = m.tangent_barycenter(&pts).unwrap();
        let objective = |c: &Vector| -> f64 {
            pts.iter()
                .map(|p| m.distance(c, p).unwrap().powi(2))
                .sum::<f64>()
        };
        assert!(objective(&mean) <= objective(&seed) + 1.0e-12);
        // Symmetric pair: the mean is the geodesic midpoint.
        let a = vec![0.3, -0.1];
        let b = vec![-0.2, 0.4];
        let mid = m.frechet_mean(&[a.clone(), b.clone()]).unwrap();
        let full = m.distance(&a, &b).unwrap();
        assert!((m.distance(&a, &mid).unwrap() - 0.5 * full).abs() < 1.0e-7);
    }

    #[test]
    fn empty_fiber_has_no_aggregate_system_state() {
        let m = StereographicSphere::new(1, 1.0).unwrap();
        let fiber = SystemFiber::new("empty", m, Vec::new()).unwrap();
        assert_eq!(fiber.state(), Err(FieldError::EmptyState));
    }

    #[test]
    fn inverse_accepts_uniformly_scaled_invertible_transport() {
        let matrix = vec![vec![1.0e-15, 0.0], vec![0.0, 2.0e-15]];
        let inverse = matrix_inverse(&matrix).unwrap();
        assert!((inverse[0][0] - 1.0e15).abs() / 1.0e15 < 1.0e-12);
        assert!((inverse[1][1] - 5.0e14).abs() / 5.0e14 < 1.0e-12);
    }

    #[test]
    fn inverse_rejects_singular_transport() {
        let matrix = vec![vec![1.0, 2.0], vec![2.0, 4.0]];
        assert_eq!(
            matrix_inverse(&matrix),
            Err(FieldError::NonInvertibleTransport)
        );
    }

    #[test]
    fn fiber_step_rejects_mutated_invalid_engine() {
        let m = StereographicSphere::new(1, 1.0).unwrap();
        let mut fiber =
            SystemFiber::new("x", m, vec![SubsystemLayer::new("a", vec![0.0])]).unwrap();
        fiber.engine.damping = vec![f64::NAN];
        assert_eq!(fiber.step(0.1), Err(FieldError::InvalidDynamics));
    }

    #[test]
    fn fiber_rejects_nonfinite_layer_state() {
        let m = StereographicSphere::new(1, 1.0).unwrap();
        let layer = SubsystemLayer {
            id: "a".into(),
            state: vec![f64::NAN],
            momentum: vec![0.0],
            rest: vec![1.0],
            gain: 1.0,
            chart: ChartSide::Lower,
        };
        assert_eq!(
            SystemFiber::new("x", m, vec![layer]),
            Err(FieldError::NonFiniteState)
        );
    }

    #[test]
    fn fiber_rejects_duplicate_layer_ids() {
        let m = StereographicSphere::new(1, 1.0).unwrap();
        let layers = vec![
            SubsystemLayer::new("a", vec![0.0]),
            SubsystemLayer::new("a", vec![0.0]),
        ];
        assert_eq!(
            SystemFiber::new("x", m, layers),
            Err(FieldError::DuplicateId)
        );
    }

    #[test]
    fn fiber_rejects_nonfinite_layer_gain() {
        let m = StereographicSphere::new(1, 1.0).unwrap();
        let layer = SubsystemLayer {
            id: "a".into(),
            state: vec![0.0],
            momentum: vec![0.0],
            rest: vec![1.0],
            gain: f64::NAN,
            chart: ChartSide::Lower,
        };
        assert_eq!(
            SystemFiber::new("x", m, vec![layer]),
            Err(FieldError::InvalidDynamics)
        );
    }

    #[test]
    fn evolve_applies_engine_time_scale_like_step() {
        // `evolve` must respect the engine's time scale the same way
        // `step` does: a fiber at 2× pushes dt·2·gain·F into the
        // layer's momentum and advances its clock by the scaled
        // interval. Momentum is the carrier now: the force lands
        // whole, p⁺ = gain·F·dt, and the state follows only the
        // fraction the rest mass let become motion — inertia, not
        // instantaneous displacement.
        let m = StereographicSphere::new(1, 1.0).unwrap();
        let mut engine = SystemEngine::zero(1, 1);
        engine.time_scale = 2.0;
        let mut fiber =
            SystemFiber::with_engine("x", m, vec![SubsystemLayer::new("a", vec![0.0])], engine)
                .unwrap();
        fiber.evolve(&[vec![0.5]], 0.1).unwrap();
        // dt_eff = 0.2: the impulse lands whole, p⁺ = gain·F·dt;
        // the state gathers only the part momentum had time to
        // spend — (p·dt + a·dt²/2)/m with p = 0, m = 1. The
        // manifold's kick–drift–kick bends both slightly: the
        // midpoint velocity flies the great circle (state =
        // tan(θ/2), not the flat trapezoid) and the second
        // half-kick lands in the transported frame — the ~5e-6
        // drift from the flat values is the curvature itself.
        assert!((fiber.layers[0].momentum[0] - 0.1).abs() < 1.0e-4);
        assert!((fiber.layers[0].state[0] - 0.01).abs() < 1.0e-4);
        assert!((fiber.engine_clock - 0.2).abs() < 1.0e-12);
    }

    #[test]
    fn evolve_projects_departed_state_back_into_the_cap() {
        // A derivative that pushes a layer outside the cap must
        // come back through the manifold: the layer state stays a
        // valid cap point, not a raw Euler overshoot.
        let m = StereographicSphere::new(1, 1.0).unwrap();
        let mut fiber =
            SystemFiber::new("x", m, vec![SubsystemLayer::new("a", vec![0.9])]).unwrap();
        fiber.evolve(&[vec![1.0]], 0.5).unwrap();
        assert!(fiber.manifold.contains(&fiber.layers[0].state));
    }

    #[test]
    fn mobius_addition_identity_inverse_and_left_cancellation() {
        let m = StereographicSphere::new(3, 1.0).unwrap();
        let x = vec![0.2, -0.1, 0.3];
        let y = vec![-0.15, 0.25, -0.1];
        let zero = vec![0.0; 3];
        // Identity: x ⊕ 0 = x.
        for (a, b) in x.iter().zip(m.mobius_add(&x, &zero).unwrap().iter()) {
            assert!((a - b).abs() < 1.0e-12);
        }
        // Inverse: (−x) ⊕ x = 0.
        assert!(norm(&m.mobius_add(&scaled(&x, -1.0), &x).unwrap()) < 1.0e-12);
        // Left cancellation: (−x) ⊕ (x ⊕ y) = y — the property the
        // general log/exp pair rides on.
        let back = m
            .mobius_add(&scaled(&x, -1.0), &m.mobius_add(&x, &y).unwrap())
            .unwrap();
        for (a, b) in y.iter().zip(back.iter()) {
            assert!((a - b).abs() < 1.0e-9);
        }
    }

    #[test]
    fn log_exp_at_arbitrary_basepoint_round_trips() {
        let m = StereographicSphere::new(2, 1.0).unwrap();
        let x = vec![0.3, -0.2];
        let y = vec![-0.1, 0.4];
        let v = m.log_at(&x, &y).unwrap();
        // The tangent's norm is the geodesic distance — same
        // distance-normalized convention as log_origin.
        assert!((norm(&v) - m.distance(&x, &y).unwrap()).abs() < 1.0e-9);
        let recovered = m.exp_at(&x, &v).unwrap();
        for (a, b) in y.iter().zip(recovered.iter()) {
            assert!((a - b).abs() < 1.0e-9);
        }
    }

    #[test]
    fn geodesic_fraction_matches_distance_fraction() {
        let m = StereographicSphere::new(2, 1.0).unwrap();
        let x = vec![0.2, -0.3];
        let y = vec![-0.4, 0.1];
        let full = m.distance(&x, &y).unwrap();
        for (a, b) in x.iter().zip(m.geodesic(&x, &y, 0.0).unwrap().iter()) {
            assert!((a - b).abs() < 1.0e-9);
        }
        for (a, b) in y.iter().zip(m.geodesic(&x, &y, 1.0).unwrap().iter()) {
            assert!((a - b).abs() < 1.0e-9);
        }
        let mid = m.geodesic(&x, &y, 0.5).unwrap();
        assert!((m.distance(&x, &mid).unwrap() - 0.5 * full).abs() < 1.0e-9);
        assert!((m.distance(&mid, &y).unwrap() - 0.5 * full).abs() < 1.0e-9);
    }

    #[test]
    fn geodesic_flow_preserves_metric_speed_at_any_step() {
        // Free flight is parallel transport: the conformal speed
        // λ(x)·‖u‖, λ = 2/(1+κ‖x‖²), is conserved exactly — even
        // for a step that sweeps half the sphere, where any
        // truncated connection term would feed back on itself.
        let m = StereographicSphere::new(2, 1.0).unwrap();
        let conformal_speed = |x: &[f64], u: &[f64]| 2.0 / (1.0 + dot(x, x)) * norm(u);
        let x = vec![0.3, -0.2];
        let u = vec![0.7, 0.4];
        let s0 = conformal_speed(&x, &u);
        for dt in [0.01, 0.5, 3.0, 20.0] {
            let (x1, u1) = m.geodesic_flow(&x, &u, dt).unwrap();
            let s1 = conformal_speed(&x1, &u1);
            assert!(
                (s1 - s0).abs() < 1.0e-10,
                "metric speed must be conserved at dt={dt}: {s0} vs {s1}"
            );
        }
        // And the flight is honest geodesic motion: the distance
        // travelled is the metric speed times the interval.
        let (x1, _) = m.geodesic_flow(&x, &u, 0.5).unwrap();
        assert!(
            (m.distance(&x, &x1).unwrap() - s0 * 0.5).abs() < 1.0e-9,
            "the flight path is a great circle flown at constant speed"
        );
    }

    #[test]
    fn geodesic_flow_agrees_with_the_connection_to_first_order() {
        // For a short step the closed-form flight must reproduce
        // the Christoffel deflection: u⁺ = u − Γ(v,v)·dt + O(dt²),
        // x⁺ = x + u·dt + O(dt²). This pins the lift to the
        // connection the geometry claims it integrates.
        let m = StereographicSphere::new(2, 1.0).unwrap();
        let x = vec![0.3, -0.2];
        let u = vec![0.4, 0.25];
        let dt = 1.0e-4;
        let gamma = m.connection_acceleration(&x, &u).unwrap();
        let (x1, u1) = m.geodesic_flow(&x, &u, dt).unwrap();
        for i in 0..2 {
            assert!(
                (x1[i] - (x[i] + u[i] * dt)).abs() < 1.0e-8,
                "short flight is Euler to first order"
            );
            assert!(
                (u1[i] - (u[i] - gamma[i] * dt)).abs() < 1.0e-7,
                "short transport is Christoffel to first order"
            );
        }
        // At the pole the chart is Cartesian: Γ vanishes and the
        // launch is a straight line in the u's own direction —
        // but the chart speed still grows as the conformal
        // factor shrinks, since only λ‖u‖ is conserved.
        let (x1, u1) = m.geodesic_flow(&[0.0, 0.0], &u, 1.0e-4).unwrap();
        for i in 0..2 {
            assert!((x1[i] - u[i] * 1.0e-4).abs() < 1.0e-9);
            assert!((u1[i] - u[i]).abs() < 1.0e-7);
        }
    }

    #[test]
    fn geodesic_flow_wraps_the_sphere_without_blowing_up() {
        // The sphere is compact: a huge step must come back, not
        // diverge — the failure mode of any additive curvature
        // term is exactly this blow-up.
        let m = StereographicSphere::new(1, 1.0).unwrap();
        let x = vec![0.1];
        let u = vec![1.0];
        let (x1, u1) = m.geodesic_flow(&x, &u, 1.0e3).unwrap();
        assert!(x1[0].is_finite() && u1[0].is_finite());
        // Two half-period flights compose into a full orbit:
        // geodesic speed s = λ‖u‖ = 2·1/(1.01), period =
        // 2π/s in coordinate time… simpler: flying θ and θ+2π/ω
        // returns both point and vector.
        let speed = 2.0 / (1.0 + 0.01) * 1.0;
        let period = 2.0 * std::f64::consts::PI / speed;
        let (xa, ua) = m.geodesic_flow(&x, &u, 0.3 * period).unwrap();
        let (xb, ub) = m.geodesic_flow(&xa, &ua, 0.7 * period).unwrap();
        assert!((xb[0] - x[0]).abs() < 1.0e-8);
        assert!((ub[0] - u[0]).abs() < 1.0e-8);
    }

    #[test]
    fn disagreement_heats_the_field_and_fluctuation_is_deterministic() {
        fn build() -> GlobalField {
            let manifold = StereographicSphere::new(1, 1.0).unwrap();
            let mut field = GlobalField::new(manifold);
            field.cooling_rate = 0.0; // isolate the heating term
            field
                .add_fiber(
                    SystemFiber::new(
                        "a",
                        field.manifold.clone(),
                        vec![SubsystemLayer::new("s", vec![0.1])],
                    )
                    .unwrap(),
                )
                .unwrap();
            field
                .add_fiber(
                    SystemFiber::new(
                        "b",
                        field.manifold.clone(),
                        vec![SubsystemLayer::new("s", vec![0.4])],
                    )
                    .unwrap(),
                )
                .unwrap();
            field
                .add_transport(GaugeTransport::new("b", "a", vec![vec![1.0]]).unwrap())
                .unwrap();
            field
        }
        // A cold field starts deterministic: temperature 0 → sigma 0.
        let mut cold = build();
        let before = cold.fibers[1].layers[0].state.clone();
        cold.synchronize(0.1, 0.0).unwrap();
        // The disagreement snapped the temperature floor up — the
        // field remembers the tension it is relaxing.
        assert!(cold.temperature > 0.0);
        assert!(cold.temperature <= TEMPERATURE_CAP + 1.0e-12);
        // Two identical fields take identical kicks — stochastic in
        // structure, reproducible in sequence.
        let mut a = build();
        let mut b = build();
        a.synchronize(0.1, 0.0).unwrap(); // heats both fields
        b.synchronize(0.1, 0.0).unwrap();
        a.synchronize(0.1, 0.0).unwrap(); // now hot: the Langevin kick fires
        b.synchronize(0.1, 0.0).unwrap();
        assert_eq!(a.fibers[1].layers[0].state, b.fibers[1].layers[0].state);
        assert_eq!(a.rng_state, b.rng_state);
        assert_ne!(a.fibers[1].layers[0].state, before);
    }

    #[test]
    fn a_hot_bath_heats_a_coherent_field() {
        // Two fibers already at consensus: internal disagreement is
        // ~zero, so only the measured physical reservoir can raise
        // the temperature. The bath floors the field the same way
        // tension does — the machine's own heat is a real source,
        // not modeled weather.
        let manifold = StereographicSphere::new(1, 1.0).unwrap();
        let mut field = GlobalField::new(manifold);
        field.cooling_rate = 0.0;
        for id in ["a", "b"] {
            field
                .add_fiber(
                    SystemFiber::new(
                        id,
                        field.manifold.clone(),
                        vec![SubsystemLayer::new("s", vec![0.2])],
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        field
            .add_transport(GaugeTransport::new("b", "a", vec![vec![1.0]]).unwrap())
            .unwrap();

        field.synchronize(0.0, 0.3).unwrap();
        assert!(field.disagreement < 1.0e-9);
        assert!(
            (field.temperature - 0.3).abs() < 1.0e-9,
            "the bath must floor the field temperature: {}",
            field.temperature
        );
        // And it obeys the same cap — the reservoir can fill the
        // field, never overflow it.
        field.synchronize(0.0, 99.0).unwrap();
        assert!(field.temperature <= TEMPERATURE_CAP + 1.0e-12);
    }

    #[test]
    fn antipode_is_the_maximally_distant_involution() {
        let m = StereographicSphere::new(3, 1.0).unwrap();
        let x = vec![0.2, -0.1, 0.3];
        // Inversion in the equator circle, negated: −x/(κ‖x‖²) —
        // the far hemisphere, the genuine "other side."
        let r2 = dot(&x, &x);
        let expected = scaled(&x, -1.0 / r2);
        let anti = m.antipode(&x).unwrap();
        for (a, b) in anti.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1.0e-12);
        }
        // Antipodal points saturate the sphere's diameter:
        // d(x, antipode(x)) = π/√κ. The denominator of the distance
        // quotient is exactly zero here; in floating point it
        // survives as ~1e-16, so the measured distance is π to
        // within double precision, not to machine epsilon.
        assert!((m.distance(&x, &anti).unwrap() - std::f64::consts::PI).abs() < 1.0e-6);
        // The antipode lives outside the operating cap — the
        // southern hemisphere — and is still a valid chart point.
        assert!(!m.contains(&anti));
        // The map is its own inverse.
        let back = m.antipode(&anti).unwrap();
        for (a, b) in back.iter().zip(x.iter()) {
            assert!((a - b).abs() < 1.0e-9);
        }
        // The pole's antipode is the unrepresentable south pole —
        // an error, not a silent clamp.
        assert_eq!(m.antipode(&[0.0; 3]), Err(FieldError::NonFiniteState));
    }

    #[test]
    fn point_reflection_places_the_center_at_the_geodesic_midpoint() {
        let m = StereographicSphere::new(2, 1.0).unwrap();
        let x = vec![0.2, -0.3];
        let c = vec![-0.1, 0.15];
        let image = m.point_reflection(&x, &c).unwrap();
        // c is the geodesic midpoint of x and its image.
        let d = m.distance(&x, &image).unwrap();
        assert!((m.distance(&x, &c).unwrap() - 0.5 * d).abs() < 1.0e-9);
        assert!((m.distance(&c, &image).unwrap() - 0.5 * d).abs() < 1.0e-9);
        // Cartan involution: reflecting again returns x.
        let back = m.point_reflection(&image, &c).unwrap();
        for (a, b) in x.iter().zip(back.iter()) {
            assert!((a - b).abs() < 1.0e-9);
        }
        // Reflection through the pole is the polar mirror −x: the
        // great circle through x and the pole continues past it and
        // lands at the same polar angle on the opposite ray. That
        // is NOT the spherical antipode — it stays inside the cap.
        let origin = vec![0.0; 2];
        let reflected = m.point_reflection(&x, &origin).unwrap();
        for (a, b) in scaled(&x, -1.0).iter().zip(reflected.iter()) {
            assert!((a - b).abs() < 1.0e-9);
        }
    }

    fn two_fiber_field() -> GlobalField {
        let manifold = StereographicSphere::new(1, 1.0).unwrap();
        let mut field = GlobalField::new(manifold);
        field.cooling_rate = 0.0;
        field
            .add_fiber(
                SystemFiber::new(
                    "a",
                    field.manifold.clone(),
                    vec![SubsystemLayer::new("s", vec![0.1])],
                )
                .unwrap(),
            )
            .unwrap();
        field
            .add_fiber(
                SystemFiber::new(
                    "b",
                    field.manifold.clone(),
                    vec![SubsystemLayer::new("s", vec![0.4])],
                )
                .unwrap(),
            )
            .unwrap();
        field
            .add_transport(GaugeTransport::new("b", "a", vec![vec![1.0]]).unwrap())
            .unwrap();
        field
    }

    #[test]
    fn diverge_grows_disagreement_where_synchronize_shrinks_it() {
        let mut contracted = two_fiber_field();
        let mut expanded = two_fiber_field();
        // A zero step measures without moving — the standing
        // variance the two directions then act on.
        expanded.synchronize(0.0, 0.0).unwrap();
        let d0 = expanded.disagreement;
        assert!(d0 > 0.0);
        // Cold fields for the moves under test: the Langevin kick
        // samples the pre-update temperature, which the measure step
        // just snapped to the standing disagreement — a seeded draw
        // of the same order as the push can legitimately flip one
        // step's variance. Zeroing it asserts the deterministic
        // direction; fluctuation behavior is covered elsewhere.
        contracted.temperature = 0.0;
        expanded.temperature = 0.0;
        contracted.synchronize(0.2, 0.0).unwrap();
        expanded.diverge(0.2, 0.0).unwrap();
        // The stored disagreement is the pre-move tension; measure
        // again to see where each direction left the field.
        contracted.synchronize(0.0, 0.0).unwrap();
        expanded.synchronize(0.0, 0.0).unwrap();
        // Descent pulled fiber b toward the consensus: variance
        // down. Ascent pushed it away: variance up.
        assert!(contracted.disagreement < d0);
        assert!(expanded.disagreement > d0);
        // Same thermostat either way — and the diverged field is
        // the hotter one, since its tension is now the larger.
        assert!(expanded.temperature >= contracted.temperature);
    }

    #[test]
    fn anticonsensus_is_the_far_side_of_consensus() {
        let mut field = two_fiber_field();
        field.synchronize(0.1, 0.0).unwrap();
        let consensus = field.consensus().unwrap().unwrap();
        let anti = field.anticonsensus().unwrap().unwrap();
        // The true spherical antipode: −c/(κ‖c‖²), at the maximal
        // distance π/√κ on the far side of the sphere.
        let c_norm = norm(&consensus);
        assert_eq!(anti, scaled(&consensus, -1.0 / (c_norm * c_norm)));
        // Singular-point tolerance, as in the antipode test above:
        // the measured distance is π to within double precision.
        assert!(
            (field.manifold.distance(&consensus, &anti).unwrap() - std::f64::consts::PI).abs()
                < 1.0e-6
        );
        // Nothing agreed → nothing to oppose: an empty field has
        // neither a consensus nor an anticonsensus.
        let empty = GlobalField::new(StereographicSphere::new(1, 1.0).unwrap());
        assert_eq!(empty.anticonsensus().unwrap(), None);
    }

    #[test]
    fn removal_is_the_strict_opposite_of_addition() {
        let mut field = two_fiber_field();
        // A referenced fiber cannot leave while its routes stand.
        assert_eq!(field.remove_fiber("b"), Err(FieldError::FiberInUse));
        // The anchor fiber cannot leave while others remain.
        assert_eq!(field.remove_fiber("a"), Err(FieldError::FiberInUse));
        // Sever the route first — remove_transport hands it back.
        let transport = field.remove_transport("b", "a").unwrap();
        assert_eq!(transport.from, "b");
        assert_eq!(
            field.remove_transport("b", "a"),
            Err(FieldError::MissingTransport)
        );
        // Now b may leave — and it leaves as the fiber it was.
        let fiber = field.remove_fiber("b").unwrap();
        assert_eq!(fiber.id, "b");
        assert_eq!(field.fibers.len(), 1);
        // The lone anchor may finally go; the field is empty, not
        // corrupted.
        field.remove_fiber("a").unwrap();
        assert!(field.fibers.is_empty());
        assert_eq!(field.remove_fiber("a"), Err(FieldError::MissingFiber));
    }
}

#[cfg(test)]
mod global_step_tests {
    use super::*;

    fn identity_transport(from: &str, to: &str) -> GaugeTransport {
        GaugeTransport::new(from, to, vec![vec![1.0]]).unwrap()
    }

    #[test]
    fn global_step_evolves_fibers_then_synchronizes() {
        let manifold = StereographicSphere::new(1, 1.0).unwrap();
        let first = SystemFiber::new(
            "first",
            manifold.clone(),
            vec![SubsystemLayer::new("state", vec![0.1])],
        )
        .unwrap();
        let second = SystemFiber::new(
            "second",
            manifold.clone(),
            vec![SubsystemLayer::new("state", vec![0.2])],
        )
        .unwrap();

        let mut field = GlobalField::new(manifold);
        field.integration_gain = 1.0;
        field.cooling_rate = 0.0;
        field.add_fiber(first).unwrap();
        field.add_fiber(second).unwrap();
        field
            .add_transport(identity_transport("second", "first"))
            .unwrap();

        let consensus = field.step(0.1, 0.0).unwrap().unwrap();

        assert!((field.fibers[0].engine_clock - 0.1).abs() < 1.0e-12);
        assert!((field.fibers[1].engine_clock - 0.1).abs() < 1.0e-12);
        assert!(consensus[0] > 0.1 && consensus[0] < 0.2);
        assert!(field.fibers[1].state().unwrap()[0] < 0.2);
        assert!(field.disagreement.is_finite());
    }

    #[test]
    fn global_step_is_transactional_across_fibers() {
        let manifold = StereographicSphere::new(1, 1.0).unwrap();
        let first = SystemFiber::new(
            "first",
            manifold.clone(),
            vec![SubsystemLayer::new("state", vec![0.1])],
        )
        .unwrap();
        let second = SystemFiber::new(
            "second",
            manifold.clone(),
            vec![SubsystemLayer::new("state", vec![0.2])],
        )
        .unwrap();

        let mut field = GlobalField::new(manifold);
        field.add_fiber(first).unwrap();
        field.add_fiber(second).unwrap();
        field
            .add_transport(identity_transport("second", "first"))
            .unwrap();
        field.fibers[1].engine.damping[0] = f64::NAN;

        let before_first_state = field.fibers[0].state().unwrap();
        let before_second_state = field.fibers[1].state().unwrap();
        let before_first_clock = field.fibers[0].engine_clock;
        let before_second_clock = field.fibers[1].engine_clock;
        let before_disagreement = field.disagreement;
        let before_temperature = field.temperature;
        let before_cooling_rate = field.cooling_rate;

        assert_eq!(field.step(0.1, 0.0), Err(FieldError::InvalidDynamics));

        assert_eq!(field.fibers[0].state().unwrap(), before_first_state);
        assert_eq!(field.fibers[1].state().unwrap(), before_second_state);
        assert_eq!(field.fibers[0].engine_clock, before_first_clock);
        assert_eq!(field.fibers[1].engine_clock, before_second_clock);
        assert!(field.fibers[1].engine.damping[0].is_nan());
        assert_eq!(field.disagreement, before_disagreement);
        assert_eq!(field.temperature, before_temperature);
        assert_eq!(field.cooling_rate, before_cooling_rate);
    }

    #[test]
    fn provenance_lattice_verifies() {
        // The creator lattice (scripts/provenance.py): every marker carries the
        // 0x4753 tag, its index, its message fragment, and an
        // fnv1a-24 chaincheck that commits to the previous fragment.
        // This test is the excision tripwire — a removed or edited
        // letter breaks the fingerprint and the chain checks.
        fn fnv24(data: &[u8]) -> u32 {
            let mut h: u32 = 0x811C_9DC5;
            for &b in data {
                h = (h ^ b as u32).wrapping_mul(0x0100_0193);
            }
            h & 0xFF_FFFF
        }

        let markers: [u64; 8] = [
            MARKER_G00,
            runtime::MARKER_G01,
            engine::MARKER_G02,
            motor::MARKER_G03,
            crate::daemon::ipc::MARKER_G04,
            crate::daemon::tick::MARKER_G05,
            crate::state::header::MARKER_G06,
            crate::store::mmap_state::MARKER_G07,
        ];

        let mut prev: [u8; 2] = *b"GS";
        let mut fragment = Vec::new();
        for (idx, &m) in markers.iter().enumerate() {
            assert_eq!(m >> 48, 0x4753, "marker {idx} lost its tag");
            assert_eq!(
                ((m >> 40) & 0xFF) as usize,
                idx,
                "marker {idx} out of position"
            );
            let frag = [((m >> 32) & 0xFF) as u8, ((m >> 24) & 0xFF) as u8];
            let mut buf = vec![0x47, 0x53, idx as u8];
            buf.extend_from_slice(&frag);
            buf.extend_from_slice(&prev);
            assert_eq!(
                (m & 0xFF_FFFF) as u32,
                fnv24(&buf),
                "chain check failed at marker {idx}"
            );
            fragment.extend_from_slice(&frag);
            prev = frag;
        }
        assert_eq!(
            &fragment[..7],
            b"MINDY B",
            "the field's half of the message drifted"
        );
        assert_eq!(provenance_fingerprint(), 0x007f_63f1_b36f);
    }
}
