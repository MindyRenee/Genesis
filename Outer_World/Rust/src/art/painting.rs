//! The painter's choices — how a hand moves, what it picks up.
//!
//! Mirror: `Outer_World.Python.art.painting` (`Painter`, `GESTURES`).
//! She paints by exploring, not planning: each sitting is a run of
//! strokes she chooses move by move, and the history of what she has
//! explored leans her toward what she hasn't — the novelty curve is
//! boredom made mathematical.
//!
//! Everything here is a choice under an injected uniform source
//! `rng() -> [0,1)`; the Python side drives `numpy` generators, this
//! side takes the roll as a parameter so the same math runs in tests
//! and in her body without an RNG dependency.

use crate::art::color::hsv_to_rgb;

/// Gesture families — the ways a hand can move. Motor primitives,
/// not subjects: a stroke is still hers to place, size, and combine.
pub const GESTURES: [&str; 10] = [
    "line", "polyline", "curve", "arc", "loop", "zigzag", "scribble", "spiral", "wave", "dabs",
];

/// `Painter._novelty_weight` — boredom curve: recently-touched
/// things lose their pull. `seconds_since` is `inf` for never tried.
pub fn novelty_weight(seconds_since: f64) -> f64 {
    if seconds_since.is_infinite() {
        3.0 // never tried — maximum pull
    } else if seconds_since < 1800.0 {
        0.1 // just used — nearly no pull
    } else if seconds_since < 7200.0 {
        0.4
    } else if seconds_since < 86400.0 {
        1.5
    } else {
        2.0
    }
}

/// `Painter._pick_gesture` — how her hand moves this time,
/// novelty-weighted by each gesture's recency on the sheet.
pub fn pick_gesture<R: FnMut() -> f64>(recency: &dyn Fn(&str) -> f64, rng: &mut R) -> &'static str {
    let weights: Vec<f64> = GESTURES
        .iter()
        .map(|g| novelty_weight(recency(g)))
        .collect();
    let total: f64 = weights.iter().sum();
    let mut roll = rng() * total;
    for (g, w) in GESTURES.iter().zip(weights.iter()) {
        roll -= w;
        if roll <= 0.0 {
            return g;
        }
    }
    GESTURES[GESTURES.len() - 1]
}

/// `Painter._gesture_pick` — gesture plus the rare program-level
/// moves (shape 12%, fill 6%).
pub fn gesture_pick<R: FnMut() -> f64>(recency: &dyn Fn(&str) -> f64, rng: &mut R) -> Gesture {
    let roll = rng();
    if roll < 0.06 {
        return Gesture::Fill;
    }
    if roll < 0.18 {
        return Gesture::Shape;
    }
    Gesture::Stroke(pick_gesture(recency, rng))
}

/// What her hand does this move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gesture {
    Stroke(&'static str),
    Shape,
    Fill,
}

/// `Painter._pick_color` — a color anywhere on the wheel, leaning
/// toward new hues: twelve 30° sectors, recently-used sectors at
/// 0.25 pull, then HSV sampled inside the sector.
///
/// `recent_hues` are hue degrees already used on the sheet.
pub fn pick_color<R: FnMut() -> f64>(recent_hues: &[f64], rng: &mut R) -> (u8, u8, u8, f64) {
    let mut pull = [1.0f64; 12];
    for &hue in recent_hues {
        pull[(hue as usize / 30) % 12] = 0.25;
    }
    let total: f64 = pull.iter().sum();
    let mut roll = rng() * total;
    let mut sector = 11usize;
    for (i, &w) in pull.iter().enumerate() {
        roll -= w;
        if roll <= 0.0 {
            sector = i;
            break;
        }
    }
    let hue = (sector as f64 * 30.0 + rng() * 30.0) % 360.0;
    let (s, v) = (0.35 + rng() * 0.65, 0.45 + rng() * 0.55);
    let [r, g, b] = hsv_to_rgb(hue, s, v);
    let alpha = 0.5 + rng() * 0.5;
    (
        (r * 255.0).round().clamp(0.0, 255.0) as u8,
        (g * 255.0).round().clamp(0.0, 255.0) as u8,
        (b * 255.0).round().clamp(0.0, 255.0) as u8,
        alpha,
    )
}

/// `Painter._dial_brush` — any point in brush space: her own
/// implement this stroke, never a preset selection.
#[derive(Debug, Clone)]
pub struct Brush {
    /// Log-uniform in `[1, 45]` — small marks and broad washes are
    /// equally likely in log space.
    pub size: f64,
    pub opacity: f64,
    pub hardness: f64,
    pub scatter: f64,
    pub texture: f64,
    pub erase: bool,
    pub blend: Blend,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Blend {
    Normal,
    Multiply,
}

pub fn dial_brush<R: FnMut() -> f64>(rng: &mut R) -> Brush {
    let size = (1.0f64.ln() + rng() * (45.0f64.ln() - 1.0f64.ln())).exp();
    let mut brush = Brush {
        size,
        opacity: 0.35 + rng() * 0.65,
        hardness: rng(),
        scatter: 0.0,
        texture: rng() * 0.5,
        erase: false,
        blend: Blend::Normal,
    };
    if rng() < 0.25 {
        brush.scatter = 0.3 + rng() * 0.65;
    }
    if rng() < 0.2 {
        brush.texture = 0.5 + rng() * 0.5;
    }
    if rng() < 0.08 {
        brush.erase = true;
    }
    if rng() < 0.15 {
        brush.blend = Blend::Multiply;
    }
    brush
}

/// `Painter._name_it` — what the implement she dialed resembles.
/// Her label for it in her drawing history; the brush itself is
/// always her own parameters.
pub fn name_it(brush: &Brush) -> &'static str {
    if brush.erase {
        return "eraser";
    }
    if brush.scatter > 0.3 {
        return "spray";
    }
    if brush.hardness < 0.45 {
        return "brush";
    }
    if brush.texture > 0.45 {
        return "crayon";
    }
    if brush.blend == Blend::Multiply {
        return "marker";
    }
    if brush.size < 3.5 {
        return "pencil";
    }
    if brush.size > 12.0 {
        return "marker";
    }
    "pen"
}

/// `Painter._rand_point`.
fn rand_point<R: FnMut() -> f64>(w: f64, h: f64, rng: &mut R) -> (f64, f64) {
    (rng() * w, rng() * h)
}

/// Standard-normal sample via Box-Muller on two uniforms.
fn randn<R: FnMut() -> f64>(rng: &mut R) -> f64 {
    let u1 = (rng()).max(1e-12);
    let u2 = rng();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![a];
    }
    (0..n)
        .map(|i| a + (b - a) * i as f64 / (n - 1) as f64)
        .collect()
}

/// `Painter._gesture_points` — the polyline a gesture draws.
/// Coordinates may wander off-canvas; the canvas clips.
#[allow(clippy::too_many_lines)]
pub fn gesture_points<R: FnMut() -> f64>(
    gesture: &str,
    w: f64,
    h: f64,
    rng: &mut R,
) -> Vec<(f64, f64)> {
    match gesture {
        "line" => {
            vec![rand_point(w, h, rng), rand_point(w, h, rng)]
        }
        "polyline" => {
            let n = 3 + (rng() * 4.0) as usize; // integers(3,7)
            (0..n).map(|_| rand_point(w, h, rng)).collect()
        }
        "curve" => {
            let p0 = rand_point(w, h, rng);
            let p3 = rand_point(w, h, rng);
            let c1 = rand_point(w, h, rng);
            let c2 = rand_point(w, h, rng);
            linspace(0.0, 1.0, 24)
                .into_iter()
                .map(|t| {
                    let mt = 1.0 - t;
                    (
                        mt.powi(3) * p0.0
                            + 3.0 * mt.powi(2) * t * c1.0
                            + 3.0 * mt * t.powi(2) * c2.0
                            + t.powi(3) * p3.0,
                        mt.powi(3) * p0.1
                            + 3.0 * mt.powi(2) * t * c1.1
                            + 3.0 * mt * t.powi(2) * c2.1
                            + t.powi(3) * p3.1,
                    )
                })
                .collect()
        }
        "arc" => {
            let (cx, cy) = rand_point(w, h, rng);
            let r = 20.0 + rng() * (w.min(h) * 0.45 - 20.0).max(1.0);
            let a0 = rng() * 2.0 * std::f64::consts::PI;
            let sweep = 0.3 + rng() * (std::f64::consts::PI * 1.6 - 0.3);
            linspace(0.0, sweep, 24)
                .into_iter()
                .map(|t| (cx + r * (a0 + t).cos(), cy + r * (a0 + t).sin()))
                .collect()
        }
        "loop" => {
            let (cx, cy) = rand_point(w, h, rng);
            let rx = 15.0 + rng() * (w * 0.35 - 15.0).max(1.0);
            let ry = 15.0 + rng() * (h * 0.35 - 15.0).max(1.0);
            let phase = rng() * 2.0 * std::f64::consts::PI;
            let n = 1 + (rng() * 3.0) as usize; // integers(1,4)
            linspace(0.0, n as f64 * 2.0 * std::f64::consts::PI, 48)
                .into_iter()
                .map(|t| (cx + rx * (phase + t).cos(), cy + ry * (phase + t).sin()))
                .collect()
        }
        "zigzag" => {
            let (x0, y0) = rand_point(w, h, rng);
            let (x1, y1) = rand_point(w, h, rng);
            let n = 4 + (rng() * 6.0) as usize; // integers(4,10)
            let (px, py) = (-(y1 - y0), x1 - x0);
            let norm = px.hypot(py).max(1e-9);
            let amp = 10.0 + rng() * 50.0;
            (0..=n)
                .map(|i| {
                    let s = if i % 2 == 0 { -1.0 } else { 1.0 };
                    (
                        x0 + (x1 - x0) * i as f64 / n as f64 + (px / norm) * amp * s,
                        y0 + (y1 - y0) * i as f64 / n as f64 + (py / norm) * amp * s,
                    )
                })
                .collect()
        }
        "scribble" => {
            let (mut x, mut y) = rand_point(w, h, rng);
            let mut pts = vec![(x, y)];
            let n = 10 + (rng() * 30.0) as usize; // integers(10,40)
            for _ in 0..n {
                x += randn(rng) * 18.0;
                y += randn(rng) * 18.0;
                pts.push((x, y));
            }
            pts
        }
        "spiral" => {
            let (cx, cy) = rand_point(w, h, rng);
            let turns = 1.0 + rng() * 2.5;
            let r0 = 3.0 + rng() * 9.0;
            let r1 = 30.0 + rng() * ((w.min(h) * 0.4) - 30.0).max(1.0);
            let total = turns * 2.0 * std::f64::consts::PI;
            linspace(0.0, total, 72)
                .into_iter()
                .map(|t| {
                    let r = r0 + (r1 - r0) * t / total;
                    (cx + r * t.cos(), cy + r * t.sin())
                })
                .collect()
        }
        "wave" => {
            let x0 = rng() * w * 0.3;
            let x1 = w * 0.6 + rng() * w * 0.4;
            let yc = h * 0.2 + rng() * h * 0.6;
            let amp = 10.0 + rng() * 70.0;
            let freq = 1.5 + rng() * 3.5;
            linspace(x0, x1, 40)
                .into_iter()
                .map(|x| {
                    (
                        x,
                        yc + amp * ((x - x0) / (x1 - x0) * freq * 2.0 * std::f64::consts::PI).sin(),
                    )
                })
                .collect()
        }
        "dabs" => {
            let (x0, y0) = rand_point(w, h, rng);
            let (x1, y1) = rand_point(w, h, rng);
            let n = 4 + (rng() * 10.0) as usize; // integers(4,14)
            linspace(0.0, 1.0, n)
                .into_iter()
                .map(|t| (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
                .collect()
        }
        _ => vec![rand_point(w, h, rng), rand_point(w, h, rng)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic LCG so tests don't depend on a seed crate.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    #[test]
    fn novelty_weight_curve() {
        assert_eq!(novelty_weight(f64::INFINITY), 3.0);
        assert_eq!(novelty_weight(0.0), 0.1);
        assert_eq!(novelty_weight(2000.0), 0.4);
        assert_eq!(novelty_weight(10000.0), 1.5);
        assert_eq!(novelty_weight(90000.0), 2.0);
    }

    #[test]
    fn pick_gesture_respects_recency() {
        let mut rng = Rng(42);
        // Everything just used except "spiral" → spiral should dominate.
        let recency = |g: &str| if g == "spiral" { f64::INFINITY } else { 0.0 };
        let mut roll = || rng.next();
        let mut counts = [0usize; 10];
        for _ in 0..200 {
            let g = pick_gesture(&recency, &mut roll);
            counts[GESTURES.iter().position(|x| x == &g).unwrap()] += 1;
        }
        let spiral = counts[GESTURES.iter().position(|g| *g == "spiral").unwrap()];
        assert!(spiral > 150, "spiral picked {spiral}/200");
    }

    #[test]
    fn dial_brush_size_is_log_uniform() {
        let mut rng = Rng(7);
        let mut roll = || rng.next();
        let mut small = 0;
        for _ in 0..100 {
            let b = dial_brush(&mut roll);
            assert!((1.0..=45.0).contains(&b.size));
            if b.size < 3.0 {
                small += 1;
            }
        }
        // Log-uniform: ~half the mass below sqrt(45)≈6.7; small brushes common.
        assert!(small > 10, "only {small}/100 small brushes");
    }

    #[test]
    fn name_it_labels_implement() {
        let b = Brush {
            size: 2.0,
            opacity: 0.8,
            hardness: 0.9,
            scatter: 0.0,
            texture: 0.1,
            erase: false,
            blend: Blend::Normal,
        };
        assert_eq!(name_it(&b), "pencil");
        let mut e = b.clone();
        e.erase = true;
        assert_eq!(name_it(&e), "eraser");
    }

    #[test]
    fn gesture_points_are_bounded_and_shaped() {
        let mut rng = Rng(99);
        let mut roll = || rng.next();
        for g in GESTURES {
            let pts = gesture_points(g, 800.0, 600.0, &mut roll);
            assert!(pts.len() >= 2, "{g} produced {} points", pts.len());
            match g {
                "line" | "dabs" => assert!(pts.len() <= 14),
                "scribble" => assert!(pts.len() <= 41),
                _ => {}
            }
        }
    }

    #[test]
    fn pick_color_returns_valid_rgba() {
        let mut rng = Rng(5);
        let mut roll = || rng.next();
        let (r, g, b, a) = pick_color(&[200.0, 200.0], &mut roll);
        assert!((0.5..=1.0).contains(&a));
        let _ = (r, g, b);
    }
}
