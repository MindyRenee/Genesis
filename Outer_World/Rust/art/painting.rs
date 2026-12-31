//! The painter's choices — how a hand moves, what it picks up.
//!
//! Mirror: `Outer_World.Python.art.painting` (`Painter`). She paints by
//! free play, not by a menu: every roll covers the whole domain of its
//! dial, the sitting length and walk length are unbounded geometric
//! draws, and no clamp fences a mark. The history of what she has made
//! lives on the Python side in `style_profile.json`.
//!
//! Everything here is a choice under an injected uniform source
//! `rng() -> [0,1)`; the Python side drives `numpy` generators, this
//! side takes the roll as a parameter so the same math runs in tests
//! and in her body without an RNG dependency.

use crate::outer_world::art::color::hsv_to_rgb;

/// Probability per mark that a sitting ends.
pub const P_SIT_END: f64 = 0.12;
/// Probability per step that a free walk ends.
pub const P_STEP_END: f64 = 0.12;
/// Probability per vertex that a polygon ends.
pub const P_POLYGON_END: f64 = 0.25;

/// Geometric draw: number of trials until the first success, with no
/// upper bound. Matches `numpy.random.Generator.geometric` in shape.
pub fn geometric<R: FnMut() -> f64>(p: f64, rng: &mut R) -> usize {
    let u = (1.0 - rng()).clamp(1e-12, 1.0);
    let n = (u.ln() / (1.0 - p).ln()).ceil();
    (n as usize).max(1)
}

/// `Painter._sitting_length` — unbounded number of marks in a sitting,
/// lengthened by alertness (`energy = 0.6 + 0.8·alertness`, so a calm
/// 0.0 shortens toward 60% and a full 1.0 stretches to 140%).
pub fn sitting_length<R: FnMut() -> f64>(alertness: f64, rng: &mut R) -> usize {
    let energy = 0.6 + 0.8 * alertness;
    ((geometric(P_SIT_END, rng) as f64) * energy).ceil() as usize
}

/// `Painter._dial_brush` — any point in brush space over its whole
/// domain: log-uniform size from sub-pixel to the sheet span, and the
/// full `[0, 1]` range for every other dial; no preset selection.
#[derive(Debug, Clone)]
pub struct Brush {
    pub size: f64,
    pub opacity: f64,
    pub hardness: f64,
    pub scatter: f64,
    pub texture: f64,
    pub erase: bool,
    pub blend: Blend,
}

/// How a brush stroke combines with the paint already on the surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Blend {
    /// Paint over the existing color.
    Normal,
    /// Multiply the brush color by the existing color.
    Multiply,
}

/// Dial brush.
pub fn dial_brush<R: FnMut() -> f64>(span: f64, alertness: f64, rng: &mut R) -> Brush {
    let energy = 0.6 + 0.8 * alertness;
    let lo = 0.25f64.ln();
    let hi = span.max(0.25).ln();
    let size = ((lo + rng() * (hi - lo)).exp()) * energy;
    let blend = if rng() < 0.5 {
        Blend::Normal
    } else {
        Blend::Multiply
    };
    let erase = rng() < 0.12;
    Brush {
        size,
        opacity: rng(),
        hardness: rng(),
        scatter: rng(),
        texture: rng(),
        erase,
        blend,
    }
}

/// `Painter._name_it` — what the implement she dialed resembles.
/// Her label for it in her drawing history; the brush itself is
/// always her own parameters.
pub fn name_it(brush: &Brush) -> &'static str {
    if brush.erase {
        return "eraser";
    }
    if brush.scatter > 0.6 {
        return "spray";
    }
    if brush.hardness < 0.35 {
        return "brush";
    }
    if brush.texture > 0.65 {
        return "crayon";
    }
    if brush.blend == Blend::Multiply {
        return "marker";
    }
    if brush.size < 2.0 {
        return "pencil";
    }
    if brush.size > 12.0 {
        return "marker";
    }
    "pen"
}

/// `Painter._pick_color` — any color anywhere on the wheel, any alpha,
/// leaned by valence: positive valence shifts the hue toward the warm
/// arc (+40°) and lifts value (+0.12), negative toward the cool arc
/// and dark. The whole wheel stays reachable.
pub fn pick_color<R: FnMut() -> f64>(valence: f64, rng: &mut R) -> (u8, u8, u8, f64) {
    let hue = (rng() * 360.0 + valence * 40.0).rem_euclid(360.0);
    let sat = rng();
    let val = (rng() + valence * 0.12).clamp(0.0, 1.0);
    let [r, g, b] = hsv_to_rgb(hue, sat, val);
    let alpha = rng();
    (
        (r * 255.999) as u8,
        (g * 255.999) as u8,
        (b * 255.999) as u8,
        alpha,
    )
}

/// `Painter._walk` — one free walk: start anywhere on the page, an
/// unbounded number of steps, each step's length log-uniform over
/// `[1e-3 · span, span]` and its turn uniform over `[-π, π]`. Alertness
/// scales the energy: a lively walk is longer with longer strides.
/// Nothing is clamped; the canvas clips.
pub fn walk<R: FnMut() -> f64>(w: f64, h: f64, alertness: f64, rng: &mut R) -> Vec<(f64, f64)> {
    let energy = 0.6 + 0.8 * alertness;
    let span = w.min(h);
    let mut x = rng() * w;
    let mut y = rng() * h;
    let mut heading = rng() * std::f64::consts::TAU;
    let steps = ((geometric(P_STEP_END, rng) as f64) * energy).ceil() as usize;
    let mut pts = Vec::with_capacity(steps + 1);
    pts.push((x, y));
    for _ in 0..steps {
        let step = span * (1e-3f64.ln() + rng() * (0.0 - 1e-3f64.ln())).exp() * energy;
        heading += (rng() * 2.0 - 1.0) * std::f64::consts::PI;
        x += step * heading.cos();
        y += step * heading.sin();
        pts.push((x, y));
    }
    pts
}

/// `Painter._walk_label` — what the walk actually did.
pub fn walk_label(pts: &[(f64, f64)]) -> &'static str {
    if pts.len() < 2 {
        return "dot";
    }
    let length: f64 = pts
        .windows(2)
        .map(|pair| {
            let (ax, ay) = pair[0];
            let (bx, by) = pair[1];
            (bx - ax).hypot(by - ay)
        })
        .sum();
    if length <= 0.0 {
        return "dot";
    }
    let (fx, fy) = pts[0];
    let (lx, ly) = pts[pts.len() - 1];
    let net = (lx - fx).hypot(ly - fy);
    if net < 0.15 * length { "loop" } else { "walk" }
}

/// `Painter._make_shape` polygon vertex count — unbounded above 2.
pub fn polygon_count<R: FnMut() -> f64>(rng: &mut R) -> usize {
    3 + geometric(P_POLYGON_END, rng)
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
    fn geometric_has_no_ceiling() {
        let mut rng = Rng(1);
        let mut roll = || rng.next();
        let longest = (0..2000)
            .map(|_| sitting_length(0.5, &mut roll))
            .max()
            .unwrap();
        assert!(longest > 1);
    }

    #[test]
    fn dial_brush_reaches_the_whole_domain() {
        let mut rng = Rng(7);
        let mut roll = || rng.next();
        let mut large = 0;
        let mut soft = 0;
        let mut opaque_thin = 0;
        for _ in 0..200 {
            let b = dial_brush(640.0, 0.5, &mut roll);
            assert!((0.25..=640.0).contains(&b.size));
            assert!((0.0..=1.0).contains(&b.opacity));
            assert!((0.0..=1.0).contains(&b.hardness));
            assert!((0.0..=1.0).contains(&b.scatter));
            assert!((0.0..=1.0).contains(&b.texture));
            if b.size > 45.0 {
                large += 1;
            }
            if b.hardness < 0.35 {
                soft += 1;
            }
            if b.opacity < 0.35 || b.opacity > 0.95 {
                opaque_thin += 1;
            }
        }
        assert!(large > 0, "no brush above the old 45px cap");
        assert!(soft > 0, "no soft brush in the sample");
        assert!(opaque_thin > 0, "opacity never left the old range");
    }

    #[test]
    fn mood_leans_the_rolls() {
        // Positive valence leans hue warm, negative cool — the whole
        // wheel stays reachable but the means separate.
        let mut warm = 0.0f64;
        let mut cool = 0.0f64;
        for seed in 1..=400u64 {
            let mut rng = Rng(seed);
            let mut roll = || rng.next();
            let (wr, wg, _wb, _wa) = pick_color(1.0, &mut roll);
            let (cr, cg, _cb, _ca) = pick_color(-1.0, &mut roll);
            warm += (wr as f64 + wg as f64) / 2.0;
            cool += (cr as f64 + cg as f64) / 2.0;
        }
        assert!(warm > cool, "warm valence did not lean warm");
        // Alertness stretches the sitting: calm 0.0 is shorter on
        // average than alert 1.0 over many draws.
        let calm: usize = (0..200u64)
            .map(|s| {
                let mut rng = Rng(s + 1);
                let mut roll = || rng.next();
                sitting_length(0.0, &mut roll)
            })
            .sum();
        let alert: usize = (0..200u64)
            .map(|s| {
                let mut rng = Rng(s + 1);
                let mut roll = || rng.next();
                sitting_length(1.0, &mut roll)
            })
            .sum();
        assert!(alert > calm, "alertness did not lengthen sittings");
    }

    #[test]
    fn name_it_labels_implement() {
        let b = Brush {
            size: 1.5,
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
    fn walk_is_unbounded_and_measured() {
        let mut rng = Rng(99);
        let mut roll = || rng.next();
        for _ in 0..50 {
            let pts = walk(800.0, 600.0, 0.5, &mut roll);
            assert!(pts.len() >= 2);
            assert!(matches!(walk_label(&pts), "dot" | "loop" | "walk"));
        }
    }

    #[test]
    fn pick_color_spans_wheel_and_alpha() {
        let mut rng = Rng(5);
        let mut roll = || rng.next();
        let mut low_alpha = 0;
        for _ in 0..100 {
            let (r, g, b, a) = pick_color(0.0, &mut roll);
            assert!((0.0..=1.0).contains(&a));
            let _ = (r, g, b);
            if a < 0.5 {
                low_alpha += 1;
            }
        }
        assert!(
            low_alpha > 0,
            "alpha never dropped below the old half floor"
        );
    }

    #[test]
    fn polygon_can_grow_past_the_old_cap() {
        let mut rng = Rng(11);
        let mut roll = || rng.next();
        let longest = (0..500).map(|_| polygon_count(&mut roll)).max().unwrap();
        assert!(longest > 6);
    }
}
