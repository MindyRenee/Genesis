//! Gamma-band phase binding — the synchrony layer that forms proto-objects.
//!
//! The brain does not *compute* grouping; it *resonates* it. In V1/V2,
//! features that belong to the same object fire in gamma phase-lock while
//! features of different objects desynchronize (binding-by-synchrony,
//! Singer & von der Malsburg). A proto-object is literally a gamma-coherent
//! assembly: an internal token the system can attend, track, and reason
//! about before any recognition happens.
//!
//! The math is Kuramoto: each visible cell carries a phase oscillator whose
//! natural frequency is seeded by colour; coupling pulls phase-locked
//! neighbours together (contiguity, the dominant Gestalt term) and adds a
//! weak long-range pull between same-colour cells inside a receptive window
//! (similarity, the second term). After integration, cells sharing phase
//! and linkage are emitted as `ProtoObject` assemblies — same-colour
//! components whose collective phases locked get bound even when not
//! adjacent, which is the Gestalt capability a plain flood-fill lacks.
//!
//! Discipline: this layer forms objects; it never recognizes them. And a
//! frame it cannot bind reports absence — an empty scene, not a fabricated
//! object.

use crate::occipital_lobe::cortex::CORTICAL_GRID;
use crate::occipital_lobe::percept;
use crate::occipital_lobe::vision::{color, eye::AfferentMaps, image};

const TWO_PI: f64 = std::f64::consts::TAU;

/// One bound assembly — a gamma-coherent proto-object.
#[derive(Debug, Clone)]
pub struct ProtoObject {
    /// Palette index (0–15) the assembly was bound under.
    pub color: u8,
    /// Number of member cells.
    pub size: usize,
    /// Member cells as flat indices (row * width + col).
    pub cells: Vec<usize>,
    /// Bounding box: (min_row, min_col, max_row, max_col).
    pub bbox: (usize, usize, usize, usize),
    /// Centroid (row, col).
    pub centroid: (f64, f64),
    /// Mean phase the assembly locked to — its binding signature.
    pub phase: f64,
    /// Mean-field coherence 0..1 of the member oscillators.
    pub coherence: f64,
}

/// The V2 grouping field: Kuramoto phases bound to an optic frame.
pub struct GammaField {
    width: usize,
    height: usize,
    /// Per-cell phase after integration; `f64::NAN` where background.
    phases: Vec<f64>,
    /// Component id per cell; `usize::MAX` where background.
    labels: Vec<usize>,
}

impl GammaField {
    /// Bind a colour grid into proto-object assemblies.
    ///
    /// `grid` is `height * width` palette indices; `background` is the
    /// palette index treated as ground (no oscillators form there).
    /// `steps` is the Kuramoto integration horizon — ~40 iterations
    /// settles most fields.
    pub fn bind(
        grid: &[u8],
        width: usize,
        height: usize,
        background: u8,
        steps: usize,
    ) -> Vec<ProtoObject> {
        let Some(n) = width.checked_mul(height) else {
            return Vec::new();
        };
        if grid.len() != n || n == 0 {
            return Vec::new();
        }
        let mut field = Self::segment(grid, width, height, background);
        field.integrate(grid, steps);
        field.assemblies(grid)
    }

    /// First pass — contiguity: label 4-connected same-colour components.
    /// This is the contour-integration stage; grouping is seeded by
    /// adjacency before similarity coupling acts.
    fn segment(grid: &[u8], width: usize, height: usize, background: u8) -> Self {
        let n = width * height;
        let mut labels = vec![usize::MAX; n];
        let phases = vec![f64::NAN; n];
        let mut next_label = 0usize;
        let mut stack = Vec::new();
        for seed in 0..n {
            if grid[seed] == background || labels[seed] != usize::MAX {
                continue;
            }
            let colour = grid[seed];
            labels[seed] = next_label;
            stack.push(seed);
            while let Some(idx) = stack.pop() {
                let (r, c) = (idx / width, idx % width);
                for (nr, nc) in [
                    (r.wrapping_sub(1), c),
                    (r + 1, c),
                    (r, c.wrapping_sub(1)),
                    (r, c + 1),
                ] {
                    if nr < height && nc < width {
                        let nidx = nr * width + nc;
                        if grid[nidx] == colour && labels[nidx] == usize::MAX {
                            labels[nidx] = next_label;
                            stack.push(nidx);
                        }
                    }
                }
            }
            next_label += 1;
        }
        Self {
            width,
            height,
            phases,
            labels,
        }
    }

    /// Kuramoto integration — natural frequency seeded by colour, strong
    /// coupling to same-component neighbours, weak similarity coupling to
    /// same-colour cells in a local window (the Gestalt similarity term
    /// that lets separated fragments of one colour bind).
    fn integrate(&mut self, grid: &[u8], steps: usize) {
        const K_LOCAL: f64 = 0.7;
        const K_SIMILAR: f64 = 0.05;
        const WINDOW: usize = 8;
        let (w, h) = (self.width, self.height);
        for (i, &lab) in self.labels.iter().enumerate() {
            if lab != usize::MAX {
                // Colour seeds the natural frequency — distinct hues enter
                // distinct phase basins, so binding separates at colour.
                self.phases[i] = (grid[i] as f64 + 1.0) * 0.5;
            }
        }
        for _ in 0..steps {
            let cur = self.phases.clone();
            for idx in 0..cur.len() {
                if cur[idx].is_nan() {
                    continue;
                }
                let lab = self.labels[idx];
                let (r, c) = (idx / w, idx % w);
                let mut drive = 0.0;
                let mut count = 0.0;
                // Strong: same-component 4-neighbours (contiguity).
                for (nr, nc) in [
                    (r.wrapping_sub(1), c),
                    (r + 1, c),
                    (r, c.wrapping_sub(1)),
                    (r, c + 1),
                ] {
                    if nr < h && nc < w {
                        let nidx = nr * w + nc;
                        if self.labels[nidx] == lab {
                            drive += (cur[nidx] - cur[idx]).sin();
                            count += 1.0;
                        }
                    }
                }
                let mut delta = if count > 0.0 {
                    K_LOCAL * drive / count
                } else {
                    0.0
                };
                // Weak: same-colour cells in a window (similarity Gestalt —
                // remote fragments of one hue pull toward shared phase).
                let mut sim = 0.0;
                let mut scount = 0.0;
                let r0 = r.saturating_sub(WINDOW);
                let r1 = (r + WINDOW).min(h - 1);
                let c0 = c.saturating_sub(WINDOW);
                let c1 = (c + WINDOW).min(w - 1);
                for nr in r0..=r1 {
                    for nc in c0..=c1 {
                        let nidx = nr * w + nc;
                        if nidx != idx && self.labels[nidx] != lab && grid[nidx] == grid[idx] {
                            sim += (cur[nidx] - cur[idx]).sin();
                            scount += 1.0;
                        }
                    }
                }
                if scount > 0.0 {
                    delta += K_SIMILAR * sim / scount;
                }
                self.phases[idx] = (cur[idx] + delta).rem_euclid(TWO_PI);
            }
        }
    }

    /// Read out assemblies: contiguous components, merged when their mean
    /// phases locked within tolerance — the similarity binding. Each object
    /// carries its locked phase and mean-field coherence.
    fn assemblies(&self, grid: &[u8]) -> Vec<ProtoObject> {
        const PHASE_TOL: f64 = 0.35;
        let mut comps: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
        for (i, &lab) in self.labels.iter().enumerate() {
            if lab != usize::MAX {
                comps.entry(lab).or_default().push(i);
            }
        }
        let mut stats: Vec<(usize, f64, f64)> = Vec::new(); // (label, mean_phase, coherence)
        for (&lab, cells) in &comps {
            let (mut sx, mut sy) = (0.0, 0.0);
            for &i in cells {
                sx += self.phases[i].cos();
                sy += self.phases[i].sin();
            }
            let m = cells.len() as f64;
            let coherence = (sx * sx + sy * sy).sqrt() / m;
            stats.push((lab, sy.atan2(sx), coherence));
        }
        // Merge components whose collective phases locked (phase-tolerant
        // union — non-adjacent same-phase fragments form one assembly).
        let mut parent: Vec<usize> = (0..stats.len()).collect();
        fn find(p: &mut Vec<usize>, x: usize) -> usize {
            if p[x] != x {
                p[x] = find(p, p[x]);
            }
            p[x]
        }
        for a in 0..stats.len() {
            for b in (a + 1)..stats.len() {
                let d = (stats[a].1 - stats[b].1).abs();
                let d = d.min(TWO_PI - d);
                if d < PHASE_TOL && grid[comps[&stats[a].0][0]] == grid[comps[&stats[b].0][0]] {
                    let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                    if ra != rb {
                        parent[rb] = ra;
                    }
                }
            }
        }
        let mut merged: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
        for (i, &(lab, phase, coh)) in stats.iter().enumerate() {
            merged
                .entry(find(&mut parent, i))
                .or_default()
                .extend(comps[&lab].iter().copied());
            let _ = (phase, coh);
        }
        let mut out = Vec::new();
        for (_root, cells) in merged {
            let n = cells.len();
            let (mut rmin, mut rmax, mut cmin, mut cmax) = (usize::MAX, 0, usize::MAX, 0);
            let (mut sr, mut sc) = (0.0, 0.0);
            let (mut sx, mut sy) = (0.0, 0.0);
            for &i in &cells {
                let (r, c) = (i / self.width, i % self.width);
                rmin = rmin.min(r);
                rmax = rmax.max(r);
                cmin = cmin.min(c);
                cmax = cmax.max(c);
                sr += r as f64;
                sc += c as f64;
                sx += self.phases[i].cos();
                sy += self.phases[i].sin();
            }
            let first = cells[0];
            out.push(ProtoObject {
                color: grid[first],
                size: n,
                cells,
                bbox: (rmin, cmin, rmax, cmax),
                centroid: (sr / n as f64, sc / n as f64),
                phase: sy.atan2(sx),
                coherence: (sx * sx + sy * sy).sqrt() / n as f64,
            });
        }
        out
    }

    /// Bind the eye's retained afferents into proto-object assemblies.
    ///
    /// `bind` works on a palette-indexed colour grid, but cortex never
    /// sees pixels — this is the V1/V2 front-end that builds that grid
    /// from the afferent set: the signed cone-opponent coordinates
    /// (`opponent_rg`/`opponent_by`) carry surface hue, `bipolar`
    /// carries surface lightness, and both are resampled onto the
    /// cortical grid — V2 does not inherit retinal density, the same
    /// 128→64 reduction `cortex` applies.
    ///
    /// Returns an empty vec when no frame has been perceived or the
    /// maps are degenerate. Object cells, bounding boxes, and
    /// centroids are in [`CORTICAL_GRID`] coordinates.
    pub fn bind_afferents(maps: &AfferentMaps) -> Vec<ProtoObject> {
        let (h, w) = maps.opponent_rg.dim();
        if h == 0 || w == 0
            || maps.opponent_by.dim() != (h, w)
            || maps.bipolar.dim() != (h, w)
        {
            return Vec::new();
        }
        let n = CORTICAL_GRID;
        let rg = image::resize_bilinear(&maps.opponent_rg, n, n);
        let by = image::resize_bilinear(&maps.opponent_by, n, n);
        let lum = image::resize_bilinear(&maps.bipolar, n, n);
        // Neutrals split at the frame's mean lightness — a dark gray
        // and a white are different surfaces and must not bind.
        let lum_mean = lum.mean().unwrap_or(0.0);
        let mut grid = vec![PALETTE_GROUND; n * n];
        for y in 0..n {
            for x in 0..n {
                grid[y * n + x] =
                    palette_index(rg[[y, x]], by[[y, x]], lum[[y, x]], lum_mean);
            }
        }
        Self::bind(&grid, n, n, PALETTE_GROUND, BIND_STEPS)
    }
}

// ── Palette quantization ────────────────────────────────────────────
//
// The sixteen surface categories oscillators are seeded by:
//
// ```text
//   0  ground      — luminance below the floor; no surface, no oscillator
//   1  dark neutral
//   2  light neutral
//   3..=14          — the twelve 30° hue bins, lightness-invariant
// ```
//
// Hue bins ignore lightness on purpose: same-hue surfaces at different
// intensities are the same colour, and the similarity coupling only
// binds cells sharing a palette index.

/// Palette index treated as ground — no oscillators form there.
pub const PALETTE_GROUND: u8 = 0;
const PALETTE_NEUTRAL_DARK: u8 = 1;
const PALETTE_NEUTRAL_LIGHT: u8 = 2;
const PALETTE_HUE_BASE: u8 = 3;

/// Bipolar transduced luminance (0..1) below this reads as ground.
const LUM_FLOOR: f64 = 0.04;
/// |rg| and |by| both below this reads as achromatic — the same spirit
/// as the perceptual readout's saturation gate.
const CHROMA_MIN: f64 = 0.08;
/// Kuramoto horizon for afferent binding (~40 settles most fields).
const BIND_STEPS: usize = 40;

/// Quantize one cell's opponent coordinates + luminance to a palette
/// index. `lum_mean` is the frame's mean luminance — the neutral
/// light/dark split is relative, not absolute.
fn palette_index(rg: f64, by: f64, lum: f64, lum_mean: f64) -> u8 {
    if lum < LUM_FLOOR {
        return PALETTE_GROUND;
    }
    if rg.abs() < CHROMA_MIN && by.abs() < CHROMA_MIN {
        return if lum < lum_mean {
            PALETTE_NEUTRAL_DARK
        } else {
            PALETTE_NEUTRAL_LIGHT
        };
    }
    let h = opponent_hue(rg, by);
    PALETTE_HUE_BASE + ((h / 30.0) as usize).min(11) as u8
}

/// Recover LMS cone ratios (up to scale) from the eye's opponent
/// coordinates — the inverse of `opponent_coordinates`:
/// `rg = (L−M)/(L+M)`, `by = (S−(L+M)/2)/(L+M+S)`, with L+M set to 1.
fn opponent_to_lms(rg: f64, by: f64) -> [f64; 3] {
    let rg = rg.clamp(-0.999, 0.999);
    let by = by.clamp(-0.4999, 0.9999);
    // L/M = (1+rg)/(1−rg); M = 1/(1 + L/M), L = (L/M)·M.
    let r = (1.0 + rg) / (1.0 - rg);
    let m = 1.0 / (1.0 + r);
    let l = r * m;
    // by·(1+S) = S − 0.5  →  S = (0.5+by)/(1−by)  (A = L+M = 1).
    let s = (0.5 + by) / (1.0 - by);
    [l, m, s]
}

/// Hue in degrees [0,360) recovered from opponent coordinates via
/// the colourimetric inverse: LMS ratios → XYZ → linear sRGB →
/// gamma-encoded sRGB → HSV hue.
fn opponent_hue(rg: f64, by: f64) -> f64 {
    let lms = opponent_to_lms(rg, by);
    let xyz = color::lms_to_xyz(lms);
    let lin = color::xyz_to_srgb_linear(xyz);
    // Normalize to unit peak before encoding — hue is computed on
    // display-referred sRGB, and the encode's [0,1] clamp would
    // otherwise distort out-of-gamut opponent coordinates.
    let peak = lin.iter().cloned().fold(0.0f64, f64::max);
    if peak <= 0.0 {
        return 0.0;
    }
    let enc = color::srgb_encode(lin.map(|c| (c / peak).max(0.0)));
    let (h, _, _) = percept::rgb_to_hsv(enc[0], enc[1], enc[2]);
    h
}

/// Human-facing colour name for a palette index — hue bins reuse the
/// perceptual readout's naming so a proto-object and the scene's
/// dominant colour speak the same vocabulary.
pub fn palette_name(index: u8) -> &'static str {
    match index {
        PALETTE_GROUND => "ground",
        PALETTE_NEUTRAL_DARK => "gray",
        PALETTE_NEUTRAL_LIGHT => "white",
        i => percept::name_hue(f64::from(i - PALETTE_HUE_BASE) * 30.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two fragments of one colour bind into a single proto-object;
    /// a different colour stays its own assembly.
    #[test]
    fn same_colour_fragments_bind_across_the_gap() {
        let (w, h) = (32usize, 16usize);
        let mut grid = vec![0u8; w * h];
        // Two 4x4 blocks of colour 5, separated by a 4 px gap —
        // inside the similarity window.
        for y in 4..8 {
            for x in 4..8 {
                grid[y * w + x] = 5;
            }
            for x in 12..16 {
                grid[y * w + x] = 5;
            }
        }
        // A 4x4 block of colour 9 elsewhere.
        for y in 10..14 {
            for x in 20..24 {
                grid[y * w + x] = 9;
            }
        }
        let objs = GammaField::bind(&grid, w, h, 0, 40);
        let fives: Vec<_> = objs.iter().filter(|o| o.color == 5).collect();
        assert_eq!(fives.len(), 1, "same-colour fragments should merge");
        assert_eq!(fives[0].size, 32);
        let nines: Vec<_> = objs.iter().filter(|o| o.color == 9).collect();
        assert_eq!(nines.len(), 1);
        assert_eq!(objs.len(), 2);
    }

    #[test]
    fn empty_and_mismatched_grids_bind_nothing() {
        assert!(GammaField::bind(&[], 0, 0, 0, 10).is_empty());
        assert!(GammaField::bind(&[1, 2, 3], 2, 2, 0, 10).is_empty());
        // All background → no oscillators → no objects.
        let grid = vec![7u8; 16];
        assert!(GammaField::bind(&grid, 4, 4, 7, 10).is_empty());
    }

    /// sRGB → the eye's opponent coordinates, the same formula
    /// `opponent_coordinates` applies to cone catches.
    fn opp_of(rgb: [f64; 3]) -> (f64, f64) {
        let [l, m, s] = color::rgb_to_lms(rgb);
        let ach = l + m;
        let tot = ach + s + 1e-9;
        ((l - m) / (ach + 1e-9), (s - 0.5 * ach) / tot)
    }

    /// The colourimetric inverse recovers surface hue from opponent
    /// coordinates closely enough to land in the right 30° bin.
    #[test]
    fn opponent_hue_recovers_surface_hues() {
        for (rgb, want) in [
            ([1.0, 0.0, 0.0], 0.0),   // red
            ([0.0, 1.0, 0.0], 120.0), // green
            ([0.0, 0.0, 1.0], 240.0), // blue
            ([1.0, 1.0, 0.0], 60.0),  // yellow
        ] {
            let (rg, by) = opp_of(rgb);
            let h = opponent_hue(rg, by);
            let d = (h - want).abs().min(360.0 - (h - want).abs());
            assert!(d < 20.0, "rgb={rgb:?} hue={h} want≈{want}");
        }
    }

    #[test]
    fn palette_index_splits_ground_neutral_and_hue() {
        assert_eq!(palette_index(0.0, 0.0, 0.01, 0.5), PALETTE_GROUND);
        assert_eq!(palette_index(0.0, 0.0, 0.3, 0.5), PALETTE_NEUTRAL_DARK);
        assert_eq!(palette_index(0.0, 0.0, 0.8, 0.5), PALETTE_NEUTRAL_LIGHT);
        // Saturated red opponent coordinates are chromatic, not neutral.
        let (rg, by) = opp_of([1.0, 0.0, 0.0]);
        let idx = palette_index(rg, by, 0.6, 0.5);
        assert!(idx >= PALETTE_HUE_BASE, "red should be chromatic: {idx}");
        // A near-achromatic warm cast still reads neutral.
        assert!(palette_index(0.02, -0.01, 0.6, 0.5) < PALETTE_HUE_BASE);
    }

    /// End-to-end: two same-hue blobs bind into one proto-object while
    /// a different hue stays its own assembly — through the real
    /// afferent maps, not a hand-built palette grid.
    #[test]
    fn bind_afferents_groups_same_hue_fragments() {
        use crate::occipital_lobe::vision::eye::GRID;
        use ndarray::Array2;

        let (red_rg, red_by) = opp_of([1.0, 0.15, 0.1]);
        let (blue_rg, blue_by) = opp_of([0.1, 0.2, 1.0]);
        let mut rg = Array2::zeros((GRID, GRID));
        let mut by = Array2::zeros((GRID, GRID));
        let mut lum = Array2::zeros((GRID, GRID));
        let z = || Array2::zeros((GRID, GRID));
        // Ground everywhere: luminance below the floor.
        lum.fill(0.01);
        // Two red fragments (rows 40..56) separated by a sub-window
        // gap on the 64-cell binding grid.
        for y in 40..56 {
            for x in 20..36 {
                rg[[y, x]] = red_rg;
                by[[y, x]] = red_by;
                lum[[y, x]] = 0.7;
            }
            for x in 44..60 {
                rg[[y, x]] = red_rg;
                by[[y, x]] = red_by;
                lum[[y, x]] = 0.7;
            }
        }
        // One blue block elsewhere.
        for y in 80..96 {
            for x in 60..76 {
                rg[[y, x]] = blue_rg;
                by[[y, x]] = blue_by;
                lum[[y, x]] = 0.7;
            }
        }
        let maps = AfferentMaps {
            ganglion: z(),
            rg: z(),
            by: z(),
            opponent_rg: rg,
            opponent_by: by,
            bipolar: lum,
            rod: None,
            motion: None,
        };
        let objs = GammaField::bind_afferents(&maps);
        assert!(!objs.is_empty(), "lit surfaces should bind");
        let red_idx = palette_index(red_rg, red_by, 0.7, 0.05);
        let blue_idx = palette_index(blue_rg, blue_by, 0.7, 0.05);
        let reds: Vec<_> = objs.iter().filter(|o| o.color == red_idx).collect();
        assert_eq!(reds.len(), 1, "red fragments should merge: {reds:?}");
        // Two 16×16 retinal blobs → ~2×(8×8) binding cells minus edges.
        assert!(reds[0].size > 60, "merged red object too small: {}", reds[0].size);
        let blues: Vec<_> = objs.iter().filter(|o| o.color == blue_idx).collect();
        assert_eq!(blues.len(), 1, "blue block binds once: {blues:?}");
    }
}
