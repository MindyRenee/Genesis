//! Illumination — decomposing retinal radiance into light and surface.
//!
//! Port of the retired Python illumination model, same math and
//! thresholds. The receptors only receive radiance
//! ``I = ρ·E`` — surface reflectance times illumination, multiplied
//! together. Everything downstream wants them separated: colour
//! names belong to surfaces (ρ), light reports belong to the
//! illuminant (E), and a shadow is exactly the place where luminance
//! drops while reflectance and chromaticity say the surface didn't
//! change.
//!
//! The split is the retinal/LGN computation scaled to the field —
//! center-surround contrast: a low-pass luminance map is the
//! illuminant estimate (Land's Retinex), and dividing it out leaves
//! reflectance:
//!
//! ```text
//! log I = log ρ + log E      E = low-pass(L),   ρ = L / E
//! ```
//!
//! From the split:
//!
//! - **Illuminant chromaticity** — the mean colour of the well-lit
//!   field, voted first by its near-achromatic surfaces. A von Kries
//!   diagonal gain maps it toward neutral at partial strength
//!   (chromatic adaptation is never complete) and yields the
//!   adapted frame every cortical stage sees — colour constancy,
//!   computed the way the retina computes it.
//!
//! - **Light direction** — the illuminant map's gradient: the bright
//!   side of the *light field*, not of the surface colours.
//!
//! - **Shadows** — a shadowed lit surface is dark in ``I`` while its
//!   reflectance and chromatic direction stay consistent with the
//!   illuminant-lit field. Up to the monocular limit: a matte black
//!   surface under white light is chromatically identical to a white
//!   wall in deep shadow; what is reported is the shadow-*candidate*
//!   share of the field.

use ndarray::Array2;

use crate::occipital_lobe::percept::name_color;
use crate::occipital_lobe::vision::image;

/// The illuminant varies slowly across the field — the estimate is a
/// low-pass luminance map at a fraction of the frame diagonal, the
/// same assumption retinal center-surround makes at smaller scale.
const ILLUMINANT_SIGMA_DIV: f64 = 12.0;

/// Chromatic adaptation is partial in the living eye; the gain
/// blends toward full von Kries, never past it, and saturates.
const ADAPT_STRENGTH: f64 = 0.8;
const GAIN_LO: f64 = 0.5;
const GAIN_HI: f64 = 2.0;

/// Only a near-achromatic surface shows the light's colour plainly.
const NEUTRAL_CHROMA_TOL: f64 = 0.12;
const MIN_NEUTRAL_LIT_PX: usize = 32;

/// Confidence in the estimate is the share of the lit field whose
/// chromaticity actually agrees with it.
const AGREE_CHROMA_TOL: f64 = 0.10;

/// Shadows exist only where there is light to cast them.
const LIT_LUMA: f64 = 0.5;
const MIN_LIT_FRACTION: f64 = 0.10;
const SHADOW_LUMA: f64 = 0.45;
const SHADOW_MIN_REFLECTANCE: f64 = 0.55;
const SHADOW_CHROMA_TOL: f64 = 0.30;
const MIN_SHADOW_FRACTION: f64 = 0.02;

const EPS: f64 = 1e-3;

/// The illuminant is a low-frequency estimate — the light field
/// varies slowly compared to surface detail. Analysing at most this
/// width keeps the low-pass kernel small; every output (illuminant
/// chromaticity, light direction, shadow share) is resolution-free.
const MAX_ANALYSIS_DIM: usize = 256;

/// Bilinear-downsample an RGB24 frame to at most MAX_ANALYSIS_DIM on
/// its long edge. Returns (rgb24, w, h).
fn downsample_rgb24(rgb24: &[u8], w: usize, h: usize) -> (Vec<u8>, usize, usize) {
    let long = w.max(h);
    if long <= MAX_ANALYSIS_DIM {
        return (rgb24.to_vec(), w, h);
    }
    let scale = MAX_ANALYSIS_DIM as f64 / long as f64;
    let nw = ((w as f64 * scale).round() as usize).max(1);
    let nh = ((h as f64 * scale).round() as usize).max(1);
    let mut out = vec![0u8; nw * nh * 3];
    for y in 0..nh {
        for x in 0..nw {
            // Source coordinate of the output pixel centre.
            let sy = ((y as f64 + 0.5) / scale - 0.5).clamp(0.0, (h - 1) as f64);
            let sx = ((x as f64 + 0.5) / scale - 0.5).clamp(0.0, (w - 1) as f64);
            let y0 = sy.floor() as usize;
            let x0 = sx.floor() as usize;
            let y1 = (y0 + 1).min(h - 1);
            let x1 = (x0 + 1).min(w - 1);
            let fy = sy - y0 as f64;
            let fx = sx - x0 as f64;
            for c in 0..3 {
                let i00 = (y0 * w + x0) * 3 + c;
                let i01 = (y0 * w + x1) * 3 + c;
                let i10 = (y1 * w + x0) * 3 + c;
                let i11 = (y1 * w + x1) * 3 + c;
                let v = (1.0 - fy)
                    * ((1.0 - fx) * f64::from(rgb24[i00]) + fx * f64::from(rgb24[i01]))
                    + fy * ((1.0 - fx) * f64::from(rgb24[i10]) + fx * f64::from(rgb24[i11]));
                out[(y * nw + x) * 3 + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    (out, nw, nh)
}

/// One frame's illuminant/reflectance decomposition.
///
/// `adapted_rgb24` is the chromatic-adapted retinal image at
/// analysis resolution (≤ [`MAX_ANALYSIS_DIM`] on the long edge) —
/// what cortex should analyse. `illuminant` is the estimated light's
/// normalized chromaticity; `illuminant_name` its colour name.
/// `light_direction` is the illuminant gradient's azimuth
/// ("left" | "right" | "above" | "below" | ""), `light_vector` its
/// raw (gx, gy). `shadow_*` carry the shadow-candidate share of the
/// field and where its mass sits.
pub struct Illumination {
    pub adapted_rgb24: Vec<u8>,
    pub adapted_width: usize,
    pub adapted_height: usize,
    pub illuminant: [f64; 3],
    pub illuminant_name: String,
    pub light_direction: String,
    pub light_vector: (f64, f64),
    pub shadow_fraction: f64,
    pub shadow_direction: String,
    pub confidence: f64,
}

/// Rec.601 luminance in [0, 1], as a flat row-major map.
fn luma(rgb24: &[u8], w: usize, h: usize) -> Array2<f64> {
    let mut out = Array2::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            let r = f64::from(rgb24[i]) / 255.0;
            let g = f64::from(rgb24[i + 1]) / 255.0;
            let b = f64::from(rgb24[i + 2]) / 255.0;
            out[[y, x]] = r * 0.299 + g * 0.587 + b * 0.114;
        }
    }
    out
}

/// Per-pixel normalized colour direction — rgb / (r+g+b), the
/// component illumination scales uniformly and surface hue keeps.
fn chroma_at(rgb24: &[u8], i: usize) -> [f64; 3] {
    let s = (f64::from(rgb24[i]) + f64::from(rgb24[i + 1]) + f64::from(rgb24[i + 2])) / 255.0 + EPS;
    [
        f64::from(rgb24[i]) / 255.0 / s,
        f64::from(rgb24[i + 1]) / 255.0 / s,
        f64::from(rgb24[i + 2]) / 255.0 / s,
    ]
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
    }
}

/// Softsign saturation on the adaptation gain — compressive
/// nonlinearity approaching the bound asymptotically, so a
/// pathological illuminant estimate cannot invert the frame.
fn saturate_gain(gains: [f64; 3]) -> [f64; 3] {
    let mut out = [0.0; 3];
    for (i, &g) in gains.iter().enumerate() {
        let d = g - 1.0;
        out[i] = 1.0 + d / (1.0 + d.abs());
    }
    out
}

/// Mean chromaticity of the well-lit field, normalized to sum 1,
/// and the lit-field agreement share that trusts it.
///
/// The light is estimated where it is strongest — the top quartile
/// of the illuminant map — so dark surfaces don't drag the estimate.
/// Within that lit set, near-achromatic pixels vote first.
fn estimate_illuminant(rgb24: &[u8], w: usize, h: usize, e_map: &Array2<f64>) -> ([f64; 3], f64) {
    let mut flat: Vec<f64> = e_map.iter().cloned().collect();
    flat.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let thresh = quantile(&flat, 0.75);

    // Lit set: top quartile of the illuminant map (or everything
    // when the map is degenerate).
    let mut lit_idx: Vec<usize> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if e_map[[y, x]] >= thresh.max(EPS) {
                lit_idx.push((y * w + x) * 3);
            }
        }
    }
    if lit_idx.is_empty() {
        for i in (0..w * h * 3).step_by(3) {
            lit_idx.push(i);
        }
    }

    // Chromaticities of the lit pixels.
    let chromas: Vec<[f64; 3]> = lit_idx.iter().map(|&i| chroma_at(rgb24, i)).collect();
    let neutral: Vec<bool> = chromas
        .iter()
        .map(|c| {
            (c[0] - 1.0 / 3.0).abs() + (c[1] - 1.0 / 3.0).abs() + (c[2] - 1.0 / 3.0).abs()
                < NEUTRAL_CHROMA_TOL
        })
        .collect();
    let n_neutral = neutral.iter().filter(|&&b| b).count();
    let voters: Vec<usize> = if n_neutral >= MIN_NEUTRAL_LIT_PX {
        (0..lit_idx.len()).filter(|&i| neutral[i]).collect()
    } else {
        (0..lit_idx.len()).collect()
    };

    let mut mean_rgb = [0.0f64; 3];
    for &vi in &voters {
        let i = lit_idx[vi];
        for c in 0..3 {
            mean_rgb[c] += f64::from(rgb24[i + c]) / 255.0;
        }
    }
    let nv = voters.len().max(1) as f64;
    for c in mean_rgb.iter_mut() {
        *c /= nv;
    }
    let total: f64 = mean_rgb.iter().sum();
    if total < EPS {
        return ([1.0 / 3.0; 3], 1.0);
    }
    let illuminant = [
        mean_rgb[0] / total,
        mean_rgb[1] / total,
        mean_rgb[2] / total,
    ];

    // Agreement: share of the lit field whose chromaticity matches
    // the estimate — the confidence the adaptation scales by.
    let agree = chromas
        .iter()
        .filter(|c| {
            (c[0] - illuminant[0]).abs()
                + (c[1] - illuminant[1]).abs()
                + (c[2] - illuminant[2]).abs()
                < AGREE_CHROMA_TOL
        })
        .count() as f64
        / chromas.len().max(1) as f64;
    (illuminant, agree)
}

/// Partial-strength von Kries adaptation — per-channel gain that
/// maps the illuminant toward neutral while preserving its luma.
fn von_kries(rgb24: &[u8], illuminant: [f64; 3], confidence: f64) -> Vec<u8> {
    let luma_ill = illuminant[0] * 0.299 + illuminant[1] * 0.587 + illuminant[2] * 0.114;
    let mut gains = [0.0; 3];
    for c in 0..3 {
        gains[c] = luma_ill / illuminant[c].max(EPS);
    }
    for g in gains.iter_mut() {
        *g = 1.0 + ADAPT_STRENGTH * confidence * (*g - 1.0);
    }
    let gains = saturate_gain(gains);
    // Clamp into the documented gain bounds.
    let gains = [
        gains[0].clamp(GAIN_LO, GAIN_HI),
        gains[1].clamp(GAIN_LO, GAIN_HI),
        gains[2].clamp(GAIN_LO, GAIN_HI),
    ];
    rgb24
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let c = i % 3;
            (f64::from(v) * gains[c]).round().clamp(0.0, 255.0) as u8
        })
        .collect()
}

/// Azimuth of the illuminant gradient — the bright side of the
/// light field is the side the light arrives from.
fn light_direction(e_map: &Array2<f64>) -> (String, (f64, f64)) {
    let (h, w) = e_map.dim();
    if w < 3 || h < 3 {
        return (String::new(), (0.0, 0.0));
    }
    let third_x = w / 3;
    let third_y = h / 2;
    let mut left = 0.0;
    let mut right = 0.0;
    let mut top = 0.0;
    let mut bottom = 0.0;
    let mut nl = 0usize;
    let mut nr = 0usize;
    let mut nt = 0usize;
    let mut nb = 0usize;
    for y in 0..h {
        for x in 0..w {
            let v = e_map[[y, x]];
            if x < third_x {
                left += v;
                nl += 1;
            }
            if x >= 2 * third_x {
                right += v;
                nr += 1;
            }
            if y < third_y {
                top += v;
                nt += 1;
            } else {
                bottom += v;
                nb += 1;
            }
        }
    }
    let gx = right / nr.max(1) as f64 - left / nl.max(1) as f64;
    let gy = bottom / nb.max(1) as f64 - top / nt.max(1) as f64;
    let dir = if gx.abs().max(gy.abs()) < 0.05 {
        ""
    } else if gx.abs() >= gy.abs() {
        if gx > 0.0 { "right" } else { "left" }
    } else if gy > 0.0 {
        "below"
    } else {
        "above"
    };
    (dir.to_string(), (gx, gy))
}

/// Field share reading as shadow, and where its mass sits.
fn shadows(
    rgb24: &[u8],
    w: usize,
    h: usize,
    luma_map: &Array2<f64>,
    reflectance: &Array2<f64>,
) -> (f64, String) {
    // Lit chromaticity — the reference the shadow candidate must keep.
    let mut lit_chroma = [0.0f64; 3];
    let mut n_lit = 0usize;
    let mut lit_count = 0usize;
    let mut total = 0usize;
    for y in 0..h {
        for x in 0..w {
            total += 1;
            if luma_map[[y, x]] > LIT_LUMA {
                lit_count += 1;
                let c = chroma_at(rgb24, (y * w + x) * 3);
                for k in 0..3 {
                    lit_chroma[k] += c[k];
                }
                n_lit += 1;
            }
        }
    }
    if (lit_count as f64 / total.max(1) as f64) < MIN_LIT_FRACTION || n_lit == 0 {
        return (0.0, String::new());
    }
    for c in lit_chroma.iter_mut() {
        *c /= n_lit as f64;
    }

    let mut mask_total = 0usize;
    let mut mask_x_sum = 0.0;
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            let c = chroma_at(rgb24, i);
            let chroma_dist = (c[0] - lit_chroma[0]).abs()
                + (c[1] - lit_chroma[1]).abs()
                + (c[2] - lit_chroma[2]).abs();
            let is_shadow = luma_map[[y, x]] < SHADOW_LUMA
                && reflectance[[y, x]] > SHADOW_MIN_REFLECTANCE
                && chroma_dist < SHADOW_CHROMA_TOL;
            if is_shadow {
                mask_total += 1;
                mask_x_sum += x as f64;
            }
        }
    }
    let fraction = mask_total as f64 / total.max(1) as f64;
    if fraction < MIN_SHADOW_FRACTION {
        return (0.0, String::new());
    }
    let centroid_x = mask_x_sum / mask_total.max(1) as f64;
    let direction = if centroid_x < w as f64 / 3.0 {
        "left"
    } else if centroid_x < 2.0 * w as f64 / 3.0 {
        "center"
    } else {
        "right"
    };
    (fraction, direction.to_string())
}

/// Decompose one retinal frame into light and surface.
///
/// Runs after the eye's optics and before every cortical stage:
/// colour analysis, recognition, and the dorsal stream all see the
/// chromatic-adapted image — the one colour constancy produces.
pub fn analyze_rgb24(rgb24: &[u8], width: usize, height: usize) -> Illumination {
    if width == 0 || height == 0 || rgb24.len() < width * height * 3 {
        return Illumination {
            adapted_rgb24: rgb24.to_vec(),
            adapted_width: width,
            adapted_height: height,
            illuminant: [1.0 / 3.0; 3],
            illuminant_name: "gray".into(),
            light_direction: String::new(),
            light_vector: (0.0, 0.0),
            shadow_fraction: 0.0,
            shadow_direction: String::new(),
            confidence: 0.0,
        };
    }
    // The Retinex split is a low-frequency computation — run it on a
    // bounded frame so the illuminant blur stays cheap at any input
    // resolution. `adapted_rgb24` comes back at analysis resolution.
    let (rgb, w, h) = downsample_rgb24(rgb24, width, height);
    let rgb24 = rgb.as_slice();

    let luma_map = luma(rgb24, w, h);
    let sigma = w.max(h) as f64 / ILLUMINANT_SIGMA_DIV;
    // The illuminant is the lowest-frequency component in the frame —
    // blur it on a coarse grid (sigma scales with the reduction) and
    // upsample. At analysis resolution the ±4σ kernel is ~170 taps
    // wide; on a 64px grid the same physical blur is ~43.
    let blur_long = 64usize.min(w.max(h));
    let bs = blur_long as f64 / w.max(h) as f64;
    let (bw, bh) = (
        ((w as f64 * bs).round() as usize).max(1),
        ((h as f64 * bs).round() as usize).max(1),
    );
    let coarse = (bw, bh) != (w, h);
    let luma_small = if coarse {
        image::resize_bilinear(&luma_map, bh, bw)
    } else {
        luma_map.clone()
    };
    let e_small = image::gaussian_filter(&luma_small, sigma * bs);
    let e_map = if coarse {
        image::resize_bilinear(&e_small, h, w)
    } else {
        e_small
    };
    let mut reflectance = Array2::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            reflectance[[y, x]] = luma_map[[y, x]] / (e_map[[y, x]] + EPS);
        }
    }

    let (illuminant, confidence) = estimate_illuminant(rgb24, w, h, &e_map);
    let adapted = von_kries(rgb24, illuminant, confidence);
    let (direction, vector) = light_direction(&e_map);
    let (shadow_fraction, shadow_direction) = shadows(rgb24, w, h, &luma_map, &reflectance);

    Illumination {
        adapted_rgb24: adapted,
        adapted_width: w,
        adapted_height: h,
        illuminant,
        illuminant_name: illuminant_name(illuminant),
        light_direction: direction,
        light_vector: vector,
        shadow_fraction,
        shadow_direction,
        confidence,
    }
}

/// Name the light's colour — "warm light" is illuminant data.
fn illuminant_name(illuminant: [f64; 3]) -> String {
    let [r, g, b] = illuminant;
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    let hue = if d < EPS {
        0.0
    } else if mx == r {
        (60.0 * ((g - b) / d)).rem_euclid(360.0)
    } else if mx == g {
        60.0 * ((b - r) / d) + 120.0
    } else {
        60.0 * ((r - g) / d) + 240.0
    };
    let sat = if mx > EPS { d / mx } else { 0.0 };
    name_color(hue, sat, mx)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_frame(w: usize, h: usize, rgb: [u8; 3]) -> Vec<u8> {
        let mut v = Vec::with_capacity(w * h * 3);
        for _ in 0..w * h {
            v.extend_from_slice(&rgb);
        }
        v
    }

    #[test]
    fn neutral_field_reports_neutral_light() {
        // A flat mid-gray field: no illuminant cast, no shadows.
        let f = solid_frame(64, 64, [128, 128, 128]);
        let ill = analyze_rgb24(&f, 64, 64);
        for c in ill.illuminant {
            assert!(
                (c - 1.0 / 3.0).abs() < 0.05,
                "illuminant={:?}",
                ill.illuminant
            );
        }
        assert_eq!(ill.shadow_fraction, 0.0);
        assert!(ill.adapted_rgb24.len() == 64 * 64 * 3);
    }

    #[test]
    fn warm_cast_is_named_and_partially_adapted() {
        // Same surface under a warm (red-shifted) illuminant.
        let f = solid_frame(64, 64, [220, 170, 120]);
        let ill = analyze_rgb24(&f, 64, 64);
        assert!(
            matches!(
                ill.illuminant_name.as_str(),
                "orange" | "red" | "yellow" | "brown"
            ),
            "illuminant_name={}",
            ill.illuminant_name
        );
        // Partial adaptation: the adapted frame is less red-heavy
        // than the raw one but not fully neutralized.
        let raw_r = f[0] as f64 / 255.0;
        let ad_r = ill.adapted_rgb24[0] as f64 / 255.0;
        assert!(ad_r <= raw_r + 1e-6, "adapted should not increase red");
    }

    #[test]
    fn tiny_frame_reports_no_light_direction() {
        // Below the 3-px minimum the thirds degenerate — no direction.
        let f = solid_frame(2, 2, [200, 100, 50]);
        let ill = analyze_rgb24(&f, 2, 2);
        assert_eq!(ill.light_direction, "");
        assert_eq!(ill.light_vector, (0.0, 0.0));
    }

    #[test]
    fn large_frame_is_bounded() {
        // The analysis must downsample — a 1280×720 frame analyses at
        // ≤256 on the long edge.
        let f = solid_frame(1280, 720, [100, 120, 140]);
        let ill = analyze_rgb24(&f, 1280, 720);
        assert!(ill.adapted_rgb24.len() <= 256 * 256 * 3);
        assert_eq!(
            ill.adapted_rgb24.len(),
            ill.adapted_width * ill.adapted_height * 3
        );
        assert!(!ill.illuminant_name.is_empty());
    }
}
