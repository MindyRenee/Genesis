//! Color vision: cone fundamentals -> LMS -> opponent channels.
//! Port of eye/color.py — identical math and defaults.

use ndarray::{Array2, Array3};

pub const WAVELENGTHS: (f64, f64, f64) = (380.0, 781.0, 5.0); // start, stop, step

pub fn wavelength_grid() -> Vec<f64> {
    let (a, b, s) = WAVELENGTHS;
    let n = ((b - a) / s).round() as usize;
    (0..n).map(|i| a + i as f64 * s).collect()
}

fn lognormal(peak: f64, width: f64, skew: f64, wl: &[f64]) -> Vec<f64> {
    wl.iter()
        .map(|&w| {
            let x = (w.max(380.0) / peak).ln();
            (-0.5 * (x / width).powi(2)).exp() * (skew * x).exp()
        })
        .collect()
}

/// Approximate cone spectral sensitivities (Stockman-Sharpe-like).
/// Returns [L; M; S] each sampled on wl_nm, normalized to unit max.
pub fn lms_fundamentals(wl_nm: &[f64]) -> [Vec<f64>; 3] {
    let mut l = lognormal(570.0, 0.16, -0.6, wl_nm);
    let mut m = lognormal(540.0, 0.15, -0.8, wl_nm);
    let mut s: Vec<f64> = lognormal(445.0, 0.09, 0.9, wl_nm)
        .iter()
        .zip(wl_nm)
        .map(|(&v, &w)| v / (1.0 + ((w - 520.0) / 12.0).exp()))
        .collect();
    for v in [&mut l, &mut m, &mut s] {
        let mx = v.iter().cloned().fold(0.0f64, f64::max);
        for x in v.iter_mut() {
            *x /= mx;
        }
    }
    [l, m, s]
}

pub fn spectrum_to_lms(spectrum: &[f64], wl_nm: &[f64]) -> [f64; 3] {
    let f = lms_fundamentals(wl_nm);
    let dl = if wl_nm.len() > 1 {
        wl_nm[1] - wl_nm[0]
    } else {
        1.0
    };
    let mut out = [0.0; 3];
    for c in 0..3 {
        out[c] = f[c].iter().zip(spectrum).map(|(&a, &b)| a * b).sum::<f64>() * dl;
    }
    out
}

/// CIE photopic luminous efficiency V(lambda), peak ~555 nm.
pub fn photopic_vlambda(wl_nm: &[f64]) -> Vec<f64> {
    let v: Vec<f64> = wl_nm
        .iter()
        .map(|&w| {
            let x = (w.max(380.0) / 555.0).ln();
            let base = (-0.5 * (x / 0.19).powi(2)).exp() * (-0.9 * x).exp();
            base / (1.0 + (-(w - 420.0) / 8.0).exp())
        })
        .collect();
    let mx = v.iter().cloned().fold(0.0f64, f64::max);
    v.iter().map(|x| x / mx).collect()
}

/// CIE scotopic luminous efficiency V'(lambda), peak ~507 nm.
pub fn scotopic_vlambda(wl_nm: &[f64]) -> Vec<f64> {
    let v: Vec<f64> = wl_nm
        .iter()
        .map(|&w| {
            let x = (w.max(380.0) / 507.0).ln();
            let base = (-0.5 * (x / 0.17).powi(2)).exp() * (-0.7 * x).exp();
            base / (1.0 + (-(w - 400.0) / 8.0).exp())
        })
        .collect();
    let mx = v.iter().cloned().fold(0.0f64, f64::max);
    v.iter().map(|x| x / mx).collect()
}

/// Full spectral analysis: cone catches, rod catch, photopic luminance.
#[derive(Clone, Copy, Debug, Default)]
pub struct Channels {
    pub l: f64,
    pub m: f64,
    pub s: f64,
    pub rod: f64,
    pub lum: f64,
}

pub fn spectrum_channels(spectrum: &[f64], wl_nm: &[f64]) -> Channels {
    let f = lms_fundamentals(wl_nm);
    let dl = if wl_nm.len() > 1 {
        wl_nm[1] - wl_nm[0]
    } else {
        1.0
    };
    let mut out = Channels::default();
    for (c, fc) in f.iter().enumerate() {
        let v = fc.iter().zip(spectrum).map(|(&a, &b)| a * b).sum::<f64>() * dl;
        match c {
            0 => out.l = v,
            1 => out.m = v,
            _ => out.s = v,
        }
    }
    let sv = scotopic_vlambda(wl_nm);
    let pv = photopic_vlambda(wl_nm);
    out.rod = sv.iter().zip(spectrum).map(|(&a, &b)| a * b).sum::<f64>() * dl;
    out.lum = pv.iter().zip(spectrum).map(|(&a, &b)| a * b).sum::<f64>() * dl;
    out
}

// ------------------------------------------------------------- RGB path

pub const SRGB_TO_XYZ: [[f64; 3]; 3] = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
];
pub const CAT02_LMS: [[f64; 3]; 3] = [
    [0.7328, 0.4296, -0.1624],
    [-0.7036, 1.6975, 0.0061],
    [0.0030, 0.0136, 0.9834],
];

fn mat_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    let mut out = [0.0; 3];
    for i in 0..3 {
        out[i] = m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2];
    }
    out
}

pub fn srgb_to_xyz(rgb: [f64; 3]) -> [f64; 3] {
    mat_vec(&SRGB_TO_XYZ, rgb)
}

pub fn srgb_decode(rgb: [f64; 3]) -> [f64; 3] {
    rgb.map(|c| {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    })
}

pub fn xyz_to_lms(xyz: [f64; 3]) -> [f64; 3] {
    mat_vec(&CAT02_LMS, xyz)
}

pub fn rgb_to_lms(rgb: [f64; 3]) -> [f64; 3] {
    xyz_to_lms(srgb_to_xyz(srgb_decode(rgb)))
}

/// sRGB -> channel weights {L,M,S,rod,lum} consistent with spectral path.
pub fn rgb_channels(rgb: [f64; 3]) -> Channels {
    let lms = rgb_to_lms(rgb);
    let xyz = srgb_to_xyz(srgb_decode(rgb));
    let lum = xyz[1];
    let s_frac = lms[2] / lms.iter().sum::<f64>().max(1e-12);
    let rod = lum * (0.4 + 1.2 * s_frac).clamp(0.0, 1.5);
    Channels {
        l: lms[0],
        m: lms[1],
        s: lms[2],
        rod,
        lum,
    }
}

/// Achromatic channel weights for a neutral (D65-like) source at `lum`.
pub fn neutral_channels(lum: f64) -> Channels {
    let mut ch = rgb_channels([1.0, 1.0, 1.0]);
    let scale = lum / ch.lum.max(1e-12);
    ch.l *= scale;
    ch.m *= scale;
    ch.s *= scale;
    ch.rod *= scale;
    ch.lum *= scale;
    ch
}

/// Planckian locus spectrum (relative units).
pub fn blackbody_spectrum(temp_k: f64, wl_nm: &[f64]) -> Vec<f64> {
    let c1 = 3.7418e-16;
    let c2 = 1.4388e-2;
    wl_nm
        .iter()
        .map(|&w| {
            let wl = w * 1e-9;
            c1 / wl.powi(5) / ((c2 / (wl * temp_k)).exp() - 1.0)
        })
        .collect()
}

pub fn equal_energy_spectrum(wl_nm: &[f64]) -> Vec<f64> {
    vec![1.0; wl_nm.len()]
}

// -------------------------------------------------------- opponent stage

#[derive(Clone, Copy, Debug)]
pub struct Opponent {
    pub luminance: f64,
    pub red_green: f64,
    pub blue_yellow: f64,
    pub rg_reliable: bool,
    pub lms: [f64; 3],
}

pub fn opponent_channels(lms: [f64; 3]) -> Opponent {
    let [l, m, s] = lms;
    let ach = l + m;
    let total = l + m + s;
    let rg_reliable = ach > 0.05 * total.max(1e-12);
    let rg_weight = (ach / (0.3 * total).max(1e-12)).clamp(0.0, 1.0);
    Opponent {
        luminance: ach,
        red_green: (l - m) / ach.max(1e-12) * rg_weight,
        blue_yellow: (s - 0.5 * ach) / total.max(1e-12),
        rg_reliable,
        lms,
    }
}

/// Diagonal (von Kries) chromatic adaptation.
pub fn von_kries(lms: [f64; 3], white_lms: [f64; 3]) -> [f64; 3] {
    let mean = white_lms.iter().sum::<f64>() / 3.0;
    let mut out = [0.0; 3];
    for i in 0..3 {
        out[i] = lms[i] * mean / white_lms[i].max(1e-12);
    }
    out
}

/// Proper colorimetry for a webcam BGR frame -> (rg, by, lum) images.
/// bgr01: (H, W, 3) float in \[0,1\], BGR order.
pub fn image_to_opp(bgr01: &Array3<f64>) -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    let (h, w, _) = bgr01.dim();
    let mut lms_sum = [0.0f64; 3];
    // pass 1: decode to LMS per pixel, accumulate gray-world illuminant
    let mut lms_img = Array3::<f64>::zeros((h, w, 3));
    for y in 0..h {
        for x in 0..w {
            let b = bgr01[[y, x, 0]];
            let g = bgr01[[y, x, 1]];
            let r = bgr01[[y, x, 2]];
            let lin = srgb_decode([r, g, b]);
            let xyz = srgb_to_xyz(lin);
            let lms = xyz_to_lms(xyz);
            for c in 0..3 {
                lms_img[[y, x, c]] = lms[c];
                lms_sum[c] += lms[c];
            }
        }
    }
    let n = (h * w) as f64;
    let white = [lms_sum[0] / n, lms_sum[1] / n, lms_sum[2] / n];
    let wmean = white.iter().sum::<f64>() / 3.0;
    let gains = [
        wmean / white[0].max(1e-9),
        wmean / white[1].max(1e-9),
        wmean / white[2].max(1e-9),
    ];
    let eps = 1e-6;
    let mut rg = Array2::zeros((h, w));
    let mut by = Array2::zeros((h, w));
    let mut lum = Array2::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            let l = lms_img[[y, x, 0]] * gains[0];
            let m = lms_img[[y, x, 1]] * gains[1];
            let s = lms_img[[y, x, 2]] * gains[2];
            let ach = l + m;
            let tot = ach + s + eps;
            rg[[y, x]] = (l - m) / (ach + eps);
            by[[y, x]] = (s - 0.5 * ach) / tot;
            lum[[y, x]] = ach;
        }
    }
    (rg, by, lum)
}

/// Full chain: sRGB -> LMS -> (optional von Kries) -> opponent coords.
pub fn perceived_color(rgb: [f64; 3], illuminant_rgb: [f64; 3]) -> Opponent {
    let lms = rgb_to_lms(rgb);
    let lms_w = rgb_to_lms(illuminant_rgb);
    opponent_channels(von_kries(lms, lms_w))
}

