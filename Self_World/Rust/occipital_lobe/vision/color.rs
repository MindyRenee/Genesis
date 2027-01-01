//! Color vision: measured cone fundamentals, CIE photopic/scotopic
//! luminous efficiency, and opponent channels.

use ndarray::{Array2, Array3};

use crate::outer_world::art::color as pigment;

pub const WAVELENGTHS: (f64, f64, f64) = (380.0, 781.0, 5.0); // start, stop, step

/// Wavelength grid.
pub fn wavelength_grid() -> Vec<f64> {
    let (a, b, s) = WAVELENGTHS;
    let n = ((b - a) / s).ceil() as usize;
    (0..n).map(|i| a + i as f64 * s).collect()
}

// CIE 2015 2-degree colour-matching functions, 380-785 nm in 5 nm steps.
// Columns are wavelength, x-bar, y-bar (= V(lambda)), z-bar.
const CIE_2015_XYZ_2DEG_5NM: [(f64, f64, f64, f64); 82] = [
    (380.0, 0.0, 0.0, 0.0),
    (385.0, 0.0, 0.0, 0.0),
    (390.0, 0.00377, 0.000415, 0.0185),
    (395.0, 0.00938, 0.00106, 0.0461),
    (400.0, 0.0221, 0.00245, 0.11),
    (405.0, 0.0474, 0.00497, 0.237),
    (410.0, 0.0895, 0.00908, 0.451),
    (415.0, 0.145, 0.0143, 0.738),
    (420.0, 0.204, 0.0203, 1.05),
    (425.0, 0.249, 0.0261, 1.31),
    (430.0, 0.292, 0.0332, 1.55),
    (435.0, 0.323, 0.0416, 1.75),
    (440.0, 0.348, 0.0503, 1.92),
    (445.0, 0.342, 0.0574, 1.92),
    (450.0, 0.322, 0.0647, 1.85),
    (455.0, 0.283, 0.0724, 1.66),
    (460.0, 0.249, 0.0851, 1.52),
    (465.0, 0.222, 0.106, 1.43),
    (470.0, 0.181, 0.13, 1.25),
    (475.0, 0.129, 0.154, 0.999),
    (480.0, 0.0818, 0.179, 0.755),
    (485.0, 0.046, 0.206, 0.562),
    (490.0, 0.0208, 0.238, 0.41),
    (495.0, 0.0071, 0.285, 0.311),
    (500.0, 0.00246, 0.348, 0.238),
    (505.0, 0.00365, 0.428, 0.172),
    (510.0, 0.0156, 0.52, 0.118),
    (515.0, 0.0432, 0.621, 0.0828),
    (520.0, 0.0796, 0.718, 0.0565),
    (525.0, 0.127, 0.795, 0.0375),
    (530.0, 0.182, 0.858, 0.0244),
    (535.0, 0.241, 0.907, 0.0157),
    (540.0, 0.31, 0.954, 0.00985),
    (545.0, 0.38, 0.981, 0.00613),
    (550.0, 0.449, 0.989, 0.00379),
    (555.0, 0.528, 0.999, 0.00233),
    (560.0, 0.613, 0.997, 0.00143),
    (565.0, 0.702, 0.99, 0.000882),
    (570.0, 0.797, 0.973, 0.000545),
    (575.0, 0.885, 0.942, 0.000339),
    (580.0, 0.964, 0.896, 0.000212),
    (585.0, 1.05, 0.859, 0.000134),
    (590.0, 1.11, 0.812, 8.49e-05),
    (595.0, 1.14, 0.754, 5.46e-05),
    (600.0, 1.15, 0.692, 3.55e-05),
    (605.0, 1.13, 0.627, 2.33e-05),
    (610.0, 1.08, 0.558, 1.55e-05),
    (615.0, 1.01, 0.49, 1.05e-05),
    (620.0, 0.914, 0.423, 0.0),
    (625.0, 0.814, 0.361, 0.0),
    (630.0, 0.692, 0.298, 0.0),
    (635.0, 0.576, 0.242, 0.0),
    (640.0, 0.473, 0.194, 0.0),
    (645.0, 0.384, 0.155, 0.0),
    (650.0, 0.3, 0.119, 0.0),
    (655.0, 0.228, 0.0898, 0.0),
    (660.0, 0.171, 0.0667, 0.0),
    (665.0, 0.126, 0.049, 0.0),
    (670.0, 0.0922, 0.0356, 0.0),
    (675.0, 0.0664, 0.0255, 0.0),
    (680.0, 0.0471, 0.0181, 0.0),
    (685.0, 0.0329, 0.0126, 0.0),
    (690.0, 0.0226, 0.00866, 0.0),
    (695.0, 0.0158, 0.00603, 0.0),
    (700.0, 0.011, 0.0042, 0.0),
    (705.0, 0.00761, 0.00291, 0.0),
    (710.0, 0.00521, 0.002, 0.0),
    (715.0, 0.00357, 0.00137, 0.0),
    (720.0, 0.00246, 0.000945, 0.0),
    (725.0, 0.0017, 0.000654, 0.0),
    (730.0, 0.00119, 0.000456, 0.0),
    (735.0, 0.000827, 0.000318, 0.0),
    (740.0, 0.000576, 0.000222, 0.0),
    (745.0, 0.000406, 0.000157, 0.0),
    (750.0, 0.000286, 0.00011, 0.0),
    (755.0, 0.000202, 7.83e-05, 0.0),
    (760.0, 0.000144, 5.58e-05, 0.0),
    (765.0, 0.000102, 3.98e-05, 0.0),
    (770.0, 7.35e-05, 2.86e-05, 0.0),
    (775.0, 5.26e-05, 2.05e-05, 0.0),
    (780.0, 3.81e-05, 1.49e-05, 0.0),
    (785.0, 2.76e-05, 1.08e-05, 0.0),
];

// Stockman & Sharpe (1999/2000) 2-degree cone fundamentals, 380-785 nm in
// 5 nm steps. Columns are wavelength, L, M, S.
const LMS_STOCKMAN_SHARPE_2DEG_5NM: [(f64, f64, f64, f64); 82] = [
    (380.0, 0.0, 0.0, 0.0),
    (385.0, 0.0, 0.0, 0.0),
    (390.0, 0.000415003, 0.000368349, 0.00954729),
    (395.0, 0.00105192, 0.000958658, 0.023825),
    (400.0, 0.00240836, 0.00226991, 0.0566498),
    (405.0, 0.00483339, 0.0047001, 0.122451),
    (410.0, 0.00872127, 0.00879369, 0.233008),
    (415.0, 0.0133837, 0.0145277, 0.381363),
    (420.0, 0.018448, 0.0216649, 0.543618),
    (425.0, 0.0229317, 0.0295714, 0.674474),
    (430.0, 0.0281877, 0.0394566, 0.802555),
    (435.0, 0.0341054, 0.0518199, 0.903573),
    (440.0, 0.0402563, 0.0647782, 0.99102),
    (445.0, 0.044938, 0.0758812, 0.991515),
    (450.0, 0.0498639, 0.0870524, 0.955393),
    (455.0, 0.0553418, 0.0981934, 0.86024),
    (460.0, 0.0647164, 0.116272, 0.786704),
    (465.0, 0.0806894, 0.144541, 0.738268),
    (470.0, 0.0994755, 0.175893, 0.646359),
    (475.0, 0.118802, 0.205398, 0.516411),
    (480.0, 0.140145, 0.235754, 0.390333),
    (485.0, 0.163952, 0.268063, 0.290322),
    (490.0, 0.191556, 0.30363, 0.211867),
    (495.0, 0.232926, 0.357061, 0.160526),
    (500.0, 0.288959, 0.427764, 0.122839),
    (505.0, 0.359716, 0.515587, 0.0888965),
    (510.0, 0.443683, 0.61552, 0.060821),
    (515.0, 0.536494, 0.719154, 0.0428123),
    (520.0, 0.628561, 0.81661, 0.0292033),
    (525.0, 0.70472, 0.88555, 0.0193912),
    (530.0, 0.77063, 0.935687, 0.0126013),
    (535.0, 0.825711, 0.968858, 0.00809453),
    (540.0, 0.881011, 0.995217, 0.005089),
    (545.0, 0.919067, 0.997193, 0.00316893),
    (550.0, 0.940198, 0.977193, 0.00195896),
    (555.0, 0.965733, 0.956583, 0.00120277),
    (560.0, 0.981445, 0.91775, 0.000740174),
    (565.0, 0.994486, 0.873205, 0.000455979),
    (570.0, 0.999993, 0.813509, 0.0002818),
    (575.0, 0.99231, 0.740291, 0.000175039),
    (580.0, 0.969429, 0.653274, 0.000109454),
    (585.0, 0.955602, 0.572597, 6.89991e-05),
    (590.0, 0.927673, 0.492599, 4.39024e-05),
    (595.0, 0.885969, 0.411246, 2.82228e-05),
    (600.0, 0.833982, 0.334429, 1.83459e-05),
    (605.0, 0.775103, 0.264872, 1.20667e-05),
    (610.0, 0.705713, 0.205273, 8.03488e-06),
    (615.0, 0.630773, 0.156243, 5.41843e-06),
    (620.0, 0.554224, 0.116641, 0.0),
    (625.0, 0.479941, 0.0855872, 0.0),
    (630.0, 0.400711, 0.062112, 0.0),
    (635.0, 0.327864, 0.0444879, 0.0),
    (640.0, 0.265784, 0.0314282, 0.0),
    (645.0, 0.213284, 0.0218037, 0.0),
    (650.0, 0.165141, 0.015448, 0.0),
    (655.0, 0.124749, 0.010712, 0.0),
    (660.0, 0.0930085, 0.00730255, 0.0),
    (665.0, 0.06851, 0.00497179, 0.0),
    (670.0, 0.0498661, 0.00343667, 0.0),
    (675.0, 0.0358233, 0.00237617, 0.0),
    (680.0, 0.025379, 0.00163734, 0.0),
    (685.0, 0.0177201, 0.00112128, 0.0),
    (690.0, 0.0121701, 0.000761051, 0.0),
    (695.0, 0.0084717, 0.000525457, 0.0),
    (700.0, 0.00589749, 0.000365317, 0.0),
    (705.0, 0.00409129, 0.000253417, 0.0),
    (710.0, 0.00280447, 0.000174402, 0.0),
    (715.0, 0.00192058, 0.000120608, 0.0),
    (720.0, 0.00132687, 8.41716e-05, 0.0),
    (725.0, 0.000917777, 5.89349e-05, 0.0),
    (730.0, 0.000639373, 4.16049e-05, 0.0),
    (735.0, 0.000446035, 2.94354e-05, 0.0),
    (740.0, 0.000310869, 2.0886e-05, 0.0),
    (745.0, 0.000219329, 1.50458e-05, 0.0),
    (750.0, 0.000154549, 1.082e-05, 0.0),
    (755.0, 0.000109508, 7.82271e-06, 0.0),
    (760.0, 7.79912e-05, 5.69093e-06, 0.0),
    (765.0, 5.56264e-05, 4.13998e-06, 0.0),
    (770.0, 3.99295e-05, 3.02683e-06, 0.0),
    (775.0, 2.86163e-05, 2.211e-06, 0.0),
    (780.0, 2.07321e-05, 1.63433e-06, 0.0),
    (785.0, 1.50432e-05, 1.21054e-06, 0.0),
];

// CIE 1951 scotopic luminous efficiency V'(lambda), 380-780 nm in 5 nm
// steps, peak 1.0 at 507 nm.
const SCOTOPIC_V_PRIME_5NM: [f64; 81] = [
    5.89e-4, 1.108e-3, 2.209e-3, 4.53e-3, 9.29e-3, 1.852e-2, 3.484e-2, 6.04e-2, 9.66e-2, 0.1436,
    0.1998, 0.2625, 0.3281, 0.3931, 0.455, 0.513, 0.567, 0.62, 0.676, 0.734, 0.793, 0.851, 0.904,
    0.949, 0.982, 0.998, 0.997, 0.975, 0.935, 0.88, 0.811, 0.733, 0.65, 0.564, 0.481, 0.402,
    0.3288, 0.2639, 0.2076, 0.1602, 0.1212, 8.99e-2, 6.55e-2, 4.69e-2, 3.315e-2, 2.312e-2,
    1.593e-2, 1.088e-2, 7.37e-3, 4.97e-3, 3.335e-3, 2.235e-3, 1.497e-3, 1.005e-3, 6.77e-4, 4.59e-4,
    3.129e-4, 2.146e-4, 1.48e-4, 1.026e-4, 7.15e-5, 5.01e-5, 3.533e-5, 2.501e-5, 1.78e-5, 1.273e-5,
    9.14e-6, 6.6e-6, 4.78e-6, 3.482e-6, 2.546e-6, 1.87e-6, 1.379e-6, 1.022e-6, 7.6e-7, 5.67e-7,
    4.25e-7, 3.2e-7, 2.41e-7, 1.83e-7, 1.39e-7,
];

const TABLE_START_NM: f64 = 380.0;
const TABLE_STEP_NM: f64 = 5.0;

fn interp_spectral_table(table: &[(f64, f64, f64, f64)], nm: f64) -> (f64, f64, f64) {
    let first = table[0];
    let last = table[table.len() - 1];
    if nm <= first.0 {
        return (first.1, first.2, first.3);
    }
    if nm >= last.0 {
        return (last.1, last.2, last.3);
    }
    let mut i = 0;
    while table[i + 1].0 < nm {
        i += 1;
    }
    let (w0, a0, b0, c0) = table[i];
    let (w1, a1, b1, c1) = table[i + 1];
    let t = (nm - w0) / (w1 - w0);
    (a0 + t * (a1 - a0), b0 + t * (b1 - b0), c0 + t * (c1 - c0))
}

fn interp_v_prime(nm: f64) -> f64 {
    let x = (nm - TABLE_START_NM) / TABLE_STEP_NM;
    let last = (SCOTOPIC_V_PRIME_5NM.len() - 1) as f64;
    if !(0.0..=last).contains(&x) {
        return 0.0;
    }
    let i = (x.floor() as usize).min(SCOTOPIC_V_PRIME_5NM.len() - 2);
    let t = x - i as f64;
    SCOTOPIC_V_PRIME_5NM[i] + t * (SCOTOPIC_V_PRIME_5NM[i + 1] - SCOTOPIC_V_PRIME_5NM[i])
}

/// Cone spectral sensitivities (Stockman-Sharpe 2-degree fundamentals).
/// Returns [L; M; S] each sampled on wl_nm.
pub fn lms_fundamentals(wl_nm: &[f64]) -> [Vec<f64>; 3] {
    let mut l = Vec::with_capacity(wl_nm.len());
    let mut m = Vec::with_capacity(wl_nm.len());
    let mut s = Vec::with_capacity(wl_nm.len());
    for &w in wl_nm {
        let (l_, m_, s_) = interp_spectral_table(&LMS_STOCKMAN_SHARPE_2DEG_5NM, w);
        l.push(l_);
        m.push(m_);
        s.push(s_);
    }
    [l, m, s]
}

/// Spectrum to lms.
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

/// CIE photopic luminous efficiency V(lambda), the y-bar colour-matching
/// function, peak 1.0 at 555 nm.
pub fn photopic_vlambda(wl_nm: &[f64]) -> Vec<f64> {
    wl_nm
        .iter()
        .map(|&w| interp_spectral_table(&CIE_2015_XYZ_2DEG_5NM, w).1)
        .collect()
}

/// CIE scotopic luminous efficiency V'(lambda), peak 1.0 at 507 nm.
pub fn scotopic_vlambda(wl_nm: &[f64]) -> Vec<f64> {
    wl_nm.iter().map(|&w| interp_v_prime(w)).collect()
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

/// Spectrum channels.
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
/// Inverse of [`CAT02_LMS`] — CAT02 LMS back to CIE XYZ (D65).
/// Computed as the exact inverse of the rounded forward matrix above
/// (the published CAT02 inverse pairs with a more precise forward
/// matrix and mis-recovers blues by ~30° of hue).
pub const CAT02_LMS_TO_XYZ: [[f64; 3]; 3] = [
    [1.0961238, -0.2788690, 0.1827452],
    [0.4543690, 0.4735332, 0.0720978],
    [-0.0096276, -0.0056980, 1.0153256],
];
/// Inverse of [`SRGB_TO_XYZ`] — CIE XYZ (D65) to linear sRGB.
pub const XYZ_TO_SRGB: [[f64; 3]; 3] = [
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
];

fn mat_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    let mut out = [0.0; 3];
    for i in 0..3 {
        out[i] = m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2];
    }
    out
}

/// Srgb to xyz.
pub fn srgb_to_xyz(rgb: [f64; 3]) -> [f64; 3] {
    mat_vec(&SRGB_TO_XYZ, rgb)
}

/// Srgb decode.
pub fn srgb_decode(rgb: [f64; 3]) -> [f64; 3] {
    // The canonical pigment/light math — the outer world's art module
    // owns the sRGB electro-optical transfer functions; the eye's
    // photometry consumes them.
    pigment::srgb_to_linear_rgb(rgb)
}

/// Xyz to lms.
pub fn xyz_to_lms(xyz: [f64; 3]) -> [f64; 3] {
    mat_vec(&CAT02_LMS, xyz)
}

/// Rgb to lms.
pub fn rgb_to_lms(rgb: [f64; 3]) -> [f64; 3] {
    xyz_to_lms(srgb_to_xyz(srgb_decode(rgb)))
}

/// CAT02 LMS → CIE XYZ — the inverse direction of [`xyz_to_lms`],
/// for recovering a colour's position from cone-opponent signals.
pub fn lms_to_xyz(lms: [f64; 3]) -> [f64; 3] {
    mat_vec(&CAT02_LMS_TO_XYZ, lms)
}

/// CIE XYZ (D65) → linear sRGB — inverse of [`srgb_to_xyz`].
pub fn xyz_to_srgb_linear(xyz: [f64; 3]) -> [f64; 3] {
    mat_vec(&XYZ_TO_SRGB, xyz)
}

/// Linear sRGB → gamma-encoded sRGB, clamped into gamut.
pub fn srgb_encode(lin: [f64; 3]) -> [f64; 3] {
    pigment::linear_to_srgb_rgb(lin.map(|c| c.clamp(0.0, 1.0)))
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

/// Equal energy spectrum.
pub fn equal_energy_spectrum(wl_nm: &[f64]) -> Vec<f64> {
    vec![1.0; wl_nm.len()]
}

// -------------------------------------------------------- opponent stage

#[derive(Clone, Copy, Debug)]
/// Opponent.
pub struct Opponent {
    pub luminance: f64,
    pub red_green: f64,
    pub blue_yellow: f64,
    pub rg_reliable: bool,
    pub lms: [f64; 3],
}

/// Opponent channels.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wavelength_grid_covers_the_visible_range() {
        let wl = wavelength_grid();
        assert_eq!(wl.len(), 81);
        assert!((wl[0] - 380.0).abs() < 1e-9);
        assert!((wl[80] - 780.0).abs() < 1e-9);
    }

    #[test]
    fn photopic_and_scotopic_peaks_land_where_they_should() {
        let wl = wavelength_grid();
        let pv = photopic_vlambda(&wl);
        let sv = scotopic_vlambda(&wl);
        let pmax = pv.iter().cloned().fold(0.0f64, f64::max);
        let smax = sv.iter().cloned().fold(0.0f64, f64::max);
        let pidx = pv.iter().position(|v| *v == pmax).unwrap();
        let sidx = sv.iter().position(|v| *v == smax).unwrap();
        assert!((wl[pidx] - 555.0).abs() < 1e-9);
        assert!((500.0..=510.0).contains(&wl[sidx]));
        assert!(smax > 0.99);
    }

    #[test]
    fn lms_fundamentals_have_the_right_hue_order() {
        let wl = vec![445.0, 555.0, 570.0];
        let [l, m, s] = lms_fundamentals(&wl);
        assert!(s[0] > l[0] && s[0] > m[0]);
        assert!(l[2] > s[2]);
        assert!(m[1] > s[1]);
    }
}
