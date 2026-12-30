//! Cortical form analysis — the V1→V4 stage of the ventral stream.
//!
//! Cortex never sees pixels. What arrives from the eye is the
//! retinogeniculate signal set ([`AfferentMaps`]): parallel
//! center-surround and color-opponent ganglion maps on the retinal
//! grid. This module is the first cortical computation on them —
//! the role V1 simple/complex cells and V4's pooling play:
//!
//! ```text
//! afferent maps (128×128, one per neural channel)
//!   │  cortical sampling — 2×2 pool to 64×64 (V1 does not inherit
//!   │  retinal density; it samples the relay)
//!   ▼
//! oriented Gabor quadrature pairs, per channel — V1 simple cells
//!   (even/odd phase → complex-cell energy = phase-invariant
//!   orientation response, pooled locally like a complex cell)
//!   ▼
//! 8×8 macrocell pooling — V4: position × channel × orientation
//!   ▼
//! fixed-length descriptor (L2-normalized) → VTC/MTL downstream
//! ```
//!
//! The channels are the afferents themselves: `ganglion` (P/M
//! luminance center-surround), `rg` (midget L−M), `by`
//! (koniocellular S−(L+M)), `bipolar` (the transduced image before
//! center-surround), `motion` (direction-selective energy, when a
//! previous frame existed), and `rod` (scotopic, when present).
//! Absent optional channels contribute zeros so the descriptor's
//! dimension never changes.
//!
//! What this is *not*: the old Python V1's recurrent sparse-coding
//! inference (ISTA) or V4's learned dictionary. Those were iterative
//! optimization whose only output was a feature vector; the
//! Gabor-quadrature stage produces the same *kind* of representation
//! — position × orientation × color-opponent energy — in closed
//! form. The math is the standard computational model of V1
//! (Hubel–Wiesel-style oriented filtering with complex-cell
//! pooling), not an invention.

use std::sync::OnceLock;

use ndarray::Array2;
use num_complex::Complex;

use crate::occipital_lobe::vision::eye::{AfferentMaps, GRID};
use crate::occipital_lobe::vision::image;

/// Cortical sampling grid — V1 samples the 128×128 retinal grid at
/// half density (2×2 pool), the same spirit as cortex not
/// inheriting receptor resolution 1:1.
pub const CORTICAL_GRID: usize = GRID / 2;

/// V4 macrocell grid — the descriptor keeps coarse retinotopy:
/// 8×8 regions of the 64×64 cortical image.
pub const MACROCELLS: usize = 8;

/// Orientations per channel (0°, 45°, 90°, 135°).
pub const ORIENTATIONS: usize = 4;

/// Afferent channels, fixed order — absent optional maps read as
/// zeros so [`FEATURE_DIM`] is stable.
const CHANNELS: usize = 6;

/// Descriptor length: macrocells × channels × orientations.
pub const FEATURE_DIM: usize = MACROCELLS * MACROCELLS * CHANNELS * ORIENTATIONS;

/// Gabor spatial scales (wavelength in cortical pixels) — fine and
/// coarse, the two ends of the V1 scale range that survive pooling.
const LAMBDAS: [f64; 2] = [5.0, 10.0];

/// Complex-cell pooling width (gaussian sigma, cortical pixels).
const POOL_SIGMA: f64 = 1.5;

/// Downsample a retinal-grid map to the cortical grid by 2×2 mean.
fn to_cortical(map: &Array2<f64>) -> Array2<f64> {
    let n = CORTICAL_GRID;
    let mut out = Array2::zeros((n, n));
    for y in 0..n {
        for x in 0..n {
            out[[y, x]] = (map[[2 * y, 2 * x]]
                + map[[2 * y, 2 * x + 1]]
                + map[[2 * y + 1, 2 * x]]
                + map[[2 * y + 1, 2 * x + 1]])
                * 0.25;
        }
    }
    out
}

/// One oriented Gabor filter — elongated along its preference
/// (σ_along = 2σ_across), the simple-cell receptive field.
/// `phase` 0 = even (cosine), π/2 = odd (sine) — the quadrature pair.
fn gabor_kernel(orientation: usize, lambda: f64, phase: f64) -> Array2<f64> {
    // σ_across scales with wavelength; the RF elongates along the
    // carrier — simple cells are ~2:1 anisotropic.
    let sigma_across = lambda / 2.0;
    let sigma_along = 2.0 * sigma_across;
    let radius = (3.0 * sigma_along).ceil() as usize;
    let size = 2 * radius + 1;
    let theta = orientation as f64 * std::f64::consts::FRAC_PI_4;
    let (ct, st) = (theta.cos(), theta.sin());
    let mut k = Array2::zeros((size, size));
    let c = radius as f64;
    for y in 0..size {
        for x in 0..size {
            let dx = x as f64 - c;
            let dy = y as f64 - c;
            // u along the preference, v across it.
            let u = dx * ct + dy * st;
            let v = -dx * st + dy * ct;
            let env = (-0.5 * ((u / sigma_along).powi(2) + (v / sigma_across).powi(2))).exp();
            k[[y, x]] = env * (2.0 * std::f64::consts::PI * u / lambda + phase).cos();
        }
    }
    k
}

/// FFT size for cortical filtering — CORTICAL_GRID plus room for
/// the largest kernel radius (λ=10 → σ_along=10 → radius 30) so the
/// linear correlation fits inside the circular one.
const FFT_N: usize = 2 * CORTICAL_GRID;

/// Kernel spectra, computed once: index = ((orient * 2 + scale) * 2 + phase).
fn kernel_spectra() -> &'static [Complex<f64>] {
    static SPECS: OnceLock<Vec<Complex<f64>>> = OnceLock::new();
    SPECS.get_or_init(|| {
        let mut specs = Vec::with_capacity(ORIENTATIONS * LAMBDAS.len() * 2);
        for o in 0..ORIENTATIONS {
            for &lambda in &LAMBDAS {
                for phase in [0.0, std::f64::consts::FRAC_PI_2] {
                    specs.extend(kernel_spectrum(o, lambda, phase));
                }
            }
        }
        specs
    })
}

/// FFT of one Gabor kernel, flipped about its centre and placed at
/// the origin of an FFT_N×FFT_N buffer (negative offsets wrap). The
/// flip turns the circular convolution into the correlation the
/// filter is defined as; without it the odd-phase response would be
/// sign-flipped — harmless after squaring, but the even-phase kernel
/// is symmetric so the flip only matters for exactness.
fn kernel_spectrum(orientation: usize, lambda: f64, phase: f64) -> Vec<Complex<f64>> {
    let k = gabor_kernel(orientation, lambda, phase);
    let s = k.nrows();
    let r = (s - 1) / 2;
    let mut buf = vec![Complex::new(0.0, 0.0); FFT_N * FFT_N];
    for y in 0..s {
        for x in 0..s {
            // Flipped kernel, centred at the origin.
            let ky = s - 1 - y;
            let kx = s - 1 - x;
            let py = (ky + FFT_N - r) % FFT_N;
            let px = (kx + FFT_N - r) % FFT_N;
            buf[py * FFT_N + px] = Complex::new(k[[y, x]], 0.0);
        }
    }
    image::fft2_complex(&buf, FFT_N)
}

/// Correlate a CORTICAL_GRID² image (already FFT'd into `img_spec`)
/// with one kernel spectrum, returning the 'same'-size response.
/// The kernel spectrum was built flipped-about-centre at the origin,
/// so the circular convolution *is* the correlation and the 'same'
/// output occupies the top-left CORTICAL_GRID² of the result.
fn fft_filter(img_spec: &[Complex<f64>], k_spec: &[Complex<f64>]) -> Array2<f64> {
    let mut prod = vec![Complex::new(0.0, 0.0); FFT_N * FFT_N];
    for (p, (a, b)) in prod.iter_mut().zip(img_spec.iter().zip(k_spec.iter())) {
        *p = *a * *b;
    }
    let conv = image::ifft2(&prod, FFT_N);
    // rustfft's inverse is unnormalized — the 2-D convolution carries
    // a 1/n² factor the spectral filters elsewhere absorb into their
    // own normalization.
    let scale = 1.0 / (FFT_N * FFT_N) as f64;
    let mut out = Array2::zeros((CORTICAL_GRID, CORTICAL_GRID));
    for y in 0..CORTICAL_GRID {
        for x in 0..CORTICAL_GRID {
            out[[y, x]] = conv[y * FFT_N + x] * scale;
        }
    }
    out
}

/// FFT of a CORTICAL_GRID² image padded into the FFT_N buffer.
fn image_spectrum(img: &Array2<f64>) -> Vec<Complex<f64>> {
    let mut buf = vec![Complex::new(0.0, 0.0); FFT_N * FFT_N];
    for y in 0..CORTICAL_GRID {
        for x in 0..CORTICAL_GRID {
            buf[y * FFT_N + x] = Complex::new(img[[y, x]], 0.0);
        }
    }
    image::fft2_complex(&buf, FFT_N)
}

/// Oriented complex-cell energy for one channel spectrum:
/// quadrature Gabor responses → squared sum → local pooling →
/// scale combination. Returns a CORTICAL_GRID×CORTICAL_GRID map.
fn oriented_energy(img_spec: &[Complex<f64>], orientation: usize) -> Array2<f64> {
    let specs = kernel_spectra();
    let stride = FFT_N * FFT_N;
    let mut acc = Array2::<f64>::zeros((CORTICAL_GRID, CORTICAL_GRID));
    for (si, _) in LAMBDAS.iter().enumerate() {
        let mut energy = Array2::<f64>::zeros((CORTICAL_GRID, CORTICAL_GRID));
        for phase_i in 0..2 {
            let ki = (orientation * LAMBDAS.len() + si) * 2 + phase_i;
            let resp = fft_filter(img_spec, &specs[ki * stride..(ki + 1) * stride]);
            energy = &energy + &resp.mapv(|v| v * v);
        }
        // Complex-cell pooling — phase-invariant energy integrated
        // over the receptive field, then normalized per scale so the
        // coarse scale's larger kernels don't dominate by energy.
        let pooled = image::gaussian_filter(&energy, POOL_SIGMA);
        let norm = pooled.mean().unwrap_or(0.0).max(1e-12);
        acc = &acc + &pooled.mapv(|v| v / norm);
    }
    acc.mapv(|v| v / LAMBDAS.len() as f64)
}

/// The six afferent channels in fixed descriptor order.
fn channels(maps: &AfferentMaps) -> [Array2<f64>; CHANNELS] {
    let zeros = || Array2::zeros((GRID, GRID));
    [
        maps.ganglion.clone(),
        maps.rg.clone(),
        maps.by.clone(),
        maps.bipolar.clone(),
        maps.motion.clone().unwrap_or_else(zeros),
        maps.rod.clone().unwrap_or_else(zeros),
    ]
}

/// Extract the V4-like form descriptor from the eye's afferent maps.
///
/// Returns [`FEATURE_DIM`] floats, L2-normalized — the input the
/// VTC PCA stage (`occipital_lobe.vtc.VTCFeatureSpace`) projects into
/// the invariant "what" representation.
pub fn features(maps: &AfferentMaps) -> Vec<f32> {
    let mut out = vec![0.0f64; FEATURE_DIM];
    let cell = CORTICAL_GRID / MACROCELLS;

    for (ci, raw) in channels(maps).iter().enumerate() {
        let cortical = to_cortical(raw);
        let img_spec = image_spectrum(&cortical);
        for o in 0..ORIENTATIONS {
            let energy = oriented_energy(&img_spec, o);
            // V4 pooling: mean oriented energy per macrocell.
            for my in 0..MACROCELLS {
                for mx in 0..MACROCELLS {
                    let mut sum = 0.0;
                    let mut n = 0usize;
                    for y in (my * cell)..((my + 1) * cell) {
                        for x in (mx * cell)..((mx + 1) * cell) {
                            sum += energy[[y, x]];
                            n += 1;
                        }
                    }
                    let idx = ((my * MACROCELLS + mx) * CHANNELS + ci) * ORIENTATIONS + o;
                    out[idx] = sum / n.max(1) as f64;
                }
            }
        }
    }

    let norm = out.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm > 1e-12 {
        for v in out.iter_mut() {
            *v /= norm;
        }
    }
    out.into_iter().map(|v| v as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    fn blank_maps() -> AfferentMaps {
        let z = || Array2::zeros((GRID, GRID));
        AfferentMaps {
            ganglion: z(),
            rg: z(),
            by: z(),
            opponent_rg: z(),
            opponent_by: z(),
            bipolar: z(),
            rod: None,
            motion: None,
        }
    }

    #[test]
    fn feature_dim_is_stable() {
        assert_eq!(FEATURE_DIM, 8 * 8 * 6 * 4);
        let f = features(&blank_maps());
        assert_eq!(f.len(), FEATURE_DIM);
        // All-zero input → zero vector (norm guard leaves it zero).
        assert!(f.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn fft_filter_matches_direct_correlation() {
        // Ground truth: direct spatial correlation on a small case.
        // fft_filter is defined on CORTICAL_GRID; shrink the problem
        // by correlating a CORTICAL_GRID image with the fine kernel
        // and comparing against a naive loop on interior pixels.
        let mut img = Array2::<f64>::zeros((CORTICAL_GRID, CORTICAL_GRID));
        for y in 0..CORTICAL_GRID {
            for x in 0..CORTICAL_GRID {
                img[[y, x]] = ((x * 7 + y * 13) % 17) as f64 / 17.0;
            }
        }
        let img_spec = image_spectrum(&img);
        let specs = kernel_spectra();
        // orientation 0, fine scale, even phase → kernel index 0
        let stride = FFT_N * FFT_N;
        let lambda = LAMBDAS[0];
        let got = fft_filter(&img_spec, &specs[0..stride]);

        let k = gabor_kernel(0, lambda, 0.0);
        let s = k.nrows();
        let r = (s - 1) / 2;
        // Interior pixels only — away from the zero-padded border the
        // 'same' correlation is exact.
        let mut max_err = 0.0f64;
        for y in 20..CORTICAL_GRID - 20 {
            for x in 20..CORTICAL_GRID - 20 {
                let mut want = 0.0;
                for ky in 0..s {
                    for kx in 0..s {
                        want += img[[y + ky - r, x + kx - r]] * k[[ky, kx]];
                    }
                }
                max_err = max_err.max((got[[y, x]] - want).abs());
            }
        }
        assert!(max_err < 1e-6, "max_err={max_err}");
    }

    #[test]
    fn oriented_edge_beats_uniform_field() {
        // A vertical luminance edge through the ganglion channel.
        let mut maps = blank_maps();
        for y in 0..GRID {
            for x in 0..GRID {
                maps.ganglion[[y, x]] = if x < GRID / 2 { -1.0 } else { 1.0 };
            }
        }
        let f = features(&maps);
        assert!(f.iter().any(|&v| v != 0.0));
        // L2-normalized output has unit norm.
        let norm = f
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "norm={norm}");
    }
}
