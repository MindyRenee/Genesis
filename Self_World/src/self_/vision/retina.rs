//! Retinal spatial processing: DoG receptive fields, whitening,
//! population RFs. Port of eye/retina.py.

use ndarray::Array2;
use num_complex::Complex;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};

use crate::self_::vision::image;

/// Difference-of-Gaussians kernel (center-surround), size x size.
pub fn dog_kernel(sigma_c: f64, sigma_s: f64, size: usize) -> Array2<f64> {
    let half = size / 2;
    Array2::from_shape_fn((size, size), |(i, j)| {
        let x = i as f64 - half as f64;
        let y = j as f64 - half as f64;
        let r2 = x * x + y * y;
        let center = (-r2 / (2.0 * sigma_c * sigma_c)).exp()
            / (2.0 * std::f64::consts::PI * sigma_c * sigma_c);
        let surround = (-r2 / (2.0 * sigma_s * sigma_s)).exp()
            / (2.0 * std::f64::consts::PI * sigma_s * sigma_s);
        center - surround
    })
}

/// Linear DoG filter — center Gaussian minus surround Gaussian.
///
/// Each Gaussian is separable, so this is four 1-D passes instead of
/// one O(K²) 2-D convolution: ~5-8x cheaper at retinal scales, and
/// `image::gaussian_filter` already carries the ±4σ truncate and the
/// symmetric boundary the kernel form used.
fn dog_filter(img: &Array2<f64>, sigma_c: f64, sigma_s: f64) -> Array2<f64> {
    &image::gaussian_filter(img, sigma_c) - &image::gaussian_filter(img, sigma_s)
}

/// Center-surround filtering + rectifying nonlinearity (ganglion-like).
pub fn receptive_field_response(
    img: &Array2<f64>,
    sigma_c: f64,
    sigma_s: f64,
    threshold: f64,
) -> Array2<f64> {
    dog_filter(img, sigma_c, sigma_s)
        .mapv(|v| (v - threshold).max(0.0))
}

/// 1/f^beta procedural 'natural' image via spectral filtering.
pub fn natural_image_1f(size: usize, beta: f64, seed: u64) -> Array2<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let noise = Array2::from_shape_fn((size, size), |_| StandardNormal.sample(&mut rng));
    let spec = image::fft2(&noise);
    let mut filt_spec = vec![Complex::new(0.0, 0.0); size * size];
    let fy = |i: usize| -> f64 {
        let k = i.min(size - i) as f64; // fftfreq magnitude approximation
        k / size as f64
    };
    for y in 0..size {
        for x in 0..size {
            let fx = {
                let k = x.min(size - x) as f64;
                k / size as f64
            };
            let f = (fx * fx + fy(y) * fy(y)).sqrt();
            let filt = if f == 0.0 {
                0.0
            } else {
                1.0 / f.powf(beta / 2.0)
            };
            filt_spec[y * size + x] = spec[y * size + x] * filt;
        }
    }
    let real = image::ifft2(&filt_spec, size);
    let img = Array2::from_shape_fn((size, size), |(y, x)| real[y * size + x]);
    let min = img.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = img.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let range = max - min;
    if range <= 0.0 {
        return Array2::zeros((size, size));
    }
    img.mapv(|v| (v - min) / range)
}

/// DoG center-surround with rectifying nonlinearity (ganglion-like).
pub fn whitening_filter(img: &Array2<f64>, sigma_c: f64, sigma_s: f64) -> Array2<f64> {
    receptive_field_response(img, sigma_c, sigma_s, 0.0)
}

/// Radially-averaged power spectrum. Returns (freqs, power) length n/2.
pub fn spatial_spectrum(img: &Array2<f64>) -> (Vec<f64>, Vec<f64>) {
    let n = img.nrows();
    let spec = image::fft2(img);
    let shifted = image::fftshift(&spec, n);
    let power: Vec<f64> = shifted.iter().map(|c| c.norm_sqr()).collect();
    let cy = n / 2;
    let cx = n / 2;
    let max_r = n / 2;
    let mut bins = vec![Vec::new(); max_r];
    for y in 0..n {
        for x in 0..n {
            let r = (((y as isize - cy as isize).pow(2) + (x as isize - cx as isize).pow(2)) as f64)
                .sqrt() as usize;
            if r < max_r {
                bins[r].push(power[y * n + x]);
            }
        }
    }
    // Spatial frequency in cycles per pixel: bin i is i/n.
    let freqs: Vec<f64> = (0..max_r).map(|i| i as f64 / n as f64).collect();
    let pows: Vec<f64> = bins
        .iter()
        .map(|b| {
            if b.is_empty() {
                0.0
            } else {
                b.iter().sum::<f64>() / b.len() as f64
            }
        })
        .collect();
    (freqs, pows)
}

/// Population of ganglion cells with overlapping DoG receptive fields.
pub struct PopulationRF {
    pub n: usize,
    pub field: usize,
    pub sigma_c: f64,
    pub sigma_s: f64,
    pub rf_spacing: f64,
    centers: Vec<(f64, f64)>,
}

impl PopulationRF {
    pub fn new(
        n_cells: usize,
        field_size: usize,
        sigma_c: f64,
        sigma_s: f64,
        rf_spacing: f64,
        seed: u64,
    ) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let centers = (0..n_cells)
            .map(|_| {
                (
                    rng.random_range(0.0..field_size as f64),
                    rng.random_range(0.0..field_size as f64),
                )
            })
            .collect();
        Self {
            n: n_cells,
            field: field_size,
            sigma_c,
            sigma_s,
            rf_spacing,
            centers,
        }
    }

    /// Population response vector to a stimulus image.
    pub fn respond(&self, image: &Array2<f64>) -> Vec<f64> {
        let filt = dog_filter(image, self.sigma_c, self.sigma_s);
        self.centers
            .iter()
            .map(|&(cx, cy)| {
                let ix = cx.round().clamp(0.0, (filt.ncols() - 1) as f64) as usize;
                let iy = cy.round().clamp(0.0, (filt.nrows() - 1) as f64) as usize;
                filt[[iy, ix]].max(0.0)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn spatial_spectrum_frequency_is_cycles_per_pixel() {
        let n = 32usize;
        let img = Array2::zeros((n, n));
        let (freqs, _) = spatial_spectrum(&img);
        assert_eq!(freqs.len(), n / 2);
        for (i, &f) in freqs.iter().enumerate() {
            assert!((f - i as f64 / n as f64).abs() < 1e-12, "f[{i}]={f}");
        }
    }

    #[test]
    fn spatial_spectrum_peaks_at_grating_frequency() {
        let n = 32usize;
        let k = 4usize;
        let img = Array2::from_shape_fn((n, n), |(_y, x)| {
            (2.0 * PI * k as f64 * x as f64 / n as f64).cos()
        });
        let (freqs, power) = spatial_spectrum(&img);
        let peak = power
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(peak, k);
        assert!((freqs[peak] - k as f64 / n as f64).abs() < 1e-12);
    }
}
