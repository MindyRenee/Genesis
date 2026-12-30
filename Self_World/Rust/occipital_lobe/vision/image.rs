//! Image primitives replacing scipy.ndimage helpers used by the Python port:
//! symmetric convolution, Gaussian blur, bilinear shift/resize, gradients.

use ndarray::{Array2, ArrayView2, s};

/// Mirror index for symmetric (edge-repeating) padding:
/// np.pad 'symmetric' / scipy 'symm' boundary.
#[inline]
fn symm_idx(i: isize, n: usize) -> usize {
    let n = n as isize;
    let mut j = i;
    // reflect into [0, n); kernel half-widths here are << n so one pass is
    // enough in practice, but loop for safety.
    while j < 0 || j >= n {
        j = if j < 0 { -j - 1 } else { 2 * n - 1 - j };
    }
    j as usize
}

/// 2-D convolution, 'same' size, symmetric boundary — equivalent to
/// scipy.signal.convolve2d(image, k, mode='same', boundary='symm') with
/// the kernel centered (kernel must have odd dimensions).
pub fn convolve2d_symm(img: &Array2<f64>, k: &Array2<f64>) -> Array2<f64> {
    let (h, w) = img.dim();
    let (kh, kw) = k.dim();
    let (rh, rw) = (kh / 2, kw / 2);
    let mut out = Array2::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for ky in 0..kh {
                let iy = symm_idx(y as isize + ky as isize - rh as isize, h);
                for kx in 0..kw {
                    let ix = symm_idx(x as isize + kx as isize - rw as isize, w);
                    acc += img[[iy, ix]] * k[[ky, kx]];
                }
            }
            out[[y, x]] = acc;
        }
    }
    out
}

/// Separable convolution along one axis with symmetric boundary.
///
/// Works on flat slices: per-tap ndarray indexing would pay a bounds
/// check and stride computation for every multiply, which dominates
/// at the large kernel widths Gaussian blurs need.
fn conv_axis(img: &Array2<f64>, k: &[f64], axis: usize) -> Array2<f64> {
    let n = k.len();
    let r = (n / 2) as isize;
    let (h, w) = img.dim();
    let layout = img.as_standard_layout();
    let src = layout.as_slice().expect("conv_axis needs contiguous data");
    let mut out = Array2::zeros((h, w));
    let dst = out.as_slice_mut().expect("conv_axis needs standard layout");
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (ki, &kv) in k.iter().enumerate() {
                let d = ki as isize - r;
                let (iy, ix) = if axis == 0 {
                    (symm_idx(y as isize + d, h), x)
                } else {
                    (y, symm_idx(x as isize + d, w))
                };
                acc += src[iy * w + ix] * kv;
            }
            dst[y * w + x] = acc;
        }
    }
    out
}

/// scipy.ndimage.gaussian_filter equivalent: separable Gaussian,
/// truncate=4.0, symmetric ('reflect' in ndimage = edge-repeating)
/// boundary, normalized kernel.
pub fn gaussian_filter(img: &Array2<f64>, sigma: f64) -> Array2<f64> {
    if sigma <= 0.0 {
        return img.clone();
    }
    let radius = (sigma * 4.0).round() as usize;
    let n = 2 * radius + 1;
    let mut k = vec![0.0f64; n];
    let mut sum = 0.0;
    for (i, kv) in k.iter_mut().enumerate() {
        let x = i as f64 - radius as f64;
        *kv = (-0.5 * (x / sigma).powi(2)).exp();
        sum += *kv;
    }
    for v in k.iter_mut() {
        *v /= sum;
    }
    let tmp = conv_axis(img, &k, 0);
    conv_axis(&tmp, &k, 1)
}

/// Bilinear sample with 'nearest' edge clamping.
#[inline]
fn bilinear(img: &Array2<f64>, y: f64, x: f64) -> f64 {
    let (h, w) = img.dim();
    let yc = y.clamp(0.0, (h - 1) as f64);
    let xc = x.clamp(0.0, (w - 1) as f64);
    let y0 = yc.floor() as usize;
    let x0 = xc.floor() as usize;
    let y1 = (y0 + 1).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let fy = yc - y0 as f64;
    let fx = xc - x0 as f64;
    let v00 = img[[y0, x0]];
    let v01 = img[[y0, x1]];
    let v10 = img[[y1, x0]];
    let v11 = img[[y1, x1]];
    (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) + fy * ((1.0 - fx) * v10 + fx * v11)
}

/// scipy.ndimage.shift order=1 mode='nearest': out\[y,x\] = in\[y-dy, x-dx\].
pub fn shift_bilinear(img: &Array2<f64>, dy: f64, dx: f64) -> Array2<f64> {
    let (h, w) = img.dim();
    let mut out = Array2::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            out[[y, x]] = bilinear(img, y as f64 - dy, x as f64 - dx);
        }
    }
    out
}

/// Bilinear resize to (new_h, new_w) — equivalent to
/// scipy.ndimage.zoom(order=1) up to half-pixel alignment differences at
/// the borders (used only for downsampling webcam frames to the retinal
/// grid; alignment is sub-pixel and immaterial for perception).
pub fn resize_bilinear(img: &Array2<f64>, new_h: usize, new_w: usize) -> Array2<f64> {
    let (h, w) = img.dim();
    let mut out = Array2::zeros((new_h, new_w));
    let sy = h as f64 / new_h as f64;
    let sx = w as f64 / new_w as f64;
    for y in 0..new_h {
        for x in 0..new_w {
            // map output pixel center to input coordinates
            let iy = (y as f64 + 0.5) * sy - 0.5;
            let ix = (x as f64 + 0.5) * sx - 0.5;
            out[[y, x]] = bilinear(img, iy, ix);
        }
    }
    out
}

/// np.gradient equivalent (central differences, first-order edges).
pub fn gradient(img: &Array2<f64>) -> (Array2<f64>, Array2<f64>) {
    let (h, w) = img.dim();
    let mut gy = Array2::zeros((h, w));
    let mut gx = Array2::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            let ym = if y > 0 { y - 1 } else { 0 };
            let yp = if y + 1 < h { y + 1 } else { h - 1 };
            let xm = if x > 0 { x - 1 } else { 0 };
            let xp = if x + 1 < w { x + 1 } else { w - 1 };
            gy[[y, x]] = if y == 0 || y + 1 == h {
                img[[yp, x]] - img[[ym, x]]
            } else {
                0.5 * (img[[yp, x]] - img[[ym, x]])
            };
            gx[[y, x]] = if x == 0 || x + 1 == w {
                img[[y, xp]] - img[[y, xm]]
            } else {
                0.5 * (img[[y, xp]] - img[[y, xm]])
            };
        }
    }
    (gy, gx)
}

/// 4-neighbor Laplacian (scipy.ndimage.laplace equivalent).
pub fn laplace(img: &Array2<f64>) -> Array2<f64> {
    let (h, w) = img.dim();
    let mut out = Array2::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            let ym = if y > 0 { y - 1 } else { y };
            let yp = if y + 1 < h { y + 1 } else { y };
            let xm = if x > 0 { x - 1 } else { x };
            let xp = if x + 1 < w { x + 1 } else { x };
            out[[y, x]] =
                img[[ym, x]] + img[[yp, x]] + img[[y, xm]] + img[[y, xp]] - 4.0 * img[[y, x]];
        }
    }
    out
}

/// Variance of an array.
pub fn variance(a: &ArrayView2<f64>) -> f64 {
    let n = (a.len()) as f64;
    let mean = a.mean().unwrap_or(0.0);
    a.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / n
}

/// Convenience: fill a (G,G) image with a Gaussian spot.
#[allow(clippy::too_many_arguments)]
pub fn add_gaussian_spot(img: &mut Array2<f64>, px: f64, py: f64, sigma: f64, amplitude: f64) {
    let (h, w) = img.dim();
    let r = (4.0 * sigma).ceil() as isize + 1;
    let cx = px as isize;
    let cy = py as isize;
    for y in (cy - r)..=(cy + r) {
        for x in (cx - r)..=(cx + r) {
            if y >= 0 && y < h as isize && x >= 0 && x < w as isize {
                let d2 = (x as f64 - px).powi(2) + (y as f64 - py).powi(2);
                img[[y as usize, x as usize]] += amplitude * (-d2 / (2.0 * sigma * sigma)).exp();
            }
        }
    }
}

/// Slice helper kept for parity with numpy-style indexing in ports.
pub fn subview<'a>(
    a: &'a Array2<f64>,
    y0: usize,
    y1: usize,
    x0: usize,
    x1: usize,
) -> ArrayView2<'a, f64> {
    a.slice(s![y0..y1, x0..x1])
}

// ------------------------------------------------------------- FFT (2-D)

use num_complex::Complex;
use rustfft::FftPlanner;

/// In-place separable 2-D FFT on a row-major n x n buffer.
fn fft2_inplace(buf: &mut [Complex<f64>], n: usize, inverse: bool) {
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n);
    let ifft = planner.plan_fft_inverse(n);
    let mut col = vec![Complex::new(0.0, 0.0); n];
    for row in buf.chunks_exact_mut(n) {
        if inverse {
            ifft.process(row)
        } else {
            fft.process(row)
        }
    }
    for x in 0..n {
        for y in 0..n {
            col[y] = buf[y * n + x];
        }
        if inverse {
            ifft.process(&mut col)
        } else {
            fft.process(&mut col)
        }
        for y in 0..n {
            buf[y * n + x] = col[y];
        }
    }
}

/// 2-D FFT of a real n x n image -> complex spectrum (unnormalized,
/// numpy.fft.fft2 convention: forward unnormalized).
pub fn fft2(img: &Array2<f64>) -> Vec<Complex<f64>> {
    let (h, w) = img.dim();
    assert_eq!(h, w, "fft2 requires square input");
    fft2_complex(
        &img.iter()
            .map(|&v| Complex::new(v, 0.0))
            .collect::<Vec<_>>(),
        h,
    )
}

/// 2-D FFT of a complex n x n buffer (row-major).
pub fn fft2_complex(data: &[Complex<f64>], n: usize) -> Vec<Complex<f64>> {
    let mut buf = data.to_vec();
    fft2_inplace(&mut buf, n, false);
    buf
}

/// Inverse 2-D FFT of a complex n x n spectrum -> real image.
/// rustfft's inverse is unnormalized, so the 2-D result is n² times
/// the true inverse — callers doing convolution must scale by 1/n²
/// (numpy.fft.ifft2 applies that factor itself).
pub fn ifft2(spec: &[Complex<f64>], n: usize) -> Vec<f64> {
    let mut buf = spec.to_vec();
    fft2_inplace(&mut buf, n, true);
    buf.iter().map(|c| c.re).collect()
}

/// fftshift: swap quadrants so zero frequency is at center.
pub fn fftshift(spec: &[Complex<f64>], n: usize) -> Vec<Complex<f64>> {
    let h = n / 2;
    let mut out = vec![Complex::new(0.0, 0.0); n * n];
    for y in 0..n {
        for x in 0..n {
            let sy = (y + h) % n;
            let sx = (x + h) % n;
            out[y * n + x] = spec[sy * n + sx];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn symmetric_index_reflects_edges() {
        assert_eq!(symm_idx(0, 4), 0);
        assert_eq!(symm_idx(-1, 4), 0);
        assert_eq!(symm_idx(-2, 4), 1);
        assert_eq!(symm_idx(4, 4), 3);
        assert_eq!(symm_idx(5, 4), 2);
    }

    #[test]
    fn convolution_preserves_constant_and_identity() {
        let img = array![[1.0, 2.0], [3.0, 4.0]];
        let identity = array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]];
        assert_eq!(convolve2d_symm(&img, &identity), img);

        let constant = Array2::from_elem((4, 5), 2.5);
        let average = Array2::from_elem((3, 3), 1.0 / 9.0);
        let out = convolve2d_symm(&constant, &average);
        assert!(out.iter().all(|v| (v - 2.5).abs() < 1e-12));
    }

    #[test]
    fn gaussian_filter_handles_sigma_and_smooths_impulse() {
        let img = array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]];
        assert_eq!(gaussian_filter(&img, 0.0), img);
        assert_eq!(gaussian_filter(&img, -1.0), img);

        let blurred = gaussian_filter(&img, 1.0);
        assert!(blurred[[1, 1]] < 1.0);
        assert!(blurred[[1, 1]] > blurred[[1, 0]]);
        assert!((blurred[[1, 0]] - blurred[[0, 1]]).abs() < 1e-12);

        let constant = Array2::from_elem((5, 4), 3.0);
        let filtered = gaussian_filter(&constant, 0.8);
        assert!(filtered.iter().all(|v| (v - 3.0).abs() < 1e-12));
    }

    #[test]
    fn shift_and_resize_preserve_constant_and_linear_fields() {
        let mut img = Array2::zeros((6, 6));
        for y in 0..6 {
            for x in 0..6 {
                img[[y, x]] = 2.0 * y as f64 + 3.0 * x as f64;
            }
        }

        let shifted = shift_bilinear(&img, 1.0, -2.0);
        for y in 1..5 {
            for x in 2..4 {
                assert!((shifted[[y, x]] - (img[[y, x]] + 4.0)).abs() < 1e-9);
            }
        }

        let resized = resize_bilinear(&img, 3, 3);
        assert_eq!(resized.dim(), (3, 3));
        assert!((resized[[1, 1]] - 12.5).abs() < 1e-9);

        let constant = Array2::from_elem((4, 4), 7.0);
        assert_eq!(
            resize_bilinear(&constant, 2, 5),
            Array2::from_elem((2, 5), 7.0)
        );
    }

    #[test]
    fn gradients_laplace_and_variance_match_definitions() {
        let mut img = Array2::zeros((4, 5));
        for y in 0..4 {
            for x in 0..5 {
                img[[y, x]] = 2.0 * y as f64 + 3.0 * x as f64;
            }
        }

        let (gy, gx) = gradient(&img);
        assert!(gy.iter().all(|v| (v - 2.0).abs() < 1e-12));
        assert!(gx.iter().all(|v| (v - 3.0).abs() < 1e-12));

        let lap = laplace(&img);
        for y in 1..3 {
            for x in 1..4 {
                assert!(lap[[y, x]].abs() < 1e-12);
            }
        }
        let constant = Array2::from_elem((3, 3), 4.0);
        assert_eq!(laplace(&constant), Array2::<f64>::zeros((3, 3)));

        let values = array![[0.0, 1.0], [2.0, 3.0]];
        assert!((variance(&values.view()) - 1.25).abs() < 1e-12);
    }

    #[test]
    fn gaussian_spot_subview_and_fft_roundtrip() {
        let mut img = Array2::zeros((5, 5));
        add_gaussian_spot(&mut img, 2.0, 2.0, 1.0, 2.0);
        assert!((img[[2, 2]] - 2.0).abs() < 1e-12);
        assert!(img[[0, 0]] < img[[2, 2]]);
        add_gaussian_spot(&mut img, 0.0, 0.0, 1.0, 1.0);
        assert!(img[[0, 0]] > 0.0);

        let view = subview(&img, 1, 4, 1, 5);
        assert_eq!(view.dim(), (3, 4));

        let mut original = Array2::zeros((4, 4));
        original[[1, 2]] = 5.0;
        let spec = fft2(&original);
        assert!((spec[0].re - 5.0).abs() < 1e-9);
        assert!(spec[0].im.abs() < 1e-9);

        let shifted = fftshift(&spec, 4);
        assert!((shifted[2 * 4 + 2] - spec[0]).norm() < 1e-12);
        assert!((shifted[0] - spec[2 * 4 + 2]).norm() < 1e-12);

        let recovered = ifft2(&spec, 4);
        for (i, (a, b)) in recovered.iter().zip(original.iter()).enumerate() {
            assert!((a / 16.0 - b).abs() < 1e-9, "index {i}: {a} vs {b}");
        }
    }
}
