//! Paraxial (Gaussian) optics of the eye. Port of eye/optics.py.
//! Distances in meters; vergence/power in diopters.

use ndarray::Array2;

pub const AIR: f64 = 1.000;
pub const AQUEOUS: f64 = 1.336;
pub const LENS_INDEX: f64 = 1.386;
pub const VITREOUS: f64 = 1.336;

/// ('surface', F) or ('space', d, n)
#[derive(Clone, Copy, Debug)]
pub enum Element {
    Surface(f64),
    Space(f64, f64),
}

/// Dioptric power of a single refracting spherical surface.
pub fn surface_power(n: f64, n_prime: f64, radius: f64) -> f64 {
    (n_prime - n) / radius
}

/// Vergence after translation through a medium of index n over d meters.
pub fn propagate_vergence(l: f64, d: f64, n: f64) -> f64 {
    l / (1.0 - (d / n) * l)
}

/// Trace vergence through the eye; returns (final vergence, trace).
pub fn trace_vergence(elements: &[Element], l0: f64) -> (f64, Vec<f64>) {
    let mut l = l0;
    let mut trace = Vec::with_capacity(elements.len());
    for el in elements {
        l = match *el {
            Element::Surface(f) => l + f,
            Element::Space(d, n) => propagate_vergence(l, d, n),
        };
        trace.push(l);
    }
    (l, trace)
}

// ------------------------------------------------------------- ABCD matrices

fn mat_mul(a: &[[f64; 2]; 2], b: &[[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let mut m = [[0.0; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            m[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j];
        }
    }
    m
}

/// Refraction at a thin surface of power F (diopters).
pub fn refract_matrix(f: f64) -> [[f64; 2]; 2] {
    [[1.0, 0.0], [-f, 1.0]]
}

/// Translation through a medium of index n over reduced distance d/n.
pub fn translate_matrix(d: f64, n: f64) -> [[f64; 2]; 2] {
    [[1.0, d / n], [0.0, 1.0]]
}

/// Cascade elements into one ABCD matrix (M = E_n @ ... @ E_1).
pub fn system_matrix(elements: &[Element]) -> [[f64; 2]; 2] {
    let mut m = [[1.0, 0.0], [0.0, 1.0]];
    for el in elements {
        let e = match *el {
            Element::Surface(f) => refract_matrix(f),
            Element::Space(d, n) => translate_matrix(d, n),
        };
        m = mat_mul(&e, &m);
    }
    m
}

/// Back focal length in air (meters) for object at infinity.
pub fn back_focal_length(elements: &[Element]) -> f64 {
    let m = system_matrix(elements);
    let c = m[1][0];
    if c != 0.0 { -1.0 / c } else { f64::INFINITY }
}

// ---------------------------------------------------------- schematic eye

/// Two-thin-lens schematic eye: cornea (F_c), crystalline lens (F_l,
/// variable = accommodation), vitreous to retina at axial length AL.
pub fn schematic_eye(al: f64, lens_power: f64, cornea_power: f64) -> Vec<Element> {
    let d_cornea_lens = 0.0035;
    let d_lens_retina = al - d_cornea_lens - 0.0004;
    vec![
        Element::Surface(cornea_power),
        Element::Space(0.0035, AQUEOUS),
        Element::Surface(lens_power),
        Element::Space(d_lens_retina, VITREOUS),
    ]
}

/// Dioptric distance P_ax = n'/AL — power the eye 'needs'.
pub fn axial_power(al: f64) -> f64 {
    VITREOUS / al
}

/// Total effective power of the schematic eye (diopters).
pub fn total_eye_power(elements: &[Element]) -> f64 {
    -system_matrix(elements)[1][0]
}

/// Refractive error in diopters (spherical equivalent) at object distance.
pub fn refractive_error(al: f64, lens_power: f64, cornea_power: f64, object_distance: f64) -> f64 {
    defocus_diopters(
        &schematic_eye(al, lens_power, cornea_power),
        object_distance,
    )
}

/// Residual defocus at the retina plane, in diopters.
pub fn defocus_diopters(elements: &[Element], object_distance: f64) -> f64 {
    let l0 = if object_distance.is_infinite() {
        0.0
    } else {
        -AIR / object_distance
    };
    let last = elements.last().copied().unwrap();
    let (d_last, n_last) = match last {
        Element::Space(d, n) if d != 0.0 => (d, n),
        _ => panic!("elements must end with Space(d, n) to retina"),
    };
    let (l_pre, _) = trace_vergence(&elements[..elements.len() - 1], l0);
    l_pre - n_last / d_last
}

// ------------------------------------------------------- depth of field

/// Blur circle diameter (meters) on retina.
pub fn geometric_blur(pupil_d: f64, defocus_m: f64, eye_power: f64) -> f64 {
    pupil_d * defocus_m.abs() / eye_power
}

/// Airy disk diameter ~ 2.44 * lambda * f_number.
pub fn diffraction_spot(pupil_d: f64, wavelength: f64, eye_power: f64) -> f64 {
    let f_number = 1.0 / (eye_power * pupil_d);
    2.44 * wavelength * f_number
}

/// Depth of field around best focus (meters).
/// Returns (near_limit, far_limit); far is f64::INFINITY.
pub fn depth_of_field(pupil_d: f64, max_blur_deg: f64, eye_power: f64, al: f64) -> (f64, f64) {
    let blur_retina = (max_blur_deg.to_radians()).tan() * al;
    let d_tol = blur_retina * eye_power / pupil_d;
    (1.0 / d_tol, f64::INFINITY)
}

// ------------------------------------------------------------ Zernike / PSF

/// Zernike polynomial Z_n^m over unit pupil (rho in \[0,1\]).
pub fn zernike_nm(n: usize, m: i32, rho: f64, theta: f64) -> f64 {
    let am = m.unsigned_abs() as usize;
    let mut r = 0.0;
    for k in 0..=((n - am) / 2) {
        let num = (-1f64).powi(k as i32) * factorial(n - k);
        let den = factorial(k) * factorial((n + am) / 2 - k) * factorial((n - am) / 2 - k);
        r += num / den * rho.powi((n - 2 * k) as i32);
    }
    if m >= 0 {
        r * (m as f64 * theta).cos()
    } else {
        r * ((-m) as f64 * theta).sin()
    }
}

fn factorial(n: usize) -> f64 {
    (1..=n).map(|i| i as f64).product()
}

/// Compute PSF from Zernike coefficients {(n,m): coeff_meters}.
/// Returns normalized PSF array (N x N) and grid coords.
/// Uses a direct DFT-free approach: FFT via naive O(N^4) is too slow,
/// so we compute the PSF by brute-force Fourier transform only for small N;
/// for production sizes this is a research tool, not the hot path.
pub fn wavefront_psf(
    c_coeffs: &[(usize, i32, f64)],
    pupil_d: usize,
    wavelength: f64,
    _eye_power: f64,
) -> (Array2<f64>, (Vec<f64>, Vec<f64>)) {
    use num_complex::Complex;
    let n = pupil_d;
    let k = 2.0 * std::f64::consts::PI / wavelength;
    // pupil function P on N x N grid over [-1,1]
    let mut p = vec![Complex::new(0.0, 0.0); n * n];
    let mut xs = vec![0.0; n];
    let mut ys = vec![0.0; n];
    for i in 0..n {
        let v = -1.0 + 2.0 * i as f64 / (n - 1) as f64;
        xs[i] = v;
        ys[i] = v;
    }
    for iy in 0..n {
        for ix in 0..n {
            let x = xs[ix];
            let y = ys[iy];
            let rho = (x * x + y * y).sqrt();
            if rho > 1.0 {
                continue;
            }
            let theta = y.atan2(x);
            let mut w = 0.0;
            for &(zn, zm, c) in c_coeffs {
                w += c * zernike_nm(zn, zm, rho, theta);
            }
            p[iy * n + ix] = Complex::from_polar(1.0, k * w);
        }
    }
    // PSF = |fftshift(fft2(P))|^2, normalized to unit sum
    let spec = crate::self_::vision::image::fft2_complex(&p, n);
    let shifted = crate::self_::vision::image::fftshift(&spec, n);
    let psf: Vec<f64> = shifted.iter().map(|c| c.norm_sqr()).collect();
    let total: f64 = psf.iter().sum();
    let psf_arr = Array2::from_shape_fn((n, n), |(y, x)| psf[y * n + x] / total);
    (psf_arr, (xs, ys))
}
