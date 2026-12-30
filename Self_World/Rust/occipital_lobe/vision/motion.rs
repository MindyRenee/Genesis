//! Motion vision: direction-selective ganglion cells + global flow.
//! Port of eye/motion.py — Reichardt correlator + Lucas-Kanade.

use ndarray::Array2;

use crate::occipital_lobe::vision::image;

fn prep(img: &Array2<f64>, sigma: f64) -> Array2<f64> {
    let f = image::gaussian_filter(img, sigma);
    let mean = f.mean().unwrap_or(0.0);
    f.mapv(|v| v - mean)
}

/// Reichardt-style direction-selective energy map.
/// Returns (directions, G, G) array — positive in preferred direction.
pub fn direction_selective_response(
    img_prev: &Array2<f64>,
    img_cur: &Array2<f64>,
    dt: f64,
    directions: usize,
    sigma: f64,
    tau: Option<f64>,
    speed_px: f64,
) -> Vec<Array2<f64>> {
    let tau = tau.unwrap_or(dt);
    let i0 = prep(img_prev, sigma);
    let i1 = prep(img_cur, sigma);
    let g = i1.nrows();
    let offset = ((speed_px * tau / dt).round() as isize).max(1);

    let mut out = Vec::with_capacity(directions);
    for k in 0..directions {
        let th = 2.0 * std::f64::consts::PI * k as f64 / directions as f64;
        let dx = offset as f64 * th.cos();
        let dy = offset as f64 * th.sin();
        let prev_shift = image::shift_bilinear(&i0, dy, dx);
        let cur_shift = image::shift_bilinear(&i1, dy, dx);
        let mut ch = Array2::zeros((g, g));
        for y in 0..g {
            for x in 0..g {
                ch[[y, x]] = i1[[y, x]] * prev_shift[[y, x]] - i0[[y, x]] * cur_shift[[y, x]];
            }
        }
        out.push(ch);
    }
    out
}

/// Scalar motion energy + dominant direction per pixel.
/// Returns (energy, direction_deg) maps.
pub fn motion_energy(
    img_prev: &Array2<f64>,
    img_cur: &Array2<f64>,
    dt: f64,
    sigma: f64,
    tau: Option<f64>,
    speed_px: f64,
) -> (Array2<f64>, Array2<f64>) {
    let ds = direction_selective_response(img_prev, img_cur, dt, 8, sigma, tau, speed_px);
    let (g, _) = ds[0].dim();
    let mut energy = Array2::zeros((g, g));
    let mut direction = Array2::zeros((g, g));
    for y in 0..g {
        for x in 0..g {
            let mut best = f64::NEG_INFINITY;
            let mut bk = 0usize;
            for (k, ch) in ds.iter().enumerate() {
                if ch[[y, x]] > best {
                    best = ch[[y, x]];
                    bk = k;
                }
            }
            energy[[y, x]] = best.max(0.0);
            direction[[y, x]] = (bk as f64) * 45.0; // 8 directions over 360 deg
        }
    }
    (energy, direction)
}

/// Global translational optical flow via brightness constancy.
/// Returns (u_px_per_s, v_px_per_s).
pub fn lucas_kanade_flow(
    img_prev: &Array2<f64>,
    img_cur: &Array2<f64>,
    dt: f64,
    sigma: f64,
) -> (f64, f64) {
    let i0 = image::gaussian_filter(img_prev, sigma);
    let i1 = image::gaussian_filter(img_cur, sigma);
    let it = (&i1 - &i0).mapv(|v| v / dt);
    let (iy, ix) = image::gradient(&i0);

    let mut a11 = 0.0;
    let mut a12 = 0.0;
    let mut a22 = 0.0;
    let mut b1 = 0.0;
    let mut b2 = 0.0;
    for y in 0..i0.nrows() {
        for x in 0..i0.ncols() {
            let ixv = ix[[y, x]];
            let iyv = iy[[y, x]];
            let itv = it[[y, x]];
            a11 += ixv * ixv;
            a12 += ixv * iyv;
            a22 += iyv * iyv;
            b1 += -ixv * itv;
            b2 += -iyv * itv;
        }
    }
    // solve [[a11+eps, a12],[a12, a22+eps]] [u,v] = [b1,b2]
    let eps = 1e-9;
    let m11 = a11 + eps;
    let m22 = a22 + eps;
    let det = m11 * m22 - a12 * a12;
    if det.abs() < 1e-18 {
        return (0.0, 0.0);
    }
    let u = (b1 * m22 - a12 * b2) / det;
    let v = (m11 * b2 - a12 * b1) / det;
    (u, v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    fn spot(cx: f64, cy: f64) -> Array2<f64> {
        let mut img = Array2::zeros((32, 32));
        image::add_gaussian_spot(&mut img, cx, cy, 2.0, 1.0);
        img
    }

    #[test]
    fn lucas_kanade_flow_is_zero_for_static_and_blank_frames() {
        let img = spot(16.0, 16.0);
        let (u, v) = lucas_kanade_flow(&img, &img, 1.0, 1.0);
        assert!(u.abs() < 1e-9, "u={u}");
        assert!(v.abs() < 1e-9, "v={v}");

        let blank = Array2::zeros((8, 8));
        let (u, v) = lucas_kanade_flow(&blank, &blank, 1.0, 0.0);
        assert_eq!((u, v), (0.0, 0.0));
    }

    #[test]
    fn lucas_kanade_flow_follows_right_down_shift() {
        let prev = spot(14.0, 15.0);
        let cur = image::shift_bilinear(&prev, 1.0, 2.0);
        let (u, v) = lucas_kanade_flow(&prev, &cur, 1.0, 1.0);
        assert!(u > 0.0, "u={u}");
        assert!(v > 0.0, "v={v}");
    }

    #[test]
    fn direction_selective_response_prefers_motion_direction() {
        let prev = spot(12.0, 16.0);
        let cur = image::shift_bilinear(&prev, 0.0, 1.0);
        let responses = direction_selective_response(&prev, &cur, 1.0, 8, 1.0, Some(1.0), 1.0);
        assert_eq!(responses.len(), 8);
        for ch in &responses {
            assert_eq!(ch.dim(), (32, 32));
            assert!(ch.iter().all(|v| v.is_finite()));
        }

        let sum = |a: &Array2<f64>| a.iter().sum::<f64>();
        assert!(
            sum(&responses[0]) > sum(&responses[4]),
            "rightward motion should prefer the +x channel"
        );

        let (energy, direction) = motion_energy(&prev, &cur, 1.0, 1.0, None, 1.0);
        assert_eq!(energy.dim(), (32, 32));
        assert_eq!(direction.dim(), (32, 32));
        assert!(energy.iter().all(|v| *v >= 0.0 && v.is_finite()));
        assert!(energy.iter().sum::<f64>() > 0.0);
        assert!(
            direction
                .iter()
                .all(|v| *v >= 0.0 && *v <= 315.0 && (*v % 45.0).abs() < 1e-9)
        );
    }
}
