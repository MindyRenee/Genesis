//! Neural population coding: Fisher information, noise correlations,
//! efficient coding, gaze/feature decoders. Port of eye/neural.py.
//! Uses nalgebra for the NxN covariance algebra.

use nalgebra::{DMatrix, DVector, SymmetricEigen};
use ndarray::Array2;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;

/// Population of neurons with Gaussian tuning curves.
pub struct NeuralPopulation {
    pub n: usize,
    pub pref: Vec<f64>,
    pub width: f64,
}

#[derive(Clone, Copy, PartialEq)]
/// CorrType.
pub enum CorrType {
    None,
    Uniform,
    Differential,
}

impl NeuralPopulation {
    /// New.
    pub fn new(n_neurons: usize, pref_range: (f64, f64), tuning_width: f64, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let pref = (0..n_neurons)
            .map(|_| rng.random_range(pref_range.0..pref_range.1))
            .collect();
        Self {
            n: n_neurons,
            pref,
            width: tuning_width,
        }
    }

    /// Mean response of each neuron to stimulus s.
    pub fn tuning(&self, s: f64) -> Vec<f64> {
        self.pref
            .iter()
            .map(|&p| (-0.5 * ((s - p) / self.width).powi(2)).exp())
            .collect()
    }

    /// df_i/ds at stimulus s.
    pub fn tuning_derivative(&self, s: f64) -> Vec<f64> {
        self.tuning(s)
            .iter()
            .zip(&self.pref)
            .map(|(&f, &p)| f * (-(s - p) / self.width.powi(2)))
            .collect()
    }

    /// Noise covariance matrix Q (n x n, row-major).
    pub fn noise_covariance(
        &self,
        s: f64,
        var: f64,
        corr: CorrType,
        corr_strength: f64,
    ) -> Vec<f64> {
        let n = self.n;
        let mut q = vec![0.0; n * n];
        match corr {
            CorrType::Uniform => {
                // var * [(1-rho) I + rho J] — unit diagonal, uniform
                // correlation rho between every pair of neurons.
                let rho = corr_strength;
                for i in 0..n {
                    for j in 0..n {
                        q[i * n + j] = var * ((if i == j { 1.0 } else { 0.0 }) * (1.0 - rho) + rho);
                    }
                }
            }
            _ => {
                for i in 0..n {
                    q[i * n + i] = var;
                }
            }
        }
        if corr == CorrType::Differential {
            let fp = self.tuning_derivative(s);
            let norm: f64 = fp.iter().map(|v| v * v).sum::<f64>() + 1e-12;
            for i in 0..n {
                for j in 0..n {
                    q[i * n + j] += corr_strength * fp[i] * fp[j] / norm;
                }
            }
        }
        q
    }

    /// Linear Fisher information I_F = f'^T Q^{-1} f'.
    pub fn fisher_information(&self, s: f64, var: f64, corr: CorrType, corr_strength: f64) -> f64 {
        let fp = DVector::from_vec(self.tuning_derivative(s));
        let n = self.n;
        let qv = self.noise_covariance(s, var, corr, corr_strength);
        let q = DMatrix::from_fn(n, n, |i, j| qv[i * n + j]);
        let qi = q.clone().try_inverse().unwrap_or_else(|| {
            // pinv fallback: eigenvalue-clipped inverse
            let eig = SymmetricEigen::new(q.clone());
            let evals = &eig.eigenvalues;
            let evecs = &eig.eigenvectors;
            let mut inv = DMatrix::zeros(n, n);
            for k in 0..n {
                let lam = evals[k].abs().max(1e-12);
                let v = evecs.column(k);
                inv += v * v.transpose() / lam;
            }
            inv
        });
        (fp.transpose() * qi * fp)[0]
    }
}

/// Compare Fisher information under different correlation structures.
pub fn information_limiting_analysis(
    n_neurons: usize,
    s: f64,
    corr_strength: f64,
    seed: u64,
) -> [(CorrType, f64); 3] {
    let pop = NeuralPopulation::new(n_neurons, (-10.0, 10.0), 1.0, seed);
    [
        (
            CorrType::None,
            pop.fisher_information(s, 0.1, CorrType::None, corr_strength),
        ),
        (
            CorrType::Uniform,
            pop.fisher_information(s, 0.1, CorrType::Uniform, corr_strength),
        ),
        (
            CorrType::Differential,
            pop.fisher_information(s, 0.1, CorrType::Differential, corr_strength),
        ),
    ]
}

/// Read out 'where the eye is looking' from a ganglion response map.
/// Returns ((cx, cy) centroid, (peak_x, peak_y), peak_value), all in
/// normalized \[0,1\] coordinates.
pub fn decode_gaze(ganglion: &Array2<f64>) -> ((f64, f64), (f64, f64), f64) {
    let total: f64 = ganglion.iter().sum();
    let (h, w) = ganglion.dim();
    if total <= 0.0 {
        return ((0.5, 0.5), (0.5, 0.5), 0.0);
    }
    let mut cx = 0.0;
    let mut cy = 0.0;
    for y in 0..h {
        for x in 0..w {
            cx += ganglion[[y, x]] * x as f64;
            cy += ganglion[[y, x]] * y as f64;
        }
    }
    cx /= total * w as f64;
    cy /= total * h as f64;
    let mut max_v = f64::NEG_INFINITY;
    let mut max_idx = (0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            if ganglion[[y, x]] > max_v {
                max_v = ganglion[[y, x]];
                max_idx = (y, x);
            }
        }
    }
    (
        (cx, cy),
        (max_idx.1 as f64 / w as f64, max_idx.0 as f64 / h as f64),
        max_v,
    )
}

/// ML readout: stimulus s on grid whose mean tuning best matches response.
/// Returns (best_s, best_score).
pub fn decode_feature(
    pop: &NeuralPopulation,
    response: &[f64],
    s_grid: Option<&[f64]>,
) -> (f64, f64) {
    let grid_storage;
    let grid: &[f64] = match s_grid {
        Some(g) => g,
        None => {
            let lo = pop.pref.iter().cloned().fold(f64::INFINITY, f64::min) - 2.0;
            let hi = pop.pref.iter().cloned().fold(f64::NEG_INFINITY, f64::max) + 2.0;
            grid_storage = (0..400)
                .map(|i| lo + (hi - lo) * i as f64 / 399.0)
                .collect::<Vec<_>>();
            &grid_storage
        }
    };
    let mean: f64 = response.iter().sum::<f64>() / response.len() as f64;
    let resp: Vec<f64> = response.iter().map(|v| v - mean).collect();
    let resp_norm: f64 = resp.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut best_s = 0.0;
    let mut best_score = f64::NEG_INFINITY;
    for &s in grid {
        let f = pop.tuning(s);
        let fmean: f64 = f.iter().sum::<f64>() / f.len() as f64;
        let fc: Vec<f64> = f.iter().map(|v| v - fmean).collect();
        let f_norm: f64 = fc.iter().map(|v| v * v).sum::<f64>().sqrt();
        let denom = f_norm * resp_norm;
        if denom <= 0.0 {
            continue;
        }
        let dot: f64 = fc.iter().zip(&resp).map(|(a, b)| a * b).sum();
        let score = dot / denom;
        if score > best_score {
            best_score = score;
            best_s = s;
        }
    }
    (best_s, best_score)
}

/// Efficient-coding filters: principal components of stimulus covariance,
/// whitened by 1/sqrt(eigenvalue). Returns W (n_neurons x n_stim) row-major.
/// Short or non-finite covariance input returns a zero matrix of that shape
/// instead of panicking.
pub fn efficient_coding_filters(natural_cov: &[f64], n: usize, n_neurons: usize) -> Vec<f64> {
    let Some(out_len) = n_neurons.checked_mul(n) else {
        return Vec::new();
    };
    let Some(cov_len) = n.checked_mul(n) else {
        return vec![0.0; out_len];
    };
    if n == 0 || n_neurons == 0 || natural_cov.len() < cov_len {
        return vec![0.0; out_len];
    }
    let cov_slice = &natural_cov[..cov_len];
    if cov_slice.iter().any(|v| !v.is_finite()) {
        return vec![0.0; out_len];
    }
    let cov = DMatrix::from_fn(n, n, |i, j| cov_slice[i * n + j]);
    let eig = SymmetricEigen::new(cov);
    let evals = eig.eigenvalues;
    let evecs = eig.eigenvectors;
    // sort descending by eigenvalue
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| evals[b].total_cmp(&evals[a]));
    let mut w = vec![0.0; out_len];
    for i in 0..n_neurons.min(n) {
        let k = order[i];
        let lam = evals[k].max(1e-12).sqrt();
        for j in 0..n {
            w[i * n + j] = evecs[(j, k)] / lam;
        }
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn efficient_coding_filters_short_input_returns_zeros() {
        let w = efficient_coding_filters(&[1.0, 0.0], 2, 3);
        assert_eq!(w.len(), 6);
        assert!(w.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn efficient_coding_filters_non_finite_input_returns_zeros() {
        let nan_cov = [1.0, f64::NAN, f64::NAN, 1.0];
        let w = efficient_coding_filters(&nan_cov, 2, 2);
        assert_eq!(w.len(), 4);
        assert!(w.iter().all(|v| *v == 0.0));

        let inf_cov = [1.0, 0.0, 0.0, f64::INFINITY];
        let w = efficient_coding_filters(&inf_cov, 2, 2);
        assert_eq!(w.len(), 4);
        assert!(w.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn efficient_coding_filters_handles_finite_covariance() {
        let cov = [4.0, 1.0, 1.0, 3.0];
        let w = efficient_coding_filters(&cov, 2, 2);
        assert_eq!(w.len(), 4);
        assert!(w.iter().all(|v| v.is_finite()));
        assert!(w.iter().any(|v| *v != 0.0));
    }
}
