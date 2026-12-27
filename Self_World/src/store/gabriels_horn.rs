//! Mirrored Gabriel's horn coordinate geometry for episodic memory.
//!
//! Mirrors `Inner_World/latent_spaces/gabriels_horn.py`:
//! - Encode horn: `x >= 1.0`, `r(x) = 1.0 / x` (finite volume `pi`)
//! - Two mirrored horns joined asymptotically at the mouthpiece (`2 * pi`)
//! - Axial shell `floor(x)` and angular bucket count proportional to `r`
//! - Sleep consolidation drifts entries deeper: `x' = x + decay * (1.0 - r)`

use std::f64::consts::TAU;

/// Default depth scale along the horn axis.
pub const DEFAULT_DEPTH_SCALE: f64 = 10.0;
/// Default pull toward the mouth (`x = 1`) for salient/emotional memories.
pub const DEFAULT_SALIENCE_PULL: f64 = 0.7;
/// Angular bucket count at the mouth (`r = 1`).
pub const DEFAULT_BASE_BUCKETS: usize = 64;
/// Minimum angular bucket count deep in the funnel.
pub const DEFAULT_MIN_BUCKETS: usize = 4;

/// Position of one episode inside the mirrored Gabriel's horn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HornCoordinate {
    pub episode_id: u64,
    pub x: f64,
    pub r: f64,
    pub theta: f64,
    pub shell: i64,
    pub bucket: usize,
}

impl HornCoordinate {
    /// Encode an episode onto the horn from normalized age, salience,
    /// emotional weight, and angular coordinate.
    pub fn encode(
        episode_id: u64,
        age_norm: f64,
        salience: f64,
        emotional_weight: f64,
        theta: f64,
    ) -> Self {
        let age = age_norm.clamp(0.0, 1.0);
        let eff_sal = salience.max(emotional_weight).clamp(0.0, 1.0);
        let x = 1.0 + DEFAULT_DEPTH_SCALE * age * (1.0 - DEFAULT_SALIENCE_PULL * eff_sal);
        let r = 1.0 / x;
        let shell = x.floor() as i64;
        let n_buckets = ((DEFAULT_BASE_BUCKETS as f64) * r)
            .round()
            .max(DEFAULT_MIN_BUCKETS as f64) as usize;
        let angle = theta.rem_euclid(TAU);
        let bucket = ((angle / TAU) * (n_buckets as f64)) as usize % n_buckets;
        Self {
            episode_id,
            x,
            r,
            theta: angle,
            shell,
            bucket,
        }
    }

    /// Invert through the mirror horn to recover axial depth `x` from `r`.
    #[inline]
    pub fn mirror_x(&self) -> f64 {
        1.0 / self.r
    }

    /// Sleep consolidation step: drift deeper along the horn and recompute
    /// shell and angular bucket.
    pub fn consolidate(&self, decay: f64) -> Self {
        let step = decay.max(0.0);
        let new_x = self.x + step * (1.0 - self.r);
        let new_r = 1.0 / new_x;
        let shell = new_x.floor() as i64;
        let n_buckets = ((DEFAULT_BASE_BUCKETS as f64) * new_r)
            .round()
            .max(DEFAULT_MIN_BUCKETS as f64) as usize;
        let bucket = ((self.theta / TAU) * (n_buckets as f64)) as usize % n_buckets;
        Self {
            episode_id: self.episode_id,
            x: new_x,
            r: new_r,
            theta: self.theta,
            shell,
            bucket,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirror_round_trip_and_emotional_pull() {
        let emo = HornCoordinate::encode(1, 0.8, 0.2, 0.9, 1.0);
        let plain = HornCoordinate::encode(2, 0.8, 0.2, 0.0, 1.0);
        assert!(emo.x < plain.x);
        assert!((emo.mirror_x() - emo.x).abs() < 1e-12);
        let consolidated = plain.consolidate(0.5);
        assert!(consolidated.x > plain.x);
        assert!(consolidated.r < plain.r);
    }
}
