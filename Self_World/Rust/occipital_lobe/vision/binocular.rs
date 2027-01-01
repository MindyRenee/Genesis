//! Binocular vision: two eyes, vergence, stereopsis.
//! Port of eye/binocular.py — vergence emerges geometrically; retinal
//! disparity -> depth estimate.

use crate::occipital_lobe::vision::eye::{Eye, SceneObject};

/// BinocularEye.
pub struct BinocularEye {
    pub ipd: f64,
    pub left: Eye,
    pub right: Eye,
    pub px_per_deg: f64,
}

/// StereoResult.
pub struct StereoResult {
    pub idx: usize,
    pub disparity_px: f64,
    pub disparity_deg: f64,
    pub depth_est_m: f64,
    pub depth_true_m: f64,
}

/// BinocularState.
pub struct BinocularState {
    pub t: f64,
    pub vergence_deg: f64,
    pub version_deg: f64,
    pub fixation_distance_m: f64,
    pub stereo: Vec<StereoResult>,
}

impl BinocularEye {
    pub const IPD_M: f64 = 0.063;

    /// New.
    pub fn new(seed: u64) -> Self {
        Self::with_params(seed, Self::IPD_M)
    }

    /// With params.
    pub fn with_params(seed: u64, ipd_m: f64) -> Self {
        let left = Eye::new(seed);
        let right = Eye::new(seed + 1);
        let px_per_deg = left.px_per_deg;
        Self {
            ipd: ipd_m,
            left,
            right,
            px_per_deg,
        }
    }

    /// Scene objects in an eye's local frame (eye at world x = eye_x).
    fn local_objects(objects: &[SceneObject], eye_x: f64) -> Vec<SceneObject> {
        objects
            .iter()
            .map(|o| {
                SceneObject::with_color(
                    o.x - eye_x,
                    o.y,
                    o.z,
                    o.intensity,
                    o.size_deg,
                    o.rgb,
                    o.spectrum.clone(),
                )
            })
            .collect()
    }

    /// Advance both eyes one timestep on the shared scene.
    pub fn step(&mut self, objects: &[SceneObject], dt: f64) -> BinocularState {
        let left_objs = Self::local_objects(objects, -self.ipd / 2.0);
        let right_objs = Self::local_objects(objects, self.ipd / 2.0);

        let st_l = self.left.step(&left_objs, dt);
        let st_r = self.right.step(&right_objs, dt);

        // vergence: left azimuth - right azimuth (positive = convergence)
        let vergence = st_l.gaze_az_deg - st_r.gaze_az_deg;
        let version = 0.5 * (st_l.gaze_az_deg + st_r.gaze_az_deg);

        // fixation distance from vergence: each eye toes in by phi/2,
        // so z = (ipd/2) / tan(phi/2) for a midline fixation point.
        let phi = vergence.to_radians();
        let z_fix = if phi.abs() > 1e-4 {
            self.ipd / (2.0 * (phi / 2.0).tan())
        } else {
            f64::INFINITY
        };

        let stereo = self.stereopsis(objects, z_fix);
        BinocularState {
            t: st_l.t,
            vergence_deg: vergence,
            version_deg: version,
            fixation_distance_m: z_fix,
            stereo,
        }
    }

    /// Retinal disparity -> depth for each object (correspondence assumed).
    fn stereopsis(&self, objects: &[SceneObject], z_fix: f64) -> Vec<StereoResult> {
        let mut out = Vec::with_capacity(objects.len());
        for (i, o) in objects.iter().enumerate() {
            let lo = Self::local_objects(std::slice::from_ref(o), -self.ipd / 2.0).remove(0);
            let ro = Self::local_objects(std::slice::from_ref(o), self.ipd / 2.0).remove(0);
            let pl = self.left.object_px(&lo);
            let pr = self.right.object_px(&ro);
            let (Some(pl), Some(pr)) = (pl, pr) else {
                out.push(StereoResult {
                    idx: i,
                    disparity_px: f64::NAN,
                    disparity_deg: f64::NAN,
                    depth_est_m: f64::NAN,
                    depth_true_m: f64::NAN,
                });
                continue;
            };
            // retinal disparity = left-eye px minus right-eye px
            let disp_px = pl.0 - pr.0;
            let disp_rad = (disp_px / self.px_per_deg).to_radians();
            // d = IPD/Z_obj - IPD/Z_fix -> 1/Z_obj = d/IPD + 1/Z_fix
            let inv_z = if z_fix.is_finite() {
                disp_rad / self.ipd + 1.0 / z_fix
            } else {
                disp_rad / self.ipd
            };
            let z_est = if inv_z.abs() > 1e-9 {
                1.0 / inv_z
            } else {
                f64::INFINITY
            };
            out.push(StereoResult {
                idx: i,
                disparity_px: disp_px,
                disparity_deg: disp_rad.to_degrees(),
                depth_est_m: z_est,
                depth_true_m: (o.x.powi(2) + o.y.powi(2) + o.z.powi(2)).sqrt(),
            });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_objects_shifts_positions_without_changing_scene() {
        let obj = SceneObject::with_color(0.2, 0.1, 2.0, 3.0, 0.5, Some([1.0, 0.5, 0.2]), None);
        let left = BinocularEye::local_objects(std::slice::from_ref(&obj), -0.0315);
        let right = BinocularEye::local_objects(std::slice::from_ref(&obj), 0.0315);

        assert!((left[0].x - (obj.x + 0.0315)).abs() < 1e-12);
        assert!((right[0].x - (obj.x - 0.0315)).abs() < 1e-12);
        assert_eq!(left[0].y, obj.y);
        assert_eq!(left[0].z, obj.z);
        assert_eq!(left[0].intensity, obj.intensity);
        assert_eq!(left[0].size_deg, obj.size_deg);
        assert_eq!(left[0].rgb, obj.rgb);
        assert!(left[0].spectrum.is_none());
    }

    #[test]
    fn stereopsis_estimates_midline_depth_from_disparity() {
        let bin = BinocularEye::new(1);
        let obj = SceneObject::new(0.0, 0.0, 2.0, 5.0, 0.5);
        let results = bin.stereopsis(std::slice::from_ref(&obj), f64::INFINITY);

        assert_eq!(results.len(), 1);
        let r = &results[0];
        assert_eq!(r.idx, 0);
        assert!(r.disparity_px > 0.0, "disparity_px={}", r.disparity_px);
        assert!(r.disparity_deg > 0.0, "disparity_deg={}", r.disparity_deg);
        assert!(
            (r.depth_est_m - 2.0).abs() < 1e-9,
            "depth_est_m={}",
            r.depth_est_m
        );
        assert!((r.depth_true_m - 2.0).abs() < 1e-9);
    }

    #[test]
    fn stereopsis_marks_object_outside_field_as_nan() {
        let bin = BinocularEye::new(1);
        let behind = SceneObject::new(0.0, 0.0, -1.0, 1.0, 0.5);
        let results = bin.stereopsis(std::slice::from_ref(&behind), f64::INFINITY);

        assert_eq!(results.len(), 1);
        assert!(results[0].disparity_px.is_nan());
        assert!(results[0].depth_est_m.is_nan());
        assert!(results[0].depth_true_m.is_nan());
    }

    #[test]
    fn step_reports_state_and_stereo_for_scene() {
        let mut bin = BinocularEye::with_params(2, BinocularEye::IPD_M);
        let objects = vec![SceneObject::new(0.0, 0.0, 2.0, 5.0, 0.5)];

        let state = bin.step(&objects, 0.016);
        assert!(state.t > 0.0);
        assert!(state.vergence_deg.is_finite());
        assert!(state.version_deg.is_finite());
        assert_eq!(state.stereo.len(), 1);
        assert_eq!(state.stereo[0].idx, 0);
        assert!((state.stereo[0].depth_true_m - 2.0).abs() < 1e-9);

        let empty = bin.step(&[], 0.016);
        assert!(empty.stereo.is_empty());
    }
}
