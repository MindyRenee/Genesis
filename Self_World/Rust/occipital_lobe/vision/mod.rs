//! Eye — the organ of sight as mathematics.
//!
//! Port of the `eye-rs` crate (`/home/mindy/Occipital/eye-rs`), which is
//! itself the Rust port of the Python `eye` package: same models, same
//! verified defaults. The device front ends stay outside this module —
//! `genesis-retina` owns the camera, `occipital_lobe/sight` owns the optic-nerve
//! segment, and the temporal/perceptual modules own recognition — so
//! this module is the mathematical eye only: optics, accommodation,
//! pupil, retina, eye movements, color, and the closed-loop [`Eye`].
//!
//! The cortical readout lives alongside this module in
//! [`crate::occipital_lobe`] (Retinex illumination, V1→V4 form
//! analysis, and the scene percept); [`crate::daemon::optic_nerve`]
//! carries the subcortical channels. This module is the eye itself.

pub mod accommodation;
pub mod binocular;
pub mod color;
pub mod eye;
pub mod eyelid;
pub mod image;
pub mod iop;
pub mod motion;
pub mod neural;
pub mod optics;
pub mod organs;
pub mod phototransduction;
pub mod pupil;
pub mod retina;
pub mod saccade;
pub mod tearfilm;

pub use binocular::BinocularEye;
pub use eye::{Eye, Frame, FrameState, SceneObject, StepState};

#[cfg(test)]
mod tests {
    use super::*;

    // The closed-loop `step`/`perceive_frame` path runs the full retinal
    // cascade (128x128 grid, FFT PSF, phototransduction) and is far too
    // slow for a debug-profile unit test — it is exercised by the eye's
    // own verification harness instead. These tests pin the cheap
    // optical surface the eye is built on.

    #[test]
    fn eye_models_defocus_and_accommodation() {
        let eye = Eye::new(7);
        assert!(eye.defocus(1.0).is_finite());
        let needed = eye.required_lens_power(0.5);
        assert!((5.0..=35.0).contains(&needed));
        assert!(eye.pupil_mm.is_finite());
        assert!(eye.lens_power.is_finite());
    }

    #[test]
    fn binocular_eye_pairs_two_eyes() {
        let eyes = BinocularEye::new(11);
        assert!((BinocularEye::IPD_M - eyes.ipd).abs() < 1e-12);
        assert!(eyes.left.pupil_mm.is_finite());
        assert!(eyes.right.pupil_mm.is_finite());
        assert!(eyes.px_per_deg > 0.0);
    }

    #[test]
    fn focused_distance_is_infinite_at_rest_and_tracks_lens_power() {
        let mut eye = Eye::new(7);
        // Resting lens is focused at infinity.
        assert!(eye.focused_distance().is_infinite());
        // Over-accommodating focuses at a finite near distance.
        eye.lens_power = 25.0;
        let d = eye.focused_distance();
        assert!(d.is_finite() && (0.05..1.0).contains(&d), "d={d}");
    }

    #[test]
    fn voluntary_focus_request_is_stored_and_clearable() {
        let mut eye = Eye::new(7);
        assert!(eye.focus_target.is_none());
        eye.set_focus_distance(0.5);
        assert_eq!(eye.focus_target, Some(0.5));
        // Non-positive / non-finite distances relax to infinity.
        eye.set_focus_distance(0.0);
        assert_eq!(eye.focus_target, Some(f64::INFINITY));
        eye.clear_focus();
        assert!(eye.focus_target.is_none());
    }

    #[test]
    fn scene_object_channels_are_finite() {
        let obj = SceneObject::new(0.3, 0.1, 0.5, 5.0, 0.8);
        assert!(obj.channels.lum.is_finite());
        assert!(obj.channels.l.is_finite());
        assert!(obj.channels.rod.is_finite());
    }
}
