//! The eye in closed loop — optics, gaze, pupil, lens, retina, and
//! the neural readout integrated into one organ.
//! Port of the eye-rs crate — same state machine, same verified defaults.
//!
//!   Scene objects -> attention + saccade (main sequence, minimum-jerk,
//!   Listing's law, first-passage latency)
//!   -> gaze state -> pupil -> lens power (accommodation)
//!   -> retinal image (pinhole + defocus/diffraction)
//!   -> lid transmission -> phototransduction (LUT steady state)
//!   -> DoG ganglion -> opponent color -> motion (Reichardt + LK + CD)
//!   -> population decode -> detection/focus outputs

use ndarray::{Array2, Array3};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde::Serialize;

use crate::occipital_lobe::vision::accommodation::AccommodationSystem;
use crate::occipital_lobe::vision::color::{self, Channels, Opponent};
use crate::occipital_lobe::vision::eyelid::BlinkGenerator;
use crate::occipital_lobe::vision::image;
use crate::occipital_lobe::vision::motion;
use crate::occipital_lobe::vision::neural;
use crate::occipital_lobe::vision::optics::{self, Element};
use crate::occipital_lobe::vision::phototransduction::{Phototransduction, SuppressionLut};
use crate::occipital_lobe::vision::pupil::PupilLightReflex;
use crate::occipital_lobe::vision::retina;
use crate::occipital_lobe::vision::saccade;

/// A point-like or extended object in the visual field.
#[derive(Clone, Debug)]
pub struct SceneObject {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub intensity: f64,
    pub size_deg: f64,
    pub rgb: Option<[f64; 3]>,
    pub spectrum: Option<Vec<f64>>,
    /// channel weights per unit intensity: cones L/M/S, rod, photopic lum
    pub channels: Channels,
    pub lms: [f64; 3],
    pub opponent: Option<Opponent>,
}

impl SceneObject {
    pub fn new(x: f64, y: f64, z: f64, intensity: f64, size_deg: f64) -> Self {
        Self::with_color(x, y, z, intensity, size_deg, None, None)
    }

    pub fn with_color(
        x: f64,
        y: f64,
        z: f64,
        intensity: f64,
        size_deg: f64,
        rgb: Option<[f64; 3]>,
        spectrum: Option<Vec<f64>>,
    ) -> Self {
        let ch = if let Some(spec) = &spectrum {
            let wl = color::wavelength_grid();
            color::spectrum_channels(spec, &wl)
        } else if let Some(rgb) = rgb {
            color::rgb_channels(rgb)
        } else {
            color::neutral_channels(1.0)
        };
        let channels = Channels {
            l: ch.l * intensity,
            m: ch.m * intensity,
            s: ch.s * intensity,
            rod: ch.rod * intensity,
            lum: ch.lum * intensity,
        };
        let lms = [channels.l, channels.m, channels.s];
        let opponent = Some(color::opponent_channels(lms));
        Self {
            x,
            y,
            z,
            intensity,
            size_deg,
            rgb,
            spectrum,
            channels,
            lms,
            opponent,
        }
    }

    /// Head-relative azimuth/elevation (degrees) and axial distance z.
    pub fn angles(&self) -> (f64, f64, f64) {
        (
            self.x.atan2(self.z).to_degrees(),
            self.y.atan2(self.z).to_degrees(),
            self.z,
        )
    }
}

/// In-flight or pending eye movement (saccade state machine node).
#[derive(Clone, Copy)]
struct EyeMove {
    az0: f64,
    el0: f64,
    az1: f64,
    el1: f64,
    duration: f64,
    elapsed: f64,
    t_fire: f64,
}

/// Hardware abstraction for the "eye" device (webcam exposure/sharpness).
pub trait EyeDevice {
    fn set_exposure(&mut self, value: f64);
    fn set_sharpness(&mut self, value: i32);
}

/// The whole eye as one dynamical system.
pub struct Eye {
    pub al: f64,
    pub cornea_power: f64,
    pub lens_power: f64,
    pub lens_rest: f64,
    pub pupil_mm: f64,
    pub pupil_tau: f64,
    pub acc_tau: f64,
    pub n_cells: usize,
    pub detection_thresh: f64,
    pub photon_gain: f64,
    pub rod_gain: f64,
    rng: StdRng,
    lut: SuppressionLut,
    pub blink: BlinkGenerator,
    pub t: f64,
    prev_signal: Option<Array2<f64>>,
    /// Photoreceptor gain the stored `prev_signal` was computed under —
    /// motion is only meaningful between frames in the same gain domain.
    prev_gain: Option<f64>,
    prev_gaze: Option<(f64, f64)>,
    pub px_per_deg: f64,
    pub tremor_sigma_deg: f64,
    pub gaze_az: f64,
    pub gaze_el: f64,
    pub gaze_torsion: f64,
    sac: Option<EyeMove>,
    pending: Option<EyeMove>,
    best_sharp: f64,
    pending_color: Option<(Array2<f64>, Array2<f64>)>,
    /// The afferent maps from the most recent `perceive_frame`/`step` —
    /// the retinogeniculate signal cortex reads.
    pub last_afferents: Option<AfferentMaps>,
    /// bottom-up attention point in gaze angles (deg) — set by the
    /// caller from e.g. face detection on live frames
    attention: Option<(f64, f64)>,
    /// Voluntary focus request — object distance (m) the ciliary
    /// muscle is driven to. `None` = no override: scene attention
    /// (`step`) or rest (`perceive_frame`) holds the lens.
    pub focus_target: Option<f64>,
    /// Pupillary light reflex — the delayed brainstem controller that
    /// owns `pupil_mm` (driven in `pupil_step`).
    pub plr: PupilLightReflex,
    /// Accommodation controller — Smith-predictor dual integrator that
    /// owns `lens_power` (driven in `accommodation_step`).
    pub acc_sys: AccommodationSystem,
}

pub const F_POST_M: f64 = 0.017;
pub const RETINA_W_M: f64 = 0.024;
pub const GRID: usize = 128;
pub const FOVEA_DEG: f64 = 2.5;
pub const SACCADE_SUPPRESS_S: f64 = 0.040;
pub const LATENCY_MEAN_S: f64 = 0.18;
/// Scene luminance is scaled into the pupillary reflex's operating
/// range before it drives the iris — `scene_lum` sums object
/// luminances, roughly 4x the PLR model's midrange unit.
const PLR_LUM_SCALE: f64 = 0.25;
/// Angular blur (deg) tolerated inside the depth of field — within it
/// the lens holds instead of hunting for the exact focus distance.
const DOF_BLUR_DEG: f64 = 0.1;

/// (luminance image, per-object blur sigmas, LMS cone images, rod image).
type RetinalImage = (Array2<f64>, Vec<(f64, f64)>, [Array2<f64>; 3], Array2<f64>);

impl Eye {
    pub fn new(seed: u64) -> Self {
        Self::with_params(seed, 0.024, 43.0, 18.0, 0.15, 0.4, 128, 0.02, 1.0, 200.0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_params(
        seed: u64,
        al: f64,
        cornea_power: f64,
        lens_rest: f64,
        pupil_tau: f64,
        acc_tau: f64,
        n_cells: usize,
        detection_thresh: f64,
        photon_gain: f64,
        rod_gain: f64,
    ) -> Self {
        let pt = Phototransduction::new();
        let lut = pt.build_lut(4096);
        let px_per_deg = F_POST_M * (std::f64::consts::PI / 180.0) / RETINA_W_M * GRID as f64;
        let mut plr = PupilLightReflex::new();
        plr.tau_m = pupil_tau;
        let acc_sys =
            AccommodationSystem::with_params(lens_rest, 35.0 - lens_rest, acc_tau, 0.30);
        Self {
            al,
            cornea_power,
            lens_power: lens_rest,
            lens_rest,
            pupil_mm: 7.0,
            pupil_tau,
            acc_tau,
            n_cells,
            detection_thresh,
            photon_gain,
            rod_gain,
            rng: StdRng::seed_from_u64(seed),
            lut,
            blink: BlinkGenerator::new(0.25, 0.08, 0.15, 0.02, seed),
            t: 0.0,
            prev_signal: None,
            prev_gain: None,
            prev_gaze: None,
            px_per_deg,
            tremor_sigma_deg: 0.003,
            gaze_az: 0.0,
            gaze_el: 0.0,
            gaze_torsion: 0.0,
            sac: None,
            pending: None,
            best_sharp: 0.0,
            pending_color: None,
            last_afferents: None,
            attention: None,
            focus_target: None,
            plr,
            acc_sys,
        }
    }

    /// Set/clear the attention point (gaze angles, degrees).
    /// The eye will saccade toward it using the same machinery as scenes.
    pub fn set_attention(&mut self, az_deg: f64, el_deg: f64) {
        self.attention = Some((az_deg, el_deg));
    }

    pub fn clear_attention(&mut self) {
        self.attention = None;
    }

    /// Drive the lens toward an object distance in metres — the
    /// mathematical eye's own accommodation channel (for example the
    /// body's tonic ciliary report mirrored onto the eye). Non-finite
    /// or non-positive distances relax to infinity. The slew runs on
    /// the eye's own accommodation tau, faster in than out.
    pub fn set_focus_distance(&mut self, meters: f64) {
        self.focus_target = Some(if meters.is_finite() && meters > 0.0 {
            meters
        } else {
            f64::INFINITY
        });
    }

    /// Release the voluntary focus request — scene-driven
    /// accommodation (`step`) or rest (`perceive_frame`) resumes.
    pub fn clear_focus(&mut self) {
        self.focus_target = None;
    }

    // ------------------------------------------------------ optical state
    fn elements(&self) -> Vec<Element> {
        optics::schematic_eye(self.al, self.lens_power, self.cornea_power)
    }

    /// Dioptric defocus for an object at object_distance (m).
    pub fn defocus(&self, object_distance: f64) -> f64 {
        optics::defocus_diopters(&self.elements(), object_distance)
    }

    /// Lens power that brings an object at object_distance to focus.
    pub fn required_lens_power(&self, object_distance_m: f64) -> f64 {
        // bisection on [5, 35] D (defocus is monotonic in lens power)
        let f = |lp: f64| {
            optics::defocus_diopters(
                &optics::schematic_eye(self.al, lp, self.cornea_power),
                object_distance_m,
            )
        };
        let (mut lo, mut hi) = (5.0, 35.0);
        let flo = f(lo);
        let fhi = f(hi);
        if flo * fhi > 0.0 {
            return self.lens_power;
        }
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            let fm = f(mid);
            if flo * fm <= 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        0.5 * (lo + hi)
    }

    // -------------------------------------------------------- gaze/saccade
    fn ang_dist(&self, az: f64, el: f64) -> f64 {
        ((az - self.gaze_az).powi(2) + (el - self.gaze_el).powi(2)).sqrt()
    }

    fn attention_target<'a>(&self, objs: &'a [SceneObject]) -> Option<&'a SceneObject> {
        objs.iter()
            .filter(|o| o.z > 0.0)
            .filter(|o| (o.intensity / (1.0 + 0.2 * o.z)).is_finite())
            .max_by(|a, b| {
                let sa = a.intensity / (1.0 + 0.2 * a.z);
                let sb = b.intensity / (1.0 + 0.2 * b.z);
                sa.total_cmp(&sb)
            })
    }

    /// Fire pending saccades whose latency expired; advance executing
    /// saccades along the minimum-jerk profile (shared by scene and
    /// live-frame gaze control).
    fn advance_moves(&mut self, dt: f64) {
        if let Some(p) = self.pending.as_mut() {
            p.t_fire -= dt;
            if p.t_fire <= 0.0 {
                self.sac = self.pending.take();
            }
        }
        if let Some(s) = self.sac.as_mut() {
            s.elapsed += dt;
            let frac = saccade::min_jerk((s.elapsed / s.duration).min(1.0));
            self.gaze_az = s.az0 + (s.az1 - s.az0) * frac;
            self.gaze_el = s.el0 + (s.el1 - s.el0) * frac;
            self.gaze_torsion = saccade::listing_torsion(self.gaze_az, self.gaze_el);
            if s.elapsed >= s.duration {
                self.gaze_az = s.az1;
                self.gaze_el = s.el1;
                self.sac = None;
            }
        }
    }

    /// Queue a saccade toward (az, el) if outside the behavioral fovea.
    fn plan_saccade(&mut self, az: f64, el: f64) {
        let amp = self.ang_dist(az, el);
        if amp <= FOVEA_DEG {
            return;
        }
        let (duration, _) = saccade::main_sequence(amp);
        let lat = saccade::saccade_latency(&mut self.rng, 1.0, 0.15, 1.0, 0.005, 0.6);
        let lat = if lat.is_finite() { lat } else { LATENCY_MEAN_S };
        self.pending = Some(EyeMove {
            az0: self.gaze_az,
            el0: self.gaze_el,
            az1: az,
            el1: el,
            duration,
            elapsed: 0.0,
            t_fire: lat.max(0.05),
        });
    }

    /// Advance saccade state machine on a scene; returns
    /// (saccade_active, suppressed).
    fn update_gaze(&mut self, objs: &[SceneObject], dt: f64) -> (bool, bool) {
        self.advance_moves(dt);

        if self.sac.is_none() && self.pending.is_none() {
            if let Some(tgt) = self.attention_target(objs) {
                let (az, el, _) = tgt.angles();
                self.plan_saccade(az, el);
            }
        }

        let suppressed = self.sac.is_some()
            || self
                .pending
                .as_ref()
                .is_some_and(|p| p.t_fire < SACCADE_SUPPRESS_S);
        (self.sac.is_some(), suppressed)
    }

    /// Gaze control for live frames: saccade toward the attention point
    /// (e.g. detected face) when one is set.
    fn update_gaze_attention(&mut self, dt: f64) -> bool {
        self.advance_moves(dt);
        if self.sac.is_none() && self.pending.is_none() {
            if let Some((az, el)) = self.attention {
                self.plan_saccade(az, el);
            }
        }
        self.sac.is_some()
    }

    // -------------------------------------------------------- dynamics
    fn pupil_step(&mut self, scene_luminance: f64, dt: f64) {
        // The pupillary light reflex owns the diameter: delayed
        // brainstem integrator, log-compressed retinal signal, pupil-
        // area feedback. The near triad adds miosis on top.
        let near = ((self.lens_power - self.lens_rest) / 4.0).clamp(0.0, 1.0);
        // `pupil_tau`/`acc_tau` stay live knobs — the controllers were
        // built with them, but a caller may retune the eye mid-run.
        self.plr.tau_m = self.pupil_tau;
        self.pupil_mm = self
            .plr
            .step(self.t, scene_luminance * PLR_LUM_SCALE, 0.5 * near, dt);
    }

    fn accommodation_step(&mut self, attended_distance: f64, dt: f64) {
        // Depth-of-focus deadzone: an object already inside the eye's
        // depth of field needs no lens motion — the ciliary muscle
        // does not hunt inside the blur tolerance. Only finite
        // targets qualify; an infinity demand must still relax the
        // lens toward its resting power.
        if attended_distance.is_finite() {
            let focus = self.focused_distance();
            let eye_power = optics::total_eye_power(&self.elements());
            let (near, far) = optics::depth_of_field(
                self.pupil_mm / 1000.0,
                DOF_BLUR_DEG,
                eye_power,
                self.al,
                focus,
            );
            if attended_distance >= near && attended_distance <= far {
                return;
            }
        }
        let p_needed = self.required_lens_power(attended_distance);
        self.acc_sys.tau_plant = self.acc_tau;
        self.lens_power = self.acc_sys.step(self.t, p_needed, dt).clamp(5.0, 35.0);
    }

    /// Angular position -> retinal pixel coords relative to gaze.
    /// Returns (px, py) in grid coords, or None if outside field/behind.
    fn project(&self, obj: &SceneObject) -> Option<(f64, f64)> {
        let (az, el, z) = obj.angles();
        let rel_az = az - self.gaze_az;
        let rel_el = el - self.gaze_el;
        if z <= 0.0 || rel_az.abs() > 45.0 || rel_el.abs() > 45.0 {
            return None;
        }
        let rx = F_POST_M * rel_az.to_radians().tan();
        let ry = F_POST_M * rel_el.to_radians().tan();
        let px = GRID as f64 / 2.0 + rx / RETINA_W_M * GRID as f64;
        let py = GRID as f64 / 2.0 - ry / RETINA_W_M * GRID as f64;
        Some((px, py))
    }

    /// Object distance (m) the lens is currently focused on — the
    /// distance where residual defocus crosses zero. Returns
    /// `f64::INFINITY` when the eye is relaxed to (or beyond) the far
    /// point, and the near/far bound when the required distance falls
    /// outside the working range.
    pub fn focused_distance(&self) -> f64 {
        let elems = self.elements();
        let f = |z: f64| optics::defocus_diopters(&elems, z);
        // Defocus is monotonic in object distance; bisect on ln z.
        let (mut lo, mut hi) = (0.03f64.ln(), 1.0e4f64.ln());
        if f(lo.exp()) >= 0.0 {
            return lo.exp();
        }
        if f(hi.exp()) <= 0.0 {
            return f64::INFINITY;
        }
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if f(mid.exp()) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (0.5 * (lo + hi)).exp()
    }

    /// Drop frame-to-frame state — retinal persistence, gaze deltas,
    /// pending saccades — for streams of unrelated stills where the
    /// "motion" between consecutive frames is meaningless. Oculomotor
    /// and optical state (pupil, lens, blink) are bodily and persist.
    pub fn reset_scene_state(&mut self) {
        self.prev_signal = None;
        self.prev_gain = None;
        self.prev_gaze = None;
        self.sac = None;
        self.pending = None;
        self.pending_color = None;
        self.best_sharp = 0.0;
    }

    /// Public: retinal pixel position of an object (for stereopsis).
    pub fn object_px(&self, obj: &SceneObject) -> Option<(f64, f64)> {
        self.project(obj)
    }

    // ----------------------------------------------------- retinal image
    /// Returns (img, sigmas, cone_imgs\[LMS\], rod_img).
    fn retinal_image(&self, objects: &[SceneObject]) -> RetinalImage {
        let g = GRID;
        let mm_per_px = RETINA_W_M * 1000.0 / g as f64;
        let mut img = Array2::zeros((g, g));
        let mut cone_imgs = [
            Array2::zeros((g, g)),
            Array2::zeros((g, g)),
            Array2::zeros((g, g)),
        ];
        let mut rod_img = Array2::zeros((g, g));
        let mut sigmas = Vec::with_capacity(objects.len());
        for obj in objects {
            let proj = self.project(obj);
            if proj.is_none() {
                sigmas.push((f64::NAN, f64::NAN));
                continue;
            }
            let (px, py) = proj.unwrap();
            let slant = (obj.x * obj.x + obj.y * obj.y + obj.z * obj.z).sqrt();
            let d_def = self.defocus(slant).abs();
            let elems = self.elements();
            let eye_power = optics::total_eye_power(&elems);
            let c_geom = optics::geometric_blur(self.pupil_mm / 1000.0, d_def, eye_power);
            let c_diff =
                optics::diffraction_spot(self.pupil_mm / 1000.0, 555e-9, eye_power) / 2.355;
            let sigma_m = 0.5 * c_geom.hypot(c_diff);
            let sigma_px = sigma_m / (mm_per_px / 1000.0);
            let sigma_deg = (sigma_m / F_POST_M).to_degrees();
            sigmas.push((sigma_px, sigma_deg));

            // The object's own angular extent, in retinal pixels —
            // degrees through the same px_per_deg the gaze projection
            // uses. (A stale deg-per-pixel constant from the port's
            // original grid made every extended source ~4x too wide.)
            let s_eff = sigma_px.hypot(obj.size_deg * self.px_per_deg);
            if px >= 0.0 && px < g as f64 && py >= 0.0 && py < g as f64 {
                let r = (4.0 * s_eff).ceil() as isize + 1;
                let (cx, cy) = (px as isize, py as isize);
                for yy in (cy - r)..=(cy + r) {
                    for xx in (cx - r)..=(cx + r) {
                        if yy >= 0 && yy < g as isize && xx >= 0 && xx < g as isize {
                            let d2 = (xx as f64 - px).powi(2) + (yy as f64 - py).powi(2);
                            let spot = (-d2 / (2.0 * s_eff * s_eff)).exp();
                            let ch = &obj.channels;
                            img[[yy as usize, xx as usize]] += ch.lum * spot;
                            cone_imgs[0][[yy as usize, xx as usize]] += ch.l * spot;
                            cone_imgs[1][[yy as usize, xx as usize]] += ch.m * spot;
                            cone_imgs[2][[yy as usize, xx as usize]] += ch.s * spot;
                            rod_img[[yy as usize, xx as usize]] += ch.rod * spot;
                        }
                    }
                }
            }
        }
        (img, sigmas, cone_imgs, rod_img)
    }

    // ------------------------------------------------------------ step
    /// Advance the eye one timestep on a scene. Returns full state.
    pub fn step(&mut self, objects: &[SceneObject], dt: f64) -> StepState {
        // NaN maps to 0 via f64::max; negative time would rewind t and
        // inflate the sharpness reference in frame mode.
        let dt = dt.max(0.0);
        self.t += dt;

        // 1. oculomotor
        let (sac_active, suppressed) = self.update_gaze(objects, dt);

        // fixational tremor (absent during saccades)
        if !sac_active {
            let n1: f64 = self.rng.random::<f64>();
            let n2: f64 = self.rng.random::<f64>();
            let z1 = (-2.0 * n1.max(1e-12).ln()).sqrt() * (2.0 * std::f64::consts::PI * n2).cos();
            let n3: f64 = self.rng.random::<f64>();
            let n4: f64 = self.rng.random::<f64>();
            let z2 = (-2.0 * n3.max(1e-12).ln()).sqrt() * (2.0 * std::f64::consts::PI * n4).cos();
            self.gaze_az += z1 * self.tremor_sigma_deg;
            self.gaze_el += z2 * self.tremor_sigma_deg;
        }

        // gaze delta -> expected retinal slip (corollary discharge)
        let (daz, del_) = match self.prev_gaze {
            None => (0.0, 0.0),
            Some((pa, pe)) => (self.gaze_az - pa, self.gaze_el - pe),
        };
        self.prev_gaze = Some((self.gaze_az, self.gaze_el));

        // 2. reflex blinks
        let scene_lum: f64 = objects.iter().map(|o| o.channels.lum).sum();
        let near_obj = objects.iter().any(|o| o.z < 0.12);
        if scene_lum > 40.0 || near_obj {
            self.blink.reflex_trigger(0.4);
        }
        let lid = self.blink.transmission(dt);

        // 3. pupil
        self.pupil_step(scene_lum, dt);

        // 4. attended object = closest to gaze axis, in front of the head
        let attended_idx = objects
            .iter()
            .enumerate()
            .filter(|(_, o)| o.z > 0.0)
            .min_by(|(_, a), (_, b)| {
                let da = self.ang_dist(a.angles().0, a.angles().1);
                let db = self.ang_dist(b.angles().0, b.angles().1);
                da.total_cmp(&db)
            })
            .map(|(i, _)| i);
        let attended = attended_idx
            .map(|i| objects[i].clone())
            .unwrap_or_else(|| SceneObject::with_color(0.0, 0.0, 1.0, 0.0, 0.5, None, None));

        // 5. accommodation toward attended slant range — an explicit
        // focus request overrides the reflex; an empty scene relaxes
        // the lens toward infinity rather than a phantom 1 m target.
        let att_slant = (attended.x.powi(2) + attended.y.powi(2) + attended.z.powi(2)).sqrt();
        let acc_target = self.focus_target.unwrap_or(if attended_idx.is_some() {
            att_slant
        } else {
            f64::INFINITY
        });
        self.accommodation_step(acc_target, dt);

        // 6. retinal images per channel + lid
        let (img0, sigmas, cone0, rod0) = self.retinal_image(objects);
        let img = &img0 * lid;
        let rod_img = &rod0 * lid;
        let cone_imgs: [Array2<f64>; 3] = [&cone0[0] * lid, &cone0[1] * lid, &cone0[2] * lid];

        // 7. photoreceptor transduction (LUT steady state)
        let suppression = self.lut.suppression_image(&img, self.photon_gain);
        let sup_cone = [
            self.lut.suppression_image(&cone_imgs[0], self.photon_gain),
            self.lut.suppression_image(&cone_imgs[1], self.photon_gain),
            self.lut.suppression_image(&cone_imgs[2], self.photon_gain),
        ];
        let sup_rod = self.lut.suppression_image(&rod_img, self.rod_gain);

        // 8. ganglion center-surround
        let mut gang = retina::receptive_field_response(&suppression, 1.0, 2.0, 0.0);
        if suppressed {
            gang = gang.mapv(|v| v * 0.05);
        }

        // color-opponent ganglion cells — dimensionless Weber-contrast
        // coordinates from the cone catches (see `opponent_coordinates`).
        let mut rg_img = Array2::zeros((GRID, GRID));
        let mut by_img = Array2::zeros((GRID, GRID));
        for y in 0..GRID {
            for x in 0..GRID {
                let (rg, by) = opponent_coordinates(
                    sup_cone[0][[y, x]],
                    sup_cone[1][[y, x]],
                    sup_cone[2][[y, x]],
                );
                rg_img[[y, x]] = rg;
                by_img[[y, x]] = by;
            }
        }
        let gang_rg = retina::receptive_field_response(&rg_img, 1.0, 2.0, 0.0);
        let gang_by = retina::receptive_field_response(&by_img, 1.0, 2.0, 0.0);
        let gang_rod = retina::receptive_field_response(&sup_rod, 2.0, 5.0, 0.0);

        // visual regime
        let regime = if scene_lum > 3.0 {
            "photopic"
        } else if scene_lum < 0.2 {
            "scotopic"
        } else {
            "mesopic"
        };

        // 9. motion with corollary discharge — only between frames
        // transduced under the same gain, or the brightness-constancy
        // assumption is comparing apples to oranges.
        let mut motion_out = MotionOut::default();
        let mut motion_map: Option<Array2<f64>> = None;
        let same_gain = self
            .prev_gain
            .is_some_and(|pg| pg > 0.0 && (self.photon_gain / pg - 1.0).abs() < 0.05);
        if let Some(prev) = &self.prev_signal {
            if lid > 0.5 && same_gain {
                let k = self.px_per_deg;
                // gaze (daz, del_) displaces the image by (-k*daz, +k*del_)
                // on the retina — warp prev by that to cancel self-motion.
                let prev_aligned = image::shift_bilinear(prev, k * del_, -k * daz);
                let (u, v) = motion::lucas_kanade_flow(&prev_aligned, &suppression, dt, 1.5);
                let speed_px = (u * u + v * v).sqrt() * dt;
                let (e_map, d_map) = motion::motion_energy(
                    &prev_aligned,
                    &suppression,
                    dt,
                    1.0,
                    None,
                    speed_px.max(0.5),
                );
                motion_map = Some(e_map.clone());
                let mut emax = f64::NEG_INFINITY;
                let mut didx = (0usize, 0usize);
                for y in 0..GRID {
                    for x in 0..GRID {
                        if e_map[[y, x]] > emax {
                            emax = e_map[[y, x]];
                            didx = (y, x);
                        }
                    }
                }
                motion_out = MotionOut {
                    energy_mean: e_map.mean().unwrap_or(0.0),
                    energy_max: e_map.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                    flow_u_px_s: u,
                    flow_v_px_s: v,
                    dominant_dir_deg: d_map[didx],
                };
            }
        }
        if lid > 0.5 {
            self.prev_signal = Some(suppression.clone());
            self.prev_gain = Some(self.photon_gain);
        }

        // 10. neural code + gaze readout
        let (gaze, _peak_loc, peak_rate) = neural::decode_gaze(&gang);

        // 11. detection + focus
        let att_sigma = attended_idx
            .and_then(|i| sigmas.get(i).copied())
            .unwrap_or((f64::NAN, f64::NAN));
        let resolved = att_sigma.1.is_finite() && att_sigma.1 < attended.size_deg.max(0.02);
        let detected = resolved && peak_rate > self.detection_thresh && !sac_active && lid > 0.3;
        let in_focus = resolved && att_sigma.1.is_finite();
        let focus_quality = if att_sigma.1.is_finite() {
            (1.0 - att_sigma.1 / attended.size_deg.max(0.02)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let mut cone_peak = 0.0f64;
        for c in &sup_cone {
            cone_peak = cone_peak.max(c.iter().cloned().fold(0.0f64, f64::max));
        }
        let photocurrent_mean = img
            .iter()
            .map(|&l| self.lut.current(l * self.photon_gain))
            .sum::<f64>()
            / img.len() as f64;

        // The afferent set cortex reads — retained, not just peaked.
        // `rg_img`/`by_img` are the signed cone-opponent surface
        // coordinates the DoG above bandpassed into chroma edges.
        self.last_afferents = Some(AfferentMaps {
            ganglion: gang.clone(),
            rg: gang_rg.clone(),
            by: gang_by.clone(),
            opponent_rg: rg_img,
            opponent_by: by_img,
            bipolar: suppression.clone(),
            rod: Some(gang_rod.clone()),
            motion: motion_map,
        });

        StepState {
            t: self.t,
            pupil_mm: self.pupil_mm,
            lens_power_d: self.lens_power,
            gaze_az_deg: self.gaze_az,
            gaze_el_deg: self.gaze_el,
            gaze_torsion_deg: self.gaze_torsion,
            saccade_active: sac_active,
            saccade_pending: self.pending.is_some(),
            attended_x: attended.x,
            attended_y: attended.y,
            attended_z: attended.z,
            attended_intensity: attended.intensity,
            defocus_attended_d: self.defocus(acc_target),
            gaze_delta_deg: (daz, del_),
            // retinal slip = image displacement = (-k*daz, +k*del_)
            expected_slip_px: (-self.px_per_deg * daz, self.px_per_deg * del_),
            attended_blur_deg: att_sigma.1,
            lid_transmission: lid,
            lid_blinking: self.blink.blinking(),
            in_focus,
            focus_quality,
            attended_rg: attended.opponent.map(|o| o.red_green),
            attended_by: attended.opponent.map(|o| o.blue_yellow),
            attended_lms: attended.lms.to_vec(),
            attended_l: attended.channels.l,
            attended_m: attended.channels.m,
            attended_s: attended.channels.s,
            attended_rod: attended.channels.rod,
            attended_lum: attended.channels.lum,
            visual_regime: regime.to_string(),
            scene_luminance: scene_lum,
            rg_ganglion_peak: gang_rg.iter().cloned().fold(0.0f64, f64::max),
            by_ganglion_peak: gang_by.iter().cloned().fold(0.0f64, f64::max),
            scotopic_response: gang_rod.iter().cloned().fold(0.0f64, f64::max),
            cone_suppression_peak: cone_peak,
            rod_suppression_peak: sup_rod.iter().cloned().fold(0.0f64, f64::max),
            motion: motion_out,
            gaze_centroid: gaze,
            peak_rate,
            photocurrent_mean,
            detected,
            ganglion_mean: gang.mean().unwrap_or(0.0),
        }
    }

    /// Perceive a real image frame (luminance or BGR color).
    /// frame: (H,W) gray in \[0,1\] or (H,W,3) BGR in \[0,1\].
    pub fn perceive_frame(
        &mut self,
        frame: &Frame,
        dt: f64,
        photometric_scale: f64,
        mut device: Option<&mut dyn EyeDevice>,
    ) -> FrameState {
        // NaN maps to 0 via f64::max; a negative dt would inflate
        // best_sharp (exp(-dt/30) > 1) and pin focus_quality_rel low.
        let dt = dt.max(0.0);
        // opponent-color maps only exist for the frame that carried
        // them — a Gray frame after a Color one must not reuse them
        self.pending_color = None;
        let g = GRID;
        let mut img: Array2<f64> = match frame {
            Frame::Gray(a) => {
                let (h, w) = a.dim();
                let f = image::resize_bilinear(a, g, g);
                let _ = (h, w);
                f.mapv(|v| v * photometric_scale)
            }
            Frame::Color(bgr) => {
                let (h, w, _) = bgr.dim();
                // resize BGR to retinal grid then proper colorimetry
                let mut small = Array3::zeros((g, g, 3));
                for y in 0..g {
                    for x in 0..g {
                        // nearest-neighbor-ish bilinear per channel via resize
                        let iy = (y as f64 + 0.5) * h as f64 / g as f64 - 0.5;
                        let ix = (x as f64 + 0.5) * w as f64 / g as f64 - 0.5;
                        for c in 0..3 {
                            small[[y, x, c]] = bilinear3(bgr, iy, ix, c);
                        }
                    }
                }
                let (rg_g, by_g, lum_g) = color::image_to_opp(&small);
                // store color maps for opponent ganglion peaks
                self.pending_color = Some((rg_g, by_g));
                lum_g.mapv(|v| v * photometric_scale)
            }
        };

        self.t += dt;

        // oculomotor: saccade toward attention target (e.g. detected face)
        let sac_active = self.update_gaze_attention(dt);

        let lid = self.blink.transmission(dt);
        let scene_lum = img.mean().unwrap_or(0.0);
        if scene_lum > 40.0 {
            self.blink.reflex_trigger(0.4);
        }
        self.pupil_step(scene_lum, dt);

        // voluntary accommodation — an explicit focus request slews
        // the lens on the same tau the scene reflex uses; without one
        // the lens holds where it was (a flat frame carries no distance)
        if let Some(d) = self.focus_target {
            self.accommodation_step(d, dt);
        }

        // corollary: pupil model drives hardware exposure (fixed aperture)
        let mut hw_exposure = None;
        if let Some(dev) = device.as_deref_mut() {
            let e = (1250.0 * (self.pupil_mm / 7.0).powi(2)).clamp(2.0, 1250.0);
            dev.set_exposure(e);
            hw_exposure = Some(e);
        }

        // fixational tremor (suppressed during saccades)
        if !sac_active {
            let z1 = self.next_normal();
            let z2 = self.next_normal();
            self.gaze_az += z1 * self.tremor_sigma_deg;
            self.gaze_el += z2 * self.tremor_sigma_deg;
        }
        let (daz, del_) = match self.prev_gaze {
            None => (0.0, 0.0),
            Some((pa, pe)) => (self.gaze_az - pa, self.gaze_el - pe),
        };
        self.prev_gaze = Some((self.gaze_az, self.gaze_el));

        img = &img * lid;

        // photoreceptor transduction with dark-adaptation gain boost
        let mean_lum = img.mean().unwrap_or(0.0);
        let dark_boost = (0.5 / mean_lum.max(1e-6)).clamp(1.0, 60.0);
        let gain = self.photon_gain * if mean_lum < 0.5 { dark_boost } else { 1.0 };
        let suppression = self.lut.suppression_image(&img, gain);

        // ganglion + motion (saccadic suppression during eye movements)
        let mut gang = retina::receptive_field_response(&suppression, 1.0, 2.0, 0.0);
        if sac_active {
            gang = gang.mapv(|v| v * 0.05);
        }
        let mut motion_out = MotionOut::default();
        let mut motion_map: Option<Array2<f64>> = None;
        // Dark adaptation moves `gain` continuously — only compare
        // frames transduced under the same gain, else the
        // brightness-constancy assumption reads adaptation as motion.
        let same_gain = self
            .prev_gain
            .is_some_and(|pg| pg > 0.0 && (gain / pg - 1.0).abs() < 0.05);
        if let Some(prev) = &self.prev_signal {
            if lid > 0.5 && same_gain {
                let k = self.px_per_deg;
                // gaze (daz, del_) displaces the image by (-k*daz, +k*del_)
                // on the retina — warp prev by that to cancel self-motion.
                let prev_aligned = image::shift_bilinear(prev, k * del_, -k * daz);
                let (u, v) = motion::lucas_kanade_flow(&prev_aligned, &suppression, dt, 1.5);
                let speed_px = (u * u + v * v).sqrt() * dt;
                let (e_map, d_map) = motion::motion_energy(
                    &prev_aligned,
                    &suppression,
                    dt,
                    1.0,
                    None,
                    speed_px.max(0.5),
                );
                motion_map = Some(e_map.clone());
                let mut emax = f64::NEG_INFINITY;
                let mut didx = (0usize, 0usize);
                for y in 0..GRID {
                    for x in 0..GRID {
                        if e_map[[y, x]] > emax {
                            emax = e_map[[y, x]];
                            didx = (y, x);
                        }
                    }
                }
                motion_out = MotionOut {
                    energy_mean: e_map.mean().unwrap_or(0.0),
                    energy_max: e_map.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                    flow_u_px_s: u,
                    flow_v_px_s: v,
                    dominant_dir_deg: d_map[didx],
                };
            }
        }
        if lid > 0.5 {
            self.prev_signal = Some(suppression.clone());
            self.prev_gain = Some(gain);
        }

        // color-opponent ganglion maps (proper LMS opponent images) —
        // the full retinotopic output, not just the peak: these are
        // the midget (rg) and koniocellular (by) afferents cortex reads.
        let mut rg_map = Array2::zeros((g, g));
        let mut by_map = Array2::zeros((g, g));
        // The signed opponent coordinates themselves — the surface
        // hue signal binding reads, retained un-bandpassed.
        let mut opp_rg = Array2::zeros((g, g));
        let mut opp_by = Array2::zeros((g, g));
        let (mut rg_peak, mut by_peak) = (0.0, 0.0);
        if let Some((rg_g, by_g)) = self.pending_color.take() {
            let rg_z = &(&rg_g * lid) * &suppression;
            let by_z = &(&by_g * lid) * &suppression;
            rg_map = retina::receptive_field_response(&rg_z, 1.0, 2.0, 0.0);
            by_map = retina::receptive_field_response(&by_z, 1.0, 2.0, 0.0);
            rg_peak = rg_map.iter().cloned().fold(0.0f64, f64::max);
            by_peak = by_map.iter().cloned().fold(0.0f64, f64::max);
            opp_rg = rg_g;
            opp_by = by_g;
        }

        // focus metric: variance of Laplacian = no-reference sharpness
        let lap = image::laplace(&suppression);
        let sharp = image::variance(&lap.view());
        // Leaky best: the reference decays with a ~30 s time constant so
        // one historically sharp frame cannot pin focus_quality_rel low
        // for the rest of the session, while genuine improvements still
        // raise it immediately.
        self.best_sharp = (self.best_sharp * (-dt / 30.0).exp()).max(sharp);
        let focus_quality = if self.best_sharp > 0.0 {
            sharp / self.best_sharp
        } else {
            0.0
        };

        // ISP sharpness as accommodation substitute
        let mut hw_sharpness = None;
        if let Some(dev) = device {
            let hs = (7.0 * (1.0 - focus_quality).clamp(0.0, 1.0)).round() as i32;
            dev.set_sharpness(hs);
            hw_sharpness = Some(hs);
        }

        let (_gaze, _peak_loc, peak_rate) = neural::decode_gaze(&gang);

        let regime = if scene_lum > 3.0 {
            "photopic"
        } else if scene_lum < 0.2 {
            "scotopic"
        } else {
            "mesopic"
        };

        // The afferent set cortex reads — retained, not just peaked.
        self.last_afferents = Some(AfferentMaps {
            ganglion: gang.clone(),
            rg: rg_map,
            by: by_map,
            opponent_rg: opp_rg,
            opponent_by: opp_by,
            bipolar: suppression.clone(),
            rod: None,
            motion: motion_map,
        });

        FrameState {
            t: self.t,
            pupil_mm: self.pupil_mm,
            gaze_az_deg: self.gaze_az,
            gaze_el_deg: self.gaze_el,
            lid_transmission: lid,
            lid_blinking: self.blink.blinking(),
            scene_luminance: scene_lum,
            visual_regime: regime.to_string(),
            dark_boost,
            hw_exposure,
            focus_score: sharp,
            focus_quality_rel: focus_quality,
            hw_sharpness,
            rg_ganglion_peak: rg_peak,
            by_ganglion_peak: by_peak,
            peak_rate,
            detected: peak_rate > self.detection_thresh && !sac_active && lid > 0.3,
            motion: motion_out,
            ganglion_mean: gang.mean().unwrap_or(0.0),
        }
    }

    fn next_normal(&mut self) -> f64 {
        let u1: f64 = self.rng.random::<f64>().max(1e-12);
        let u2: f64 = self.rng.random::<f64>();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Normalized colour-opponent coordinates from cone catches:
/// ``(L−M)/(L+M)`` and ``(S−(L+M)/2)/(L+M+S)``.
///
/// Both are dimensionless Weber-contrast ratios, so a bright uniform
/// field cancels and only chromatic imbalance survives. An unnormalized
/// difference would scale with the light level instead.
#[inline]
fn opponent_coordinates(l: f64, m: f64, s: f64) -> (f64, f64) {
    const EPS: f64 = 1e-9;
    let ach = l + m;
    let tot = ach + s + EPS;
    ((l - m) / (ach + EPS), (s - 0.5 * ach) / tot)
}

/// Bilinear sample of one channel of an (H,W,3) array.
fn bilinear3(a: &Array3<f64>, y: f64, x: f64, c: usize) -> f64 {
    let (h, w, _) = a.dim();
    let yc = y.clamp(0.0, (h - 1) as f64);
    let xc = x.clamp(0.0, (w - 1) as f64);
    let y0 = yc.floor() as usize;
    let x0 = xc.floor() as usize;
    let y1 = (y0 + 1).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let fy = yc - y0 as f64;
    let fx = xc - x0 as f64;
    let v00 = a[[y0, x0, c]];
    let v01 = a[[y0, x1, c]];
    let v10 = a[[y1, x0, c]];
    let v11 = a[[y1, x1, c]];
    (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) + fy * ((1.0 - fx) * v10 + fx * v11)
}

/// The retinogeniculate signal set — the parallel output streams the
/// eye hands to cortex, on the `GRID`×`GRID` retinal grid:
///
/// - `ganglion` — luminance center-surround output (the P/M relay)
/// - `rg` — L−M opponent-cell output (midget/parvocellular color)
/// - `by` — S−(L+M) opponent-cell output (koniocellular blue-yellow)
/// - `opponent_rg`, `opponent_by` — the signed cone-opponent surface
///   coordinates *before* center-surround bandpass: the hue signal
///   V1/V2 binding reads (the `rg`/`by` maps above are rectified
///   chroma-edge detectors and carry no surface hue)
/// - `bipolar` — the transduced image before center-surround
/// - `rod` — scotopic channel, when the frame carried one
/// - `motion` — direction-selective energy map, when a previous
///   frame existed to difference against
///
/// These are the actual afferents: cortex never sees pixels, it sees
/// this. `crate::occipital_lobe::cortex` is the stage that filters them.
#[derive(Clone)]
pub struct AfferentMaps {
    pub ganglion: Array2<f64>,
    pub rg: Array2<f64>,
    pub by: Array2<f64>,
    pub opponent_rg: Array2<f64>,
    pub opponent_by: Array2<f64>,
    pub bipolar: Array2<f64>,
    pub rod: Option<Array2<f64>>,
    pub motion: Option<Array2<f64>>,
}

/// Input frame: grayscale or BGR color, values in \[0,1\].
pub enum Frame<'a> {
    Gray(&'a Array2<f64>),
    Color(&'a Array3<f64>),
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct MotionOut {
    pub energy_mean: f64,
    pub energy_max: f64,
    pub flow_u_px_s: f64,
    pub flow_v_px_s: f64,
    pub dominant_dir_deg: f64,
}

#[derive(Serialize)]
pub struct StepState {
    pub t: f64,
    pub pupil_mm: f64,
    pub lens_power_d: f64,
    pub gaze_az_deg: f64,
    pub gaze_el_deg: f64,
    pub gaze_torsion_deg: f64,
    pub saccade_active: bool,
    pub saccade_pending: bool,
    pub attended_x: f64,
    pub attended_y: f64,
    pub attended_z: f64,
    pub attended_intensity: f64,
    pub defocus_attended_d: f64,
    pub gaze_delta_deg: (f64, f64),
    pub expected_slip_px: (f64, f64),
    pub attended_blur_deg: f64,
    pub lid_transmission: f64,
    pub lid_blinking: bool,
    pub in_focus: bool,
    pub focus_quality: f64,
    pub attended_rg: Option<f64>,
    pub attended_by: Option<f64>,
    pub attended_lms: Vec<f64>,
    pub attended_l: f64,
    pub attended_m: f64,
    pub attended_s: f64,
    pub attended_rod: f64,
    pub attended_lum: f64,
    pub visual_regime: String,
    pub scene_luminance: f64,
    pub rg_ganglion_peak: f64,
    pub by_ganglion_peak: f64,
    pub scotopic_response: f64,
    pub cone_suppression_peak: f64,
    pub rod_suppression_peak: f64,
    pub motion: MotionOut,
    pub gaze_centroid: (f64, f64),
    pub peak_rate: f64,
    pub photocurrent_mean: f64,
    pub detected: bool,
    pub ganglion_mean: f64,
}

#[derive(Serialize)]
pub struct FrameState {
    pub t: f64,
    pub pupil_mm: f64,
    pub gaze_az_deg: f64,
    pub gaze_el_deg: f64,
    pub lid_transmission: f64,
    pub lid_blinking: bool,
    pub scene_luminance: f64,
    pub visual_regime: String,
    pub dark_boost: f64,
    pub hw_exposure: Option<f64>,
    pub focus_score: f64,
    pub focus_quality_rel: f64,
    pub hw_sharpness: Option<i32>,
    pub rg_ganglion_peak: f64,
    pub by_ganglion_peak: f64,
    pub peak_rate: f64,
    pub detected: bool,
    pub motion: MotionOut,
    pub ganglion_mean: f64,
}

/// Canonical test scene: bright near object + two dimmer off-axis ones.
pub fn standard_scene() -> Vec<SceneObject> {
    vec![
        SceneObject::new(0.30, 0.10, 0.5, 5.0, 0.8),
        SceneObject::new(0.15, -0.05, 3.0, 1.0, 0.4),
        SceneObject::new(-0.25, 0.15, 10.0, 0.5, 0.3),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opponent_coordinates_vanish_for_achromatic_field() {
        let (rg, by) = opponent_coordinates(0.4, 0.4, 0.4);
        assert!(rg.abs() < 1e-9, "rg={rg}");
        assert!(by.abs() < 1e-9, "by={by}");
    }

    #[test]
    fn opponent_coordinates_are_independent_of_light_level() {
        let dim = opponent_coordinates(0.2, 0.1, 0.05);
        let bright = opponent_coordinates(4.0, 2.0, 1.0);
        // The 1e-9 guard in the denominator leaves ~1e-9 scale drift.
        assert!((dim.0 - bright.0).abs() < 1e-8);
        assert!((dim.1 - bright.1).abs() < 1e-8);
        // The unnormalized difference L−M would have scaled 20×
        // (0.1 → 2.0); the normalized ratio stays inside (−1, 1).
        assert!(dim.0.abs() < 1.0, "rg={}", dim.0);
    }

    /// The extended-source term of the retinal spot must be in
    /// retinal pixels: a 4° object spans ~6.3 px on the 128-px grid
    /// (px_per_deg ≈ 1.58). The port's stale deg-per-pixel constant
    /// (~0.157, a different grid's scale) made it ~25 px — every
    /// object ~4x too wide. Measure the spot's intensity-weighted
    /// width; it must come out near the px_per_deg prediction.
    #[test]
    fn object_extent_uses_retinal_pixel_scale() {
        let eye = Eye::new(1);
        let objs = vec![SceneObject::new(0.0, 0.0, 1.0, 10.0, 4.0)];
        let (img, _, _, _) = eye.retinal_image(&objs);
        let (h, w) = img.dim();
        let mut sw = 0.0;
        let mut sx = 0.0;
        let mut sx2 = 0.0;
        for y in 0..h {
            for x in 0..w {
                let v = img[[y, x]];
                sw += v;
                sx += v * x as f64;
                sx2 += v * x as f64 * x as f64;
            }
        }
        assert!(sw > 0.0, "object should cast a spot");
        let mean = sx / sw;
        let var = (sx2 / sw - mean * mean).max(0.0);
        let std_px = var.sqrt();
        // s_eff = hypot(optical sigma, size_deg * px_per_deg) — the
        // object term alone is ~6.3 px, so the marginal width must be
        // well under the buggy ~25 px the stale constant produced.
        let size_px = 4.0 * eye.px_per_deg;
        assert!(
            std_px < size_px * 2.5,
            "spot width {std_px:.1}px implies the stale ~4x oversize"
        );
        assert!(std_px > 1.0, "spot should be resolved, got {std_px}");
    }

    /// Corollary discharge: on a static scene a pure gaze shift moves
    /// the image *opposite* the gaze on the retina (gaze right → image
    /// left, gaze up → image down). Warping the previous frame by that
    /// image displacement must cancel the self-motion; the port's sign
    /// doubled it instead.
    #[test]
    fn gaze_shift_warp_uses_image_displacement_sign() {
        let mut eye = Eye::new(3);
        let objs = vec![SceneObject::new(0.2, 0.1, 2.0, 5.0, 0.5)];
        eye.gaze_az = 0.0;
        eye.gaze_el = 0.0;
        let (prev, ..) = eye.retinal_image(&objs);
        eye.gaze_az = 1.5;
        eye.gaze_el = 0.8;
        let (cur, ..) = eye.retinal_image(&objs);
        let k = eye.px_per_deg;
        // gaze (daz=+1.5, del_=+0.8) displaces content by dx=-k*daz,
        // dy=+k*del_ — warp prev by exactly that to align with cur.
        let aligned = image::shift_bilinear(&prev, k * 0.8, -k * 1.5);
        let wrong = image::shift_bilinear(&prev, -k * 0.8, k * 1.5);
        let err = |a: &Array2<f64>, b: &Array2<f64>| -> f64 {
            a.iter().zip(b.iter()).map(|(u, v)| (u - v) * (u - v)).sum()
        };
        assert!(
            err(&aligned, &cur) < err(&wrong, &cur),
            "image-displacement warp should align better than its negation"
        );
    }

    #[test]
    fn empty_scene_relaxes_accommodation() {
        let mut eye = Eye::new(5);
        // Tiny plant tau so the controller converges quickly; drive
        // the accommodation channel directly — each eye.step runs the
        // full retinal cascade, far too slow for a settling test.
        eye.acc_tau = 0.005;
        eye.lens_power = 30.0; // over-accommodated
        for _ in 0..400 {
            eye.t += 0.016;
            eye.accommodation_step(f64::INFINITY, 0.016);
        }
        // With nothing to look at the lens goes to the infinity-focus
        // power, not a phantom object at 1 m.
        let target = eye.required_lens_power(f64::INFINITY);
        assert!(
            (eye.lens_power - target).abs() < 0.05,
            "lens {} should be at infinity focus {target}",
            eye.lens_power
        );
    }

    #[test]
    fn nan_scene_objects_do_not_panic() {
        let mut eye = Eye::new(9);
        let objs = vec![
            SceneObject::new(f64::NAN, 0.0, 2.0, 5.0, 0.5),
            SceneObject::new(0.0, 0.0, 2.0, f64::NAN, 0.5),
            SceneObject::new(0.1, 0.0, 2.0, 1.0, 0.5),
        ];
        let st = eye.step(&objs, 0.016);
        assert!(st.t.is_finite());
    }

    #[test]
    fn opponent_coordinates_keep_cone_imbalance_sign() {
        let (rg, by) = opponent_coordinates(0.6, 0.3, 0.1);
        assert!(rg > 0.0, "L>M should give positive rg, got {rg}");
        assert!(by < 0.0, "S below mid should give negative by, got {by}");
        let (rg2, by2) = opponent_coordinates(0.2, 0.5, 0.7);
        assert!(rg2 < 0.0, "L<M should give negative rg, got {rg2}");
        assert!(by2 > 0.0, "S above mid should give positive by, got {by2}");
        let (rg0, by0) = opponent_coordinates(0.0, 0.0, 0.0);
        assert!(rg0.is_finite() && by0.is_finite());
    }
}
