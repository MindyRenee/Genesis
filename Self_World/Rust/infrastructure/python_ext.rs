//! Python extension module — the Rust side of the fold.
//!
//! Built as a cdylib when the `python` feature is enabled:
//! `cargo build --release --features python` produces `libgenesis.so`,
//! installed as `genesis_body.so` beside the interpreter. From Python:
//! `import genesis_body`.
//!
//! `genesis_body.Eye` is the mathematical eye from
//! [`crate::occipital_lobe::vision`] — the `eye-rs` port — exposed for
//! scene and live-frame perception. `hand_dial` is the drawing
//! hand's channel-pressure warp from [`crate::parietal_lobe::hand`].

use ndarray::Array3;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::occipital_lobe::vision::eye::{Eye, Frame, FrameState, SceneObject, StepState};
use crate::parietal_lobe::hand;

/// One dial position: a uniform sample warped by channel pressure.
///
/// `uniform` is the hand's own sample in [0, 1) — the dial's neutral
/// resting place before feeling and rhythm lean on it. The live
/// channel values, untouched, sum to a pressure `P`, and the
/// pressure warps the dial's axis: the position is
/// `uniform ^ e^{−tanh P}`. See `parietal_lobe/hand.py` for the
/// derivation in words.
#[pyfunction]
fn hand_dial(uniform: f64, channels: Vec<f64>) -> f64 {
    hand::dial(uniform, &channels)
}

/// The mathematical eye — optics, accommodation, pupil, retina,
/// eye movements, color, and the closed-loop `Eye`.
#[pyclass(name = "Eye")]
pub struct PyEye {
    inner: Eye,
}

#[pymethods]
impl PyEye {
    #[new]
    fn new(seed: u64) -> Self {
        Self {
            inner: Eye::new(seed),
        }
    }

    #[getter]
    fn t(&self) -> f64 {
        self.inner.t
    }

    #[getter]
    fn pupil_mm(&self) -> f64 {
        self.inner.pupil_mm
    }

    #[getter]
    fn lens_power_d(&self) -> f64 {
        self.inner.lens_power
    }

    #[getter]
    fn gaze_az_deg(&self) -> f64 {
        self.inner.gaze_az
    }

    #[getter]
    fn gaze_el_deg(&self) -> f64 {
        self.inner.gaze_el
    }

    /// Clear frame-to-frame state — for streams of unrelated stills
    /// (offline images) where motion between "consecutive" frames is
    /// meaningless. Optical and oculomotor state persist.
    fn reset(&mut self) {
        self.inner.reset_scene_state();
    }

    /// Queue a saccade toward (azimuth, elevation) in degrees.
    fn set_attention(&mut self, az_deg: f64, el_deg: f64) {
        self.inner.set_attention(az_deg, el_deg);
    }

    fn clear_attention(&mut self) {
        self.inner.clear_attention();
    }

    /// Drive the lens toward an object distance in metres — the
    /// voluntary accommodation channel mirroring the body's ciliary
    /// report. Non-finite or non-positive values relax to infinity.
    /// Slews on the eye's own accommodation tau.
    fn set_focus_distance(&mut self, meters: f64) {
        self.inner.set_focus_distance(meters);
    }

    /// Release the voluntary focus request — scene-driven
    /// accommodation (`step_scene`) or rest resumes.
    fn clear_focus(&mut self) {
        self.inner.clear_focus();
    }

    /// The explicit focus target in metres, if any (`inf` = relaxed).
    #[getter]
    fn focus_target_m(&self) -> Option<f64> {
        self.inner.focus_target
    }

    /// Advance the eye on a scene.
    ///
    /// `objects` is a list of `(x, y, z, intensity, size_deg)` tuples in
    /// meters/degrees; `dt` is the timestep in seconds.
    fn step_scene<'py>(
        &mut self,
        py: Python<'py>,
        objects: Vec<(f64, f64, f64, f64, f64)>,
        dt: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let scene: Vec<SceneObject> = objects
            .into_iter()
            .map(|(x, y, z, intensity, size_deg)| SceneObject::new(x, y, z, intensity, size_deg))
            .collect();
        let out = self.inner.step(&scene, dt);
        let dict = step_state_dict(py, &out)?;
        dict.set_item("focus_m", self.inner.focused_distance())?;
        Ok(dict)
    }

    /// Perceive one RGB24 frame (width*height*3 bytes, R,G,B order).
    ///
    /// The frame is converted to the eye's BGR float convention, run
    /// through the closed-loop eye, and returned as a state dict. `dt` is the frame interval in seconds;
    /// `photometric_scale` rescales scene luminance before the pupil
    /// and phototransduction stages (1.0 = as captured).
    fn perceive_rgb24<'py>(
        &mut self,
        py: Python<'py>,
        width: usize,
        height: usize,
        rgb24: &[u8],
        dt: f64,
        photometric_scale: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let bgr = rgb24_to_bgr(width, height, rgb24)?;
        let frame = Frame::Color(&bgr);
        let out = self
            .inner
            .perceive_frame(&frame, dt, photometric_scale, None);
        let dict = frame_state_dict(py, &out)?;
        dict.set_item("focus_m", self.inner.focused_distance())?;
        Ok(dict)
    }

    /// Look through the eye at one RGB24 frame and return the full
    /// scene percept — the eye's `FrameState` plus the occipital
    /// readout (`occipital_lobe::percept::summarize`): regime,
    /// luminance, surface colour, spatial colour regions, salience,
    /// and the eye's oculomotor state.
    ///
    /// The Retinex light/surface split runs first; the chromatic-adapted
    /// frame (`adapted_rgb24`, `adapted_width`, `adapted_height`) is what
    /// the eye perceives and what every cortical readout analyses —
    /// colour names belong to surfaces, not to the light's colour.
    ///
    /// Same arguments as `perceive_rgb24`; the dict additionally
    /// carries `light_level`, `dominant_color`, `warmth`, `regions`,
    /// `region_brightness`, `brightness`, `mean_saturation`,
    /// `frame_std`, `highly_structured`, `salience`, `lens_power_d`,
    /// `focus_score`, `focus_quality_rel`, `detected`, `dark_boost`,
    /// and the ganglion peaks. The Retinex split runs too:
    /// `illuminant`, `illuminant_name`, `light_direction`,
    /// `light_vector`, `shadow_fraction`, `shadow_direction`. Identity
    /// (faces/objects) and ego-motion are downstream concerns — this
    /// is the cortical readout.
    fn look<'py>(
        &mut self,
        py: Python<'py>,
        width: usize,
        height: usize,
        rgb24: &[u8],
        dt: f64,
        photometric_scale: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        // Retinex: split the retinal image into light and surface before
        // the eye perceives it — partial von Kries adaptation mapped
        // toward neutral by the estimated illuminant's confidence.
        let illum = crate::occipital_lobe::illumination::analyze_rgb24(rgb24, width, height);
        let adapted = illum.adapted_rgb24.as_slice();
        let (aw, ah) = (illum.adapted_width, illum.adapted_height);

        let bgr = rgb24_to_bgr(aw, ah, adapted)?;
        let frame = Frame::Color(&bgr);
        let out = self
            .inner
            .perceive_frame(&frame, dt, photometric_scale, None);
        let dict = frame_state_dict(py, &out)?;
        dict.set_item("focus_m", self.inner.focused_distance())?;
        dict.set_item("illuminant", illum.illuminant.to_vec())?;
        dict.set_item("illuminant_name", illum.illuminant_name.as_str())?;
        dict.set_item("light_direction", illum.light_direction.as_str())?;
        dict.set_item(
            "light_vector",
            vec![illum.light_vector.0, illum.light_vector.1],
        )?;
        dict.set_item("shadow_fraction", illum.shadow_fraction)?;
        dict.set_item("shadow_direction", illum.shadow_direction.as_str())?;
        dict.set_item("illuminant_confidence", illum.confidence)?;
        dict.set_item("adapted_rgb24", PyBytes::new(py, adapted))?;
        dict.set_item("adapted_width", aw)?;
        dict.set_item("adapted_height", ah)?;

        let percept =
            crate::occipital_lobe::percept::summarize(adapted, aw, ah, &out, self.inner.lens_power);
        scene_percept_dict(py, &percept, &dict)
    }

    /// The V4-like ventral descriptor for the most recent frame —
    /// oriented Gabor energy over the eye's retained ganglion maps,
    /// pooled into [`VENTRAL_FEATURE_DIM`](crate::occipital_lobe::VENTRAL_FEATURE_DIM)
    /// floats. This is the input the learned cortical stages
    /// (VTC → MTL) consume; it is a separate call because the
    /// oriented filtering is the expensive stage and most looks
    /// never reach it.
    fn ventral_features(&self) -> Vec<f32> {
        self.inner
            .last_afferents
            .as_ref()
            .map(crate::occipital_lobe::ventral_features)
            .unwrap_or_default()
    }

    /// Bind the last perceived frame's afferents into gamma-coherent
    /// proto-objects — the V1/V2 grouping stage, on demand like
    /// `ventral_features` (the Kuramoto integration is the expensive
    /// part; most looks never reach it).
    ///
    /// Returns a list of dicts: `color_index`, `color_name`, `size`,
    /// `bbox` (rmin, cmin, rmax, cmax), `centroid` (row, col),
    /// `coherence`, `phase` — all in the 64×64 binding-grid
    /// coordinates (`occipital_lobe::cortex::CORTICAL_GRID`), not
    /// camera pixels. Empty when no frame has been perceived.
    fn proto_objects<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let objs = self
            .inner
            .last_afferents
            .as_ref()
            .map(crate::occipital_lobe::gamma::GammaField::bind_afferents)
            .unwrap_or_default();
        let mut out = Vec::with_capacity(objs.len());
        for o in &objs {
            let d = PyDict::new(py);
            d.set_item("color_index", o.color)?;
            d.set_item(
                "color_name",
                crate::occipital_lobe::gamma::palette_name(o.color),
            )?;
            d.set_item("size", o.size)?;
            d.set_item("bbox", o.bbox)?;
            d.set_item("centroid", o.centroid)?;
            d.set_item("coherence", o.coherence)?;
            d.set_item("phase", o.phase)?;
            out.push(d);
        }
        Ok(out)
    }

    /// Report the eye's own organs — what muscles it has and where
    /// they sit on this camera body.
    fn organ_anatomy(&self) -> PyResult<String> {
        crate::occipital_lobe::vision::organs::anatomy().map_err(PyRuntimeError::new_err)
    }

    /// Move one organ to a biological fraction 0–1 of its own range.
    fn move_organ(&mut self, organ: &str, fraction: f64) -> PyResult<String> {
        crate::occipital_lobe::vision::organs::move_organ(organ, fraction)
            .map_err(PyRuntimeError::new_err)
    }

    /// Turn a raw driver dial by its name.
    fn set_dial(&mut self, dial: &str, value: &str) -> PyResult<String> {
        crate::occipital_lobe::vision::organs::set_dial(dial, value)
            .map_err(PyRuntimeError::new_err)
    }

    /// The canonical test scene as `(x, y, z, intensity, size_deg)` tuples.
    #[staticmethod]
    fn standard_scene() -> Vec<(f64, f64, f64, f64, f64)> {
        crate::occipital_lobe::vision::eye::standard_scene()
            .iter()
            .map(|o| (o.x, o.y, o.z, o.intensity, o.size_deg))
            .collect()
    }
}

/// Validate an RGB24 frame and convert it to the eye's BGR float
/// convention (H,W,3 in [0,1]).
fn rgb24_to_bgr(width: usize, height: usize, rgb24: &[u8]) -> PyResult<Array3<f64>> {
    if width == 0 || height == 0 {
        return Err(PyValueError::new_err("width and height must be positive"));
    }
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| PyValueError::new_err("frame dimensions overflow"))?;
    if rgb24.len() != expected {
        return Err(PyValueError::new_err(format!(
            "rgb24 length {} does not match {}x{}x3 = {}",
            rgb24.len(),
            width,
            height,
            expected
        )));
    }
    // Flat-vec build: per-pixel ndarray indexing costs a bounds check
    // and stride computation per channel on ~1M-pixel frames.
    let mut data = vec![0.0f64; width * height * 3];
    for (i, px) in rgb24.as_chunks::<3>().0.iter().enumerate() {
        let o = i * 3;
        data[o] = f64::from(px[2]) / 255.0;
        data[o + 1] = f64::from(px[1]) / 255.0;
        data[o + 2] = f64::from(px[0]) / 255.0;
    }
    let bgr = Array3::from_shape_vec((height, width, 3), data)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(bgr)
}

/// Merge the occipital scene readout into the eye's frame-state dict.
fn scene_percept_dict<'py>(
    py: Python<'py>,
    percept: &crate::occipital_lobe::percept::ScenePercept,
    dict: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    // Occipital readout keys — the FrameState fields (regime,
    // luminance, pupil, gaze, lid, focus, ganglion peaks, motion)
    // are already in `dict` from `frame_state_dict`.
    dict.set_item("light_level", percept.light_level.as_str())?;
    dict.set_item("dominant_color", percept.dominant_color.as_str())?;
    dict.set_item("warmth", percept.warmth.as_str())?;
    dict.set_item("brightness", percept.brightness)?;
    dict.set_item("mean_saturation", percept.mean_saturation)?;
    dict.set_item("frame_std", percept.frame_std)?;
    dict.set_item("highly_structured", percept.highly_structured)?;
    dict.set_item("salience", percept.salience)?;
    dict.set_item("lens_power_d", percept.lens_power_d)?;
    dict.set_item("motion_dominant_dir_deg", percept.motion_dominant_dir_deg)?;

    let regions = PyDict::new(py);
    let region_brightness = PyDict::new(py);
    for (k, v) in &percept.regions {
        regions.set_item(k.as_str(), v.as_str())?;
    }
    for (k, v) in &percept.region_brightness {
        region_brightness.set_item(k.as_str(), *v)?;
    }
    dict.set_item("regions", regions)?;
    dict.set_item("region_brightness", region_brightness)?;
    Ok(dict.clone())
}

fn set_motion(
    dict: &Bound<'_, PyDict>,
    motion: crate::occipital_lobe::vision::eye::MotionOut,
) -> PyResult<()> {
    let m = PyDict::new(dict.py());
    m.set_item("energy_mean", motion.energy_mean)?;
    m.set_item("energy_max", motion.energy_max)?;
    m.set_item("flow_u_px_s", motion.flow_u_px_s)?;
    m.set_item("flow_v_px_s", motion.flow_v_px_s)?;
    m.set_item("dominant_dir_deg", motion.dominant_dir_deg)?;
    dict.set_item("motion", m)
}

fn frame_state_dict<'py>(py: Python<'py>, out: &FrameState) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("t", out.t)?;
    dict.set_item("pupil_mm", out.pupil_mm)?;
    dict.set_item("gaze_az_deg", out.gaze_az_deg)?;
    dict.set_item("gaze_el_deg", out.gaze_el_deg)?;
    dict.set_item("lid_transmission", out.lid_transmission)?;
    dict.set_item("lid_blinking", out.lid_blinking)?;
    dict.set_item("scene_luminance", out.scene_luminance)?;
    dict.set_item("visual_regime", out.visual_regime.as_str())?;
    dict.set_item("dark_boost", out.dark_boost)?;
    dict.set_item("hw_exposure", out.hw_exposure)?;
    dict.set_item("focus_score", out.focus_score)?;
    dict.set_item("focus_quality_rel", out.focus_quality_rel)?;
    dict.set_item("hw_sharpness", out.hw_sharpness)?;
    dict.set_item("rg_ganglion_peak", out.rg_ganglion_peak)?;
    dict.set_item("by_ganglion_peak", out.by_ganglion_peak)?;
    dict.set_item("peak_rate", out.peak_rate)?;
    dict.set_item("detected", out.detected)?;
    set_motion(&dict, out.motion)?;
    dict.set_item("ganglion_mean", out.ganglion_mean)?;
    Ok(dict)
}

fn step_state_dict<'py>(py: Python<'py>, out: &StepState) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("t", out.t)?;
    dict.set_item("pupil_mm", out.pupil_mm)?;
    dict.set_item("lens_power_d", out.lens_power_d)?;
    dict.set_item("gaze_az_deg", out.gaze_az_deg)?;
    dict.set_item("gaze_el_deg", out.gaze_el_deg)?;
    dict.set_item("gaze_torsion_deg", out.gaze_torsion_deg)?;
    dict.set_item("saccade_active", out.saccade_active)?;
    dict.set_item("saccade_pending", out.saccade_pending)?;
    dict.set_item("attended_x", out.attended_x)?;
    dict.set_item("attended_y", out.attended_y)?;
    dict.set_item("attended_z", out.attended_z)?;
    dict.set_item("attended_intensity", out.attended_intensity)?;
    dict.set_item("defocus_attended_d", out.defocus_attended_d)?;
    dict.set_item("attended_blur_deg", out.attended_blur_deg)?;
    dict.set_item("lid_transmission", out.lid_transmission)?;
    dict.set_item("lid_blinking", out.lid_blinking)?;
    dict.set_item("in_focus", out.in_focus)?;
    dict.set_item("focus_quality", out.focus_quality)?;
    dict.set_item("attended_rg", out.attended_rg)?;
    dict.set_item("attended_by", out.attended_by)?;
    dict.set_item("attended_lms", out.attended_lms.as_slice())?;
    dict.set_item("attended_l", out.attended_l)?;
    dict.set_item("attended_m", out.attended_m)?;
    dict.set_item("attended_s", out.attended_s)?;
    dict.set_item("attended_rod", out.attended_rod)?;
    dict.set_item("attended_lum", out.attended_lum)?;
    dict.set_item("visual_regime", out.visual_regime.as_str())?;
    dict.set_item("scene_luminance", out.scene_luminance)?;
    dict.set_item("rg_ganglion_peak", out.rg_ganglion_peak)?;
    dict.set_item("by_ganglion_peak", out.by_ganglion_peak)?;
    dict.set_item("scotopic_response", out.scotopic_response)?;
    dict.set_item("cone_suppression_peak", out.cone_suppression_peak)?;
    dict.set_item("rod_suppression_peak", out.rod_suppression_peak)?;
    set_motion(&dict, out.motion)?;
    dict.set_item("peak_rate", out.peak_rate)?;
    dict.set_item("photocurrent_mean", out.photocurrent_mean)?;
    dict.set_item("detected", out.detected)?;
    dict.set_item("ganglion_mean", out.ganglion_mean)?;
    Ok(dict)
}

// ─── Spatial substrate ──────────────────────────────────────────
//
// `parietal_lobe/spatial.rs` — the grid field and pure transform
// group, called from `parietal_lobe/spatial/rust.py`. Grids cross
// the boundary as nested int lists (row-major), params as an
// optional dict; ops that can't apply return None rather than
// raising, matching the Python `Op` contract.

use crate::parietal_lobe::spatial::SpatialGrid;
use std::collections::HashMap;

fn spatial_param<'py>(
    params: Option<&'py Bound<'py, PyDict>>,
    key: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    match params {
        Some(d) => Ok(d.get_item(key)?),
        None => Ok(None),
    }
}

fn spatial_i64(params: Option<&Bound<'_, PyDict>>, key: &str, default: i64) -> PyResult<i64> {
    match spatial_param(params, key)? {
        Some(v) if !v.is_none() => v.extract::<i64>(),
        _ => Ok(default),
    }
}

fn spatial_flag(params: Option<&Bound<'_, PyDict>>, key: &str) -> PyResult<bool> {
    match spatial_param(params, key)? {
        Some(v) if !v.is_none() => v.extract::<bool>(),
        _ => Ok(false),
    }
}

fn spatial_opt_i64(params: Option<&Bound<'_, PyDict>>, key: &str) -> PyResult<Option<i64>> {
    match spatial_param(params, key)? {
        Some(v) if !v.is_none() => Ok(Some(v.extract::<i64>()?)),
        _ => Ok(None),
    }
}

fn spatial_cells(params: Option<&Bound<'_, PyDict>>, key: &str) -> PyResult<Vec<(usize, usize)>> {
    match spatial_param(params, key)? {
        Some(v) if !v.is_none() => {
            let pairs: Vec<(i64, i64)> = v.extract()?;
            Ok(pairs
                .into_iter()
                .map(|(r, c)| (r as usize, c as usize))
                .collect())
        }
        _ => Ok(Vec::new()),
    }
}

fn spatial_map(params: Option<&Bound<'_, PyDict>>, key: &str) -> PyResult<HashMap<i64, i64>> {
    match spatial_param(params, key)? {
        Some(v) if !v.is_none() => v.extract::<HashMap<i64, i64>>(),
        _ => Ok(HashMap::new()),
    }
}

fn spatial_grid_arg(v: &Bound<'_, PyAny>) -> PyResult<SpatialGrid> {
    let rows: Vec<Vec<i64>> = v.extract()?;
    SpatialGrid::new(&rows)
        .ok_or_else(|| PyValueError::new_err("grid must be non-empty and rectangular"))
}

#[pyfunction]
fn spatial_apply(
    op: &str,
    grid: Vec<Vec<i64>>,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<Option<Vec<Vec<i64>>>> {
    let g = SpatialGrid::new(&grid)
        .ok_or_else(|| PyValueError::new_err("grid must be non-empty and rectangular"))?;
    let out = match op {
        "identity" => Some(g.clone()),
        "rotate90" => Some(g.rotate90(spatial_i64(params, "turns", 1)? as usize)),
        "reflect_h" => Some(g.reflect_h()),
        "reflect_v" => Some(g.reflect_v()),
        "reflect_diag" => Some(g.reflect_diag()),
        "scale" => g.scale(spatial_i64(params, "factor", 1)? as usize),
        "tile" => g.tile(
            spatial_i64(params, "reps_r", 1)? as usize,
            spatial_i64(params, "reps_c", 1)? as usize,
        ),
        "subgrid" => g.subgrid(
            spatial_i64(params, "top", 0)? as usize,
            spatial_i64(params, "left", 0)? as usize,
            spatial_i64(params, "height", 0)? as usize,
            spatial_i64(params, "width", 0)? as usize,
        ),
        "crop_to_content" => Some(g.crop_to_content(spatial_opt_i64(params, "background")?)),
        "crop_to_cells" => {
            let cells = spatial_cells(params, "cells")?;
            g.crop_to_cells(&cells)
        }
        "recolor" => Some(g.recolor(&spatial_map(params, "mapping")?)),
        "shift" => Some(g.shift(
            spatial_i64(params, "dr", 0)?,
            spatial_i64(params, "dc", 0)?,
            spatial_flag(params, "clamp")?,
        )),
        "translate_cells" => Some(g.translate_cells(
            &spatial_cells(params, "cells")?,
            spatial_i64(params, "dr", 0)?,
            spatial_i64(params, "dc", 0)?,
            spatial_i64(params, "background", 0)?,
        )),
        "overlay" => Some(g.overlay(
            &spatial_cells(params, "cells")?,
            spatial_i64(params, "value", 0)?,
        )),
        "paste" => {
            let other = match spatial_param(params, "other")? {
                Some(v) if !v.is_none() => spatial_grid_arg(&v)?,
                _ => return Err(PyValueError::new_err("paste requires 'other' grid")),
            };
            Some(g.paste(
                &other,
                spatial_i64(params, "top", 0)? as usize,
                spatial_i64(params, "left", 0)? as usize,
            ))
        }
        _ => return Err(PyValueError::new_err(format!("unknown spatial op: {op}"))),
    };
    Ok(out.map(|g| g.to_rows()))
}

#[pyfunction]
fn spatial_accuracy(a: Vec<Vec<i64>>, b: Vec<Vec<i64>>) -> PyResult<f64> {
    let ga = SpatialGrid::new(&a)
        .ok_or_else(|| PyValueError::new_err("grid a must be non-empty and rectangular"))?;
    let gb = SpatialGrid::new(&b)
        .ok_or_else(|| PyValueError::new_err("grid b must be non-empty and rectangular"))?;
    Ok(ga.accuracy(&gb))
}

#[pyfunction]
fn spatial_equal(a: Vec<Vec<i64>>, b: Vec<Vec<i64>>) -> PyResult<bool> {
    let ga = SpatialGrid::new(&a)
        .ok_or_else(|| PyValueError::new_err("grid a must be non-empty and rectangular"))?;
    let gb = SpatialGrid::new(&b)
        .ok_or_else(|| PyValueError::new_err("grid b must be non-empty and rectangular"))?;
    Ok(ga == gb)
}

/// Lightweight face detection and identification — classical CV in
/// the body: skin-chroma segmentation + connected components for
/// detection, 16×16 YCbCr patch-embedding cosine matching for identity,
/// named faces plus anonymous "face:N" clusters persisted beside her
/// data in the old registry's two files. `detect_faces` returns a
/// list of dicts — the same fields the retired Python `DetectedFace`
/// carried: `name`, `confidence`, `bbox`, `tier`, `person_key`.
#[pyclass(name = "FaceRecognizer")]
pub struct PyFaceRecognizer {
    inner: crate::occipital_lobe::recognition::FaceRecognizer,
}

#[pymethods]
impl PyFaceRecognizer {
    #[new]
    fn new(data_dir: Option<String>) -> Self {
        let dir = data_dir.map(std::path::PathBuf::from);
        Self {
            inner: crate::occipital_lobe::recognition::FaceRecognizer::new(dir.as_deref()),
        }
    }

    /// Always available — there are no model files to be missing.
    fn is_available(&self) -> bool {
        true
    }

    /// Detect faces in an RGB frame; returns a list of dicts.
    /// `rgb` is the raw H×W×3 buffer (row-major, RGB order).
    fn detect_faces<'py>(
        &mut self,
        py: Python<'py>,
        rgb: Vec<u8>,
        width: u32,
        height: u32,
        learn_strangers: bool,
    ) -> Vec<Bound<'py, PyDict>> {
        self.inner
            .detect(&rgb, width, height, learn_strangers)
            .iter()
            .map(|hit| {
                let d = PyDict::new(py);
                let _ = d.set_item("name", hit.name.as_deref());
                let _ = d.set_item("confidence", hit.confidence);
                let _ = d.set_item("bbox", hit.bbox.to_vec());
                let _ = d.set_item("tier", hit.tier);
                let _ = d.set_item("person_key", hit.person_key.as_deref());
                d
            })
            .collect()
    }

    /// Register a name from a fresh RGB frame — ``/register-face``.
    /// `rgb` is the raw H×W×3 buffer (row-major, RGB order).
    fn register_face(&mut self, name: &str, rgb: Vec<u8>, width: u32, height: u32) -> bool {
        self.inner.register_face(name, &rgb, width, height)
    }

    /// Promote an anonymous "face:N" cluster to a name; returns the
    /// cluster id, or None when the cluster is unknown.
    fn name_face(&mut self, person_key: &str, name: &str) -> Option<String> {
        self.inner.name_face(person_key, name)
    }

    /// How many times this anonymous face has been seen.
    fn cluster_sightings(&self, cluster_id: &str) -> u32 {
        self.inner.cluster_sightings(cluster_id)
    }

    /// The names of all known people.
    fn known_names(&self) -> Vec<String> {
        self.inner.known_names()
    }

    fn save(&mut self) {
        self.inner.save();
    }
}

/// The `genesis_body` module.
#[pymodule]
fn genesis_body(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hand_dial, m)?)?;
    m.add_class::<PyEye>()?;
    m.add_class::<PyFaceRecognizer>()?;
    m.add_function(wrap_pyfunction!(spatial_apply, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_accuracy, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_equal, m)?)?;
    Ok(())
}
