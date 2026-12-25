//! Scene percept — the cortical readout of what the eye saw.
//!
//! The afferent architecture this sits on (the same one
//! `daemon::optic_nerve` and `self_/vision` implement):
//!
//! ```text
//! retina (self_/vision — photoreceptors → ganglion)
//!   │  retinogeniculate: dLGN relay, TRN "guardian of the gateway"
//!   │  (pupil, accommodation, lid, relay gain — daemon::optic_nerve)
//!   │  retinotectal: superior colliculus — the eye's own orienting
//!   │  loop (saccades toward attention — self_/vision::saccade)
//!   ▼
//! V1 binding (daemon::gamma — Kuramoto proto-objects)
//!   ├─ ventral "what" → IT: objects, faces (recognizers downstream)
//!   └─ dorsal "where" → MT/MSTd/LIP: motion, two-view geometry
//!        (parietal_lobe — the where-stream estimators)
//!   ▲
//! layer-6 corticothalamic feedback: attended vision raises the
//! relay gain (corticothalamic_gain → SET_OPTIC_GAIN)
//! ```
//!
//! This module is the *description* stage — the structured scene
//! summary the mind's language engine composes reports from. It
//! reads two sources: the eye's [`FrameState`] (what the transduction
//! measured) and the raw RGB frame (surface colour, layout, and
//! texture statistics). Recognition identity (faces, objects) and
//! two-view geometry stay downstream — this is the occipital readout,
//! not the inferotemporal or parietal verdict.

use serde::Serialize;

use crate::self_::vision::eye::FrameState;

/// The structured content of one glance — perception, not prose.
///
/// Field-for-field this is the data contract the language engine's
/// ``vision_scene`` metadata slot consumes; anything requiring
/// identity (faces, objects) or ego-motion (two-view geometry) is
/// filled downstream by the recognizers and the dorsal stream.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ScenePercept {
    /// Photometric regime the retina reported ("photopic", "mesopic",
    /// "scotopic", ...) and the scene luminance it measured.
    pub visual_regime: String,
    pub scene_luminance: f64,
    pub dark_boost: f64,

    /// Surface colour description — dominant colour name, warmth,
    /// light level, and per-region colours, all from the frame's
    /// own pixels (colour constancy is the recognizers' problem,
    /// not the occipital readout's).
    pub light_level: String,
    pub dominant_color: String,
    pub warmth: String,
    pub brightness: f64,
    pub mean_saturation: f64,
    /// {"left","center","right","top","bottom"} → colour name.
    pub regions: Vec<(String, String)>,
    /// Same keys → mean luminance (light-direction inference).
    pub region_brightness: Vec<(String, f64)>,

    /// Luminance spread across the frame — the texture proxy for
    /// "structure" now that the V1 sparse-coding stage is gone.
    pub frame_std: f64,
    pub highly_structured: bool,

    /// Base salience — the colour/brightness term the old pipeline
    /// computed. Object, face, and view-motion terms are maxed in
    /// downstream where those percepts exist.
    pub salience: f64,

    /// Eye state echoed for the scene record.
    pub pupil_mm: f64,
    pub lens_power_d: f64,
    pub gaze_az_deg: f64,
    pub gaze_el_deg: f64,
    pub lid_transmission: f64,
    pub lid_blinking: bool,
    pub focus_score: f64,
    pub focus_quality_rel: f64,
    pub detected: bool,
    pub rg_ganglion_peak: f64,
    pub by_ganglion_peak: f64,
    pub peak_rate: f64,
    pub ganglion_mean: f64,
    pub motion_energy_mean: f64,
    pub motion_energy_max: f64,
    pub motion_flow_u_px_s: f64,
    pub motion_flow_v_px_s: f64,
    pub motion_dominant_dir_deg: f64,
    pub t: f64,
}

/// Summarize one perceived frame into the scene percept.
///
/// `rgb24` is the same packed R,G,B frame the eye just perceived;
/// `state` is the eye's [`FrameState`] for that look. `lens_power_d`
/// is the eye's current lens power (diopters) — the ciliary muscle's
/// proprioceptive depth signal.
pub fn summarize(
    rgb24: &[u8],
    width: usize,
    height: usize,
    state: &FrameState,
    lens_power_d: f64,
) -> ScenePercept {
    let color = describe_color(rgb24, width, height);

    // Base salience — the same colour/brightness term the retired
    // pipeline used (0.25 + 0.35·brightness + 0.4·mean_saturation).
    // The object/face/view-motion terms are applied downstream where
    // those percepts exist; this is the floor every lit scene earns.
    let salience = (0.25 + 0.35 * color.brightness + 0.4 * color.mean_saturation).clamp(0.0, 1.0);

    ScenePercept {
        visual_regime: state.visual_regime.clone(),
        scene_luminance: state.scene_luminance,
        dark_boost: state.dark_boost,
        light_level: color.light_level,
        dominant_color: color.dominant_color,
        warmth: color.warmth,
        brightness: color.brightness,
        mean_saturation: color.mean_saturation,
        regions: color.regions,
        region_brightness: color.region_brightness,
        frame_std: color.frame_std,
        highly_structured: color.frame_std > 25.0,
        salience,
        pupil_mm: state.pupil_mm,
        lens_power_d,
        gaze_az_deg: state.gaze_az_deg,
        gaze_el_deg: state.gaze_el_deg,
        lid_transmission: state.lid_transmission,
        lid_blinking: state.lid_blinking,
        focus_score: state.focus_score,
        focus_quality_rel: state.focus_quality_rel,
        detected: state.detected,
        rg_ganglion_peak: state.rg_ganglion_peak,
        by_ganglion_peak: state.by_ganglion_peak,
        peak_rate: state.peak_rate,
        ganglion_mean: state.ganglion_mean,
        motion_energy_mean: state.motion.energy_mean,
        motion_energy_max: state.motion.energy_max,
        motion_flow_u_px_s: state.motion.flow_u_px_s,
        motion_flow_v_px_s: state.motion.flow_v_px_s,
        motion_dominant_dir_deg: state.motion.dominant_dir_deg,
        t: state.t,
    }
}

// ── Colour description ──────────────────────────────────────────────
//
// The same analysis the words-side pipeline ran: HSV statistics over
// a subsampled grid, a 12-bin hue histogram for the dominant colour,
// warmth from the warm/cool hue split, and five spatial regions
// (left/center/right thirds, top/bottom halves) each with a colour
// name and mean luminance.

struct ColorDesc {
    light_level: String,
    dominant_color: String,
    warmth: String,
    brightness: f64,
    mean_saturation: f64,
    regions: Vec<(String, String)>,
    region_brightness: Vec<(String, f64)>,
    frame_std: f64,
}

/// One pixel's HSV (hue in degrees, s/v in [0,1]).
#[inline]
fn rgb_to_hsv(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    let mut h = 0.0;
    if d != 0.0 {
        if mx == r {
            h = (60.0 * ((g - b) / d) + 360.0) % 360.0;
        } else if mx == g {
            h = 60.0 * ((b - r) / d) + 120.0;
        } else {
            h = 60.0 * ((r - g) / d) + 240.0;
        }
    }
    let s = if mx != 0.0 { d / mx } else { 0.0 };
    (h, s, mx)
}

/// Full-palette colour name — hue alone cannot tell orange from brown,
/// yellow from beige, or red from pink; those differ in lightness.
pub(crate) fn name_color(hue: f64, sat: f64, val: f64) -> String {
    if val < 0.10 {
        return "black".into();
    }
    if sat < 0.14 {
        return if val > 0.75 { "white" } else { "gray" }.into();
    }
    // Brown is dark, desaturated orange — same hue, different lightness.
    if (15.0..70.0).contains(&hue) && val < 0.45 && sat < 0.75 {
        return "brown".into();
    }
    // Beige is the pale mirror of brown — cream, tan, khaki, skin tones.
    if (20.0..60.0).contains(&hue) && sat < 0.5 && val >= 0.5 {
        return "beige".into();
    }
    // Olive is dark, muted yellow-green — a leaf in shadow.
    if (60.0..95.0).contains(&hue) && val < 0.5 {
        return "olive".into();
    }
    // Pink is pale, unsaturated red/magenta.
    if sat < 0.5 && val > 0.55 && (hue < 20.0 || hue >= 300.0) {
        return "pink".into();
    }
    name_hue(hue).to_string()
}

pub(crate) fn name_hue(hue: f64) -> &'static str {
    if hue < 15.0 || hue >= 345.0 {
        "red"
    } else if hue < 45.0 {
        "orange"
    } else if hue < 65.0 {
        "yellow"
    } else if hue < 150.0 {
        "green"
    } else if hue < 200.0 {
        "cyan"
    } else if hue < 260.0 {
        "blue"
    } else if hue < 300.0 {
        "violet"
    } else {
        "magenta"
    }
}

/// Accumulator for one colour set (global or a spatial region).
#[derive(Default)]
struct ColorStats {
    n: usize,
    hue_hist: [usize; 12],
    /// (hue_sum, sat_sum, val_sum, count) within the modal hue bin —
    /// the conditional mean keeps the true hue instead of the bin
    /// midpoint quantizing ±15°.
    bin_hue: [f64; 12],
    bin_sat: [f64; 12],
    bin_val: [f64; 12],
    bin_n: [usize; 12],
    sat_sum: f64,
    val_sum: f64,
    /// Luminance samples for frame_std (all channels, not just V).
    lum_samples: Vec<f64>,
    /// Warm/cool hue votes for the warmth read.
    warm: usize,
    cool: usize,
}

impl ColorStats {
    fn push(&mut self, h: f64, s: f64, v: f64, lum: f64) {
        self.n += 1;
        self.sat_sum += s;
        self.val_sum += v;
        self.lum_samples.push(lum);
        let bin = ((h / 30.0) as usize).min(11);
        self.hue_hist[bin] += 1;
        self.bin_hue[bin] += h;
        self.bin_sat[bin] += s;
        self.bin_val[bin] += v;
        self.bin_n[bin] += 1;
        if s > 0.15 {
            if h < 65.0 || h >= 345.0 {
                self.warm += 1;
            } else if h < 280.0 {
                self.cool += 1;
            }
        }
    }

    fn mean_saturation(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sat_sum / self.n as f64
        }
    }

    fn mean_value(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.val_sum / self.n as f64
        }
    }
}

/// Region keys in report order.
const REGION_KEYS: [&str; 5] = ["left", "center", "right", "top", "bottom"];

fn describe_color(rgb24: &[u8], width: usize, height: usize) -> ColorDesc {
    if width == 0 || height == 0 || rgb24.len() < width * height * 3 {
        return ColorDesc {
            light_level: "dark".into(),
            dominant_color: "black".into(),
            warmth: "neutral".into(),
            brightness: 0.0,
            mean_saturation: 0.0,
            regions: REGION_KEYS
                .iter()
                .map(|k| (k.to_string(), "black".to_string()))
                .collect(),
            region_brightness: REGION_KEYS.iter().map(|k| (k.to_string(), 0.0)).collect(),
            frame_std: 0.0,
        };
    }

    // Subsample on a bounded grid — ~96 samples across the smaller
    // dimension, the same spirit as the old every-8th-pixel read but
    // stable at any frame size.
    let step = ((width.min(height) as f64) / 96.0).ceil().max(1.0) as usize;

    let mut global = ColorStats::default();
    let mut masked = ColorStats::default(); // sat>0.15 & val>0.15 subset
    let mut regions: Vec<ColorStats> = (0..5).map(|_| ColorStats::default()).collect();
    let mut region_masked: Vec<ColorStats> = (0..5).map(|_| ColorStats::default()).collect();

    let mut y = 0usize;
    while y < height {
        let mut x = 0usize;
        while x < width {
            let i = (y * width + x) * 3;
            let r = f64::from(rgb24[i]) / 255.0;
            let g = f64::from(rgb24[i + 1]) / 255.0;
            let b = f64::from(rgb24[i + 2]) / 255.0;
            let (h, s, v) = rgb_to_hsv(r, g, b);
            // Luminance for frame_std — mean of the channels, the
            // same quantity `rgb.std()` measured in the old pipeline.
            let lum = (r + g + b) / 3.0;

            global.push(h, s, v, lum);
            if s > 0.15 && v > 0.15 {
                masked.push(h, s, v, lum);
            }

            // Spatial regions — thirds by column, halves by row.
            let xr = x * 3 / width; // 0,1,2 → left,center,right
            let yt = if y * 2 < height { 0 } else { 1 }; // top,bottom
            for (slot, &key) in REGION_KEYS.iter().enumerate() {
                let in_region = match key {
                    "left" => xr == 0,
                    "center" => xr == 1,
                    "right" => xr == 2,
                    "top" => yt == 0,
                    "bottom" => yt == 1,
                    _ => false,
                };
                if in_region {
                    regions[slot].push(h, s, v, lum);
                    if s > 0.15 && v > 0.15 {
                        region_masked[slot].push(h, s, v, lum);
                    }
                }
            }

            x += step;
        }
        y += step;
    }

    let brightness = global.mean_value();
    let mean_saturation = global.mean_saturation();
    let light_level = if brightness < 0.2 {
        "dark"
    } else if brightness < 0.4 {
        "dim"
    } else if brightness > 0.7 {
        "bright"
    } else {
        "medium"
    }
    .to_string();

    // Warmth: warm (red/orange/yellow) vs cool (green/cyan/blue) —
    // counted on every pixel with sat > 0.15, matching the read the
    // retired pipeline made.
    let warmth = if global.warm == 0 && global.cool == 0 {
        "neutral"
    } else if global.warm * 10 > global.cool * 13 {
        "warm"
    } else if global.cool * 10 > global.warm * 13 {
        "cool"
    } else {
        "neutral"
    }
    .to_string();

    let dominant_color = dominant_name(&masked, brightness);

    let mut region_names = Vec::with_capacity(5);
    let mut region_lums = Vec::with_capacity(5);
    for (slot, key) in REGION_KEYS.iter().enumerate() {
        region_names.push((
            key.to_string(),
            dominant_name(&region_masked[slot], regions[slot].mean_value()),
        ));
        region_lums.push((key.to_string(), regions[slot].mean_value()));
    }

    // frame_std — population stddev of the luminance samples.
    let n = global.lum_samples.len() as f64;
    let mean = global.lum_samples.iter().sum::<f64>() / n.max(1.0);
    let var = global
        .lum_samples
        .iter()
        .map(|v| (v - mean) * (v - mean))
        .sum::<f64>()
        / n.max(1.0);
    let frame_std = (var * 255.0 * 255.0).sqrt(); // back to 0-255 units

    ColorDesc {
        light_level,
        dominant_color,
        warmth,
        brightness,
        mean_saturation,
        regions: region_names,
        region_brightness: region_lums,
        frame_std,
    }
}

/// Dominant colour name for one stat set — `stats` is the masked
/// subset (sat > 0.15 & val > 0.15); when nothing passed the mask the
/// frame names by its own mean value, exactly as the retired pipeline
/// did: bright → white, dark → black, else gray.
fn dominant_name(stats: &ColorStats, fallback_val: f64) -> String {
    if stats.n == 0 {
        return if fallback_val > 0.75 {
            "white".to_string()
        } else if fallback_val < 0.12 {
            "black".to_string()
        } else {
            "gray".to_string()
        };
    }
    let peak = stats
        .hue_hist
        .iter()
        .enumerate()
        .max_by_key(|(_, c)| *c)
        .map(|(i, _)| i)
        .unwrap_or(0);
    if stats.bin_n[peak] == 0 {
        return "gray".to_string();
    }
    let hue_center = stats.bin_hue[peak] / stats.bin_n[peak] as f64;
    let sat_mean = stats.bin_sat[peak] / stats.bin_n[peak] as f64;
    let val_mean = stats.bin_val[peak] / stats.bin_n[peak] as f64;
    name_color(hue_center, sat_mean, val_mean)
}
