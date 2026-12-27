//! The eye's organs — its own muscles and receptors on the camera body.
//!
//! The eye answers a handful of organs: the iris admits light, the
//! cones weigh colour opponency, lateral inhibition sharpens edges,
//! photoreceptors adapt their sensitivity, the cone classes adjust
//! their white-point balance, and ganglion output sets contrast.
//!
//! The organs are real; what they are made of varies with the eye.
//! A camera carries the retinal dials in its driver — exposure is the
//! aperture, saturation the chromatic opponent gain, sharpness the
//! lateral inhibition. Each organ asks the device what it advertises
//! and maps a biological fraction 0–1 onto that dial's own range. An
//! organ whose muscle the eye lacks reports itself absent rather than
//! pretending.
//!
//! This is the eye's body, not a tool: the mind does not call it as an
//! external capability. It lives with the eye it belongs to.

use std::collections::HashSet;

use v4l::Device;
use v4l::control::{Control, Type, Value};

/// The organs the eye is made of — each named by the muscle or
/// receptor it is in biology, backed by whichever driver dial this eye
/// builds it from. The candidate lists are anatomy: which control
/// names could carry that organ's function. Presence, range, and
/// current value are always read live off the device.
const ORGANS: &[(&str, &[&str])] = &[
    // The iris — how much light the retina collects per frame.
    // Aperture first; where no iris exists, the photoreceptors'
    // integration time is the same organ's work.
    (
        "pupil",
        &[
            "iris",
            "aperture",
            "exposure_time_absolute",
            "exposure",
            "gain",
        ],
    ),
    // Cone opponent gain — how strongly the L−M and S−(L+M)
    // channels report chroma versus luma.
    ("chroma", &["saturation", "chrominance", "chroma"]),
    // Lateral inhibition — the retinal center-surround sharpening
    // that makes edges legible before they leave the eye.
    ("acuity", &["sharpness", "edge_enhancement", "detail"]),
    // Photoreceptor sensitivity — the dark/light adaptation dial
    // the pigment regeneration cycle runs in a living retina.
    ("sensitivity", &["brightness", "gamma", "gain"]),
    // White-point weighting — the von Kries gain each cone class
    // runs against the adapting field.
    (
        "adaptation",
        &["white_balance_temperature", "white_balance", "hue"],
    ),
    // Scene contrast — the ganglion output's own dynamic range.
    ("contrast", &["contrast"]),
];

/// One driver dial as this eye advertises it.
#[derive(Clone, Debug)]
struct Dial {
    id: u32,
    name: String,
    typ: Type,
    minimum: i64,
    maximum: i64,
    value: Option<i64>,
}

impl Dial {
    fn display_value(&self) -> String {
        self.value
            .map(|v| v.to_string())
            .unwrap_or_else(|| "?".to_string())
    }

    /// The device's own value for a biological 0–1 fraction.
    fn at(&self, fraction: f64) -> i64 {
        (self.minimum as f64 + fraction * (self.maximum - self.minimum) as f64).round() as i64
    }
}

/// Normalize a driver control name to the v4l2-ctl style used in the
/// anatomy table: lowercase, words joined by single underscores.
fn normalize_ctrl_name(name: &str) -> String {
    let mut out = String::new();
    let mut separator = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            if separator && !out.is_empty() {
                out.push('_');
            }
            separator = false;
            out.push(ch.to_ascii_lowercase());
        } else {
            separator = true;
        }
    }
    out
}

/// Every device path this eye could be on — `GENESIS_CAMERA` first
/// (the same override the capture limb honors), then every video
/// device the machine presents, in order.
fn candidates() -> Vec<String> {
    let mut devices: Vec<String> = std::fs::read_dir("/dev")
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .filter_map(|e| {
                    let name = e.file_name().into_string().ok()?;
                    if name.starts_with("video") {
                        Some(format!("/dev/{name}"))
                    } else {
                        None
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    devices.sort_by_key(|p| (p.len(), p.clone()));
    if let Ok(configured) = std::env::var("GENESIS_CAMERA")
        && !configured.is_empty()
    {
        devices.retain(|d| d != &configured);
        devices.insert(0, configured);
    }
    devices
}

/// Read the live dial table off an open eye device.
fn read_dials(device: &Device) -> Result<Vec<Dial>, String> {
    let descriptions = device
        .query_controls()
        .map_err(|e| format!("the eye did not list its controls: {e}"))?;
    let mut dials = Vec::with_capacity(descriptions.len());
    for desc in descriptions {
        let value = match device.control(desc.id) {
            Ok(ctrl) => match ctrl.value {
                Value::Integer(v) => Some(v),
                Value::Boolean(b) => Some(i64::from(b)),
                _ => None,
            },
            Err(_) => None,
        };
        dials.push(Dial {
            id: desc.id,
            name: normalize_ctrl_name(&desc.name),
            typ: desc.typ,
            minimum: desc.minimum,
            maximum: desc.maximum,
            value,
        });
    }
    Ok(dials)
}

/// Find this eye: the first candidate device that lists dials.
fn open_eye() -> Result<(Device, Vec<Dial>), String> {
    let mut last = String::new();
    for path in candidates() {
        match Device::with_path(&path) {
            Ok(device) => match read_dials(&device) {
                Ok(dials) if !dials.is_empty() => return Ok((device, dials)),
                Ok(_) => last = format!("{path}: no dials"),
                Err(e) => last = format!("{path}: {e}"),
            },
            Err(e) => last = format!("{path}: {e}"),
        }
    }
    if last.is_empty() {
        Err("no video device answered — the eye is absent".to_string())
    } else {
        Err(format!(
            "no video device answered — the eye is absent ({last})"
        ))
    }
}

/// The dial this eye builds the named organ from.
fn resolve_organ<'a>(organ: &str, dials: &'a [Dial]) -> Option<&'a Dial> {
    let candidates = ORGANS
        .iter()
        .find(|(name, _)| *name == organ)
        .map(|(_, candidates)| *candidates)?;
    for candidate in candidates {
        if let Some(dial) = dials.iter().find(|d| d.name == *candidate) {
            return Some(dial);
        }
    }
    None
}

/// Write one dial through the device.
fn write_dial(device: &Device, dial: &Dial, target: i64) -> Result<(), String> {
    let value = match dial.typ {
        Type::Boolean => Value::Boolean(target != 0),
        _ => Value::Integer(target),
    };
    device
        .set_control(Control { id: dial.id, value })
        .map_err(|e| format!("the eye did not take {}: {e}", dial.name))
}

/// Report the eye's organs — what muscles it has and where they sit.
pub fn anatomy() -> Result<String, String> {
    let (_, dials) = open_eye()?;
    let mut lines = Vec::new();
    let mut used: HashSet<u32> = HashSet::new();
    for (organ, _) in ORGANS {
        if let Some(dial) = resolve_organ(organ, &dials) {
            used.insert(dial.id);
            lines.push(format!(
                "{organ}: {} [{}–{}] at {}",
                dial.name,
                dial.minimum,
                dial.maximum,
                dial.display_value()
            ));
        } else {
            lines.push(format!("{organ}: — no muscle on this eye"));
        }
    }
    let mut others: Vec<&str> = dials
        .iter()
        .filter(|d| !used.contains(&d.id))
        .map(|d| d.name.as_str())
        .collect();
    others.sort_unstable();
    if !others.is_empty() {
        lines.push(format!("other dials: {}", others.join(", ")));
    }
    Ok(lines.join("\n"))
}

/// Move one organ to a biological fraction 0–1 of its own range.
pub fn move_organ(organ: &str, fraction: f64) -> Result<String, String> {
    if !fraction.is_finite() {
        return Err("the muscle fraction must be a finite number".to_string());
    }
    let fraction = fraction.clamp(0.0, 1.0);
    let (device, dials) = open_eye()?;
    let dial = resolve_organ(organ, &dials)
        .ok_or_else(|| format!("this eye has no {organ} muscle to move"))?;
    let target = dial.at(fraction);
    write_dial(&device, dial, target)?;
    Ok(format!("{organ} ({}) at {target}", dial.name))
}

/// Turn a raw driver dial by its name — for muscles outside the organ
/// table. `anatomy` lists what this eye offers.
pub fn set_dial(dial: &str, value: &str) -> Result<String, String> {
    let name = normalize_ctrl_name(dial);
    if name.is_empty() {
        return Err("name the dial — eye_anatomy lists what this eye offers".to_string());
    }
    let (device, dials) = open_eye()?;
    let found = dials
        .iter()
        .find(|d| d.name == name)
        .ok_or_else(|| format!("this eye has no {name} dial"))?;
    let text = value.trim();
    let target = match found.typ {
        Type::Boolean => match text.to_ascii_lowercase().as_str() {
            "1" | "true" | "on" => 1,
            "0" | "false" | "off" => 0,
            _ => return Err(format!("{name} takes a boolean value, got {value:?}")),
        },
        _ => text
            .parse::<i64>()
            .map_err(|_| format!("{name} takes an integer value, got {value:?}"))?,
    };
    write_dial(&device, found, target)?;
    Ok(format!("{name} set to {target}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dials() -> Vec<Dial> {
        let make = |id, name: &str, min, max, value| Dial {
            id,
            name: normalize_ctrl_name(name),
            typ: Type::Integer,
            minimum: min,
            maximum: max,
            value: Some(value),
        };
        vec![
            make(1, "brightness", 0, 255, 128),
            make(2, "contrast", 0, 255, 32),
            make(3, "saturation", 0, 100, 64),
            make(4, "sharpness", 0, 7, 0),
            make(5, "Exposure Time, Absolute", 2, 1250, 156),
        ]
    }

    #[test]
    fn control_names_normalize_to_anatomy_style() {
        assert_eq!(
            normalize_ctrl_name("Exposure Time, Absolute"),
            "exposure_time_absolute"
        );
        assert_eq!(
            normalize_ctrl_name("White Balance Temperature"),
            "white_balance_temperature"
        );
        assert_eq!(normalize_ctrl_name("  Saturation  "), "saturation");
    }

    #[test]
    fn organs_resolve_to_the_driver_muscle() {
        let dials = dials();
        let resolved = |organ| resolve_organ(organ, &dials).map(|d| d.name.clone());
        assert_eq!(
            resolved("pupil"),
            Some("exposure_time_absolute".to_string())
        );
        assert_eq!(resolved("chroma"), Some("saturation".to_string()));
        assert_eq!(resolved("acuity"), Some("sharpness".to_string()));
        assert_eq!(resolved("sensitivity"), Some("brightness".to_string()));
        assert_eq!(resolved("contrast"), Some("contrast".to_string()));
        // This eye has no white-point dial.
        assert!(resolved("adaptation").is_none());
        // Unknown organs never resolve.
        assert!(resolved("iris_muscle").is_none());
    }

    #[test]
    fn fraction_maps_onto_the_dials_own_range() {
        let dials = dials();
        let chroma = resolve_organ("chroma", &dials).unwrap();
        assert_eq!(chroma.at(1.0), 100);
        assert_eq!(chroma.at(0.0), 0);
        let acuity = resolve_organ("acuity", &dials).unwrap();
        // Sharpness 0–7: half of the muscle's own range, not a clamp.
        assert_eq!(acuity.at(0.5), 4);
        let pupil = resolve_organ("pupil", &dials).unwrap();
        assert_eq!(pupil.at(0.0), 2);
        assert_eq!(pupil.at(1.0), 1250);
    }
}
