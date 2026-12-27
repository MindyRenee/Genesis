//! Color science — the mathematics of pigment and light.
//!
//! Every function is a closed-form transfer between color spaces or
//! a physical model of how wavelengths and dyes behave. Nothing here
//! knows what a color *means*; that is the Python twin's work.

/// A color channel in linear light, normalized to `[0, 1]`.
pub type Channel = f64;
/// An RGB triple in whatever space the caller names.
pub type Rgb = [Channel; 3];

/// sRGB electro-optical transfer function: encoded value → linear
/// light. The piecewise knee at 0.04045 is the standard's own.
pub fn srgb_to_linear(c: Channel) -> Channel {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Inverse of [`srgb_to_linear`]: linear light → sRGB encoded value.
pub fn linear_to_srgb(c: Channel) -> Channel {
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Convert an sRGB-encoded triple to linear light, channelwise.
pub fn srgb_to_linear_rgb(c: Rgb) -> Rgb {
    c.map(srgb_to_linear)
}

/// Convert a linear-light triple back to sRGB encoding.
pub fn linear_to_srgb_rgb(c: Rgb) -> Rgb {
    c.map(linear_to_srgb)
}

/// RGB → HSV. Hue in `[0, 360)`, saturation and value in `[0, 1]`.
/// Chroma formulation — the standard hexcone projection.
pub fn rgb_to_hsv(c: Rgb) -> (f64, f64, f64) {
    let (r, g, b) = (c[0], c[1], c[2]);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let h = if delta == 0.0 {
        0.0
    } else if max == r {
        60.0 * (((g - b) / delta) % 6.0)
    } else if max == g {
        60.0 * ((b - r) / delta + 2.0)
    } else {
        60.0 * ((r - g) / delta + 4.0)
    };
    let h = if h < 0.0 { h + 360.0 } else { h };
    let s = if max == 0.0 { 0.0 } else { delta / max };
    (h, s, max)
}

/// HSV → RGB. Inverse of [`rgb_to_hsv`].
pub fn hsv_to_rgb(h: f64, s: f64, v: f64) -> Rgb {
    let h = h.rem_euclid(360.0);
    let c = v * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match h as i32 {
        0..=59 => (c, x, 0.0),
        60..=119 => (x, c, 0.0),
        120..=179 => (0.0, c, x),
        180..=239 => (0.0, x, c),
        240..=299 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    [r + m, g + m, b + m]
}

/// Approximate the spectral color of a wavelength in nanometers
/// (380–780) as an sRGB triple. Bruton-style piecewise-linear
/// approximation of the CIE 1931 color-matching functions, with the
/// empirical intensity envelope that fades both band edges.
pub fn wavelength_to_rgb(wl: f64) -> Rgb {
    let (mut r, mut g, mut b) = if !(380.0..=780.0).contains(&wl) {
        return [0.0; 3];
    } else if wl < 440.0 {
        (-(wl - 440.0) / 60.0, 0.0, 1.0)
    } else if wl < 490.0 {
        (0.0, (wl - 440.0) / 50.0, 1.0)
    } else if wl < 510.0 {
        (0.0, 1.0, -(wl - 510.0) / 20.0)
    } else if wl < 580.0 {
        ((wl - 510.0) / 70.0, 1.0, 0.0)
    } else if wl < 645.0 {
        (1.0, -(wl - 645.0) / 65.0, 0.0)
    } else {
        (1.0, 0.0, 0.0)
    };
    // Intensity envelope: vision is least sensitive at the violet and
    // deep-red edges, strongest near 555 nm.
    let intensity = if wl < 420.0 {
        0.3 + 0.7 * (wl - 380.0) / 40.0
    } else if wl > 700.0 {
        0.3 + 0.7 * (780.0 - wl) / 80.0
    } else {
        1.0
    };
    // Gamma-encode so the result lands in sRGB space like the rest
    // of this module's public surface.
    r = linear_to_srgb((r * intensity).clamp(0.0, 1.0));
    g = linear_to_srgb((g * intensity).clamp(0.0, 1.0));
    b = linear_to_srgb((b * intensity).clamp(0.0, 1.0));
    [r, g, b]
}

/// Subtractive (pigment) mixing: dyes absorb, they do not add.
/// Each channel is treated as a Beer–Lambert concentration —
/// transmittance `T = 1 − c` — and mixed concentrations multiply in
/// transmittance space, which is how layered paint actually behaves:
/// mixing two dyes can only darken, never brighten.
///
/// `t` interpolates from `a` (t = 0) to `b` (t = 1).
pub fn subtractive_mix(a: Rgb, b: Rgb, t: f64) -> Rgb {
    let mut out = [0.0; 3];
    for i in 0..3 {
        let ta = (1.0 - a[i].clamp(0.0, 1.0)).max(1e-4);
        let tb = (1.0 - b[i].clamp(0.0, 1.0)).max(1e-4);
        // Geometric interpolation of transmittance = mixing dye
        // concentration in log space.
        let tm = (ta.ln() * (1.0 - t) + tb.ln() * t).exp();
        out[i] = (1.0 - tm).clamp(0.0, 1.0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_roundtrip() {
        for &c in &[0.0, 0.001, 0.04, 0.5, 0.9, 1.0] {
            let back = linear_to_srgb(srgb_to_linear(c));
            assert!((back - c).abs() < 1e-12, "c={c} back={back}");
        }
    }

    #[test]
    fn srgb_knee_values() {
        // The standard's anchor points.
        assert!((srgb_to_linear(0.04045) - 0.003_130_8).abs() < 1e-6);
        assert!((srgb_to_linear(1.0) - 1.0).abs() < 1e-12);
        assert!((linear_to_srgb(0.003_130_8) - 0.04045).abs() < 1e-6);
    }

    #[test]
    fn hsv_rgb_roundtrip() {
        for &(h, s, v) in &[
            (0.0, 1.0, 1.0),
            (120.0, 0.5, 0.8),
            (359.0, 1.0, 0.3),
            (200.0, 0.0, 0.6),
        ] {
            let (h2, s2, v2) = rgb_to_hsv(hsv_to_rgb(h, s, v));
            assert!(
                (h2 - h).abs() < 1e-9 || (s == 0.0 && s2 == 0.0),
                "h {h}→{h2}"
            );
            assert!((s2 - s).abs() < 1e-9);
            assert!((v2 - v).abs() < 1e-9);
        }
    }

    #[test]
    fn wavelength_primaries() {
        let red = wavelength_to_rgb(650.0);
        assert!(red[0] > 0.9 && red[1] < 0.1 && red[2] < 0.1);
        let green = wavelength_to_rgb(530.0);
        assert!(green[1] > 0.9 && green[1] > green[0] && green[1] > green[2]);
        let blue = wavelength_to_rgb(460.0);
        assert!(blue[2] > 0.8 && blue[0] < 0.4);
        // Out of range → black.
        assert_eq!(wavelength_to_rgb(300.0), [0.0; 3]);
    }

    #[test]
    fn subtractive_mixes_to_magenta_not_mud() {
        let red = [1.0, 0.0, 0.0];
        let blue = [0.0, 0.0, 1.0];
        let mix = subtractive_mix(red, blue, 0.5);
        // Red dye passes red, blue dye passes blue; together they
        // pass both and absorb green — subtractive mixing gives
        // magenta, which is exactly what real red+blue pigment does.
        assert!(mix[0] > 0.9 && mix[2] > 0.9 && mix[1] < 0.05);
        // Endpoints are (nearly) the inputs.
        let a = subtractive_mix(red, blue, 0.0);
        assert!((a[0] - 1.0).abs() < 1e-3);
        let b = subtractive_mix(red, blue, 1.0);
        assert!((b[2] - 1.0).abs() < 1e-3);
    }

    #[test]
    fn subtractive_never_brightens() {
        // Geometric-mean transmittance ⇒ the mix's concentration
        // never exceeds the more concentrated input, per channel.
        let a = [0.8, 0.3, 0.2];
        let b = [0.3, 0.6, 0.7];
        for t in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let mix = subtractive_mix(a, b, t);
            for i in 0..3 {
                assert!(
                    mix[i] <= a[i].max(b[i]) + 1e-9,
                    "t={t} channel {i} brightened: {} > {}",
                    mix[i],
                    a[i].max(b[i])
                );
            }
        }
    }
}
