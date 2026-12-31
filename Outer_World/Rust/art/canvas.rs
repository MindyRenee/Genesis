//! The raster surface — a canvas as a field of coverage values.
//!
//! Pixels are straight-alpha `[r, g, b, a]` quads in linear light.
//! Compositing is the Porter–Duff "over" operator; polygon fill is
//! even-odd scanline conversion. This is the paper under the brush —
//! geometry decides *where*, alpha decides *how much*.

use crate::outer_world::art::color::linear_to_srgb;

/// One pixel: straight-alpha RGBA, each channel in `[0, 1]`, linear
/// light (not gamma-encoded — encode at export, not at paint time).
pub type Pixel = [f64; 4];

/// A width × height raster.
pub struct Canvas {
    pub width: usize,
    pub height: usize,
    /// Row-major, `pixels[y * width + x]`.
    pub pixels: Vec<Pixel>,
}

impl Canvas {
    /// A blank (fully transparent) canvas.
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            pixels: vec![[0.0; 4]; width * height],
        }
    }

    /// Solid-color canvas.
    pub fn filled(width: usize, height: usize, color: Pixel) -> Self {
        let mut c = Self::new(width, height);
        c.pixels.fill(color);
        c
    }

    /// Bounds-checked pixel access; out-of-range reads as transparent.
    pub fn get(&self, x: isize, y: isize) -> Pixel {
        if x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height {
            return [0.0; 4];
        }
        self.pixels[y as usize * self.width + x as usize]
    }

    /// Source-over composite of `src` onto the pixel at `(x, y)`.
    /// Out-of-range writes are dropped — a stroke may leave the paper.
    pub fn blend(&mut self, x: isize, y: isize, src: Pixel) {
        if x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height {
            return;
        }
        let dst = &mut self.pixels[y as usize * self.width + x as usize];
        let sa = src[3].clamp(0.0, 1.0);
        let da = dst[3];
        let oa = sa + da * (1.0 - sa);
        if oa <= 0.0 {
            *dst = [0.0; 4];
            return;
        }
        for i in 0..3 {
            dst[i] = (src[i] * sa + dst[i] * da * (1.0 - sa)) / oa;
        }
        dst[3] = oa;
    }

    /// Copy the whole raster so an op can be taken back (undo).
    pub fn snapshot(&self) -> Vec<Pixel> {
        self.pixels.clone()
    }

    /// Put a snapshot back on this raster (undo/redo), when the shape
    /// still matches; a mismatch is ignored rather than resized.
    pub fn restore(&mut self, snapshot: &[Pixel]) {
        if snapshot.len() == self.pixels.len() {
            self.pixels.copy_from_slice(snapshot);
        }
    }

    /// Paint a solid rectangle (clamped to the canvas).
    pub fn fill_rect(&mut self, x: isize, y: isize, w: usize, h: usize, color: Pixel) {
        for dy in 0..h as isize {
            for dx in 0..w as isize {
                self.blend(x + dx, y + dy, color);
            }
        }
    }

    /// Draw a line by DDA stepping — one blended sample per pixel
    /// column/row crossed, so diagonal strokes don't skip.
    pub fn draw_line(&mut self, x0: isize, y0: isize, x1: isize, y1: isize, color: Pixel) {
        let dx = (x1 - x0).abs();
        let dy = -(y1 - y0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        let (mut x, mut y) = (x0, y0);
        loop {
            self.blend(x, y, color);
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }

    /// Fill a polygon (even-odd rule) by scanline: for each pixel
    /// row, find edge crossings and blend between pairs.
    pub fn fill_polygon(&mut self, verts: &[(isize, isize)], color: Pixel) {
        if verts.len() < 3 {
            return;
        }
        let y_min = verts.iter().map(|v| v.1).min().unwrap();
        let y_max = verts.iter().map(|v| v.1).max().unwrap();
        for y in y_min..=y_max {
            // x-coordinates where the polygon boundary crosses
            // this scanline (at y + 0.5, pixel centers).
            let mut xs: Vec<f64> = Vec::new();
            let yc = y as f64 + 0.5;
            for i in 0..verts.len() {
                let (x1, y1) = (verts[i].0 as f64, verts[i].1 as f64);
                let (x2, y2) = (
                    verts[(i + 1) % verts.len()].0 as f64,
                    verts[(i + 1) % verts.len()].1 as f64,
                );
                if (y1 <= yc && y2 > yc) || (y2 <= yc && y1 > yc) {
                    xs.push(x1 + (yc - y1) / (y2 - y1) * (x2 - x1));
                }
            }
            xs.sort_by(f64::total_cmp);
            for pair in xs.as_chunks::<2>().0 {
                let (xa, xb) = (pair[0].ceil() as isize, pair[1].floor() as isize);
                for x in xa..=xb {
                    self.blend(x, y, color);
                }
            }
        }
    }

    /// Encode to 8-bit sRGB RGBA — the export boundary where linear
    /// light becomes something a file format can hold.
    pub fn to_rgba8(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.pixels.len() * 4);
        for p in &self.pixels {
            for &c in p.iter().take(3) {
                out.push((linear_to_srgb(c.clamp(0.0, 1.0)) * 255.0).round() as u8);
            }
            out.push((p[3].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn over_operator_math() {
        let mut c = Canvas::new(1, 1);
        // 50% red over 50% blue:
        // αo = .5 + .5·.5 = .75; r = (1·.5 + 0)/.75 = 2/3; b = (1·.5·.5)/.75 = 1/3
        c.blend(0, 0, [0.0, 0.0, 1.0, 0.5]);
        c.blend(0, 0, [1.0, 0.0, 0.0, 0.5]);
        let p = c.get(0, 0);
        assert!((p[0] - 2.0 / 3.0).abs() < 1e-12);
        assert!((p[2] - 1.0 / 3.0).abs() < 1e-12);
        assert!((p[3] - 0.75).abs() < 1e-12);
    }

    #[test]
    fn polygon_fill_covers_interior() {
        let mut c = Canvas::new(10, 10);
        c.fill_polygon(&[(1, 1), (8, 1), (8, 8), (1, 8)], [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(c.get(4, 4)[3], 1.0); // interior filled
        assert_eq!(c.get(0, 0)[3], 0.0); // corner outside
        assert_eq!(c.get(9, 9)[3], 0.0);
    }

    #[test]
    fn line_draws_connected_path() {
        let mut c = Canvas::new(10, 10);
        c.draw_line(0, 0, 9, 9, [1.0, 1.0, 1.0, 1.0]);
        // Diagonal must be unbroken.
        for i in 0..10 {
            assert_eq!(c.get(i, i)[3], 1.0, "gap at ({i},{i})");
        }
    }

    #[test]
    fn snapshot_and_restore_undo_a_mark() {
        let mut c = Canvas::new(4, 3);
        let blank = c.snapshot();
        c.fill_rect(1, 1, 2, 1, [1.0, 0.0, 0.0, 1.0]);
        assert!(c.get(1, 1)[3] > 0.0);
        c.restore(&blank);
        assert_eq!(c.get(1, 1), [0.0; 4]);
    }

    #[test]
    fn export_encodes_srgb() {
        let mut c = Canvas::new(1, 1);
        c.blend(0, 0, [1.0, 0.5, 0.0, 1.0]); // linear light
        let px = c.to_rgba8();
        // linear 1.0 → sRGB 255; linear 0.5 → ≈188 (not 128 — gamma!)
        assert_eq!(px[0], 255);
        assert!(px[1] > 180 && px[1] < 195, "got {}", px[1]);
    }
}
