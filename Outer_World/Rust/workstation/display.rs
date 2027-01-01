//! Display geometry — how screens map the world into pixels.
//!
//! A desktop is a set of rectangles in a global coordinate space,
//! each with its own DPI scale. Pointer positions arrive in global
//! device pixels; windows live in logical coordinates. The math
//! here is the change of basis between those frames — plus the
//! aspect-ratio-preserving transforms (letterboxing, fitting) that
//! keep a picture honest on a screen it wasn't drawn for.

/// An axis-aligned rectangle: origin at top-left, size in the
/// caller's coordinate units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Rect {
    /// New.
    pub fn new(x: f64, y: f64, w: f64, h: f64) -> Self {
        Self { x, y, w, h }
    }

    /// Right.
    pub fn right(&self) -> f64 {
        self.x + self.w
    }

    /// Bottom.
    pub fn bottom(&self) -> f64 {
        self.y + self.h
    }

    /// Contains.
    pub fn contains(&self, px: f64, py: f64) -> bool {
        px >= self.x && px < self.right() && py >= self.y && py < self.bottom()
    }

    /// Overlap area — zero when the rects merely touch.
    pub fn intersection_area(&self, other: &Rect) -> f64 {
        let w = (self.right().min(other.right()) - self.x.max(other.x)).max(0.0);
        let h = (self.bottom().min(other.bottom()) - self.y.max(other.y)).max(0.0);
        w * h
    }

    /// Scale about the rect's own center — the transform "zoom this
    /// window" actually is.
    pub fn scaled_about_center(&self, factor: f64) -> Rect {
        let nw = self.w * factor;
        let nh = self.h * factor;
        Rect::new(
            self.x + (self.w - nw) / 2.0,
            self.y + (self.h - nh) / 2.0,
            nw,
            nh,
        )
    }

    /// Largest rectangle with `target_aspect` (w/h) that fits inside
    /// `self`, centered — the letterbox/pillarbox transform.
    pub fn fit_aspect(&self, target_aspect: f64) -> Rect {
        let current = self.w / self.h.max(1e-9);
        let (w, h) = if current > target_aspect {
            // Too wide: constrain by height.
            (self.h * target_aspect, self.h)
        } else {
            (self.w, self.w / target_aspect)
        };
        Rect::new(
            self.x + (self.w - w) / 2.0,
            self.y + (self.h - h) / 2.0,
            w,
            h,
        )
    }
}

/// One monitor in the global framebuffer.
#[derive(Debug, Clone)]
pub struct Display {
    pub name: String,
    /// Origin in global device pixels.
    pub origin: (i64, i64),
    pub size_px: (u32, u32),
    /// Device pixels per logical pixel (1.0 = 96 DPI baseline).
    pub scale: f64,
}

impl Display {
    /// Does this display contain the global point?
    pub fn contains(&self, gx: i64, gy: i64) -> bool {
        gx >= self.origin.0
            && gy >= self.origin.1
            && gx < self.origin.0 + self.size_px.0 as i64
            && gy < self.origin.1 + self.size_px.1 as i64
    }

    /// Global device pixel → this display's logical coordinates.
    pub fn to_logical(&self, gx: i64, gy: i64) -> (f64, f64) {
        (
            (gx - self.origin.0) as f64 / self.scale,
            (gy - self.origin.1) as f64 / self.scale,
        )
    }

    /// Logical coordinate → global device pixel (may land on
    /// another display — callers check `contains` first).
    pub fn to_global(&self, lx: f64, ly: f64) -> (i64, i64) {
        (
            self.origin.0 + (lx * self.scale).round() as i64,
            self.origin.1 + (ly * self.scale).round() as i64,
        )
    }
}

/// The display containing a global point, if any.
pub fn display_at(displays: &[Display], gx: i64, gy: i64) -> Option<&Display> {
    displays.iter().find(|d| d.contains(gx, gy))
}

/// Union bounding box of all displays — the virtual desktop.
pub fn virtual_desktop(displays: &[Display]) -> Option<Rect> {
    let mut it = displays.iter();
    let first = it.next()?;
    let mut r = Rect::new(
        first.origin.0 as f64,
        first.origin.1 as f64,
        first.size_px.0 as f64,
        first.size_px.1 as f64,
    );
    for d in it {
        let dr = Rect::new(
            d.origin.0 as f64,
            d.origin.1 as f64,
            d.size_px.0 as f64,
            d.size_px.1 as f64,
        );
        let x0 = r.x.min(dr.x);
        let y0 = r.y.min(dr.y);
        let x1 = r.right().max(dr.right());
        let y1 = r.bottom().max(dr.bottom());
        r = Rect::new(x0, y0, x1 - x0, y1 - y0);
    }
    Some(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rect_basics() {
        let a = Rect::new(0.0, 0.0, 10.0, 10.0);
        let b = Rect::new(5.0, 5.0, 10.0, 10.0);
        assert!(a.contains(9.9, 9.9));
        assert!(!a.contains(10.0, 5.0)); // half-open
        assert!((a.intersection_area(&b) - 25.0).abs() < 1e-9);
    }

    #[test]
    fn fit_aspect_letterboxes() {
        let screen = Rect::new(0.0, 0.0, 1920.0, 1080.0); // 16:9
        // A 4:3 image on a 16:9 screen → pillarboxed? No: 4:3 is
        // taller ratio-wise → letterbox top/bottom.
        let fit = screen.fit_aspect(4.0 / 3.0);
        assert!((fit.w - 1440.0).abs() < 1e-6);
        assert!((fit.h - 1080.0).abs() < 1e-6);
        assert!((fit.y - 0.0).abs() < 1e-6);
        // Centered horizontally.
        assert!((fit.x - 240.0).abs() < 1e-6);
    }

    #[test]
    fn display_coordinate_roundtrip() {
        let d = Display {
            name: "HDMI-1".into(),
            origin: (1920, 0),
            size_px: (2560, 1440),
            scale: 2.0,
        };
        // Global (2560, 200) → local logical ((2560−1920)/2, 200/2)
        let (lx, ly) = d.to_logical(2560, 200);
        assert!((lx - 320.0).abs() < 1e-9 && (ly - 100.0).abs() < 1e-9);
        let (gx, gy) = d.to_global(lx, ly);
        assert_eq!((gx, gy), (2560, 200));
    }

    #[test]
    fn virtual_desktop_spans_monitors() {
        let ds = vec![
            Display {
                name: "left".into(),
                origin: (0, 0),
                size_px: (1920, 1080),
                scale: 1.0,
            },
            Display {
                name: "right".into(),
                origin: (1920, -200),
                size_px: (2560, 1440),
                scale: 2.0,
            },
        ];
        let vd = virtual_desktop(&ds).unwrap();
        assert_eq!(vd.x, 0.0);
        assert_eq!(vd.y, -200.0);
        assert_eq!(vd.right(), 4480.0);
        assert_eq!(vd.bottom(), 1240.0);
        assert!(display_at(&ds, 3000, 500).unwrap().name == "right");
        assert!(display_at(&ds, 100, 500).unwrap().name == "left");
    }
}
