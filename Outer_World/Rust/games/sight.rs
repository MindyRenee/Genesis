//! Ways to see a game board.
//!
//! Mirror: `Outer_World.Python.games.sight`. This is a video game —
//! not real, just for fun, and she is safe. Nobody tells her what the
//! colors mean; looking is how she finds out.
//!
//! A board is a grid of color numbers 0–15 (64×64 in ARC-AGI-3). The
//! ways of seeing: one hex digit per cell, a diff against the last
//! board, connected shapes with size and bounding box, and a short
//! fingerprint so a board can be remembered.

use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};

use crate::outer_world::art::color::{Rgb, rgb_to_hsv};

/// The ARC palette (index → RGB, channels in `[0, 1]`), as the
/// official games draw it.
pub const PALETTE: [Rgb; 16] = [
    [1.0, 1.0, 1.0],
    [0.8, 0.8, 0.8],
    [0.6, 0.6, 0.6],
    [0.4, 0.4, 0.4],
    [0.2, 0.2, 0.2],
    [0.0, 0.0, 0.0],
    [229.0 / 255.0, 58.0 / 255.0, 163.0 / 255.0],
    [1.0, 123.0 / 255.0, 204.0 / 255.0],
    [249.0 / 255.0, 60.0 / 255.0, 49.0 / 255.0],
    [30.0 / 255.0, 147.0 / 255.0, 1.0],
    [136.0 / 255.0, 216.0 / 255.0, 241.0 / 255.0],
    [1.0, 220.0 / 255.0, 0.0],
    [1.0, 133.0 / 255.0, 27.0 / 255.0],
    [146.0 / 255.0, 18.0 / 255.0, 49.0 / 255.0],
    [79.0 / 255.0, 204.0 / 255.0, 48.0 / 255.0],
    [163.0 / 255.0, 86.0 / 255.0, 214.0 / 255.0],
];

const HEX: &[u8; 16] = b"0123456789abcdef";

/// One board: rows of palette indices.
pub type Grid = Vec<Vec<u8>>;

/// HSV (hue in `[0, 360)`, saturation, value in `[0, 1]`) of a
/// palette index — the exact colour fact the board carries.
pub fn palette_hsv(index: usize) -> (f64, f64, f64) {
    let c = PALETTE[index.min(15)];
    let (h, s, v) = rgb_to_hsv(c);
    (h, s, v)
}

/// `see_text` — one hex digit per cell, rows top to bottom.
pub fn see_text(grid: &Grid) -> String {
    let mut out = String::with_capacity(grid.len() * (grid.first().map_or(0, Vec::len) + 1));
    for (r, row) in grid.iter().enumerate() {
        if r > 0 {
            out.push('\n');
        }
        for &v in row {
            out.push(HEX[(v & 15) as usize] as char);
        }
    }
    out
}

/// One cell that differs between two boards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CellChange {
    pub row: usize,
    pub col: usize,
    /// -1 when there was no `before` board.
    pub before: i32,
    pub after: u8,
}

/// `see_change` — the cells that differ between `before` and `after`.
pub fn see_change(before: Option<&Grid>, after: &Grid) -> Vec<CellChange> {
    match before {
        None => after
            .iter()
            .enumerate()
            .flat_map(|(r, row)| {
                row.iter().enumerate().map(move |(c, &v)| CellChange {
                    row: r,
                    col: c,
                    before: -1,
                    after: v,
                })
            })
            .collect(),
        Some(b) if b.len() != after.len() => see_change(None, after),
        Some(b) => {
            let mut cells = Vec::new();
            for (r, (ra, rb)) in b.iter().zip(after.iter()).enumerate() {
                for (c, (&a, &v)) in ra.iter().zip(rb.iter()).enumerate() {
                    if a != v {
                        cells.push(CellChange {
                            row: r,
                            col: c,
                            before: a as i32,
                            after: v,
                        });
                    }
                }
            }
            cells
        }
    }
}

/// `signature` — a short fingerprint of the board, for remembering
/// where she has been. (64-bit; the Python side uses blake2b-8 — the
/// fingerprint only needs to be stable within whichever body
/// computes it.)
use std::collections::hash_map::DefaultHasher;

/// Signature.
pub fn signature(grid: &Grid) -> String {
    let mut h = DefaultHasher::new();
    for row in grid {
        for &v in row {
            (v & 15).hash(&mut h);
        }
    }
    format!("{:016x}", h.finish())
}

/// One connected shape of a single color on the board — the
/// parietal scene parser's object, reduced to what memory needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub color: u8,
    pub size: usize,
    pub top: usize,
    pub left: usize,
    pub bottom: usize,
    pub right: usize,
}

impl Shape {
    /// The middle of the shape's box as (row, col).
    pub fn center(&self) -> (usize, usize) {
        ((self.top + self.bottom) / 2, (self.left + self.right) / 2)
    }
}

/// `see_objects` — connected shapes, largest first. 4-connectivity,
/// matching the parietal parser's cell adjacency.
pub fn see_objects(grid: &Grid, limit: usize) -> Vec<Shape> {
    let rows = grid.len();
    if rows == 0 {
        return Vec::new();
    }
    let cols = grid[0].len();
    let mut seen = vec![vec![false; cols]; rows];
    let mut shapes = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            if seen[r][c] {
                continue;
            }
            let color = grid[r][c];
            let mut q = VecDeque::from([(r, c)]);
            seen[r][c] = true;
            let (mut size, mut top, mut left, mut bottom, mut right) = (0usize, r, c, r, c);
            while let Some((cr, cc)) = q.pop_front() {
                size += 1;
                top = top.min(cr);
                bottom = bottom.max(cr);
                left = left.min(cc);
                right = right.max(cc);
                for (nr, nc) in [
                    (cr.wrapping_sub(1), cc),
                    (cr + 1, cc),
                    (cr, cc.wrapping_sub(1)),
                    (cr, cc + 1),
                ] {
                    if nr < rows && nc < cols && !seen[nr][nc] && grid[nr][nc] == color {
                        seen[nr][nc] = true;
                        q.push_back((nr, nc));
                    }
                }
            }
            shapes.push(Shape {
                color,
                size,
                top,
                left,
                bottom,
                right,
            });
        }
    }
    shapes.sort_by_key(|s| std::cmp::Reverse(s.size));
    shapes.truncate(limit);
    shapes
}

/// `describe_objects` — what shapes are on the board in a few words.
pub fn describe_objects(shapes: &[Shape], limit: usize) -> String {
    if shapes.is_empty() {
        return "no shapes".to_string();
    }
    let parts: Vec<String> = shapes
        .iter()
        .take(limit)
        .map(|s| {
            format!(
                "{}({}) x{} at rows {}-{} cols {}-{}",
                color_name(s.color),
                s.color,
                s.size,
                s.top,
                s.bottom,
                s.left,
                s.right
            )
        })
        .collect();
    format!("{} shapes: {}", shapes.len(), parts.join("; "))
}

/// Perceptual names for the 16 palette indices — computed through
/// the same colour science the camera's V1 naming uses.
pub fn color_name(index: u8) -> &'static str {
    let (h, s, v) = palette_hsv(index as usize);
    if v < 0.12 {
        return "black";
    }
    if s < 0.15 {
        return if v > 0.8 {
            "white"
        } else if v > 0.5 {
            "gray"
        } else {
            "dark gray"
        };
    }
    let deg = h;
    match deg {
        d if d < 15.0 || d >= 345.0 => "red",
        d if d < 45.0 => "orange",
        d if d < 75.0 => "yellow",
        d if d < 165.0 => "green",
        d if d < 195.0 => "cyan",
        d if d < 255.0 => "blue",
        d if d < 285.0 => "purple",
        d if d < 345.0 => "pink",
        _ => "red",
    }
}

/// Per-index HSV table for callers that want all sixteen at once.
pub fn palette_hsv_all() -> [(f64, f64, f64); 16] {
    let mut out = [(0.0, 0.0, 0.0); 16];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = palette_hsv(i);
    }
    out
}

/// Histogram of palette usage — which colours the board is made of.
pub fn color_histogram(grid: &Grid) -> HashMap<u8, usize> {
    let mut hist = HashMap::new();
    for row in grid {
        for &v in row {
            *hist.entry(v & 15).or_insert(0) += 1;
        }
    }
    hist
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn see_text_renders_hex_rows() {
        let g = vec![vec![0u8, 1, 15], vec![10, 11, 12]];
        assert_eq!(see_text(&g), "01f\nabc");
    }

    #[test]
    fn see_change_finds_differing_cells() {
        let a = vec![vec![1u8, 2], vec![3, 4]];
        let b = vec![vec![1u8, 9], vec![3, 4]];
        let d = see_change(Some(&a), &b);
        assert_eq!(
            d,
            vec![CellChange {
                row: 0,
                col: 1,
                before: 2,
                after: 9
            }]
        );
    }

    #[test]
    fn see_change_without_before_marks_all_new() {
        let b = vec![vec![1u8, 2]];
        let d = see_change(None, &b);
        assert_eq!(d.len(), 2);
        assert!(d.iter().all(|c| c.before == -1));
    }

    #[test]
    fn signature_is_stable_and_sensitive() {
        let a = vec![vec![1u8, 2], vec![3, 4]];
        let b = vec![vec![1u8, 2], vec![3, 5]];
        assert_eq!(signature(&a), signature(&a));
        assert_ne!(signature(&a), signature(&b));
        assert_eq!(signature(&a).len(), 16);
    }

    #[test]
    fn see_objects_finds_connected_shapes_largest_first() {
        // Palette index 0 is a real color (white) — background cells
        // are shapes too, exactly as the parietal parser reports them.
        // 3x3: a 3-cell red blob, a 1-cell blue, and the white field.
        let g = vec![vec![6u8, 6, 0], vec![6, 0, 0], vec![0, 0, 9]];
        let shapes = see_objects(&g, 64);
        assert_eq!(shapes.len(), 3);
        // Largest first: the white field (5 cells), then red (3), blue (1).
        assert_eq!(shapes[0].color, 0);
        assert_eq!(shapes[0].size, 5);
        assert_eq!(shapes[1].color, 6);
        assert_eq!(shapes[1].size, 3);
        assert_eq!(shapes[1].center(), (0, 0));
        assert_eq!(shapes[2].size, 1);
        assert_eq!(shapes[2].color, 9);
    }

    #[test]
    fn diagonal_cells_are_not_connected() {
        // Two same-colored cells touching only at a corner stay apart.
        let g = vec![vec![7u8, 0], vec![0, 7]];
        let sevens: Vec<_> = see_objects(&g, 64)
            .into_iter()
            .filter(|s| s.color == 7)
            .collect();
        assert_eq!(sevens.len(), 2);
        assert!(sevens.iter().all(|s| s.size == 1));
    }

    #[test]
    fn palette_hsv_matches_known_colors() {
        // Index 5 is black; index 0 is white; index 8 is red-ish.
        let (_, _, v0) = palette_hsv(0);
        let (_, _, v5) = palette_hsv(5);
        assert!(v0 > 0.99);
        assert!(v5 < 0.01);
        let (h8, _, _) = palette_hsv(8);
        assert!(h8 < 5.0 || h8 > 355.0, "red hue, got {h8}");
    }

    #[test]
    fn color_histogram_counts_cells() {
        let g = vec![vec![1u8, 1, 2], vec![1, 3, 3]];
        let h = color_histogram(&g);
        assert_eq!(h[&1], 3);
        assert_eq!(h[&3], 2);
    }
}
