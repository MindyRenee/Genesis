//! Spatial substrate — the grid mathematics of parietal spatial
//! reasoning.
//!
//! This is the machine half of `Self_World/Python/parietal_lobe/`:
//! where the Python layer names scenes, grounds relations, and runs
//! the induction search, this module owns the substrate the search
//! computes over — the immutable cell field and the transformation
//! group's pure members: the dihedral ops (rotations, reflections),
//! recoloring, translation, scaling, tiling, cropping, and the
//! cell-accuracy metric the verifier scores hypotheses with.
//!
//! Scene-dependent transforms (gravity over perceived objects,
//! enclosed-region fills, object recoloring) stay in Python — they
//! consume `scene.py` output, and perception is a different
//! faculty's work, not substrate math.
//!
//! Reaches Python through the `genesis_body` extension
//! (`python_ext.rs`); the word side that calls through is
//! `parietal_lobe/spatial/rust.py`.

use std::collections::HashMap;

/// An immutable 2-D field of integer cells — the Rust twin of
/// `parietal_lobe/grid.py`'s `Grid`. Row-major: cell `(r, c)` lives
/// at `cells[r * w + c]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpatialGrid {
    pub w: usize,
    pub h: usize,
    pub cells: Vec<i64>,
}

impl SpatialGrid {
    /// Build from row-major nested rows; `None` on ragged or empty
    /// input — the same contract `Grid.__init__` enforces.
    pub fn new(rows: &[Vec<i64>]) -> Option<Self> {
        let h = rows.len();
        if h == 0 || rows[0].is_empty() {
            return None;
        }
        let w = rows[0].len();
        if rows.iter().any(|r| r.len() != w) {
            return None;
        }
        let mut cells = Vec::with_capacity(w * h);
        for row in rows {
            cells.extend_from_slice(row);
        }
        Some(Self { w, h, cells })
    }

    /// At.
    pub fn at(&self, r: usize, c: usize) -> i64 {
        self.cells[r * self.w + c]
    }

    /// To rows.
    pub fn to_rows(&self) -> Vec<Vec<i64>> {
        self.cells
            .chunks(self.w)
            .map(|chunk| chunk.to_vec())
            .collect()
    }

    /// Fraction of cells equal to `other`'s; 0.0 when shapes
    /// differ — the verifier's cell-accuracy (`_cell_accuracy`).
    pub fn accuracy(&self, other: &SpatialGrid) -> f64 {
        if self.w != other.w || self.h != other.h {
            return 0.0;
        }
        let same = self
            .cells
            .iter()
            .zip(other.cells.iter())
            .filter(|(a, b)| a == b)
            .count();
        same as f64 / self.cells.len() as f64
    }

    /// Most frequent cell value — the conventional background.
    /// Ties resolve to the value seen first in row-major order,
    /// matching `Counter.most_common(1)`'s stable ordering.
    pub fn most_common_color(&self) -> i64 {
        let mut counts: HashMap<i64, (usize, usize)> = HashMap::new();
        for (i, &v) in self.cells.iter().enumerate() {
            counts.entry(v).and_modify(|e| e.0 += 1).or_insert((1, i));
        }
        counts
            .into_iter()
            .max_by(|a, b| a.1.0.cmp(&b.1.0).then(b.1.1.cmp(&a.1.1)))
            .map(|(v, _)| v)
            .unwrap_or(0)
    }

    // ── The transformation group ─────────────────────────────
    // Each returns a new grid; shapes may change (scale, tile,
    // crop) exactly as the Python primitives do.

    /// Rotate clockwise 90° × `turns` (mod 4).
    pub fn rotate90(&self, turns: usize) -> Self {
        let mut rows = self.to_rows();
        for _ in 0..turns % 4 {
            let h = rows.len();
            let w = rows[0].len();
            let mut next = vec![vec![0i64; h]; w];
            for r in 0..h {
                for c in 0..w {
                    next[c][h - 1 - r] = rows[r][c];
                }
            }
            rows = next;
        }
        Self::new(&rows).expect("rotation preserves rectangularity")
    }

    /// Mirror left-right.
    pub fn reflect_h(&self) -> Self {
        let rows: Vec<Vec<i64>> = self
            .to_rows()
            .into_iter()
            .map(|row| row.into_iter().rev().collect())
            .collect();
        Self::new(&rows).expect("reflection preserves rectangularity")
    }

    /// Mirror top-bottom.
    pub fn reflect_v(&self) -> Self {
        let mut rows = self.to_rows();
        rows.reverse();
        Self::new(&rows).expect("reflection preserves rectangularity")
    }

    /// Transpose along the main diagonal.
    pub fn reflect_diag(&self) -> Self {
        let rows: Vec<Vec<i64>> = (0..self.w)
            .map(|c| (0..self.h).map(|r| self.at(r, c)).collect())
            .collect();
        Self::new(&rows).expect("transpose of a non-empty grid is non-empty")
    }

    /// Scale each cell to a `factor`×`factor` block. Each source row
    /// expands into `factor` consecutive copies — matching
    /// `Grid.scale`'s `for row ... for _ in range(factor)` order.
    pub fn scale(&self, factor: usize) -> Option<Self> {
        if factor < 1 {
            return None;
        }
        let mut rows = Vec::with_capacity(self.h * factor);
        for row in self.to_rows() {
            let mut out = Vec::with_capacity(self.w * factor);
            for v in row {
                out.extend(std::iter::repeat_n(v, factor));
            }
            for _ in 0..factor {
                rows.push(out.clone());
            }
        }
        Self::new(&rows)
    }

    /// Tile the grid `reps_r` × `reps_c` times.
    pub fn tile(&self, reps_r: usize, reps_c: usize) -> Option<Self> {
        if reps_r == 0 || reps_c == 0 {
            return None;
        }
        let rows = self.to_rows();
        let mut out = Vec::with_capacity(self.h * reps_r);
        for _ in 0..reps_r {
            for row in &rows {
                let mut tiled = Vec::with_capacity(self.w * reps_c);
                for _ in 0..reps_c {
                    tiled.extend_from_slice(row);
                }
                out.push(tiled);
            }
        }
        Self::new(&out)
    }

    /// Extract the rectangle at (`top`, `left`) of `height`×`width`.
    /// Out-of-range edges are not checked — callers pass valid boxes,
    /// matching `Grid.subgrid`'s slicing contract.
    pub fn subgrid(&self, top: usize, left: usize, height: usize, width: usize) -> Option<Self> {
        if top + height > self.h || left + width > self.w {
            return None;
        }
        let rows: Vec<Vec<i64>> = (top..top + height)
            .map(|r| self.cells[r * self.w + left..r * self.w + left + width].to_vec())
            .collect();
        Self::new(&rows)
    }

    /// Crop to the bounding box of non-background cells; returns a
    /// clone of self when only background remains.
    pub fn crop_to_content(&self, background: Option<i64>) -> Self {
        let bg = background.unwrap_or_else(|| self.most_common_color());
        let mut min_r = self.h;
        let mut min_c = self.w;
        let mut max_r = 0usize;
        let mut max_c = 0usize;
        let mut any = false;
        for r in 0..self.h {
            for c in 0..self.w {
                if self.at(r, c) != bg {
                    any = true;
                    min_r = min_r.min(r);
                    min_c = min_c.min(c);
                    max_r = max_r.max(r);
                    max_c = max_c.max(c);
                }
            }
        }
        if !any {
            return self.clone();
        }
        self.subgrid(min_r, min_c, max_r - min_r + 1, max_c - min_c + 1)
            .expect("content bbox is in range")
    }

    /// Crop to the bounding box of the given cells.
    pub fn crop_to_cells(&self, cells: &[(usize, usize)]) -> Option<Self> {
        if cells.is_empty() {
            return None;
        }
        let min_r = cells.iter().map(|p| p.0).min()?;
        let min_c = cells.iter().map(|p| p.1).min()?;
        let max_r = cells.iter().map(|p| p.0).max()?;
        let max_c = cells.iter().map(|p| p.1).max()?;
        self.subgrid(min_r, min_c, max_r - min_r + 1, max_c - min_c + 1)
    }

    /// Rewrite cell values via a color map; unmapped values keep.
    pub fn recolor(&self, mapping: &HashMap<i64, i64>) -> Self {
        let cells: Vec<i64> = self
            .cells
            .iter()
            .map(|&v| *mapping.get(&v).unwrap_or(&v))
            .collect();
        Self {
            w: self.w,
            h: self.h,
            cells,
        }
    }

    /// Move the given cells by (`dr`, `dc`), leaving `background`
    /// behind; out-of-frame destinations are clipped. Sources are
    /// cleared before destinations paint, so a destination can
    /// never be erased by a later source (`translate_cells`).
    pub fn translate_cells(
        &self,
        cells: &[(usize, usize)],
        dr: i64,
        dc: i64,
        background: i64,
    ) -> Self {
        let mut rows: Vec<Vec<i64>> = self.to_rows();
        for &(r, c) in cells {
            rows[r][c] = background;
        }
        for &(r, c) in cells {
            let nr = r as i64 + dr;
            let nc = c as i64 + dc;
            if nr >= 0 && nc >= 0 && (nr as usize) < self.h && (nc as usize) < self.w {
                rows[nr as usize][nc as usize] = self.at(r, c);
            }
        }
        Self::new(&rows).expect("translation preserves rectangularity")
    }

    /// Rigid translation of every non-zero cell — `_apply_shift`'s
    /// unclamped branch. `clamp` pins overshooting cells to the
    /// boundary instead of dropping them.
    pub fn shift(&self, dr: i64, dc: i64, clamp: bool) -> Self {
        if clamp {
            let mut rows = vec![vec![0i64; self.w]; self.h];
            for r in 0..self.h {
                for c in 0..self.w {
                    let v = self.at(r, c);
                    if v == 0 {
                        continue;
                    }
                    let nr = ((r as i64 + dr).clamp(0, self.h as i64 - 1)) as usize;
                    let nc = ((c as i64 + dc).clamp(0, self.w as i64 - 1)) as usize;
                    rows[nr][nc] = v;
                }
            }
            return Self::new(&rows).expect("clamped shift preserves rectangularity");
        }
        let cells: Vec<(usize, usize)> = (0..self.h)
            .flat_map(|r| (0..self.w).map(move |c| (r, c)))
            .filter(|&(r, c)| self.at(r, c) != 0)
            .collect();
        self.translate_cells(&cells, dr, dc, 0)
    }

    /// Paint cells with a value.
    pub fn overlay(&self, cells: &[(usize, usize)], value: i64) -> Self {
        let mut rows: Vec<Vec<i64>> = self.to_rows();
        for &(r, c) in cells {
            if r < self.h && c < self.w {
                rows[r][c] = value;
            }
        }
        Self::new(&rows).expect("overlay preserves rectangularity")
    }

    /// Paste another grid at (`top`, `left`), clipping at edges.
    pub fn paste(&self, other: &SpatialGrid, top: usize, left: usize) -> Self {
        let mut rows: Vec<Vec<i64>> = self.to_rows();
        for r in 0..other.h {
            for c in 0..other.w {
                let nr = top + r;
                let nc = left + c;
                if nr < self.h && nc < self.w {
                    rows[nr][nc] = other.at(r, c);
                }
            }
        }
        Self::new(&rows).expect("paste preserves rectangularity")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(rows: &[&[i64]]) -> SpatialGrid {
        SpatialGrid::new(&rows.iter().map(|r| r.to_vec()).collect::<Vec<Vec<i64>>>()).unwrap()
    }

    #[test]
    fn dihedral_ops_match_python_semantics() {
        let g = grid(&[&[1, 2], &[3, 4]]);
        assert_eq!(g.rotate90(1).to_rows(), vec![vec![3, 1], vec![4, 2]]);
        assert_eq!(g.rotate90(2).to_rows(), vec![vec![4, 3], vec![2, 1]]);
        assert_eq!(g.reflect_h().to_rows(), vec![vec![2, 1], vec![4, 3]]);
        assert_eq!(g.reflect_v().to_rows(), vec![vec![3, 4], vec![1, 2]]);
        assert_eq!(g.reflect_diag().to_rows(), vec![vec![1, 3], vec![2, 4]]);
    }

    #[test]
    fn shift_clips_and_clamps() {
        let g = grid(&[&[1, 0], &[0, 0]]);
        // Unclamped: the cell moves off-frame and is dropped.
        assert_eq!(g.shift(0, 5, false).to_rows(), vec![vec![0, 0], vec![0, 0]]);
        // Clamped: it pins to the right edge.
        assert_eq!(g.shift(0, 5, true).to_rows(), vec![vec![0, 1], vec![0, 0]]);
        assert_eq!(
            g.shift(-1, 0, false).to_rows(),
            vec![vec![0, 0], vec![0, 0]]
        );
    }

    #[test]
    fn recolor_and_accuracy() {
        let g = grid(&[&[1, 2], &[2, 1]]);
        let mut map = HashMap::new();
        map.insert(1i64, 7i64);
        let r = g.recolor(&map);
        assert_eq!(r.to_rows(), vec![vec![7, 2], vec![2, 7]]);
        assert_eq!(g.accuracy(&r), 0.5);
        assert_eq!(g.accuracy(&g.clone()), 1.0);
        let other = grid(&[&[1, 2, 3]]);
        assert_eq!(g.accuracy(&other), 0.0);
    }

    #[test]
    fn crop_scale_tile() {
        let g = grid(&[&[0, 0, 0], &[0, 5, 0], &[0, 0, 0]]);
        let cropped = g.crop_to_content(None);
        assert_eq!(cropped.to_rows(), vec![vec![5]]);
        assert_eq!(g.scale(2).unwrap().to_rows()[0], vec![0, 0, 0, 0, 0, 0]);
        assert_eq!(g.tile(1, 2).unwrap().w, 6);
        assert!(g.subgrid(0, 0, 1, 1).is_some());
        assert!(g.subgrid(0, 0, 4, 1).is_none());
    }
}
