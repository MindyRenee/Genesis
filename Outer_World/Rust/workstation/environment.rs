//! The successor map — what follows what in the outer world.
//!
//! Mirror: `Outer_World.Python.workstation.environment`
//! (`_SuccessorMap`). She watches the stream of states her world
//! passes through and counts transitions; from those counts the
//! map predicts: `P` is the row-normalized transition probability
//! matrix, and `M = (I − γP)⁻¹` is the expected discounted future
//! occupancy — where she is likely to be, and for how long, given
//! where she is now.
//!
//! States are opaque keys (strings); the Python side encodes richer
//! state objects through a codec — here the caller serializes.

use std::collections::HashMap;

/// γ for the successor map — how far ahead the prediction reaches.
pub const SR_GAMMA: f64 = 0.9;

/// (version, γ, state ids, M) — the cached successor map.
type Cache = (u64, f64, Vec<String>, Vec<Vec<f64>>);

/// Counted state transitions and the last-seen state.
#[derive(Debug, Default)]
pub struct SuccessorMap {
    /// src -> dst -> count
    counts: HashMap<String, HashMap<String, u64>>,
    prev: Option<String>,
    version: u64,
    cache: Option<Cache>,
}

impl SuccessorMap {
    /// New.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a visit to `state` — and the transition into it.
    /// Self-transitions count; every observed state gets a row.
    pub fn observe(&mut self, state: &str) {
        if let Some(prev) = self.prev.clone() {
            *self
                .counts
                .entry(prev)
                .or_default()
                .entry(state.to_string())
                .or_insert(0) += 1;
        } else {
            self.counts.entry(state.to_string()).or_default();
        }
        self.prev = Some(state.to_string());
        self.version += 1;
        self.cache = None;
    }

    /// Forget everything known about `state` — counts in and out.
    pub fn evict(&mut self, state: &str) {
        self.counts.remove(state);
        for dsts in self.counts.values_mut() {
            dsts.remove(state);
        }
        if self.prev.as_deref() == Some(state) {
            self.prev = None;
        }
        self.version += 1;
        self.cache = None;
    }

    /// P — row-normalized transition probabilities over states,
    /// with the sorted state list.
    pub fn transition_matrix(&self) -> (Vec<String>, Vec<Vec<f64>>) {
        // Every observed state has a row; destinations were observed
        // themselves, so keys cover the whole matrix.
        let mut ids: Vec<String> = self.counts.keys().cloned().collect();
        ids.sort();
        let index: HashMap<&str, usize> = ids
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        let n = ids.len();
        let mut p = vec![vec![0.0f64; n]; n];
        for (src, dsts) in &self.counts {
            let total: u64 = dsts.values().sum();
            if total == 0 {
                continue;
            }
            if let Some(&si) = index.get(src.as_str()) {
                for (dst, count) in dsts {
                    if let Some(&di) = index.get(dst.as_str()) {
                        p[si][di] += *count as f64 / total as f64;
                    }
                }
            }
        }
        (ids, p)
    }

    /// M = (I − γP)⁻¹ — expected discounted future occupancy.
    /// Cached against the observation version and γ.
    pub fn successor_map(&mut self, gamma: f64) -> (Vec<String>, Vec<Vec<f64>>) {
        if let Some((v, g, ids, m)) = &self.cache
            && *v == self.version
            && (*g - gamma).abs() < 1e-12
        {
            return (ids.clone(), m.clone());
        }
        let (ids, p) = self.transition_matrix();
        let n = ids.len();
        if n == 0 {
            return (ids, Vec::new());
        }
        // A = I − γP, then invert by Gauss-Jordan with partial pivoting.
        let mut a = vec![vec![0.0f64; n]; n];
        for i in 0..n {
            for j in 0..n {
                a[i][j] = if i == j { 1.0 } else { 0.0 } - gamma * p[i][j];
            }
        }
        let m = invert(&a).unwrap_or_else(|| vec![vec![0.0; n]; n]);
        self.cache = Some((self.version, gamma, ids.clone(), m.clone()));
        (ids, m)
    }

    /// The predictive row for `state`: `{state′: expected discounted
    /// occupancy}` — empty for a state the map has never seen.
    pub fn expect(&mut self, state: &str, gamma: f64) -> HashMap<String, f64> {
        let (ids, m) = self.successor_map(gamma);
        let Some(i) = ids.iter().position(|s| s == state) else {
            return HashMap::new();
        };
        ids.iter()
            .enumerate()
            .filter_map(|(j, s)| {
                let v = m[i][j];
                (v > 0.0).then(|| (s.clone(), v))
            })
            .collect()
    }

    /// The last visited state — where the trajectory is now.
    pub fn current(&self) -> Option<&str> {
        self.prev.as_deref()
    }

    /// Len.
    pub fn len(&self) -> usize {
        self.counts.len()
    }

    /// Is empty.
    pub fn is_empty(&self) -> bool {
        self.counts.is_empty()
    }
}

/// Gauss-Jordan inversion with partial pivoting. Returns `None` for
/// a singular matrix — the map then predicts nothing rather than
/// fabricating values.
fn invert(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    let mut m = vec![vec![0.0f64; 2 * n]; n];
    for i in 0..n {
        for j in 0..n {
            m[i][j] = a[i][j];
        }
        m[i][n + i] = 1.0;
    }
    for col in 0..n {
        // Partial pivot.
        let mut piv = col;
        for r in (col + 1)..n {
            if m[r][col].abs() > m[piv][col].abs() {
                piv = r;
            }
        }
        if m[piv][col].abs() < 1e-12 {
            return None;
        }
        m.swap(col, piv);
        let d = m[col][col];
        for v in m[col].iter_mut().take(2 * n) {
            *v /= d;
        }
        for r in 0..n {
            if r != col {
                let f = m[r][col];
                if f != 0.0 {
                    for j in 0..2 * n {
                        m[r][j] -= f * m[col][j];
                    }
                }
            }
        }
    }
    let mut inv = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            inv[i][j] = m[i][n + j];
        }
    }
    Some(inv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_chain_predicts_next_state() {
        let mut map = SuccessorMap::new();
        // A → B → C → C ...
        for _ in 0..5 {
            map.observe("A");
            map.observe("B");
            map.observe("C");
            map.observe("C");
        }
        let exp = map.expect("A", SR_GAMMA);
        assert!(exp.contains_key("B"), "A should expect B: {exp:?}");
        assert!(exp["B"] > 0.0);
    }

    #[test]
    fn unseen_state_predicts_nothing() {
        let mut map = SuccessorMap::new();
        map.observe("X");
        map.observe("Y");
        assert!(map.expect("NEVER", SR_GAMMA).is_empty());
    }

    #[test]
    fn self_loops_count_like_python() {
        // Python counts every prev→state transition, self-loops too.
        let mut map = SuccessorMap::new();
        map.observe("A");
        map.observe("A");
        map.observe("B");
        map.observe("B");
        let (ids, p) = map.transition_matrix();
        let ai = ids.iter().position(|s| s == "A").unwrap();
        let bi = ids.iter().position(|s| s == "B").unwrap();
        // A→A once, A→B once; B→B once (B's only outgoing edge).
        assert!((p[ai][ai] - 0.5).abs() < 1e-9);
        assert!((p[ai][bi] - 0.5).abs() < 1e-9);
        assert!((p[bi][bi] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn invert_recovers_identity() {
        let a = vec![vec![2.0, 0.0], vec![0.0, 4.0]];
        let inv = invert(&a).unwrap();
        assert!((inv[0][0] - 0.5).abs() < 1e-9);
        assert!((inv[1][1] - 0.25).abs() < 1e-9);
    }

    #[test]
    fn singular_matrix_returns_none() {
        let a = vec![vec![1.0, 2.0], vec![2.0, 4.0]];
        assert!(invert(&a).is_none());
    }

    #[test]
    fn successor_map_rows_sum_like_occupancy() {
        // For a single recurrent state, M[i][i] = 1/(1−γ).
        let mut map = SuccessorMap::new();
        for _ in 0..3 {
            map.observe("LOOP");
            map.observe("LOOP");
        }
        let (ids, m) = map.successor_map(0.9);
        let i = ids.iter().position(|s| s == "LOOP").unwrap();
        // Self-loop only: P=1, M = 1/(1−0.9) = 10.
        assert!((m[i][i] - 10.0).abs() < 1e-6, "got {}", m[i][i]);
    }

    #[test]
    fn evict_forgets_a_state() {
        let mut map = SuccessorMap::new();
        map.observe("A");
        map.observe("B");
        map.evict("A");
        assert!(map.expect("A", SR_GAMMA).is_empty());
    }
}
