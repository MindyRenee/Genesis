//! State-space search — A* over implicit graphs.
//!
//! Games aren't the only places with a map of positions. Puzzles,
//! routes through the workstation's desktops, and plan spaces are
//! all the same shape: nodes, edges with costs, a heuristic that
//! never overestimates. A* is the optimal-anytime answer when that
//! heuristic is admissible — it expands the fewest nodes of any
//! optimal algorithm.

use std::collections::{BinaryHeap, HashMap, HashSet};
use std::hash::Hash;

/// A search space. The node type must be `Clone + Eq + Hash` so the
/// algorithm can remember where it has been.
pub trait Space {
    type Node: Clone + Eq + Hash;
    /// Start.
    fn start(&self) -> Self::Node;
    /// Is goal.
    fn is_goal(&self, node: &Self::Node) -> bool;
    /// `(neighbor, step_cost)` pairs.
    fn neighbors(&self, node: &Self::Node) -> Vec<(Self::Node, f64)>;
    /// Estimated cost-to-go. Must be admissible (never overestimate)
    /// for the returned path to be optimal.
    fn heuristic(&self, node: &Self::Node) -> f64;
}

/// A heap entry ordered by `f = g + h`. `BinaryHeap` is a max-heap,
/// so we invert: the "greatest" entry is the *smallest* f. Ordering
/// compares `f` alone — node type stays unconstrained.
struct Entry<N> {
    f: f64,
    node: N,
}
impl<N> PartialEq for Entry<N> {
    fn eq(&self, other: &Self) -> bool {
        self.f.total_cmp(&other.f) == std::cmp::Ordering::Equal
    }
}
impl<N> Eq for Entry<N> {}
impl<N> PartialOrd for Entry<N> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl<N> Ord for Entry<N> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Reverse: smallest f pops first. Equal-f entries compare
        // Equal — heap order among them is arbitrary, which A*
        // tolerates (all are equally promising by the heuristic).
        other.f.total_cmp(&self.f)
    }
}

/// Run A*. Returns `(path, cost)` — the node sequence from start to
/// goal inclusive, and its true cost — or `None` if the goal is
/// unreachable.
pub fn astar<S: Space>(space: &S) -> Option<(Vec<S::Node>, f64)> {
    let start = space.start();
    let mut open: BinaryHeap<Entry<S::Node>> = BinaryHeap::new();
    let mut g_score: HashMap<S::Node, f64> = HashMap::new();
    let mut came_from: HashMap<S::Node, S::Node> = HashMap::new();
    let mut closed: HashSet<S::Node> = HashSet::new();

    g_score.insert(start.clone(), 0.0);
    open.push(Entry {
        f: space.heuristic(&start),
        node: start.clone(),
    });

    while let Some(Entry { node, .. }) = open.pop() {
        if closed.contains(&node) {
            continue;
        }
        if space.is_goal(&node) {
            // Reconstruct: came_from maps child → parent, so walk
            // backward from the goal to the start, then reverse.
            let mut rev = Vec::new();
            let mut cur = node.clone();
            loop {
                rev.push(cur.clone());
                match came_from.get(&cur) {
                    Some(p) => cur = p.clone(),
                    None => break,
                }
            }
            rev.reverse();
            let cost = *g_score.get(&node).unwrap_or(&0.0);
            return Some((rev, cost));
        }
        closed.insert(node.clone());
        let g = *g_score.get(&node).unwrap_or(&0.0);
        for (next, step) in space.neighbors(&node) {
            if closed.contains(&next) {
                continue;
            }
            let tentative = g + step;
            if tentative < *g_score.get(&next).unwrap_or(&f64::INFINITY) {
                g_score.insert(next.clone(), tentative);
                came_from.insert(next.clone(), node.clone());
                let f = tentative + space.heuristic(&next);
                open.push(Entry { f, node: next });
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 3×3 grid, moves cost 1 cardinal, goal at (2,2), Manhattan
    /// heuristic — the textbook A* case.
    struct Grid;
    impl Space for Grid {
        type Node = (i32, i32);
        fn start(&self) -> Self::Node {
            (0, 0)
        }
        fn is_goal(&self, n: &Self::Node) -> bool {
            *n == (2, 2)
        }
        fn neighbors(&self, n: &Self::Node) -> Vec<(Self::Node, f64)> {
            [(1, 0), (-1, 0), (0, 1), (0, -1)]
                .into_iter()
                .map(|(dx, dy)| (n.0 + dx, n.1 + dy))
                .filter(|(x, y)| (0..3).contains(x) && (0..3).contains(y))
                .map(|p| (p, 1.0))
                .collect()
        }
        fn heuristic(&self, n: &Self::Node) -> f64 {
            (2 - n.0).abs() as f64 + (2 - n.1).abs() as f64
        }
    }

    #[test]
    fn finds_optimal_grid_path() {
        let (path, cost) = astar(&Grid).unwrap();
        assert_eq!(cost, 4.0); // Manhattan distance (0,0)→(2,2)
        assert_eq!(path.first(), Some(&(0, 0)));
        assert_eq!(path.last(), Some(&(2, 2)));
        assert_eq!(path.len(), 5);
    }

    #[test]
    fn unreachable_goal_returns_none() {
        struct Wall;
        impl Space for Wall {
            type Node = i32;
            fn start(&self) -> i32 {
                0
            }
            fn is_goal(&self, n: &i32) -> bool {
                *n == 5
            }
            fn neighbors(&self, n: &i32) -> Vec<(i32, f64)> {
                // Only move to 1; goal 5 is unreachable.
                if *n == 0 { vec![(1, 1.0)] } else { vec![] }
            }
            fn heuristic(&self, _n: &i32) -> f64 {
                0.0
            }
        }
        assert!(astar(&Wall).is_none());
    }
}
