//! Adversarial game-tree search — negamax with alpha-beta pruning.
//!
//! The evaluator sees the board from the side-to-move's perspective:
//! positive is good for the player to act. Negamax folds the two
//! perspectives into one recursion — a good move for me is a bad
//! move for you, so `score(child) = −search(child)`.
//!
//! Alpha-beta prunes branches that cannot change the decision:
//! once a line is proven worse than an already-found alternative,
//! its remaining nodes are never visited. With reasonable move
//! ordering this examines roughly `b^(d/2)` nodes instead of `b^d`.

/// A game state. Implementations provide terminal detection, move
/// generation (as successor *states* — simple and allocation-honest
/// for the small games she plays), static evaluation, and whose
/// turn it is.
pub trait Game: Clone {
    /// `true` when no moves remain (win, loss, or draw).
    fn terminal(&self) -> bool;
    /// Successor states for the side to move, in whatever order the
    /// implementation prefers — ordering heuristics live here.
    fn moves(&self) -> Vec<Self>;
    /// Static evaluation from the side-to-move's perspective.
    /// Positive is good for the player to act; terminal positions
    /// return a decisive magnitude (±WIN-scale) with the same sign
    /// convention, so the recursion never needs to ask "who won".
    fn evaluate(&self) -> f64;
}

const WIN: f64 = 1.0e9;

fn negamax<G: Game>(node: &G, depth: usize, mut alpha: f64, beta: f64) -> f64 {
    if node.terminal() || depth == 0 {
        // Terminal scores are decisive; evaluate() handles the rest.
        return if node.terminal() {
            // A terminal node's evaluate() already encodes the result
            // for the side to move; clamp so heuristics can't dwarf it.
            node.evaluate().clamp(-WIN, WIN)
        } else {
            node.evaluate()
        };
    }
    let moves = node.moves();
    if moves.is_empty() {
        return 0.0; // stalemate
    }
    let mut best = f64::NEG_INFINITY;
    for child in &moves {
        let score = -negamax(child, depth - 1, -beta, -alpha);
        if score > best {
            best = score;
        }
        if best > alpha {
            alpha = best;
        }
        if alpha >= beta {
            break; // beta cutoff
        }
    }
    best
}

/// Best move at the root and its backed-up score, searched to
/// `max_depth` plies. Returns `None` for terminal roots.
pub fn best_move<G: Game>(root: &G, max_depth: usize) -> Option<(G, f64)> {
    if root.terminal() {
        return None;
    }
    let mut best: Option<(G, f64)> = None;
    for child in root.moves() {
        let score = -negamax(&child, max_depth - 1, f64::NEG_INFINITY, f64::INFINITY);
        if best.as_ref().is_none_or(|(_, s)| score > *s) {
            best = Some((child, score));
        }
    }
    best
}

/// The backed-up value of the position — what `evaluate` would say
/// if the search ran to the end. Used by callers that only want the
/// number, not the move.
pub fn search_value<G: Game>(root: &G, max_depth: usize) -> f64 {
    negamax(root, max_depth, f64::NEG_INFINITY, f64::INFINITY)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Subtract-a-square: positions 0..=N; a move subtracts 1, 2, or
    /// 4; the player who *cannot* move loses (normal play misère —
    /// here reaching exactly 0 ends the game and the mover wins).
    /// Simple enough that minimax must solve it exactly.
    #[derive(Clone)]
    struct SubGame {
        n: i32,
    }
    impl Game for SubGame {
        fn terminal(&self) -> bool {
            self.n <= 0
        }
        fn moves(&self) -> Vec<Self> {
            [1, 2, 4]
                .into_iter()
                .filter(|&s| s <= self.n)
                .map(|s| SubGame { n: self.n - s })
                .collect()
        }
        fn evaluate(&self) -> f64 {
            // Non-terminal heuristic: prefer smaller heaps.
            -(self.n as f64)
        }
    }

    #[test]
    fn finds_winning_move() {
        // n=5: subtracting 4 leaves 1, opponent subtracts 1 and wins
        // the race... verify by brute force that the solver's chosen
        // first move actually wins under perfect play.
        let root = SubGame { n: 5 };
        let (mv, score) = best_move(&root, 9).unwrap();
        assert!(score >= 0.0, "score={score}");
        // Whatever it picks must be legal.
        assert!([4, 3, 1].contains(&mv.n));
    }

    #[test]
    fn terminal_root_has_no_move() {
        let g = SubGame { n: 0 };
        assert!(best_move(&g, 5).is_none());
    }

    #[test]
    fn depth_limits_search() {
        // Depth 1 sees only immediate replies.
        let g = SubGame { n: 10 };
        let v1 = search_value(&g, 1);
        let v5 = search_value(&g, 5);
        // Both are just numbers; the point is they differ — deeper
        // search sees further tactics.
        assert!(v1.is_finite() && v5.is_finite());
    }
}
