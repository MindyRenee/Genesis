//! The arcade — which game she walks up to, and what a move is worth.
//!
//! Mirror: `Outer_World.Python.games.arcade` (`Arcade`) and
//! `games.official` (`GameOffer`, `Board`). This is a video game —
//! not real, just for fun, and she is safe. She cannot know the
//! instructions; the arcade is where she explores, remembers, and
//! tries to win, carrying what worked from level to level.
//!
//! The mathematics here: which offer is most tractable (lowest
//! published human par for the *next* level), which cells are
//! worth pointing at, and the reward a move earns — including the
//! scorecard's own `(baseline/actions)²` capped at 1.15, so her
//! dopamine matches what she is actually scored on.

use crate::outer_world::games::memory::{
    GameMemory, REWARD_GAME_OVER, REWARD_LEVEL, REWARD_NEW_BOARD, REWARD_NOTHING, REWARD_WIN,
};
use crate::outer_world::games::sight::{Grid, see_change, see_objects, signature};

/// The pointing action — the game's mouse click at (x, y), x the
/// column and y the row, both 0–63. The official docs say an agent
/// must discover which grid positions are meaningful by interacting.
pub const POINTING_ACTION: &str = "ACTION6";
/// A shape covering more than this fraction of the board is treated
/// as the backdrop — Genesis's own heuristic, not a game rule.
pub const BACKDROP_COVER: f64 = 0.5;

/// One game the arcade can offer: its id and its public title.
#[derive(Debug, Clone)]
pub struct GameOffer {
    pub game_id: String,
    pub title: String,
    /// Published per-level human action count — the par the
    /// official scorecard scores against. Empty when unknown.
    pub baselines: Vec<u64>,
}

/// What a game shows after a move.
#[derive(Debug, Clone)]
pub struct Board {
    pub game_id: String,
    pub grid: Grid,
    pub state: String,
    pub levels_completed: u32,
    pub win_levels: u32,
    pub actions: Vec<String>,
}

impl Board {
    /// True when the whole game is won.
    pub fn won(&self) -> bool {
        self.state == "WIN"
    }

    /// True when the game ended badly; RESET recovers.
    pub fn over(&self) -> bool {
        self.state == "GAME_OVER"
    }
}

/// `Arcade.moves` — the moves this board allows: plain actions, pointing,
/// and RESET. The official docs say RESET is always available and is not
/// part of the game's action space. A game in GAME_OVER can only resume
/// through RESET, so RESET is the only move offered then. Otherwise the
/// list holds every numbered action, each parsed object's centre as a
/// click target (ACTION6@x,y with x column, y row), and RESET.
pub fn moves(board: &Board) -> Vec<String> {
    if board.over() {
        return vec!["RESET".to_string()];
    }
    let mut options: Vec<String> = board
        .actions
        .iter()
        .filter(|a| a.as_str() != "RESET" && a.as_str() != POINTING_ACTION)
        .cloned()
        .collect();
    if board.actions.iter().any(|a| a == POINTING_ACTION) {
        let area = board.grid.len() * board.grid.first().map_or(0, Vec::len);
        let mut seen: Vec<(usize, usize)> = Vec::new();
        for shape in see_objects(&board.grid, usize::MAX) {
            if area > 0 && (shape.size as f64) > area as f64 * BACKDROP_COVER {
                continue;
            }
            let center = shape.center();
            if seen.contains(&center) {
                continue;
            }
            seen.push(center);
            options.push(format!("{POINTING_ACTION}@{},{}", center.1, center.0));
        }
    }
    options.push("RESET".to_string());
    options
}

/// The par for a memory's *next* level: the published human baseline
/// at `best_level`, or `baselines` fallback, else infinity.
pub fn par_for(offer: &GameOffer, memory: &GameMemory) -> f64 {
    let baselines = if offer.baselines.is_empty() {
        &memory.baselines
    } else {
        &offer.baselines
    };
    if baselines.is_empty() {
        return f64::INFINITY;
    }
    let idx = (memory.best_level as usize).min(baselines.len() - 1);
    baselines[idx] as f64
}

/// `Arcade.pick` — her choice: unwon games first, then the game
/// whose next level carries the lowest published human baseline
/// (the cheapest progress available), then the least played.
/// Games with no published par sort last among the unwon but are
/// not forgotten.
///
/// `open_game` is the id of the session currently open (kept while
/// unwon); `rng` supplies the final tiebreak jitter.
pub fn pick<R: FnMut() -> f64>(
    offers: &[GameOffer],
    memories: &dyn Fn(&str) -> GameMemory,
    open_game: Option<&str>,
    rng: &mut R,
) -> Option<String> {
    if let Some(open) = open_game {
        let mem = memories(open);
        if mem.wins == 0 {
            return Some(open.to_string());
        }
    }
    if offers.is_empty() {
        return None;
    }
    let unwon: Vec<&GameOffer> = offers
        .iter()
        .filter(|o| memories(&o.game_id).wins == 0)
        .collect();
    let pool: Vec<&GameOffer> = if unwon.is_empty() {
        offers.iter().collect()
    } else {
        unwon
    };

    let mut best: Option<&GameOffer> = None;
    let mut best_key = (f64::INFINITY, u64::MAX, f64::INFINITY);
    for offer in pool {
        let mem = memories(&offer.game_id);
        let key = (par_for(offer, &mem), mem.moves, rng());
        if best.is_none() || key < best_key {
            best = Some(offer);
            best_key = key;
        }
    }
    best.map(|o| o.game_id.clone())
}

/// The reward a move earns — level-ups add the par-scaled bonus,
/// wins and game-overs their own terms.
#[allow(clippy::too_many_arguments)]
pub fn move_reward(
    before: &Board,
    after: &Board,
    memory: &GameMemory,
    change_count: usize,
    new_board: bool,
    trail_len_after: usize,
) -> f64 {
    let mut reward = if new_board && change_count > 0 {
        REWARD_NEW_BOARD
    } else {
        REWARD_NOTHING
    };
    let levelled = after.levels_completed > before.levels_completed;
    if levelled {
        reward += REWARD_LEVEL;
        let par = if after.levels_completed > 0
            && (after.levels_completed as usize) <= memory.baselines.len()
        {
            memory.baselines[(after.levels_completed - 1) as usize] as f64
        } else {
            0.0
        };
        if par > 0.0 {
            // The scorecard's own formula — (baseline/actions)² capped
            // at 1.15 — fast wins, not just wins.
            let actions = trail_len_after as f64 + 1.0;
            reward += ((par / actions).powi(2)).min(1.15);
        }
    }
    if after.won() {
        reward += REWARD_WIN;
    }
    if after.over() {
        reward += REWARD_GAME_OVER;
    }
    reward
}

/// What `Arcade.move` reports back after a step.
#[derive(Debug)]
pub struct MoveReport {
    pub move_: String,
    pub why: String,
    pub change_summary: String,
    pub change_count: usize,
    pub state: String,
    pub levels_completed: u32,
    /// The TD error δ — her reward-prediction error.
    pub rpe: f64,
}

/// One full move cycle against an open session: diff the boards,
/// update memory, compute reward, learn. The caller owns the
/// session; this is the pure mathematics of the act.
#[allow(clippy::too_many_arguments)]
pub fn resolve_move(
    memory: &mut GameMemory,
    mv: &str,
    why: &str,
    before: &Board,
    after: &Board,
    next_moves: &[String],
) -> MoveReport {
    let change = see_change(Some(&before.grid), &after.grid);
    let new = memory.see(&signature(&after.grid));
    // Trail length *after* appending this move — the scorecard counts
    // actions including the one just made.
    let reward = move_reward(
        before,
        after,
        memory,
        change.len(),
        new,
        memory.trail.len() + 1,
    );
    let rpe = memory.learn(
        &signature(&before.grid),
        mv,
        reward,
        &signature(&after.grid),
        !change.is_empty(),
        next_moves,
    );
    let summary = if change.is_empty() {
        "no cells changed".to_string()
    } else {
        format!("{} cells changed", change.len())
    };
    MoveReport {
        move_: mv.to_string(),
        why: why.to_string(),
        change_summary: summary,
        change_count: change.len(),
        state: after.state.clone(),
        levels_completed: after.levels_completed,
        rpe,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn board(level: u32, state: &str) -> Board {
        Board {
            game_id: "g".into(),
            grid: vec![vec![0u8; 4]; 4],
            state: state.into(),
            levels_completed: level,
            win_levels: 5,
            actions: vec!["ACTION1".into(), "ACTION2".into(), "ACTION6".into()],
        }
    }

    #[test]
    fn moves_include_reset_and_point_at_objects() {
        let mut b = board(0, "NOT_FINISHED");
        // Put a small object in the grid so ACTION6 has a target.
        b.grid[1][1] = 6;
        b.grid[1][2] = 6;
        let ms = moves(&b);
        assert!(ms.contains(&"ACTION1".to_string()));
        assert!(ms.contains(&"ACTION2".to_string()));
        assert!(ms.contains(&"RESET".to_string()));
        assert!(ms.iter().any(|m| m == "ACTION6@1,1"));
    }

    #[test]
    fn moves_offer_only_reset_after_game_over() {
        let b = board(0, "GAME_OVER");
        assert_eq!(moves(&b), vec!["RESET".to_string()]);
    }

    #[test]
    fn pick_prefers_lowest_par_unwon_game() {
        let offers = vec![
            GameOffer {
                game_id: "hard".into(),
                title: String::new(),
                baselines: vec![50, 60],
            },
            GameOffer {
                game_id: "easy".into(),
                title: String::new(),
                baselines: vec![5, 8],
            },
        ];
        let memories = |id: &str| GameMemory::new(id);
        let mut rng = || 0.5f64;
        assert_eq!(
            pick(&offers, &memories, None, &mut rng).as_deref(),
            Some("easy")
        );
    }

    #[test]
    fn reward_includes_par_scaled_bonus_on_level_up() {
        let mut mem = GameMemory::new("g");
        mem.baselines = vec![10, 20];
        let before = board(0, "NOT_FINISHED");
        let after = board(1, "NOT_FINISHED");
        // par=10, trail_len_after=4 → actions=5 → (10/5)²=4 → capped 1.15
        let r = move_reward(&before, &after, &mem, 3, true, 4);
        assert!((r - (REWARD_NEW_BOARD + REWARD_LEVEL + 1.15)).abs() < 1e-9);
    }

    #[test]
    fn resolve_move_returns_rpe_and_counts_change() {
        let mut mem = GameMemory::new("g");
        let mut before = board(0, "NOT_FINISHED");
        let mut after = board(0, "NOT_FINISHED");
        after.grid[0][0] = 9;
        before.grid[0][0] = 1;
        let report = resolve_move(
            &mut mem,
            "ACTION1",
            "test",
            &before,
            &after,
            &["ACTION1".to_string()],
        );
        assert_eq!(report.change_count, 1);
        assert!(report.rpe.is_finite());
        assert_eq!(mem.moves, 1);
    }
}
