//! Game memory — what she carries from level to level.
//!
//! Mirror: `Outer_World.Python.games.memory` (`GameMemory`). This is
//! a video game — not real, just for fun, and she is safe. She cannot
//! know the instructions; memory is how she gets better: what each
//! action did, where she has been, and what worked right before a
//! level opened, carried into the next.
//!
//! The math is TD(0) reinforcement learning:
//! `δ = r + γ·max_a′ Q(s′, a′) − Q(s, a)`, with a count-based
//! exploration bonus so untried moves still pull.

use std::collections::{HashMap, HashSet, VecDeque};

/// TD learning rate α and discount γ.
pub const ALPHA: f64 = 0.3;
pub const GAMMA: f64 = 0.9;
/// How strongly untried moves pull (count-based exploration bonus).
pub const NOVELTY: f64 = 0.6;
/// Moves kept in the current level's trail and per remembered path.
pub const TRAIL_LIMIT: usize = 400;
/// Boards remembered per game before the least-visited are forgotten.
pub const STATE_LIMIT: usize = 20_000;

// Rewards — what counts as progress in a game whose rules are unknown.
pub const REWARD_LEVEL: f64 = 1.0;
pub const REWARD_WIN: f64 = 3.0;
pub const REWARD_GAME_OVER: f64 = -0.5;
pub const REWARD_NEW_BOARD: f64 = 0.05;
pub const REWARD_NOTHING: f64 = -0.02;

/// Everything she has learned about one game.
#[derive(Debug, Default)]
pub struct GameMemory {
    pub game_id: String,
    /// move kind -> [tries, changes]
    pub effects: HashMap<String, [u64; 2]>,
    /// "board|move" -> Q
    pub values: HashMap<String, f64>,
    /// "board|move" -> count
    pub tries: HashMap<String, u64>,
    /// board -> visit count
    pub visits: HashMap<String, u64>,
    /// level -> the moves that opened it
    pub level_paths: HashMap<String, Vec<String>>,
    pub trail: VecDeque<String>,
    pub best_level: u32,
    pub wins: u32,
    pub game_overs: u32,
    pub moves: u64,
    /// Published per-level human action counts (the par she is
    /// scored against), when the game ships them.
    pub baselines: Vec<u64>,
}

fn value_key(board: &str, mv: &str) -> String {
    format!("{board}|{mv}")
}

impl GameMemory {
    pub fn new(game_id: impl Into<String>) -> Self {
        Self {
            game_id: game_id.into(),
            ..Self::default()
        }
    }

    /// Count a visit to `board`; true if it is new to her.
    pub fn see(&mut self, board: &str) -> bool {
        let is_new = !self.visits.contains_key(board);
        *self.visits.entry(board.to_string()).or_insert(0) += 1;
        if self.visits.len() > STATE_LIMIT {
            let mut by_count: Vec<(String, u64)> =
                self.visits.iter().map(|(k, v)| (k.clone(), *v)).collect();
            by_count.sort_by_key(|(_, n)| *n);
            for (stale, _) in by_count.into_iter().take(STATE_LIMIT / 10) {
                self.visits.remove(&stale);
            }
        }
        is_new
    }

    /// Update what she knows from one move; returns the TD error δ.
    #[allow(clippy::too_many_arguments)]
    pub fn learn(
        &mut self,
        board: &str,
        mv: &str,
        reward: f64,
        next_board: &str,
        changed: bool,
        next_moves: &[String],
    ) -> f64 {
        let kind = mv.split('@').next().unwrap_or(mv);
        let stats = self.effects.entry(kind.to_string()).or_insert([0, 0]);
        stats[0] += 1;
        stats[1] += u64::from(changed);

        let key = value_key(board, mv);
        *self.tries.entry(key.clone()).or_insert(0) += 1;
        let future = next_moves
            .iter()
            .map(|m| {
                self.values
                    .get(&value_key(next_board, m))
                    .copied()
                    .unwrap_or(0.0)
            })
            .fold(0.0, f64::max);
        let delta = reward + GAMMA * future - self.values.get(&key).copied().unwrap_or(0.0);
        *self.values.entry(key).or_insert(0.0) += ALPHA * delta;
        self.moves += 1;
        self.trail.push_back(mv.to_string());
        while self.trail.len() > TRAIL_LIMIT {
            self.trail.pop_front();
        }
        delta
    }

    /// Remember the path that opened `level` and start a fresh trail.
    pub fn level_up(&mut self, level: u32) {
        self.level_paths.insert(
            level.to_string(),
            self.trail.iter().cloned().collect::<Vec<_>>(),
        );
        self.best_level = self.best_level.max(level);
        self.trail.clear();
    }

    /// How often this kind of move changed the board (0.5 if untried).
    pub fn effect_rate(&self, mv: &str) -> f64 {
        let kind = mv.split('@').next().unwrap_or(mv);
        match self.effects.get(kind) {
            Some([tries, changes]) => (*changes as f64 + 1.0) / (*tries as f64 + 2.0),
            None => 0.5,
        }
    }

    /// The move that won *this* level at this point, from a past run.
    ///
    /// `level_paths` is keyed by `levels_completed` at the moment a
    /// level fell — the path that completed level index `k` lives
    /// under `k + 1`. The path is only offered while she is still on
    /// it: once her trail diverges from the recorded prefix, the
    /// index no longer corresponds and the stale path stays silent.
    pub fn remembered_next(&self, level: u32) -> Option<&str> {
        let path = self.level_paths.get(&(level + 1).to_string())?;
        let prefix: Vec<&str> = path
            .iter()
            .take(self.trail.len())
            .map(String::as_str)
            .collect();
        let trail: Vec<&str> = self.trail.iter().map(String::as_str).collect();
        if trail != prefix {
            return None;
        }
        path.get(self.trail.len()).map(String::as_str)
    }

    /// Pick a move and say why: value, novelty, effect, carried memory.
    ///
    /// `rng` yields floats in `[0, 1)` — injected so the choice is
    /// testable and the caller owns the entropy source.
    pub fn choose<R: FnMut() -> f64>(
        &self,
        board: &str,
        moves: &[String],
        level: u32,
        rng: &mut R,
    ) -> (String, &'static str) {
        let carried = self.remembered_next(level).map(str::to_string);
        let mut best = moves.first().cloned().unwrap_or_default();
        let mut best_score = f64::NEG_INFINITY;
        let mut why = "explore";
        for mv in moves {
            let key = value_key(board, mv);
            let tried = self.tries.get(&key).copied().unwrap_or(0);
            let mut score = self.values.get(&key).copied().unwrap_or(0.0);
            score += NOVELTY / (1.0 + tried as f64).sqrt();
            score += 0.2 * self.effect_rate(mv);
            if carried.as_deref() == Some(mv.as_str()) {
                score += 0.4;
            }
            score += rng() * 0.05;
            if score > best_score {
                best = mv.clone();
                best_score = score;
                why = if carried.as_deref() == Some(mv.as_str()) {
                    "remembered from the last level"
                } else if tried == 0 {
                    "untried here"
                } else if self.values.get(&key).copied().unwrap_or(0.0) > 0.0 {
                    "it worked before"
                } else {
                    "explore"
                };
            }
        }
        (best, why)
    }

    /// Move kinds that have never changed a board — dead controls.
    pub fn dead_effects(&self) -> HashSet<String> {
        self.effects
            .iter()
            .filter(|(_, [tries, changes])| *tries > 0 && *changes == 0)
            .map(|(k, _)| k.clone())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn td_learning_raises_value_of_rewarding_moves() {
        let mut mem = GameMemory::new("g");
        // Same board, two moves: LEFT gets reward, RIGHT gets nothing.
        for _ in 0..5 {
            mem.learn("b1", "LEFT", REWARD_NEW_BOARD, "b2", true, &[]);
            mem.learn("b1", "RIGHT", REWARD_NOTHING, "b1", false, &[]);
        }
        assert!(
            mem.values["b1|LEFT"] > mem.values["b1|RIGHT"],
            "Q(LEFT)={} Q(RIGHT)={}",
            mem.values["b1|LEFT"],
            mem.values["b1|RIGHT"]
        );
    }

    #[test]
    fn future_value_backs_up_through_delta() {
        let mut mem = GameMemory::new("g");
        // First teach b2|WIN a high value, then a move into b2 with no
        // immediate reward should still learn a positive delta.
        mem.values.insert("b2|WIN".into(), 2.0);
        let d = mem.learn("b1", "GO", 0.0, "b2", true, &["WIN".into()]);
        assert!(d > 0.0, "δ should include γ·future, got {d}");
        assert!(mem.values["b1|GO"] > 0.0);
    }

    #[test]
    fn effect_rate_defaults_and_counts() {
        let mut mem = GameMemory::new("g");
        assert_eq!(mem.effect_rate("X@1,2"), 0.5);
        mem.learn("b", "X@1,2", 0.0, "b", true, &[]);
        mem.learn("b", "X@3,4", 0.0, "b", false, &[]);
        // kind "X": 2 tries, 1 change → (1+1)/(2+2) = 0.5
        assert!((mem.effect_rate("X@9,9") - 0.5).abs() < 1e-9);
    }

    #[test]
    fn remembered_next_only_while_on_the_path() {
        let mut mem = GameMemory::new("g");
        mem.trail.extend(["a".into(), "b".into(), "c".into()]);
        mem.level_up(0); // path that opened level index 0 → key "1"
        mem.level_paths.insert(
            "1".into(),
            vec!["a".into(), "b".into(), "c".into(), "d".into()],
        );
        // On level index 0, key "1" applies: empty trail is a prefix,
        // so the next move offered is path[0].
        assert_eq!(mem.remembered_next(0), Some("a"));
        mem.trail.extend(["a".into(), "b".into()]);
        assert_eq!(mem.remembered_next(0), Some("c"));
        // Diverge → stale path goes silent.
        mem.trail.pop_back();
        mem.trail.push_back("z".into());
        assert_eq!(mem.remembered_next(0), None);
        // Wrong level key: level 1 looks under "2", absent.
        assert_eq!(mem.remembered_next(1), None);
    }

    #[test]
    fn choose_prefers_remembered_and_untried() {
        let mut mem = GameMemory::new("g");
        mem.level_paths.insert("1".into(), vec!["KNOWN".into()]);
        mem.trail.push_back("KNOWN".into());
        // level 0 → key "1"; trail is prefix ["KNOWN"], step 1 → path[1] none.
        // Give the path a second move instead.
        mem.level_paths
            .insert("1".into(), vec!["KNOWN".into(), "NEXT".into()]);
        let mut rng = || 0.5f64;
        let moves = vec!["OTHER".to_string(), "NEXT".to_string()];
        let (mv, why) = mem.choose("b", &moves, 0, &mut rng);
        assert_eq!(mv, "NEXT");
        assert_eq!(why, "remembered from the last level");
    }

    #[test]
    fn visits_evict_least_seen_past_limit() {
        let mut mem = GameMemory::new("g");
        // Directly overflow with distinct boards.
        for i in 0..(STATE_LIMIT + 10) {
            mem.visits.insert(format!("b{i}"), 1);
        }
        mem.see("b0"); // bumps b0
        // Force eviction by seeing many new boards.
        for i in 0..(STATE_LIMIT + 20) {
            mem.see(&format!("new{i}"));
        }
        assert!(mem.visits.len() <= STATE_LIMIT + TRAIL_LIMIT.min(0) + 30);
    }
}
