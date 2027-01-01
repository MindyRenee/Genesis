//! Spaced repetition for code understanding.
//!
//! Mirror: `Outer_World.Python.tools.code_learner`
//! (`CodeSpacedRepetition`). Important code concepts need periodic
//! re-analysis to maintain strong representations in the concept
//! network; without it the associations weaken over time.
//!
//! The scheduling is a modified SM-2 (Wozniak & Gorzelanczyk, 1994)
//! adapted for code, on the Ebbinghaus forgetting curve
//! `R = exp(−t / S)` — retention decays with time since review,
//! stability grows with each review and with importance.

use std::collections::HashMap;

/// Base interval in seconds for the first review — 1 hour.
const BASE_INTERVAL: f64 = 3600.0;
/// Interval multiplier for subsequent reviews.
const INTERVAL_MULTIPLIER: f64 = 2.5;
/// Minimum interval — kept for parity with the Python constants;
/// scheduling itself floors at 0 (due now), matching the mirror.
#[allow(dead_code)]
const MIN_INTERVAL: f64 = 300.0;

/// Per-file review schedule.
#[derive(Debug, Default)]
pub struct SpacedRepetition {
    /// file -> timestamp of last analysis
    last_analyzed: HashMap<String, f64>,
    /// file -> number of times analyzed
    review_counts: HashMap<String, u64>,
    /// file -> importance score (0–1)
    importance: HashMap<String, f64>,
}

impl SpacedRepetition {
    /// New.
    pub fn new() -> Self {
        Self::default()
    }

    /// Seconds until the next recommended re-analysis; 0.0 when due.
    pub fn schedule_reanalysis(&self, file: &str, importance: f64, now: f64) -> f64 {
        let importance = importance.clamp(0.0, 1.0);
        let review_count = self.review_counts.get(file).copied().unwrap_or(0);
        let interval = if review_count == 0 {
            // First review: base interval scaled by importance.
            BASE_INTERVAL * (0.5 + importance)
        } else {
            // Each subsequent review multiplies the interval — more
            // important files are reviewed more thoroughly each time.
            let mut prev = BASE_INTERVAL * (0.5 + importance);
            for _ in 0..review_count {
                prev *= INTERVAL_MULTIPLIER;
            }
            prev
        };
        let time_since = now - self.last_analyzed.get(file).copied().unwrap_or(0.0);
        (interval - time_since).max(0.0)
    }

    /// Record that `file` has been analyzed at `now`.
    pub fn record_analysis(&mut self, file: &str, importance: f64, now: f64) {
        self.last_analyzed.insert(file.to_string(), now);
        *self.review_counts.entry(file.to_string()).or_insert(0) += 1;
        self.importance
            .insert(file.to_string(), importance.clamp(0.0, 1.0));
    }

    /// Files due for re-analysis at `now`, most overdue first.
    /// `files` are the candidates; importance falls back to 0.5.
    pub fn due_files(&self, files: &[String], now: f64) -> Vec<String> {
        let mut due: Vec<(f64, String)> = files
            .iter()
            .filter_map(|f| {
                let imp = self.importance.get(f).copied().unwrap_or(0.5);
                (self.schedule_reanalysis(f, imp, now) <= 0.0).then(|| {
                    let last = self.last_analyzed.get(f).copied().unwrap_or(0.0);
                    let overdue = if last > 0.0 {
                        now - last
                    } else {
                        f64::INFINITY
                    };
                    (overdue, f.clone())
                })
            })
            .collect();
        due.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        due.into_iter().map(|(_, f)| f).collect()
    }

    /// Estimated current retention (0–1) — `R = exp(−t / S)` where
    /// stability `S` grows with review count and importance.
    /// Never analyzed → 0.0.
    pub fn retention(&self, file: &str, now: f64) -> f64 {
        let Some(&last) = self.last_analyzed.get(file) else {
            return 0.0;
        };
        let review_count = self.review_counts.get(file).copied().unwrap_or(0) as f64;
        let importance = self.importance.get(file).copied().unwrap_or(0.5);
        let stability = BASE_INTERVAL * (0.5 + importance) * (1.0 + review_count);
        (-(now - last) / stability).exp()
    }

    /// Confidence boost for re-analyzing a concept — diminishing
    /// returns per review, scaled by importance, capped at 0.1.
    pub fn strengthen_concept(&self, file: &str) -> f64 {
        let review_count = self.review_counts.get(file).copied().unwrap_or(0) as f64;
        let importance = self.importance.get(file).copied().unwrap_or(0.5);
        let boost = 0.02 * importance / (1.0 + review_count * 0.3);
        boost.min(0.1)
    }

    /// Review count.
    pub fn review_count(&self, file: &str) -> u64 {
        self.review_counts.get(file).copied().unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_review_interval_scales_with_importance() {
        let sr = SpacedRepetition::new();
        // importance 1.0 → 3600 * 1.5 = 5400s; importance 0.0 → 1800s
        assert!((sr.schedule_reanalysis("f", 1.0, 0.0) - 5400.0).abs() < 1e-9);
        assert!((sr.schedule_reanalysis("f", 0.0, 0.0) - 1800.0).abs() < 1e-9);
    }

    #[test]
    fn intervals_grow_by_multiplier_each_review() {
        let mut sr = SpacedRepetition::new();
        let t0 = 1_000_000.0;
        sr.record_analysis("f", 0.5, t0);
        // review_count is already 1 → base*(0.5+0.5)*2.5 = 9000.
        let first = sr.schedule_reanalysis("f", 0.5, t0);
        assert!((first - 9000.0).abs() < 1e-9);
        // After the interval passes and it's reviewed again, the next
        // interval is ×2.5 again.
        let t1 = t0 + first;
        sr.record_analysis("f", 0.5, t1);
        let second = sr.schedule_reanalysis("f", 0.5, t1);
        assert!((second - 9000.0 * 2.5).abs() < 1e-9);
    }

    #[test]
    fn retention_decays_exponentially() {
        let mut sr = SpacedRepetition::new();
        let t0 = 1_000_000.0;
        sr.record_analysis("f", 1.0, t0);
        // Stability = 3600*1.5*(1+1) = 10800.
        let r_half = sr.retention("f", t0 + 10800.0 * std::f64::consts::LN_2);
        assert!((r_half - 0.5).abs() < 0.01);
        assert_eq!(sr.retention("never", t0), 0.0);
    }

    #[test]
    fn due_files_sorted_most_overdue_first() {
        let mut sr = SpacedRepetition::new();
        let t0 = 1_000_000.0;
        sr.record_analysis("old", 0.5, t0);
        sr.record_analysis("new", 0.5, t0 + 3000.0);
        // review_count=1 → interval 9000s each; both due at t0+12000,
        // "old" more overdue than "new". A never-analyzed file is due
        // immediately (last=0 → infinitely overdue, sorts first).
        let due = sr.due_files(&["old".into(), "new".into(), "fresh".into()], t0 + 12000.0);
        assert_eq!(
            due,
            vec!["fresh".to_string(), "old".to_string(), "new".to_string()]
        );
    }

    #[test]
    fn strengthen_concept_has_diminishing_returns() {
        let mut sr = SpacedRepetition::new();
        // Same importance throughout so only the review count moves.
        sr.record_analysis("f", 1.0, 0.0);
        let b1 = sr.strengthen_concept("f");
        sr.record_analysis("f", 1.0, 1.0);
        let b2 = sr.strengthen_concept("f");
        sr.record_analysis("f", 1.0, 2.0);
        let b3 = sr.strengthen_concept("f");
        assert!(b1 > b2 && b2 > b3);
        assert!(b3 <= 0.1);
    }
}
