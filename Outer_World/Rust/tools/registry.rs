//! Tool registry — capabilities as data, retrieval as scoring.
//!
//! A tool is a name, a description, and a domain. Registration
//! builds an inverted index over the description's terms; a query
//! is scored with Okapi BM25 — the same ranking function search
//! engines use, because "which tool fits this intent" *is* an
//! information-retrieval problem.

use std::collections::HashMap;

/// A capability the body can exercise.
#[derive(Debug, Clone)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub domain: String,
}

/// BM25 parameters — the standard Robertson/Walker defaults.
const K1: f64 = 1.2;
const B: f64 = 0.75;

#[derive(Default)]
struct Index {
    /// term → postings: (tool index, term frequency in that tool)
    postings: HashMap<String, Vec<(usize, f64)>>,
    /// document length in terms, per tool
    lengths: Vec<usize>,
    /// number of tools containing each term
    doc_freq: HashMap<String, usize>,
}

fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

/// Registry of capabilities with BM25 retrieval.
pub struct ToolRegistry {
    tools: Vec<ToolSpec>,
    by_name: HashMap<String, usize>,
    index: Index,
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolRegistry {
    /// New.
    pub fn new() -> Self {
        Self {
            tools: Vec::new(),
            by_name: HashMap::new(),
            index: Index::default(),
        }
    }

    /// Register a capability. Re-registering a name replaces the
    /// spec (the index is rebuilt lazily-free: we simply rebuild —
    /// registries are small and writes are rare).
    pub fn register(&mut self, spec: ToolSpec) {
        if let Some(&i) = self.by_name.get(&spec.name) {
            self.tools[i] = spec;
        } else {
            self.by_name.insert(spec.name.clone(), self.tools.len());
            self.tools.push(spec);
        }
        self.rebuild_index();
    }

    /// Get.
    pub fn get(&self, name: &str) -> Option<&ToolSpec> {
        self.by_name.get(name).map(|&i| &self.tools[i])
    }

    /// Len.
    pub fn len(&self) -> usize {
        self.tools.len()
    }

    /// Is empty.
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// All tools in a domain, registration order.
    pub fn in_domain(&self, domain: &str) -> Vec<&ToolSpec> {
        self.tools.iter().filter(|t| t.domain == domain).collect()
    }

    /// BM25 score of `query` against tool `i`.
    fn score(&self, query_terms: &[String], i: usize) -> f64 {
        let n = self.tools.len() as f64;
        let avg_dl = if self.index.lengths.is_empty() {
            1.0
        } else {
            self.index.lengths.iter().sum::<usize>() as f64 / self.index.lengths.len() as f64
        };
        let dl = self.index.lengths.get(i).copied().unwrap_or(0) as f64;
        let mut score = 0.0;
        for q in query_terms {
            let Some(postings) = self.index.postings.get(q) else {
                continue;
            };
            let df = self.index.doc_freq.get(q).copied().unwrap_or(0) as f64;
            // Robertson idf with the +1 floor so rare terms help but
            // never dominate negatively.
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
            let tf = postings
                .iter()
                .find(|(ti, _)| *ti == i)
                .map(|(_, f)| *f)
                .unwrap_or(0.0);
            if tf == 0.0 {
                continue;
            }
            let denom = tf + K1 * (1.0 - B + B * dl / avg_dl.max(1e-9));
            score += idf * (tf * (K1 + 1.0)) / denom;
        }
        score
    }

    /// Rank tools by BM25 relevance to `query`, best first.
    /// Returns `(name, score)` pairs; scores ≤ 0 mean no term overlap.
    pub fn search(&self, query: &str, limit: usize) -> Vec<(String, f64)> {
        let terms = tokenize(query);
        if terms.is_empty() || self.tools.is_empty() {
            return Vec::new();
        }
        let mut scored: Vec<(String, f64)> = self
            .tools
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), self.score(&terms, i)))
            .filter(|(_, s)| *s > 0.0)
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(limit);
        scored
    }

    /// The single best tool for `query`, if any term matched.
    pub fn dispatch(&self, query: &str) -> Option<String> {
        self.search(query, 1).into_iter().next().map(|(n, _)| n)
    }

    fn rebuild_index(&mut self) {
        self.index = Index::default();
        for (i, tool) in self.tools.iter().enumerate() {
            let doc: String = format!("{} {} {}", tool.name, tool.description, tool.domain);
            let terms = tokenize(&doc);
            self.index.lengths.push(terms.len());
            let mut tf: HashMap<String, f64> = HashMap::new();
            for t in terms {
                *tf.entry(t).or_insert(0.0) += 1.0;
            }
            for (term, count) in tf {
                self.index
                    .postings
                    .entry(term.clone())
                    .or_default()
                    .push((i, count));
                *self.index.doc_freq.entry(term).or_insert(0) += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reg() -> ToolRegistry {
        let mut r = ToolRegistry::new();
        r.register(ToolSpec {
            name: "desktop_pointer".into(),
            description: "move click and drag the mouse pointer on the desktop".into(),
            domain: "workstation".into(),
        });
        r.register(ToolSpec {
            name: "web_search".into(),
            description: "search the open web for current information".into(),
            domain: "workstation".into(),
        });
        r.register(ToolSpec {
            name: "paint_stroke".into(),
            description: "apply a colored brush stroke to the canvas".into(),
            domain: "art".into(),
        });
        r
    }

    #[test]
    fn bm25_ranks_relevant_first() {
        let r = reg();
        let hits = r.search("move mouse pointer click drag", 3);
        assert_eq!(hits[0].0, "desktop_pointer");
        // Art tool shares almost no terms — should score far lower or absent.
        assert!(hits.iter().all(|(n, _)| n != "paint_stroke"));
    }

    #[test]
    fn dispatch_picks_best() {
        let r = reg();
        assert_eq!(r.dispatch("search the web").as_deref(), Some("web_search"));
        assert_eq!(
            r.dispatch("brush canvas stroke").as_deref(),
            Some("paint_stroke")
        );
    }

    #[test]
    fn reregister_replaces() {
        let mut r = reg();
        r.register(ToolSpec {
            name: "web_search".into(),
            description: "completely different capability now".into(),
            domain: "research".into(),
        });
        assert_eq!(r.len(), 3);
        assert_eq!(r.get("web_search").unwrap().domain, "research");
    }

    #[test]
    fn empty_query_and_registry() {
        let r = reg();
        assert!(r.search("", 5).is_empty());
        let empty = ToolRegistry::new();
        assert!(empty.dispatch("anything").is_none());
    }
}
