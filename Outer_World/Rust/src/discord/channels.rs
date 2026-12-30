//! Channel topology — guilds as trees, routes as paths.
//!
//! A Discord guild is a hierarchy: categories own channels, channels
//! may thread. The feed cares about two things — who a channel
//! answers to (its ancestors) and how deep in the tree a message
//! landed. Both are pure graph questions over parent pointers.

use std::collections::HashMap;

/// A node in the channel tree. `parent` is `None` for categories
/// (the roots); text, voice, and thread channels point upward.
#[derive(Debug, Clone)]
pub struct Channel {
    pub id: u64,
    pub name: String,
    pub parent: Option<u64>,
}

/// A guild's channel forest plus the index that makes ancestor
/// queries O(depth) instead of O(n).
pub struct Guild {
    channels: HashMap<u64, Channel>,
}

impl Guild {
    /// New.
    pub fn new() -> Self {
        Self {
            channels: HashMap::new(),
        }
    }

    /// Add.
    pub fn add(&mut self, channel: Channel) {
        self.channels.insert(channel.id, channel);
    }

    /// Get.
    pub fn get(&self, id: u64) -> Option<&Channel> {
        self.channels.get(&id)
    }

    /// Direct children of `parent_id`.
    pub fn children(&self, parent_id: u64) -> Vec<&Channel> {
        self.channels
            .values()
            .filter(|c| c.parent == Some(parent_id))
            .collect()
    }

    /// Ancestor chain from `id` upward, nearest-first, excluding the
    /// node itself. Empty if `id` is a root or unknown.
    pub fn ancestors(&self, id: u64) -> Vec<&Channel> {
        let mut out = Vec::new();
        let mut cur = self.channels.get(&id).and_then(|c| c.parent);
        while let Some(pid) = cur {
            match self.channels.get(&pid) {
                Some(c) => {
                    out.push(c);
                    cur = c.parent;
                }
                None => break,
            }
        }
        out
    }

    /// Depth below the root: a category is 0, its channel is 1, a
    /// thread under that channel is 2. Unknown IDs return `None`.
    pub fn depth(&self, id: u64) -> Option<usize> {
        if !self.channels.contains_key(&id) {
            return None;
        }
        Some(self.ancestors(id).len())
    }

    /// Root-to-node path of names, e.g. `["Community", "general",
    /// "thread-42"]` — the human-readable address of a message.
    pub fn path(&self, id: u64) -> Option<Vec<String>> {
        if !self.channels.contains_key(&id) {
            return None;
        }
        let mut names: Vec<String> = self
            .ancestors(id)
            .iter()
            .rev()
            .map(|c| c.name.clone())
            .collect();
        names.push(self.channels.get(&id)?.name.clone());
        Some(names)
    }
}

impl Default for Guild {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ch(id: u64, name: &str, parent: Option<u64>) -> Channel {
        Channel {
            id,
            name: name.to_string(),
            parent,
        }
    }

    #[test]
    fn ancestors_and_depth() {
        let mut g = Guild::new();
        g.add(ch(1, "Community", None)); // category = root
        g.add(ch(2, "general", Some(1)));
        g.add(ch(3, "thread-42", Some(2)));

        assert_eq!(g.depth(1), Some(0));
        assert_eq!(g.depth(2), Some(1));
        assert_eq!(g.depth(3), Some(2));
        assert_eq!(
            g.path(3).unwrap(),
            vec!["Community", "general", "thread-42"]
        );
        assert_eq!(g.children(1).len(), 1);
        assert_eq!(g.children(2)[0].name, "thread-42");
    }

    #[test]
    fn unknown_ids_are_none_not_panic() {
        let g = Guild::new();
        assert_eq!(g.depth(999), None);
        assert_eq!(g.path(999), None);
        assert!(g.ancestors(999).is_empty());
    }
}
