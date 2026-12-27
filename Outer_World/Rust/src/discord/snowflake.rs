//! Discord snowflakes — the arithmetic of identity.
//!
//! A Discord ID is not a random number: it is a packed timestamp.
//! The high 42 bits are milliseconds since the Discord epoch, then
//! 5 bits of worker, 5 of process, and 12 of increment — a
//! Lamport-style clock that makes every ID unique *and* time-ordered
//! without coordination. Extracting time from an ID is how the feed
//! knows a message's age without asking.

/// Discord's epoch: 2015-01-01T00:00:00Z, in Unix milliseconds.
pub const DISCORD_EPOCH_MS: u64 = 1_420_070_400_000;

const WORKER_SHIFT: u32 = 17;
const PROCESS_SHIFT: u32 = 12;
const INCREMENT_MASK: u64 = 0xFFF;

/// Milliseconds since the Unix epoch encoded in the snowflake.
pub fn timestamp_ms(id: u64) -> u64 {
    (id >> 22) + DISCORD_EPOCH_MS
}

/// The worker that minted the ID (0–31).
pub fn worker(id: u64) -> u64 {
    (id >> WORKER_SHIFT) & 0x1F
}

/// The process that minted the ID (0–31).
pub fn process(id: u64) -> u64 {
    (id >> PROCESS_SHIFT) & 0x1F
}

/// The per-process sequence counter (0–4095).
pub fn increment(id: u64) -> u64 {
    id & INCREMENT_MASK
}

/// Compose a snowflake from its fields. The timestamp field holds
/// *Discord-epoch* milliseconds (i.e. `unix_ms − DISCORD_EPOCH_MS`).
/// Returns `None` if any field overflows its bit budget — a malformed
/// ID is better refused than silently truncated.
pub fn compose(unix_ms: u64, worker_id: u64, process_id: u64, seq: u64) -> Option<u64> {
    if unix_ms < DISCORD_EPOCH_MS || worker_id > 0x1F || process_id > 0x1F || seq > INCREMENT_MASK {
        return None;
    }
    let ts = unix_ms - DISCORD_EPOCH_MS;
    Some((ts << 22) | (worker_id << WORKER_SHIFT) | (process_id << PROCESS_SHIFT) | seq)
}

/// Age of a snowflake in milliseconds relative to `now_unix_ms`.
/// Discord clocks drift against wall time; callers should treat the
/// result as approximate — which is exactly what a feed needs.
pub fn age_ms(id: u64, now_unix_ms: u64) -> u64 {
    now_unix_ms.saturating_sub(timestamp_ms(id))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_all_fields() {
        let unix_ms = DISCORD_EPOCH_MS + 1_500_000_000; // ~2025
        let id = compose(unix_ms, 7, 3, 1234).unwrap();
        assert_eq!(timestamp_ms(id), unix_ms);
        assert_eq!(worker(id), 7);
        assert_eq!(process(id), 3);
        assert_eq!(increment(id), 1234);
    }

    #[test]
    fn ids_sort_by_time() {
        let a = compose(DISCORD_EPOCH_MS + 1000, 0, 0, 0).unwrap();
        let b = compose(DISCORD_EPOCH_MS + 2000, 0, 0, 0).unwrap();
        assert!(a < b);
    }

    #[test]
    fn rejects_overflow_and_pre_epoch() {
        assert!(compose(DISCORD_EPOCH_MS - 1, 0, 0, 0).is_none());
        assert!(compose(0, 32, 0, 0).is_none()); // worker > 31
        assert!(compose(0, 0, 0, 4096).is_none()); // increment overflow
    }

    #[test]
    fn age_saturates() {
        let id = compose(DISCORD_EPOCH_MS + 1000, 0, 0, 0).unwrap();
        assert_eq!(age_ms(id, DISCORD_EPOCH_MS + 5000), 4000);
        // "Future" IDs (clock skew) report age 0, not a huge wrap.
        assert_eq!(age_ms(id, DISCORD_EPOCH_MS), 0);
    }
}
