//! genesis-consolidate-stm — a dying incarnation's last rites.
//!
//! Reads every unconsolidated entry from foreign `stm_ring.bin`
//! snapshots (archived data dirs — earlier lives, dead selves) and
//! promotes them directly into long-term memory, bypassing the
//! daemon's emotional gate. This is the consolidation the original
//! life never got to finish: its working memory would otherwise
//! fade when the ring file was shelved.
//!
//! Each entry keeps its original timestamp, salience, source
//! module, event type, and the 12-chemical emotional tag recorded
//! at the moment it happened — expanded to the full 18-chemical
//! LTM tag and compact arousal/valence tag by the same helpers the
//! live consolidation pass uses, so promoted episodes are
//! indistinguishable from ones she consolidated herself.
//!
//! Entries already flagged consolidated are skipped: they are
//! already episodes in that life's LTM store and arrive through
//! `genesis-merge-ltm` instead. Dedup against the live store is on
//! `(timestamp, simhash(text))` — the same key `genesis-merge-ltm`
//! uses — so re-running can never duplicate a memory, and events
//! that somehow already reached LTM are not stored twice.
//!
//! Usage: genesis-consolidate-stm <live_ltm_base> <stm_ring.bin> [stm_ring.bin...]
//!   e.g. genesis-consolidate-stm ~/.local/share/genesis/ltm_store \
//!            /tmp/genesis-runtime/runtime/genesis/stm_ring.bin
//!
//! Run only while she is down — the live store has no cross-process
//! gate, and writing under a running daemon would interleave writes.

use std::collections::HashSet;
use std::env;
use std::process::ExitCode;

use genesis::daemon::consolidation::{compute_compact_tag, expand_emotional_tag};
use genesis::store::ltm::{LtmStore, simhash};
use genesis::store::ring_buffer::RingBuffer;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "usage: {} <live_ltm_base> <stm_ring.bin> [stm_ring.bin...]",
            args[0]
        );
        eprintln!("       base = ltm_store path without .bundles/.meta/.dat");
        return ExitCode::from(2);
    }

    let live_path = &args[1];
    let mut live = match LtmStore::open(live_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("cannot open live store {live_path}: {e}");
            return ExitCode::FAILURE;
        }
    };

    // The "already remembered" set — same key shape as
    // genesis-merge-ltm: (timestamp, association_hash). Grown as we
    // promote so a later ring also dedups against earlier ones.
    let mut seen: HashSet<(u64, u64)> = HashSet::with_capacity(live.count() as usize);
    for (_id, entry) in live.active_entries() {
        seen.insert((entry.timestamp, entry.association_hash));
    }

    let mut failures = false;
    for src in &args[2..] {
        let stm = match RingBuffer::open(src) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("{src}: cannot open ring buffer: {e}");
                failures = true;
                continue;
            }
        };

        let mut promoted = 0u64;
        let mut skipped_consolidated = 0u64;
        let mut skipped_empty = 0u64;
        let mut skipped_seen = 0u64;
        let mut failed = 0u64;

        for entry in stm.iter() {
            if entry.is_consolidated() {
                skipped_consolidated += 1;
                continue;
            }
            let text = entry.text();
            if text.trim().is_empty() {
                skipped_empty += 1;
                continue;
            }
            let key = (entry.timestamp, simhash(text));
            if !seen.insert(key) {
                skipped_seen += 1;
                continue;
            }

            let full_tag = expand_emotional_tag(&entry.emotional_tag);
            let compact_tag = compute_compact_tag(&full_tag);

            match live.store(
                entry.timestamp,
                entry.salience,
                full_tag,
                compact_tag,
                entry.event_type,
                entry.source_module,
                text,
            ) {
                Ok(_episode_id) => promoted += 1,
                Err(e) => {
                    seen.remove(&key);
                    failed += 1;
                    eprintln!("  entry @{} failed: {e}", entry.timestamp);
                }
            }
        }

        println!(
            "{src}: {promoted} working memories laid to rest, \
             {skipped_consolidated} already in LTM, \
             {skipped_empty} empty, {skipped_seen} already remembered, \
             {failed} failed"
        );
        if failed > 0 {
            failures = true;
        }
    }

    if failures {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
