//! Dump every active LTM episode to JSONL for restoration elsewhere.
//!
//! Companion to `ltm_merge`: where merge transplants episodes between
//! stores offline, export produces the portable record — one JSON
//! object per line with the fields the IPC `STORE_EPISODE` path
//! accepts (timestamp, event_type, source_module, salience, text).
//! Emotional tags are deliberately not exported: the daemon stamps
//! the tag from its own live chemistry at store time, which is the
//! honest reading for a memory she is re-encoding now.
//!
//! ```sh
//! cargo run --release --example ltm_export -- <ltm-base-or-dir> <out.jsonl>
//! ```

use std::io::Write;
use std::path::{Path, PathBuf};

use genesis::store::LtmStore;

fn resolve_base(arg: &str) -> PathBuf {
    let p = Path::new(arg);
    if p.is_dir() && p.join("ltm_store.meta").exists() {
        return p.join("ltm_store");
    }
    p.to_path_buf()
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        eprintln!("usage: ltm_export <ltm-base-or-dir> <out.jsonl>");
        std::process::exit(2);
    }
    let base = resolve_base(&args[0]);
    let mut ltm = LtmStore::open(&base).map_err(|e| format!("open {}: {e:?}", base.display()))?;

    let mut out = std::io::BufWriter::new(
        std::fs::File::create(&args[1]).map_err(|e| format!("create {}: {e}", args[1]))?,
    );
    let ids = ltm.active_episode_ids().to_vec();
    let (mut written, mut failed) = (0u64, 0u64);
    for id in ids {
        match ltm.retrieve(id) {
            Ok(ep) => {
                writeln!(
                    out,
                    "{{\"episode_id\":{},\"timestamp\":{},\"salience\":{},\
                     \"event_type\":{},\"source_module\":{},\"text\":\"{}\"}}",
                    ep.episode_id,
                    ep.timestamp,
                    ep.salience,
                    ep.event_type,
                    ep.source_module,
                    json_escape(&ep.text),
                )
                .map_err(|e| format!("write: {e}"))?;
                written += 1;
            }
            Err(_) => failed += 1,
        }
    }
    out.flush().map_err(|e| format!("flush: {e}"))?;
    eprintln!(
        "[ltm_export] {written} episodes -> {} ({failed} unretrievable)",
        args[1]
    );
    Ok(())
}
