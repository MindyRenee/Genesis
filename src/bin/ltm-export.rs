//! Export the LTM store to JSONL for migration into the mind's
//! Python-side episodic store.
//!
//! Usage:
//!   ltm-export --data-dir <dir> [--out <file>]
//!
//! Emits one JSON object per line, in activation order metadata:
//! {"id","ts","salience","assoc_hash","compact":[4],"full":[12],
//!  "event_type","source_module","text","flags","active_seq"}
//! `active_seq` is the entry's position in the active list (-1 when
//! archived); `flags` carries the IndexEntry flag bits. Deleted
//! episodes are skipped — they are semantically gone.

use std::io::{BufWriter, Write};
use std::path::PathBuf;

use genesis::store::LtmStore;

fn json_escape(s: &str, out: &mut String) {
    out.push('"');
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
    out.push('"');
}

fn main() {
    let mut data_dir: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--data-dir" => {
                data_dir = args.next().map(PathBuf::from);
            }
            "--out" => {
                out_path = args.next().map(PathBuf::from);
            }
            "--help" | "-h" => {
                println!("ltm-export --data-dir <dir> [--out <file>]");
                std::process::exit(0);
            }
            _ => {
                eprintln!("unknown argument: {arg}");
                std::process::exit(1);
            }
        }
    }
    let data_dir = data_dir.unwrap_or_else(genesis::data_dir);
    let base = data_dir.join("ltm_store");
    let mut ltm = match LtmStore::open_or_create(&base, u32::MAX) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[ltm-export] failed to open {}: {e}", base.display());
            std::process::exit(1);
        }
    };

    // Active order: position in active_ids is the activation sequence
    // the Python store must reproduce for "most recent" semantics.
    let active_ids = ltm.active_episode_ids();
    let mut active_pos: std::collections::HashMap<u64, i64> =
        std::collections::HashMap::with_capacity(active_ids.len());
    for (i, &id) in active_ids.iter().enumerate() {
        active_pos.insert(id, i as i64);
    }

    // Archived entries come with their index metadata (flags included).
    let mut archived: Vec<(u64, genesis::store::IndexEntry)> = Vec::new();
    let mut offset = 0usize;
    loop {
        let page = ltm.search_archived(1000, offset);
        if page.is_empty() {
            break;
        }
        let short = page.len() < 1000;
        offset += page.len();
        for (id, entry) in page {
            archived.push((id, *entry));
        }
        if short {
            break;
        }
    }
    let archived_map: std::collections::HashMap<u64, genesis::store::IndexEntry> =
        archived.into_iter().collect();

    // Every exportable id: active ∪ archived. Deleted ids are absent
    // from both sets by construction.
    let mut ids: Vec<u64> = active_ids.to_vec();
    for &id in archived_map.keys() {
        if !active_pos.contains_key(&id) {
            ids.push(id);
        }
    }
    ids.sort_unstable();

    let out_file = out_path.unwrap_or_else(|| data_dir.join("ltm_export.jsonl"));
    let file = match std::fs::File::create(&out_file) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("[ltm-export] cannot create {}: {e}", out_file.display());
            std::process::exit(1);
        }
    };
    let mut w = BufWriter::new(file);

    let mut written = 0u64;
    for id in ids {
        let ep = match ltm.retrieve(id) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("[ltm-export] skipping episode {id}: {e}");
                continue;
            }
        };
        let flags = ltm
            .flags_of(id)
            .or_else(|| archived_map.get(&id).map(|e| e.flags))
            .unwrap_or(0);
        let active_seq = active_pos.get(&id).copied().unwrap_or(-1);
        let mut line = String::with_capacity(ep.text.len() + 256);
        line.push('{');
        line.push_str(&format!(
            "\"id\":{id},\"ts\":{},\"salience\":{},\"assoc_hash\":{},",
            ep.timestamp, ep.salience, ep.association_hash
        ));
        line.push_str("\"compact\":[");
        for (i, v) in ep.emotional_tag.iter().enumerate() {
            if i > 0 {
                line.push(',');
            }
            line.push_str(&format!("{v}"));
        }
        line.push_str("],\"full\":[");
        for (i, v) in ep.full_emotional_tag.iter().enumerate() {
            if i > 0 {
                line.push(',');
            }
            line.push_str(&format!("{v}"));
        }
        line.push_str(&format!(
            "],\"event_type\":{},\"source_module\":{},\"flags\":{flags},\"active_seq\":{active_seq},\"text\":",
            ep.event_type, ep.source_module
        ));
        json_escape(&ep.text, &mut line);
        line.push_str("}\n");
        w.write_all(line.as_bytes()).expect("write");
        written += 1;
    }
    w.flush().expect("flush");
    eprintln!(
        "[ltm-export] wrote {written} episodes to {}",
        out_file.display()
    );
}
