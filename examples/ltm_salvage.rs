//! Salvage episodes from a damaged `ltm_store` — tolerant meta scan.
//!
//! `LtmStore::open` validates the whole index and refuses the entire
//! store when a single entry is corrupt (duplicate ID, bad payload
//! pointer, non-finite floats). That is the right boundary for the
//! live store, but for imports it throws away every good episode
//! beside the bad one. This reader validates each 64-byte index
//! entry independently, skips the ones that fail, decompresses the
//! payloads that still decode, and imports through the same dedup
//! rule as `ltm_merge` — (association_hash, timestamp) — so episodes
//! already present are not replayed.
//!
//! What it cannot recover: an entry whose payload bytes are gone or
//! an index region that is overwritten. Those episodes are skipped
//! and counted, not invented.
//!
//! Usage:
//!   cargo run --example ltm_salvage -- --to <canonical_dir> --from <src_dir> [--write]
//!
//! Dry run by default; --write commits.

use std::collections::HashSet;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

use flate2::read::ZlibDecoder;
use genesis::store::{
    INDEX_ENTRY_SIZE, IndexEntry, LTM_EMOTIONAL_TAG_SIZE, LtmStore, MAX_PAYLOAD_SIZE,
};

fn parse_entry(buf: &[u8]) -> IndexEntry {
    let mut arr = [0u8; INDEX_ENTRY_SIZE];
    arr.copy_from_slice(buf);
    IndexEntry::from_bytes(&arr)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut dst: Option<PathBuf> = None;
    let mut src: Option<PathBuf> = None;
    let mut write = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--to" => dst = args.next().map(PathBuf::from),
            "--from" => src = args.next().map(PathBuf::from),
            "--write" => write = true,
            other => {
                eprintln!("unknown arg: {other}");
                return Ok(());
            }
        }
    }
    let (dst, src) = match (dst, src) {
        (Some(d), Some(s)) => (d, s),
        _ => {
            eprintln!("usage: ltm_salvage --to DIR --from DIR [--write]");
            return Ok(());
        }
    };

    let meta_path = src.join("ltm_store.meta");
    let dat_path = src.join("ltm_store.dat");
    if !meta_path.exists() || !dat_path.exists() {
        println!("no ltm_store in {}", src.display());
        return Ok(());
    }

    let meta = std::fs::read(&meta_path)?;
    let dat_len = std::fs::metadata(&dat_path)?.len();
    let mut dat = std::fs::File::open(&dat_path)?;

    let mut dst_store = LtmStore::open(dst.join("ltm_store"))?;
    let mut seen: HashSet<(u64, u64)> = HashSet::new();
    for (_id, entry) in dst_store.active_entries() {
        seen.insert((entry.association_hash, entry.timestamp));
    }

    let mut ids: HashSet<u64> = HashSet::new();
    let (mut scanned, mut skipped, mut unreadable) = (0u64, 0u64, 0u64);
    let mut stored = 0u64;

    for chunk in meta[64.min(meta.len())..].as_chunks::<INDEX_ENTRY_SIZE>().0 {
        scanned += 1;
        let e = parse_entry(chunk);
        // Same checks open() applies, per-entry instead of store-wide.
        if e.episode_id == 0
            || !ids.insert(e.episode_id)
            || e.is_deleted()
            || !e.salience.is_finite()
            || e.emotional_tag.iter().any(|v| !v.is_finite())
            || e.data_offset < 16
            || e.data_offset + 4 + e.compressed_len as u64 > dat_len
            || e.compressed_len as usize > 320 * 1024
            || e.uncompressed_len as usize > MAX_PAYLOAD_SIZE
            || e.uncompressed_len < 52
        {
            skipped += 1;
            continue;
        }
        dat.seek(SeekFrom::Start(e.data_offset))?;
        let mut len_buf = [0u8; 4];
        dat.read_exact(&mut len_buf)?;
        if u32::from_le_bytes(len_buf) != e.compressed_len {
            skipped += 1;
            continue;
        }
        let mut compressed = vec![0u8; e.compressed_len as usize];
        dat.read_exact(&mut compressed)?;
        let mut payload = Vec::new();
        if ZlibDecoder::new(&compressed[..])
            .take(e.uncompressed_len as u64 + 1)
            .read_to_end(&mut payload)
            .is_err()
            || payload.len() != e.uncompressed_len as usize
            || payload.len() < 52
        {
            unreadable += 1;
            continue;
        }
        let event_type = payload[0];
        let source_module = payload[1];
        let mut full_tag = [0.0f32; LTM_EMOTIONAL_TAG_SIZE];
        for (i, b) in payload[4..52].as_chunks::<4>().0.iter().enumerate() {
            full_tag[i] = f32::from_le_bytes(*b);
        }
        let text = match String::from_utf8(payload[52..].to_vec()) {
            Ok(t) => t,
            Err(_) => {
                unreadable += 1;
                continue;
            }
        };
        let key = (e.association_hash, e.timestamp);
        if !seen.insert(key) {
            continue;
        }
        if write {
            let new_id = dst_store.store(
                e.timestamp,
                e.salience,
                full_tag,
                e.emotional_tag,
                event_type,
                source_module,
                &text,
            )?;
            println!("ep {} -> {new_id} (ts {})", e.episode_id, e.timestamp);
        }
        stored += 1;
    }

    if write {
        dst_store.sync()?;
    }
    println!(
        "{}: {scanned} index entries, {skipped} skipped-corrupt, \
         {unreadable} unreadable payloads, {stored} to import{}",
        src.display(),
        if write { " (committed)" } else { " (dry run)" },
    );
    Ok(())
}
