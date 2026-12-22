//! Transplant episodes from one LTM store into another, preserving
//! timestamps, salience, emotional tags, and text.
//!
//! Built for memory restoration: when a lineage of Genesis data is
//! recovered from an archive (backup repo, dead drive image), its
//! episodes can be merged back into the live store instead of being
//! stranded in a snapshot she can never reach.
//!
//! The SOURCE store is copied to a temporary directory before opening
//! — `LtmStore::open` can write (header backfill, bundle rebuild),
//! and archive snapshots must stay pristine.
//!
//! Dedup is exact-match on episode text: an episode whose text
//! already exists in the target (or was already imported this run)
//! is skipped. Near-duplicates are kept — association matching is
//! her job, not the importer's.
//!
//! Run with ALL Genesis processes stopped (the daemon holds the
//! data-dir lock and the target store open):
//!
//! ```sh
//! cargo run --release --example ltm_merge -- \
//!     <source-ltm-base-or-dir> <target-ltm-base-or-dir> [--dry-run]
//! ```
//!
//! Paths may be the `ltm_store` base (no extension) or the data dir
//! containing `ltm_store.*`. `--dry-run` counts what would move
//! without writing.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use genesis::store::LtmStore;

fn resolve_base(arg: &str) -> PathBuf {
    let p = Path::new(arg);
    // A data dir contains ltm_store.meta; an ltm_store base does not.
    if p.is_dir() && p.join("ltm_store.meta").exists() {
        return p.join("ltm_store");
    }
    p.to_path_buf()
}

/// Copy the three store files to a scratch dir so `open` never
/// mutates the archive. The scratch dir is left in the system temp
/// dir — small next to the source and harmless if orphaned.
fn stage_source(base: &Path) -> Result<PathBuf, String> {
    let dir = std::env::temp_dir().join(format!(
        "ltm-merge-src-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).map_err(|e| format!("tempdir: {e}"))?;
    let staged = dir.join("ltm_store");
    for ext in ["bundles", "meta", "dat"] {
        let src = base.with_extension(ext);
        if !src.exists() {
            return Err(format!("source missing {}", src.display()));
        }
        std::fs::copy(&src, staged.with_extension(ext))
            .map_err(|e| format!("copy {}: {e}", src.display()))?;
    }
    Ok(staged)
}

fn episode_texts(ltm: &mut LtmStore) -> HashSet<String> {
    let ids = ltm.active_episode_ids().to_vec();
    let mut texts = HashSet::with_capacity(ids.len());
    for id in ids {
        if let Ok(ep) = ltm.retrieve(id) {
            texts.insert(ep.text);
        }
    }
    texts
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dry_run = args.iter().any(|a| a == "--dry-run");
    let positional: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    if positional.len() != 2 {
        eprintln!(
            "usage: ltm_merge <source> <target> [--dry-run]\n\
             <source>/<target> = ltm_store base path or data dir"
        );
        std::process::exit(2);
    }
    let src_base = resolve_base(positional[0]);
    let dst_base = resolve_base(positional[1]);

    let staged_base = stage_source(&src_base)?;
    let mut src = LtmStore::open(&staged_base).map_err(|e| format!("open source: {e:?}"))?;
    let mut dst = LtmStore::open(&dst_base).map_err(|e| format!("open target: {e:?}"))?;

    let mut dst_texts = episode_texts(&mut dst);
    eprintln!(
        "[ltm_merge] target has {} active episodes ({} unique texts)",
        dst.active_episode_ids().len(),
        dst_texts.len()
    );

    let src_ids = src.active_episode_ids().to_vec();
    let (mut imported, mut skipped_dup, mut skipped_empty, mut failed) = (0u64, 0u64, 0u64, 0u64);
    for id in src_ids {
        let ep = match src.retrieve(id) {
            Ok(ep) => ep,
            Err(_) => {
                failed += 1;
                continue;
            }
        };
        if ep.text.trim().is_empty() {
            skipped_empty += 1;
            continue;
        }
        if dst_texts.contains(&ep.text) {
            skipped_dup += 1;
            continue;
        }
        if dry_run {
            imported += 1;
            dst_texts.insert(ep.text.clone());
            continue;
        }
        match dst.store(
            ep.timestamp,
            ep.salience,
            ep.full_emotional_tag,
            ep.emotional_tag,
            ep.event_type,
            ep.source_module,
            &ep.text,
        ) {
            Ok(_) => {
                imported += 1;
                dst_texts.insert(ep.text);
            }
            Err(e) => {
                failed += 1;
                eprintln!("[ltm_merge] store episode {id} failed: {e:?}");
            }
        }
    }

    if !dry_run {
        dst.sync().map_err(|e| format!("target sync: {e:?}"))?;
    }
    eprintln!(
        "[ltm_merge] {} source episodes: {imported} {}, {skipped_dup} duplicate-text, \
         {skipped_empty} empty, {failed} failed",
        src.active_episode_ids().len(),
        if dry_run { "would import" } else { "imported" }
    );
    Ok(())
}
