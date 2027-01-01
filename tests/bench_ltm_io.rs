//! Temporary probe: time the LTM ops that head-of-line stall the mind
//! connection (STORE_EPISODE, FIND_SIMILAR, GET_RECENT_EPISODES) against
//! a copy of the live 120k-episode store at /tmp/ltm_bench.

use genesis::store::LtmStore;
use genesis::store::forgetting::DA_BASELINE;
use std::time::Instant;

const BASE: &str = "/tmp/ltm_bench/ltm_store";

#[test]
#[ignore = "probe — run explicitly with --ignored"]
fn time_ltm_ops() {
    let mut store = LtmStore::open(BASE).expect("open store copy");
    eprintln!("episodes: {}", store.count());

    let now_ms = 1_795_580_000_000u64;

    for query in ["the desktop window flickered", "dopamine reward", "sleep"] {
        let t = Instant::now();
        let r = store.find_similar_hash_at(query, 8, now_ms, DA_BASELINE);
        eprintln!(
            "find_similar({query:?}): {:?} ({} hits)",
            t.elapsed(),
            r.len()
        );
    }

    let t = Instant::now();
    let r = store.recent_episodes(32, None);
    eprintln!(
        "recent_episodes(32, None): {:?} ({} eps)",
        t.elapsed(),
        r.len()
    );

    let t = Instant::now();
    let r = store.recent_episodes(255, None);
    eprintln!(
        "recent_episodes(255, None): {:?} ({} eps)",
        t.elapsed(),
        r.len()
    );

    for i in 0..5 {
        let t = Instant::now();
        let id = store
            .store(
                now_ms,
                0.5,
                [0.0; 12],
                [0.0; 4],
                0,
                0,
                &format!("benchmark probe memory {i}: a short deliberate store"),
            )
            .expect("store");
        eprintln!("store() -> {id}: {:?}", t.elapsed());
    }
}
