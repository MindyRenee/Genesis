//! genesis-dump-state — decode a core_state.bin into a JSON snapshot.
//!
//! One-shot forensic reader for the v5 line: opens a state file with
//! this crate's own `MmapState` (the code that wrote it decodes it,
//! never hand-reinterpreted), then prints the body's neurochemistry,
//! inference signals (including the dyadic bond), zones, and memory
//! pointers as self-describing JSON.
//!
//! Usage: genesis-dump-state <path-to-core_state.bin> [out.json]

use std::env;
use std::fs;
use std::process::ExitCode;

use genesis::store::MmapState;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: {} <core_state.bin> [out.json]", args[0]);
        return ExitCode::from(2);
    }
    let path = &args[1];

    let mmap = match MmapState::open(path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("cannot open {path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let s = mmap.read();

    let h = &s.header;
    let n = &s.neurochemicals;
    let sig = &s.inference_signals;
    let z = &s.zones;
    let m = &s.memory;

    let mut out = String::new();
    out.push_str("{\n");
    out.push_str(&format!(
        "  \"schema_version\": {},\n  \"state_size\": {},\n  \"created_at_ms\": {},\n  \"last_updated_ms\": {},\n  \"heartbeat\": {},\n  \"instance_id\": {},\n",
        h.version, h.state_size, h.created_at, h.last_updated, h.heartbeat, h.instance_id
    ));
    out.push_str("  \"neurochemicals\": {\n    \"effective_levels\": {");
    for (i, &level) in n
        .effective_levels
        .iter()
        .enumerate()
        .take(genesis::state::neurochemical::NEUROCHEMICAL_COUNT)
    {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "\"{}\": {:.6}",
            genesis::neurochemical::spec::name(i),
            level
        ));
    }
    out.push_str("    },\n");
    out.push_str(&format!(
        "    \"arousal\": {:.6}, \"valence\": {:.6}, \"global_tone\": {:.6}, \"plasticity_gate\": {:.6}\n  }},\n",
        n.arousal, n.valence, n.global_tone, n.plasticity_gate
    ));
    out.push_str("  \"inference_signals\": {\n");
    out.push_str(&format!(
        "    \"surprise_ema\": {:.6}, \"free_energy\": {:.6}, \"expected_free_energy\": {:.6}, \"allostasis_load\": {:.6},\n    \"precision\": {:.6}, \"attunement\": {:.6}, \"dyadic_synchrony\": {:.6},\n    \"user_valence\": {:.6}, \"user_arousal\": {:.6}, \"user_engagement\": {:.6},\n    \"prediction_error_dopamine\": {:.6}, \"prediction_error_cortisol\": {:.6}, \"prediction_error_serotonin\": {:.6},\n    \"model_maturity\": {:.6}, \"inference_tick_count\": {}, \"policy_authority\": {:.6}\n  }},\n",
        sig.surprise_ema, sig.free_energy, sig.expected_free_energy, sig.allostasis_load,
        sig.precision, sig.attunement, sig.dyadic_synchrony,
        sig.user_valence, sig.user_arousal, sig.user_engagement,
        sig.prediction_error_dopamine, sig.prediction_error_cortisol, sig.prediction_error_serotonin,
        sig.model_maturity, sig.inference_tick_count, sig.policy_authority
    ));
    out.push_str(&format!(
        "  \"zones\": {{\"cognitive_zone\": \"{}\", \"zone_duration_ms\": {}, \"zone_entered_at\": {}, \"subcognitive_task_count\": {}}},\n",
        z.zone().label(),
        z.zone_duration_ms,
        z.zone_entered_at,
        z.subcognitive_task_count
    ));
    out.push_str(&format!(
        "  \"memory\": {{\"stm_count\": {}, \"stm_capacity\": {}, \"ltm_episode_count\": {}, \"ltm_last_consolidated\": {}, \"encoding_weight\": {:.6}, \"consolidation_weight\": {:.6}, \"retrieval_weight\": {:.6}}}\n}}\n",
        m.stm_count, m.stm_capacity, m.ltm_episode_count, m.ltm_last_consolidated,
        m.encoding_weight, m.consolidation_weight, m.retrieval_weight
    ));

    if args.len() > 2 {
        fs::write(&args[2], &out).unwrap_or_else(|e| {
            eprintln!("write {}: {e}", args[2]);
            std::process::exit(1);
        });
        eprintln!("wrote {}", args[2]);
    } else {
        print!("{out}");
    }
    ExitCode::SUCCESS
}
