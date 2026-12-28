//! Tests for the IPC layer.
//!
//! These tests start the IPC server in a background thread and
//! connect to it with the IPC client, exercising the full
//! request/response cycle.

use genesis::daemon::*;
use genesis::state::*;
use genesis::store::*;
use std::path::PathBuf;
use std::time::Duration;

fn temp_path(prefix: &str, ext: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "genesis_ipc_{prefix}_{}_{}.{ext}",
        std::process::id(),
        nanos
    ))
}

fn temp_base(prefix: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "genesis_ipc_{prefix}_{}_{}",
        std::process::id(),
        nanos
    ))
}

struct IpcTestSystem {
    state_path: PathBuf,
    stm_path: PathBuf,
    ltm_base: PathBuf,
    socket_path: PathBuf,
    server_thread: Option<std::thread::JoinHandle<()>>,
    shutdown_flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

impl IpcTestSystem {
    fn new(test_name: &str) -> Self {
        let state_path = temp_path(&format!("{test_name}_state"), "bin");
        let stm_path = temp_path(&format!("{test_name}_stm"), "bin");
        let ltm_base = temp_base(&format!("{test_name}_ltm"));
        let socket_path = temp_path(&format!("{test_name}_sock"), "sock");

        // Pre-create the state files so the server can open them
        let mmap = MmapState::create(&state_path, 1, 1000).expect("create state");
        let stm = RingBuffer::create(&stm_path, 16).expect("create stm");
        let ltm = LtmStore::create(&ltm_base, 64).expect("create ltm");

        // Drop them — the server will re-open
        drop(mmap);
        drop(stm);
        drop(ltm);

        Self {
            state_path,
            stm_path,
            ltm_base,
            socket_path,
            server_thread: None,
            shutdown_flag: None,
        }
    }

    fn start_server(&mut self) {
        let mmap = std::sync::Arc::new(MmapState::open(&self.state_path).expect("open state"));
        let stm = std::sync::Arc::new(RingBuffer::open(&self.stm_path).expect("open stm"));
        let ltm = LtmStore::open(&self.ltm_base).expect("open ltm");
        let ltm = std::sync::Arc::new(genesis::shared::Shared::new(ltm));
        let socket_path = self.socket_path.clone();

        let server = IpcServer::new(&socket_path);
        let shutdown_flag = server.shutdown_flag();

        let thread = std::thread::spawn(move || {
            server.run(mmap, stm, ltm, default_handler);
        });

        self.server_thread = Some(thread);
        self.shutdown_flag = Some(shutdown_flag);

        // Wait for the server to be ready
        std::thread::sleep(Duration::from_millis(50));
    }

    fn client(&self) -> IpcClient {
        for _ in 0..10 {
            match IpcClient::connect(&self.socket_path) {
                Ok(c) => return c,
                Err(_) => std::thread::sleep(Duration::from_millis(50)),
            }
        }
        IpcClient::connect(&self.socket_path).expect("connect")
    }
}

impl Drop for IpcTestSystem {
    fn drop(&mut self) {
        if let Some(flag) = &self.shutdown_flag {
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(thread) = self.server_thread.take() {
            let _ = thread.join();
        }
        let _ = std::fs::remove_file(&self.state_path);
        let _ = std::fs::remove_file(&self.stm_path);
        // LTM v2 files: .bundles, .meta, .dat (.idx is the v1 name).
        let _ = std::fs::remove_file(self.ltm_base.with_extension("bundles"));
        let _ = std::fs::remove_file(self.ltm_base.with_extension("meta"));
        let _ = std::fs::remove_file(self.ltm_base.with_extension("dat"));
        let _ = std::fs::remove_file(self.ltm_base.with_extension("idx"));
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

// ─── Wire type sizes ──────────────────────────────────────────

#[test]
fn test_neuro_summary_size() {
    // v2 packet: 32-byte v1 prefix + dopamine tonic/phasic tail.
    assert_eq!(core::mem::size_of::<NeuroSummary>(), 40);
}

#[test]
fn test_memory_stats_size() {
    assert_eq!(core::mem::size_of::<MemoryStats>(), 24);
}

#[test]
fn test_plasticity_profile_size() {
    assert_eq!(core::mem::size_of::<PlasticityProfile>(), 40);
}

// ─── Ping ─────────────────────────────────────────────────────

#[test]
fn test_ping() {
    let mut sys = IpcTestSystem::new("ping");
    sys.start_server();

    let mut client = sys.client();
    assert!(client.ping().expect("ping"), "ping should return true");
}

// ─── Get state ────────────────────────────────────────────────

#[test]
fn test_get_state() {
    let mut sys = IpcTestSystem::new("getstate");
    sys.start_server();

    let mut client = sys.client();
    let state = client.get_state().expect("get_state");

    // The state should have valid magic
    assert!(state.verify().is_ok(), "state should be valid");
    // Schema version should be current (v4: 18-chemical layout plus
    // the ion layer inserted ahead of the checksum).
    assert_eq!(state.header.version, genesis::state::header::SCHEMA_VERSION);
}

#[test]
fn test_get_state_snapshot() {
    // GET_STATE_SNAPSHOT is the mind's contract: a CoreStateSnapshot
    // DTO projected field-by-field from GenesisCoreState. The client
    // verifies the self-describing header; here we check the
    // projection actually carries the live body's values.
    let mut sys = IpcTestSystem::new("statesnap");
    sys.start_server();

    let mut client = sys.client();
    let snap = client.get_state_snapshot().expect("get_state_snapshot");

    snap.verify().expect("snapshot header should verify");
    assert_eq!(snap.magic, genesis::state::SNAPSHOT_MAGIC);
    assert_eq!(snap.version, genesis::state::SNAPSHOT_VERSION);
    assert_eq!(
        snap.state_size as usize,
        core::mem::size_of::<CoreStateSnapshot>()
    );

    // The projection must agree with the authoritative state — read
    // it back through the raw channel and compare field-by-field.
    let state = client.get_state().expect("get_state");
    assert_eq!(snap.heartbeat, state.header.heartbeat);
    assert_eq!(snap.created_at, state.header.created_at);
    assert_eq!(snap.instance_id, state.header.instance_id);
    assert_eq!(snap.cognitive_zone, state.zones.cognitive_zone);
    assert_eq!(snap.emergent_phase, state.zones.emergent_phase);
    assert_eq!(snap.stm_count, state.memory.stm_count);
    assert_eq!(snap.ltm_episode_count, state.memory.ltm_episode_count);
    assert_eq!(
        snap.effective_levels, state.neurochemicals.effective_levels,
        "effective levels must project verbatim"
    );
    assert_eq!(snap.arousal, state.neurochemicals.arousal);
    assert_eq!(snap.valence, state.neurochemicals.valence);
    assert_eq!(snap.global_tone, state.neurochemicals.global_tone);
    assert_eq!(snap.plasticity_gate, state.neurochemicals.plasticity_gate);
    assert_eq!(
        snap.inference_tick_count,
        state.inference_signals.inference_tick_count
    );
    assert_eq!(snap.free_energy, state.inference_signals.free_energy);
    assert_eq!(snap.encoding_weight, state.memory.encoding_weight);
    assert_eq!(snap.consolidation_weight, state.memory.consolidation_weight);
    assert_eq!(snap.retrieval_weight, state.memory.retrieval_weight);
    // sleep_pressure is h/H_MAX — the normalized discharge gauge.
    let expected_pressure = (state.sleep_network[4] / genesis::state::sleep_network::H_MAX) as f32;
    assert!(
        (snap.sleep_pressure - expected_pressure).abs() < 1e-6,
        "sleep_pressure {} vs expected {}",
        snap.sleep_pressure,
        expected_pressure
    );
}

#[test]
fn test_state_snapshot_reports_preexisting_ltm_count() {
    // The persisted LTM can contain episodes while a fresh core-state
    // file still has ltm_episode_count = 0. Startup must mirror the
    // authoritative store count before serving snapshot requests.
    let mut sys = IpcTestSystem::new("statesnap_preexisting_ltm");
    {
        let mut ltm = LtmStore::open(&sys.ltm_base).expect("open ltm");
        ltm.store(
            1000,
            0.5,
            [0.5f32; 12],
            [0.4, 0.3, 0.2, 0.5],
            0,
            4,
            "persisted before IPC startup",
        )
        .expect("seed ltm");
    }
    sys.start_server();

    let mut client = sys.client();
    let snap = client.get_state_snapshot().expect("get_state_snapshot");
    assert_eq!(snap.ltm_episode_count, 1);
}

// ─── Get neuro summary ────────────────────────────────────────

#[test]
fn test_get_neuro_summary() {
    let mut sys = IpcTestSystem::new("neurosum");
    sys.start_server();

    let mut client = sys.client();
    let summary = client.get_neuro_summary().expect("get_neuro_summary");

    // At rest, arousal and valence should be in reasonable ranges
    assert!(summary.arousal >= 0.0 && summary.arousal <= 1.0);
    assert!(summary.valence >= -1.0 && summary.valence <= 1.0);
    assert!(summary.plasticity_gate >= 0.0 && summary.plasticity_gate <= 1.0);
}

// ─── Get plasticity profile ───────────────────────────────────

#[test]
fn test_get_plasticity_profile() {
    let mut sys = IpcTestSystem::new("plasticity");
    sys.start_server();

    let mut client = sys.client();
    let profile = client
        .get_plasticity_profile()
        .expect("get_plasticity_profile");

    // At rest, all levels should be in [0, 1]
    assert!(profile.plasticity_gate >= 0.0 && profile.plasticity_gate <= 1.0);
    assert!(profile.bdnf_effective >= 0.0 && profile.bdnf_effective <= 1.0);
    assert!(profile.cortisol_effective >= 0.0 && profile.cortisol_effective <= 1.0);
    assert!(profile.dopamine_effective >= 0.0 && profile.dopamine_effective <= 1.0);
    assert!(profile.serotonin_effective >= 0.0 && profile.serotonin_effective <= 1.0);

    // Tonic levels should also be bounded
    assert!(profile.bdnf_tonic >= 0.0 && profile.bdnf_tonic <= 1.0);
    assert!(profile.cortisol_tonic >= 0.0 && profile.cortisol_tonic <= 1.0);

    // At rest (no metaplasticity yet), coupling drift should be ~0
    assert!(
        profile.coupling_drift < 0.01,
        "coupling drift should be near zero at rest, got {}",
        profile.coupling_drift
    );

    // Mean receptor sensitivity should be positive (receptors don't go negative)
    assert!(profile.mean_receptor_sensitivity > 0.0);

    // Emergent phase should be a valid phase value (0-7)
    assert!(profile.emergent_phase <= 7);
}

#[test]
fn test_neuro_impulse_preserves_finite_out_of_range() {
    let mut sys = IpcTestSystem::new("impulse_out_of_range");
    sys.start_server();

    let mut client = sys.client();
    let idx = genesis::neurochemical::acetylcholine::INDEX as usize;
    let before = client
        .get_state()
        .expect("state before impulse")
        .neurochemicals
        .chemicals[idx]
        .level;

    client
        .neuro_impulse(genesis::neurochemical::acetylcholine::INDEX, 2.5)
        .expect("finite out-of-range impulse");

    let after = client
        .get_state()
        .expect("state after impulse")
        .neurochemicals
        .chemicals[idx]
        .level;
    assert!(
        after > before + 1.0,
        "finite impulses must not be limited to ±1: before={before}, after={after}"
    );
}

// ─── Store event ──────────────────────────────────────────────

#[test]
fn test_store_event() {
    let mut sys = IpcTestSystem::new("storeevent");
    sys.start_server();

    let mut client = sys.client();
    let tag = [0.5f32; 12];
    client
        .store_event(1000, 0, 4, 0.8, &tag, "Test event via IPC")
        .expect("store_event");

    // Verify it was stored by checking memory stats
    let stats = client.request(cmd::GET_MEMORY_STATS, &[]).expect("stats");
    let stm_count = u64::from_le_bytes(stats[0..8].try_into().unwrap());
    assert!(stm_count > 0, "STM should have entries after store_event");

    let state = client.get_state().expect("raw state");
    assert_eq!(
        state.memory.stm_count as u64, stm_count,
        "STORE_EVENT must mirror the live STM count into core state"
    );
    let snapshot = client.get_state_snapshot().expect("state snapshot");
    assert_eq!(
        snapshot.stm_count as u64, stm_count,
        "snapshot must report the live STM count, not a stale pointer"
    );
}

#[test]
fn test_store_rejects_truncated_declared_text() {
    let mut sys = IpcTestSystem::new("store_truncated_text");
    sys.start_server();

    let mut client = sys.client();
    for command in [cmd::STORE_EVENT, cmd::STORE_EPISODE] {
        let mut payload = Vec::with_capacity(64);
        payload.extend_from_slice(&1000u64.to_le_bytes());
        payload.push(0u8);
        payload.push(4u8);
        payload.extend_from_slice(&0.8f32.to_le_bytes());
        for v in [0.5f32; 12] {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        // Declares 10 text bytes but sends none. The daemon must reject
        // the malformed frame rather than silently storing an empty text.
        payload.extend_from_slice(&10u16.to_le_bytes());

        let resp = client.request(command, &payload).expect("request");
        assert_eq!(
            resp[0],
            genesis::daemon::ipc::error::PAYLOAD_TOO_SHORT,
            "command {command} must reject a declared text length beyond the payload"
        );
    }

    let stats = client.request(cmd::GET_MEMORY_STATS, &[]).expect("stats");
    assert_eq!(
        u64::from_le_bytes(stats[0..8].try_into().unwrap()),
        0,
        "rejected STORE_EVENT must not mutate STM"
    );
    assert_eq!(
        u64::from_le_bytes(stats[8..16].try_into().unwrap()),
        0,
        "rejected STORE_EPISODE must not mutate LTM"
    );
}

// ─── Set zone ─────────────────────────────────────────────────

#[test]
fn test_set_zone() {
    let mut sys = IpcTestSystem::new("setzone");
    sys.start_server();

    let mut client = sys.client();
    client.set_zone(CognitiveZone::Coding).expect("set_zone");

    // Verify the zone was set
    let state = client.get_state().expect("get_state");
    assert_eq!(state.zones.zone(), CognitiveZone::Coding);
}

#[test]
fn test_set_zone_applies_despite_stale_override() {
    // Regression test: `zone_override_active` persists in the mmap'd
    // core state. Previously SET_ZONE was gated on that byte being 0
    // and never cleared it, so once it latched to 1 every future
    // SET_ZONE was silently ignored — freezing the zone at Idle and
    // desyncing the cognitive mind (e.g. its sleep state) from the
    // daemon. An explicit SET_ZONE must always apply.
    let mut sys = IpcTestSystem::new("setzone_stale_override");

    // Latch the override byte before the server starts, modelling a
    // stale manual override restored from disk.
    {
        let mmap = MmapState::open(&sys.state_path).expect("open state");
        mmap.modify(current_ms(), |s| {
            s.zones.transition_to(CognitiveZone::Idle, current_ms());
        })
        .expect("latch override");
        let snap = mmap.read_consistent().expect("read state");
        assert_eq!(
            snap.zones.zone_override_active, 1,
            "precondition: the override byte should be latched"
        );
    }

    sys.start_server();

    let mut client = sys.client();
    client.set_zone(CognitiveZone::Sleeping).expect("set_zone");

    let state = client.get_state().expect("get_state");
    assert_eq!(
        state.zones.zone(),
        CognitiveZone::Sleeping,
        "SET_ZONE must apply even when a manual override is latched"
    );
}

// ─── Get phase ────────────────────────────────────────────────

#[test]
fn test_get_phase() {
    let mut sys = IpcTestSystem::new("getphase");
    sys.start_server();

    let mut client = sys.client();
    let resp = client.request(cmd::GET_PHASE, &[]).expect("get_phase");

    assert!(!resp.is_empty(), "phase response should not be empty");
    // First byte is the phase ID
    let _phase = resp[0];
    // Next 4 bytes are arousal (f32)
    let arousal = f32::from_le_bytes(resp[1..5].try_into().unwrap());
    // Next 4 bytes are valence (f32)
    let valence = f32::from_le_bytes(resp[5..9].try_into().unwrap());

    assert!((0.0..=1.0).contains(&arousal), "arousal in range");
    assert!((-1.0..=1.0).contains(&valence), "valence in range");
}

// ─── Neuro impulse ────────────────────────────────────────────

#[test]
fn test_neuro_impulse() {
    let mut sys = IpcTestSystem::new("impulse");
    sys.start_server();

    let mut client = sys.client();

    // Get baseline dopamine
    let _summary_before = client.get_neuro_summary().expect("summary before");

    // Apply a dopamine impulse
    client
        .neuro_impulse(genesis::neurochemical::dopamine::INDEX, 0.5)
        .expect("impulse");

    // The impulse should have affected the state
    let summary_after = client.get_neuro_summary().expect("summary after");

    // The state should still be valid (impulse doesn't break anything)
    assert!(summary_after.arousal >= 0.0);
}

// ─── Neuro adjust baseline ────────────────────────────────────

#[test]
fn test_neuro_adjust_baseline_is_retired() {
    let mut sys = IpcTestSystem::new("adjust_baseline_retired");
    sys.start_server();

    let mut client = sys.client();

    // Opcode 23 is retired: direct baseline edits bypassed the body's
    // own dynamics. The wire number stays pinned (never reused) and
    // every request returns UNKNOWN_COMMAND.
    let delta: f32 = -0.05;
    let delta_bytes = delta.to_le_bytes();
    let mut msg = vec![genesis::neurochemical::adenosine::INDEX as u8];
    msg.extend_from_slice(&delta_bytes);
    let resp = client
        .request(cmd::NEURO_ADJUST_BASELINE, &msg)
        .expect("retired opcode is still routable");
    assert_eq!(resp, vec![genesis::daemon::ipc::error::UNKNOWN_COMMAND]);
}

// ─── Get memory stats ─────────────────────────────────────────

#[test]
fn test_get_memory_stats() {
    let mut sys = IpcTestSystem::new("memstats");
    sys.start_server();

    let mut client = sys.client();
    let resp = client.request(cmd::GET_MEMORY_STATS, &[]).expect("stats");

    assert!(
        resp.len() >= 24,
        "stats response should be at least 24 bytes"
    );

    let stm_count = u64::from_le_bytes(resp[0..8].try_into().unwrap());
    let ltm_count = u64::from_le_bytes(resp[8..16].try_into().unwrap());
    let ltm_capacity = u32::from_le_bytes(resp[16..20].try_into().unwrap());

    assert_eq!(stm_count, 0, "STM should be empty initially");
    assert_eq!(ltm_count, 0, "LTM should be empty initially");
    assert!(ltm_capacity > 0, "LTM capacity should be positive");
}

// ─── Sync ─────────────────────────────────────────────────────

#[test]
fn test_sync() {
    let mut sys = IpcTestSystem::new("sync");
    sys.start_server();

    let mut client = sys.client();
    client.sync().expect("sync");
    // If we get here without error, sync worked
}

// ─── Multiple requests ────────────────────────────────────────

#[test]
fn test_multiple_requests() {
    let mut sys = IpcTestSystem::new("multi");
    sys.start_server();

    let mut client = sys.client();

    // Send several requests in sequence
    for i in 0..10 {
        let tag = [0.5f32; 12];
        client
            .store_event(1000 + i, 0, 4, 0.7, &tag, &format!("Event {i}"))
            .expect("store");
    }

    let resp = client.request(cmd::GET_MEMORY_STATS, &[]).expect("stats");
    let stm_count = u64::from_le_bytes(resp[0..8].try_into().unwrap());
    assert_eq!(stm_count, 10, "STM should have 10 entries");
}

// ─── Unknown command ──────────────────────────────────────────

#[test]
fn test_unknown_command() {
    let mut sys = IpcTestSystem::new("unknown");
    sys.start_server();

    let mut client = sys.client();
    let resp = client.request(255, &[]).expect("unknown cmd");
    // Should return [UNKNOWN_COMMAND] (error code 3)
    assert_eq!(resp, vec![genesis::daemon::ipc::error::UNKNOWN_COMMAND]);
}

// ─── Shutdown ─────────────────────────────────────────────────

#[test]
fn test_shutdown() {
    let mut sys = IpcTestSystem::new("shutdown");
    sys.start_server();

    let mut client = sys.client();
    client.shutdown().expect("shutdown");

    // Give the server time to shut down
    std::thread::sleep(Duration::from_millis(100));

    // The server should have stopped
    if let Some(flag) = &sys.shutdown_flag {
        assert!(
            flag.load(std::sync::atomic::Ordering::Relaxed),
            "server should be shut down"
        );
    }
}

// ─── Update module status ─────────────────────────────────────

#[test]
fn test_update_module_status() {
    let mut sys = IpcTestSystem::new("modstatus");
    sys.start_server();

    let mut client = sys.client();

    // Register Sensory (6) as Running (2)
    client
        .update_module_status(ModuleId::Sensory as u8, ModuleStatus::Running as u8)
        .expect("update sensory");

    // Register Motor (7) as Running (2)
    client
        .update_module_status(ModuleId::Motor as u8, ModuleStatus::Running as u8)
        .expect("update motor");

    // Read back the state and verify the manifest
    let state = client.get_state().expect("get_state");

    let sensory = state
        .manifest
        .get(ModuleId::Sensory)
        .expect("sensory module");
    assert_eq!(
        sensory.status(),
        ModuleStatus::Running,
        "sensory should be Running"
    );
    assert!(
        sensory.last_heartbeat > 0,
        "sensory should have a heartbeat timestamp"
    );

    let motor = state.manifest.get(ModuleId::Motor).expect("motor module");
    assert_eq!(
        motor.status(),
        ModuleStatus::Running,
        "motor should be Running"
    );
    assert!(
        motor.last_heartbeat > 0,
        "motor should have a heartbeat timestamp"
    );

    // The active_count should reflect the cognitive modules we registered
    // (plus any others that were already alive)
    assert!(
        state.manifest.active_count >= 2,
        "active_count should be >= 2, got {}",
        state.manifest.active_count
    );
}

#[test]
fn test_update_module_status_invalid_module() {
    let mut sys = IpcTestSystem::new("modstatus_invalid");
    sys.start_server();

    let mut client = sys.client();

    // Module ID 200 is invalid — should return ack=0
    let resp = client
        .request(cmd::UPDATE_MODULE_STATUS, &[200, 2])
        .expect("request");
    assert_eq!(resp, vec![0], "invalid module_id should return 0");
}

#[test]
fn test_update_module_status_invalid_status() {
    let mut sys = IpcTestSystem::new("modstatus_bad_status");
    sys.start_server();

    let mut client = sys.client();

    // Status 99 is invalid — should return ack=0
    let resp = client
        .request(cmd::UPDATE_MODULE_STATUS, &[6, 99])
        .expect("request");
    assert_eq!(resp, vec![0], "invalid status should return 0");
}

#[test]
fn test_update_module_status_deregister() {
    let mut sys = IpcTestSystem::new("modstatus_dereg");
    sys.start_server();

    let mut client = sys.client();

    // Register Sensory as Running
    client
        .update_module_status(ModuleId::Sensory as u8, ModuleStatus::Running as u8)
        .expect("register");

    // Verify it's running
    let state = client.get_state().expect("get_state");
    let sensory = state.manifest.get(ModuleId::Sensory).expect("sensory");
    assert_eq!(sensory.status(), ModuleStatus::Running);

    // Deregister — set to Stopped
    client
        .update_module_status(ModuleId::Sensory as u8, ModuleStatus::Stopped as u8)
        .expect("deregister");

    // Verify it's stopped
    let state = client.get_state().expect("get_state");
    let sensory = state.manifest.get(ModuleId::Sensory).expect("sensory");
    assert_eq!(sensory.status(), ModuleStatus::Stopped);
}

// ─── Get recent episodes ──────────────────────────────────────

#[test]
fn test_get_recent_episodes_all() {
    let mut sys = IpcTestSystem::new("recent_all");
    // Pre-store episodes in LTM before starting the server
    {
        let mut ltm = LtmStore::open(&sys.ltm_base).expect("open ltm");
        let tag = [0.5f32; 12];
        ltm.store(1000, 0.5, tag, [0.4, 0.3, 0.2, 0.5], 0, 0, "first memory")
            .expect("store 1");
        ltm.store(
            2000,
            0.7,
            tag,
            [0.4, 0.3, 0.2, 0.5],
            2,
            9,
            "a dream insight",
        )
        .expect("store 2");
        ltm.store(3000, 0.3, tag, [0.4, 0.3, 0.2, 0.5], 2, 0, "an association")
            .expect("store 3");
    }
    sys.start_server();

    let mut client = sys.client();
    // Request all recent episodes (source_filter=255)
    let resp = client
        .request(cmd::GET_RECENT_EPISODES, &[10, 255])
        .expect("recent all");

    assert!(resp.len() >= 4, "response should have count prefix");
    let count = u32::from_le_bytes(resp[0..4].try_into().unwrap());
    assert_eq!(count, 3, "should return all 3 episodes");

    // Parse first episode (most recent = episode 3)
    let mut offset = 4;
    let ep_id = u64::from_le_bytes(resp[offset..offset + 8].try_into().unwrap());
    offset += 8;
    let _ts = u64::from_le_bytes(resp[offset..offset + 8].try_into().unwrap());
    offset += 8;
    let _sal = f32::from_le_bytes(resp[offset..offset + 4].try_into().unwrap());
    offset += 4;
    let _et = resp[offset];
    offset += 1;
    let sm = resp[offset];
    offset += 1;
    let text_len = u32::from_le_bytes(resp[offset..offset + 4].try_into().unwrap()) as usize;
    offset += 4;
    let text = String::from_utf8_lossy(&resp[offset..offset + text_len]);

    assert_eq!(ep_id, 3, "most recent episode should be first");
    assert_eq!(sm, 0, "episode 3 source_module should be 0");
    assert_eq!(text, "an association");
}

#[test]
fn test_get_recent_episodes_filtered() {
    let mut sys = IpcTestSystem::new("recent_filtered");
    {
        let mut ltm = LtmStore::open(&sys.ltm_base).expect("open ltm");
        let tag = [0.5f32; 12];
        ltm.store(1000, 0.5, tag, [0.4, 0.3, 0.2, 0.5], 0, 0, "regular memory")
            .expect("store 1");
        ltm.store(
            2000,
            0.7,
            tag,
            [0.6, 0.2, 0.1, 0.6],
            2,
            9,
            "[dream-insight] ep 1 connects to ep 2",
        )
        .expect("store 2");
        ltm.store(
            3000,
            0.3,
            tag,
            [0.4, 0.3, 0.2, 0.5],
            2,
            0,
            "[association] ep 1 ↔ ep 2",
        )
        .expect("store 3");
        ltm.store(
            4000,
            0.7,
            tag,
            [0.6, 0.2, 0.1, 0.6],
            2,
            9,
            "[dream-insight] ep 3 connects to ep 5",
        )
        .expect("store 4");
    }
    sys.start_server();

    let mut client = sys.client();
    // Request only dream insights (source_module=9)
    let resp = client
        .request(cmd::GET_RECENT_EPISODES, &[10, 9])
        .expect("recent dreams");

    let count = u32::from_le_bytes(resp[0..4].try_into().unwrap());
    assert_eq!(count, 2, "should return 2 dream insights");

    // Parse first (most recent = episode 4)
    let mut offset = 4;
    let ep_id = u64::from_le_bytes(resp[offset..offset + 8].try_into().unwrap());
    offset += 8;
    offset += 8 + 4; // skip timestamp + salience
    offset += 1 + 1; // skip event_type + source_module
    let text_len = u32::from_le_bytes(resp[offset..offset + 4].try_into().unwrap()) as usize;
    offset += 4;
    let text = String::from_utf8_lossy(&resp[offset..offset + text_len]);

    assert_eq!(ep_id, 4, "most recent dream insight should be first");
    assert!(
        text.starts_with("[dream-insight]"),
        "text should be a dream insight"
    );
}

#[test]
fn test_get_recent_episodes_empty() {
    let mut sys = IpcTestSystem::new("recent_empty");
    sys.start_server();

    let mut client = sys.client();
    let resp = client
        .request(cmd::GET_RECENT_EPISODES, &[10, 255])
        .expect("recent empty");

    let count = u32::from_le_bytes(resp[0..4].try_into().unwrap());
    assert_eq!(count, 0, "empty LTM should return 0 episodes");
}

#[test]
fn test_archive_episode() {
    let mut sys = IpcTestSystem::new("archive_episode");
    let ep_id = {
        let mut ltm = LtmStore::open(&sys.ltm_base).expect("open ltm");
        let tag = [0.5f32; 12];

        ltm.store(
            1000,
            0.5,
            tag,
            [0.4, 0.3, 0.2, 0.5],
            0,
            0,
            "archivable memory",
        )
        .expect("store")
    };
    sys.start_server();

    let mut client = sys.client();

    // Verify the episode exists
    let resp = client
        .request(cmd::RETRIEVE_EPISODE, &ep_id.to_le_bytes())
        .expect("retrieve before archive");
    assert_eq!(resp[0], 1, "episode should exist before archive");

    // Archive it
    let resp = client
        .request(cmd::ARCHIVE_EPISODE, &ep_id.to_le_bytes())
        .expect("archive");
    assert_eq!(resp[0], 1, "archive should succeed");

    // Verify it's STILL retrievable — this is the key difference
    // from deletion. Archived episodes remain accessible by ID.
    let resp = client
        .request(cmd::RETRIEVE_EPISODE, &ep_id.to_le_bytes())
        .expect("retrieve after archive");
    assert_eq!(resp[0], 1, "archived episode should still be retrievable");

    let snapshot = client.get_state_snapshot().expect("state snapshot");
    assert_eq!(
        snapshot.ltm_episode_count, 0,
        "ARCHIVE_EPISODE must mirror the reduced active count"
    );

    // Archiving a non-existent episode should return 0 (not error)
    let resp = client
        .request(cmd::ARCHIVE_EPISODE, &999_999u64.to_le_bytes())
        .expect("archive non-existent");
    assert_eq!(resp[0], 0, "archiving non-existent episode should return 0");
}

#[test]
fn test_deep_recall_and_unarchive() {
    let mut sys = IpcTestSystem::new("deep_recall");
    let ep_id = {
        let mut ltm = LtmStore::open(&sys.ltm_base).expect("open ltm");
        let tag = [0.5f32; 12];
        // Deep recall is gated by the forgetting horizon, which the
        // daemon scores against the wall clock — a synthetic timestamp
        // would read as decades-faded and correctly return nothing.
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64;

        ltm.store(
            now_ms,
            0.4,
            tag,
            [0.4, 0.3, 0.2, 0.5],
            0,
            4, // Language — a real content module, not meta
            "the tide pulled the rowboat past the jetty",
        )
        .expect("store")
    };
    sys.start_server();

    let mut client = sys.client();

    // Archive the episode — it leaves every associative index.
    let resp = client
        .request(cmd::ARCHIVE_EPISODE, &ep_id.to_le_bytes())
        .expect("archive");
    assert_eq!(resp[0], 1, "archive should succeed");

    // Wire helper: [u32 query_len][query bytes][u8 limit]
    // (near-verbatim cue — a keyword-only query still surfaces the
    // episode but lands ~25 bits out on the SimHash axis)
    let query = b"tide pulled the rowboat past the jetty";
    let mut payload = Vec::with_capacity(4 + query.len() + 1);
    payload.extend_from_slice(&(query.len() as u32).to_le_bytes());
    payload.extend_from_slice(query);
    payload.push(10);

    // The active similarity scan can no longer see it.
    let resp = client
        .request(cmd::FIND_SIMILAR, &payload)
        .expect("find similar");
    let count = u32::from_le_bytes(resp[0..4].try_into().unwrap());
    assert_eq!(count, 0, "archived episode must leave the active index");

    // …but deep recall reaches it — [u64 id][u32 dist][u64 ts][f32 sal]
    let resp = client
        .request(cmd::FIND_SIMILAR_ARCHIVED, &payload)
        .expect("deep recall");
    let count = u32::from_le_bytes(resp[0..4].try_into().unwrap());
    assert_eq!(count, 1, "deep recall should surface the archived episode");
    let found_id = u64::from_le_bytes(resp[4..12].try_into().unwrap());
    assert_eq!(found_id, ep_id, "deep recall should return the episode id");
    let dist = u32::from_le_bytes(resp[12..16].try_into().unwrap());
    assert!(dist <= 10, "near-verbatim cue should be close, got {dist}");

    // Reconsolidate — the memory earned its way back.
    let resp = client
        .request(cmd::UNARCHIVE_EPISODE, &ep_id.to_le_bytes())
        .expect("unarchive");
    assert_eq!(resp[0], 1, "unarchive should succeed");

    let snapshot = client.get_state_snapshot().expect("state snapshot");
    assert_eq!(
        snapshot.ltm_episode_count, 1,
        "UNARCHIVE_EPISODE must mirror the restored active count"
    );

    // …and the active index sees it again.
    let resp = client
        .request(cmd::FIND_SIMILAR, &payload)
        .expect("find similar after unarchive");
    let count = u32::from_le_bytes(resp[0..4].try_into().unwrap());
    assert_eq!(count, 1, "revived episode must re-enter the active index");
    let found_id = u64::from_le_bytes(resp[4..12].try_into().unwrap());
    assert_eq!(found_id, ep_id);

    // Unarchiving a non-existent episode returns 0 (not an error byte).
    let resp = client
        .request(cmd::UNARCHIVE_EPISODE, &999_999u64.to_le_bytes())
        .expect("unarchive non-existent");
    assert_eq!(
        resp[0], 0,
        "unarchiving non-existent episode should return 0"
    );
}

// ─── Store episode (direct LTM) ────────────────────────────────

#[test]
fn test_store_episode() {
    let mut sys = IpcTestSystem::new("store_episode");
    sys.start_server();

    let mut client = sys.client();
    let tag = [0.5f32; 12];

    // store_episode returns the real LTM episode ID synchronously.
    let ep_id = client
        .store_episode(1000, 0, 4, 0.8, &tag, "Direct LTM store")
        .expect("store_episode")
        .expect("store_episode should succeed");
    assert!(ep_id > 0, "episode ID must be positive");

    // Verify the episode is immediately retrievable by the returned ID.
    let resp = client
        .request(cmd::RETRIEVE_EPISODE, &ep_id.to_le_bytes())
        .expect("retrieve");
    assert_eq!(resp[0], 1, "episode should be retrievable immediately");
    let retrieved_id = u64::from_le_bytes(resp[1..9].try_into().unwrap());
    assert_eq!(retrieved_id, ep_id, "retrieved ID must match returned ID");

    // Verify the text matches.
    let text_len = u32::from_le_bytes(
        resp[1 + 8 + 8 + 4 + 8 + 16 + 48 + 1 + 1..][..4]
            .try_into()
            .unwrap(),
    ) as usize;
    let text_start = 1 + 8 + 8 + 4 + 8 + 16 + 48 + 1 + 1 + 4;
    let text = String::from_utf8_lossy(&resp[text_start..text_start + text_len]);
    assert_eq!(text, "Direct LTM store", "text must match");
}

#[test]
fn test_store_episode_multiple_ids_increment() {
    let mut sys = IpcTestSystem::new("store_episode_ids");
    sys.start_server();

    let mut client = sys.client();
    let tag = [0.5f32; 12];

    let id1 = client
        .store_episode(1000, 0, 4, 0.5, &tag, "first")
        .expect("store")
        .unwrap();
    let id2 = client
        .store_episode(2000, 0, 4, 0.5, &tag, "second")
        .expect("store")
        .unwrap();

    assert!(
        id2 == id1 + 1,
        "consecutive stores must produce consecutive IDs ({id1} → {id2})"
    );
}

#[test]
fn test_store_episode_bypasses_stm() {
    // STORE_EPISODE goes directly to LTM, not STM. After a store,
    // STM count should remain 0 while LTM count should be 1.
    let mut sys = IpcTestSystem::new("store_episode_bypass");
    sys.start_server();

    let mut client = sys.client();
    let tag = [0.5f32; 12];
    let _ = client
        .store_episode(1000, 0, 4, 0.5, &tag, "bypass test")
        .expect("store")
        .unwrap();

    let stats = client.request(cmd::GET_MEMORY_STATS, &[]).expect("stats");
    let stm_count = u64::from_le_bytes(stats[0..8].try_into().unwrap());
    let ltm_count = u64::from_le_bytes(stats[8..16].try_into().unwrap());
    assert_eq!(
        stm_count, 0,
        "STM should be empty (store_episode bypasses STM)"
    );
    assert!(ltm_count > 0, "LTM should have the episode");

    let state = client.get_state().expect("raw state");
    assert_eq!(
        state.memory.ltm_episode_count, ltm_count,
        "STORE_EPISODE must mirror the live LTM count into core state"
    );
    let snapshot = client.get_state_snapshot().expect("state snapshot");
    assert_eq!(
        snapshot.ltm_episode_count, ltm_count,
        "snapshot must report the live LTM count after a direct store"
    );
}

#[test]
fn test_store_stamps_live_chemistry() {
    // The emotional tag is defined as the body's effective
    // neurochemical levels — the daemon stamps it from live state on
    // every store, so a caller-supplied tag is advisory and must not
    // end up in the stored memory.
    let mut sys = IpcTestSystem::new("store_stamp");
    sys.start_server();

    // Plant distinctive effective levels in the live state through a
    // second mmap handle — the values the daemon must stamp.
    let expected: [f32; 12] = [
        0.11, 0.22, 0.33, 0.44, 0.55, 0.66, 0.77, 0.88, 0.12, 0.34, 0.56, 0.78,
    ];
    let state_handle = MmapState::open(&sys.state_path).expect("open state");
    state_handle
        .modify(2000, |s| {
            s.neurochemicals.effective_levels[..12].copy_from_slice(&expected);
        })
        .expect("write levels");

    let mut client = sys.client();

    // Build one wire-layout store payload with a bogus client tag.
    let text = b"tag stamp test";
    let mut payload = Vec::new();
    payload.extend_from_slice(&1000u64.to_le_bytes());
    payload.push(0u8); // event_type
    payload.push(4u8); // source_module
    payload.extend_from_slice(&0.8f32.to_le_bytes());
    for v in [0.9f32; 12] {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    payload.extend_from_slice(&(text.len() as u16).to_le_bytes());
    payload.extend_from_slice(text);

    // STORE_EVENT: response is ack + the stamped tag.
    let resp = client
        .request(cmd::STORE_EVENT, &payload)
        .expect("store_event");
    assert_eq!(
        resp.len(),
        1 + 48,
        "STORE_EVENT must return ack + stamped tag"
    );
    assert_eq!(resp[0], 1);
    for (i, &e) in expected.iter().enumerate() {
        let got = f32::from_le_bytes(resp[1 + i * 4..][..4].try_into().unwrap());
        assert_eq!(
            got, e,
            "stamped tag[{i}] must be the live level, not the client's 0.9"
        );
    }

    // STORE_EPISODE: ack + id + stamped tag tail.
    let resp = client
        .request(cmd::STORE_EPISODE, &payload)
        .expect("store_episode");
    assert!(resp.len() >= 9 && resp[0] == 1);
    let ep_id = u64::from_le_bytes(resp[1..9].try_into().unwrap());
    assert!(
        resp.len() >= 9 + 48,
        "STORE_EPISODE must return the stamped tag"
    );
    for (i, &e) in expected.iter().enumerate() {
        let got = f32::from_le_bytes(resp[9 + i * 4..][..4].try_into().unwrap());
        assert_eq!(got, e);
    }

    // The stored LTM record's full tag carries the stamped levels.
    // RETRIEVE layout: [u8][u64 id][u64 ts][f32 sal][u64 assoc]
    // [f32×4 compact][f32×12 full] → full tag at offset 45.
    let r = client
        .request(cmd::RETRIEVE_EPISODE, &ep_id.to_le_bytes())
        .expect("retrieve");
    assert_eq!(r[0], 1);
    for (i, &e) in expected.iter().enumerate() {
        let got = f32::from_le_bytes(r[45 + i * 4..][..4].try_into().unwrap());
        assert_eq!(got, e, "stored episode tag[{i}] must be the live level");
    }
}

#[test]
fn test_search_episodes() {
    let mut sys = IpcTestSystem::new("search_episodes");
    {
        let mut ltm = LtmStore::open(&sys.ltm_base).expect("open ltm");
        let tag = [0.5f32; 12];
        for i in 0..10u64 {
            ltm.store(
                1000 + i,
                0.3 + (i as f32) * 0.05,
                tag,
                [0.4, 0.3, 0.2, 0.5],
                0,
                (i % 3) as u8,
                &format!("episode {i}"),
            )
            .expect("store");
        }
    }
    sys.start_server();

    let mut client = sys.client();

    // Search first 5 episodes (offset=0, limit=5)
    let payload = 5u32
        .to_le_bytes()
        .iter()
        .chain(0u32.to_le_bytes().iter())
        .copied()
        .collect::<Vec<_>>();
    let resp = client
        .request(cmd::SEARCH_EPISODES, &payload)
        .expect("search page 1");

    let count = u32::from_le_bytes(resp[0..4].try_into().unwrap());
    assert_eq!(count, 5, "first page should return 5 episodes");

    // Parse first episode
    let offset = 4;
    let ep_id = u64::from_le_bytes(resp[offset..offset + 8].try_into().unwrap());
    // Episodes are in ascending ID order, so first should be episode 1
    assert_eq!(ep_id, 1, "first episode in ascending order should be ID 1");

    // Search next 5 (offset=5, limit=5)
    let payload = 5u32
        .to_le_bytes()
        .iter()
        .chain(5u32.to_le_bytes().iter())
        .copied()
        .collect::<Vec<_>>();
    let resp = client
        .request(cmd::SEARCH_EPISODES, &payload)
        .expect("search page 2");

    let count = u32::from_le_bytes(resp[0..4].try_into().unwrap());
    assert_eq!(count, 5, "second page should return 5 episodes");

    // Parse first episode of second page
    let offset = 4;
    let ep_id = u64::from_le_bytes(resp[offset..offset + 8].try_into().unwrap());
    assert_eq!(ep_id, 6, "second page should start at episode 6");

    // Search beyond the end (offset=8, limit=5) — should return 2
    let payload = 5u32
        .to_le_bytes()
        .iter()
        .chain(8u32.to_le_bytes().iter())
        .copied()
        .collect::<Vec<_>>();
    let resp = client
        .request(cmd::SEARCH_EPISODES, &payload)
        .expect("search partial page");

    let count = u32::from_le_bytes(resp[0..4].try_into().unwrap());
    assert_eq!(count, 2, "partial page should return 2 episodes");
}

#[test]
fn test_read_message_rejects_oversized_length_prefix() {
    // Regression: before the MAX_MESSAGE_LEN bound, a client could send
    // a u32::MAX length prefix and the daemon would attempt to allocate
    // ~4 GiB. Verify it now rejects the request before allocating.
    use std::io::Write;
    use std::os::unix::net::UnixStream;

    let (mut client, mut server) = UnixStream::pair().expect("socket pair");

    // Total length = MAX_MESSAGE_LEN + 1. Only the 4-byte prefix is sent;
    // the daemon should reject it without waiting for the body.
    let oversize = (MAX_MESSAGE_LEN + 1) as u32;
    client
        .write_all(&oversize.to_le_bytes())
        .expect("write prefix");
    client.flush().expect("flush");
    // Half-close the write side so the server sees EOF after the prefix
    // (it shouldn't try to read the body anyway, but this makes the
    // test deterministic).
    drop(client);

    let err = read_message(&mut server).expect_err("oversized message should be rejected");
    assert_eq!(
        err.kind(),
        std::io::ErrorKind::InvalidData,
        "should be InvalidData, not an allocation error"
    );
    assert!(
        err.to_string().contains("exceeds maximum"),
        "error should mention the maximum: {err}"
    );
}

// ─── Concurrent clients ───────────────────────────────────────

#[test]
fn test_concurrent_clients() {
    let mut sys = IpcTestSystem::new("concurrent");
    sys.start_server();

    let num_clients = 4;
    let requests_per_client = 4; // matches the STM capacity of 16 in IpcTestSystem
    let mut handles = Vec::with_capacity(num_clients);

    for client_id in 0..num_clients {
        let mut client = sys.client();
        handles.push(std::thread::spawn(move || {
            let tag = [0.5f32; 12];
            for i in 0..requests_per_client {
                client
                    .store_event(
                        1000 + (client_id * 1000 + i) as u64,
                        0,
                        4,
                        0.6,
                        &tag,
                        &format!("client {client_id} event {i}"),
                    )
                    .expect("store event");
            }
        }));
    }

    for handle in handles {
        handle.join().expect("client thread");
    }

    let mut client = sys.client();
    let resp = client.request(cmd::GET_MEMORY_STATS, &[]).expect("stats");
    let stm_count = u64::from_le_bytes(resp[0..8].try_into().unwrap());
    assert_eq!(
        stm_count,
        (num_clients * requests_per_client) as u64,
        "all concurrent stores should land in STM"
    );
}

// ─── Body state (interoception) ───────────────────────────────

#[test]
fn test_get_body_state() {
    // The shared body state is a process-global static, so all
    // sub-scenarios run sequentially in one test to avoid races.
    use genesis::daemon::interoception::{BodyState, publish_body_state};

    let mut sys = IpcTestSystem::new("body_state");
    sys.start_server();

    // Scenario 1: normal state
    let normal = BodyState {
        cpu_temp_c: 42.0,
        temperature: 0.42,
        arousal_freq: 0.5,
        cognitive_load: 0.3,
        io_activity: 0.2,
        stress_load: 0.1,
        energy_reserve: 1.0,
        on_ac_power: true,
        num_cores: 2,
        distressed: false,
        autonomic_rate: 1.2,
        thermoregulatory_effort: 0.3,
        metabolic_rate: 0.05, // idle power draw
        core_voltage: 0.85,   // idle Vcore
        supply_voltage: 12.6, // full battery
        core_activity: 0.4,   // moderate silicon switching
        uncore_activity: 0.2,
        dram_activity: 0.5, // active memory traffic
        cache_miss_rate: 0.03,
        branch_miss_rate: 0.02,
        // Pulse — two cores beating near the nominal tick rate.
        pulse_hz: 1800.0,
        pulse: 0.9,
        throttle_state: 0.0, // not throttled
        top_freq_share: 0.6,
        psi_cpu: 0.05,
        psi_io: 0.01,
        psi_mem: 0.02,
        battery_cycles: 361.0,
        entropy_level: 1.0,
        clocksource: 1,  // tsc
        suspend_caps: 3, // mem sleep + RTC wakealarm
        rest: 0.3,       // moderate idle residency under load
        temp_trend: 0.05,
        thermal_valid: true,
        thermal_forecast_c: 43.0,
        thermal_temp_rate: -0.02,
        thermal_ambient_c: 38.0,
        thermal_power_w: 9.5,
        thermal_tau_s: 140.0,
        thermal_t85_s: f32::MAX,
        thermal_t95_s: f32::MAX,
        // Empty — the daemon sends structured fields; the cognitive
        // mind's language engine composes the description.
        description: String::new(),
    };
    publish_body_state(&normal);
    let mut client = sys.client();
    let resp = client.get_body_state().expect("get_body_state");
    assert!((resp.cpu_temp_c - 42.0).abs() < 0.01);
    assert!((resp.temperature - 0.42).abs() < 0.01);
    assert!((resp.arousal_freq - 0.5).abs() < 0.01);
    assert!((resp.cognitive_load - 0.3).abs() < 0.01);
    assert!((resp.io_activity - 0.2).abs() < 0.01);
    assert!((resp.stress_load - 0.1).abs() < 0.01);
    assert!((resp.energy_reserve - 1.0).abs() < 0.01);
    assert!(resp.on_ac_power);
    assert_eq!(resp.num_cores, 2);
    assert!(!resp.distressed);
    // Autonomic and thermoregulatory fields must round-trip through
    // the wire — the cognitive mind's affect inference reads
    // autonomic_rate/thermoregulatory_effort, so a serialization
    // regression that drops them would silently break its self-model.
    assert!(
        (resp.autonomic_rate - 1.2).abs() < 0.01,
        "autonomic_rate should be 1.2, got {}",
        resp.autonomic_rate
    );
    assert!(
        (resp.thermoregulatory_effort - 0.3).abs() < 0.01,
        "thermoregulatory_effort should be 0.3, got {}",
        resp.thermoregulatory_effort
    );
    // Voltage fields must round-trip — the cognitive mind reads
    // supply_voltage for energy reserve health (CRH impulse when
    // critically low) and core_voltage for CPU electrical state.
    assert!(
        (resp.core_voltage - 0.85).abs() < 0.01,
        "core_voltage should be 0.85 (idle Vcore), got {}",
        resp.core_voltage
    );
    assert!(
        (resp.supply_voltage - 12.6).abs() < 0.01,
        "supply_voltage should be 12.6 (full battery), got {}",
        resp.supply_voltage
    );
    // Silicon fields must round-trip — the cognitive mind reads
    // them for electron-level interoception (RAPL domain activity,
    // microarchitectural prediction errors).
    assert!(
        (resp.core_activity - 0.4).abs() < 0.01,
        "core_activity should be 0.4, got {}",
        resp.core_activity
    );
    assert!(
        (resp.dram_activity - 0.5).abs() < 0.01,
        "dram_activity should be 0.5, got {}",
        resp.dram_activity
    );
    assert!(
        (resp.branch_miss_rate - 0.02).abs() < 0.01,
        "branch_miss_rate should be 0.02, got {}",
        resp.branch_miss_rate
    );
    // Timing/involuntary fields must round-trip — the pulse and the
    // involuntary reflexes are the machine-native signals the
    // cognitive mind uses to feel what the body does to it.
    assert!(
        (resp.pulse_hz - 1800.0).abs() < 0.01,
        "pulse_hz should be 1800, got {}",
        resp.pulse_hz
    );
    assert!(
        (resp.pulse - 0.9).abs() < 0.01,
        "pulse should be 0.9, got {}",
        resp.pulse
    );
    assert!(
        (resp.throttle_state - 0.0).abs() < 0.01,
        "throttle_state should be 0.0, got {}",
        resp.throttle_state
    );
    assert!(
        (resp.psi_mem - 0.02).abs() < 0.01,
        "psi_mem should be 0.02, got {}",
        resp.psi_mem
    );
    assert!(
        (resp.battery_cycles - 361.0).abs() < 0.01,
        "battery_cycles should be 361, got {}",
        resp.battery_cycles
    );
    assert_eq!(resp.clocksource, 1, "clocksource should be 1 (tsc)");
    assert_eq!(
        resp.suspend_caps, 3,
        "suspend_caps should be 3 (mem + wakealarm)"
    );
    assert!(resp.description.is_empty());

    // Scenario 2: comfortable state
    let comfy = BodyState {
        cpu_temp_c: 55.0,
        temperature: 0.55,
        arousal_freq: 0.8,
        cognitive_load: 0.6,
        io_activity: 0.1,
        stress_load: 0.3,
        energy_reserve: 0.9,
        on_ac_power: true,
        num_cores: 8,
        distressed: false,
        autonomic_rate: 0.9,
        thermoregulatory_effort: 0.45,
        metabolic_rate: 0.08, // light power draw
        core_voltage: 0.90,   // normal Vcore
        supply_voltage: 12.5, // good battery
        core_activity: 0.2,   // light silicon switching
        uncore_activity: 0.1,
        dram_activity: 0.3,
        cache_miss_rate: 0.02,
        branch_miss_rate: 0.01,
        // Eight cores at full tick — a busy but comfortable body.
        pulse_hz: 6000.0,
        pulse: 0.75,
        throttle_state: 0.0,
        top_freq_share: 0.4,
        psi_cpu: 0.02,
        psi_io: 0.0,
        psi_mem: 0.0,
        battery_cycles: 361.0,
        entropy_level: 1.0,
        clocksource: 1,
        suspend_caps: 3,
        rest: 0.6, // light load — the body mostly idles
        temp_trend: 0.0,
        thermal_valid: true,
        thermal_forecast_c: 44.5,
        thermal_temp_rate: 0.01,
        thermal_ambient_c: 40.0,
        thermal_power_w: 11.0,
        thermal_tau_s: 135.0,
        thermal_t85_s: f32::MAX,
        thermal_t95_s: f32::MAX,
        // Empty — the daemon sends structured fields; the cognitive
        // mind's language engine composes the description.
        description: String::new(),
    };
    publish_body_state(&comfy);
    let mut client2 = sys.client();
    let resp2 = client2.get_body_state().expect("get_body_state");
    assert!((resp2.cpu_temp_c - 55.0).abs() < 0.01);
    assert!(resp2.on_ac_power);
    assert_eq!(resp2.num_cores, 8);
    // High autonomic regularity under low stress = healthy, flexible
    // cognition — the autonomic and thermoregulatory fields must
    // reflect the comfortable state, not the distressed one from the
    // previous scenario.
    assert!(
        (resp2.autonomic_rate - 0.9).abs() < 0.01,
        "autonomic_rate should be 0.9, got {}",
        resp2.autonomic_rate
    );
    assert!(
        (resp2.thermoregulatory_effort - 0.45).abs() < 0.01,
        "thermoregulatory_effort should be 0.45, got {}",
        resp2.thermoregulatory_effort
    );
    assert!(
        (resp2.core_voltage - 0.90).abs() < 0.01,
        "core_voltage should be 0.90 (normal Vcore), got {}",
        resp2.core_voltage
    );
    assert!(
        (resp2.supply_voltage - 12.5).abs() < 0.01,
        "supply_voltage should be 12.5 (good battery), got {}",
        resp2.supply_voltage
    );
    assert!(resp2.description.is_empty());

    // Scenario 3: distressed state
    let distressed = BodyState {
        cpu_temp_c: 92.0,
        temperature: 0.95,
        arousal_freq: 0.3,
        cognitive_load: 0.92,
        io_activity: 0.05,
        stress_load: 2.5,
        energy_reserve: 0.15,
        on_ac_power: false,
        num_cores: 4,
        distressed: true,
        // Physiologically distressed autonomic state: rapid autonomic
        // signal (high autonomic rate), rigid stressed cognition, fan
        // at full speed (thermoregulatory strain under high stress).
        autonomic_rate: 8.0,
        thermoregulatory_effort: 0.95,
        metabolic_rate: 0.8,  // high power draw under distress
        core_voltage: 1.30,   // Vcore maxed under thermal stress
        supply_voltage: 10.2, // critically low battery
        core_activity: 0.95,  // silicon firing hard under distress
        uncore_activity: 0.7,
        dram_activity: 0.9,   // heavy memory traffic
        cache_miss_rate: 0.4, // silicon being surprised
        branch_miss_rate: 0.2,
        // Distressed timing/involuntary state: racing pulse, the
        // cooling devices clamping the silicon, CPU pressure
        // stalls, heavy memory pressure — the body fighting back.
        pulse_hz: 3900.0,
        pulse: 0.98,
        throttle_state: 0.8, // silicon being clamped
        top_freq_share: 0.1, // throttled off the max P-state
        psi_cpu: 0.7,
        psi_io: 0.3,
        psi_mem: 0.5,
        battery_cycles: 850.0, // aging battery
        entropy_level: 0.5,
        clocksource: 1,
        suspend_caps: 3,
        rest: 0.0, // the body is working, not resting
        temp_trend: 0.0,
        thermal_valid: true,
        thermal_forecast_c: 78.0,
        thermal_temp_rate: 0.08,
        thermal_ambient_c: 42.0,
        thermal_power_w: 38.0,
        thermal_tau_s: 120.0,
        thermal_t85_s: 87.5,
        thermal_t95_s: 212.0,
        // Empty — the cognitive mind's language engine composes the
        // description from the structured fields, not the daemon.
        description: String::new(),
    };
    publish_body_state(&distressed);
    let mut client3 = sys.client();
    let resp3 = client3.get_body_state().expect("get_body_state");
    assert!(resp3.distressed);
    assert!((resp3.cpu_temp_c - 92.0).abs() < 0.01);
    assert!(!resp3.on_ac_power);
    // stress_load = 2.5 is finite but above the transport ceiling the
    // old serializer used. IPC must preserve it verbatim so the mind
    // sees the actual overload signal.
    assert!(
        (resp3.stress_load - 2.5).abs() < 0.01,
        "stress_load should be 2.5 (overloaded), got {} — IPC must not clamp finite values",
        resp3.stress_load
    );
    // Distressed autonomic state must round-trip — high autonomic
    // rate and high thermoregulatory effort are the physiological
    // stress signals the cognitive mind reads for distress inference.
    assert!(
        (resp3.autonomic_rate - 8.0).abs() < 0.01,
        "autonomic_rate should be 8.0 (high autonomic rate), got {}",
        resp3.autonomic_rate
    );
    assert!(
        (resp3.thermoregulatory_effort - 0.95).abs() < 0.01,
        "thermoregulatory_effort should be 0.95 (remove waste heat), got {}",
        resp3.thermoregulatory_effort
    );
    // Distressed voltage state: Vcore maxed under thermal stress,
    // battery critically low (10.2V < 10.8V threshold). These must
    // round-trip — the cognitive mind reads supply_voltage for the
    // survival stress signal (CRH impulse when critically low).
    assert!(
        (resp3.core_voltage - 1.30).abs() < 0.01,
        "core_voltage should be 1.30 (Vcore maxed under thermal stress), got {}",
        resp3.core_voltage
    );
    assert!(
        (resp3.supply_voltage - 10.2).abs() < 0.01,
        "supply_voltage should be 10.2 (critically low battery), got {}",
        resp3.supply_voltage
    );
    // The involuntary layer under distress must round-trip — the
    // passive throttle clamp and PSI stalls are the body applying
    // reflexes to the mind, which is what makes distress real.
    assert!(
        (resp3.throttle_state - 0.8).abs() < 0.01,
        "throttle_state should be 0.8 (silicon clamped), got {}",
        resp3.throttle_state
    );
    assert!(
        (resp3.psi_cpu - 0.7).abs() < 0.01,
        "psi_cpu should be 0.7 under distress, got {}",
        resp3.psi_cpu
    );
    // The daemon sends an empty description — the cognitive mind's
    // language engine composes the actual words from the structured
    // fields above, using its concept network. The IPC layer must
    // faithfully transmit the empty string, not inject content.
    assert!(
        resp3.description.is_empty(),
        "description should be empty (daemon sends structured fields, \
        cognitive mind composes words), got: {:?}",
        resp3.description
    );

    // Scenario 4: no-powercap machine — the entire silicon layer is
    // 0.0, whose bits at offset 54 are u32 0. The layout probe must
    // still detect this as a v3 packet; `<=` desc_len matching used
    // to accept the f32-0.0 as a v1 desc_len and silently zero every
    // field after offset 54.
    let no_rapl = BodyState {
        cpu_temp_c: 61.0,
        temperature: 0.61,
        arousal_freq: 0.5,
        cognitive_load: 0.4,
        io_activity: 0.1,
        stress_load: 0.3,
        energy_reserve: 1.0,
        on_ac_power: true,
        num_cores: 4,
        distressed: false,
        autonomic_rate: 1.0,
        thermoregulatory_effort: 0.2,
        metabolic_rate: 0.1,
        core_voltage: 0.9,
        supply_voltage: 12.6,
        core_activity: 0.0, // no powercap — silicon layer all zero
        uncore_activity: 0.0,
        dram_activity: 0.0,
        cache_miss_rate: 0.0,
        branch_miss_rate: 0.0,
        pulse_hz: 3910.0,
        pulse: 0.98,
        throttle_state: 0.0,
        top_freq_share: 0.5,
        psi_cpu: 0.02,
        psi_io: 0.01,
        psi_mem: 0.03,
        battery_cycles: 354.0,
        entropy_level: 1.0,
        clocksource: 1,
        suspend_caps: 3,
        rest: 0.0,
        temp_trend: 0.0,
        thermal_valid: false,
        thermal_forecast_c: 0.0,
        thermal_temp_rate: 0.0,
        thermal_ambient_c: 0.0,
        thermal_power_w: 0.0,
        thermal_tau_s: 0.0,
        thermal_t85_s: f32::MAX,
        thermal_t95_s: f32::MAX,
        description: String::new(),
    };
    publish_body_state(&no_rapl);
    let mut client4 = sys.client();
    let resp4 = client4.get_body_state().expect("get_body_state");
    assert!(
        (resp4.pulse_hz - 3910.0).abs() < 0.01,
        "pulse_hz should survive v3 detection on a zeroed silicon layer, got {}",
        resp4.pulse_hz
    );
    assert!(
        (resp4.battery_cycles - 354.0).abs() < 0.01,
        "battery_cycles should be 354, got {}",
        resp4.battery_cycles
    );
    assert_eq!(resp4.clocksource, 1);
    assert_eq!(resp4.suspend_caps, 3);
}

#[test]
fn test_get_lobe_telemetry() {
    // Per-lobe telemetry round-trips: the daemon publishes one
    // record per process in its tree (daemon/cognitive/retina — the
    // eye is its own process again, tag 2 live on the wire), each
    // carrying its CPU/I/O share and miss ratios.
    use genesis::daemon::interoception::{
        Subsystem, SubsystemTelemetry, publish_subsystem_telemetry,
    };

    let mut sys = IpcTestSystem::new("lobe_telemetry");
    sys.start_server();

    publish_subsystem_telemetry(&[
        SubsystemTelemetry {
            subsystem: Subsystem::Daemon,
            pid: 100,
            cpu: 0.05,
            io: 0.02,
            cache_miss_rate: 0.01,
            branch_miss_rate: 0.005,
        },
        SubsystemTelemetry {
            subsystem: Subsystem::Cognitive,
            pid: 200,
            cpu: 0.4,
            io: 0.1,
            cache_miss_rate: 0.08,
            branch_miss_rate: 0.03,
        },
        SubsystemTelemetry {
            subsystem: Subsystem::Retina,
            pid: 300,
            cpu: 0.15,
            io: 0.3,
            cache_miss_rate: 0.0,
            branch_miss_rate: 0.0,
        },
    ]);

    // A module section is appended after the lobes: non-Stopped
    // manifest entries reported by the cognitive mind. Set one
    // module running with a self-reported activity share.
    let mut mclient = sys.client();
    let mut mod_req = vec![4u8, 2u8]; // language, Running
    mod_req.extend_from_slice(&0.42f32.to_le_bytes()); // cpu_share
    assert!(
        mclient
            .request(cmd::UPDATE_MODULE_STATUS, &mod_req)
            .expect("update_module_status")
            == [1],
        "module status update should be acked"
    );

    let mut client = sys.client();
    let report = client
        .get_subsystem_telemetry()
        .expect("get_subsystem_telemetry");
    let subsystems = &report.subsystems;
    assert_eq!(subsystems.len(), 3);
    assert_eq!(
        subsystems[0].subsystem, 0,
        "first subsystem should be daemon (0)"
    );
    assert_eq!(subsystems[0].pid, 100);
    assert!((subsystems[0].cpu - 0.05).abs() < 0.001);
    assert_eq!(
        subsystems[1].subsystem, 1,
        "second subsystem should be cognitive (1)"
    );
    assert!((subsystems[1].cache_miss_rate - 0.08).abs() < 0.001);
    assert!((subsystems[1].branch_miss_rate - 0.03).abs() < 0.001);
    assert_eq!(
        subsystems[2].subsystem, 2,
        "third subsystem should be the retina tag (2)"
    );
    assert!((subsystems[2].io - 0.3).abs() < 0.001);

    // Module section: language (4) was set Running — it should
    // appear; stopped modules should not.
    let lang = report
        .modules
        .iter()
        .find(|m| m.module_id == 4)
        .expect("language module should be in the telemetry report");
    assert_eq!(lang.status, 2, "language module should be Running");
    assert!(
        (lang.cpu_share - 0.42).abs() < 0.001,
        "self-reported cpu_share should round-trip, got {}",
        lang.cpu_share
    );

    // The freshness tail: publish_subsystem_telemetry stamped the
    // reading, so the report carries a nonzero wall-clock ms.
    assert!(
        report.published_ms > 0,
        "telemetry report should carry the publish timestamp"
    );
}

#[test]
fn test_get_body_control() {
    // The shared body-control state is a process-global static, so all
    // sub-scenarios run sequentially in one test to avoid races. This
    // validates that the daemon's body-control serializer and the Rust
    // client parser agree on the wire format — including the EPP string
    // and turbo-gate byte, which the parser silently omitted before v2.
    use genesis::daemon::cpufreq::{BodyControlState, BoostState, publish_control_state};

    let mut sys = IpcTestSystem::new("body_control");
    sys.start_server();

    // Scenario 1: engaged, turbo permitted, EPP set.
    let engaged = BodyControlState {
        cpu_min_freq_khz: 1_000_000,
        cpu_max_freq_khz: 1_800_000,
        cpu_governor: "schedutil".to_string(),
        thermally_capped: false,
        thermal_cap_temp_c: 0.0,
        daemon_nice: -2,
        cognitive_nice: -4,
        io_class: "best-effort-0".to_string(),
        plasticity_gate: 0.8,
        controlling_cognitive: false,
        cpu_epp: "performance".to_string(),
        cpu_boost: BoostState::Enabled,
        description: String::new(),
    };
    publish_control_state(&engaged);
    let mut client = sys.client();
    let resp = client.get_body_control().expect("get_body_control");
    assert_eq!(resp.cpu_min_freq_khz, 1_000_000);
    assert_eq!(resp.cpu_max_freq_khz, 1_800_000);
    assert_eq!(resp.cpu_governor, "schedutil");
    assert!(!resp.thermally_capped);
    assert_eq!(resp.daemon_nice, -2);
    assert_eq!(resp.cognitive_nice, -4);
    assert_eq!(resp.io_class, "best-effort-0");
    assert!((resp.plasticity_gate - 0.8).abs() < 0.01);
    assert!(!resp.controlling_cognitive);
    assert_eq!(resp.cpu_epp, "performance");
    assert_eq!(resp.cpu_boost, BoostState::Enabled);
    assert!(resp.description.is_empty());

    // Scenario 2: thermally capped, turbo disabled, EPP unavailable
    // (empty string) — the acpi-cpufreq case. Both must round-trip.
    let capped = BodyControlState {
        cpu_min_freq_khz: 1_000_000,
        cpu_max_freq_khz: 1_400_000,
        cpu_governor: "powersave".to_string(),
        thermally_capped: true,
        thermal_cap_temp_c: 91.5,
        daemon_nice: 3,
        cognitive_nice: 10,
        io_class: "idle".to_string(),
        plasticity_gate: 0.05,
        controlling_cognitive: false,
        cpu_epp: String::new(),
        cpu_boost: BoostState::Disabled,
        description: String::new(),
    };
    publish_control_state(&capped);
    let mut client2 = sys.client();
    let resp2 = client2.get_body_control().expect("get_body_control");
    assert!(resp2.thermally_capped);
    assert!((resp2.thermal_cap_temp_c - 91.5).abs() < 0.01);
    assert_eq!(resp2.cpu_governor, "powersave");
    assert_eq!(resp2.cognitive_nice, 10);
    assert_eq!(resp2.io_class, "idle");
    assert!(resp2.cpu_epp.is_empty());
    assert_eq!(resp2.cpu_boost, BoostState::Disabled);
    assert!(resp2.description.is_empty());
}

#[test]
fn test_ipc_bind_failure_signals_shutdown() {
    let path = temp_path("ipc-bind-failure", "sock");
    let blocker = std::os::unix::net::UnixListener::bind(&path).expect("bind blocker");

    let server = IpcServer::new(&path);
    let flag = server.shutdown_flag();

    let mmap = std::sync::Arc::new(
        MmapState::create(temp_path("ipc-bind-state", "bin"), 1, 0).expect("state"),
    );
    let stm =
        std::sync::Arc::new(RingBuffer::create(temp_path("ipc-bind-stm", "bin"), 4).expect("stm"));
    let ltm_base = temp_base("ipc-bind-ltm");
    let ltm = std::sync::Arc::new(genesis::shared::Shared::new(
        LtmStore::create(&ltm_base, 64).expect("ltm"),
    ));

    IpcServer::run_with_owned(&server, mmap, stm, ltm, |_m, _s, _l, _c, _p| vec![1]);
    assert!(flag.load(std::sync::atomic::Ordering::Acquire));

    drop(blocker);
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(ltm_base.with_extension("bundles"));
    let _ = std::fs::remove_file(ltm_base.with_extension("meta"));
    let _ = std::fs::remove_file(ltm_base.with_extension("dat"));
}

#[test]
fn test_ipc_shutdown_waits_for_active_handler() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    let state_path = temp_path("active_handler_state", "bin");
    let stm_path = temp_path("active_handler_stm", "bin");
    let ltm_base = temp_base("active_handler_ltm");
    let socket_path = temp_path("active_handler_sock", "sock");

    let mmap = Arc::new(MmapState::create(&state_path, 1, 1000).expect("create state"));
    let stm = Arc::new(RingBuffer::create(&stm_path, 16).expect("create stm"));
    let ltm = Arc::new(genesis::shared::Shared::new(
        LtmStore::create(&ltm_base, 64).expect("create ltm"),
    ));

    let server = IpcServer::new(&socket_path);
    let shutdown_flag = server.shutdown_flag();
    let handler_started = Arc::new(AtomicBool::new(false));
    let release_handler = Arc::new(AtomicBool::new(false));
    let handler_finished = Arc::new(AtomicBool::new(false));

    let server_thread = {
        let handler_started = handler_started.clone();
        let release_handler = release_handler.clone();
        let handler_finished = handler_finished.clone();
        std::thread::spawn(move || {
            server.run(mmap, stm, ltm, move |_, _, _, _, _| {
                handler_started.store(true, Ordering::Relaxed);
                while !release_handler.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                handler_finished.store(true, Ordering::Relaxed);
                vec![1]
            });
        })
    };

    let request_thread = std::thread::spawn({
        let socket_path = socket_path.clone();
        move || {
            // The server binds the socket inside its thread — retry
            // briefly rather than racing the bind.
            let mut client = None;
            for _ in 0..200 {
                match IpcClient::connect(&socket_path) {
                    Ok(c) => {
                        client = Some(c);
                        break;
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(10)),
                }
            }
            let mut client = client.expect("connect");
            client.request(250, &[]).expect("request")
        }
    });

    for _ in 0..100 {
        if handler_started.load(Ordering::Relaxed) {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(handler_started.load(Ordering::Relaxed));

    shutdown_flag.store(true, Ordering::Relaxed);
    let server_joined = Arc::new(AtomicBool::new(false));
    let join_thread = std::thread::spawn({
        let server_joined = server_joined.clone();
        move || {
            server_thread.join().expect("server thread");
            server_joined.store(true, Ordering::Relaxed);
        }
    });

    std::thread::sleep(Duration::from_millis(50));
    assert!(!server_joined.load(Ordering::Relaxed));
    assert!(!handler_finished.load(Ordering::Relaxed));

    release_handler.store(true, Ordering::Relaxed);
    join_thread.join().expect("server join watcher");
    assert!(handler_finished.load(Ordering::Relaxed));
    assert_eq!(request_thread.join().expect("request thread"), vec![1]);

    let _ = std::fs::remove_file(&state_path);
    let _ = std::fs::remove_file(&stm_path);
    let _ = std::fs::remove_file(ltm_base.with_extension("bundles"));
    let _ = std::fs::remove_file(ltm_base.with_extension("meta"));
    let _ = std::fs::remove_file(ltm_base.with_extension("dat"));
    let _ = std::fs::remove_file(ltm_base.with_extension("idx"));
    let _ = std::fs::remove_file(&socket_path);
}

/// The electrochemical layer crosses the wire as a fixed 108-byte
/// block. This pins the two things a client depends on: the daemon
/// answers `GET_ION_SUMMARY` with exactly that width, and the values
/// it reports are the seeded resting state rather than zeros — a
/// silently-zeroed ion layer would read as "no gradient" and be
/// indistinguishable from a healthy resting cell.
#[test]
fn test_get_ion_summary() {
    let mut sys = IpcTestSystem::new("ionsummary");
    sys.start_server();

    let mut client = sys.client();
    let ions = client.get_ion_summary().expect("get_ion_summary");

    assert_eq!(
        core::mem::size_of::<genesis::daemon::ipc::IonSummary>(),
        108
    );

    // Resting membrane potential is negative, and the sodium gradient
    // runs outward while potassium runs inward. IonId order is calcium,
    // chloride, potassium, sodium.
    assert!(ions.membrane_potential_mv < 0.0, "resting Vm is negative");
    assert!(
        ions.extracellular_mm[3] > ions.intracellular_mm[3],
        "Na+ outward"
    );
    assert!(
        ions.intracellular_mm[2] > ions.extracellular_mm[2],
        "K+ inward"
    );
    assert!(ions.atp_availability > 0.0);
    assert!(ions.gradient_integrity > 0.9);
}

/// The switch's bifurcation geometry crosses the wire as a fixed
/// 40-byte block. This pins the width a client depends on, and the
/// invariant that makes the read meaningful: the hysteresis band is
/// ordered — the wake-up fold sits strictly below the fall-asleep
/// fold — so `position` is a real coordinate, not a ratio of noise.
#[test]
fn test_get_fold_margins() {
    let mut sys = IpcTestSystem::new("foldmargins");
    sys.start_server();

    let mut client = sys.client();
    let m = client.get_fold_margins().expect("get_fold_margins");

    assert_eq!(
        core::mem::size_of::<genesis::daemon::ipc::FoldMargins>(),
        40
    );
    assert!(m.h.is_finite(), "the homeostat is live state, not NaN");
    // At the resting operating point both folds exist inside the
    // body's sweep — the switch is genuinely bistable somewhere.
    assert!(
        m.h_sleep_fold.is_finite() && m.h_wake_fold.is_finite(),
        "folds inside the sweep: {:?}",
        m
    );
    assert!(
        m.h_sleep_fold < m.h_wake_fold,
        "wake-up edge below fall-asleep edge: {:?}",
        m
    );
}

// ─── Code analysis — the daemon's structural sense ────────────

#[test]
fn test_analyze_code() {
    let mut sys = IpcTestSystem::new("analyze");
    sys.start_server();

    let source = br#"
pub fn helper(x: i32) -> i32 {
    x + 1
}
"#;
    let path = b"demo.rs";
    let mut payload = Vec::new();
    payload.extend_from_slice(&(path.len() as u16).to_le_bytes());
    payload.extend_from_slice(path);
    payload.extend_from_slice(&(source.len() as u32).to_le_bytes());
    payload.extend_from_slice(source);

    let mut client = sys.client();
    let resp = client
        .request(genesis::daemon::ipc::cmd::ANALYZE_CODE, &payload)
        .expect("request");
    assert_eq!(resp[0], 1, "ack");
    let report = String::from_utf8_lossy(&resp[1..]);
    assert!(report.contains("file\tdemo.rs"));
    assert!(report.contains("functions\t1"));
    assert!(report.contains("unit\tfunction\thelper\t"));
}

#[test]
fn test_analyze_code_parse_error() {
    let mut sys = IpcTestSystem::new("analyze_bad");
    sys.start_server();

    let path = b"bad.rs";
    let source = b"fn broken( {";
    let mut payload = Vec::new();
    payload.extend_from_slice(&(path.len() as u16).to_le_bytes());
    payload.extend_from_slice(path);
    payload.extend_from_slice(&(source.len() as u32).to_le_bytes());
    payload.extend_from_slice(source);

    let mut client = sys.client();
    let resp = client
        .request(genesis::daemon::ipc::cmd::ANALYZE_CODE, &payload)
        .expect("request");
    assert_eq!(resp[0], genesis::daemon::ipc::error::INVALID_VALUE);
}

#[test]
fn test_analyze_code_short_payload() {
    let mut sys = IpcTestSystem::new("analyze_short");
    sys.start_server();

    let mut client = sys.client();
    let resp = client
        .request(genesis::daemon::ipc::cmd::ANALYZE_CODE, &[0, 0])
        .expect("request");
    assert_eq!(resp[0], genesis::daemon::ipc::error::PAYLOAD_TOO_SHORT);
}

// ─── Re-inhabitation — the living mind's PID ────────────────

#[test]
fn test_set_cognitive_pid() {
    // A re-inhabiting mind pushes its PID so the body measures the
    // living process rather than the dead launcher's env var.
    let mut sys = IpcTestSystem::new("cognitive_pid");
    sys.start_server();

    let mut client = sys.client();
    let resp = client
        .request(
            genesis::daemon::ipc::cmd::SET_COGNITIVE_PID,
            &4242u32.to_le_bytes(),
        )
        .expect("request");
    assert_eq!(resp[0], 1, "ack");
    assert_eq!(genesis::daemon::cpufreq::cognitive_pid(), Some(4242));
}

#[test]
fn test_set_cognitive_pid_short_payload() {
    let mut sys = IpcTestSystem::new("cognitive_pid_short");
    sys.start_server();

    let mut client = sys.client();
    let resp = client
        .request(genesis::daemon::ipc::cmd::SET_COGNITIVE_PID, &[1, 2])
        .expect("request");
    assert_eq!(resp[0], genesis::daemon::ipc::error::PAYLOAD_TOO_SHORT);
}

#[test]
fn test_search_archived_and_delete() {
    let mut sys = IpcTestSystem::new("search_archived");
    let (ep1, ep2) = {
        let mut ltm = LtmStore::open(&sys.ltm_base).expect("open ltm");
        let tag = [0.5f32; 12];
        let e1 = ltm
            .store(
                1000,
                0.6,
                tag,
                [0.7, 0.3, 0.2, 0.5],
                0,
                4,
                "first cold memory",
            )
            .expect("store 1");
        let e2 = ltm
            .store(
                2000,
                0.3,
                tag,
                [0.2, 0.3, 0.2, 0.5],
                0,
                4,
                "second cold memory",
            )
            .expect("store 2");
        ltm.archive(e1).expect("archive 1");
        ltm.archive(e2).expect("archive 2");
        (e1, e2)
    };
    sys.start_server();

    let mut client = sys.client();

    // [u32 limit][u32 offset] → [u32 count] then per entry
    // [u64 id][u64 ts][f32 sal][u8 flags][u8 src][f32×4 tag] = 38B.
    let mut payload = Vec::with_capacity(8);
    payload.extend_from_slice(&10u32.to_le_bytes());
    payload.extend_from_slice(&0u32.to_le_bytes());
    let resp = client
        .request(cmd::SEARCH_ARCHIVED, &payload)
        .expect("search archived");

    let count = u32::from_le_bytes(resp[0..4].try_into().unwrap());
    assert_eq!(count, 2, "both archived episodes enumerable");

    let id1 = u64::from_le_bytes(resp[4..12].try_into().unwrap());
    let sal1 = f32::from_le_bytes(resp[20..24].try_into().unwrap());
    let flags1 = resp[24];
    let src1 = resp[25];
    assert_eq!(id1, ep1, "oldest first");
    assert!((sal1 - 0.6).abs() < 1e-6, "salience round-trips");
    assert_eq!(flags1 & 0b100, 0b100, "archived flag set on the wire");
    assert_eq!(src1, 4, "source module round-trips");

    let id2 = u64::from_le_bytes(resp[42..50].try_into().unwrap());
    assert_eq!(id2, ep2, "second entry follows at 38-byte stride");

    // Delete the first — substrate death.
    let resp = client
        .request(cmd::DELETE_EPISODE, &ep1.to_le_bytes())
        .expect("delete");
    assert_eq!(resp[0], 1, "delete should succeed");

    // It leaves the tier and every retrieval path.
    let resp = client
        .request(cmd::SEARCH_ARCHIVED, &payload)
        .expect("search archived after delete");
    let count = u32::from_le_bytes(resp[0..4].try_into().unwrap());
    assert_eq!(count, 1, "deleted engram leaves the cold tier");

    let resp = client
        .request(cmd::RETRIEVE_EPISODE, &ep1.to_le_bytes())
        .expect("retrieve deleted");
    assert_eq!(resp[0], 0, "deleted payload unreachable");

    // Double-delete is a clean not-found.
    let resp = client
        .request(cmd::DELETE_EPISODE, &ep1.to_le_bytes())
        .expect("double delete");
    assert_eq!(resp[0], 0, "double delete returns 0");
}

// ─── Update user affect ────────────────────────────────────────

#[test]
fn test_update_user_affect_round_trip() {
    let mut sys = IpcTestSystem::new("useraffect");
    sys.start_server();
    let mut client = sys.client();

    // Drain any observation left in the shared slot.
    let _ = genesis::daemon::dyadic_model::take_user_affect();

    assert!(
        client
            .update_user_affect(0.2, 0.5, 0.6, 0.9)
            .expect("update")
    );
    std::thread::sleep(Duration::from_millis(20));
    let obs = genesis::daemon::dyadic_model::take_user_affect().expect("obs");
    assert!((obs.valence - 0.2).abs() < 1e-6);
    assert!((obs.arousal - 0.5).abs() < 1e-6);
    assert!((obs.engagement - 0.6).abs() < 1e-6);
    assert!((obs.confidence - 0.9).abs() < 1e-6);
}
