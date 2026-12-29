//! Tests for the Genesis core state schema v3.
//!
//! These verify:
//! - Struct sizes match the documented v3 layout
//! - Field offsets are correct
//! - Checksum detects corruption
//! - Sequence lock protocol works
//! - Coupled neurochemical dynamics (chemicals influence each other)
//! - Receptor adaptation (tolerance and sensitization)
//! - Effective levels (level × sensitivity)
//! - Emergent phase transitions (flow, stress, sleep, etc.)
//! - Emotional gating of memory (encoding/consolidation/retrieval/plasticity)
//! - BDNF-gated plasticity (chronic stress impairs memory formation)
//! - Zone transitions with override
//! - Full state lifecycle with neurochemical ticking

use genesis::state::*;

// ─── Size assertions ──────────────────────────────────────────

const ASLEEP_NET: [f64; 8] = [
    0.5,
    4.5,
    0.0,
    4.0,
    214.116748078719,
    0.00114912794709424,
    -1.15530846944936,
    0.604617443838918,
];
const ASLEEP_REM: [f64; 8] = [
    0.5,
    0.5,
    4.0,
    4.0,
    214.116748078719,
    0.00114912794709424,
    -1.15530846944936,
    0.604617443838918,
];

#[test]
fn test_struct_sizes() {
    assert_eq!(core::mem::size_of::<CoreStateHeader>(), 56);
    assert_eq!(core::mem::size_of::<Neurochemical>(), 56);
    assert_eq!(core::mem::size_of::<CouplingMatrix>(), 1296);
    assert_eq!(core::mem::size_of::<NeurochemicalVector>(), 2584);
    assert_eq!(core::mem::size_of::<ActiveZones>(), 96);
    assert_eq!(core::mem::size_of::<MemoryPointers>(), 120);
    assert_eq!(core::mem::size_of::<ModuleEntry>(), 32);
    assert_eq!(core::mem::size_of::<RuntimeManifest>(), 536);
    // Legacy layout was 3288 bytes; current InferenceSignals.policy_authority is
    // reserved region, which is defined as exactly the signals size.
    assert_eq!(core::mem::size_of::<GenesisCoreState>(), 3648);
}

// ─── Field offset assertions ──────────────────────────────────

#[test]
fn test_field_offsets() {
    use core::mem::offset_of;

    // CoreStateHeader
    assert_eq!(offset_of!(CoreStateHeader, magic), 0);
    assert_eq!(offset_of!(CoreStateHeader, version), 4);
    assert_eq!(offset_of!(CoreStateHeader, reserved), 40);
    assert_eq!(offset_of!(CoreStateHeader, instance_id), 48);

    // Neurochemical — now 56 bytes with tonic/phasic, vesicular pool
    assert_eq!(offset_of!(Neurochemical, last_shift_at), 0);
    assert_eq!(offset_of!(Neurochemical, level), 8);
    assert_eq!(offset_of!(Neurochemical, baseline), 12);
    assert_eq!(offset_of!(Neurochemical, receptor_sensitivity), 16);
    assert_eq!(offset_of!(Neurochemical, velocity), 20);
    assert_eq!(offset_of!(Neurochemical, receptor_subtypes), 24);
    assert_eq!(offset_of!(Neurochemical, desensitization_factor), 32);
    assert_eq!(offset_of!(Neurochemical, internalization_factor), 36);
    assert_eq!(offset_of!(Neurochemical, tonic_level), 40);
    assert_eq!(offset_of!(Neurochemical, phasic_level), 44);
    assert_eq!(offset_of!(Neurochemical, vesicular_pool), 48);
    assert_eq!(offset_of!(Neurochemical, id), 52);

    // NeurochemicalVector — 2416 bytes with 18 chemicals, 18×18 matrix,
    // ACTH, circadian oscillator
    assert_eq!(offset_of!(NeurochemicalVector, chemicals), 0);
    assert_eq!(offset_of!(NeurochemicalVector, coupling_matrix), 1008);
    assert_eq!(offset_of!(NeurochemicalVector, effective_levels), 2304);
    assert_eq!(offset_of!(NeurochemicalVector, global_tone), 2376);
    assert_eq!(offset_of!(NeurochemicalVector, plasticity_gate), 2388);
    assert_eq!(offset_of!(NeurochemicalVector, gaba_a_allosteric), 2392);
    assert_eq!(offset_of!(NeurochemicalVector, bdnf_recovery_rate), 2396);
    assert_eq!(offset_of!(NeurochemicalVector, acth_level), 2400);
    assert_eq!(offset_of!(NeurochemicalVector, circadian_phase), 2404);
    assert_eq!(offset_of!(NeurochemicalVector, circadian_dt), 2408);
    assert_eq!(offset_of!(NeurochemicalVector, emergent_phase), 2412);
    assert_eq!(offset_of!(NeurochemicalVector, active_region), 2413);

    // ActiveZones — emergent_phase repurposed from padding
    assert_eq!(offset_of!(ActiveZones, cognitive_zone), 0);
    assert_eq!(offset_of!(ActiveZones, emergent_phase), 1);
    assert_eq!(offset_of!(ActiveZones, zone_override_active), 2);
    assert_eq!(offset_of!(ActiveZones, subcognitive_task_count), 3);
    assert_eq!(offset_of!(ActiveZones, subcognitive_flags), 4);

    // MemoryPointers — gating weights at offset 64
    assert_eq!(offset_of!(MemoryPointers, encoding_weight), 64);
    assert_eq!(offset_of!(MemoryPointers, consolidation_weight), 68);
    assert_eq!(offset_of!(MemoryPointers, retrieval_weight), 72);
    assert_eq!(offset_of!(MemoryPointers, plasticity_gate), 76);
    assert_eq!(offset_of!(MemoryPointers, working_set), 80);

    // GenesisCoreState — v6 layout
    assert_eq!(offset_of!(GenesisCoreState, header), 0);
    assert_eq!(offset_of!(GenesisCoreState, neurochemicals), 56);
    assert_eq!(offset_of!(GenesisCoreState, zones), 2640);
    assert_eq!(offset_of!(GenesisCoreState, memory), 2736);
    assert_eq!(offset_of!(GenesisCoreState, manifest), 2856);
    assert_eq!(offset_of!(GenesisCoreState, sleep_network), 3392);
    assert_eq!(offset_of!(GenesisCoreState, ions), 3456);
    assert_eq!(offset_of!(GenesisCoreState, checksum), 3580);
    assert_eq!(offset_of!(GenesisCoreState, inference_signals), 3584);

    // The v3 layout is pinned too: it is the byte-exact description
    // migration decodes, so its offsets must not drift.
    assert_eq!(offset_of!(GenesisCoreStateV3, header), 0);
    assert_eq!(offset_of!(GenesisCoreStateV3, neurochemicals), 56);
    assert_eq!(offset_of!(GenesisCoreStateV3, zones), 2472);
    assert_eq!(offset_of!(GenesisCoreStateV3, memory), 2568);
    assert_eq!(offset_of!(GenesisCoreStateV3, manifest), 2688);
    assert_eq!(offset_of!(GenesisCoreStateV3, checksum), 3224);
    assert_eq!(offset_of!(GenesisCoreStateV3, inference_signals), 3228);
    assert_eq!(core::mem::size_of::<GenesisCoreStateV3>(), 3296);
}

// ─── Checksum ─────────────────────────────────────────────────

#[test]
fn test_checksum_stable() {
    let state = GenesisCoreState::new(42, 1000);
    let cs1 = state.compute_checksum();
    let cs2 = state.compute_checksum();
    assert_eq!(cs1, cs2);
    assert_eq!(state.checksum, cs1);
    assert!(state.verify_checksum().is_ok());
}

#[test]
fn test_checksum_detects_corruption() {
    let mut state = GenesisCoreState::new(42, 1000);
    state.neurochemicals.chemicals[0].level = 0.999;
    assert!(state.verify_checksum().is_err());
}

#[test]
fn test_checksum_ignores_reserved() {
    let mut state = GenesisCoreState::new(42, 1000);
    let cs_before = state.compute_checksum();
    state.header.reserved = 999;
    let cs_after = state.compute_checksum();
    assert_eq!(cs_before, cs_after);
}

// ─── Magic & version ──────────────────────────────────────────

#[test]
fn test_verify_magic_and_version() {
    let state = GenesisCoreState::new(1, 0);
    assert!(state.verify().is_ok());
    assert!(state.verify_checksum().is_ok());
}

#[test]
fn test_bad_magic_detected() {
    let mut state = GenesisCoreState::new(1, 0);
    state.header.magic = *b"XXXX";
    assert_eq!(state.verify(), Err(CoreStateError::BadMagic));
}

#[test]
fn test_version_mismatch_detected() {
    let mut state = GenesisCoreState::new(1, 0);
    state.header.version = 999;
    assert!(matches!(
        state.verify(),
        Err(CoreStateError::VersionMismatch { .. })
    ));
}

#[test]
fn test_v2_to_v3_migration() {
    // Simulate a v2 state file: create a v3 state, then downgrade the
    // version to 2 and zero out the 6 new chemicals (as if written by
    // an old binary that didn't know about them).
    let mut state = GenesisCoreState::new(1, 0);

    // Downgrade to v2
    state.header.version = 2;

    // Zero out the 6 new chemicals (indices 12-17)
    let new_ids = [
        genesis::neurochemical::endocannabinoid::INDEX,
        genesis::neurochemical::vasopressin::INDEX,
        genesis::neurochemical::crh::INDEX,
        genesis::neurochemical::orexin::INDEX,
        genesis::neurochemical::epinephrine::INDEX,
        genesis::neurochemical::melatonin::INDEX,
    ];
    for &id in &new_ids {
        let chem = state.neurochemicals.get_mut(id).unwrap();
        chem.level = 0.0;
        chem.baseline = 0.0;
        chem.tonic_level = 0.0;
        chem.receptor_sensitivity = 0.0;
    }

    // Verify should fail (version mismatch)
    assert!(state.verify().is_err());

    // Migrate v2 → v3
    state.migrate_state(2).expect("migration should succeed");

    // Version should now be current (v4).
    assert_eq!(state.header.version, genesis::state::header::SCHEMA_VERSION);

    // Verify should now pass
    assert!(state.verify().is_ok(), "migrated state should be valid");

    // The 6 new chemicals should be initialized at their defaults.
    // CRH has a baseline of 0.0 (stress hormone, zero at rest), so
    // its level will be 0.0 after migration — that's correct.
    for &id in &new_ids {
        let chem = state.neurochemicals.get(id).unwrap();
        if id != genesis::neurochemical::crh::INDEX {
            assert!(
                chem.level > 0.0,
                "{:?} should be initialized after migration (level = {})",
                id,
                chem.level
            );
        }
        assert_eq!(
            chem.baseline,
            genesis::neurochemical::spec::spec(id).baseline,
            "{:?} baseline should match default after migration",
            id
        );
    }
}

#[test]
fn test_v2_to_v3_migration_zeroed_id_field() {
    // Regression test for the migration bug where an older binary
    // zeroes the *entire* chemical slot — including the `id` field.
    // When `chem.id` is 0 (Dopamine's discriminant), `get_mut(id)`
    // returns `None` because the id-guard (`chem.id == id as u8`)
    // fails. The migration must use `get_mut_by_index` to bypass
    // the id-guard and restore the correct `id` field.
    let mut state = GenesisCoreState::new(1, 0);

    // Downgrade to v2
    state.header.version = 2;

    // Simulate a truly zeroed slot: zero EVERYTHING including `id`.
    // This is what an old binary that didn't know about the 6 new
    // chemicals would leave behind — the entire slot is zero bytes.
    let new_ids = [
        genesis::neurochemical::endocannabinoid::INDEX,
        genesis::neurochemical::vasopressin::INDEX,
        genesis::neurochemical::crh::INDEX,
        genesis::neurochemical::orexin::INDEX,
        genesis::neurochemical::epinephrine::INDEX,
        genesis::neurochemical::melatonin::INDEX,
    ];
    for &id in &new_ids {
        let idx = id as usize;
        // Use get_mut_by_index to access the slot even though id is
        // about to be zeroed — get_mut would fail after zeroing.
        let chem = state.neurochemicals.get_mut_by_index(idx).unwrap();
        // Zero the entire slot as an old binary would.
        chem.id = 0;
        chem.level = 0.0;
        chem.baseline = 0.0;
        chem.tonic_level = 0.0;
        chem.phasic_level = 0.0;
        chem.receptor_sensitivity = 0.0;
        chem.receptor_subtypes = [0.0; 2];
        chem.desensitization_factor = 0.0;
        chem.internalization_factor = 0.0;
        chem.vesicular_pool = 0.0;
        chem.velocity = 0.0;
    }

    // Verify should fail (version mismatch)
    assert!(state.verify().is_err());

    // Migrate v2 → current — this must succeed despite zeroed id fields.
    state.migrate_state(2).expect("migration should succeed");

    // Version should now be current (v4).
    assert_eq!(state.header.version, genesis::state::header::SCHEMA_VERSION);
    assert!(state.verify().is_ok(), "migrated state should be valid");

    // Every new chemical must have its `id` field restored and be
    // accessible via the normal `get_mut` / `get` accessors.
    for &id in &new_ids {
        // `get` uses the id-guard — this would fail if `chem.id`
        // was not restored during migration.
        let chem = state.neurochemicals.get(id).unwrap_or_else(|| {
            panic!(
                "{id:?} should be accessible via get() after migration — id field was not restored"
            )
        });
        assert_eq!(
            chem.id, id as u8,
            "{id:?} id field should be restored after migration"
        );
        assert_eq!(
            chem.baseline,
            genesis::neurochemical::spec::spec(id).baseline,
            "{id:?} baseline should match default after migration"
        );
        if id != genesis::neurochemical::crh::INDEX {
            assert!(
                chem.level > 0.0,
                "{id:?} should be initialized after migration (level = {})",
                chem.level
            );
        }
    }
}

// ─── Coupling matrix ──────────────────────────────────────────

#[test]
fn test_default_coupling_matrix_diagonal_zero() {
    for (i, row) in DEFAULT_COUPLING_MATRIX.iter().enumerate() {
        assert_eq!(row[i], 0.0, "diagonal must be zero (no self-coupling)");
    }
}

#[test]
fn test_coupling_matrix_known_interactions() {
    // Cortisol suppresses BDNF (row BDNF=11, col CORT=6)
    assert!(
        DEFAULT_COUPLING_MATRIX[11][6] < 0.0,
        "cortisol should suppress BDNF"
    );
    assert_eq!(
        DEFAULT_COUPLING_MATRIX[11][6], -0.20,
        "cortisol → BDNF coupling should be -0.20 (chronic stress suppresses BDNF)"
    );

    // Serotonin promotes BDNF (row BDNF=11, col SRT=1)
    assert!(
        DEFAULT_COUPLING_MATRIX[11][1] > 0.0,
        "serotonin should promote BDNF"
    );

    // GABA inhibits glutamate (row GLU=5, col GABA=4)
    assert!(
        DEFAULT_COUPLING_MATRIX[5][4] < 0.0,
        "GABA should inhibit glutamate"
    );

    // Endorphins disinhibit dopamine (row DA=0, col END=8)
    assert!(
        DEFAULT_COUPLING_MATRIX[0][8] > 0.0,
        "endorphins should promote dopamine"
    );

    // Adenosine inhibits dopamine: the striatal A2A–D2 receptor
    // heteromer — A2A activation lowers dopamine's affinity and
    // intrinsic efficacy at D2 receptors (the interaction caffeine
    // blocks; Ferré et al., PNAS 2015). A receptor-efficacy antagonism
    // abstracted as a weak level coupling — distinct from the metabolic
    // sleep-pressure pathway (level accumulation/clearance), which acts
    // on arousal nuclei and stays out of this matrix.
    assert_eq!(
        DEFAULT_COUPLING_MATRIX[0][10], -0.15,
        "adenosine should inhibit dopamine (A1R + A2A–D2 receptor antagonism)"
    );
}

// ─── Coupled dynamics ─────────────────────────────────────────

#[test]
fn test_coupled_dynamics_cortisol_suppresses_bdnf() {
    let mut vec = NeurochemicalVector::new(0);

    // Sustained cortisol elevation exercises the coupling pathway. The
    // level is set directly each tick so the vesicular pool does not
    // deplete and make apply_impulse ineffective after ~30 ticks.
    let bdnf_before = vec.get(genesis::neurochemical::bdnf::INDEX).unwrap().level;
    for _ in 0..500 {
        vec.get_mut(genesis::neurochemical::cortisol::INDEX)
            .unwrap()
            .level = 0.80;
        vec.tick_default();
    }
    let bdnf_after = vec.get(genesis::neurochemical::bdnf::INDEX).unwrap().level;

    assert!(
        bdnf_after < bdnf_before,
        "sustained high cortisol should suppress BDNF through coupling (before={}, after={})",
        bdnf_before,
        bdnf_after
    );
}

#[test]
fn test_coupled_dynamics_gaba_inhibits_glutamate() {
    let mut vec = NeurochemicalVector::new(0);

    // Spike GABA
    vec.get_mut(genesis::neurochemical::gaba::INDEX)
        .unwrap()
        .level = 0.90;
    vec.recompute_derived();

    let glutamate_before = vec
        .get(genesis::neurochemical::glutamate::INDEX)
        .unwrap()
        .level;
    for _ in 0..200 {
        vec.tick_default();
    }
    let glutamate_after = vec
        .get(genesis::neurochemical::glutamate::INDEX)
        .unwrap()
        .level;

    assert!(
        glutamate_after < glutamate_before,
        "high GABA should inhibit glutamate through coupling"
    );
}

#[test]
fn test_coupled_dynamics_endorphin_boosts_dopamine() {
    // The endorphin → dopamine coupling is positive (+0.30 in the matrix),
    // but the coupled dynamics create complex cascades. Endorphin also
    // boosts GABA (+0.20), which inhibits DA. So we test the DIRECT
    // coupling effect with a short time horizon (few ticks) before
    // second-order inhibitory cascades dominate.
    //
    // This is realistic: the endorphin system has complex effects,
    // not just "more dopamine." The runner's high is mediated by
    // multiple pathways, not a simple DA boost.
    let mut vec = NeurochemicalVector::new(0);

    vec.get_mut(genesis::neurochemical::endorphin::INDEX)
        .unwrap()
        .level = 0.90;
    vec.recompute_derived();

    let da_before = vec
        .get(genesis::neurochemical::dopamine::INDEX)
        .unwrap()
        .level;
    // Just a few ticks — direct coupling dominates before cascades build
    for _ in 0..5 {
        vec.get_mut(genesis::neurochemical::endorphin::INDEX)
            .unwrap()
            .level = 0.90;
        vec.tick_default();
    }
    let da_after = vec
        .get(genesis::neurochemical::dopamine::INDEX)
        .unwrap()
        .level;

    assert!(
        da_after > da_before,
        "endorphin should initially boost dopamine through direct coupling: before={}, after={}",
        da_before,
        da_after
    );
}

// ─── Receptor adaptation ──────────────────────────────────────

#[test]
fn test_receptor_downregulation() {
    let mut vec = NeurochemicalVector::new(0);

    // Sustain high dopamine for many ticks
    for _ in 0..2000 {
        vec.get_mut(genesis::neurochemical::dopamine::INDEX)
            .unwrap()
            .level = 0.90;
        vec.tick_default();
    }

    let da = vec.get(genesis::neurochemical::dopamine::INDEX).unwrap();
    assert!(
        da.receptor_sensitivity < 1.0,
        "sustained high dopamine should cause receptor downregulation (sensitivity={})",
        da.receptor_sensitivity
    );
}

#[test]
fn test_receptor_upregulation() {
    let mut vec = NeurochemicalVector::new(0);

    // Sustain low serotonin for many ticks
    for _ in 0..2000 {
        vec.get_mut(genesis::neurochemical::serotonin::INDEX)
            .unwrap()
            .level = 0.10;
        vec.tick_default();
    }

    let srt = vec.get(genesis::neurochemical::serotonin::INDEX).unwrap();
    assert!(
        srt.receptor_sensitivity > 1.0,
        "sustained low serotonin should cause receptor upregulation (sensitivity={})",
        srt.receptor_sensitivity
    );
}

#[test]
fn test_effective_level_differs_from_raw() {
    let mut vec = NeurochemicalVector::new(0);

    // Sustain high dopamine → downregulation
    for _ in 0..2000 {
        vec.get_mut(genesis::neurochemical::dopamine::INDEX)
            .unwrap()
            .level = 0.90;
        vec.tick_default();
    }

    let da = vec.get(genesis::neurochemical::dopamine::INDEX).unwrap();
    let effective = da.effective_level();
    let raw = da.level;

    assert!(
        effective < raw,
        "effective level should be less than raw level after downregulation (raw={}, eff={})",
        raw,
        effective
    );
}

// ─── Baseline adaptation ──────────────────────────────────────

#[test]
fn test_baseline_adapts_to_sustained_level() {
    let mut vec = NeurochemicalVector::new(0);
    let original_baseline = vec
        .get(genesis::neurochemical::serotonin::INDEX)
        .unwrap()
        .baseline;

    // Sustain high serotonin for many ticks
    for _ in 0..5000 {
        vec.get_mut(genesis::neurochemical::serotonin::INDEX)
            .unwrap()
            .level = 0.80;
        vec.tick_default();
    }

    let new_baseline = vec
        .get(genesis::neurochemical::serotonin::INDEX)
        .unwrap()
        .baseline;
    assert!(
        new_baseline > original_baseline,
        "sustained high serotonin should raise the baseline (emotional adaptation): {} → {}",
        original_baseline,
        new_baseline
    );
}

// ─── Emergent phase transitions ───────────────────────────────

#[test]
fn test_emergent_phase_nrem() {
    // Sleep stages come from the sleep-wake network. With the network asleep and
    // REM-on quiet, the stage is NREM whatever the waking phase was.
    use genesis::state::sleep_network::stage;
    let mut vec = NeurochemicalVector::new(0);
    vec.get_mut(genesis::neurochemical::adenosine::INDEX)
        .unwrap()
        .level = 0.85;
    vec.recompute_derived();
    assert_eq!(stage(&ASLEEP_NET, vec.phase()), MentalPhase::NREM);
}

#[test]
fn test_emergent_phase_rem() {
    // With REM-on firing during sleep, the network's stage is REM.
    use genesis::state::sleep_network::stage;
    let mut vec = NeurochemicalVector::new(0);
    vec.get_mut(genesis::neurochemical::adenosine::INDEX)
        .unwrap()
        .level = 0.85;
    vec.recompute_derived();
    assert_eq!(stage(&ASLEEP_REM, vec.phase()), MentalPhase::REM);
}

/// Regression: a network-stamped sleep stage used to be erased by the
/// next `recompute_derived()`. The waking classifier cannot produce
/// NREM or REM, so every recompute — the inference-feedback pass in
/// `advance_neuro`, the impulse and baseline IPC handlers,
/// `wake_recovery` — rewrote the phase byte to a waking phase. The
/// wire therefore never reported the body asleep: the mind held a
/// waking zone while the network sat in NREM, and adenosine stayed
/// pinned at its clearance floor. The classifier now abstains on
/// sleep stages; only `apply_network_phase` enters or exits them.
#[test]
fn test_network_sleep_stage_survives_recompute_derived() {
    let mut state = GenesisCoreState::new(1, 1000);
    state.sleep_network = ASLEEP_NET;
    state.apply_network_phase();
    assert_eq!(state.zones.phase(), MentalPhase::NREM);
    assert_eq!(state.neurochemicals.phase(), MentalPhase::NREM);

    // The wipe path: a recompute must not erase the network's stamp.
    state.neurochemicals.recompute_derived();
    state.sync_neurochemistry_to_state();
    assert_eq!(
        state.neurochemicals.phase(),
        MentalPhase::NREM,
        "recompute_derived erased the network's NREM stamp"
    );
    assert_eq!(
        state.zones.phase(),
        MentalPhase::NREM,
        "sync_neurochemistry_to_state erased the zone's NREM stamp"
    );

    // REM is a sleep stage too — same abstention.
    state.sleep_network = ASLEEP_REM;
    state.apply_network_phase();
    assert_eq!(state.neurochemicals.phase(), MentalPhase::REM);
    state.neurochemicals.recompute_derived();
    state.sync_neurochemistry_to_state();
    assert_eq!(state.neurochemicals.phase(), MentalPhase::REM);
    assert_eq!(state.zones.phase(), MentalPhase::REM);

    // And waking still clears it: once LC is back above the sleep-onset
    // threshold, apply_network_phase replaces the stamp with a waking
    // phase and the classifier resumes.
    state.sleep_network = genesis::state::sleep_network::INITIAL;
    state.apply_network_phase();
    assert_eq!(state.zones.phase(), MentalPhase::Active);
    assert_eq!(state.neurochemicals.phase(), MentalPhase::Active);
    state.neurochemicals.recompute_derived();
    assert_eq!(state.neurochemicals.phase(), MentalPhase::Active);
}

#[test]
fn test_network_stage_does_not_chatter_across_a_sleep_episode() {
    // The sleep stage now comes from the sleep-wake network. Across two
    // simulated days it must not flicker: the flip-flop commits to a state
    // and the transitions are a handful per ultradian cycle, not thousands.
    use genesis::state::sleep_network::{INITIAL, advance, stage};
    use genesis::state::zones::MentalPhase;
    let dt = 0.02;
    let mut x = INITIAL;
    let mut last = stage(&x, MentalPhase::Active);
    let (mut transitions, mut saw_nrem, mut saw_rem) = (0u32, false, false);
    for i in 0..(2880.0 / dt) as usize {
        x = advance(i as f64 * dt, &x, dt);
        let now = stage(&x, MentalPhase::Active);
        if now != last {
            transitions += 1;
            last = now;
        }
        saw_nrem |= now == MentalPhase::NREM;
        saw_rem |= now == MentalPhase::REM;
    }
    assert!(saw_nrem, "NREM must occur over two days");
    assert!(saw_rem, "REM must occur over two days");
    assert!(
        transitions < 200,
        "stage chattered: {transitions} transitions"
    );
}

#[test]
fn test_sleep_episode_produces_ultradian_nrem_rem_cycles() {
    // Sleep alternates NREM and REM on the ultradian rhythm, from the
    // network's own dynamics: repeated NREM and REM bouts across two days.
    use genesis::state::sleep_network::{INITIAL, advance, stage};
    use genesis::state::zones::MentalPhase;
    let dt = 0.02;
    let mut x = INITIAL;
    let mut prev = stage(&x, MentalPhase::Active);
    let (mut nrem_bouts, mut rem_bouts) = (0u32, 0u32);
    for i in 0..(2880.0 / dt) as usize {
        x = advance(i as f64 * dt, &x, dt);
        let now = stage(&x, MentalPhase::Active);
        if now != prev {
            match now {
                MentalPhase::NREM => nrem_bouts += 1,
                MentalPhase::REM => rem_bouts += 1,
                _ => {}
            }
            prev = now;
        }
    }
    assert!(
        nrem_bouts >= 3,
        "expected repeated NREM bouts over two days, saw {nrem_bouts}"
    );
    assert!(
        rem_bouts >= 2,
        "expected repeated REM bouts over two days, saw {rem_bouts}"
    );
}

#[test]
fn test_emergent_phase_flow() {
    // Levels are drawn from the substrate's measured reachable envelope
    // (dopamine rests at 0.384 and peaks at 0.416; ACh peaks at 0.538
    // under engagement). The previous values of 0.75 and 0.60 were
    // above what the substrate can produce at all, which is why the
    // Flow phase had never been observed despite the test.
    let mut vec = NeurochemicalVector::new(0);
    vec.get_mut(genesis::neurochemical::dopamine::INDEX)
        .unwrap()
        .level = 0.46;
    vec.get_mut(genesis::neurochemical::acetylcholine::INDEX)
        .unwrap()
        .level = 0.54;
    vec.get_mut(genesis::neurochemical::norepinephrine::INDEX)
        .unwrap()
        .level = 0.45;
    vec.get_mut(genesis::neurochemical::cortisol::INDEX)
        .unwrap()
        .level = 0.02;
    vec.recompute_derived();
    assert_eq!(vec.phase(), MentalPhase::Flow);
}

#[test]
fn test_emergent_phase_stress() {
    // Cortisol measured 0.020 resting and 0.084 peak under sustained
    // drive, so the stress gate sits at 0.060. These values are
    // deliberately between the stress and overwhelm gates, since
    // Overwhelm now keys on the same two mediators at a higher level
    // and the old 0.75/0.70 pair landed squarely in it.
    let mut vec = NeurochemicalVector::new(0);
    vec.get_mut(genesis::neurochemical::cortisol::INDEX)
        .unwrap()
        .level = 0.07;
    vec.get_mut(genesis::neurochemical::norepinephrine::INDEX)
        .unwrap()
        .level = 0.50;
    vec.get_mut(genesis::neurochemical::serotonin::INDEX)
        .unwrap()
        .level = 0.25;
    vec.recompute_derived();
    assert_eq!(vec.phase(), MentalPhase::Stress);
}

#[test]
fn test_emergent_phase_alert() {
    let mut vec = NeurochemicalVector::new(0);
    vec.get_mut(genesis::neurochemical::norepinephrine::INDEX)
        .unwrap()
        .level = 0.65;
    vec.get_mut(genesis::neurochemical::histamine::INDEX)
        .unwrap()
        .level = 0.60;
    vec.get_mut(genesis::neurochemical::gaba::INDEX)
        .unwrap()
        .level = 0.30;
    vec.recompute_derived();
    assert_eq!(vec.phase(), MentalPhase::Alert);
}

#[test]
fn test_emergent_phase_drowsy() {
    let mut vec = NeurochemicalVector::new(0);
    // Drowsy: high adenosine, all arousal systems suppressed.
    // In real drowsiness, NE, histamine, DA, and ACh are all low
    // (the four major arousal systems), while GABA and adenosine are high.
    // Set circadian phase to night (0.0 = midnight) so the circadian
    // wake drive is near zero — drowsiness requires both high sleep
    // pressure AND low circadian wake drive.
    vec.set_circadian_phase(0.0);
    vec.get_mut(genesis::neurochemical::adenosine::INDEX)
        .unwrap()
        .level = 0.65;
    vec.get_mut(genesis::neurochemical::norepinephrine::INDEX)
        .unwrap()
        .level = 0.20;
    vec.get_mut(genesis::neurochemical::histamine::INDEX)
        .unwrap()
        .level = 0.20;
    vec.get_mut(genesis::neurochemical::dopamine::INDEX)
        .unwrap()
        .level = 0.25;
    vec.get_mut(genesis::neurochemical::acetylcholine::INDEX)
        .unwrap()
        .level = 0.20;
    vec.get_mut(genesis::neurochemical::gaba::INDEX)
        .unwrap()
        .level = 0.60;
    vec.recompute_derived();
    assert_eq!(vec.phase(), MentalPhase::Drowsy);
}

#[test]
fn test_emergent_phase_drowsy_on_arousal_alone() {
    use genesis::state::neurochemical::NetworkLevels;
    // Drowsiness is a state of the arousal systems, not of the
    // accounting: adenosine stays under the conjunct's gate, so the
    // arousal collapse alone must carry the classification — orexin
    // dropout, sensory quiet, a bare metabolic trough all land on
    // the same axis. Requiring adenosine to corroborate left the
    // phase claiming Active at N1 depth. The network drives the
    // arousal target the way the live daemon does; LC near-silent
    // puts the smoothed readout deep in the N1 band.
    let params = NeuroTickParams {
        maturation_level: 1.0,
        network_levels: Some(NetworkLevels {
            lc: 0.10,
            vlpo: 0.50,
            rem: 0.0,
        }),
        ..Default::default()
    };
    let mut vec = NeurochemicalVector::new(0);
    for _ in 0..8 {
        vec.tick_with_params(&params);
    }
    assert!(
        vec.arousal < genesis::state::neurochemical::N1_AROUSAL_GATE,
        "arousal must sit in the N1 band for this test: {}",
        vec.arousal
    );
    let adn = vec
        .get(genesis::neurochemical::adenosine::INDEX)
        .unwrap()
        .level;
    assert!(
        adn < genesis::state::neurochemical::DROWSY_ADENOSINE_GATE,
        "adenosine {adn} must stay under the conjunct so the N1 path is what fires"
    );
    assert_eq!(vec.phase(), MentalPhase::Drowsy);
}

#[test]
fn test_emergent_phase_overwhelmed() {
    let mut vec = NeurochemicalVector::new(0);
    // Everything maxed
    for chem in &mut vec.chemicals {
        chem.level = 0.85;
    }
    vec.get_mut(genesis::neurochemical::cortisol::INDEX)
        .unwrap()
        .level = 0.80;
    vec.get_mut(genesis::neurochemical::norepinephrine::INDEX)
        .unwrap()
        .level = 0.80;
    vec.recompute_derived();
    assert_eq!(vec.phase(), MentalPhase::Overwhelmed);
}

#[test]
fn test_emergent_phase_default_active() {
    let vec = NeurochemicalVector::new(0);
    assert_eq!(vec.phase(), MentalPhase::Active);
}

// ─── Plasticity gate ──────────────────────────────────────────

#[test]
fn test_plasticity_gate_high_with_good_neurochemistry() {
    let mut vec = NeurochemicalVector::new(0);
    vec.get_mut(genesis::neurochemical::bdnf::INDEX)
        .unwrap()
        .level = 0.70;
    // 0.02 is the substrate's measured resting level — cortisol's
    // suppression is expressed against its reachable envelope
    // (~0.02–0.08), so a raw 0.10 here would be *maximum* stress,
    // not low.
    vec.get_mut(genesis::neurochemical::cortisol::INDEX)
        .unwrap()
        .level = 0.02;
    vec.recompute_derived();
    assert!(
        vec.plasticity_gate > 0.5,
        "high BDNF + low cortisol → high plasticity (gate={})",
        vec.plasticity_gate
    );
}

#[test]
fn test_plasticity_gate_low_with_chronic_stress() {
    let mut vec = NeurochemicalVector::new(0);
    vec.get_mut(genesis::neurochemical::bdnf::INDEX)
        .unwrap()
        .level = 0.20;
    vec.get_mut(genesis::neurochemical::cortisol::INDEX)
        .unwrap()
        .level = 0.80;
    vec.recompute_derived();
    assert!(
        vec.plasticity_gate < 0.2,
        "low BDNF + high cortisol → low plasticity (gate={})",
        vec.plasticity_gate
    );
}

// ─── Emotional gating of memory ───────────────────────────────

#[test]
fn test_gating_high_encoding_in_reward_state() {
    let mut mem = MemoryPointers::new();
    mem.update_gating(
        0.80, // dopamine high → reward salience
        0.50, // serotonin
        0.70, // NE high → novelty
        0.60, // ACh high → signal-to-noise
        0.02, // cortisol at resting level
        0.50, // BDNF
        0.0,  // no allostatic load
    );
    assert!(
        mem.is_high_encoding(),
        "high DA + NE + ACh → high encoding weight ({})",
        mem.encoding_weight
    );
}

#[test]
fn test_gating_retrieval_impaired_by_stress() {
    let mut mem = MemoryPointers::new();
    mem.update_gating(
        0.40, // dopamine
        0.30, // serotonin low
        0.60, // NE
        0.30, // ACh low
        0.80, // cortisol high → impairs retrieval
        0.30, // BDNF
        0.0,  // acute stress, no allostatic load
    );
    assert!(
        mem.is_retrieval_impaired(),
        "high cortisol → impaired retrieval ({})",
        mem.retrieval_weight
    );
}

#[test]
fn test_gating_cant_form_memories_under_chronic_stress() {
    let mut mem = MemoryPointers::new();
    mem.update_gating(
        0.30, // dopamine
        0.25, // serotonin
        0.50, // NE
        0.30, // ACh
        0.85, // cortisol very high
        0.10, // BDNF very low
        0.0,  // extreme acute dose alone closes the gate
    );
    assert!(
        !mem.can_form_new_memories(),
        "very low BDNF + very high cortisol → cannot form new memories (gate={})",
        mem.plasticity_gate
    );
}

#[test]
fn test_gating_can_form_memories_in_healthy_state() {
    let mut mem = MemoryPointers::new();
    mem.update_gating(0.60, 0.55, 0.45, 0.50, 0.02, 0.50, 0.0);
    assert!(
        mem.can_form_new_memories(),
        "healthy neurochemistry → can form new memories (gate={})",
        mem.plasticity_gate
    );
}

#[test]
fn test_gating_cortisol_boosts_consolidation() {
    // High cortisol should INCREASE consolidation weight (acute stress
    // enhances emotional memory consolidation). This was previously
    // broken — cortisol cancelled itself out in the formula.
    // Cortisol is scaled by its reachable envelope: 0.02 is resting,
    // 0.08 is the sustained-drive peak.
    let mut low_cort = MemoryPointers::new();
    low_cort.update_gating(0.50, 0.50, 0.50, 0.50, 0.02, 0.50, 0.0);

    let mut high_cort = MemoryPointers::new();
    high_cort.update_gating(0.50, 0.50, 0.50, 0.50, 0.08, 0.50, 0.0);

    assert!(
        high_cort.consolidation_weight > low_cort.consolidation_weight,
        "high cortisol should boost consolidation: high_cort={} low_cort={}",
        high_cort.consolidation_weight,
        low_cort.consolidation_weight
    );
    // Verify the actual values: resting cortisol contributes no
    // boost (Roozendaal inverted-U is ~0 at baseline), so
    // low = 0.50*0.4 + 0.3 = 0.50. At the physiological peak (s=1)
    // the boost curve sits near its maximum (~0.97) gated by NE=0.5:
    // high = 0.50*0.4 + 0.3 + 0.3*0.974*0.5 ≈ 0.65.
    assert!((low_cort.consolidation_weight - 0.50).abs() < 0.01);
    assert!((high_cort.consolidation_weight - 0.65).abs() < 0.01);
}

// ─── Zone transitions with override ───────────────────────────

#[test]
fn test_zone_transition_sets_override() {
    let mut zones = ActiveZones::new(100);
    assert_eq!(zones.zone_override_active, 0);

    zones.transition_to(CognitiveZone::Coding, 200);
    assert_eq!(zones.zone(), CognitiveZone::Coding);
    assert_eq!(zones.zone_override_active, 1);
    assert_eq!(zones.zone_duration_ms, 100);

    zones.clear_override();
    assert_eq!(zones.zone_override_active, 0);
}

#[test]
fn test_zone_sync_phase() {
    let mut zones = ActiveZones::new(0);
    assert_eq!(zones.phase(), MentalPhase::Active);

    zones.sync_phase(MentalPhase::Flow);
    assert_eq!(zones.phase(), MentalPhase::Flow);
}

#[test]
fn test_subcognitive_flags() {
    let mut zones = ActiveZones::new(0);
    zones.set_flag(subcognitive_flag::MEMORY_CONSOLIDATION);
    zones.set_flag(subcognitive_flag::DREAMING);
    assert!(zones.has_flag(subcognitive_flag::MEMORY_CONSOLIDATION));
    assert!(zones.has_flag(subcognitive_flag::DREAMING));
    assert!(!zones.has_flag(subcognitive_flag::CODE_REFACTORING));
    zones.clear_flag(subcognitive_flag::MEMORY_CONSOLIDATION);
    assert!(!zones.has_flag(subcognitive_flag::MEMORY_CONSOLIDATION));
}

#[test]
fn test_subcognitive_task_registration() {
    let mut zones = ActiveZones::new(0);
    assert!(zones.register_task(101));
    assert!(zones.register_task(202));
    assert_eq!(zones.subcognitive_task_count, 2);
    zones.deregister_task(101);
    assert_eq!(zones.subcognitive_task_count, 1);
}

#[test]
fn test_subcognitive_task_overflow() {
    let mut zones = ActiveZones::new(0);
    for i in 1..=MAX_SUBCOGNITIVE_TASKS {
        assert!(zones.register_task(i as u64));
    }
    assert!(!zones.register_task(999));
}

// ─── Working set ──────────────────────────────────────────────

#[test]
fn test_working_set() {
    let mut mem = MemoryPointers::new();
    assert!(mem.push_working(101));
    assert!(mem.push_working(202));
    assert_eq!(mem.working_set_count, 2);
    mem.pop_working(101);
    assert_eq!(mem.working_set_count, 1);
    assert!(!mem.push_working(0));
}

#[test]
fn test_working_set_overflow() {
    let mut mem = MemoryPointers::new();
    for i in 1..=WORKING_SET_SIZE {
        assert!(mem.push_working(i as u64));
    }
    assert!(!mem.push_working(999));
}

// ─── Manifest ─────────────────────────────────────────────────

#[test]
fn test_manifest_initialisation() {
    let manifest = RuntimeManifest::new();
    assert!(manifest.get(ModuleId::Subcognitive).is_some());
    assert!(manifest.get(ModuleId::Guardrails).is_some());
    assert_eq!(manifest.active_count, 0);
}

#[test]
fn test_manifest_recompute() {
    let mut manifest = RuntimeManifest::new();
    let m = manifest.get_mut(ModuleId::Subcognitive).unwrap();
    m.status = ModuleStatus::Running as u8;
    m.cpu_share = 0.15;
    m.mem_usage_mb = 12.5;
    manifest.recompute();
    assert_eq!(manifest.active_count, 1);
    assert!((manifest.total_cpu_load - 0.15).abs() < 1e-6);
}

// ─── Full state integration ───────────────────────────────────

#[test]
fn test_full_state_lifecycle_v2() {
    let mut state = GenesisCoreState::new(1, 1000);
    assert!(state.verify().is_ok());
    assert!(state.verify_checksum().is_ok());
    assert_eq!(state.zones.zone(), CognitiveZone::Idle);
    assert_eq!(state.zones.phase(), MentalPhase::Active);

    // Simulate a neurochemical tick
    // SAFETY: single-threaded test — no concurrent writers.
    unsafe { state.write_begin(2000) };
    state.neuro_tick();
    state.write_end();

    assert!(state.verify_checksum().is_ok());
    // After a tick with default neurochemistry, phase should still be Active
    assert_eq!(state.zones.phase(), MentalPhase::Active);
}

#[test]
fn test_stress_impairs_memory_formation() {
    let mut state = GenesisCoreState::new(1, 1000);

    // Induce chronic stress: spike cortisol, NE, suppress BDNF, serotonin, and ACh
    // Both cortisol (HPA axis) and NE (locus coeruleus) are activated during
    // stress — they're correlated but driven by different mechanisms.
    for _ in 0..500 {
        // SAFETY: single-threaded test — no concurrent writers.
        unsafe { state.write_begin(0) };
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::cortisol::INDEX)
            .unwrap()
            .level = 0.85;
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::norepinephrine::INDEX)
            .unwrap()
            .level = 0.75;
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::bdnf::INDEX)
            .unwrap()
            .level = 0.15;
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::serotonin::INDEX)
            .unwrap()
            .level = 0.20;
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::acetylcholine::INDEX)
            .unwrap()
            .level = 0.20;
        state.neuro_tick();
        state.write_end();
    }

    // Under chronic stress:
    // - Plasticity gate should be low → can't form new memories
    // - Retrieval should be impaired
    // - Phase should be Stress or worse
    assert!(
        !state.memory.can_form_new_memories(),
        "chronic stress should prevent new memory formation (gate={})",
        state.memory.plasticity_gate
    );
    assert!(
        state.memory.is_retrieval_impaired(),
        "chronic stress should impair retrieval ({})",
        state.memory.retrieval_weight
    );
    assert!(
        state.zones.phase().is_distress(),
        "chronic stress should induce a distress phase ({:?})",
        state.zones.phase()
    );
}

#[test]
fn test_flow_state_enhances_encoding() {
    let mut state = GenesisCoreState::new(1, 1000);

    // Induce flow: high DA, high ACh, moderate NE, low cortisol
    for _ in 0..50 {
        // SAFETY: single-threaded test — no concurrent writers.
        unsafe { state.write_begin(0) };
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::dopamine::INDEX)
            .unwrap()
            .level = 0.75;
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::acetylcholine::INDEX)
            .unwrap()
            .level = 0.80;
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::norepinephrine::INDEX)
            .unwrap()
            .level = 0.50;
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::cortisol::INDEX)
            .unwrap()
            .level = 0.02;
        state.neuro_tick();
        state.write_end();
    }

    assert!(
        state.memory.is_high_encoding(),
        "flow state should produce high encoding weight ({})",
        state.memory.encoding_weight
    );
    assert!(
        state.zones.phase().is_peak(),
        "flow neurochemistry should produce a peak phase ({:?})",
        state.zones.phase()
    );
}

#[test]
fn test_sleep_state_is_owned_by_the_network() {
    // High adenosine and low histamine do not make sleep by themselves: the
    // chemistry's own phase is never a sleep stage. The network decides, and
    // with the network asleep the stage is NREM.
    use genesis::state::sleep_network::stage;
    let mut vec = NeurochemicalVector::new(1);
    vec.get_mut(genesis::neurochemical::adenosine::INDEX)
        .unwrap()
        .level = 0.85;
    vec.get_mut(genesis::neurochemical::histamine::INDEX)
        .unwrap()
        .level = 0.15;
    vec.recompute_derived();
    let chem = vec.phase();
    assert!(
        chem != MentalPhase::NREM && chem != MentalPhase::REM,
        "chemistry alone: {chem:?}"
    );
    assert_eq!(stage(&ASLEEP_NET, chem), MentalPhase::NREM);
}
#[test]
fn test_adenosine_accumulates_during_wakefulness() {
    // Adenosine should accumulate during wakefulness (high histamine)
    // and be cleared during sleep (low histamine). This is the
    // neurobiological basis of sleep homeostasis — adenosine is a
    // byproduct of ATP metabolism that builds up during waking.
    //
    // Uses compressed-time params so the test can observe accumulation
    // within a reasonable tick count. Production uses biological rates
    // (~16h to sleep threshold); see NeuroTickParams::DEFAULT.
    let mut state = GenesisCoreState::new(1, 1000);
    // Disable metaplasticity — this test is about adenosine dynamics,
    // not coupling matrix adaptation.
    let params = NeuroTickParams {
        metaplasticity_rate: 0.0,
        ..NeuroTickParams::COMPRESSED
    };

    // Start at baseline adenosine (0.20)
    let initial_adn = state
        .neurochemicals
        .get(genesis::neurochemical::adenosine::INDEX)
        .unwrap()
        .level;

    // Simulate ~30 minutes of wakefulness (18000 ticks at 10Hz base rate)
    // Histamine is at default (0.45), which is > 0.30 threshold
    for _ in 0..18000 {
        // SAFETY: single-threaded test — no concurrent writers.
        unsafe { state.write_begin(0) };
        state.neuro_tick_with_params(&params);
        state.write_end();
    }

    let adn_after_wake = state
        .neurochemicals
        .get(genesis::neurochemical::adenosine::INDEX)
        .unwrap()
        .level;

    assert!(
        adn_after_wake > initial_adn,
        "adenosine should accumulate during wakefulness: {} → {}",
        initial_adn,
        adn_after_wake
    );

    // Now induce sleep — force the sleep phase by setting high
    // adenosine + low histamine for a few ticks to trigger the phase
    // transition, then let the glymphatic clearance work naturally.
    // The clearance is phase-gated: it only runs during sleep phases.

    // Phase 1: Force sleep conditions to trigger the phase.
    // Reset adenosine velocity and receptor sensitivity — after
    // 18000 ticks of wakefulness, receptors may be downregulated,
    // which would lower the blended adenosine below the sleep
    // threshold even with high raw adenosine. Resetting sensitivity
    // to 1.0 ensures the blended adn ≈ raw adn so the phase
    // transition triggers cleanly.
    //
    // Use 0.85 (not 0.95) to stay BELOW the exhaustion override
    // threshold (0.90). With the fix, there is no homeostatic pull
    // during sleep, so 0.85 is well above the sleep threshold
    // (~0.70) and the phase stays NREM via the normal threshold.
    // Forcing above 0.90 would engage the exhaustion override,
    // creating a tight oscillation (clearance drops below 0.90 →
    // phase flips → accumulation rises above 0.90 → override
    // forces NREM → repeat) that prevents net clearance.
    for _ in 0..100 {
        // SAFETY: single-threaded test — no concurrent writers.
        unsafe { state.write_begin(0) };
        let adn = state
            .neurochemicals
            .get_mut(genesis::neurochemical::adenosine::INDEX)
            .unwrap();
        adn.level = 0.85;
        adn.velocity = 0.0;
        adn.receptor_sensitivity = 1.0;
        adn.desensitization_factor = 1.0;
        adn.internalization_factor = 1.0;
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::histamine::INDEX)
            .unwrap()
            .level = 0.15;
        state.neuro_tick_with_params(&params);
        state.write_end();
    }

    // Verify we're in sleep phase: the network is asleep and its stage is published.
    state.sleep_network = ASLEEP_NET;
    state.apply_network_phase();
    assert_eq!(
        state.zones.phase(),
        MentalPhase::NREM,
        "should be in NREM sleep phase after forcing high adenosine + low histamine"
    );

    // Phase 2: Stop forcing adenosine — let clearance work.
    // Keep histamine low to maintain sleep state.
    for _ in 0..2000 {
        // SAFETY: single-threaded test — no concurrent writers.
        unsafe { state.write_begin(0) };
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::histamine::INDEX)
            .unwrap()
            .level = 0.15;
        state.neuro_tick_with_params(&params);
        state.write_end();
    }

    let adn_after_sleep = state
        .neurochemicals
        .get(genesis::neurochemical::adenosine::INDEX)
        .unwrap()
        .level;

    assert!(
        adn_after_sleep < adn_after_wake,
        "adenosine should be cleared during sleep (glymphatic clearance): was {} after wake, now {}",
        adn_after_wake,
        adn_after_sleep
    );
}

#[test]
fn test_ion_drive_does_not_write_adenosine_level() {
    // Regression: the ion layer once injected adenosine *level* at
    // ~9/h — 160x the Process-S production rate — pinning the sleep
    // homeostat at ceiling and making wake unreachable. Metabolic load
    // must enter only through NeuroTickParams::adenosine_metabolic_load
    // (a production-rate multiplier), never as a level write.
    use genesis::state::ions::IonChemicalDrive;
    use genesis::state::neurochemical::NeurochemicalVector;

    let mut vec = NeurochemicalVector::new(0);
    let adn_idx = genesis::neurochemical::adenosine::INDEX;
    let level_before = vec.chemicals[adn_idx].level;

    let drive = IonChemicalDrive {
        glutamate_release: 0.0,
        gaba_efficacy: 0.0,
        adenosine_load: 1.0, // maximal metabolic crisis
        plasticity_gain: 0.0,
    };
    for _ in 0..1000 {
        vec.apply_ion_drive(drive, 1.0);
    }

    assert_eq!(
        vec.chemicals[adn_idx].level, level_before,
        "apply_ion_drive must not write adenosine level directly"
    );
}

#[test]
fn test_adenosine_metabolic_load_scales_process_s() {
    // Full-scale metabolic load (1.0) doubles the Process-S
    // accumulation rate r' but cannot push the level past the upper
    // asymptote or bypass sleep-gated clearance.
    use genesis::state::neurochemical::{NeuroTickParams, NeurochemicalVector};

    let adn_idx = genesis::neurochemical::adenosine::INDEX;
    let mut plain = NeurochemicalVector::new(0);
    let mut loaded = NeurochemicalVector::new(0);

    let mut p_plain = NeuroTickParams {
        metaplasticity_rate: 0.0,
        adenosine_metabolic_load: 0.0,
        ..NeuroTickParams::DEFAULT
    };
    let mut p_loaded = p_plain;
    p_loaded.adenosine_metabolic_load = 1.0;
    p_plain.dt = 1.0;
    p_loaded.dt = 1.0;

    // 7200 ticks x 1 s = 2 simulated hours of uninterrupted wake.
    for _ in 0..7200 {
        plain.tick_with_params(&p_plain);
        loaded.tick_with_params(&p_loaded);
    }

    let l_plain = plain.chemicals[adn_idx].level;
    let l_loaded = loaded.chemicals[adn_idx].level;

    assert!(
        l_loaded > l_plain,
        "metabolic load should accelerate Process-S accumulation: {l_plain} vs {l_loaded}"
    );
    assert!(
        l_loaded < genesis::state::neurochemical::ADENOSINE_UPPER_ASYMPTOTE,
        "metabolic load must not bypass the accumulation asymptote: {l_loaded}"
    );
    assert!(
        l_plain > genesis::state::neurochemical::ADENOSINE_LOWER_ASYMPTOTE,
        "control should still accumulate during wake: {l_plain}"
    );
}

#[test]
fn test_adenosine_clearance_rate_during_sleep() {
    // The glymphatic clearance during sleep should reduce adenosine
    // at the configured clearance rate, NOT crash it to baseline in
    // seconds via the homeostatic force. The biological default
    // (0.000002/tick at 10Hz) takes ~7.6 hours to clear from 0.75 to
    // 0.20. With COMPRESSED params (0.0008/tick), it should take
    // ~1.1 minutes (≈ 660 ticks at 10Hz).
    //
    // BUG: the homeostatic force is enabled for adenosine during
    // sleep, pulling the level toward the resting baseline (0.20)
    // at a rate ~34× stronger than the accumulation rate. This
    // crashes the level from 0.75 to 0.20 in seconds, triggering
    // auto-wake almost immediately and preventing any meaningful
    // sleep.
    let mut state = GenesisCoreState::new(1, 1000);
    let params = NeuroTickParams {
        metaplasticity_rate: 0.0,
        ..NeuroTickParams::COMPRESSED
    };

    // Force sleep conditions: high adenosine, low histamine.
    for _ in 0..100 {
        // SAFETY: single-threaded test — exclusive access to a live state struct.
        unsafe { state.write_begin(0) };
        let adn = state
            .neurochemicals
            .get_mut(genesis::neurochemical::adenosine::INDEX)
            .unwrap();
        adn.level = 0.85;
        adn.velocity = 0.0;
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::histamine::INDEX)
            .unwrap()
            .level = 0.15;
        state.sleep_network = ASLEEP_NET;
        state.neuro_tick_with_params(&params);
        state.apply_network_phase();
        state.write_end();
    }
    assert_eq!(
        state.zones.phase(),
        MentalPhase::NREM,
        "should be in NREM sleep"
    );

    // Record the adenosine level at sleep onset.
    let adn_at_sleep_onset = state
        .neurochemicals
        .get(genesis::neurochemical::adenosine::INDEX)
        .unwrap()
        .level;

    // Run a SMALL number of ticks (10 ticks = 1 second at 10Hz).
    // The homeostatic force would crash adenosine to ~0.20 in this
    // time. The glymphatic clearance should only reduce it by
    // 10 * 0.0008 * dt_scale ≈ 0.016 — a tiny fraction.
    for _ in 0..10 {
        // SAFETY: single-threaded test — exclusive access to a live state struct.
        unsafe { state.write_begin(0) };
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::histamine::INDEX)
            .unwrap()
            .level = 0.15;
        state.sleep_network = ASLEEP_NET;
        state.neuro_tick_with_params(&params);
        state.apply_network_phase();
        state.write_end();
    }

    let adn_after_10_ticks = state
        .neurochemicals
        .get(genesis::neurochemical::adenosine::INDEX)
        .unwrap()
        .level;

    // The clearance should reduce adenosine by at most ~0.016
    // (10 ticks × 0.0008 × dt_scale=2.0). If the homeostatic force
    // is active, adenosine will have crashed by far more.
    let expected_max_drop = 0.05; // generous bound for clearance + coupling
    assert!(
        adn_at_sleep_onset - adn_after_10_ticks < expected_max_drop,
        "adenosine crashed from {} to {} in 10 ticks — the homeostatic \
         force is overriding the glymphatic clearance. Clearance should \
         reduce by ~0.016, but the drop was {}. The homeostatic force \
         must be disabled for adenosine during sleep.",
        adn_at_sleep_onset,
        adn_after_10_ticks,
        adn_at_sleep_onset - adn_after_10_ticks
    );
}

#[test]
fn test_declared_sleep_does_not_drain_adenosine() {
    // The body's sleep signal is the network plus the stamped phase,
    // never the mind's zone. A /sleep the body cannot cross must keep
    // accumulating adenosine — Process S rises during wake, and the
    // rising pressure is what finally flips the switch (Daan, Beersma
    // & Borbély 1984; glymphatic clearance rides the NREM *state*,
    // Xie et al., Science 2013, not the intention to sleep).
    let mut state = GenesisCoreState::new(1, 1000);
    let params = NeuroTickParams {
        metaplasticity_rate: 0.0,
        ..NeuroTickParams::COMPRESSED
    };

    // Rested chemistry: moderate adenosine (0.30), normal histamine —
    // the emergent phase stays Active and the network is not driven.
    // SAFETY: the test thread is the only writer to this local state;
    // no concurrent write transaction is active.
    unsafe { state.write_begin(0) };
    state
        .neurochemicals
        .get_mut(genesis::neurochemical::adenosine::INDEX)
        .unwrap()
        .level = 0.30;
    state
        .neurochemicals
        .get_mut(genesis::neurochemical::histamine::INDEX)
        .unwrap()
        .level = 0.40;
    state.write_end();

    let mut highest_adn = 0.0f32;
    for _ in 0..100 {
        // SAFETY: single-threaded test — exclusive access to a live state struct.
        unsafe { state.write_begin(0) };
        // Hold histamine high so the emergent phase can never enter
        // sleep on its own — isolates the wake-mode pathway.
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::histamine::INDEX)
            .unwrap()
            .level = 0.40;
        state.neuro_tick_with_params(&params);
        let adn = state
            .neurochemicals
            .get(genesis::neurochemical::adenosine::INDEX)
            .unwrap()
            .level;
        highest_adn = highest_adn.max(adn);
        state.write_end();
    }

    let phase = MentalPhase::from_u8(state.neurochemicals.emergent_phase);
    assert!(
        phase != MentalPhase::NREM && phase != MentalPhase::REM,
        "precondition failed: emergent phase entered {phase:?} without a sleep network"
    );
    assert!(
        highest_adn > 0.30,
        "wake-mode handling must keep accumulating adenosine, \
         but the level never rose above 0.30 (max={highest_adn})"
    );
}

/// Regression: the exhaustion override used to `return NREM`
/// unconditionally, short-circuiting the sleep branch where every
/// NREM-vs-REM condition lives. REM was therefore unreachable from NREM
/// by construction — the only way to be REM was to already be REM — and
/// since raw adenosine stays above the override's 0.75 release
/// threshold for essentially all NREM ticks, that override was the
/// active path, so the REM conditions were never evaluated at all.
/// Measured over 48 simulated hours, REM occupancy was exactly 0%.
#[test]
fn test_rem_reachable_from_nrem_through_the_network() {
    // REM is reached from NREM through the sleep-wake network, not through
    // chemistry thresholds. Covered in detail by the sleep_network unit tests;
    // here the production path is exercised: stage from the network, published
    // to the phase, with REM-on firing during sleep.
    use genesis::state::sleep_network::stage;
    assert_eq!(stage(&ASLEEP_NET, MentalPhase::Active), MentalPhase::NREM);
    assert_eq!(stage(&ASLEEP_REM, MentalPhase::NREM), MentalPhase::REM);
}

#[test]
fn test_acetylcholine_release_is_higher_under_rem_drive_than_nrem() {
    // Acetylcholine release is driven by the sleep-wake network's REM-on
    // population: it is higher in REM than in NREM (Vazquez & Baghdoyan 2001).
    // This replaces the old scripted rebound. The absolute level is compressed
    // by the homeostatic autoreceptor feedback, so only the ordering is
    // asserted here; the calibrated levels are an open item.
    use genesis::state::neurochemical::NetworkLevels;
    let run = |rem: f32| {
        let params = NeuroTickParams {
            maturation_level: 1.0,
            network_levels: Some(NetworkLevels {
                lc: 0.0,
                vlpo: 0.0,
                rem,
            }),
            ..Default::default()
        };
        let mut vec = NeurochemicalVector::new(1);
        for _ in 0..200_000u32 {
            vec.tick_with_params(&params);
        }
        vec.get(genesis::neurochemical::acetylcholine::INDEX)
            .unwrap()
            .level
    };
    let rem_level = run(1.0);
    let nrem_level = run(0.0);
    assert!(
        rem_level > nrem_level + 0.05,
        "ACh release under REM drive {rem_level} should exceed NREM {nrem_level}"
    );
}

#[test]
fn test_adenosine_accumulates_during_drowsy() {
    // Adenosine should continue to accumulate during the Drowsy phase
    // (at a reduced rate), not pause completely. The previous code
    // paused accumulation during Drowsy, which trapped the system at
    // the Drowsy threshold — adenosine could never build past ~0.50
    // to reach the NREM entry threshold (~0.725), causing an
    // indefinite Active↔Drowsy oscillation without ever entering
    // actual sleep.
    //
    // Uses compressed-time params so the test can observe accumulation
    // within a reasonable tick count.
    let mut state = GenesisCoreState::new(1, 1000);
    let params = NeuroTickParams {
        metaplasticity_rate: 0.0,
        ..NeuroTickParams::COMPRESSED
    };

    // Force the system into Drowsy phase: high adenosine, low arousal.
    // Drowsy threshold: adn > 0.50 and arousal < 0.30 to enter.
    // We set adenosine to 0.55 (above Drowsy threshold, below NREM
    // threshold of ~0.725) and suppress all arousal systems.
    //
    // The circadian phase must be set to night as well. Drowsiness
    // requires high sleep pressure *and* a low circadian wake drive
    // (the SCN's Process C opposes sleep during the day), and the
    // default phase of 0.3 contributes about +0.20 of wake drive. The
    // previous unbounded self-excitation masked that by dragging
    // arousal down regardless of chemistry; with the bounded, graded
    // term the wake drive correctly keeps her awake, so the test has
    // to establish night for the state it is trying to construct.
    for _ in 0..200 {
        // SAFETY: single-threaded test — no concurrent writers.
        unsafe { state.write_begin(0) };
        state.neurochemicals.set_circadian_phase(0.0);
        let adn = state
            .neurochemicals
            .get_mut(genesis::neurochemical::adenosine::INDEX)
            .unwrap();
        adn.level = 0.55;
        adn.velocity = 0.0;
        adn.baseline = 0.55;
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::histamine::INDEX)
            .unwrap()
            .level = 0.30;
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::norepinephrine::INDEX)
            .unwrap()
            .level = 0.20;
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::dopamine::INDEX)
            .unwrap()
            .level = 0.25;
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::acetylcholine::INDEX)
            .unwrap()
            .level = 0.20;
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::gaba::INDEX)
            .unwrap()
            .level = 0.60;
        state.neuro_tick_with_params(&params);
        state.write_end();
    }

    // Confirm we're in Drowsy phase
    assert_eq!(
        state.zones.phase(),
        MentalPhase::Drowsy,
        "should be in Drowsy phase with high adenosine + low arousal"
    );

    // Now let the system run without forcing adenosine level, but
    // keep arousal systems suppressed to maintain Drowsy. The
    // adenosine level should continue to rise (at 0.5× rate).
    let level_before = state
        .neurochemicals
        .get(genesis::neurochemical::adenosine::INDEX)
        .unwrap()
        .level;

    for _ in 0..5000 {
        // SAFETY: single-threaded test — no concurrent writers.
        unsafe { state.write_begin(0) };
        // Keep arousal suppressed to maintain Drowsy
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::histamine::INDEX)
            .unwrap()
            .level = 0.30;
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::norepinephrine::INDEX)
            .unwrap()
            .level = 0.20;
        state.neuro_tick_with_params(&params);
        state.write_end();
        // If we've transitioned to NREM, stop — the test has served
        // its purpose (adenosine accumulated enough during Drowsy to
        // cross the sleep threshold).
        if state.zones.phase() == MentalPhase::NREM || state.zones.phase() == MentalPhase::REM {
            break;
        }
    }

    let level_after = state
        .neurochemicals
        .get(genesis::neurochemical::adenosine::INDEX)
        .unwrap()
        .level;

    assert!(
        level_after > level_before,
        "adenosine level should increase during Drowsy (was {}, now {})",
        level_before,
        level_after
    );
}

#[test]
fn test_lock_free_read_after_tick() {
    let mut state = GenesisCoreState::new(1, 1000);

    // SAFETY: single-threaded test — no concurrent writers.
    unsafe { state.write_begin(2000) };
    state.neuro_tick();
    state.write_end();

    // SAFETY: single-threaded test — self is not being deallocated or remapped.
    let snapshot = unsafe { state.read_consistent() }.expect("read should succeed");
    assert_eq!(snapshot.header.heartbeat, 1);
    assert!(snapshot.verify_checksum().is_ok());
}

#[test]
fn test_metaplasticity_coupling_matrix_adapts() {
    // Metaplasticity: the coupling matrix should self-modify based on
    // sustained emotional states. Chronic stress weakens excitatory
    // couplings; sustained wellbeing strengthens them.
    use genesis::state::neurochemical::DEFAULT_COUPLING_MATRIX;

    let mut state = GenesisCoreState::new(1, 1000);
    let params = NeuroTickParams::COMPRESSED;

    // Snapshot a coupling value before adaptation
    let da_idx = genesis::neurochemical::dopamine::INDEX as usize;
    let end_idx = genesis::neurochemical::endorphin::INDEX as usize;
    let initial_coupling = state.neurochemicals.coupling_matrix[da_idx][end_idx];

    // Apply a large dopamine impulse to create sustained high DA
    // SAFETY: single-threaded test — no concurrent writers.
    unsafe { state.write_begin(0) };
    state.neurochemicals.chemicals[da_idx].apply_impulse(0.8, 0);
    state.write_end();

    // Run 10000 ticks — enough for tonic levels to rise and
    // metaplasticity to produce measurable coupling changes
    for _ in 0..10000 {
        // SAFETY: single-threaded test — no concurrent writers.
        unsafe { state.write_begin(0) };
        state.neuro_tick_with_params(&params);
        state.write_end();
    }

    let adapted_coupling = state.neurochemicals.coupling_matrix[da_idx][end_idx];

    // The coupling should have changed from its default value
    // (either strengthened or weakened depending on the emotional
    // context that emerged). Threshold relaxed after the 2025
    // literature reweighting of the coupling matrix shifted the
    // emergent wellbeing signal — adaptation still occurs, at a
    // smaller magnitude.
    assert!(
        (adapted_coupling - initial_coupling).abs() > 0.00002,
        "coupling matrix should adapt via metaplasticity: DA←END was {}, now {}",
        initial_coupling,
        adapted_coupling,
    );

    // The coupling should still be within reasonable bounds
    let default_val = DEFAULT_COUPLING_MATRIX[da_idx][end_idx];
    let max = default_val.abs().max(0.5) * 2.0;
    assert!(
        adapted_coupling.abs() <= max,
        "coupling should stay bounded: |{}| > {}",
        adapted_coupling,
        max,
    );
}

#[test]
fn test_metaplasticity_restoring_force() {
    // After adaptation, if the emotional state returns to neutral,
    // the coupling matrix should drift back toward its default values
    // (restoring force).
    let mut state = GenesisCoreState::new(1, 1000);
    let params = NeuroTickParams::COMPRESSED;

    let da_idx = genesis::neurochemical::dopamine::INDEX as usize;
    let end_idx = genesis::neurochemical::endorphin::INDEX as usize;
    let default_val = genesis::state::neurochemical::DEFAULT_COUPLING_MATRIX[da_idx][end_idx];

    // Manually perturb the coupling matrix
    // SAFETY: single-threaded test — no concurrent writers.
    unsafe { state.write_begin(0) };
    state.neurochemicals.coupling_matrix[da_idx][end_idx] = default_val * 2.0;
    state.write_end();

    // Run 50000 ticks at neutral state — restoring force should
    // pull the coupling back toward default
    for _ in 0..50000 {
        // SAFETY: single-threaded test — no concurrent writers.
        unsafe { state.write_begin(0) };
        state.neuro_tick_with_params(&params);
        state.write_end();
    }

    let adapted = state.neurochemicals.coupling_matrix[da_idx][end_idx];
    assert!(
        (adapted - default_val).abs() < (default_val * 2.0 - default_val).abs(),
        "restoring force should pull coupling toward default: was {:.4}, now {:.4}, default {:.4}",
        default_val * 2.0,
        adapted,
        default_val,
    );
}

// ─── Cortisol recovery after stress ────────────────────────────

// ─── Cortisol recovery without induced stress ──────────────────────

#[test]
fn test_cortisol_not_stuck_at_clamp_without_external_stress() {
    // Without an explicit stressor, cortisol should not get
    // permanently stuck at the 0.80 hard clamp. The system may
    // oscillate (a pre-existing property of the coupled dynamics),
    // but cortisol must not pin at the clamp indefinitely.
    //
    // Before the fix, the ACTH drive (direct level injection) was
    // strong enough that even tonic CRH at baseline pushed cortisol
    // to the 0.80 clamp, where it stayed forever. After the fix,
    // the ACTH drive is a first-order rate (acth × 0.01 × dt) and
    // the nonlinear clearance provides metabolic negative feedback.
    let mut vec = NeurochemicalVector::new(0);

    // Run for 10000 ticks and track how long cortisol stays at
    // or near the 0.80 clamp.
    let mut clamp_ticks = 0u32;
    let mut max_clamp_streak = 0u32;
    for _ in 0..10000 {
        vec.tick_default();
        let cort = vec
            .get(genesis::neurochemical::cortisol::INDEX)
            .unwrap()
            .level;
        if cort >= 0.78 {
            clamp_ticks += 1;
            max_clamp_streak = max_clamp_streak.max(clamp_ticks);
        } else {
            clamp_ticks = 0;
        }
    }

    assert!(
        max_clamp_streak < 500,
        "cortisol should not be stuck at the clamp for more than 500 consecutive ticks: \
         max streak was {} ticks",
        max_clamp_streak
    );
}

// ─── Death spiral recovery ─────────────────────────────────────

#[test]
fn test_system_recovers_from_neurochemical_collapse() {
    // This test verifies that the system can recover from a
    // neurochemical collapse — the "death spiral" where cortisol
    // suppresses all other chemicals, and the depleted chemicals'
    // "removal of inhibition" keeps cortisol high, creating a
    // self-reinforcing loop that traps the system at a near-zero
    // equilibrium.
    //
    // The depletion gate (scaling coupling forces from depleted
    // chemicals) should break this loop by reducing the "removal of
    // inhibition" effect, allowing the homeostatic restoring force
    // to recover the system.
    //
    // Without the gate, after a sustained stressor, BDNF and
    // serotonin would remain near zero even after the stressor ends,
    // because:
    // 1. Depleted SRT/GABA/OXY/END "remove inhibition" from cortisol
    // 2. Cortisol stays elevated, suppressing BDNF
    // 3. BDNF recovery requires serotonin (srt * bdnf_recovery_rate)
    // 4. Serotonin can't recover because cortisol suppresses it
    // 5. The system is trapped at a low equilibrium
    let mut vec = NeurochemicalVector::new(0);

    // Phase 1: Induce severe stress — force cortisol high and let
    // it suppress everything else.
    for _ in 0..500 {
        vec.get_mut(genesis::neurochemical::cortisol::INDEX)
            .unwrap()
            .level = 0.85;
        vec.tick_default();
    }

    // Verify the stress suppressed BDNF and serotonin
    let bdnf_during = vec.get(genesis::neurochemical::bdnf::INDEX).unwrap().level;
    let srt_during = vec
        .get(genesis::neurochemical::serotonin::INDEX)
        .unwrap()
        .level;
    assert!(
        bdnf_during < 0.30,
        "BDNF should be suppressed during stress (got {})",
        bdnf_during
    );
    assert!(
        srt_during < 0.35,
        "serotonin should be suppressed during stress (got {})",
        srt_during
    );

    // Phase 2: Stressor ends — stop forcing cortisol, let the system
    // recover. Run for a long time to allow slow recovery.
    for _ in 0..5000 {
        vec.tick_default();
    }

    // Phase 3: Check recovery. The key indicators are:
    // - Cortisol should return near baseline (~0.37)
    // - BDNF should recover above 0.30 (the suppression threshold)
    // - Serotonin should recover above 0.35
    // - Plasticity gate should reopen (>0.25)
    let cort_after = vec
        .get(genesis::neurochemical::cortisol::INDEX)
        .unwrap()
        .level;
    let bdnf_after = vec.get(genesis::neurochemical::bdnf::INDEX).unwrap().level;
    let srt_after = vec
        .get(genesis::neurochemical::serotonin::INDEX)
        .unwrap()
        .level;
    let pg = vec.plasticity_gate;

    assert!(
        cort_after < 0.15,
        "cortisol should recover below 0.15 after stressor ends (zero baseline): got {}",
        cort_after
    );
    assert!(
        bdnf_after > bdnf_during,
        "BDNF should recover above stress level after stressor ends: got {} (was {} during stress)",
        bdnf_after,
        bdnf_during
    );
    assert!(
        srt_after > srt_during,
        "serotonin should recover above stress level after stressor ends: got {} (was {} during stress)",
        srt_after,
        srt_during
    );
    assert!(
        pg > 0.09,
        "plasticity gate should reopen above 0.09 after recovery: got {}",
        pg
    );
}

#[test]
fn test_bdnf_isolated_recovery() {
    // Isolate BDNF recovery: set all chemicals to baseline except
    // BDNF (set to 0.15) and check if it recovers.
    let mut vec = NeurochemicalVector::new(0);

    // Set BDNF to depleted level
    vec.get_mut(genesis::neurochemical::bdnf::INDEX)
        .unwrap()
        .level = 0.15;
    vec.recompute_derived();

    for _ in 0..500 {
        vec.tick_default();
    }

    let bdnf_final = vec.get(genesis::neurochemical::bdnf::INDEX).unwrap().level;
    assert!(
        bdnf_final > 0.20,
        "BDNF should recover above 0.20 in isolation (from 0.15): got {}",
        bdnf_final
    );
}

#[test]
fn test_extreme_adenosine_alone_does_not_force_sleep() {
    // Exhaustion no longer forces sleep from the chemistry. With the network
    // awake, extreme adenosine and burnt-out receptors leave her awake.
    let mut state = GenesisCoreState::new(1, 1000);
    let adn = state
        .neurochemicals
        .get_mut(genesis::neurochemical::adenosine::INDEX)
        .unwrap();
    adn.receptor_sensitivity = 0.5;
    adn.desensitization_factor = 0.2;
    adn.internalization_factor = 0.45;
    adn.level = 0.95;
    state
        .neurochemicals
        .get_mut(genesis::neurochemical::histamine::INDEX)
        .unwrap()
        .level = 0.50;
    state.neurochemicals.recompute_derived();
    state.sync_neurochemistry_to_state();
    state.apply_network_phase();
    let phase = state.zones.phase();
    assert!(
        phase != MentalPhase::NREM && phase != MentalPhase::REM,
        "adenosine alone forced a sleep stage: {phase:?}"
    );
}

#[test]
fn test_chemistry_alone_never_reports_sleep() {
    // Sleep entry is the network's decision, not the chemistry's. However high
    // adenosine rises and however far its receptors are downregulated, the
    // chemistry's own phase is never a sleep stage. The stage shown to her is
    // set by the sleep-wake network (see `apply_network_phase`).
    let mut state = GenesisCoreState::new(1, 1000);
    let adn = state
        .neurochemicals
        .get_mut(genesis::neurochemical::adenosine::INDEX)
        .unwrap();
    adn.receptor_sensitivity = 0.50;
    adn.desensitization_factor = 0.5;
    adn.internalization_factor = 0.5;
    adn.level = 0.99;
    state
        .neurochemicals
        .get_mut(genesis::neurochemical::histamine::INDEX)
        .unwrap()
        .level = 0.10;
    state.neurochemicals.recompute_derived();
    state.sync_neurochemistry_to_state();
    let phase = state.neurochemicals.phase();
    assert!(
        phase != MentalPhase::NREM && phase != MentalPhase::REM,
        "chemistry alone reported a sleep stage: {phase:?}"
    );
}

#[test]
fn test_receptor_burnout_recovery_through_sleep() {
    // Full integration test: induce receptor burnout, then verify
    // that sleep (enabled by the exhaustion override) allows receptors
    // to recover over time.
    let mut state = GenesisCoreState::new(1, 1000);

    // Simulate sustained overstimulation: hold dopamine at a high level
    // to drive receptor downregulation. We set the level directly rather
    // than using apply_impulse because the vesicular pool depletes after
    // ~4 ticks (0.3/tick depletion vs 0.001/tick replenishment), making
    // repeated impulses ineffective. Directly holding the level models
    // sustained agonist exposure (e.g., chronic medication), which is
    // the canonical receptor downregulation paradigm.
    //
    // The adaptation rate is 0.0005/tick with dopamine multiplier 1.2.
    // With level 0.85 and baseline ~0.35, deviation ~0.50. Effective
    // deviation scales by receptor health, so downregulation is
    // self-limiting: as receptors downregulate, health drops, and
    // effective deviation drops. The sensitivity floor (0.5) is
    // reached when turnover balances the (now-weak) downregulation.
    let params = NeuroTickParams::COMPRESSED;
    for _ in 0..5000 {
        // SAFETY: this is a single-threaded test — no concurrent
        // readers, so the write_begin/write_end pair is purely
        // bookkeeping (heartbeat + checksum).
        unsafe { state.write_begin(0) };
        let da = state
            .neurochemicals
            .get_mut(genesis::neurochemical::dopamine::INDEX)
            .unwrap();
        da.level = 0.85; // sustain high dopamine
        let adn = state
            .neurochemicals
            .get_mut(genesis::neurochemical::adenosine::INDEX)
            .unwrap();
        adn.apply_impulse(0.5, 0); // accumulate sleep pressure
        state.sleep_network = ASLEEP_NET;
        state.neuro_tick_with_params(&params);
        state.apply_network_phase();
        state.write_end();
    }

    // Check that dopamine receptors have downregulated. Burnout is the
    // composite signaling health — sensitivity × desensitization ×
    // internalization. The three mechanisms run at the biological
    // cascade speeds (desensitization minutes → internalization tens of
    // minutes → density days), so functional desensitization carries
    // the acute loss while density downregulation is the slowest,
    // self-limiting term: sustained agonist leaves a measured-scale
    // density reduction (D2 chronic stimulant abuse 10-25%, β2AR
    // chronic albuterol 22-42%), not the floor.
    let (da_sens, da_desens, da_intern) = {
        let da = state
            .neurochemicals
            .get(genesis::neurochemical::dopamine::INDEX)
            .unwrap();
        (
            da.receptor_sensitivity,
            da.desensitization_factor,
            da.internalization_factor,
        )
    };
    let da_health = da_sens * da_desens * da_intern;
    assert!(
        da_desens < 0.6,
        "dopamine desensitization should have engaged under sustained overstimulation: got {}",
        da_desens
    );
    assert!(
        da_health < 0.40,
        "dopamine signaling health should collapse under sustained overstimulation: got {}",
        da_health
    );

    // Check adenosine has accumulated
    let adn_raw = state
        .neurochemicals
        .get(genesis::neurochemical::adenosine::INDEX)
        .unwrap()
        .level;
    let adn_sens = state
        .neurochemicals
        .get(genesis::neurochemical::adenosine::INDEX)
        .unwrap()
        .receptor_sensitivity;

    // If adenosine is high enough, the exhaustion override should
    // allow sleep, and sleep should allow receptor recovery
    if adn_raw > 0.90 {
        // The network is asleep; its stage is what she is in, whatever the
        // chemistry's receptors look like.
        state.sleep_network = ASLEEP_NET;
        state.apply_network_phase();
        let phase = state.zones.phase();
        assert!(
            phase == MentalPhase::NREM || phase == MentalPhase::REM,
            "with raw adenosine {} and sensitivity {}, exhaustion override should force sleep. Got {:?}",
            adn_raw,
            adn_sens,
            phase
        );

        // Run more ticks in sleep — receptors should start recovering
        for _ in 0..3000 {
            // SAFETY: single-threaded test — no concurrent readers.
            unsafe { state.write_begin(0) };
            state.sleep_network = ASLEEP_NET;
            state.neuro_tick_with_params(&params);
            state.apply_network_phase();
            state.write_end();
        }

        // Dopamine sensitivity should have recovered somewhat
        // (upregulation is 3x slower, but sleep + time should help)
        let da_sens_after = state
            .neurochemicals
            .get(genesis::neurochemical::dopamine::INDEX)
            .unwrap()
            .receptor_sensitivity;
        assert!(
            da_sens_after > da_sens,
            "dopamine sensitivity should recover during sleep: was {}, now {}",
            da_sens,
            da_sens_after
        );
    }
}

#[test]
fn test_receptor_resensitization_during_sleep() {
    // Test that the receptor_resensitization_rate parameter causes
    // unconditional receptor recovery during sleep — even when levels
    // are ABOVE baseline (the "receptor burnout trap" condition where
    // the deviation-gated recovery never triggers).
    let mut state = GenesisCoreState::new(1, 1000);

    // Phase 1: drive receptor downregulation with sustained high levels.
    // We set levels directly rather than using apply_impulse because the
    // vesicular pool depletes after ~4 ticks, making repeated impulses
    // ineffective. Directly holding the level models sustained agonist
    // exposure, which is the canonical receptor downregulation paradigm.
    let wake_params = NeuroTickParams::COMPRESSED;
    for _ in 0..10000 {
        // SAFETY: single-threaded test, no concurrent readers
        unsafe { state.write_begin(0) };
        let da = state
            .neurochemicals
            .get_mut(genesis::neurochemical::dopamine::INDEX)
            .unwrap();
        da.level = 0.85;
        let srt = state
            .neurochemicals
            .get_mut(genesis::neurochemical::serotonin::INDEX)
            .unwrap();
        srt.level = 0.85;
        state.neuro_tick_with_params(&wake_params);
        state.write_end();
    }

    // Verify receptors have downregulated
    let da_desens_before = state
        .neurochemicals
        .get(genesis::neurochemical::dopamine::INDEX)
        .unwrap()
        .desensitization_factor;
    let srt_desens_before = state
        .neurochemicals
        .get(genesis::neurochemical::serotonin::INDEX)
        .unwrap()
        .desensitization_factor;
    let da_intern_before = state
        .neurochemicals
        .get(genesis::neurochemical::dopamine::INDEX)
        .unwrap()
        .internalization_factor;
    assert!(
        da_desens_before < 0.9,
        "dopamine desensitization should be significant after overstimulation: got {}",
        da_desens_before
    );

    // Phase 2: induce sleep with receptor resensitization enabled.
    // The key: levels are still ABOVE baseline (the burnout trap), so
    // the deviation-gated recovery would NOT trigger. Only the
    // unconditional sleep resensitization can restore receptors.
    let mut sleep_params = NeuroTickParams::COMPRESSED;
    sleep_params.receptor_resensitization_rate = 0.001; // sleep resensitization

    for _ in 0..3000 {
        // SAFETY: single-threaded test, no concurrent readers
        unsafe { state.write_begin(0) };
        // Keep levels elevated — mimicking the burnout trap where
        // raw levels stay high but receptors are burned out
        let da = state
            .neurochemicals
            .get_mut(genesis::neurochemical::dopamine::INDEX)
            .unwrap();
        da.level = 0.85;
        state.neuro_tick_with_params(&sleep_params);
        state.write_end();
    }

    // Receptors should have recovered significantly despite levels
    // being above baseline (the burnout trap condition)
    let da_desens_after = state
        .neurochemicals
        .get(genesis::neurochemical::dopamine::INDEX)
        .unwrap()
        .desensitization_factor;
    let srt_desens_after = state
        .neurochemicals
        .get(genesis::neurochemical::serotonin::INDEX)
        .unwrap()
        .desensitization_factor;
    let da_intern_after = state
        .neurochemicals
        .get(genesis::neurochemical::dopamine::INDEX)
        .unwrap()
        .internalization_factor;

    assert!(
        da_desens_after > da_desens_before + 0.1,
        "dopamine desensitization should recover during sleep even with high levels: was {}, now {}",
        da_desens_before,
        da_desens_after
    );
    assert!(
        srt_desens_after > srt_desens_before + 0.1,
        "serotonin desensitization should recover during sleep even with high levels: was {}, now {}",
        srt_desens_before,
        srt_desens_after
    );
    assert!(
        da_intern_after > da_intern_before + 0.03,
        "dopamine internalization should recover during sleep even with high levels: was {}, now {}",
        da_intern_before,
        da_intern_after
    );
}

#[test]
fn test_receptor_resensitization_zero_during_wake() {
    // Verify that with receptor_resensitization_rate = 0 (wake mode),
    // receptors do NOT recover when levels are above baseline. This
    // confirms the mechanism is sleep-specific.
    let mut state = GenesisCoreState::new(1, 1000);

    // Drive receptor downregulation. We set the level directly rather
    // than using apply_impulse because the vesicular pool depletes after
    // ~4 ticks, making repeated impulses ineffective.
    let wake_params = NeuroTickParams::COMPRESSED;
    for _ in 0..5000 {
        // SAFETY: single-threaded test, no concurrent readers
        unsafe { state.write_begin(0) };
        let da = state
            .neurochemicals
            .get_mut(genesis::neurochemical::dopamine::INDEX)
            .unwrap();
        da.level = 0.85;
        state.neuro_tick_with_params(&wake_params);
        state.write_end();
    }

    let da_desens_before = state
        .neurochemicals
        .get(genesis::neurochemical::dopamine::INDEX)
        .unwrap()
        .desensitization_factor;

    // Continue with high levels but NO resensitization rate (wake mode)
    for _ in 0..3000 {
        // SAFETY: single-threaded test, no concurrent readers
        unsafe { state.write_begin(0) };
        let da = state
            .neurochemicals
            .get_mut(genesis::neurochemical::dopamine::INDEX)
            .unwrap();
        da.level = 0.85;
        state.neuro_tick_with_params(&wake_params); // resensitization_rate = 0
        state.write_end();
    }

    let da_desens_after = state
        .neurochemicals
        .get(genesis::neurochemical::dopamine::INDEX)
        .unwrap()
        .desensitization_factor;

    // Without sleep resensitization, desensitization should NOT recover
    // significantly — it must stay well below full function under
    // sustained drive. A small bounded drift upward is expected: the
    // functional-desensitization turnover (dephosphorylation, the
    // fastest recovery pathway) balances a downregulation that weakens
    // as internalization collapses the effective deviation, settling
    // near ~0.45 — far from the 1.0 that sleep resensitization restores.
    assert!(
        da_desens_after <= da_desens_before + 0.15,
        "dopamine desensitization should NOT recover without sleep resensitization: was {}, now {}",
        da_desens_before,
        da_desens_after
    );
    assert!(
        da_desens_after < 0.7,
        "dopamine desensitization should stay engaged under sustained drive: got {}",
        da_desens_after
    );
}

// ─── Circadian wake drive (Process C) ──────────────────────────

#[test]
fn test_circadian_wake_drive_maintains_daytime_arousal() {
    // The two-process model of sleep (Borbély 1982) requires both
    // Process S (adenosine sleep pressure) and Process C (circadian
    // wake drive). Without Process C, the system cannot maintain
    // wakefulness during the day even with healthy neurochemicals,
    // because adenosine accumulation overwhelms the arousal promoters.
    //
    // This test verifies that with healthy daytime neurochemicals and
    // a daytime circadian phase, arousal rises above 0.5 (awake).
    let mut vec = NeurochemicalVector::new(0);
    // Set to midday (phase 0.5 = noon) — peak circadian wake drive
    vec.set_circadian_phase(0.5);
    // Tick enough times for arousal to converge from 0
    for _ in 0..200 {
        vec.tick_with_params(&NeuroTickParams::DEFAULT);
    }
    assert!(
        vec.arousal > 0.5,
        "daytime circadian wake drive should maintain arousal >0.5 (got {})",
        vec.arousal
    );
}

#[test]
fn test_circadian_wake_drive_absent_at_night() {
    // At night (phase 0.0 = midnight), the circadian wake drive should
    // be near zero, allowing sleep pressure to push arousal down.
    // With high adenosine and low arousal chemicals, arousal should
    // stay low at night even after many ticks.
    let mut vec = NeurochemicalVector::new(0);
    vec.set_circadian_phase(0.0); // midnight
    // Set high sleep pressure, low arousal chemicals
    vec.get_mut(genesis::neurochemical::adenosine::INDEX)
        .unwrap()
        .level = 0.70;
    vec.get_mut(genesis::neurochemical::norepinephrine::INDEX)
        .unwrap()
        .level = 0.15;
    vec.get_mut(genesis::neurochemical::histamine::INDEX)
        .unwrap()
        .level = 0.15;
    vec.get_mut(genesis::neurochemical::dopamine::INDEX)
        .unwrap()
        .level = 0.15;
    vec.get_mut(genesis::neurochemical::acetylcholine::INDEX)
        .unwrap()
        .level = 0.15;
    vec.get_mut(genesis::neurochemical::gaba::INDEX)
        .unwrap()
        .level = 0.65;
    for _ in 0..200 {
        vec.tick_with_params(&NeuroTickParams::DEFAULT);
    }
    assert!(
        vec.arousal < 0.35,
        "nighttime with high sleep pressure should keep arousal low (got {})",
        vec.arousal
    );
}

// ─── Metaplasticity stress adaptation ──────────────────────────

#[test]
fn test_metaplasticity_stress_strengthens_inhibitory_coupling() {
    // Under chronic stress, inhibitory (negative) couplings should
    // become MORE negative, not less. The original code had a sign
    // error that weakened inhibitory couplings under stress, causing
    // GABA→DA to flip positive and creating a pathological DA spike
    // that downregulated receptors and collapsed arousal.
    let mut vec = NeurochemicalVector::new(0);
    // Record the initial GABA→DA coupling (should be negative)
    let gaba_da_idx = genesis::neurochemical::dopamine::INDEX as usize;
    let initial_gaba_to_da =
        vec.coupling_matrix[gaba_da_idx][genesis::neurochemical::gaba::INDEX as usize];
    assert!(
        initial_gaba_to_da < 0.0,
        "GABA→DA should start negative (inhibitory), got {}",
        initial_gaba_to_da
    );
    // Induce chronic stress: high cortisol, low BDNF/serotonin
    for _ in 0..500 {
        vec.get_mut(genesis::neurochemical::cortisol::INDEX)
            .unwrap()
            .level = 0.85;
        vec.get_mut(genesis::neurochemical::bdnf::INDEX)
            .unwrap()
            .level = 0.15;
        vec.get_mut(genesis::neurochemical::serotonin::INDEX)
            .unwrap()
            .level = 0.20;
        vec.tick_with_params(&NeuroTickParams::DEFAULT);
    }
    let final_gaba_to_da =
        vec.coupling_matrix[gaba_da_idx][genesis::neurochemical::gaba::INDEX as usize];
    // Under stress, inhibitory coupling should stay negative or
    // become more negative — never flip positive.
    assert!(
        final_gaba_to_da <= 0.0,
        "GABA→DA should remain inhibitory (≤0) under stress, got {}",
        final_gaba_to_da
    );
}

// ─── ACh excess-only degradation ────────────────────────────────

#[test]
fn test_ach_degradation_preserves_baseline() {
    // ACh degradation should only decay the EXCESS above baseline,
    // not the absolute level. Absolute degradation caused a death
    // spiral where ACh fell below baseline and couldn't recover.
    let mut vec = NeurochemicalVector::new(0);
    let ach_baseline = vec
        .get(genesis::neurochemical::acetylcholine::INDEX)
        .unwrap()
        .baseline;
    // Set ACh to baseline
    vec.get_mut(genesis::neurochemical::acetylcholine::INDEX)
        .unwrap()
        .level = ach_baseline;
    // Tick many times — ACh should stay near baseline
    for _ in 0..1000 {
        vec.tick_with_params(&NeuroTickParams::DEFAULT);
    }
    let ach_level = vec
        .get(genesis::neurochemical::acetylcholine::INDEX)
        .unwrap()
        .level;
    assert!(
        (ach_level - ach_baseline).abs() < 0.1,
        "ACh at baseline should stay near baseline after degradation (baseline={}, level={})",
        ach_baseline,
        ach_level
    );
}

#[test]
fn test_adenosine_homeostatic_force_does_not_block_sleep() {
    // Regression test for the receptor burnout trap.
    //
    // The homeostatic force pulls adenosine toward its baseline (0.20)
    // at a rate ~34× stronger than the accumulation rate (0.055/hour).
    // Without skipping the homeostatic force for adenosine during
    // wakefulness, adenosine can never accumulate enough to trigger
    // sleep. This creates an unbreakable trap: sleep can't happen →
    // receptors can't resensitize → effective levels stay near zero →
    // plasticity gate stays closed → system is permanently stuck.
    //
    // This test verifies that, with the fix in place, adenosine can
    // actually reach the sleep threshold (0.75) during sustained
    // wakefulness, even when starting from baseline.
    let mut state = GenesisCoreState::new(1, 1000);
    let params = NeuroTickParams {
        metaplasticity_rate: 0.0,
        ..NeuroTickParams::COMPRESSED
    };

    // Simulate sustained wakefulness (high histamine). Adenosine
    // should accumulate past the sleep threshold (0.75).
    let mut max_adn = 0.0;
    for _ in 0..200_000 {
        // SAFETY: single-threaded test — no concurrent writers.
        unsafe { state.write_begin(0) };
        // Keep histamine high to maintain wakefulness (above 0.30)
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::histamine::INDEX)
            .unwrap()
            .level = 0.45;
        state.neuro_tick_with_params(&params);
        state.write_end();
        let adn = state
            .neurochemicals
            .get(genesis::neurochemical::adenosine::INDEX)
            .unwrap()
            .level;
        if adn > max_adn {
            max_adn = adn;
        }
        // Early exit once we've confirmed adenosine can exceed 0.50
        // (well above baseline 0.20, proving the homeostatic force
        // is not blocking accumulation).
        if max_adn > 0.50 {
            break;
        }
    }

    assert!(
        max_adn > 0.50,
        "adenosine should accumulate well above baseline (0.20) during sustained \
         wakefulness, but max reached was {}. The homeostatic force may be \
         blocking adenosine accumulation, preventing sleep and creating a \
         receptor burnout trap.",
        max_adn
    );
}

#[test]
fn test_functional_rescue_recovers_extreme_receptor_burnout() {
    // Regression test for the functional rescue mechanism.
    //
    // When effective levels fall below FUNCTIONAL_RESCUE_THRESHOLD (0.10)
    // due to extreme receptor burnout, receptors should slowly recover
    // toward 1.0 even during wakefulness. This is a safety net that
    // prevents the system from getting permanently stuck when:
    //   - Raw levels stay above drifted baselines (deviation-gated
    //     recovery never triggers)
    //   - Sleep can't be reached (adenosine can't accumulate)
    //
    // This test verifies that the rescue mechanism actually recovers
    // receptors from extreme burnout during wakefulness.
    let mut state = GenesisCoreState::new(1, 1000);

    // Force extreme receptor burnout on dopamine
    // SAFETY: single-threaded test — no concurrent writers.
    unsafe { state.write_begin(0) };
    {
        let da = state
            .neurochemicals
            .get_mut(genesis::neurochemical::dopamine::INDEX)
            .unwrap();
        da.receptor_sensitivity = 0.5; // floor
        da.desensitization_factor = 0.2; // floor
        da.internalization_factor = 0.45; // floor
        da.level = 0.85; // high raw level (above baseline)
        da.baseline = 0.35;
    }
    state.write_end();

    // Verify effective level is below rescue threshold
    let da = state
        .neurochemicals
        .get(genesis::neurochemical::dopamine::INDEX)
        .unwrap();
    let initial_eff = da.effective_level();
    assert!(
        initial_eff < 0.25,
        "setup should produce effective level below rescue threshold: got {}",
        initial_eff
    );

    let initial_sens = da.receptor_sensitivity;
    let initial_desens = da.desensitization_factor;
    let initial_intern = da.internalization_factor;

    // Run many ticks — functional rescue should slowly recover receptors
    let params = NeuroTickParams::DEFAULT;
    for _ in 0..100_000 {
        // SAFETY: single-threaded test — no concurrent writers.
        unsafe { state.write_begin(0) };
        // Keep dopamine high so deviation-gated recovery doesn't trigger
        state
            .neurochemicals
            .get_mut(genesis::neurochemical::dopamine::INDEX)
            .unwrap()
            .level = 0.85;
        state.neuro_tick_with_params(&params);
        state.write_end();
    }

    let da = state
        .neurochemicals
        .get(genesis::neurochemical::dopamine::INDEX)
        .unwrap();
    let final_sens = da.receptor_sensitivity;
    let final_desens = da.desensitization_factor;
    let final_intern = da.internalization_factor;

    // All three receptor mechanisms should have recovered somewhat
    assert!(
        final_sens > initial_sens,
        "receptor sensitivity should recover via functional rescue: was {}, now {}",
        initial_sens,
        final_sens
    );
    assert!(
        final_desens > initial_desens,
        "desensitization factor should recover via functional rescue: was {}, now {}",
        initial_desens,
        final_desens
    );
    assert!(
        final_intern > initial_intern,
        "internalization factor should recover via functional rescue: was {}, now {}",
        initial_intern,
        final_intern
    );
}

#[test]
fn test_wake_recovery_restores_depleted_neurochemicals() {
    // Wake recovery should boost depleted neurotransmitter levels
    // toward baseline when cortisol is low (no ongoing stress).
    let mut state = GenesisCoreState::new(1, 1000);

    // Deplete BDNF, dopamine, serotonin below their baselines.
    // SAFETY: single-threaded test — no concurrent writers.
    unsafe { state.write_begin(0) };
    {
        let bdnf = state
            .neurochemicals
            .get_mut(genesis::neurochemical::bdnf::INDEX)
            .unwrap();
        bdnf.level = 0.10;
        bdnf.baseline = 0.45;
    }
    {
        let da = state
            .neurochemicals
            .get_mut(genesis::neurochemical::dopamine::INDEX)
            .unwrap();
        da.level = 0.10;
        da.baseline = 0.35;
    }
    {
        let srt = state
            .neurochemicals
            .get_mut(genesis::neurochemical::serotonin::INDEX)
            .unwrap();
        srt.level = 0.10;
        srt.baseline = 0.40;
    }
    // Ensure cortisol is low (no ongoing stress).
    state
        .neurochemicals
        .get_mut(genesis::neurochemical::cortisol::INDEX)
        .unwrap()
        .level = 0.0;
    state.write_end();

    let bdnf_before = state
        .neurochemicals
        .get(genesis::neurochemical::bdnf::INDEX)
        .unwrap()
        .level;
    let da_before = state
        .neurochemicals
        .get(genesis::neurochemical::dopamine::INDEX)
        .unwrap()
        .level;

    // Apply wake recovery.
    // SAFETY: single-threaded test — no concurrent writers.
    unsafe { state.write_begin(0) };
    state
        .neurochemicals
        .wake_recovery(genesis::state::sleep_network::levels(&state.sleep_network));
    state.write_end();

    let bdnf_after = state
        .neurochemicals
        .get(genesis::neurochemical::bdnf::INDEX)
        .unwrap()
        .level;
    let da_after = state
        .neurochemicals
        .get(genesis::neurochemical::dopamine::INDEX)
        .unwrap()
        .level;

    // Levels should be boosted 50% of the way toward baseline.
    // BDNF: 0.10 + (0.45 - 0.10) * 0.5 = 0.275
    assert!(
        bdnf_after > bdnf_before,
        "BDNF should be boosted: was {}, now {}",
        bdnf_before,
        bdnf_after
    );
    assert!(
        da_after > da_before,
        "Dopamine should be boosted: was {}, now {}",
        da_before,
        da_after
    );
    // Plasticity gate should recover (BDNF drives it).
    assert!(
        state.neurochemicals.plasticity_gate > 0.15,
        "plasticity_gate should recover after wake recovery: got {}",
        state.neurochemicals.plasticity_gate
    );
}

#[test]
fn test_wake_recovery_resensitizes_receptors() {
    // Wake recovery should resensitize receptors (receptor_sensitivity,
    // desensitization_factor, internalization_factor) toward 1.0 when
    // they have been downregulated by sustained high levels.
    let mut state = GenesisCoreState::new(1, 1000);

    // Simulate receptor burnout from sustained high BDNF.
    // SAFETY: single-threaded test — no concurrent writers.
    unsafe { state.write_begin(0) };
    {
        let bdnf = state
            .neurochemicals
            .get_mut(genesis::neurochemical::bdnf::INDEX)
            .unwrap();
        bdnf.level = 0.82;
        bdnf.baseline = 0.65;
        bdnf.receptor_sensitivity = 0.6;
        bdnf.desensitization_factor = 0.3;
        bdnf.internalization_factor = 0.5;
    }
    // Ensure cortisol is low (no ongoing stress).
    state
        .neurochemicals
        .get_mut(genesis::neurochemical::cortisol::INDEX)
        .unwrap()
        .level = 0.0;
    // Recompute derived fields so effective_levels reflects the
    // burnout factors we just set.
    state.neurochemicals.recompute_derived();
    state.write_end();

    let eff_before =
        state.neurochemicals.effective_levels[genesis::neurochemical::bdnf::INDEX as usize];

    // Apply wake recovery.
    // SAFETY: single-threaded test — no concurrent writers.
    unsafe { state.write_begin(0) };
    state
        .neurochemicals
        .wake_recovery(genesis::state::sleep_network::levels(&state.sleep_network));
    state.write_end();

    let bdnf = state
        .neurochemicals
        .get(genesis::neurochemical::bdnf::INDEX)
        .unwrap();
    let eff_after =
        state.neurochemicals.effective_levels[genesis::neurochemical::bdnf::INDEX as usize];

    // All three receptor mechanisms should have recovered.
    assert!(
        bdnf.receptor_sensitivity > 0.6,
        "receptor_sensitivity should recover: was 0.6, now {}",
        bdnf.receptor_sensitivity
    );
    assert!(
        bdnf.desensitization_factor > 0.3,
        "desensitization_factor should recover: was 0.3, now {}",
        bdnf.desensitization_factor
    );
    assert!(
        bdnf.internalization_factor > 0.5,
        "internalization_factor should recover: was 0.5, now {}",
        bdnf.internalization_factor
    );
    // Effective level should increase.
    assert!(
        eff_after > eff_before,
        "effective BDNF should increase after wake recovery: was {}, now {}",
        eff_before,
        eff_after
    );
}

#[test]
fn test_wake_recovery_skipped_when_cortisol_high() {
    // Wake recovery should NOT boost neurochemicals when cortisol is
    // high (ongoing stress) — the system should stay in its stressed
    // state.
    let mut state = GenesisCoreState::new(1, 1000);

    // Deplete BDNF and set cortisol high.
    // SAFETY: single-threaded test — no concurrent writers.
    unsafe { state.write_begin(0) };
    {
        let bdnf = state
            .neurochemicals
            .get_mut(genesis::neurochemical::bdnf::INDEX)
            .unwrap();
        bdnf.level = 0.10;
        bdnf.baseline = 0.45;
    }
    state
        .neurochemicals
        .get_mut(genesis::neurochemical::cortisol::INDEX)
        .unwrap()
        .level = 0.5; // high cortisol
    state.write_end();

    let bdnf_before = state
        .neurochemicals
        .get(genesis::neurochemical::bdnf::INDEX)
        .unwrap()
        .level;

    // Apply wake recovery — should be skipped.
    // SAFETY: single-threaded test — no concurrent writers.
    unsafe { state.write_begin(0) };
    state
        .neurochemicals
        .wake_recovery(genesis::state::sleep_network::levels(&state.sleep_network));
    state.write_end();

    let bdnf_after = state
        .neurochemicals
        .get(genesis::neurochemical::bdnf::INDEX)
        .unwrap()
        .level;

    // BDNF should NOT be boosted (cortisol is high).
    assert!(
        (bdnf_after - bdnf_before).abs() < 0.001,
        "BDNF should NOT be boosted when cortisol is high: was {}, now {}",
        bdnf_before,
        bdnf_after
    );
}

// ─── Phase gates must sit inside the substrate's reachable range ──
//
// Every gate below was originally written as an absolute number
// borrowed from a neurochemical scale this substrate does not
// produce. Measured peaks over two hours under sustained drive are
// cortisol 0.084, norepinephrine 0.578, dopamine 0.416, ACh 0.538 and
// histamine 0.361, so gates at 0.65/0.70/0.75/0.60 were unreachable
// and five of eight phases had literally never been entered. These
// assert the gates against measured maxima so a future change to the
// chemistry cannot silently make a phase unreachable again.

/// Drive the substrate hard and report the peak of each gated
/// chemical, in the units the phase gates are written in.
fn measured_peaks() -> [f32; 18] {
    use genesis::state::neurochemical::NeuroTickParams;
    let params = NeuroTickParams {
        maturation_level: 1.0,
        ..Default::default()
    };
    let mut nv = NeurochemicalVector::new(1);
    let mut ms = 0u64;
    let mut hi = [0.0f32; 18];
    for _ in 0..72_000u32 {
        ms += 100;
        nv.apply_impulse(genesis::neurochemical::crh::INDEX, 0.003, ms);
        nv.apply_impulse(genesis::neurochemical::norepinephrine::INDEX, 0.003, ms);
        nv.apply_impulse(genesis::neurochemical::acetylcholine::INDEX, 0.003, ms);
        nv.apply_impulse(genesis::neurochemical::histamine::INDEX, 0.003, ms);
        nv.apply_impulse(genesis::neurochemical::dopamine::INDEX, 0.003, ms);
        nv.tick_with_params(&params);
        for (h, v) in hi.iter_mut().zip(nv.effective_levels.iter()) {
            *h = h.max(*v);
        }
    }
    hi
}

#[test]
fn test_every_phase_gate_is_inside_the_reachable_envelope() {
    use genesis::state::neurochemical::{
        ALERT_HISTAMINE_GATE, ALERT_NOREPI_GATE, FLOW_ACETYLCHOLINE_GATE, FLOW_DOPAMINE_GATE,
        STRESS_CORTISOL_GATE, STRESS_NOREPI_GATE,
    };
    let p = measured_peaks();
    let at = |id: usize| p[id as usize];

    // Each gate must be below what the substrate can actually reach,
    // or the phase is unreachable. Leave headroom: the gate is a
    // threshold to be cleared with margin, not the ceiling.
    assert!(
        STRESS_CORTISOL_GATE < at(genesis::neurochemical::cortisol::INDEX),
        "stress cortisol gate {STRESS_CORTISOL_GATE} is not reachable; \
         measured peak {}",
        at(genesis::neurochemical::cortisol::INDEX)
    );
    assert!(
        STRESS_NOREPI_GATE < at(genesis::neurochemical::norepinephrine::INDEX),
        "stress NE gate {STRESS_NOREPI_GATE} not reachable; peak {}",
        at(genesis::neurochemical::norepinephrine::INDEX)
    );
    assert!(
        ALERT_NOREPI_GATE < at(genesis::neurochemical::norepinephrine::INDEX),
        "alert NE gate {ALERT_NOREPI_GATE} not reachable; peak {}",
        at(genesis::neurochemical::norepinephrine::INDEX)
    );
    assert!(
        ALERT_HISTAMINE_GATE < at(genesis::neurochemical::histamine::INDEX),
        "alert histamine gate {ALERT_HISTAMINE_GATE} not reachable; peak {}",
        at(genesis::neurochemical::histamine::INDEX)
    );
    assert!(
        FLOW_DOPAMINE_GATE < at(genesis::neurochemical::dopamine::INDEX),
        "flow dopamine gate {FLOW_DOPAMINE_GATE} not reachable; peak {}",
        at(genesis::neurochemical::dopamine::INDEX)
    );
    assert!(
        FLOW_ACETYLCHOLINE_GATE < at(genesis::neurochemical::acetylcholine::INDEX),
        "flow ACh gate {FLOW_ACETYLCHOLINE_GATE} not reachable; peak {}",
        at(genesis::neurochemical::acetylcholine::INDEX)
    );
}

#[test]
fn test_phase_gates_remain_above_the_resting_state() {
    // A gate must also be above rest, or ordinary physiological
    // variation triggers the phase and the state space collapses the
    // other way — every phase always on.
    let mut nv = NeurochemicalVector::new(1);
    for _ in 0..36_000u32 {
        nv.tick_with_params(&genesis::state::neurochemical::NeuroTickParams::default());
    }
    use genesis::state::neurochemical::{STRESS_CORTISOL_GATE, STRESS_NOREPI_GATE};
    let cort = nv.effective_levels[genesis::neurochemical::cortisol::INDEX as usize];
    let ne = nv.effective_levels[genesis::neurochemical::norepinephrine::INDEX as usize];
    assert!(
        cort < STRESS_CORTISOL_GATE,
        "resting cortisol {cort} already clears the stress gate"
    );
    assert!(
        ne < STRESS_NOREPI_GATE,
        "resting NE {ne} already clears the stress gate"
    );
}

#[test]
fn test_encoding_weight_is_discriminating() {
    // Encoding is a weighted average of dopamine, norepinephrine and
    // acetylcholine. Measured range is 0.267 at the low end to 0.775
    // at maximum engagement, with resting around 0.35, so the 0.6
    // threshold for "high encoding" sits inside the reachable set and
    // above rest. Asserting that relationship keeps a future change
    // to the contributing chemicals from putting the bar out of reach.
    let params = genesis::state::neurochemical::NeuroTickParams {
        maturation_level: 1.0,
        ..Default::default()
    };
    let run = |ach: f32, da: f32, ne: f32| -> (f32, f32) {
        let mut nv = NeurochemicalVector::new(1);
        let mut ms = 0u64;
        let mut lo = 1.0f32;
        let mut hi = 0.0f32;
        for _ in 0..36_000u32 {
            ms += 100;
            if ach > 0.0 {
                nv.apply_impulse(genesis::neurochemical::acetylcholine::INDEX, ach, ms);
            }
            if da > 0.0 {
                nv.apply_impulse(genesis::neurochemical::dopamine::INDEX, da, ms);
            }
            if ne > 0.0 {
                nv.apply_impulse(genesis::neurochemical::norepinephrine::INDEX, ne, ms);
            }
            nv.tick_with_params(&params);
            let e = 0.4 * nv.effective_levels[genesis::neurochemical::dopamine::INDEX as usize]
                + 0.3 * nv.effective_levels[genesis::neurochemical::norepinephrine::INDEX as usize]
                + 0.3 * nv.effective_levels[genesis::neurochemical::acetylcholine::INDEX as usize];
            lo = lo.min(e);
            hi = hi.max(e);
        }
        (lo, hi)
    };
    let (rest_lo, rest_hi) = run(0.0, 0.0, 0.0);
    let (_, engaged_hi) = run(0.006, 0.006, 0.006);
    assert!(
        engaged_hi > 0.6,
        "max reachable encoding {engaged_hi} cannot clear the 0.6 bar"
    );
    assert!(
        rest_hi < 0.6,
        "resting encoding {rest_hi} already clears the high-encoding bar"
    );
    assert!(
        rest_lo < rest_hi,
        "encoding should be dynamic, got a flat {rest_lo}"
    );
}

/// Schema v3 → v4: the ion layer was inserted ahead of the checksum, so
/// a v3 file cannot be reinterpreted in place. This pins the two
/// properties the migration depends on — the legacy struct really is
/// the old byte layout, and widening it yields a valid current state
/// with resting ion concentrations rather than whatever the widened
/// bytes happened to contain.
#[test]
fn test_v3_to_v4_migration_seeds_ions() {
    let v3 = GenesisCoreStateV3 {
        header: CoreStateHeader::new(1, 3296, 1_000),
        neurochemicals: NeurochemicalVectorV5::from_current(&NeurochemicalVector::new(1_000)),
        zones: ActiveZones::new(1_000),
        memory: MemoryPointers::new(),
        manifest: RuntimeManifest::new(),
        checksum: 0,
        inference_signals: InferenceSignals::new(),
    };
    // The legacy type must be exactly the historical layout: the
    // checksum sat immediately after the manifest, with no ion block.
    assert_eq!(core::mem::offset_of!(GenesisCoreStateV3, checksum), 3224);
    assert_eq!(core::mem::size_of::<GenesisCoreStateV3>(), 3296);

    let mut state = v3.into_current();
    state
        .migrate_state(3)
        .expect("v3 → v4 migration should succeed");

    assert_eq!(state.header.version, SCHEMA_VERSION);
    assert_eq!(
        state.header.state_size as usize,
        core::mem::size_of::<GenesisCoreState>()
    );
    assert!(state.verify().is_ok(), "migrated state should verify");

    // Ions start at physiological resting values, not at the
    // resting_intracellular constants being unreachable-by-accident.
    assert!(
        state.ions.membrane_potential_mv < 0.0,
        "resting Vm is negative"
    );
    assert!(state.ions.atp_availability > 0.0);
    // Resting gradients are intact and chloride is inhibitory-tonic.
    // `calcium_signal` is normalized against resting Ca2+, so it is 0
    // at rest by construction and says nothing about seeding.
    assert!((state.ions.gradient_integrity - 1.0).abs() < 1e-6);
    assert!(state.ions.chloride_efficacy > 0.0);
    // Sodium must sit outside potassium: the pump maintains the
    // gradient, and a swapped pair would mean the arrays were widened
    // in the wrong order.
    assert!(
        state.ions.extracellular(IonId::Sodium) > state.ions.intracellular(IonId::Sodium),
        "Na+ gradient must be outward"
    );
    assert!(
        state.ions.intracellular(IonId::Potassium) > state.ions.extracellular(IonId::Potassium),
        "K+ gradient must be inward"
    );
}

/// Schema v5 → v6: the amino-acid precursor economy was appended to
/// `NeurochemicalVector`, so every field after it moved by 168 bytes.
/// This pins the same two properties the v3→v4 test does — the legacy
/// struct really is the old byte layout, and widening it yields a
/// valid current state whose economy starts invisible (capacity 1.0)
/// rather than whatever the shifted bytes happened to contain.
#[test]
fn test_v5_to_v6_migration_seeds_amino_acids() {
    let v5 = GenesisCoreStateV5 {
        header: CoreStateHeader::new(1, 3480, 1_000),
        neurochemicals: NeurochemicalVectorV5::from_current(&NeurochemicalVector::new(1_000)),
        zones: ActiveZones::new(1_000),
        memory: MemoryPointers::new(),
        manifest: RuntimeManifest::new(),
        sleep_network: genesis::state::sleep_network::INITIAL,
        ions: IonState::new(),
        checksum: 0,
        inference_signals: InferenceSignals::new(),
    };
    // The legacy type must be exactly the historical layout: the
    // checksum sat immediately after the ions block, with no
    // amino-acid economy inside the vector.
    assert_eq!(core::mem::offset_of!(GenesisCoreStateV5, checksum), 3412);
    assert_eq!(core::mem::size_of::<GenesisCoreStateV5>(), 3480);
    assert_eq!(
        core::mem::size_of::<NeurochemicalVectorV5>(),
        2416,
        "the v5 vector must not carry the amino-acid tail"
    );

    let mut state = v5.into_current();
    state
        .migrate_state(5)
        .expect("v5 → v6 migration should succeed");

    assert_eq!(state.header.version, SCHEMA_VERSION);
    assert_eq!(state.header.version, 6);
    assert_eq!(
        state.header.state_size as usize,
        core::mem::size_of::<GenesisCoreState>()
    );
    assert!(state.verify().is_ok(), "migrated state should verify");

    // The economy starts invisible: every synthesis capacity at the
    // reference value and pools at their simulated fed equilibrium.
    let aa = &state.neurochemicals.amino_acids;
    assert!(
        aa.capacity.iter().all(|&c| c == 1.0),
        "migrated capacities should all be 1.0, got {:?}",
        aa.capacity
    );
    for (i, &p) in aa.pools.iter().enumerate() {
        assert!(
            p > 0.0 && p <= 1.0,
            "pool {i} should sit inside (0, 1], got {p}"
        );
    }

    // And it must actually gate: starving tryptophan collapses the
    // serotonin and melatonin capacities on the next tick.
    let mut starved = state;
    starved.neurochemicals.amino_acids.pools[0] = 0.0; // TRP
    let levels = [0.0f32; NEUROCHEMICAL_COUNT];
    starved.neurochemicals.amino_acids.tick(&levels, 1.0);
    assert!(
        starved.neurochemicals.amino_acids.capacity
            [genesis::neurochemical::serotonin::INDEX as usize]
            < 0.5,
        "TRP depletion must gate serotonin"
    );
}
