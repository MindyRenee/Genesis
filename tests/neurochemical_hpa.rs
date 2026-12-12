//! Regression tests for the HPA axis cascade and global_tone IPC clamp.
//!
//! ## HPA cascade maturation gating
//!
//! The Rust HPA cascade (CRH → ACTH → cortisol) is maturation-gated
//! via the stress hyporesponsive period (SHRP). At maturation 0.0,
//! the cascade is fully dormant — CRH impulses must NOT produce
//! cortisol. At maturation 1.0, the cascade is fully online.
//!
//! This is the architectural contract that the Python emotional
//! regulator relies on: it sends CRH impulses (the stress signal),
//! and the Rust cascade handles cortisol production with proper
//! maturation gating. If the cascade fails to gate at maturation 0,
//! the SHRP protection is broken and the developing brain is exposed
//! to cortisol's neurotoxic effects.
//!
//! ## global_tone IPC clamp
//!
//! `global_tone` is the mean of effective levels, each in [0, 2].
//! The Rust internal state clamps it to [0, 2]. The IPC
//! GET_NEURO_SUMMARY handler must use the same range — clamping to
//! [-1, 1] truncates values above 1.0 in extreme states, causing
//! the Python cognitive mind to see a different value than the Rust
//! daemon stores.

use genesis::state::neurochemical::{
    NeuroTickParams, Neurochemical, NeurochemicalId, NeurochemicalVector,
};
use genesis::state::sanitize::finite_clamp;

// ─── HPA cascade maturation gating ─────────────────────────────

/// At maturation 0.0 (newborn / SHRP), CRH impulses must NOT
/// produce cortisol. The entire cascade is dormant.
#[test]
fn test_hpa_cascade_dormant_at_zero_maturation() {
    let mut neuro = NeurochemicalVector::new(0);

    // Drive CRH up with a strong impulse
    neuro.apply_impulse_capped(NeurochemicalId::CRH, 0.5, 0);
    neuro.recompute_derived();

    // Tick with maturation = 0.0 (SHRP)
    let params = NeuroTickParams {
        maturation_level: 0.0,
        ..NeuroTickParams::DEFAULT
    };

    // Run several ticks to allow the cascade to propagate
    for _ in 0..100 {
        neuro.tick_with_params(&params);
    }

    let cortisol = neuro.chemicals[NeurochemicalId::Cortisol as usize].level;
    let acth = neuro.acth_level;

    // CRH may be elevated (the impulse was applied), but ACTH and
    // cortisol must remain at zero — the cascade is gated by
    // maturation.
    assert!(acth < 0.01, "ACTH must be ~0 at maturation=0, got {acth}");
    assert!(
        cortisol < 0.01,
        "Cortisol must be ~0 at maturation=0 (SHRP), got {cortisol}"
    );
}

/// At maturation 1.0 (mature), CRH impulses MUST produce cortisol
/// through the cascade. This verifies the cascade is functional.
#[test]
fn test_hpa_cascade_active_at_full_maturation() {
    let mut neuro = NeurochemicalVector::new(0);

    // Drive CRH up with a strong impulse
    neuro.apply_impulse_capped(NeurochemicalId::CRH, 0.5, 0);
    neuro.recompute_derived();

    // Tick with maturation = 1.0 (fully mature)
    let params = NeuroTickParams {
        maturation_level: 1.0,
        noise_amplitude: 0.0, // deterministic
        ..NeuroTickParams::DEFAULT
    };

    // Run enough ticks for the cascade to propagate:
    // CRH → ACTH (~5s at rate 0.2/s) → cortisol (~100s at rate 0.01/s)
    // At 10 Hz, 100 seconds = 1000 ticks. Run 2000 to be safe.
    for _ in 0..2000 {
        // Re-apply CRH impulse periodically to sustain the signal
        neuro.apply_impulse_capped(NeurochemicalId::CRH, 0.01, 0);
        neuro.tick_with_params(&params);
    }

    let cortisol = neuro.chemicals[NeurochemicalId::Cortisol as usize].level;
    let acth = neuro.acth_level;

    // ACTH should be elevated (CRH drives it)
    assert!(
        acth > 0.01,
        "ACTH must be elevated at maturation=1.0 with CRH drive, got {acth}"
    );
    // Cortisol should be elevated (ACTH drives it)
    assert!(
        cortisol > 0.01,
        "Cortisol must be elevated at maturation=1.0 with CRH drive, got {cortisol}"
    );
}

/// At maturation 0.5 (partial), the cascade should be partially
/// active — cortisol production is attenuated but not zero.
#[test]
fn test_hpa_cascade_partial_at_half_maturation() {
    let mut neuro_half = NeurochemicalVector::new(0);
    let mut neuro_full = NeurochemicalVector::new(0);

    // Drive CRH up in both
    neuro_half.apply_impulse_capped(NeurochemicalId::CRH, 0.5, 0);
    neuro_full.apply_impulse_capped(NeurochemicalId::CRH, 0.5, 0);
    neuro_half.recompute_derived();
    neuro_full.recompute_derived();

    let params_half = NeuroTickParams {
        maturation_level: 0.5,
        noise_amplitude: 0.0,
        ..NeuroTickParams::DEFAULT
    };
    let params_full = NeuroTickParams {
        maturation_level: 1.0,
        noise_amplitude: 0.0,
        ..NeuroTickParams::DEFAULT
    };

    for _ in 0..2000 {
        neuro_half.apply_impulse_capped(NeurochemicalId::CRH, 0.01, 0);
        neuro_full.apply_impulse_capped(NeurochemicalId::CRH, 0.01, 0);
        neuro_half.tick_with_params(&params_half);
        neuro_full.tick_with_params(&params_full);
    }

    let cortisol_half = neuro_half.chemicals[NeurochemicalId::Cortisol as usize].level;
    let cortisol_full = neuro_full.chemicals[NeurochemicalId::Cortisol as usize].level;

    // Half maturation should produce less cortisol than full
    assert!(
        cortisol_half < cortisol_full,
        "Half maturation ({cortisol_half}) should produce less cortisol than full ({cortisol_full})"
    );
    // But not zero — the cascade is partially active
    assert!(
        cortisol_half > 0.001,
        "Half maturation should produce some cortisol, got {cortisol_half}"
    );
}

// ─── global_tone IPC clamp range ───────────────────────────────

/// The IPC GET_NEURO_SUMMARY handler must clamp global_tone to
/// [0, 2], matching the Rust internal state's range. The previous
/// clamp of [-1, 1] truncated values above 1.0 in extreme states.
///
/// This test verifies the clamp range directly — the IPC handler
/// uses `finite_clamp(state.neurochemicals.global_tone, 0.0, 2.0)`,
/// which must preserve values in [0, 2] and reject NaN.
#[test]
fn test_global_tone_ipc_clamp_preserves_full_range() {
    // Verify finite_clamp with [0, 2] preserves values in the full range
    assert_eq!(finite_clamp(0.0, 0.0, 2.0), 0.0);
    assert_eq!(finite_clamp(0.5, 0.0, 2.0), 0.5);
    assert_eq!(finite_clamp(1.0, 0.0, 2.0), 1.0);
    assert_eq!(finite_clamp(1.5, 0.0, 2.0), 1.5);
    assert_eq!(finite_clamp(2.0, 0.0, 2.0), 2.0);
    // Above 2.0 clamps to 2.0
    assert_eq!(finite_clamp(3.0, 0.0, 2.0), 2.0);
    // Below 0.0 clamps to 0.0
    assert_eq!(finite_clamp(-0.5, 0.0, 2.0), 0.0);
    // NaN returns 0.0 (the min)
    assert_eq!(finite_clamp(f32::NAN, 0.0, 2.0), 0.0);
}

/// Verify that global_tone can actually exceed 1.0 in the Rust
/// internal state (the scenario the old IPC clamp would truncate).
/// This happens when effective levels are high across most chemicals.
#[test]
fn test_global_tone_can_exceed_one() {
    let mut neuro = NeurochemicalVector::new(0);

    // Push all chemicals to high levels with high receptor sensitivity
    for chem in neuro.chemicals.iter_mut().take(18) {
        chem.level = 0.9;
        chem.receptor_sensitivity = 1.5;
        chem.desensitization_factor = 1.0;
        chem.internalization_factor = 1.0;
    }
    neuro.recompute_derived();

    // global_tone is the mean of effective levels
    let gt = neuro.global_tone;
    assert!(
        gt > 1.0,
        "global_tone should exceed 1.0 with high levels + sensitivity, got {gt}"
    );
    assert!(gt <= 2.0, "global_tone must not exceed 2.0, got {gt}");
}

// ─── CRH impulse routing through the cascade ───────────────────

/// Verify that CRH impulses (from the Python regulator or
/// interoception) route through the HPA cascade to produce
/// cortisol, and that the cascade's negative feedback prevents
/// runaway.
#[test]
fn test_crh_impulse_routes_through_cascade() {
    let mut neuro = NeurochemicalVector::new(0);

    let params = NeuroTickParams {
        maturation_level: 1.0,
        noise_amplitude: 0.0,
        ..NeuroTickParams::DEFAULT
    };

    // Phase 1: Apply CRH impulse and verify cortisol rises. The cascade
    // is delayed on the endocrine timescale — pituitary ACTH responds
    // over ~1 min and plasma cortisol peaks ~20-30 min after the
    // stimulus (then clears with a ~66 min half-life) — so the peak
    // lands well after the impulse tick and must be tracked rather than
    // sampled at a fixed time.
    neuro.apply_impulse_capped(NeurochemicalId::CRH, 0.3, 0);
    let mut cortisol_peak = 0.0f32;
    for _ in 0..3000 {
        neuro.tick_with_params(&params);
        let c = neuro.chemicals[NeurochemicalId::Cortisol as usize].level;
        if c > cortisol_peak {
            cortisol_peak = c;
        }
    }
    assert!(
        cortisol_peak > 0.01,
        "Cortisol should rise after CRH impulse, got {cortisol_peak}"
    );

    // Phase 2: Stop CRH impulse and verify cortisol decays
    // (negative feedback + clearance)
    for _ in 0..20_000 {
        neuro.tick_with_params(&params);
    }

    let cortisol_after = neuro.chemicals[NeurochemicalId::Cortisol as usize].level;
    assert!(
        cortisol_after < cortisol_peak,
        "Cortisol should decay after CRH stops: peak={cortisol_peak}, after={cortisol_after}"
    );
}

/// Verify that cortisol stays bounded under sustained CRH drive —
/// the bound is the cascade's own saturation and clearance kinetics,
/// not a written ceiling.
#[test]
fn test_cortisol_bounded_under_sustained_crh() {
    let mut neuro = NeurochemicalVector::new(0);

    let params = NeuroTickParams {
        maturation_level: 1.0,
        noise_amplitude: 0.0,
        ..NeuroTickParams::DEFAULT
    };

    // Sustained CRH drive
    for _ in 0..5000 {
        neuro.apply_impulse_capped(NeurochemicalId::CRH, 0.05, 0);
        neuro.tick_with_params(&params);
    }

    let cortisol = neuro.chemicals[NeurochemicalId::Cortisol as usize].level;
    assert!(
        cortisol <= 0.80 + 0.001,
        "Cortisol must stay within its kinetic bound, got {cortisol}"
    );
}

/// Cortisol's allostatic baseline is emergent, not commanded.
///
/// Sustained HPA drive holds the level up; the baseline machinery
/// integrates that history and the operating point drifts toward it.
/// When the drive stops and the cascade lets the level fall, the
/// baseline follows down on the same slow timescale. Nothing writes
/// the set-point per advance — the waves and the cascade decide the
/// level, the chemistry decides where it learns to live.
#[test]
fn test_cortisol_baseline_emerges_from_sustained_load_and_recovers() {
    let mut neuro = NeurochemicalVector::new(0);

    let params = NeuroTickParams {
        maturation_level: 1.0,
        noise_amplitude: 0.0,
        ..NeuroTickParams::DEFAULT
    };

    // Phase 1: sustained CRH drive — the cascade holds cortisol up
    // long enough for the slow baseline integral to register the load.
    let mut peak_baseline = 0.0f32;
    let mut peak_level = 0.0f32;
    for _ in 0..40_000u32 {
        neuro.apply_impulse_capped(NeurochemicalId::CRH, 0.05, 0);
        neuro.tick_with_params(&params);
        let c = &neuro.chemicals[NeurochemicalId::Cortisol as usize];
        peak_baseline = peak_baseline.max(c.baseline);
        peak_level = peak_level.max(c.level);
    }
    assert!(
        peak_level > 0.05,
        "sustained CRH drive should hold cortisol up, peak level {peak_level}"
    );
    assert!(
        peak_baseline > 0.01,
        "baseline should drift up under sustained cortisol, got {peak_baseline}"
    );

    // Phase 2: drive stops — the level falls through clearance and
    // the baseline recovers toward the resting operating point.
    for _ in 0..80_000u32 {
        neuro.tick_with_params(&params);
    }
    let after = &neuro.chemicals[NeurochemicalId::Cortisol as usize];
    assert!(
        after.baseline < peak_baseline - 0.005,
        "baseline should recover after the load ends: peak={peak_baseline}, after={}",
        after.baseline
    );
    assert!(
        after.level < peak_level,
        "cortisol level should fall after drive stops: peak={peak_level}, after={}",
        after.level
    );
}

// ─── Vesicular depletion must not invert the dose-response ──────

/// Driving a chemical harder must not produce *less* of it.
///
/// The pool was depleted on the requested dose before delivery, so an
/// impulse the pool could not honour still emptied it. The chemical
/// then latched off: sustained stimulation was impossible, and
/// recovery was the only route back. Measured on CRH, driving 4x
/// harder produced 4x less signal.
#[test]
fn test_stronger_impulse_is_never_weaker_response() {
    let at = |imp: f32| -> f32 {
        let mut nv = NeurochemicalVector::new(1);
        let mut ms = 0u64;
        for _ in 0..20_000u32 {
            ms += 100;
            nv.apply_impulse_capped(NeurochemicalId::CRH, imp, ms);
            nv.tick_with_params(&NeuroTickParams::default());
        }
        nv.effective_levels[NeurochemicalId::CRH as usize]
    };
    let mild = at(0.0001);
    let heavy = at(0.0005);
    assert!(
        heavy >= mild,
        "a 5x stronger drive produced less signal: {mild} -> {heavy}"
    );
}

/// An exhausted pool must recover rather than latch off.
///
/// This is what the depletion ordering broke: once the pool hit zero,
/// further impulses were refused *and* kept depleting it, so nothing
/// but the slow recharge could restore it.
#[test]
fn test_exhausted_vesicular_pool_recovers() {
    let mut chem = Neurochemical::new(NeurochemicalId::CRH, 0);
    let mut ms = 0u64;
    // Drain it.
    for _ in 0..500u32 {
        ms += 100;
        chem.apply_impulse(0.05, ms);
    }
    assert!(
        chem.vesicular_pool < 0.5,
        "pool should be drained, was {}",
        chem.vesicular_pool
    );
    // A further impulse must not make progress toward permanently off.
    //
    // The pool is not exactly zero — a small residue remains — so a
    // little of the next impulse is still delivered and still charged.
    // What matters is that the drain cannot run away: the residual
    // depletion is proportional to what was delivered, which is
    // proportional to what was left, so it is self-limiting.
    let drained = chem.vesicular_pool;
    ms += 100;
    chem.apply_impulse(0.05, ms);
    let after = chem.vesicular_pool;
    // The residual depletion is bounded by what was left, so repeated
    // impulses approach zero geometrically rather than driving the pool
    // negative. Compare against the old behaviour, which charged the
    // full requested dose regardless of delivery and ran the pool to
    // zero and kept it there.
    let per_impulse = drained - after;
    assert!(
        per_impulse < drained * 0.05,
        "a drained pool must barely move: {drained} -> {after} \
         (per-impulse drain {per_impulse})"
    );
    // Many further impulses must not latch it off: the pool can always
    // be driven to and held at a small positive value, never driven
    // below zero, so the slow recharge always has somewhere to go.
    for _ in 0..2000u32 {
        ms += 100;
        chem.apply_impulse(0.05, ms);
        assert!(chem.vesicular_pool >= 0.0);
    }
    assert!(
        chem.vesicular_pool > 0.0,
        "pool latched off at exactly zero after sustained drive"
    );
}

/// The stress axis must remain responsive to stronger drive.
#[test]
fn test_hpa_axis_remains_monotone_in_drive() {
    let mut prev = 0.0f32;
    for imp in [0.00002f32, 0.0001, 0.0005, 0.002] {
        let mut nv = NeurochemicalVector::new(1);
        let mut ms = 0u64;
        for _ in 0..20_000u32 {
            ms += 100;
            nv.apply_impulse_capped(NeurochemicalId::CRH, imp, ms);
            nv.tick_with_params(&NeuroTickParams::default());
        }
        let acth = nv.acth_level;
        assert!(
            acth >= prev - 1e-6,
            "ACTH fell as drive rose at imp={imp}: {prev} -> {acth}"
        );
        prev = acth;
    }
}

/// A living HPA axis is never silent: with no CRH drive at all, the
/// circadian basal secretion must hold cortisol at a low nonzero
/// resting floor — tonic presence, not distress. The floor must also
/// stay below the stress gate so basal tone can never masquerade as
/// a stressor.
#[test]
fn test_basal_hpa_drive_holds_nonzero_resting_cortisol() {
    let mut neuro = NeurochemicalVector::new(0);
    let params = NeuroTickParams {
        maturation_level: 1.0,
        noise_amplitude: 0.0,
        ..NeuroTickParams::DEFAULT
    };

    // No CRH impulse anywhere — pure basal drive. Cortisol's
    // production/clearance equilibrium takes ~100 s to converge;
    // run 4000 ticks (400 s) to settle.
    for _ in 0..4000 {
        neuro.tick_with_params(&params);
    }

    let cortisol = neuro.chemicals[NeurochemicalId::Cortisol as usize].level;
    assert!(
        cortisol > 0.002,
        "basal HPA drive must hold a nonzero resting floor, got {cortisol}"
    );
    assert!(
        cortisol < 0.06,
        "resting cortisol must stay below the stress gate (0.06), got {cortisol}"
    );
}

/// The basal drive is circadian: the morning-surge phase must produce
/// more cortisol than the pre-dawn nadir. Set the phase directly —
/// the oscillator advances on a 24 h period, far too slow for ticks.
#[test]
fn test_basal_cortisol_is_circadian() {
    let params = NeuroTickParams {
        maturation_level: 1.0,
        noise_amplitude: 0.0,
        ..NeuroTickParams::DEFAULT
    };

    let settle = |phase: f32| -> f32 {
        let mut neuro = NeurochemicalVector::new(0);
        neuro.set_circadian_phase(phase);
        for _ in 0..4000 {
            // Pin the phase — the 24 h oscillator must not drift
            // during a short settling window.
            neuro.set_circadian_phase(phase);
            neuro.tick_with_params(&params);
        }
        neuro.chemicals[NeurochemicalId::Cortisol as usize].level
    };

    let nadir = settle(0.0); // 00:00 — biological nadir
    let peak = settle(0.375); // 09:00 — morning surge peak

    assert!(
        peak > 1.5 * nadir,
        "morning surge must exceed the nadir: nadir={nadir}, peak={peak}"
    );
}
