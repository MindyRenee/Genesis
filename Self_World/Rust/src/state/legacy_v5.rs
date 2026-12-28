//! Legacy schema v5 layout — the on-disk binary format of state files
//! written by Genesis binaries before schema v6.
//!
//! This module exists solely for **migration**: `MmapState::open`
//! decodes a v5 file through this `#[repr(C)]` type, then converts it
//! into the current [`GenesisCoreState`]. Schema v6 appended the
//! amino-acid precursor economy to [`NeurochemicalVector`], growing it
//! by 164 bytes and shifting every later field, so a v5 file cannot be
//! reinterpreted in place.
//!
//! [`NeurochemicalVectorV5`] is also the vector layout shared by the
//! v3 and v4 files — the vector did not change between schemas v3 and
//! v5 — so [`super::legacy_v3`] and [`super::legacy_v4`] decode through
//! it as well.
//!
//! DO NOT modify these types: they are a byte-exact description of a
//! historical format. The compile-time assertions below pin the sizes.

use super::amino_acids::AminoAcidState;
use super::core_state::GenesisCoreState;
use super::header::CoreStateHeader;
use super::inference::InferenceSignals;
use super::ions::IonState;
use super::manifest::RuntimeManifest;
use super::memory::MemoryPointers;
use super::neurochemical::{
    CouplingMatrix, NEUROCHEMICAL_COUNT, Neurochemical, NeurochemicalVector,
};
use super::sleep_network;
use super::zones::ActiveZones;

/// The v5 `NeurochemicalVector` (2416 bytes) — identical to the
/// current vector minus the trailing [`AminoAcidState`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NeurochemicalVectorV5 {
    /// Per-chemical dynamic state, indexed by `NeurochemicalId` discriminant.
    pub chemicals: [Neurochemical; NEUROCHEMICAL_COUNT],
    /// The coupling matrix — how each chemical influences each other.
    pub coupling_matrix: CouplingMatrix,
    /// Cached effective levels.
    pub effective_levels: [f32; NEUROCHEMICAL_COUNT],
    /// Overall affective tone.
    pub global_tone: f32,
    /// Arousal axis [0,1].
    pub arousal: f32,
    /// Valence axis [-1,+1].
    pub valence: f32,
    /// Plasticity gate [0,1].
    pub plasticity_gate: f32,
    /// GABA-A allosteric modulation factor.
    pub gaba_a_allosteric: f32,
    /// BDNF recovery rate placeholder.
    pub bdnf_recovery_rate: f32,
    /// ACTH level [0,1].
    pub acth_level: f32,
    /// Circadian phase [0.0, 1.0).
    pub circadian_phase: f32,
    /// Circadian phase advance per integration step.
    pub circadian_dt: f32,
    /// Emergent mental phase.
    pub emergent_phase: u8,
    /// Active brain region.
    pub active_region: u8,
    /// Alignment padding.
    pub _pad: [u8; 2],
}

impl NeurochemicalVectorV5 {
    /// Snapshot the v5-relevant fields of a current vector — drops the
    /// amino-acid economy. Used by tests that need to construct a
    /// legacy-layout state.
    pub fn from_current(v: &NeurochemicalVector) -> Self {
        Self {
            chemicals: v.chemicals,
            coupling_matrix: v.coupling_matrix,
            effective_levels: v.effective_levels,
            global_tone: v.global_tone,
            arousal: v.arousal,
            valence: v.valence,
            plasticity_gate: v.plasticity_gate,
            gaba_a_allosteric: v.gaba_a_allosteric,
            bdnf_recovery_rate: v.bdnf_recovery_rate,
            acth_level: v.acth_level,
            circadian_phase: v.circadian_phase,
            circadian_dt: v.circadian_dt,
            emergent_phase: v.emergent_phase,
            active_region: v.active_region,
            _pad: v._pad,
        }
    }

    /// Widen a v5 vector to the current layout. The amino-acid
    /// precursor economy did not exist in v5, so it starts at its
    /// construction initial conditions — the pools at their simulated
    /// steady state and every synthesis capacity at 1.0 (the economy
    /// is invisible until a precursor actually runs short).
    pub fn into_current(self) -> NeurochemicalVector {
        NeurochemicalVector {
            chemicals: self.chemicals,
            coupling_matrix: self.coupling_matrix,
            effective_levels: self.effective_levels,
            global_tone: self.global_tone,
            arousal: self.arousal,
            valence: self.valence,
            plasticity_gate: self.plasticity_gate,
            gaba_a_allosteric: self.gaba_a_allosteric,
            bdnf_recovery_rate: self.bdnf_recovery_rate,
            acth_level: self.acth_level,
            circadian_phase: self.circadian_phase,
            circadian_dt: self.circadian_dt,
            emergent_phase: self.emergent_phase,
            active_region: self.active_region,
            _pad: self._pad,
            amino_acids: AminoAcidState::new(),
            _pad_tail: [0; 4],
        }
    }
}

/// The v5 `GenesisCoreState` (3480 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GenesisCoreStateV5 {
    /// Identity and versioning header.
    pub header: CoreStateHeader,
    /// 18-chemical coupled neurochemical dynamics (2416 bytes).
    pub neurochemicals: NeurochemicalVectorV5,
    /// Active task zone, emergent phase, and subcognitive flags.
    pub zones: ActiveZones,
    /// Memory store pointers and emotional gating weights.
    pub memory: MemoryPointers,
    /// Runtime module manifest table.
    pub manifest: RuntimeManifest,
    /// Sleep-wake network state.
    pub sleep_network: sleep_network::State,
    /// Ion electrochemistry.
    pub ions: IonState,
    /// CRC32 checksum of all preceding bytes (header.reserved excluded).
    pub checksum: u32,
    /// Active inference signals (not covered by the checksum).
    pub inference_signals: InferenceSignals,
}

impl GenesisCoreStateV5 {
    /// Widen a v5 state to the current layout. Every field carries
    /// across unchanged except the neurochemical vector, which gains
    /// the amino-acid precursor economy at its tail. Migration
    /// recomputes the checksum afterwards.
    pub fn into_current(self) -> GenesisCoreState {
        GenesisCoreState {
            header: self.header,
            neurochemicals: self.neurochemicals.into_current(),
            zones: self.zones,
            memory: self.memory,
            manifest: self.manifest,
            sleep_network: self.sleep_network,
            ions: self.ions,
            checksum: self.checksum,
            inference_signals: self.inference_signals,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v5_vector_layout_is_pinned() {
        assert_eq!(core::mem::size_of::<NeurochemicalVectorV5>(), 2416);
        assert_eq!(core::mem::offset_of!(NeurochemicalVectorV5, _pad), 2414);
    }

    #[test]
    fn v5_layout_is_pinned() {
        assert_eq!(core::mem::size_of::<GenesisCoreStateV5>(), 3480);
    }

    #[test]
    fn v5_vector_widens_with_capacity_at_reference() {
        let current = NeurochemicalVectorV5 {
            chemicals: [Neurochemical {
                last_shift_at: 0,
                level: 0.0,
                baseline: 0.0,
                receptor_sensitivity: 0.0,
                velocity: 0.0,
                receptor_subtypes: [0.0; 2],
                desensitization_factor: 0.0,
                internalization_factor: 0.0,
                tonic_level: 0.0,
                phasic_level: 0.0,
                vesicular_pool: 0.0,
                id: 0,
                _pad: [0; 3],
            }; NEUROCHEMICAL_COUNT],
            coupling_matrix: [[0.0; NEUROCHEMICAL_COUNT]; NEUROCHEMICAL_COUNT],
            effective_levels: [0.0; NEUROCHEMICAL_COUNT],
            global_tone: 0.0,
            arousal: 0.0,
            valence: 0.0,
            plasticity_gate: 0.0,
            gaba_a_allosteric: 0.0,
            bdnf_recovery_rate: 0.0,
            acth_level: 0.0,
            circadian_phase: 0.0,
            circadian_dt: 0.0,
            emergent_phase: 0,
            active_region: 0,
            _pad: [0; 2],
        }
        .into_current();
        assert!(current.amino_acids.capacity.iter().all(|&c| c == 1.0));
        // 2584, not 2416 + 164: the vector is 8-byte aligned (the
        // chemicals carry u64 timestamps) so it tail-pads by 4.
        assert_eq!(core::mem::size_of::<NeurochemicalVector>(), 2584);
    }
}
