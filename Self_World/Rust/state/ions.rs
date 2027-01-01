//! Ion electrochemistry — calcium, chloride, potassium, and sodium.
//!
//! This module is deliberately separate from [`NeurochemicalVector`]:
//! neurochemicals are normalized neuromodulatory control variables, while
//! ions are physical charge carriers with concentrations, electrochemical
//! gradients, reversal potentials, membrane voltage, and transporter
//! fluxes. Conflating the two layers would erase the distinction between
//! "how strongly a modulator is signaling" and "how much charge can move
//! across a membrane."
//!
//! # Model
//!
//! The state represents a whole-brain/population aggregate rather than a
//! single neuron. It uses the standard equivalent-circuit approximation:
//!
//! ```text
//! E_i = (RT / z_i F) ln([ion]_out / [ion]_in)       (Nernst)
//! I_i = g_i (V_m - E_i)                            (chord current)
//! V_m → (Σ g_i E_i - I_pump) / Σ g_i               (chord conductance)
//! ```
//!
//! Conductances are dimensionless relative conductances (K⁺ leak ≈ 1).
//! `current_density` is therefore a normalized `g·mV` quantity, not a
//! calibrated pA/mm² measurement. Concentrations are stored in mM and
//! membrane potential in mV. Calcium's much lower intracellular
//! concentration is represented directly (resting ≈ 0.0001 mM = 100 nM).
//!
//! Activity enters through the existing neurochemical state:
//!
//! - Glutamate opens Na⁺ and voltage-gated Ca²⁺ conductance.
//! - GABA opens Cl⁻ conductance.
//! - Adenosine suppresses Ca²⁺/Na⁺ channel drive and reports ATP load.
//! - K⁺ conductance contains a voltage-gated component plus a leak term.
//!
//! Homeostasis is explicit rather than folded into the channel dynamics:
//!
//! - Na⁺/K⁺-ATPase exports 3 Na⁺ and imports 2 K⁺ per cycle, gated by
//!   intracellular Na⁺, extracellular K⁺, and ATP availability.
//! - A signed K⁺/Cl⁻ cotransport term models net KCC2 extrusion (positive
//!   flux) and reversed KCC2 import (negative flux).
//! - A Ca²⁺ extrusion term models PMCA/NCX clearance; its Na⁺-coupled
//!   component can weaken or reverse under intracellular Na⁺ load.
//!
//! This is not a Hodgkin–Huxley spiking model. It is a bounded,
//! physically interpretable electrochemical layer that lets the abstract
//! neuromodulator system alter membrane excitability, chloride-dependent
//! inhibition, calcium-dependent plasticity, and metabolic pump load.
//!
//! References:
//! - Hodgkin & Huxley (1952) — ionic current formalism.
//! - Goldman (1943); Hodgkin & Katz (1949) — multi-ion membrane potential.
//! - Thomas (1972) — electrogenic Na⁺/K⁺-ATPase current.
//! - Payne et al. (2003) — neuronal chloride transporters.
//! - Berridge (1998) — intracellular calcium signaling.

use super::neurochemical::NeurochemicalVector;
use super::sanitize::{finite_clamp, finite_or};

/// Number of explicitly modeled ion species.
pub const ION_COUNT: usize = 4;

/// Stable ordering for the four ion arrays.
///
/// The order follows the user-facing naming order (calcium, chloride,
/// potassium, sodium) and is part of the persisted binary schema. Do not
/// reorder these discriminants.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IonId {
    /// Ca²⁺ — second messenger, plasticity, excitotoxic load.
    Calcium = 0,
    /// Cl⁻ — principal fast inhibitory charge carrier.
    Chloride = 1,
    /// K⁺ — dominant resting conductance and repolarizing gradient.
    Potassium = 2,
    /// Na⁺ — depolarizing gradient and Na⁺/K⁺ pump substrate.
    Sodium = 3,
}

impl IonId {
    /// All ion IDs in persisted array order.
    pub const fn all() -> [Self; ION_COUNT] {
        [Self::Calcium, Self::Chloride, Self::Potassium, Self::Sodium]
    }

    /// Convert a persisted discriminant to an ion ID.
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Calcium,
            1 => Self::Chloride,
            2 => Self::Potassium,
            _ => Self::Sodium,
        }
    }

    /// Human-readable ion name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Calcium => "calcium",
            Self::Chloride => "chloride",
            Self::Potassium => "potassium",
            Self::Sodium => "sodium",
        }
    }

    /// Ion valence used by the Nernst equation.
    const fn valence(self) -> f32 {
        match self {
            Self::Calcium => 2.0,
            Self::Chloride => -1.0,
            Self::Potassium | Self::Sodium => 1.0,
        }
    }

    /// Return this ion's index in the fixed-size ion arrays.
    const fn index(self) -> usize {
        self as usize
    }
}

/// Resting intracellular concentrations in mM, in `IonId` order.
///
/// Ca²⁺ is 100 nM (0.0001 mM), Cl⁻ is low intracellularly, K⁺ is the
/// dominant intracellular cation, and Na⁺ is low intracellularly (~10 mM
/// in neurons, per hippocampal and cortical measurements).
pub const REST_INTRACELLULAR_MM: [f32; ION_COUNT] = [0.0001, 6.0, 140.0, 10.0];

/// Resting extracellular concentrations in mM, in `IonId` order.
pub const REST_EXTRACELLULAR_MM: [f32; ION_COUNT] = [1.2, 110.0, 5.0, 145.0];

/// Intracellular concentration safety bounds in mM.
const MIN_INTRACELLULAR_MM: [f32; ION_COUNT] = [0.00002, 1.0, 50.0, 2.0];
const MAX_INTRACELLULAR_MM: [f32; ION_COUNT] = [0.02, 30.0, 220.0, 80.0];

/// Extracellular concentration safety bounds in mM.
const MIN_EXTRACELLULAR_MM: [f32; ION_COUNT] = [0.5, 60.0, 1.0, 80.0];
const MAX_EXTRACELLULAR_MM: [f32; ION_COUNT] = [3.0, 160.0, 25.0, 200.0];

/// RT/F at 310 K expressed in mV.
const NERNST_FACTOR_MV: f32 = 26.713;
/// Resting membrane potential used to normalize excitability.
const RESTING_MEMBRANE_MV: f32 = -75.0;
/// Membrane integration time constant in seconds.
const MEMBRANE_TAU_S: f32 = 0.025;
/// Effective intracellular-to-reservoir volume ratio, not tissue volume fraction.
const EXTRACELLULAR_VOLUME_RATIO: f32 = 0.20;
/// Extracellular reservoir/glial homeostasis time constant in seconds.
const EXTRACELLULAR_TAU_S: f32 = 20.0;
/// Slow intracellular osmotic/metabolic restoration for Na⁺ and K⁺.
const INTRACELLULAR_TAU_S: f32 = 600.0;

/// Relative conductance activation time constants in seconds.
const CONDUCTANCE_TAU_S: [f32; ION_COUNT] = [0.020, 0.050, 0.080, 0.015];
/// Conversion from normalized `g·mV` current to intracellular mM/s.
const CURRENT_TO_MM_PER_S: [f32; ION_COUNT] = [0.00175, 0.0035, 0.0035, 0.0035];
const CALCIUM_FREE_FRACTION: f32 = 0.00015 / CURRENT_TO_MM_PER_S[IonId::Calcium as usize];

/// Maximum Na⁺/K⁺-ATPase cycle flux in mM/s. Each cycle exports 3 Na⁺
/// and imports 2 K⁺, so the Na⁺ rate is `3 × nak_pump_rate`.
const NAK_MAX_RATE_MM_PER_S: f32 = 0.042;
/// Normalized electrogenic pump contribution in the chord equation.
const PUMP_CURRENT_EQUIV_MV: f32 =
    NAK_MAX_RATE_MM_PER_S / CURRENT_TO_MM_PER_S[IonId::Sodium as usize];
/// Half-saturation constants for Na⁺i and K⁺o pump activation.
const NAK_KM_NA_I_MM: f32 = 10.0;
const NAK_KM_K_O_MM: f32 = 1.5;
/// Hill exponent for cooperative Na⁺i activation. The pump binds three
/// cytosolic Na⁺ per cycle; measured activation is sigmoidal with an
/// effective exponent of ~2–3 (Gadsby & Nakao 1989). The canonical
/// reduced form used by Luo & Rudy (1994) and most neural models is
/// `1/(1 + (Km/Na_i)^1.5)`.
const NAK_NA_HILL: f32 = 1.5;
/// Extracellular Na⁺ scale (mM) inside the Luo–Rudy voltage factor —
/// sets the σ(Na_o) term of `f_NaK` (Luo & Rudy 1994).
const NAK_NA_O_SCALE_MM: f32 = 67.3;
/// Half-saturation of the pump's ATP dependence as a fraction of the
/// normalized ATP pool. Physiological ATP saturates the pump
/// (Km ≈ 0.1–0.5 mM against ~5 mM cytosolic ATP), so availability
/// gates hyperbolically, not linearly.
const NAK_KM_ATP: f32 = 0.15;

/// Baseline outward Cl⁻ transport at the resting intracellular level.
const CL_TRANSPORT_BASE_MM_PER_S: f32 = 0.010;
/// Phenomenological increase of KCC2 transport capacity with Cl⁻ load.
const CL_TRANSPORT_GAIN_PER_S: f32 = 0.020;
/// K⁺ carried per Cl⁻ by electroneutral KCC2 in either direction;
/// NKCC1's distinct Na⁺:K⁺:Cl⁻ = 1:1:2 transport is not modeled.
const CL_TRANSPORT_K_STOICH: f32 = 1.0;

/// Baseline Ca²⁺ extrusion balancing resting Ca²⁺ leak/current.
const CA_EXTRUSION_BASE_MM_PER_S: f32 = 0.00016;
/// First-order PMCA/NCX clearance gain for free intracellular Ca²⁺.
const CA_EXTRUSION_GAIN_PER_S: f32 = 2.0;
/// High intracellular Na⁺ weakens/reverses Na⁺/Ca²⁺ exchange.
const NCX_REVERSE_GAIN_MM_PER_S: f32 = 0.0004;
/// Ca²⁺ level treated as a full-strength normalized signal.
const CA_SIGNAL_FULL_MM: f32 = 0.005;

/// Seeded resting pump workload. `IonState::new()` starts
/// `energy_load` at 0.25 and the resting Na⁺/K⁺-ATPase + PMCA draw
/// relaxes it lower, so only load *above* this neutral point counts
/// as exertion for the EM coupling.
const ENERGY_LOAD_NEUTRAL: f32 = 0.25;

/// Persistent electrochemical ion state.
///
/// # Layout (124 bytes)
///
/// ```text
/// offset  field                     type          size
/// ------  -----                     ----          ----
///   0     intracellular_mm          [f32;4]       16
///  16     extracellular_mm          [f32;4]       16
///  32     reversal_potential_mv     [f32;4]       16
///  48     conductance               [f32;4]       16
///  64     current_density           [f32;4]       16
///  80     membrane_potential_mv     f32            4
///  84     nak_pump_rate             f32            4
///  88     kcl_cotransporter_flux    f32            4
///  92     ncx_flux                  f32            4
///  96     atp_availability          f32            4
/// 100     calcium_signal            f32            4
/// 104     chloride_efficacy         f32            4
/// 108     excitability              f32            4
/// 112     gradient_integrity        f32            4
/// 116     energy_load               f32            4
/// 120     net_membrane_current      f32            4
/// 124     TOTAL                                  124 bytes
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IonState {
    /// Intracellular concentration in mM (`IonId` order).
    pub intracellular_mm: [f32; ION_COUNT],
    /// Extracellular concentration in mM (`IonId` order).
    pub extracellular_mm: [f32; ION_COUNT],
    /// Nernst reversal potential in mV (`IonId` order).
    pub reversal_potential_mv: [f32; ION_COUNT],
    /// Relative membrane conductance (`IonId` order; K⁺ leak ≈ 1).
    pub conductance: [f32; ION_COUNT],
    /// Normalized ionic current `g·(V-E)` (`IonId` order). Positive is
    /// outward conventional current; for Cl⁻ that corresponds to Cl⁻ influx.
    pub current_density: [f32; ION_COUNT],
    /// Aggregate membrane potential in mV.
    pub membrane_potential_mv: f32,
    /// Na⁺/K⁺-ATPase cycle rate in mM/s.
    pub nak_pump_rate: f32,
    /// Net K⁺/Cl⁻ cotransport in mM/s. Positive = outward Cl⁻/K⁺ flux
    /// (KCC2-like); negative = reversed KCC2 inward flux.
    pub kcl_cotransporter_flux: f32,
    /// Na⁺/Ca²⁺ exchange rate in mM/s of Ca²⁺. Positive = Ca²⁺ extrusion
    /// coupled to Na⁺ entry; negative = exchange reversal.
    pub ncx_flux: f32,
    /// ATP availability for ion pumps and transporters [0, 1].
    pub atp_availability: f32,
    /// Log-normalized intracellular Ca²⁺ signal [0, 1].
    pub calcium_signal: f32,
    /// Effective inhibitory Cl⁻ driving force [0, 1].
    pub chloride_efficacy: f32,
    /// Depolarization above the resting potential, normalized [0, 1].
    pub excitability: f32,
    /// Mean preservation of all four resting electrochemical gradients [0, 1].
    pub gradient_integrity: f32,
    /// Normalized channel/transporter workload [0, 1].
    pub energy_load: f32,
    /// Sum of channel currents plus electrogenic pump current.
    pub net_membrane_current: f32,
}

/// Read-only ion → neurochemical driving forces derived from [`IonState`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IonChemicalDrive {
    /// Ca²⁺-dependent exocytotic and depolarization drive on glutamate [0, 1].
    pub glutamate_release: f32,
    /// Effective Cl⁻ reversal-potential drive on GABAergic inhibition [0, 1].
    pub gaba_efficacy: f32,
    /// Metabolic ATP deficit and pump workload driving adenosine [0, 1].
    pub adenosine_load: f32,
    /// Ca²⁺-dependent plasticity modulation [0, 1].
    pub plasticity_gain: f32,
}

/// Poisson–Nernst–Planck–Maxwell coupling readout across the lipid bilayer.
///
/// Pure mathematical evaluation at the membrane:
/// - `delta_vm_mv`: Faraday-induced transmembrane potential `E_ind · d_m` (mV).
/// - `ionic_current`: Nernst–Planck ionic chord current sum with `V_m + ΔV_EM`.
/// - `displacement_current_a_m2`: Maxwell–Ampère displacement current
///   `J_d = C_m · dV_m/dt = (ε₀εᵣ / d_m) · dV_m/dt` (A/m²).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmIonCoupling {
    /// Faraday-induced transmembrane potential shift `ΔV_EM = E · d_m` (mV).
    pub delta_vm_mv: f64,
    /// Nernst–Planck ionic current sum under `V_m + ΔV_EM` (normalized `g·mV`).
    pub ionic_current: f64,
    /// Maxwell–Ampère displacement current density `J_d = C_m · dV_m/dt` (A/m²).
    pub displacement_current_a_m2: f64,
    /// Net intracellular charge density including fixed Gibbs–Donnan anions `A⁻`
    /// (`Σ z_i [ion]_in + z_A [A⁻]_in`, mEq/L). Exactly 0.0 at physiological rest.
    pub net_charge_in_meq_l: f64,
    /// Net extracellular charge density including fixed anions `HCO₃⁻` / proteoglycans `Y⁻`
    /// (`Σ z_i [ion]_out + z_Y [Y⁻]_out`, mEq/L). Exactly 0.0 at physiological rest.
    pub net_charge_out_meq_l: f64,
    /// Gibbs–Donnan chloride ratio `r_D = [Cl⁻]_out / [Cl⁻]_in`.
    pub donnan_ratio_cl: f64,
}

/// Ion valences in `IonId` order: Ca²⁺ (+2), Cl⁻ (−1), K⁺ (+1), Na⁺ (+1).
const ION_VALENCE: [f64; ION_COUNT] = [2.0, -1.0, 1.0, 1.0];

/// Typical lipid bilayer thickness (~7 nm, in meters).
const MEMBRANE_THICKNESS_M: f64 = 7.0e-9;
/// Specific capacitance of biological lipid bilayer (~1 µF/cm² = 0.01 F/m²).
const MEMBRANE_CAPACITANCE_F_PER_M2: f64 = 0.01;

impl IonState {
    /// Fresh physiological resting state.
    pub fn new() -> Self {
        let mut state = Self {
            intracellular_mm: REST_INTRACELLULAR_MM,
            extracellular_mm: REST_EXTRACELLULAR_MM,
            reversal_potential_mv: [0.0; ION_COUNT],
            conductance: [0.0055, 0.475, 0.945, 0.11],
            current_density: [0.0; ION_COUNT],
            membrane_potential_mv: RESTING_MEMBRANE_MV,
            nak_pump_rate: 0.0,
            kcl_cotransporter_flux: 0.0,
            ncx_flux: 0.0,
            atp_availability: 0.9,
            calcium_signal: 0.0,
            chloride_efficacy: 0.5,
            excitability: 0.0,
            gradient_integrity: 1.0,
            energy_load: 0.25,
            net_membrane_current: 0.0,
        };
        state.recompute_derived();
        state
    }

    /// Get an intracellular concentration by ion ID.
    pub fn intracellular(&self, ion: IonId) -> f32 {
        self.intracellular_mm[ion.index()]
    }

    /// Get an extracellular concentration by ion ID.
    pub fn extracellular(&self, ion: IonId) -> f32 {
        self.extracellular_mm[ion.index()]
    }

    /// Get a Nernst reversal potential by ion ID.
    pub fn reversal_potential(&self, ion: IonId) -> f32 {
        self.reversal_potential_mv[ion.index()]
    }

    /// Ionic exertion in [0, 1] — how hard the modeled membranes are
    /// working relative to their own resting mix: depolarization
    /// (`excitability`), Ca²⁺ signaling, gradient loss the pumps are
    /// fighting, and pump/transporter workload above the seeded rest.
    /// ≈0 at physiological rest; →1 under sustained ionic load.
    ///
    /// This is a normalized model quantity, not a calibrated current —
    /// it exists so the daemon can scale how much *real* work the
    /// substrate performs (the field probe's carrier depth) with how
    /// hard her electrochemistry is working. The probe's power channel
    /// and Maxwell estimate then measure a field the ion layer actually
    /// participates in.
    pub fn em_exertion(&self) -> f32 {
        let pump_work =
            ((self.energy_load - ENERGY_LOAD_NEUTRAL).max(0.0)) / (1.0 - ENERGY_LOAD_NEUTRAL);
        finite_clamp(
            0.40 * self.excitability
                + 0.20 * self.calcium_signal
                + 0.15 * (1.0 - self.gradient_integrity)
                + 0.25 * pump_work,
            0.0,
            1.0,
        )
    }

    /// Read-only projection of how the current ionic state drives the
    /// neurochemical layer. Pure calculation — does not mutate `self`
    /// or any neurochemical vector, so emergence can be observed
    /// without interfering with the substrate.
    pub fn chemical_drive(&self) -> IonChemicalDrive {
        let pump_work =
            ((self.energy_load - ENERGY_LOAD_NEUTRAL).max(0.0)) / (1.0 - ENERGY_LOAD_NEUTRAL);
        let atp_deficit = (1.0 - self.atp_availability).max(0.0);
        IonChemicalDrive {
            glutamate_release: finite_clamp(
                0.55 * self.calcium_signal + 0.45 * self.excitability,
                0.0,
                1.0,
            ),
            gaba_efficacy: finite_clamp(self.chloride_efficacy, 0.0, 1.0),
            adenosine_load: finite_clamp(0.60 * atp_deficit + 0.40 * pump_work, 0.0, 1.0),
            plasticity_gain: self.plasticity_modulator(),
        }
    }

    /// Evaluate the Poisson–Nernst–Planck–Maxwell coupling across the
    /// membrane without mutating state.
    ///
    /// - `e_field_v_per_m`: local electric field normal to the membrane (V/m).
    /// - `d_vm_dt_v_per_s`: time rate of change of membrane potential (V/s).
    ///
    /// When `e_field_v_per_m == 0.0` and `d_vm_dt_v_per_s == 0.0`, this
    /// recovers the exact classical chord-conductance ionic current.
    pub fn couple_em_field(&self, e_field_v_per_m: f64, d_vm_dt_v_per_s: f64) -> EmIonCoupling {
        let e_field = if e_field_v_per_m.is_finite() {
            e_field_v_per_m
        } else {
            0.0
        };
        let d_vm_dt = if d_vm_dt_v_per_s.is_finite() {
            d_vm_dt_v_per_s
        } else {
            0.0
        };
        let mut state = *self;
        state.sanitize();
        state.recompute_derived();

        let delta_vm_mv = e_field * MEMBRANE_THICKNESS_M * 1.0e3;
        let v_eff = state.membrane_potential_mv as f64 + delta_vm_mv;
        let mut ionic_current = 0.0;
        let mut net_charge_in_meq_l = 0.0;
        let mut net_charge_out_meq_l = 0.0;
        let mut fixed_anion_in_meq_l = 0.0;
        let mut fixed_anion_out_meq_l = 0.0;
        for i in 0..ION_COUNT {
            ionic_current +=
                state.conductance[i] as f64 * (v_eff - state.reversal_potential_mv[i] as f64);
            net_charge_in_meq_l += ION_VALENCE[i] * state.intracellular_mm[i] as f64;
            net_charge_out_meq_l += ION_VALENCE[i] * state.extracellular_mm[i] as f64;
            fixed_anion_in_meq_l += ION_VALENCE[i] * REST_INTRACELLULAR_MM[i] as f64;
            fixed_anion_out_meq_l += ION_VALENCE[i] * REST_EXTRACELLULAR_MM[i] as f64;
        }
        // Subtract the resting Gibbs–Donnan fixed anion charge (intracellular
        // proteins/phosphates A⁻; extracellular HCO₃⁻/proteoglycans Y⁻) so
        // bulk electroneutrality is exact (0.0 mEq/L) at physiological rest.
        net_charge_in_meq_l -= fixed_anion_in_meq_l;
        net_charge_out_meq_l -= fixed_anion_out_meq_l;
        let cl_i = IonId::Chloride.index();
        let cl_in = (state.intracellular_mm[cl_i] as f64).max(1.0e-6);
        let cl_out = (state.extracellular_mm[cl_i] as f64).max(1.0e-6);
        let donnan_ratio_cl = cl_out / cl_in;
        let displacement_current_a_m2 = MEMBRANE_CAPACITANCE_F_PER_M2 * d_vm_dt;
        EmIonCoupling {
            delta_vm_mv,
            ionic_current,
            displacement_current_a_m2,
            net_charge_in_meq_l,
            net_charge_out_meq_l,
            donnan_ratio_cl,
        }
    }

    /// Calcium-dependent plasticity modulation for the memory gating layer.
    ///
    /// Resting Ca²⁺ leaves the neurochemical plasticity gate at ~70% of its
    /// neurotransmitter-derived value; strong but bounded Ca²⁺ transients
    /// restore full plasticity. Extreme Ca²⁺ is clamped rather than allowed
    /// to amplify plasticity without bound.
    pub fn plasticity_modulator(&self) -> f32 {
        finite_clamp(0.70 + 0.60 * self.calcium_signal, 0.0, 1.0)
    }

    /// Advance ion electrochemistry by `dt` seconds, driven by the current
    /// effective neurochemical state.
    ///
    /// The update is stable at the daemon's 100 ms tick: conductance and
    /// voltage approach their targets by exact exponentials rather than
    /// explicit Euler steps, while concentration changes are bounded and
    /// followed by physiological range clamps.
    pub fn tick(&mut self, neuro: &NeurochemicalVector, dt: f32) {
        let dt = finite_clamp(finite_or(dt, super::neurochemical::DT), 0.001, 1.0);
        let steps = (dt / 0.01).ceil() as usize;
        for _ in 0..steps {
            self.tick_step(neuro, dt / steps as f32);
        }
    }

    fn tick_step(&mut self, neuro: &NeurochemicalVector, dt: f32) {
        self.sanitize();
        self.recompute_derived();
        let dt = finite_clamp(finite_or(dt, super::neurochemical::DT), 0.001, 1.0);

        let glutamate = finite_clamp(
            neuro.effective(crate::neurochemical::glutamate::INDEX),
            0.0,
            2.0,
        );
        let gaba = finite_clamp(neuro.effective(crate::neurochemical::gaba::INDEX), 0.0, 2.0);
        let acetylcholine = finite_clamp(
            neuro.effective(crate::neurochemical::acetylcholine::INDEX),
            0.0,
            2.0,
        );
        let adenosine = finite_clamp(
            neuro.effective(crate::neurochemical::adenosine::INDEX),
            0.0,
            1.0,
        );
        let cortisol = finite_clamp(
            neuro.effective(crate::neurochemical::cortisol::INDEX),
            0.0,
            1.0,
        );

        let voltage = self.membrane_potential_mv;
        let sodium_gate = sigmoid((voltage + 35.0) / 6.0);
        let calcium_gate = sigmoid((voltage + 45.0) / 6.0);
        let na_i = IonId::Sodium as usize;
        let k_i = IonId::Potassium as usize;
        let cation_reversal = NERNST_FACTOR_MV
            * ((self.extracellular_mm[na_i] + self.extracellular_mm[k_i])
                / (self.intracellular_mm[na_i] + self.intracellular_mm[k_i]))
                .ln();
        let sodium_fraction = finite_clamp(
            (cation_reversal - self.reversal_potential_mv[k_i])
                / (self.reversal_potential_mv[na_i] - self.reversal_potential_mv[k_i]),
            0.0,
            1.0,
        );
        let synaptic_cation_conductance =
            (0.25 * glutamate + 0.05 * acetylcholine) * (1.0 - 0.25 * adenosine);

        let target = [
            // Voltage-gated Ca²⁺: glutamate opens NMDA/L-type-like influx,
            // while adenosine presynaptically suppresses Ca²⁺ entry.
            0.005 + 0.15 * glutamate * calcium_gate * (1.0 - 0.5 * adenosine),
            // GABA-A-like Cl⁻ conductance plus a resting leak.
            0.20 + 0.55 * gaba,
            // K⁺ leak plus voltage-gated delayed-rectifier-like activation;
            // adenosine/GABA modestly increase outward stabilizing current.
            0.90 + 0.40 * sigmoid((voltage + 35.0) / 10.0)
                + 0.08 * adenosine
                + 0.04 * gaba
                + synaptic_cation_conductance * (1.0 - sodium_fraction),
            // AMPA-like glutamate drive plus voltage-gated Na⁺ recruitment.
            (0.035 + 0.20 * sodium_gate) * (1.0 - 0.25 * adenosine)
                + synaptic_cation_conductance * sodium_fraction,
        ];
        for i in 0..ION_COUNT {
            let alpha = 1.0 - (-dt / CONDUCTANCE_TAU_S[i]).exp();
            self.conductance[i] += (target[i] - self.conductance[i]) * alpha;
            self.conductance[i] = finite_clamp(self.conductance[i], 0.0, 4.0);
        }

        // Na⁺/K⁺-ATPase — Luo & Rudy (1994) forward rate:
        //   i_p = Ī · f_NaK(V, Na_o) · 1/(1 + (Km_Na/Na_i)^1.5)
        //         · K_o/(K_o + Km_K) · ATP/(ATP + Km_ATP)
        // Three cytosolic Na⁺ sites make the Na⁺i drive cooperative
        // (Hill 1.5) rather than single-site Michaelis; the electrogenic
        // forward cycle accelerates with depolarization and with
        // extracellular Na⁺ load — the pump speeds up under exactly the
        // ionic influx it exists to reverse. ATP gates through a
        // saturating Michaelis term; the previous linear factor made
        // the pump stall far earlier than its real Km allows.
        let na_i_conc = self.intracellular_mm[na_i].max(0.01);
        let k_o_conc = self.extracellular_mm[k_i];
        let na_o_conc = self.extracellular_mm[na_i];
        let na_drive = 1.0 / (1.0 + (NAK_KM_NA_I_MM / na_i_conc).powf(NAK_NA_HILL));
        let ko_drive = k_o_conc / (k_o_conc + NAK_KM_K_O_MM);
        let v_over_rt_f = self.membrane_potential_mv / NERNST_FACTOR_MV;
        let sigma = ((na_o_conc / NAK_NA_O_SCALE_MM).exp() - 1.0) / 7.0;
        let f_nak = 1.0
            / (1.0 + 0.1245 * (-0.1 * v_over_rt_f).exp() + 0.0365 * sigma * (-v_over_rt_f).exp());
        let atp_drive = self.atp_availability / (self.atp_availability + NAK_KM_ATP);
        self.nak_pump_rate = finite_clamp(
            NAK_MAX_RATE_MM_PER_S * na_drive * ko_drive * f_nak * atp_drive,
            0.0,
            NAK_MAX_RATE_MM_PER_S,
        );

        // Chord-conductance voltage target. The Na⁺/K⁺ pump contributes a
        // small net outward (hyperpolarizing) current due to its 3:2 ratio.
        let ca_i = IonId::Calcium as usize;
        let ncx_reversal =
            3.0 * self.reversal_potential_mv[na_i] - 2.0 * self.reversal_potential_mv[ca_i];
        let ncx = (NCX_REVERSE_GAIN_MM_PER_S / CALCIUM_FREE_FRACTION)
            * ((ncx_reversal - voltage) / (2.0 * NERNST_FACTOR_MV)).tanh();
        self.ncx_flux = ncx;
        let pmca_max = 2.0 * CA_EXTRUSION_BASE_MM_PER_S;
        let pmca_affinity = pmca_max / CA_EXTRUSION_GAIN_PER_S;
        let pmca = (pmca_max / CALCIUM_FREE_FRACTION)
            * self.atp_availability
            * self.intracellular_mm[ca_i]
            / (self.intracellular_mm[ca_i] + pmca_affinity);
        let pump_current = PUMP_CURRENT_EQUIV_MV * (self.nak_pump_rate / NAK_MAX_RATE_MM_PER_S)
            - ncx / CURRENT_TO_MM_PER_S[na_i];
        let mut conductance_sum = 0.0;
        let mut voltage_sum = 0.0;
        for i in 0..ION_COUNT {
            conductance_sum += self.conductance[i];
            voltage_sum += self.conductance[i] * self.reversal_potential_mv[i];
        }
        let voltage_target = if conductance_sum > 0.001 {
            (voltage_sum - pump_current) / conductance_sum
        } else {
            RESTING_MEMBRANE_MV
        };
        let voltage_decay = dt * conductance_sum / MEMBRANE_TAU_S;
        let voltage_alpha = -(-voltage_decay).exp_m1();
        let mean_voltage = voltage_target
            + (voltage - voltage_target) * voltage_alpha / voltage_decay.max(f32::MIN_POSITIVE);
        self.membrane_potential_mv += (voltage_target - self.membrane_potential_mv) * voltage_alpha;
        self.membrane_potential_mv = finite_clamp(self.membrane_potential_mv, -120.0, 80.0);

        // Channel currents and concentration changes. Positive current is
        // outward conventional current. For cations, outward current removes
        // intracellular ion; for Cl⁻, outward conventional current is an
        // inward anion flux.
        let mut channel_flux = [0.0f32; ION_COUNT];
        for (i, ion) in IonId::all().into_iter().enumerate() {
            self.current_density[i] =
                self.conductance[i] * (mean_voltage - self.reversal_potential_mv[i]);
            let inward_flux = if ion == IonId::Chloride {
                self.current_density[i]
            } else {
                -self.current_density[i]
            } * CURRENT_TO_MM_PER_S[i];
            channel_flux[i] = inward_flux;
        }

        // Na⁺/K⁺ pump stoichiometry.
        let nak = self.nak_pump_rate;

        // Net KCC2 transport follows ln(Ki*Cli / Ko*Clo); positive is outward.
        // Reversed KCC2 imports K⁺ and Cl⁻, still with electroneutral 1:1 flux.
        let cl_i = IonId::Chloride as usize;
        let cl_drive = ((self.intracellular_mm[k_i] * self.intracellular_mm[cl_i])
            / (self.extracellular_mm[k_i] * self.extracellular_mm[cl_i]))
            .ln();
        let rest_cl_drive = ((REST_INTRACELLULAR_MM[k_i] * REST_INTRACELLULAR_MM[cl_i])
            / (REST_EXTRACELLULAR_MM[k_i] * REST_EXTRACELLULAR_MM[cl_i]))
            .ln();
        let cl_capacity = CL_TRANSPORT_BASE_MM_PER_S
            + CL_TRANSPORT_GAIN_PER_S
                * (self.intracellular_mm[cl_i] - REST_INTRACELLULAR_MM[cl_i]).max(0.0);
        let cl_transport = finite_clamp(cl_capacity * cl_drive / rest_cl_drive, -0.08, 0.12);
        self.kcl_cotransporter_flux = cl_transport;

        // PMCA/NCX Ca²⁺ extrusion. Positive ncx_flux extrudes one Ca²⁺ and
        // imports approximately three Na⁺. High intracellular Na⁺ weakens
        // the forward exchange and can reverse it under sustained load.
        let calcium_outflow = ncx + pmca;
        let transporter_flux = [
            -calcium_outflow,
            -cl_transport,
            2.0 * nak - CL_TRANSPORT_K_STOICH * cl_transport,
            3.0 * ncx - 3.0 * nak,
        ];

        // Extracellular reservoirs and glial buffering pull concentrations
        // back toward their physiological bath values. Slow intracellular
        // restoration for Na⁺/K⁺ is gated by ATP availability: without energy,
        // passive restoration is disabled and pump/transporter fluxes alone
        // determine concentration drift. This prevents the restoration term
        // from masking pump failure or ATP depletion.
        let dt64 = f64::from(dt);
        let extracellular_alpha = -(-dt64 / f64::from(EXTRACELLULAR_TAU_S)).exp_m1();
        let intracellular_alpha = -(-dt64 / f64::from(INTRACELLULAR_TAU_S)).exp_m1();
        let atp_factor = f64::from(self.atp_availability);
        for (i, ion) in IonId::all().into_iter().enumerate() {
            let flux = f64::from(channel_flux[i]) + f64::from(transporter_flux[i]);
            let inside = f64::from(self.intracellular_mm[i]);
            let outside = f64::from(self.extracellular_mm[i]);
            let inside_delta = if ion == IonId::Sodium || ion == IonId::Potassium {
                // Restoration is scaled by ATP: when ATP is low, only the
                // explicit pump/transporter fluxes drive concentration change.
                // The restoration term is (REST - inside) alone — the
                // explicit `flux * dt` above already carries the flux, and
                // folding `flux * TAU` into the bracket as well applied
                // every channel/transporter flux twice whenever ATP was
                // available, shifting the defended steady state by
                // ~flux·TAU.
                let restoration =
                    (f64::from(REST_INTRACELLULAR_MM[i]) - inside) * intracellular_alpha;
                flux * dt64 + restoration * atp_factor
            } else {
                flux * dt64
                    * if ion == IonId::Calcium {
                        f64::from(CALCIUM_FREE_FRACTION)
                    } else {
                        1.0
                    }
            };
            let outside_delta = (f64::from(REST_EXTRACELLULAR_MM[i])
                - outside
                - flux * f64::from(EXTRACELLULAR_VOLUME_RATIO) * f64::from(EXTRACELLULAR_TAU_S))
                * extracellular_alpha;
            self.intracellular_mm[i] = (inside + inside_delta) as f32;
            self.extracellular_mm[i] = (outside + outside_delta) as f32;
        }

        // ATP consumption counts Na⁺/K⁺-ATPase and PMCA cycles, not passive
        // channels, NCX, or KCC2. ATP availability gates these pumps.
        // Cortisol is expressed as a fraction of its reachable envelope
        // (~0.02 rest, ~0.08 peak) — the raw level could never move this
        // term. Adenosine is deliberately absent: it is the *readout* of
        // ATP deficit (Process S), not a cause of it — its inhibitory
        // action on neural firing already lowers pump workload through
        // the conductance terms above, closing the real negative
        // feedback loop. Feeding it back into atp_target would run the
        // causality backwards (adenosine → less ATP → more adenosine).
        let atp_consumption = nak + pmca;
        let pump_capacity = NAK_MAX_RATE_MM_PER_S + pmca_max / CALCIUM_FREE_FRACTION;
        let load_target = finite_clamp(atp_consumption / pump_capacity, 0.0, 1.0);
        let load_alpha = 1.0 - (-dt / 5.0).exp();
        self.energy_load += (load_target - self.energy_load) * load_alpha;
        // ATP availability tracks demand *above* the resting housekeeping
        // draw, not total pump work: measured brain energy charge is
        // 0.93–1.0 and bulk ATP stays ~99% of baseline even under
        // activation (³¹P-MRS; Dworak et al. 2010 shows ATP *rising* in
        // NREM). Only sustained pump workload beyond ENERGY_LOAD_NEUTRAL
        // — the same excess `em_exertion`/`chemical_drive` use — may sag
        // availability toward the pathological 0.5–0.65 range.
        let pump_work =
            ((self.energy_load - ENERGY_LOAD_NEUTRAL).max(0.0)) / (1.0 - ENERGY_LOAD_NEUTRAL);
        let atp_target = finite_clamp(
            1.0 - 0.35 * pump_work
                - 0.10 * crate::state::neurochemical::cortisol_stress_fraction(cortisol),
            0.0,
            1.0,
        );
        let atp_alpha = 1.0 - (-dt / 2.0).exp();
        self.atp_availability += (atp_target - self.atp_availability) * atp_alpha;

        self.recompute_derived();
        self.sanitize();
    }

    /// Recompute reversal potentials, currents, and normalized summaries.
    fn recompute_derived(&mut self) {
        let mut conductance_sum = 0.0;
        let mut gradient_sum = 0.0;
        let mut net_current = PUMP_CURRENT_EQUIV_MV * (self.nak_pump_rate / NAK_MAX_RATE_MM_PER_S)
            - self.ncx_flux / CURRENT_TO_MM_PER_S[IonId::Sodium as usize];
        for (i, ion) in IonId::all().into_iter().enumerate() {
            let inside = finite_clamp(
                finite_or(self.intracellular_mm[i], REST_INTRACELLULAR_MM[i]),
                MIN_INTRACELLULAR_MM[i],
                MAX_INTRACELLULAR_MM[i],
            );
            let outside = finite_clamp(
                finite_or(self.extracellular_mm[i], REST_EXTRACELLULAR_MM[i]),
                MIN_EXTRACELLULAR_MM[i],
                MAX_EXTRACELLULAR_MM[i],
            );
            self.reversal_potential_mv[i] =
                (NERNST_FACTOR_MV / ion.valence()) * (outside / inside).ln();
            self.current_density[i] =
                self.conductance[i] * (self.membrane_potential_mv - self.reversal_potential_mv[i]);
            conductance_sum += self.conductance[i];
            net_current += self.current_density[i];

            let gradient_ratio = (inside / outside).ln();
            let rest_ratio = (REST_INTRACELLULAR_MM[i] / REST_EXTRACELLULAR_MM[i]).ln();
            gradient_sum += finite_clamp(gradient_ratio / rest_ratio, 0.0, 1.0);
        }
        self.net_membrane_current = finite_clamp(net_current, -1000.0, 1000.0);
        self.gradient_integrity = finite_clamp(gradient_sum / ION_COUNT as f32, 0.0, 1.0);

        let ca_i = IonId::Calcium as usize;
        let ca_ratio = finite_clamp(
            self.intracellular_mm[ca_i] / REST_INTRACELLULAR_MM[ca_i],
            1.0,
            CA_SIGNAL_FULL_MM / REST_INTRACELLULAR_MM[ca_i],
        );
        self.calcium_signal = finite_clamp(
            ca_ratio.ln() / (CA_SIGNAL_FULL_MM / REST_INTRACELLULAR_MM[ca_i]).ln(),
            0.0,
            1.0,
        );

        let cl_i = IonId::Chloride as usize;
        let cl_drive = self.membrane_potential_mv - self.reversal_potential_mv[cl_i];
        self.chloride_efficacy = finite_clamp(0.5 + cl_drive / 20.0, 0.0, 1.0);
        self.excitability = finite_clamp(
            (self.membrane_potential_mv - RESTING_MEMBRANE_MV) / 60.0,
            0.0,
            1.0,
        );

        if !conductance_sum.is_finite() {
            self.conductance = [0.0055, 0.475, 0.945, 0.11];
        }
    }

    /// Clamp/replace all persisted fields into physiologically bounded,
    /// finite ranges. This is the NaN/∞ circuit breaker for state loaded
    /// from mmap or perturbed by malformed inputs.
    pub fn sanitize(&mut self) {
        for i in 0..ION_COUNT {
            self.intracellular_mm[i] = finite_clamp(
                finite_or(self.intracellular_mm[i], REST_INTRACELLULAR_MM[i]),
                MIN_INTRACELLULAR_MM[i],
                MAX_INTRACELLULAR_MM[i],
            );
            self.extracellular_mm[i] = finite_clamp(
                finite_or(self.extracellular_mm[i], REST_EXTRACELLULAR_MM[i]),
                MIN_EXTRACELLULAR_MM[i],
                MAX_EXTRACELLULAR_MM[i],
            );
            self.reversal_potential_mv[i] =
                finite_clamp(self.reversal_potential_mv[i], -200.0, 250.0);
            self.conductance[i] = finite_clamp(self.conductance[i], 0.0, 4.0);
            self.current_density[i] = finite_clamp(self.current_density[i], -1000.0, 1000.0);
        }
        self.membrane_potential_mv = finite_clamp(
            finite_or(self.membrane_potential_mv, RESTING_MEMBRANE_MV),
            -120.0,
            80.0,
        );
        self.nak_pump_rate = finite_clamp(self.nak_pump_rate, 0.0, NAK_MAX_RATE_MM_PER_S);
        self.kcl_cotransporter_flux = finite_clamp(self.kcl_cotransporter_flux, -0.08, 0.12);
        self.ncx_flux = finite_clamp(
            self.ncx_flux,
            -NCX_REVERSE_GAIN_MM_PER_S / CALCIUM_FREE_FRACTION,
            NCX_REVERSE_GAIN_MM_PER_S / CALCIUM_FREE_FRACTION,
        );
        self.atp_availability = finite_clamp(self.atp_availability, 0.0, 1.0);
        self.calcium_signal = finite_clamp(self.calcium_signal, 0.0, 1.0);
        self.chloride_efficacy = finite_clamp(self.chloride_efficacy, 0.0, 1.0);
        self.excitability = finite_clamp(self.excitability, 0.0, 1.0);
        self.gradient_integrity = finite_clamp(self.gradient_integrity, 0.0, 1.0);
        self.energy_load = finite_clamp(self.energy_load, 0.0, 1.0);
        self.net_membrane_current = finite_clamp(self.net_membrane_current, -1000.0, 1000.0);
    }
}

impl Default for IonState {
    /// Return the physiological resting ion state.
    fn default() -> Self {
        Self::new()
    }
}

/// Numerically stable logistic function used for bounded pump modulation.
#[inline]
fn sigmoid(x: f32) -> f32 {
    if x > 20.0 {
        1.0
    } else if x < -20.0 {
        0.0
    } else {
        1.0 / (1.0 + (-x).exp())
    }
}

// ─── Compile-time layout assertions ──────────────────────────────

const _: () = {
    use core::mem::offset_of;
    assert!(core::mem::size_of::<IonState>() == 124);
    assert!(offset_of!(IonState, intracellular_mm) == 0);
    assert!(offset_of!(IonState, extracellular_mm) == 16);
    assert!(offset_of!(IonState, reversal_potential_mv) == 32);
    assert!(offset_of!(IonState, conductance) == 48);
    assert!(offset_of!(IonState, current_density) == 64);
    assert!(offset_of!(IonState, membrane_potential_mv) == 80);
    assert!(offset_of!(IonState, nak_pump_rate) == 84);
    assert!(offset_of!(IonState, kcl_cotransporter_flux) == 88);
    assert!(offset_of!(IonState, ncx_flux) == 92);
    assert!(offset_of!(IonState, atp_availability) == 96);
    assert!(offset_of!(IonState, calcium_signal) == 100);
    assert!(offset_of!(IonState, chloride_efficacy) == 104);
    assert!(offset_of!(IonState, excitability) == 108);
    assert!(offset_of!(IonState, gradient_integrity) == 112);
    assert!(offset_of!(IonState, energy_load) == 116);
    assert!(offset_of!(IonState, net_membrane_current) == 120);
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Pump rate after one tick from the given state overrides.
    fn pump_rate_with(f: impl Fn(&mut IonState)) -> f32 {
        pump_rate_with_dt(0.1, f)
    }

    /// Pump rate after a tick of `dt` seconds — short `dt` keeps an
    /// imposed voltage from relaxing before the rate is read.
    fn pump_rate_with_dt(dt: f32, f: impl Fn(&mut IonState)) -> f32 {
        let neuro = NeurochemicalVector::new(0);
        let mut state = IonState::new();
        f(&mut state);
        state.tick(&neuro, dt);
        state.nak_pump_rate
    }

    /// Intracellular Na⁺ load accelerates the pump — the cooperative
    /// Hill drive exists precisely to meet the influx it reverses.
    #[test]
    fn nak_pump_accelerates_with_sodium_load() {
        let rest = pump_rate_with(|_| {});
        let loaded = pump_rate_with(|s| {
            s.intracellular_mm[IonId::Sodium as usize] = 40.0;
        });
        assert!(
            loaded > rest * 1.2,
            "Na_i 40 mM should speed the pump: rest {rest} vs loaded {loaded}"
        );
    }

    /// Depolarization raises the electrogenic forward rate (Luo–Rudy
    /// `f_NaK`), so the pump runs faster at −20 mV than at rest.
    /// Measured at 1 ms: the 25 ms membrane time constant would relax
    /// an imposed voltage back toward rest inside a full tick.
    #[test]
    fn nak_pump_accelerates_on_depolarization() {
        let rest = pump_rate_with_dt(0.001, |_| {});
        let depol = pump_rate_with_dt(0.001, |s| s.membrane_potential_mv = -20.0);
        assert!(
            depol > rest * 1.2,
            "depolarized pump should run faster: rest {rest} vs depol {depol}"
        );
    }

    /// The dynamic chain end-to-end: elevated glutamate opens Na⁺
    /// conductance, the chord equation depolarizes the membrane, and
    /// the voltage factor accelerates the pump — driven by the model's
    /// own trajectory, not an imposed field.
    #[test]
    fn nak_pump_follows_glutamate_driven_depolarization() {
        use crate::state::neurochemical::NeuroTickParams;

        let neuro_rest = NeurochemicalVector::new(0);
        let mut rest_state = IonState::new();
        rest_state.tick(&neuro_rest, 0.1);
        let rest = rest_state.nak_pump_rate;

        let mut neuro_glu = NeurochemicalVector::new(0);
        neuro_glu.apply_impulse(crate::neurochemical::glutamate::INDEX, 2.0, 0);
        // Impulses touch level/velocity directly; one neuro tick
        // refreshes effective levels so the ion layer sees the drive.
        neuro_glu.tick_with_params(&NeuroTickParams::DEFAULT);
        let mut glu_state = IonState::new();
        glu_state.tick(&neuro_glu, 0.3);

        // The K⁺-bucket split of the synaptic cation conductance
        // opposes part of the depolarization, so the achieved ΔV is
        // modest — assert the chain, not an arbitrary magnitude:
        // the membrane depolarized and the pump tracked its live
        // voltage rather than a static resting factor.
        assert!(
            glu_state.membrane_potential_mv > rest_state.membrane_potential_mv + 1.0,
            "glutamate drive should depolarize: rest {:.1} mV vs driven {:.1} mV",
            rest_state.membrane_potential_mv,
            glu_state.membrane_potential_mv
        );
        assert!(
            glu_state.nak_pump_rate > rest,
            "depolarized pump should outrun rest: {rest} vs {}",
            glu_state.nak_pump_rate
        );
    }

    /// The EM coupling signal is neutral at rest and rises with real
    /// ionic work — depolarization, Ca²⁺ load, gradient loss, and
    /// pump workload above the seeded rest all contribute.
    #[test]
    fn em_exertion_neutral_at_rest_and_bounded() {
        let mut rest = IonState::new();
        rest.tick(&NeurochemicalVector::new(0), 0.1);
        let rest_exertion = rest.em_exertion();
        assert!(
            rest_exertion < 0.15,
            "resting exertion should be near zero, got {rest_exertion}"
        );

        // Field-level check: every contributor saturates the signal.
        let mut maxed = IonState::new();
        maxed.excitability = 1.0;
        maxed.calcium_signal = 1.0;
        maxed.gradient_integrity = 0.0;
        maxed.energy_load = 1.0;
        assert!(maxed.em_exertion() > 0.9);

        // Dynamic chain: sustained glutamate drive depolarizes the
        // membrane and loads the pumps — exertion must exceed rest.
        use crate::state::neurochemical::NeuroTickParams;
        let mut neuro = NeurochemicalVector::new(0);
        neuro.apply_impulse(crate::neurochemical::glutamate::INDEX, 2.0, 0);
        neuro.tick_with_params(&NeuroTickParams::DEFAULT);
        let mut driven = IonState::new();
        for _ in 0..30 {
            driven.tick(&neuro, 0.1);
        }
        assert!(
            driven.em_exertion() > rest_exertion,
            "driven exertion {} should exceed rest {}",
            driven.em_exertion(),
            rest_exertion
        );
    }

    /// The EM readout is a pure evaluation: invalid field inputs fail
    /// safe to zero rather than propagating NaN, and a corrupted state
    /// snapshot is sanitized before the Nernst/chord sum is taken.
    #[test]
    fn em_coupling_fails_safe_on_nonfinite_inputs() {
        let state = IonState::new();
        let zero_field = state.couple_em_field(0.0, 0.0);
        let expected_ionic: f64 = state.current_density.iter().map(|&i| i as f64).sum();
        assert!(
            (zero_field.ionic_current - expected_ionic).abs() < 1.0e-5,
            "zero-field coupling should recover the chord current: {} vs {expected_ionic}",
            zero_field.ionic_current
        );
        assert_eq!(zero_field.net_charge_in_meq_l, 0.0);
        assert_eq!(zero_field.net_charge_out_meq_l, 0.0);
        assert!(zero_field.donnan_ratio_cl.is_finite() && zero_field.donnan_ratio_cl > 0.0);

        let bad_inputs = state.couple_em_field(f64::NAN, f64::INFINITY);
        assert_eq!(bad_inputs.delta_vm_mv, 0.0);
        assert_eq!(bad_inputs.displacement_current_a_m2, 0.0);
        assert!(bad_inputs.ionic_current.is_finite());
        assert!(bad_inputs.net_charge_in_meq_l.is_finite());
        assert!(bad_inputs.net_charge_out_meq_l.is_finite());
        assert!(bad_inputs.donnan_ratio_cl.is_finite());

        let mut corrupted = IonState::new();
        corrupted.membrane_potential_mv = f32::NAN;
        corrupted.conductance[IonId::Sodium as usize] = f32::NAN;
        corrupted.intracellular_mm[IonId::Sodium as usize] = f32::NAN;
        corrupted.extracellular_mm[IonId::Chloride as usize] = f32::NEG_INFINITY;
        let coupled = corrupted.couple_em_field(1.0e5, 1.0e3);
        assert!(coupled.delta_vm_mv.is_finite());
        assert!(coupled.ionic_current.is_finite());
        assert!(coupled.displacement_current_a_m2.is_finite());
        assert!(coupled.net_charge_in_meq_l.is_finite());
        assert!(coupled.net_charge_out_meq_l.is_finite());
        assert!(coupled.donnan_ratio_cl.is_finite() && coupled.donnan_ratio_cl > 0.0);
    }

    /// ATP gates the pump hyperbolically: severe depletion slows but
    /// does not stall it — a linear gate would zero the pump at low
    /// ATP and erase the gradient outright.
    #[test]
    fn nak_pump_atp_gate_is_saturating_not_linear() {
        let healthy = pump_rate_with(|_| {});
        let depleted = pump_rate_with(|s| s.atp_availability = 0.1);
        assert!(depleted > 0.0, "pump must not stall outright at ATP 0.1");
        assert!(
            depleted < healthy,
            "depleted ATP should slow the pump: {depleted} vs {healthy}"
        );
    }
}
