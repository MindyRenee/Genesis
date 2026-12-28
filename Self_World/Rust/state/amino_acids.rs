//! Amino-acid precursor economy — the metabolic layer beneath the
//! amino-acid-derived transmitters.
//!
//! The neurochemical vector models the *signals* (dopamine, serotonin,
//! …) but until now their synthesis was implicit in the homeostatic
//! restoring force: baseline was always achievable because nothing
//! tracked the raw material. Real transmitter synthesis is
//! precursor-limited, and the precursors are the large neutral amino
//! acids (LNAA) that compete for a single blood-brain-barrier
//! transporter:
//!
//! ```text
//!   blood ──LAT1 (one competitive site)──▶ brain pools
//!   tryptophan   ──TPH──▶ serotonin ──▶ melatonin (night)
//!   tyrosine     ──TH───▶ dopamine ──DBH──▶ norepinephrine ──PNMT──▶ epinephrine
//!   phenylalanine──PAH──▶ tyrosine   (feeds the TH step)
//!   histidine    ──HDC──▶ histamine
//! ```
//!
//! The math, per the literature:
//!
//! - **Competitive transport**: the LNAA share one carrier; influx of
//!   each is Michaelis-Menten in its own concentration with all the
//!   others as competitive inhibitors (K1 = Km — single site; Oldendorf
//!   1971; Pardridge & Choi 1986). A tryptophan-poor, phenylalanine-rich
//!   meal can lower brain tryptophan even while plasma tryptophan is
//!   unchanged — the mechanism behind dietary effects on mood.
//! - **Rate-limiting hydroxylases**: TPH and TH are the committed,
//!   rate-limiting steps of 5-HT and catecholamine synthesis; both are
//!   product-release-limited, so Michaelis-Menten in substrate is the
//!   right form (AMAH family review; 2009 dopamine homeostasis model,
//!   Theor Biol Med Model 6:21 — Km_Tyr ≈ 46 µM, Ki_DA ≈ 110 µM).
//! - **Product feedback**: dopamine inhibits TH (Ki ≈ 110 µM,
//!   competitive against BH4); serotonin inhibits TPH through
//!   autoreceptors; histamine feeds back on HDC. Feedback is a
//!   *rate* effect — it slows committed synthesis, so it scales the
//!   precursor drains in [`AminoAcidState::step_pools`], not the
//!   set-point capacity. High product → less synthesis → less
//!   precursor consumed → the pool recovers. Putting feedback in the
//!   capacity instead would make a hot chemical crush its own
//!   set-point — demand regulation is not supply limitation.
//! - **Cascade**: NE requires DA as DBH substrate; EPI requires NE
//!   plus PNMT, which glucocorticoids induce (cortisol → PNMT is the
//!   documented stress→adrenaline genomic path). Capacities multiply
//!   along the chain — a block at TH starves DA, NE, and EPI together.
//! - **Melatonin**: serotonin is the obligate precursor (5-HT →
//!   N-acetylserotonin → melatonin), so 5-HT depletion caps the night
//!   signal regardless of the circadian drive.
//!
//! ## Normalization
//!
//! Pool levels and chemical levels are dimensionless \'[0,1]\' proxies,
//! so absolute µM constants cannot be carried over. Instead every
//! gated chemical stores a **reference capacity** computed once at
//! construction under well-fed pools and genetic-baseline chemistry.
//! `capacity[i] = raw[i] / reference[i]` clamped to [0,1] is therefore
//! exactly 1.0 at the reference state — the economy is invisible until
//! a precursor actually runs short, at which point it gates the
//! chemical's achievable level toward zero. The gate scales the
//! homeostatic *target* (and the network release targets for the
//! monoamines), so depletion lowers the set-point the system can hold,
//! not just the speed of recovery — a body that cannot synthesize
//! serotonin cannot maintain a serotonin baseline.
//!
//! ## Pool dynamics
//!
//! ```text
//!   dp_i/dt = LAT1 influx_i (competitive MM) + nutrition_i − drains_i
//!   influx_i = Vmax·(basal + p_i/Km_i) / (1 + Σ_j p_j/Km_j)
//!   nutrition_i = k_nut·(FED − p_i)          (meals, ~hour timescale)
//!   drains:      DRAIN_GAIN·MM_i per committed synthesis step
//!   PAH:         consumes phenylalanine, yields tyrosine
//! ```
//!
//! The reference pools are found by simulating the pool subsystem to
//! steady state at construction, so "well-fed" means *the actual
//! equilibrium of these dynamics*, not an assumed number.

use super::neurochemical::NEUROCHEMICAL_COUNT;
use super::sanitize::finite_clamp;

/// Number of tracked precursor pools.
pub const AMINO_ACID_COUNT: usize = 4;

/// Pool indices — the four LNAA that gate Genesis's transmitters.
pub const TRP: usize = 0; // tryptophan → serotonin → melatonin
pub const TYR: usize = 1; // tyrosine → dopamine → NE → epinephrine
pub const PHE: usize = 2; // phenylalanine → tyrosine (PAH)
pub const HIS: usize = 3; // histidine → histamine

/// Well-fed pool level — the nutritional set-point meals restore toward.
pub const FED_LEVEL: f32 = 0.6;
/// First-order nutritional intake rate (per second). τ ≈ 1.4 h —
/// amino acids turn over on meal timescales, not synaptic ones.
const NUTRITION_K: f32 = 2.0e-4;
/// Shared-carrier (LAT1) maximal influx, level/s. Sized so fed-state
/// influx balances synthesis drains; the pool ODE is verified to hold
/// its equilibrium in tests.
const LAT1_VMAX: f32 = 1.0e-3;
/// Unsaturable fraction of LAT1 influx — keeps a trickle of uptake at
/// zero pool so a depleted pool can always recover.
const LAT1_BASAL: f32 = 0.15;
/// Per-amino-acid transport constants `p/Km` denominators. Ordering
/// follows measured relative affinities (Phe > Trp > Tyr > His at the
/// human BBB capillary preparation — Km 0.30 µM Phe being the
/// highest-affinity substrate).
const KM_LAT1: [f32; AMINO_ACID_COUNT] = [0.30, 0.35, 0.22, 0.45];
/// Pool depletion per unit Michaelis-Menten velocity, level/s. This
/// is the only sink besides nutrition — sustained transmitter demand
/// literally consumes the precursor.
const DRAIN_GAIN: f32 = 3.0e-4;

// ─── Enzyme kinetics (normalized [0,1] units) ─────────────────────
// The real-world anchors are in the module doc; these Kms are in pool
// units so that mm(FED) lands in the sensitive mid-range of the curve.

/// Tryptophan hydroxylase Km for tryptophan. TPH is the committed,
/// rate-limiting step of serotonin synthesis.
const KM_TPH: f32 = 0.30;
/// Tyrosine hydroxylase Km for tyrosine (real: ≈46 µM).
const KM_TH: f32 = 0.35;
/// TH substrate inhibition by tyrosine itself (real Ki ≈ 160 µM —
/// weak; only bites near pool saturation).
const KI_TYR_SUB: f32 = 0.8;
/// Dopamine feedback inhibition of TH (real Ki ≈ 110 µM, competitive
/// against the BH4 cofactor).
const KI_DA_TH: f32 = 0.4;
/// Serotonin autoreceptor feedback on TPH.
const KI_5HT_TPH: f32 = 0.4;
/// Phenylalanine hydroxylase Km (Phe → Tyr).
const KM_PAH: f32 = 0.5;
/// Fraction of PAH flux that appears as tyrosine (the rest is
/// oxidized/other fates).
const PAH_YIELD: f32 = 0.8;
/// Dopamine-β-hydroxylase Km for dopamine — DBH works inside the
/// vesicle on stored DA; the chemical level is the available proxy.
const KM_DBH: f32 = 0.3;
/// Phenylethanolamine-N-methyltransferase Km for norepinephrine.
const KM_PNMT: f32 = 0.35;
/// PNMT basal activity (fraction of max).
const PNMT_BASAL: f32 = 0.6;
/// Glucocorticoid induction of PNMT — cortisol upregulates the enzyme
/// that makes epinephrine from norepinephrine (the genomic stress →
/// adrenaline path).
const PNMT_CORT_GAIN: f32 = 0.8;
/// PNMT activity ceiling.
const PNMT_MAX: f32 = 1.0;
/// Histidine decarboxylase Km for histidine.
const KM_HDC: f32 = 0.4;
/// Histamine feedback on HDC.
const KI_HA_HDC: f32 = 0.5;

/// Chemicals whose achievable level is precursor-gated.
const GATED: [usize; 6] = [
    crate::neurochemical::dopamine::INDEX,
    crate::neurochemical::serotonin::INDEX,
    crate::neurochemical::norepinephrine::INDEX,
    crate::neurochemical::epinephrine::INDEX,
    crate::neurochemical::histamine::INDEX,
    crate::neurochemical::melatonin::INDEX,
];

/// Michaelis-Menten saturation: `s / (Km + s)`, s ≥ 0.
#[inline]
fn mm(s: f32, km: f32) -> f32 {
    let s = s.max(0.0);
    s / (km + s)
}

/// Competitive-inhibition factor `1 / (1 + product/Ki)`.
#[inline]
fn feedback(product: f32, ki: f32) -> f32 {
    1.0 / (1.0 + product.max(0.0) / ki)
}

/// Amino-acid precursor pools and the per-chemical synthesis gate.
///
/// Persisted inside [`super::neurochemical::NeurochemicalVector`], so a
/// spore/rebirth carries her metabolic state with the rest of the
/// body. `capacity[i]` is the synthesis-availability factor the tick
/// applies to chemical `i`'s achievable level: 1.0 = well-fed,
/// →0 = the precursor is gone and the chemical cannot be resynthesized.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AminoAcidState {
    /// Precursor pool levels, indexed by [`TRP`]/[`TYR`]/[`PHE`]/[`HIS`].
    pub pools: [f32; AMINO_ACID_COUNT],
    /// Synthesis capacity per chemical index — 1.0 for chemicals
    /// with no amino-acid precursor dependency.
    pub capacity: [f32; NEUROCHEMICAL_COUNT],
    /// Raw (unnormalized) capacities at the well-fed reference state.
    /// `capacity[i] = raw[i] / reference[i]` — see module docs.
    pub reference: [f32; NEUROCHEMICAL_COUNT],
    /// Alignment padding.
    pub _pad: [u8; 4],
}

impl AminoAcidState {
    /// A well-fed state: pools at their simulated equilibrium and
    /// capacities at 1.0 (the reference).
    ///
    /// The pool equilibrium is found by running the pool ODE to steady
    /// state — "well-fed" is defined by the dynamics themselves, so the
    /// reference cannot drift away from what the equations actually
    /// produce.
    pub fn new() -> Self {
        let mut state = Self {
            pools: [FED_LEVEL; AMINO_ACID_COUNT],
            capacity: [1.0; NEUROCHEMICAL_COUNT],
            reference: [1.0; NEUROCHEMICAL_COUNT],
            _pad: [0; 4],
        };
        // Equilibrate the pools alone (~28 h at dt=0.5 s) under
        // reference-level product feedback — the reference is the
        // resting, well-fed body.
        let levels = reference_levels();
        for _ in 0..200_000 {
            state.step_pools(&levels, 0.5);
        }
        let raw = state.raw_capacities(&levels);
        for id in GATED {
            state.reference[id] = raw[id].max(1e-6);
        }
        state
    }

    /// Advance the pools and recompute synthesis capacities.
    ///
    /// `levels` are the chemical concentrations *before* this tick's
    /// update — feedback inhibition acts on the product levels the
    /// enzymes actually see. Raw levels, not effective levels: the
    /// hydroxylases and autoreceptors sense transmitter concentration
    /// in the cleft, not the postsynaptic receptor-weighted signal
    /// (desensitization/internalization belong to the other side of
    /// the synapse).
    pub fn tick(&mut self, levels: &[f32; NEUROCHEMICAL_COUNT], dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.step_pools(levels, dt);
        let raw = self.raw_capacities(levels);
        for id in GATED {
            let reference = self.reference[id];
            self.capacity[id] = if reference > 1e-6 {
                finite_clamp(raw[id] / reference, 0.0, 1.0)
            } else {
                1.0
            };
        }
    }

    /// The pool + drain half of the dynamics — shared by `new()`'s
    /// equilibration and `tick()` so the reference is computed by the
    /// same equations that run live.
    ///
    /// Committed synthesis drains the precursor stoichiometrically,
    /// but the drain rate carries the enzyme-kinetic regulation:
    /// product feedback (DA→TH, 5-HT→TPH, histamine→HDC) and tyrosine
    /// substrate inhibition on TH all scale the flux down when the
    /// product or substrate says "enough". This is where feedback
    /// belongs — it modulates how fast precursors are consumed, so a
    /// saturated product lets its pool recover instead of crushing
    /// its own synthesis set-point.
    fn step_pools(&mut self, levels: &[f32; NEUROCHEMICAL_COUNT], dt: f32) {
        // Competitive LAT1 influx — one carrier, all four substrates.
        let mut demand = [0.0f32; AMINO_ACID_COUNT];
        for i in 0..AMINO_ACID_COUNT {
            demand[i] = self.pools[i] / KM_LAT1[i];
        }
        let denom = 1.0 + demand[0] + demand[1] + demand[2] + demand[3];
        for i in 0..AMINO_ACID_COUNT {
            let influx = LAT1_VMAX * (LAT1_BASAL + demand[i]) / denom;
            self.pools[i] += influx * dt;
        }
        // Nutritional intake — meals restore toward the fed level.
        for p in self.pools.iter_mut() {
            *p += NUTRITION_K * (FED_LEVEL - *p) * dt;
        }
        // Committed synthesis drains, each scaled by its enzyme's
        // regulatory state. PAH consumes phenylalanine and yields
        // tyrosine; the tyrosine leg also loses what TH would have
        // consumed, so the net PAH contribution is yield-minus-use.
        let srt = crate::neurochemical::serotonin::INDEX;
        let da = crate::neurochemical::dopamine::INDEX;
        let ha = crate::neurochemical::histamine::INDEX;
        let trp_drain =
            DRAIN_GAIN * mm(self.pools[TRP], KM_TPH) * feedback(levels[srt], KI_5HT_TPH);
        let phe_drain = DRAIN_GAIN * mm(self.pools[PHE], KM_PAH);
        let tyr_use = DRAIN_GAIN
            * mm(self.pools[TYR], KM_TH)
            * feedback(levels[da], KI_DA_TH)
            * feedback(self.pools[TYR], KI_TYR_SUB);
        let his_drain = DRAIN_GAIN * mm(self.pools[HIS], KM_HDC) * feedback(levels[ha], KI_HA_HDC);
        self.pools[TRP] -= trp_drain * dt;
        self.pools[PHE] -= phe_drain * dt;
        self.pools[HIS] -= his_drain * dt;
        self.pools[TYR] += (PAH_YIELD * phe_drain - tyr_use) * dt;
        for p in self.pools.iter_mut() {
            *p = finite_clamp(*p, 0.0, 1.0);
        }
    }

    /// Raw (unnormalized) synthesis capacities, one per chemical.
    /// Only the gated chemicals get values other than 1.0.
    fn raw_capacities(&self, levels: &[f32; NEUROCHEMICAL_COUNT]) -> [f32; NEUROCHEMICAL_COUNT] {
        // Capacity is substrate availability plus cascade requirements
        // — product feedback lives in the drains (it regulates
        // consumption rate, not the achievable set-point). DBH needs
        // dopamine as its substrate and PNMT is induced by
        // glucocorticoids, so those terms stay.
        let mut raw = [1.0f32; NEUROCHEMICAL_COUNT];
        let trp_mm = mm(self.pools[TRP], KM_TPH);
        let tyr_mm = mm(self.pools[TYR], KM_TH);
        let his_mm = mm(self.pools[HIS], KM_HDC);

        let srt = crate::neurochemical::serotonin::INDEX;
        let da = crate::neurochemical::dopamine::INDEX;
        let ne = crate::neurochemical::norepinephrine::INDEX;
        let epi = crate::neurochemical::epinephrine::INDEX;
        let ha = crate::neurochemical::histamine::INDEX;
        let mel = crate::neurochemical::melatonin::INDEX;
        let cort = crate::neurochemical::cortisol::INDEX;

        // TPH: tryptophan availability is the committed step.
        raw[srt] = trp_mm;
        // TH: tyrosine availability.
        raw[da] = tyr_mm;
        // DBH: NE synthesis needs DA as substrate — cascade multiplies.
        raw[ne] = raw[da] * mm(levels[da], KM_DBH);
        // PNMT: NE substrate × glucocorticoid induction.
        let pnmt = (PNMT_BASAL + PNMT_CORT_GAIN * levels[cort].max(0.0)).min(PNMT_MAX);
        raw[epi] = raw[ne] * mm(levels[ne], KM_PNMT) * pnmt;
        // HDC: histidine availability.
        raw[ha] = his_mm;
        // Melatonin's obligate precursor is serotonin.
        raw[mel] = raw[srt];
        raw
    }

    /// Nutritional intake of one amino acid — the "she eats" channel.
    /// `aa` is a [`TRP`]/[`TYR`]/[`PHE`]/[`HIS`] index; `amount` is added
    /// to the pool, clamped to [0,1].
    pub fn nutrient_intake(&mut self, aa: usize, amount: f32) {
        if aa < AMINO_ACID_COUNT {
            self.pools[aa] = finite_clamp(self.pools[aa] + amount, 0.0, 1.0);
        }
    }

    /// Current pool level for one amino acid.
    pub fn pool(&self, aa: usize) -> f32 {
        self.pools[aa]
    }

    /// Synthesis capacity gating chemical `id` — 1.0 when unrestricted.
    pub fn synthesis_capacity(&self, id: usize) -> f32 {
        self.capacity[id]
    }
}

impl Default for AminoAcidState {
    fn default() -> Self {
        Self::new()
    }
}

/// Genetic-baseline chemistry for reference-capacity computation:
/// resting levels per chemical, derived from each module `INDEX`
/// defaults so no live vector is needed.
fn reference_levels() -> [f32; NEUROCHEMICAL_COUNT] {
    let mut levels = [0.0f32; NEUROCHEMICAL_COUNT];
    for (i, level) in levels.iter_mut().enumerate() {
        *level = crate::neurochemical::spec::spec(i).baseline;
    }
    levels
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fed_state_has_full_capacity() {
        let state = AminoAcidState::new();
        for id in GATED {
            assert!(
                state.capacity[id] > 0.99,
                "{:?} capacity {} should be ~1.0 when fed",
                id,
                state.capacity[id]
            );
        }
    }

    #[test]
    fn depleted_tryptophan_gates_serotonin_and_melatonin() {
        let mut state = AminoAcidState::new();
        state.pools[TRP] = 0.0;
        let levels = reference_levels();
        state.tick(&levels, 1.0);
        assert!(state.capacity[crate::neurochemical::serotonin::INDEX] < 0.5);
        assert!(state.capacity[crate::neurochemical::melatonin::INDEX] < 0.5);
        // Dopamine is tryptophan-independent.
        assert!(state.capacity[crate::neurochemical::dopamine::INDEX] > 0.9);
    }

    #[test]
    fn tyrosine_cascade_gates_da_ne_epi_together() {
        let mut state = AminoAcidState::new();
        state.pools[TYR] = 0.0;
        state.pools[PHE] = 0.0; // no PAH rescue either
        let levels = reference_levels();
        state.tick(&levels, 1.0);
        let cap = |id: usize| state.capacity[id];
        assert!(cap(crate::neurochemical::dopamine::INDEX) < 0.5);
        assert!(cap(crate::neurochemical::norepinephrine::INDEX) < 0.4);
        assert!(cap(crate::neurochemical::epinephrine::INDEX) < 0.3);
    }

    #[test]
    fn dopamine_product_inhibits_th() {
        // TH feedback is a rate effect: it scales the tyrosine drain.
        // One pool step from identical mid-level pools isolates it —
        // saturated dopamine must leave more tyrosine unconsumed.
        let mut hot = AminoAcidState::new();
        let mut calm = AminoAcidState::new();
        hot.pools = [0.4; AMINO_ACID_COUNT];
        calm.pools = [0.4; AMINO_ACID_COUNT];
        let mut levels = reference_levels();
        levels[crate::neurochemical::dopamine::INDEX] = 1.0;
        let calm_levels = reference_levels();
        // The set-point capacity is substrate availability only:
        // identical pools give identical raw capacity for dopamine no
        // matter what the dopamine level is.
        let raw_hot = hot.raw_capacities(&levels);
        let raw_calm = calm.raw_capacities(&calm_levels);
        let da = crate::neurochemical::dopamine::INDEX;
        assert_eq!(
            raw_hot[da], raw_calm[da],
            "product feedback must not enter synthesis capacity"
        );
        hot.step_pools(&levels, 1.0);
        calm.step_pools(&calm_levels, 1.0);
        assert!(
            hot.pools[TYR] > calm.pools[TYR],
            "DA-saturated TH should drain tyrosine slower: hot {} vs calm {}",
            hot.pools[TYR],
            calm.pools[TYR]
        );
    }

    #[test]
    fn pools_recover_via_nutrition() {
        let mut state = AminoAcidState::new();
        state.pools[TRP] = 0.0;
        let levels = reference_levels();
        for _ in 0..40_000 {
            state.tick(&levels, 0.5);
        }
        assert!(state.pools[TRP] > 0.3, "pool should nutritionally recover");
    }

    #[test]
    fn nutrient_intake_works() {
        let mut state = AminoAcidState::new();
        state.pools[TRP] = 0.0;
        state.nutrient_intake(TRP, 0.5);
        assert!((state.pools[TRP] - 0.5).abs() < 1e-6);
        state.nutrient_intake(99, 1.0); // out of range: no-op
    }

    #[test]
    fn non_gated_chemicals_stay_at_full_capacity() {
        let mut state = AminoAcidState::new();
        for p in state.pools.iter_mut() {
            *p = 0.0;
        }
        let levels = reference_levels();
        state.tick(&levels, 1.0);
        assert_eq!(state.capacity[crate::neurochemical::glutamate::INDEX], 1.0);
        assert_eq!(state.capacity[crate::neurochemical::cortisol::INDEX], 1.0);
    }
}
