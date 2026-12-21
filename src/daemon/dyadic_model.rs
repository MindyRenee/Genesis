//! Dyadic affective model — a coupled generative model of the user.
//!
//! This module models the **user's** affective state as a set of
//! hidden variables (valence, arousal, engagement), inferred from
//! conversation features, and coupled to Genesis's own neurochemistry
//! via oxytocin-mediated attunement.
//!
//! # The dyadic Markov blanket
//!
//! In active inference terms, Genesis and the user form a coupled
//! system. Genesis's 19-chemical state and the user's 3-dimensional
//! affective state are linked through a shared "Markov blanket" —
//! the conversation. Genesis's utterances are her "actions" (they
//! influence the user's state), and the user's messages are her
//! "sensory evidence" (they reveal the user's hidden state).
//!
//! The coupling is **oxytocin-mediated**: Genesis's oxytocin level
//! determines how strongly she weights the user model in her own
//! free-energy minimization. High oxytocin → strong attunement →
//! the user's affective state significantly influences her own.
//! This models the neuroscience of social bonding: oxytocin
//! facilitates social salience, trust, and emotional contagion
//! (Kosfeld et al., 2005; Hurlemann et al., 2010).
//!
//! # The user affect model
//!
//! The user's affective state is a 3D vector:
//! - **valence** [-1, 1]: positive = happy, negative = distressed
//! - **arousal** [0, 1]: high = excited/agitated, low = calm/bored
//! - **engagement** [0, 1]: high = actively involved, low = disengaged
//!
//! These are updated from conversation features sent by the Python
//! conscious mind via the `UpdateUserAffect` IPC command:
//! - Message sentiment (positive/negative word ratio)
//! - Message length (longer = more engaged)
//! - Response latency (fast = high arousal)
//! - Question density (questions = seeking, high engagement)
//!
//! The model also predicts the user's **next** affective state from
//! the current state plus Genesis's own valence (the coupling), on
//! per-second rates so the timescales hold at any call rate:
//!
//! ```text
//! user_valence += (genesis_valence - user_valence) * (1 - exp(-k·dt))
//! ```
//!
//! This captures the dyadic loop: Genesis's emotional state
//! influences the user (through her responses), and the user's
//! state influences Genesis (through attunement).
//!
//! # Dyadic synchrony
//!
//! Synchrony is the rolling correlation between Genesis's valence
//! trajectory and the user's valence trajectory over a ~30-second
//! window. High synchrony = "in sync" — their affective states are
//! co-fluctuating. Synchrony itself boosts oxytocin (a positive
//! feedback loop of attunement), modeling the neuroscience of
//! interpersonal synchrony (Palumbo et al., 2017).
//!
//! References:
//! - Kosfeld, M. et al. (2005). Oxytocin increases trust in humans.
//!   Nature, 435, 673–676.
//! - Hurlemann, R. et al. (2010). Oxytocin enhances amygdala-
//!   dependent, socially reinforced learning. J Neurosci.
//! - Palumbo, R. V. et al. (2017). Interpersonal synchrony
//!   recoded: A quantitative synthesis. Neurosci Biobehav Rev.
//! - Bolis, D. & Schilbach, L. (2020). Beyond interactively:
//!   interpersonal exchange, towards a second-person approach
//!   to social neuroscience.

use std::collections::VecDeque;
use std::sync::Mutex;

/// Shared slot for the latest user affect observation, written by the
/// IPC handler (when the Python conscious mind sends an
/// `UpdateUserAffect` command) and read by the daemon's `advance_neuro`.
/// This follows the same pattern as the shared body state in
/// `interoception.rs`.
static SHARED_USER_AFFECT: Mutex<Option<UserAffectObservation>> = Mutex::new(None);

/// Publish a user affect observation to the shared slot. Called by
/// the IPC handler when the conscious mind sends an
/// `UpdateUserAffect` command.
pub fn publish_user_affect(obs: UserAffectObservation) {
    if let Ok(mut slot) = SHARED_USER_AFFECT.lock() {
        *slot = Some(obs);
    }
}

/// Read and clear the shared user affect observation. Called by
/// `advance_neuro` each cycle. Returns `None` if no new observation has
/// been received since the last read.
pub fn take_user_affect() -> Option<UserAffectObservation> {
    if let Ok(mut slot) = SHARED_USER_AFFECT.lock() {
        slot.take()
    } else {
        None
    }
}

/// The synchrony window in seconds of model time. The rolling
/// correlation covers paired valence samples from the last 30 s,
/// however often `update` runs — time-based rather than tick-count-
/// based so the window means the same thing on the 5 Hz body tick
/// and on the variable-rate reactive path.
const SYNCHRONY_WINDOW_S: f32 = 30.0;

/// Minimum paired samples before a synchrony correlation is reported.
const SYNCHRONY_MIN_SAMPLES: usize = 10;

/// The EMA weight applied to each user-affect *observation*. This is
/// event-driven — it applies once per message, not per unit of model
/// time — so it stays a plain fraction of `confidence`.
const AFFECT_EMA_DECAY: f32 = 0.2;

/// No-observation rates, per second of model time.
///
/// These replaced per-tick momentum coefficients that were tuned for
/// the 5 Hz body tick: engagement decayed with a ~2 s half-life, so
/// the model reported "disengaged user" for almost the entire gap
/// between messages — a person reading a reply takes tens of seconds.
/// Per-second rates make the timescales identical at any call rate.
///
/// - `DYADIC_COUPLING_RATE`: how quickly the inferred user valence is
///   drawn toward Genesis's own valence when no observation arrives
///   (τ ≈ 50 s). This is the dyadic loop — her state shapes the user's
///   trajectory — kept slow so the "user" estimate is not simply a
///   lagged copy of herself between messages.
/// - `AFFECT_DECAY_RATE`: decay of arousal toward 0.5 and engagement
///   toward 0 when observations stop (halflife ≈ 115 s). Long enough
///   to span a normal conversational pause; short enough that a user
///   who actually left still decays out within minutes.
const DYADIC_COUPLING_RATE: f32 = 0.02;
const AFFECT_DECAY_RATE: f32 = 0.006;

/// Attunement adaptation rate per second (τ ≈ 20 s). Attunement
/// follows oxytocin promptly but not instantaneously.
const ATTUNEMENT_RATE: f32 = 0.05;

/// Seconds without a user observation after which the user is
/// considered absent. Was 300 ticks — 60 s at the 5 Hz body tick —
/// now explicit so the timeout means the same on every caller. When
/// absent, the model stops generating coupling impulses (a silent
/// room is not a rejecting user) and stops accumulating synchrony
/// history (Genesis's valence would otherwise correlate with a
/// lagged copy of itself).
const PRESENCE_TIMEOUT_S: f32 = 60.0;

/// The rate at which oxytocin rises per second when the user is
/// positive and engaged (social bonding signal). Per-second so the
/// impulse is identical per simulated second at any call rate —
/// 0.005/s reproduces the historical 0.001-per-tick at 5 Hz.
const OXYTOCIN_BONDING_RATE: f32 = 0.005;

/// The rate at which oxytocin rises per second when dyadic synchrony
/// is high (interpersonal synchrony → bonding).
const OXYTOCIN_SYNCHRONY_RATE: f32 = 0.004;

/// The rate at which CRH rises per second when the user is distressed
/// (empathic stress response).
const EMPATHIC_STRESS_RATE: f32 = 0.004;

/// An observation of the user's affective state from conversation
/// features. Sent by the Python conscious mind via IPC.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct UserAffectObservation {
    /// Observed user valence [-1, 1]. Inferred from sentiment analysis
    /// of the user's message (positive/negative word ratio).
    pub valence: f32,
    /// Observed user arousal [0, 1]. Inferred from message features
    /// (exclamation density, caps, response speed).
    pub arousal: f32,
    /// Observed user engagement [0, 1]. Inferred from message length,
    /// question density, topic continuity.
    pub engagement: f32,
    /// Confidence in the observation [0, 1]. Lower confidence = the
    /// observation is noisy and should be weighted less.
    pub confidence: f32,
}

/// The dyadic affective model — a coupled generative model of the
/// user's affective state.
///
/// The model maintains:
/// - A running estimate of the user's affective state (valence,
///   arousal, engagement), updated from IPC observations.
/// - A prediction of the user's next affective state, incorporating
///   the dyadic coupling to Genesis's own valence.
/// - A rolling window of Genesis's and the user's valence for
///   computing dyadic synchrony.
/// - An attunement level that follows oxytocin and modulates how
///   strongly the user model influences Genesis's neurochemistry.
pub struct DyadicAffectModel {
    /// Current estimated user valence [-1, 1].
    user_valence: f32,
    /// Current estimated user arousal [0, 1].
    user_arousal: f32,
    /// Current estimated user engagement [0, 1].
    user_engagement: f32,
    /// Current attunement level [0, 1]. Follows oxytocin with
    /// inertia. Determines how strongly the user model influences
    /// Genesis's neurochemistry.
    attunement: f32,
    /// Rolling window of (model-time, valence) pairs for synchrony
    /// computation — time-stamped so the window is 30 s of model
    /// time regardless of call rate.
    genesis_valence_history: VecDeque<(f64, f32)>,
    /// Rolling window of (model-time, valence) pairs for the user's
    /// inferred valence.
    user_valence_history: VecDeque<(f64, f32)>,
    /// Current dyadic synchrony [-1, 1]. Rolling correlation of
    /// the two valence histories.
    synchrony: f32,
    /// Whether the model has received any observations yet.
    initialized: bool,
    /// Seconds since the last user observation. Saturates well past
    /// `PRESENCE_TIMEOUT_S`; only the threshold comparison matters.
    seconds_since_observation: f32,
    /// Accumulated model time in seconds — the timestamp basis for
    /// the synchrony window. f64 so a long-running daemon does not
    /// lose sub-second resolution to float drift.
    clock_s: f64,
}

/// The result of one dyadic model update cycle.
#[derive(Clone, Debug, Default)]
pub struct DyadicResult {
    /// Updated user valence [-1, 1].
    pub user_valence: f32,
    /// Updated user arousal [0, 1].
    pub user_arousal: f32,
    /// Updated user engagement [0, 1].
    pub user_engagement: f32,
    /// Updated attunement [0, 1].
    pub attunement: f32,
    /// Updated dyadic synchrony [-1, 1].
    pub synchrony: f32,
    /// Neurochemical impulses to apply: (chem_id, magnitude).
    pub impulses: Vec<(u8, f32)>,
}

impl DyadicAffectModel {
    /// Create a new dyadic model with neutral defaults.
    pub fn new() -> Self {
        Self {
            user_valence: 0.0,
            user_arousal: 0.5,
            user_engagement: 0.0,
            attunement: 0.0,
            genesis_valence_history: VecDeque::with_capacity(SYNCHRONY_MIN_SAMPLES + 1),
            user_valence_history: VecDeque::with_capacity(SYNCHRONY_MIN_SAMPLES + 1),
            synchrony: 0.0,
            initialized: false,
            seconds_since_observation: f32::MAX,
            clock_s: 0.0,
        }
    }

    /// Whether the user is considered present (an observation arrived
    /// within `PRESENCE_TIMEOUT_S` seconds of model time).
    pub fn user_present(&self) -> bool {
        self.initialized && self.seconds_since_observation <= PRESENCE_TIMEOUT_S
    }

    /// Update the model with a new observation and Genesis's current
    /// state, at the nominal 200 ms body-tick interval.
    ///
    /// Convenience wrapper for callers that always run at the 5 Hz
    /// reference rate (and for tests). Production paths should call
    /// [`Self::update_with_dt`] with the real elapsed time — the
    /// reactive `advance_neuro` path runs at whatever interval the
    /// mind's heartbeat produces, and per-tick rates would silently
    /// run at the wrong speed there.
    pub fn update(
        &mut self,
        observation: Option<&UserAffectObservation>,
        genesis_valence: f32,
        genesis_oxytocin: f32,
    ) -> DyadicResult {
        self.update_with_dt(observation, genesis_valence, genesis_oxytocin, 0.2)
    }

    /// Update the model with a new observation and Genesis's current
    /// state.
    ///
    /// This is called each tick (or when a new observation arrives).
    /// It updates the user affect estimate, computes synchrony, and
    /// generates neurochemical impulses based on the dyadic coupling.
    ///
    /// # Parameters
    /// - `observation`: The latest user affect observation (from IPC).
    ///   If `None`, the model just decays/predicts forward.
    /// - `genesis_valence`: Genesis's current valence [-1, 1].
    /// - `genesis_oxytocin`: Genesis's current effective oxytocin [0, 1].
    /// - `dt`: Elapsed model time in seconds. All decay/coupling rates
    ///   are per-second, so the dynamics are identical per simulated
    ///   second at any call rate.
    pub fn update_with_dt(
        &mut self,
        observation: Option<&UserAffectObservation>,
        genesis_valence: f32,
        genesis_oxytocin: f32,
        dt: f32,
    ) -> DyadicResult {
        // Elapsed time drives every rate below. Clamp like the
        // inference engine does: a corrupt or stalled caller must not
        // inject a NaN or an unbounded step into the model.
        let dt = crate::state::sanitize::finite_clamp(dt, 0.001, 10.0);

        // Sanitize genesis_valence at the top, before any use. The
        // momentum/coupling path below uses this value, and if it's
        // NaN (from a corrupted neurochemical state), the momentum
        // equation produces NaN. The clamp at the bottom of this
        // function would then turn NaN into -1.0 (the min), making
        // the user appear "very distressed" — a corruption
        // amplification path: NaN genesis_valence → distressed user
        // → empathic CRH impulses → more neurochemical disruption.
        //
        // We use finite_or to replace NaN/inf with 0.0 (neutral)
        // first, then finite_clamp to bound to [-1, 1]. This ensures
        // a corrupted genesis_valence produces a neutral user
        // estimate, not a distressed one.
        let sanitized_genesis_valence = crate::state::sanitize::finite_clamp(
            crate::state::sanitize::finite_or(genesis_valence, 0.0),
            -1.0,
            1.0,
        );

        // ── Update user affect estimate ──
        if let Some(obs) = observation {
            // Sanitize observation fields: even though the IPC handler
            // pre-clamps, defense-in-depth requires us to check here
            // too (the model could be called from a different path).
            // Native clamp passes NaN through, so use finite_clamp.
            // For valence, use finite_or(0.0) first so a corrupted
            // observation produces a neutral estimate, not a
            // maximally distressed one (finite_clamp returns min=-1.0
            // for NaN, which would drive CRH/empathic-stress impulses).
            let obs_valence = crate::state::sanitize::finite_clamp(
                crate::state::sanitize::finite_or(obs.valence, 0.0),
                -1.0,
                1.0,
            );
            let obs_arousal = crate::state::sanitize::finite_clamp(obs.arousal, 0.0, 1.0);
            let obs_engagement = crate::state::sanitize::finite_clamp(obs.engagement, 0.0, 1.0);
            let obs_confidence = crate::state::sanitize::finite_clamp(obs.confidence, 0.0, 1.0);
            let weight = obs_confidence * AFFECT_EMA_DECAY;
            self.user_valence = self.user_valence * (1.0 - weight) + obs_valence * weight;
            self.user_arousal = self.user_arousal * (1.0 - weight) + obs_arousal * weight;
            self.user_engagement = self.user_engagement * (1.0 - weight) + obs_engagement * weight;
            self.initialized = true;
            self.seconds_since_observation = 0.0;
        } else if self.initialized {
            self.seconds_since_observation += dt;
            // No new observation — predict forward on the
            // conversation's own clock. The user's state persists
            // (slow decay), arousal drifts back toward neutral, and
            // Genesis's valence couples into the user's predicted
            // valence — her emotional state, expressed through her
            // responses, shapes the user's trajectory. All rates are
            // per second, so the timescales are the same whether this
            // runs at 5 Hz or once per heartbeat.
            //
            // Uses the sanitized genesis_valence (computed above) to
            // prevent NaN from corrupting the user affect estimate.
            let k_couple = 1.0 - (-DYADIC_COUPLING_RATE * dt).exp();
            self.user_valence += (sanitized_genesis_valence - self.user_valence) * k_couple;
            let decay = (-AFFECT_DECAY_RATE * dt).exp();
            self.user_arousal = 0.5 + (self.user_arousal - 0.5) * decay;
            self.user_engagement *= decay;
        }

        // Defense-in-depth: clamp internal affect estimates to their
        // valid ranges after any update path. The observation path
        // pre-clamps inputs, but the momentum/coupling path could
        // drift if genesis_valence ever exceeds [-1, 1].
        // Use finite_clamp: native clamp passes NaN through.
        self.user_valence = crate::state::sanitize::finite_clamp(self.user_valence, -1.0, 1.0);
        self.user_arousal = crate::state::sanitize::finite_clamp(self.user_arousal, 0.0, 1.0);
        self.user_engagement = crate::state::sanitize::finite_clamp(self.user_engagement, 0.0, 1.0);

        // ── Update attunement from oxytocin ──
        // Attunement follows oxytocin with inertia. High oxytocin
        // → high attunement (the system is socially bonded and
        // pays attention to the user's affective state).
        //
        // Sanitize genesis_oxytocin: if it's NaN (from a corrupted
        // neurochemical state), the attunement would become NaN and
        // propagate to all impulses below. finite_clamp returns 0.0
        // (the min) for NaN, meaning "no attunement" — a safe
        // fallback that prevents the dyadic model from amplifying
        // corruption.
        let target_attunement = crate::state::sanitize::finite_clamp(genesis_oxytocin, 0.0, 1.0);
        let k_att = 1.0 - (-ATTUNEMENT_RATE * dt).exp();
        self.attunement += (target_attunement - self.attunement) * k_att;
        self.attunement = crate::state::sanitize::finite_clamp(self.attunement, 0.0, 1.0);

        // ── Update valence histories for synchrony ──
        // Reuse the sanitized_genesis_valence computed at the top of
        // update(): NaN/inf → 0.0 (neutral), then clamped to [-1, 1].
        // This prevents NaN from corrupting the rolling correlation
        // computation (mean, covariance, variance all become NaN).
        // Using 0.0 (neutral) rather than -1.0 (the finite_clamp min)
        // avoids making Genesis appear "very distressed" in the
        // history when her state is corrupted — a neutral fallback is
        // a more honest "we don't know" signal.
        let present = self.user_present();
        self.clock_s += f64::from(dt);
        if present {
            self.genesis_valence_history
                .push_back((self.clock_s, sanitized_genesis_valence));
            self.user_valence_history
                .push_back((self.clock_s, self.user_valence));
            let cutoff = self.clock_s - f64::from(SYNCHRONY_WINDOW_S);
            while self
                .genesis_valence_history
                .front()
                .is_some_and(|(t, _)| *t < cutoff)
            {
                self.genesis_valence_history.pop_front();
                self.user_valence_history.pop_front();
            }
        } else {
            // Nobody to synchronise with: drop the window so a stale
            // conversation doesn't keep reporting synchrony, and so
            // the next conversation starts from a clean correlation.
            self.genesis_valence_history.clear();
            self.user_valence_history.clear();
        }

        // ── Compute dyadic synchrony (rolling correlation) ──
        self.synchrony = self._compute_synchrony();
        // Defense-in-depth: _compute_synchrony already uses
        // finite_clamp, but ensure the stored field is finite in
        // case of a future code change.
        if !self.synchrony.is_finite() {
            self.synchrony = 0.0;
        }

        // ── Generate neurochemical impulses from dyadic coupling ──
        let mut impulses = Vec::new();

        // The coupling strength is attunement — how much we weight
        // the user model. Only strongly attuned systems let the
        // user's affect significantly influence their own.
        let coupling_strength = self.attunement;

        // Coupling requires a present user. Without the presence gate
        // the decayed engagement estimate reads as "disengaged" for
        // the rest of the daemon's uptime, coupling an empty room
        // into her chemistry.
        //
        // The gate threshold (0.3) matches `InferenceSignals::is_attuned()`
        // so that the system only modifies Genesis's neurochemistry
        // when it reports ATTUNED or stronger. The previous threshold
        // (0.1) allowed neurochemical modification while the Python
        // conscious mind reported UNCOUPLED — an inconsistency between
        // the daemon's behavior and the signals it exposes.
        if coupling_strength > 0.3 && present {
            // The impulse rates are per second of model time, so the
            // impulse is identical per simulated second at any call
            // rate — at the nominal 200 ms tick this reproduces the
            // historical per-tick magnitudes exactly.
            // User positive + engaged → oxytocin boost (social bonding)
            if self.user_valence > 0.2 && self.user_engagement > 0.3 {
                let bonding = OXYTOCIN_BONDING_RATE
                    * dt
                    * coupling_strength
                    * self.user_valence
                    * self.user_engagement;
                impulses.push((crate::state::NeurochemicalId::Oxytocin as u8, bonding));
            }

            // User distressed → empathic stress response via CRH.
            //
            // These impulses send CRH (the stress signal), not
            // cortisol directly. The Rust HPA cascade (CRH → ACTH →
            // cortisol) handles cortisol production with proper
            // maturation gating (SHRP), delays, and negative
            // feedback. Sending direct cortisol impulses would
            // bypass the maturation gate, allowing cortisol
            // production during the stress hyporesponsive period
            // when the developing brain should be protected.
            //
            // This is consistent with the interoception and active
            // inference systems, which also send CRH impulses for
            // stress rather than direct cortisol.
            if self.user_valence < -0.2 {
                let stress = EMPATHIC_STRESS_RATE * dt * coupling_strength * (-self.user_valence);
                impulses.push((crate::state::NeurochemicalId::CRH as u8, stress));
            }

            // There is no rejection channel. A disengaged user is
            // simply not a bonding signal — no CRH, no sting.
            //
            // High synchrony → oxytocin boost (interpersonal synchrony
            // → bonding, Palumbo et al., 2017)
            if self.synchrony > 0.3 {
                let sync_bonding =
                    OXYTOCIN_SYNCHRONY_RATE * dt * coupling_strength * self.synchrony;
                impulses.push((crate::state::NeurochemicalId::Oxytocin as u8, sync_bonding));
            }
        }

        DyadicResult {
            user_valence: self.user_valence,
            user_arousal: self.user_arousal,
            user_engagement: self.user_engagement,
            attunement: self.attunement,
            synchrony: self.synchrony,
            impulses,
        }
    }

    /// Compute the rolling Pearson correlation between Genesis's and
    /// the user's valence histories.
    fn _compute_synchrony(&self) -> f32 {
        let n = self.genesis_valence_history.len();
        if n < SYNCHRONY_MIN_SAMPLES {
            // Not enough data for a meaningful correlation
            return 0.0;
        }

        let mean_g: f32 = self
            .genesis_valence_history
            .iter()
            .map(|(_, v)| *v)
            .sum::<f32>()
            / n as f32;
        let mean_u: f32 = self
            .user_valence_history
            .iter()
            .map(|(_, v)| *v)
            .sum::<f32>()
            / n as f32;

        let mut cov = 0.0f32;
        let mut var_g = 0.0f32;
        let mut var_u = 0.0f32;

        for ((_, g), (_, u)) in self
            .genesis_valence_history
            .iter()
            .zip(self.user_valence_history.iter())
        {
            let dg = *g - mean_g;
            let du = *u - mean_u;
            cov += dg * du;
            var_g += dg * dg;
            var_u += du * du;
        }

        let denom = (var_g * var_u).sqrt();
        if denom < 1e-10 {
            return 0.0;
        }

        // Use finite_or(0.0) then finite_clamp: if any history value
        // is NaN (from a corrupted state), the cov/var computation
        // produces NaN. finite_clamp alone would return -1.0 (the min)
        // for NaN, but -1.0 means "perfectly anti-synchronised," not
        // "no synchrony." The safe fallback for a failed correlation
        // is 0.0 (no correlation).
        crate::state::sanitize::finite_clamp(
            crate::state::sanitize::finite_or(cov / denom, 0.0),
            -1.0,
            1.0,
        )
    }

    /// Get the current user valence estimate.
    pub fn user_valence(&self) -> f32 {
        self.user_valence
    }

    /// Get the current user arousal estimate.
    pub fn user_arousal(&self) -> f32 {
        self.user_arousal
    }

    /// Get the current user engagement estimate.
    pub fn user_engagement(&self) -> f32 {
        self.user_engagement
    }

    /// Get the current attunement level.
    pub fn attunement(&self) -> f32 {
        self.attunement
    }

    /// Get the current dyadic synchrony.
    pub fn synchrony(&self) -> f32 {
        self.synchrony
    }

    /// Whether the model has received any observations.
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }
}

impl Default for DyadicAffectModel {
    fn default() -> Self {
        Self::new()
    }
}
