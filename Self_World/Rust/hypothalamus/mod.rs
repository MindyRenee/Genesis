//! Hypothalamus — neuroendocrine axes, circadian timing, and homeostasis.
//!
//! Anatomy: the diencephalic homeostat — paraventricular nucleus (CRH /
//! HPA stress cascade), suprachiasmatic nucleus (circadian timing /
//! melatonin gating), ventrolateral preoptic area and lateral hypothalamic
//! orexin/TMN histamine populations (the sleep-wake flip-flop).
//!
//! Mirrors `Self_World/hypothalamus/`:
//!
//! - `hpa_development` — developmental maturation and epigenetic tuning
//!   of HPA glucocorticoid feedback (`daemon::hpa_development`).
//! - `sleep_network` — the Booth / Diniz Behn sleep-wake flip-flop and
//!   Serkh–Forger SCN circadian oscillator (`state::sleep_network`).
//! - `neurochemical` — endocrine/neuropeptide release, ACTH cascade, and
//!   allostatic cortisol dynamics (`state::neurochemical`).

pub mod cortisol;
pub mod crh;
pub mod histamine;
pub mod melatonin;
pub mod orexin;
pub mod oxytocin;
pub mod vasopressin;

pub mod hpa_development;
pub use crate::state::neurochemical;
pub use crate::state::sleep_network;
