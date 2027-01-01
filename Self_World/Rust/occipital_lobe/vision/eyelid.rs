//! Eyelids and blinking: Poisson spontaneous + reflex blinks with a
//! smooth raised-cosine lid transmission curve. Port of eye/eyelid.py.

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// BlinkGenerator.
pub struct BlinkGenerator {
    pub rate: f64,
    pub t_close: f64,
    pub t_open: f64,
    pub min_ap: f64,
    rng: StdRng,
    next_spontaneous: f64,
    blink_start: Option<f64>,
    blink_end: f64,
    last_reflex: f64,
    pub t: f64,
}

impl BlinkGenerator {
    /// New.
    pub fn new(
        rate_hz: f64,
        blink_close_s: f64,
        blink_open_s: f64,
        min_aperture: f64,
        seed: u64,
    ) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let next = Self::draw_interval(&mut rng, rate_hz);
        Self {
            rate: rate_hz,
            t_close: blink_close_s,
            t_open: blink_open_s,
            min_ap: min_aperture,
            rng,
            next_spontaneous: next,
            blink_start: None,
            blink_end: f64::NEG_INFINITY,
            last_reflex: f64::NEG_INFINITY,
            t: 0.0,
        }
    }

    fn draw_interval(rng: &mut StdRng, rate: f64) -> f64 {
        // exponential inter-blink interval
        let u: f64 = rng.random::<f64>().max(1e-12);
        -u.ln() / rate
    }

    /// Force a blink now (reflex). Refractory-limited.
    pub fn reflex_trigger(&mut self, refractory_s: f64) {
        if self.t - self.last_reflex < refractory_s {
            return;
        }
        if self.blink_start.is_none() || self.t >= self.blink_end {
            self.last_reflex = self.t;
            self.start_blink();
        }
    }

    fn start_blink(&mut self) {
        self.blink_start = Some(self.t);
        self.blink_end = self.t + self.t_close + self.t_open;
        self.next_spontaneous = self.t + Self::draw_interval(&mut self.rng, self.rate);
    }

    /// Advance one step; return lid transmission in [min_ap, 1].
    pub fn transmission(&mut self, dt: f64) -> f64 {
        self.t += dt;
        if (self.blink_start.is_none() || self.t >= self.blink_end)
            && self.t >= self.next_spontaneous
        {
            self.start_blink();
        }
        let start = match self.blink_start {
            None => return 1.0,
            Some(s) => s,
        };
        if self.t >= self.blink_end {
            self.blink_start = None;
            return 1.0;
        }
        let tau = self.t - start;
        let smoothstep = |u: f64| {
            let u = u.clamp(0.0, 1.0);
            u * u * (3.0 - 2.0 * u)
        };
        let open_frac = if tau < self.t_close {
            1.0 - smoothstep(tau / self.t_close)
        } else {
            smoothstep((tau - self.t_close) / self.t_open)
        };
        self.min_ap + (1.0 - self.min_ap) * open_frac
    }

    /// Blinking.
    pub fn blinking(&self) -> bool {
        self.blink_start.is_some() && self.t < self.blink_end
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_lid_stays_open() {
        let mut lid = BlinkGenerator::new(1e-9, 0.1, 0.2, 0.1, 1);
        assert_eq!(lid.transmission(0.01), 1.0);
        assert!(!lid.blinking());
        assert!((lid.t - 0.01).abs() < 1e-12);
    }

    #[test]
    fn reflex_blink_closes_and_reopens() {
        let mut lid = BlinkGenerator::new(1e-9, 0.1, 0.2, 0.1, 2);
        lid.reflex_trigger(1.0);
        assert!(lid.blinking());

        let closed = lid.transmission(0.1);
        assert!((closed - 0.1).abs() < 1e-12, "closed={closed}");
        let mid = lid.transmission(0.1);
        assert!(mid > 0.1 && mid < 1.0, "mid={mid}");
        let open = lid.transmission(0.1);
        assert!((open - 1.0).abs() < 1e-12, "open={open}");
        assert!(!lid.blinking());
    }

    #[test]
    fn reflex_respects_refractory_period() {
        let mut lid = BlinkGenerator::new(1e-9, 0.1, 0.1, 0.1, 3);
        lid.reflex_trigger(1.0);
        assert!(lid.blinking());
        assert_eq!(lid.transmission(0.2), 1.0);

        lid.reflex_trigger(0.5);
        assert!(
            !lid.blinking(),
            "refractory period should block the trigger"
        );

        assert_eq!(lid.transmission(0.3), 1.0);
        lid.reflex_trigger(0.5);
        assert!(lid.blinking());
    }
}
