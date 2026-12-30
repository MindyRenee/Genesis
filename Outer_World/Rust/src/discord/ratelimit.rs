//! Rate physics — token buckets and the backoff that respects them.
//!
//! Discord meters every route. The honest way to live inside a
//! budget is not to count requests but to model the bucket itself:
//! capacity, refill rate, and the wait until a token exists. When
//! the server pushes back with 429s, the response is exponential
//! backoff with *full jitter* — the AWS architecture-blog prescription,
//! which prevents synchronized retry storms.

/// A token bucket refilled continuously at `refill_per_sec`, holding
/// at most `capacity` tokens. Time is supplied by the caller in
/// milliseconds — the bucket itself keeps no clock, so it is pure
/// and testable.
pub struct TokenBucket {
    capacity: f64,
    refill_per_sec: f64,
    tokens: f64,
    updated_ms: u64,
}

impl TokenBucket {
    /// New.
    pub fn new(capacity: f64, refill_per_sec: f64) -> Self {
        Self {
            capacity,
            refill_per_sec,
            tokens: capacity,
            updated_ms: 0,
        }
    }

    fn refill(&mut self, now_ms: u64) {
        let dt = now_ms.saturating_sub(self.updated_ms) as f64 / 1000.0;
        self.tokens = (self.tokens + dt * self.refill_per_sec).min(self.capacity);
        self.updated_ms = now_ms;
    }

    /// Attempt to spend `cost` tokens at `now_ms`. On success returns
    /// `Ok(())`; on failure returns `Err(wait_ms)` — how long until
    /// enough tokens exist.
    pub fn try_take(&mut self, now_ms: u64, cost: f64) -> Result<(), u64> {
        self.refill(now_ms);
        if self.tokens >= cost {
            self.tokens -= cost;
            return Ok(());
        }
        let deficit = cost - self.tokens;
        Err((deficit / self.refill_per_sec * 1000.0).ceil() as u64)
    }

    /// Tokens currently available (after refill to `now_ms`).
    pub fn available(&mut self, now_ms: u64) -> f64 {
        self.refill(now_ms);
        self.tokens
    }
}

/// Exponential backoff with full jitter. Each retry waits
/// `random(0, min(cap, base · factor^attempt))` — decorrelated
/// enough that a fleet of clients doesn't retry in lockstep.
///
/// `jitter` is a uniform sample in `[0, 1)` supplied by the caller
/// (the crate stays deterministic-free of RNG policy).
pub struct Backoff {
    base_ms: f64,
    cap_ms: f64,
    factor: f64,
    attempt: u32,
}

impl Backoff {
    /// New.
    pub fn new(base_ms: u64, cap_ms: u64, factor: f64) -> Self {
        Self {
            base_ms: base_ms as f64,
            cap_ms: cap_ms as f64,
            factor,
            attempt: 0,
        }
    }

    /// Delay for the next retry, in whole milliseconds. `jitter`
    /// should be uniform in `[0, 1)`; out-of-range values clamp.
    pub fn next_delay_ms(&mut self, jitter: f64) -> u64 {
        let ceiling = (self.base_ms * self.factor.powi(self.attempt as i32)).min(self.cap_ms);
        self.attempt += 1;
        (ceiling * jitter.clamp(0.0, 1.0 - f64::EPSILON)).round() as u64
    }

    /// Delay without jitter — the ceiling itself. For callers that
    /// need a deterministic schedule.
    pub fn ceiling_ms(&self) -> u64 {
        (self.base_ms * self.factor.powi(self.attempt as i32))
            .min(self.cap_ms)
            .round() as u64
    }

    /// Reset.
    pub fn reset(&mut self) {
        self.attempt = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_refills_over_time() {
        let mut b = TokenBucket::new(5.0, 2.0); // 5 max, 2/sec
        assert!(b.try_take(0, 5.0).is_ok());
        // Empty: a token costs 500ms of refill.
        match b.try_take(0, 1.0) {
            Err(wait) => assert_eq!(wait, 500),
            Ok(()) => panic!("should be empty"),
        }
        assert!(b.try_take(500, 1.0).is_ok());
    }

    #[test]
    fn bucket_caps_at_capacity() {
        let mut b = TokenBucket::new(3.0, 100.0);
        // Even after an hour it never exceeds capacity.
        assert_eq!(b.available(3_600_000), 3.0);
    }

    #[test]
    fn backoff_grows_then_caps() {
        let mut b = Backoff::new(100, 1000, 2.0);
        // jitter = 1.0 (clamped) → ceiling values: 100, 200, 400, 800, 1000…
        assert_eq!(b.next_delay_ms(1.0), 100);
        assert_eq!(b.next_delay_ms(1.0), 200);
        assert_eq!(b.next_delay_ms(1.0), 400);
        assert_eq!(b.next_delay_ms(1.0), 800);
        assert_eq!(b.next_delay_ms(1.0), 1000); // capped
    }

    #[test]
    fn backoff_jitter_decorrelates() {
        let mut b = Backoff::new(100, 10_000, 2.0);
        let d1 = b.next_delay_ms(0.1);
        let d2 = b.next_delay_ms(0.9);
        // Same attempt index would give same ceiling; jitter spreads.
        assert!(d1 < d2);
        b.reset();
        assert_eq!(b.next_delay_ms(0.5), 50);
    }
}
