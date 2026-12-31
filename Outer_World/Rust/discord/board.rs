//! The status board — how readings pack into lines a phone can read.
//!
//! Mirror: `Outer_World.Python.discord.board` (`_board_pack`,
//! `_board_power`, `_board_rate`). The board is her state rendered
//! for the channel: wave powers, rates, and counts laid out so a
//! labeled row wraps at a fixed width without breaking a reading.

/// Board lines wrap at this width — a phone screen's worth.
pub const BOARD_WIDTH: usize = 36;
/// Label column width; continuations indent under the value column.
pub const BOARD_LABEL: usize = 9;

/// Pack one labeled row of readings into ≤`BOARD_WIDTH` lines.
///
/// `bits` are self-contained readings ("δ 0.09", "short 41") joined
/// by single spaces; the first line carries the label, continuations
/// indent under the value column. A single bit wider than the value
/// column still gets its own line — the row goes long rather than
/// break a reading in half.
pub fn board_pack(label: &str, bits: &[&str]) -> Vec<String> {
    let prefix = format!("{label:<BOARD_LABEL$}");
    let indent = " ".repeat(BOARD_LABEL);
    let mut lines = Vec::new();
    let mut cur = prefix.clone();
    for bit in bits {
        let at_col_start = cur == prefix || cur == indent;
        let cand = if at_col_start {
            format!("{cur}{bit}")
        } else {
            format!("{cur} {bit}")
        };
        if !at_col_start && cand.len() > BOARD_WIDTH {
            lines.push(std::mem::replace(&mut cur, format!("{indent}{bit}")));
        } else {
            cur = cand;
        }
    }
    lines.push(cur);
    lines
}

/// Wave power for the board — honest at the small end. A measured
/// 0.004 is not 0.00: when two decimals would round a real reading
/// to the lie "0.00" the board gives it a third. A band that is
/// genuinely ~zero still prints "0.00".
pub fn board_power(v: f64) -> String {
    if v > 0.0 && v < 0.005 {
        format!("{v:.3}")
    } else {
        format!("{v:.2}")
    }
}

/// A big per-second rate in the compact form people actually read —
/// `1,204,882` is noise on a phone; `1.2M` is a number.
pub fn board_rate(v: f64) -> String {
    if v >= 1_000_000.0 {
        format!("{:.1}M", v / 1e6)
    } else if v >= 1_000.0 {
        format!("{:.1}K", v / 1e3)
    } else {
        format!("{v:.0}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_keeps_readings_whole_under_width() {
        let bits: Vec<String> = (0..12).map(|i| format!("reading{i:02}")).collect();
        let refs: Vec<&str> = bits.iter().map(String::as_str).collect();
        let lines = board_pack("power", &refs);
        assert!(lines.len() >= 2);
        for l in &lines {
            assert!(l.len() <= BOARD_WIDTH, "line too long: {l:?}");
            assert!(!l.contains("reading0 1"), "reading was split: {l:?}");
        }
        assert!(lines[0].starts_with("power"));
        // Continuation lines indent under the value column.
        assert!(lines[1].starts_with(&" ".repeat(BOARD_LABEL)));
    }

    #[test]
    fn pack_oversize_bit_gets_own_line() {
        let long = "a".repeat(50);
        let lines = board_pack("x", &[&long]);
        assert!(lines.iter().any(|l| l.contains(&long)));
    }

    #[test]
    fn power_is_honest_at_the_small_end() {
        assert_eq!(board_power(0.004), "0.004");
        assert_eq!(board_power(0.0), "0.00");
        assert_eq!(board_power(0.1234), "0.12");
    }

    #[test]
    fn rate_compacts_big_numbers() {
        assert_eq!(board_rate(1_204_882.0), "1.2M");
        assert_eq!(board_rate(45_000.0), "45.0K");
        assert_eq!(board_rate(42.0), "42");
    }
}
