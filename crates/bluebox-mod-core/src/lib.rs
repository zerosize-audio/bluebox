//! Pure `#![no_std]` scalar integer core for Bluebox's TZFM & modulation routing engine.
//!
//! Every function in this crate stays strictly within Anneal's Profile v1 pointer-free
//! scalar subset (no floats, no references, no slices, no heap allocations) so the exact
//! production functions compiled into `bluebox-board` are formally verified against Lean 4
//! specifications via `cargo anneal verify`.

#![no_std]

/// First TZFM destination number (`69 = FM 3→1` .. `74 = FM 1→2`).
pub const FIRST_DEST: u16 = 69;
/// Number of native FM/TZFM destinations (`69..=74`).
pub const DESTS: u16 = 6;
/// First non-sequencer mod-slot amount destination (`75 = MOD 1 AMT` .. `79 = MOD ALL AMT`).
pub const FIRST_MOD_AMT_DEST: u16 = 75;
/// First sequencer mod-slot amount destination (`76 = MOD 1 AMT` .. `80 = MOD ALL AMT`).
pub const FIRST_SEQ_MOD_AMT_DEST: u16 = 76;
/// Number of mod-slot amount destinations (`4` slots + `ALL`).
pub const MOD_AMT_DESTS: u16 = 5;
/// Symmetric full-scale bipolar modulation limit (`±32767`).
pub const MAX_MOD_DEPTH: i32 = 32_767;

/// Dispatch classification returned by [`classify_dispatch_dest`]:
/// - `0`: stock firmware destination (pass through untouched)
/// - `1..=6`: native FM/TZFM lane `0..=5` (destinations `69..=74`, non-sequencer only)
/// - `7..=10`: mod-slot `0..=3` amount modulation
/// - `11`: mod-all amount modulation (all 4 slots)
pub const DISPATCH_STOCK: u8 = 0;
/// Base code for FM lane `k` (`1 + k`).
pub const DISPATCH_FM_BASE: u8 = 1;
/// Base code for mod-slot `k` amount (`7 + k`).
pub const DISPATCH_MOD_SLOT_BASE: u8 = 7;
/// Code for `MOD ALL AMT`.
pub const DISPATCH_MOD_ALL: u8 = 11;

/// Bitmask of all digital-target TZFM lanes (lanes targeting Osc 3 or Osc 4:
/// `2, 3, 10, 11, 12, 13, 14, 15`), omitted when `math_osc == false`.
pub const DIGITAL_TARGET_LANE_MASK: u32 =
    (1 << 2) | (1 << 3) | (1 << 10) | (1 << 11) | (1 << 12) | (1 << 13) | (1 << 14) | (1 << 15);

/// Maps a mod-slot `(src, dst)` pair (`src ∈ 23..=26`, `dst ∈ 1..=5`) to a 16-bit bitmask
/// of TZFM lanes (`bit l` set ⇔ lane `l` is driven):
///
/// - `0..6`: native TZFM (`0: 3→1`, `1: 4→2`, `2: 4→3`, `3: 3→4`, `4: 2→1`, `5: 1→2`)
/// - `6..8`: cross-side digital→analog (`6: 4→1`, `7: 3→2`)
/// - `8..12`: audio-rate self-TZPM (`8: 1→1`, `9: 2→2`, `10: 3→3`, `11: 4→4`)
/// - `12..16`: audio-rate analog→digital (`12: 1→3`, `13: 1→4`, `14: 2→3`, `15: 2→4`)
///
/// When `math_osc == false`, lanes targeting Osc 3/4 (`2, 3, 10..16`) are cleared so
/// single-oscillator routings into stock DSP Osc 3/4 stay on the stock mod matrix.
#[must_use]
pub const fn osc_freq_redirect_mask(src: u16, dst: u16, math_osc: bool) -> u32 {
    let raw = match src {
        23 => match dst {
            1 => 1u32,
            2 => 128u32,
            3 => 1024u32,
            4 => 8u32,
            5 => 1161u32,
            _ => 0u32,
        },
        24 => match dst {
            1 => 64u32,
            2 => 2u32,
            3 => 4u32,
            4 => 2048u32,
            5 => 2118u32,
            _ => 0u32,
        },
        25 => match dst {
            1 => 256u32,
            2 => 32u32,
            3 => 4096u32,
            4 => 8192u32,
            5 => 12576u32,
            _ => 0u32,
        },
        26 => match dst {
            1 => 16u32,
            2 => 512u32,
            3 => 16384u32,
            4 => 32768u32,
            5 => 49680u32,
            _ => 0u32,
        },
        _ => 0u32,
    };
    if math_osc {
        raw
    } else {
        raw & !DIGITAL_TARGET_LANE_MASK
    }
}

/// Classifies a DSP modulation matrix dispatch destination `dest` given whether the call
/// originated from a sequencer routing (`is_seq`).
///
/// Sequencer routings use destinations `69..=75` for stock clock/MIDI functions and shift
/// mod-slot amount destinations up by 1 (`76..=80`), so `is_seq == true` never intercepts
/// `69..=75`.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub const fn classify_dispatch_dest(dest: u16, is_seq: bool) -> u8 {
    if is_seq {
        if dest < FIRST_SEQ_MOD_AMT_DEST {
            DISPATCH_STOCK
        } else if dest < FIRST_SEQ_MOD_AMT_DEST + 4 {
            DISPATCH_MOD_SLOT_BASE + (dest - FIRST_SEQ_MOD_AMT_DEST) as u8
        } else if dest == FIRST_SEQ_MOD_AMT_DEST + 4 {
            DISPATCH_MOD_ALL
        } else {
            DISPATCH_STOCK
        }
    } else if dest < FIRST_DEST {
        DISPATCH_STOCK
    } else if dest < FIRST_DEST + DESTS {
        DISPATCH_FM_BASE + (dest - FIRST_DEST) as u8
    } else if dest < FIRST_MOD_AMT_DEST + 4 {
        DISPATCH_MOD_SLOT_BASE + (dest - FIRST_MOD_AMT_DEST) as u8
    } else if dest == FIRST_MOD_AMT_DEST + 4 {
        DISPATCH_MOD_ALL
    } else {
        DISPATCH_STOCK
    }
}

/// Clamps any `i32` modulation accumulator symmetrically to `[-32767, 32767]` (never
/// `-32768`, preserving exact bipolar odd symmetry).
#[must_use]
pub const fn clamp_mod_depth(val: i32) -> i32 {
    if val > MAX_MOD_DEPTH {
        MAX_MOD_DEPTH
    } else if val < -MAX_MOD_DEPTH {
        -MAX_MOD_DEPTH
    } else {
        val
    }
}

/// Adds a 16-bit base modulation amount and a 32-bit modulation delta without overflow,
/// clamping the result symmetrically to `[-32767, 32767]`.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub const fn apply_mod_amount_delta(base: i16, delta: i32) -> i16 {
    let sum = (base as i64) + (delta as i64);
    if sum > MAX_MOD_DEPTH as i64 {
        MAX_MOD_DEPTH as i16
    } else if sum < -(MAX_MOD_DEPTH as i64) {
        -(MAX_MOD_DEPTH as i16)
    } else {
        sum as i16
    }
}

/// Combines a dynamic accumulator `acc` and static slot sum `stat` into a symmetric
/// bipolar 16-bit depth (`[-32767, 32767]`), free of signed overflow for all `(acc, stat)`
/// and strictly commutative (`combine_bipolar_acc(a, b) == combine_bipolar_acc(b, a)`).
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub const fn combine_bipolar_acc(acc: i32, stat: i32) -> i16 {
    let sum = (acc as i64) + (stat as i64);
    if sum > MAX_MOD_DEPTH as i64 {
        MAX_MOD_DEPTH as i16
    } else if sum < -(MAX_MOD_DEPTH as i64) {
        -(MAX_MOD_DEPTH as i16)
    } else {
        sum as i16
    }
}

/// Returns a 2-bit mask (`bit 0` = Osc 1, `bit 1` = Osc 2) of analog oscillator timers
/// that must remain running when a mod slot has source `src` and destination `dst`.
#[must_use]
pub const fn slot_keep_alive_mask(src: u16, dst: u16) -> u8 {
    if dst == 0 {
        0
    } else {
        match src {
            25 => 1,
            26 => 2,
            _ => 0,
        }
    }
}

/// Returns a 2-bit mask (`bit 0` = Osc 1, `bit 1` = Osc 2) of analog oscillator timers
/// that must remain running when any modulation destination parameter equals `dst`.
#[must_use]
pub const fn dest_keep_alive_mask(dst: u16) -> u8 {
    match dst {
        69 => 1,
        70 => 2,
        73 | 74 => 3,
        _ => 0,
    }
}

/// Clamps a signed LUT bin index into `0..max_bins` (returning `0` when `max_bins == 0`),
/// guaranteeing `idx + 1 <= max_bins` whenever `max_bins > 0` for safe cubic-Hermite
/// `[idx]` and `[idx + 1]` table loads.
#[must_use]
#[allow(clippy::cast_sign_loss, clippy::if_same_then_else)]
pub const fn lut_bin_index(pos: i32, max_bins: u32) -> u32 {
    if max_bins == 0 {
        0
    } else if pos <= 0 {
        0
    } else {
        let p = pos as u32;
        let last = max_bins - 1;
        if p >= last { last } else { p }
    }
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
mod tests {
    use super::*;

    #[test]
    fn redirect_mask_is_bijection_and_distributes_over_osc_all() {
        let mut seen = 0u32;
        for src in 23..=26u16 {
            let mut union_on = 0u32;
            let mut union_off = 0u32;
            for dst in 1..=4u16 {
                let m_on = osc_freq_redirect_mask(src, dst, true);
                let m_off = osc_freq_redirect_mask(src, dst, false);
                assert_eq!(m_on.count_ones(), 1);
                assert_eq!(m_on & !0xFFFF, 0);
                assert_eq!(seen & m_on, 0);
                seen |= m_on;
                assert_eq!(m_off & DIGITAL_TARGET_LANE_MASK, 0);
                union_on |= m_on;
                union_off |= m_off;
            }
            assert_eq!(osc_freq_redirect_mask(src, 5, true), union_on);
            assert_eq!(osc_freq_redirect_mask(src, 5, false), union_off);
        }
        assert_eq!(seen, 0xFFFF);
    }

    #[test]
    fn dispatch_classifies_seq_and_non_seq_disjointly() {
        for d in 0..=100u16 {
            let non_seq = classify_dispatch_dest(d, false);
            let seq = classify_dispatch_dest(d, true);
            assert!(non_seq <= DISPATCH_MOD_ALL);
            assert!(seq <= DISPATCH_MOD_ALL);
            if (69..=74).contains(&d) {
                assert_eq!(non_seq, DISPATCH_FM_BASE + (d - 69) as u8);
                assert_eq!(seq, DISPATCH_STOCK);
            }
            if d == 75 {
                assert_eq!(non_seq, DISPATCH_MOD_SLOT_BASE);
                assert_eq!(seq, DISPATCH_STOCK);
            }
            if d == 80 {
                assert_eq!(non_seq, DISPATCH_STOCK);
                assert_eq!(seq, DISPATCH_MOD_ALL);
            }
        }
    }

    #[test]
    fn bipolar_clamping_is_symmetric_and_overflow_free() {
        assert_eq!(clamp_mod_depth(i32::MAX), MAX_MOD_DEPTH);
        assert_eq!(clamp_mod_depth(i32::MIN), -MAX_MOD_DEPTH);
        assert_eq!(apply_mod_amount_delta(i16::MIN, 0), -MAX_MOD_DEPTH as i16);
        assert_eq!(
            combine_bipolar_acc(i32::MAX, i32::MAX),
            MAX_MOD_DEPTH as i16
        );
        assert_eq!(
            combine_bipolar_acc(i32::MIN, i32::MIN),
            -MAX_MOD_DEPTH as i16
        );
    }
}
