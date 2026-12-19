//! Clean-room FNV-1a verified native fast-paths for hot lean-mode DSP audio kernels.
//!
//! Only installed when [`Core::jit_lean`] is enabled (`Precision::Fast`). `Precision::Reference`
//! never installs these hooks. Each kernel verifies the exact 64-bit FNV-1a integrity hash of
//! the DSP instruction words it accelerates before running; if any word differs (e.g. a
//! different firmware revision), the hook transparently falls back to `HookAction::Continue`.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::if_not_else,
    clippy::inline_always,
    clippy::manual_clamp,
    clippy::many_single_char_names,
    clippy::match_same_arms,
    clippy::similar_names,
    clippy::too_many_lines
)]

use bluebox_math::Det as _;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use adsp219x::core::{Core, HookAction};
use adsp219x::units::{Acc40, Mstat};

use crate::mathosc::MathOsc;

const AUDIO_0200_PC: u32 = 0x0200;
const AUDIO_0200_LEN: usize = 430;
const AUDIO_0200_HASH: u64 = 0xd439_6de0_412b_34e2;

const OSC34_1024_PC: u32 = 0x1024;
const OSC34_1024_LEN: usize = 245;
const OSC34_1024_HASH: u64 = 0x1273_9c7f_2fd5_6dfa;

const PITCH_1220_PC: u32 = 0x1220;
const PITCH_1220_LEN: usize = 48;
const PITCH_1220_HASH: u64 = 0xdc69_3f29_8f43_0a35;

const HPF_0886_PC: u32 = 0x0886;
const HPF_0886_LEN: usize = 121;
const HPF_0886_HASH: u64 = 0x04e9_1193_0f0e_65b7;

const BIQUAD_093F_PC: u32 = 0x093F;
const BIQUAD_093F_LEN: usize = 37;
const BIQUAD_093F_HASH: u64 = 0xc066_3730_5d04_9583;

const DELAY_056C_PC: u32 = 0x056C;
const DELAY_056C_LEN: usize = 108;
const DELAY_056C_HASH: u64 = 0xe79b_69f4_b0e1_115e;

const DELAY_TAP_05D8_PC: u32 = 0x05D8;
const DELAY_TAP_05D8_LEN: usize = 124;
const DELAY_TAP_05D8_HASH: u64 = 0xcb4a_4e75_110b_68ec;

const DIST_0687_PC: usize = 0x0687;
const DIST_0687_LEN: usize = 150;
const DIST_0687_HASH: u64 = 0xafa2_b3c5_5a64_578c;

const DIST_LPF_08FF_PC: usize = 0x08FF;
const DIST_LPF_08FF_LEN: usize = 64;
const DIST_LPF_08FF_HASH: u64 = 0x994f_55ae_3e27_0569;

const OSC3_WT_1061_PC: u32 = 0x1061;
const OSC3_WT_1061_LEN: usize = 60;
const OSC3_WT_1061_HASH: u64 = 0x4a7a_349a_93d0_b7a9;

const OSC4_WT_10DB_PC: u32 = 0x10DB;
const OSC4_WT_10DB_LEN: usize = 61;
const OSC4_WT_10DB_HASH: u64 = 0xc3da_9c17_6a84_113d;

const LFO_0C86_PC: u32 = 0x0C86;
const LFO_0C86_LEN: usize = 159;
const LFO_0C86_HASH: u64 = 0xbb50_77b5_5d67_0a84;

const ENV_071D_PC: u32 = 0x071D;
const ENV_071D_LEN: usize = 330;
const ENV_071D_HASH: u64 = 0xccf7_115a_569a_9111;

const CV_151F_PC: u32 = 0x151F;
const CV_151F_LEN: usize = 172;
const CV_151F_HASH: u64 = 0xe621_4d61_5b43_dd3b;

const CV_15CB_PC: u32 = 0x15CB;
const CV_15CB_LEN: usize = 31;
const CV_15CB_HASH: u64 = 0x18c3_1353_9ac9_6908;

const CV_161D_PC: u32 = 0x161D;
const CV_161D_LEN: usize = 77;
const CV_161D_HASH: u64 = 0xb6db_cfb4_30c6_c363;

const PHASE_0E0A_PC: usize = 0x0E0A;
const PHASE_0E0A_LEN: usize = 500;
const PHASE_0E0A_HASH: u64 = 0x7e8b_b11f_0858_a3bf;

const OSC12_1119_PC: usize = 0x1119;
const OSC12_1119_LEN: usize = 261;
const OSC12_1119_HASH: u64 = 0x46b8_6649_00f2_3146;

const OSCLVL_15EA_PC: usize = 0x15EA;
const OSCLVL_15EA_LEN: usize = 51;
const OSCLVL_15EA_HASH: u64 = 0xefb7_5a78_8361_346a;

const MOD_166A_PC: usize = 0x166A;
const MOD_166A_LEN: usize = 406;
const MOD_166A_HASH: u64 = 0xc13b_efbe_a2a9_5500;

const IDLE_0B03_PC: usize = 0x0B03;
const IDLE_0B03_LEN: usize = 18;
const IDLE_0B03_HASH: u64 = 0x16e1_9423_7828_6a20;

const IDLE_0B56_PC: usize = 0x0B56;
const IDLE_0B56_LEN: usize = 3;
const IDLE_0B56_HASH: u64 = 0x29a8_5fa2_15be_23a2;

#[inline]
fn fnv1a_u32(words: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &w in words {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

#[inline]
fn check_cached(state: &AtomicU8, core: &Core, checks: &[(usize, usize, u64)]) -> bool {
    match state.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    let mem = core.mem();
    let ok = checks
        .iter()
        .all(|&(pc, len, hash)| mem.get(pc..pc + len).is_some_and(|s| fnv1a_u32(s) == hash));
    state.store(if ok { 1 } else { 2 }, Ordering::Relaxed);
    ok
}

// ---- exact ADSP-2191 fractional fixed-point arithmetic helpers (M_MODE = 0) ----

#[inline]
const fn wrap40(v: i64) -> i64 {
    (v << 24) >> 24
}

#[inline]
const fn sat_mr(v: i64) -> i64 {
    let lo = v as i32 as i64;
    if lo != v {
        if v < 0 { -0x8000_0000 } else { 0x7FFF_FFFF }
    } else {
        v
    }
}

#[inline]
const fn mr0(acc: i64) -> u16 {
    (acc & 0xFFFF) as u16
}

#[inline]
const fn mr1(acc: i64) -> u16 {
    ((acc >> 16) & 0xFFFF) as u16
}

#[inline]
const fn mr2(acc: i64) -> u16 {
    ((acc >> 32) & 0xFFFF) as u16
}

#[inline(always)]
const fn mul_ss(x: u16, y: u16) -> i64 {
    ((x as i16 as i64) * (y as i16 as i64)) << 1
}

#[inline]
const fn mul_us(x: u16, y: u16) -> i64 {
    ((x as i64) * (y as i16 as i64)) << 1
}

#[inline]
const fn mul_su(x: u16, y: u16) -> i64 {
    ((x as i16 as i64) * (y as i64)) << 1
}

#[inline]
const fn mul_uu(x: u16, y: u16) -> i64 {
    ((x as i64) * (y as i64)) << 1
}

/// 16-bit saturating signed add (`ENA AR_SAT`: `AR = x + y`).
#[inline]
fn add_sat16(x: u16, y: u16) -> u16 {
    let s = i32::from(x as i16) + i32::from(y as i16);
    if s > 0x7FFF {
        0x7FFF
    } else if s < -0x8000 {
        0x8000
    } else {
        (s as i16) as u16
    }
}

/// 16-bit saturating signed subtract (`ENA AR_SAT`: `AR = x - y`).
#[inline]
fn sub_sat16(x: u16, y: u16) -> u16 {
    let s = i32::from(x as i16) - i32::from(y as i16);
    if s > 0x7FFF {
        0x7FFF
    } else if s < -0x8000 {
        0x8000
    } else {
        (s as i16) as u16
    }
}

/// 16-bit saturating signed add with carry (`AR = x + y + c`).
#[inline]
fn addc_sat16(x: u16, y: u16, c: u32) -> u16 {
    let sum = u32::from(x) + u32::from(y) + c;
    let s7 = (u32::from(x) & 0x7FFF) + (u32::from(y) & 0x7FFF) + c;
    let into15 = (s7 >> 15) & 1;
    let ac = (sum >> 16) & 1;
    let av = into15 ^ ac;
    if av != 0 {
        if ac != 0 { 0x8000 } else { 0x7FFF }
    } else {
        sum as u16
    }
}

#[inline]
const fn clamp_nonneg(v: u16) -> u16 {
    if (v as i16) < 0 { 0 } else { v }
}

/// Circular DAG post-modify (`I += M` modulo `[B, B + L)` when `L != 0`).
#[inline]
fn dag_mod(i: &mut u16, m: u16, l: u16, b: u16) -> u16 {
    let cur = *i;
    let ms = m as i16 as i32;
    let mut next = i32::from(cur) + ms;
    if l != 0 {
        let bi = i32::from(b);
        let li = i32::from(l);
        if ms >= 0 {
            if next >= bi + li {
                next -= li;
            }
        } else if next < bi {
            next += li;
        }
    }
    *i = (next & 0xFFFF) as u16;
    cur
}

#[inline]
fn shift40(val: i64, pos: i32) -> i64 {
    if pos >= 40 {
        0
    } else if pos >= 0 {
        wrap40(val << pos)
    } else {
        let r = (-pos).min(63);
        wrap40(val >> r)
    }
}

#[inline]
const fn or40(a: i64, b: i64) -> i64 {
    const MASK: i64 = (1i64 << 40) - 1;
    wrap40((a & MASK) | (b & MASK))
}

/// Executes the verified double-precision biquad cascade kernel (`0x093F..=0x0962`).
#[inline]
fn run_biquad_093f(c: &mut Core, cntr: usize) {
    let (mut i0, l0, b0, m1, m2, mut m3) = {
        let d = c.dag();
        (d.i[0], d.l[0], d.b[0], d.m[1], d.m[2], d.m[3])
    };
    let (mut i4, l4, b4, mut i7, l7, b7, m5, m7) = {
        let d = c.dag();
        (
            d.i[4], d.l[4], d.b[4], d.i[7], d.l[7], d.b[7], d.m[5], d.m[7],
        )
    };
    let (ax0, ax1) = {
        let r = c.regs();
        (r.ax0, r.ax1)
    };

    // Fast linear path (always taken by the firmware's stereo HPF / biquad cascades:
    // L0=L4=L7=0, M1=M5=1, M2=2, state in private DM >= 0x8000).
    if l0 == 0 && l4 == 0 && l7 == 0 && m1 == 1 && m2 == 2 && m5 == 1 && i0 >= 0x8000 {
        let mut sr0 = ax1;
        let mut mx1 = ax0;
        let mut my0 = c.read_dm16_any(i4);
        i4 = i4.wrapping_add(1);
        let mut si = c.read_dm16_any(i7);
        i7 = i7.wrapping_add(1);
        let mut se = si;
        let mut mx0 = c.regs().mx0;
        let mut mr = c.regs().mr.value();
        let mut sr = c.regs().sr.value();
        let mut ay0 = c.regs().ay0;
        {
            let (dm, mem) = c.dm16_and_mem_mut();
            for stage in 0..cntr {
                let s0 = dm[usize::from(i0)];
                let s1 = dm[usize::from(i0.wrapping_add(2))];
                let s2 = dm[usize::from(i0.wrapping_add(4))];
                let s3 = dm[usize::from(i0.wrapping_add(6))];
                i0 = i0.wrapping_add(6).wrapping_add(m3);
                let c1 = dm[usize::from(i4)];
                let c2 = dm[usize::from(i4.wrapping_add(1))];
                let c3 = dm[usize::from(i4.wrapping_add(2))];
                let c4 = dm[usize::from(i4.wrapping_add(3))];
                i4 = i4.wrapping_add(3).wrapping_add(m7);
                // 5 products of 16-bit operands (`|sum| < 5 * 2^31 < 2^34`) cannot overflow 40 bits.
                // `(sum << 1) >> 16 == sum >> 15` saves 5 shifts and `wrap40` per stage.
                let sum_us = i64::from(sr0) * i64::from(my0 as i16)
                    + i64::from(s0) * i64::from(c1 as i16)
                    + i64::from(s1) * i64::from(c2 as i16)
                    + i64::from(s2) * i64::from(c3 as i16)
                    + i64::from(s3) * i64::from(c4 as i16);
                mr = sum_us >> 15;

                let c5 = dm[usize::from(i4)];
                let c6 = dm[usize::from(i4.wrapping_add(1))];
                let c7 = dm[usize::from(i4.wrapping_add(2))];
                let c8 = dm[usize::from(i4.wrapping_add(3))];
                let c9 = dm[usize::from(i4.wrapping_add(4))];
                my0 = dm[usize::from(i4.wrapping_add(5))];
                i4 = i4.wrapping_add(6);

                let h0 = dm[usize::from(i0)];
                let h1 = dm[usize::from(i0.wrapping_add(2))];
                let h2 = dm[usize::from(i0.wrapping_add(4))];
                let h3 = dm[usize::from(i0.wrapping_add(6))];
                mx0 = h3;
                i0 = i0.wrapping_add(6).wrapping_add(m3);

                let sum_ss = i64::from(mx1 as i16) * i64::from(c5 as i16)
                    + i64::from(h0 as i16) * i64::from(c6 as i16)
                    + i64::from(h1 as i16) * i64::from(c7 as i16)
                    + i64::from(h2 as i16) * i64::from(c8 as i16)
                    + i64::from(h3 as i16) * i64::from(c9 as i16);
                mr += sum_ss << 1;

                let sh = i32::from(se as i8);
                ay0 = dm[usize::from(i7)];
                i7 = i7.wrapping_add(1);
                se = ay0;
                if (0..=15).contains(&sh) {
                    let shifted = wrap40(mr << sh);
                    if stage + 1 == cntr {
                        si = mr2(shifted);
                        let m1v = mr1(mr);
                        let m0v = mr0(mr);
                        sr = or40(
                            shift40(i64::from(m1v as i16), sh + 16),
                            shift40(i64::from(m0v), sh),
                        );
                    }
                    mr = sat_mr(shifted);
                } else {
                    let m2v = mr2(mr);
                    let m1v = mr1(mr);
                    let m0v = mr0(mr);
                    sr = shift40(i64::from(m2v as i16), sh + 16);
                    sr = or40(sr, shift40(i64::from(m1v), sh));
                    si = mr1(sr);
                    sr = shift40(i64::from(m1v as i16), sh + 16);
                    sr = or40(sr, shift40(i64::from(m0v), sh));
                    let new_m0 = mr0(sr);
                    let new_m1 = mr1(sr);
                    mr = wrap40(
                        (i64::from(si as i16) << 32)
                            | (i64::from(new_m1) << 16)
                            | i64::from(new_m0),
                    );
                    mr = sat_mr(mr);
                }
                mx1 = mr1(mr);
                sr0 = mr0(mr);
                let a0 = usize::from(i0);
                let a1 = usize::from(i0.wrapping_add(1));
                i0 = i0.wrapping_add(2);
                dm[a0] = sr0;
                mem[a0] = u32::from(sr0);
                dm[a1] = mx1;
                mem[a1] = u32::from(mx1);
            }
            i0 = i0.wrapping_add(2);
            let a_ax1 = usize::from(i0);
            let a_ax0 = usize::from(i0.wrapping_add(1));
            i0 = i0.wrapping_add(2);
            dm[a_ax1] = ax1;
            mem[a_ax1] = u32::from(ax1);
            dm[a_ax0] = ax0;
            mem[a_ax0] = u32::from(ax0);
        }
        m3 = 0;
        {
            let d = c.dag_mut();
            d.i[0] = i0;
            d.i[4] = i4;
            d.i[7] = i7;
            d.m[3] = m3;
        }
        {
            let r = c.regs_mut();
            r.mx0 = mx0;
            r.mx1 = mx1;
            r.my0 = my0;
            r.ay0 = ay0;
            r.mr = Acc40::new(mr);
            r.sr = Acc40::new(sr);
            r.si = si;
            r.se = se;
        }
        return;
    }

    let mut my0 = c.read_dm16_any(dag_mod(&mut i4, m5, l4, b4));
    let mut si = c.read_dm16_any(dag_mod(&mut i7, m5, l7, b7));
    let mut se = si;
    let mut sr0 = ax1;
    let mut mx1 = ax0;
    let mut mx0 = c.regs().mx0;
    let mut mr = c.regs().mr.value();
    let mut sr = c.regs().sr.value();
    let mut ay0 = c.regs().ay0;

    for _ in 0..cntr {
        // 0x0945..0x0949: low-word US products
        mr = mul_us(sr0, my0);
        mx0 = c.read_dm16_any(dag_mod(&mut i0, m2, l0, b0));
        my0 = c.read_dm16_any(dag_mod(&mut i4, m5, l4, b4));

        mr = wrap40(mr + mul_us(mx0, my0));
        mx0 = c.read_dm16_any(dag_mod(&mut i0, m2, l0, b0));
        my0 = c.read_dm16_any(dag_mod(&mut i4, m5, l4, b4));

        mr = wrap40(mr + mul_us(mx0, my0));
        mx0 = c.read_dm16_any(dag_mod(&mut i0, m2, l0, b0));
        my0 = c.read_dm16_any(dag_mod(&mut i4, m5, l4, b4));

        mr = wrap40(mr + mul_us(mx0, my0));
        mx0 = c.read_dm16_any(dag_mod(&mut i0, m3, l0, b0));
        my0 = c.read_dm16_any(dag_mod(&mut i4, m7, l4, b4));

        mr = wrap40(mr + mul_us(mx0, my0));
        my0 = c.read_dm16_any(dag_mod(&mut i4, m5, l4, b4));

        // 0x094A..0x094B: MR0 = MR1; MR1 = MR2
        mr >>= 16;

        // 0x094C..0x0950: high-word SS products
        mr = wrap40(mr + mul_ss(mx1, my0));
        mx0 = c.read_dm16_any(dag_mod(&mut i0, m2, l0, b0));
        my0 = c.read_dm16_any(dag_mod(&mut i4, m5, l4, b4));

        mr = wrap40(mr + mul_ss(mx0, my0));
        mx0 = c.read_dm16_any(dag_mod(&mut i0, m2, l0, b0));
        my0 = c.read_dm16_any(dag_mod(&mut i4, m5, l4, b4));

        mr = wrap40(mr + mul_ss(mx0, my0));
        mx0 = c.read_dm16_any(dag_mod(&mut i0, m2, l0, b0));
        my0 = c.read_dm16_any(dag_mod(&mut i4, m5, l4, b4));

        mr = wrap40(mr + mul_ss(mx0, my0));
        mx0 = c.read_dm16_any(dag_mod(&mut i0, m3, l0, b0));
        my0 = c.read_dm16_any(dag_mod(&mut i4, m5, l4, b4));

        mr = wrap40(mr + mul_ss(mx0, my0));

        // 0x0951..0x0958: shift 40-bit MR left/right by SE (signed 8-bit)
        let sh = i32::from(se as i8);
        let m2v = mr2(mr);
        let m1v = mr1(mr);
        let m0v = mr0(mr);

        sr = shift40(i64::from(m2v as i16), sh + 16);
        sr = or40(sr, shift40(i64::from(m1v), sh));
        my0 = c.read_dm16_any(dag_mod(&mut i4, m5, l4, b4));

        si = mr1(sr);
        sr = shift40(i64::from(m1v as i16), sh + 16);
        sr = or40(sr, shift40(i64::from(m0v), sh));
        ay0 = c.read_dm16_any(dag_mod(&mut i7, m5, l7, b7));
        se = ay0;

        let new_m0 = mr0(sr);
        let new_m1 = mr1(sr);
        mr = wrap40((i64::from(si as i16) << 32) | (i64::from(new_m1) << 16) | i64::from(new_m0));
        // 0x0959..0x095E: AR is 0, so MR + 0 * MY0 = MR; SAT MR; store MR0, MR1
        mr = sat_mr(mr);
        mx1 = mr1(mr);
        sr0 = mr0(mr);
        let a0 = dag_mod(&mut i0, m1, l0, b0);
        if a0 >= 0x8000 {
            c.write_dm16_fast(a0, sr0);
        } else {
            c.write_dm16_any(a0, sr0);
        }
        let a1 = dag_mod(&mut i0, m1, l0, b0);
        if a1 >= 0x8000 {
            c.write_dm16_fast(a1, mx1);
        } else {
            c.write_dm16_any(a1, mx1);
        }
    }

    // 0x095F..0x0962
    let _ = dag_mod(&mut i0, m2, l0, b0);
    let a_ax1 = dag_mod(&mut i0, m1, l0, b0);
    if a_ax1 >= 0x8000 {
        c.write_dm16_fast(a_ax1, ax1);
    } else {
        c.write_dm16_any(a_ax1, ax1);
    }
    m3 = 0xFFFF;
    let a_ax0 = dag_mod(&mut i0, m3, l0, b0);
    if a_ax0 >= 0x8000 {
        c.write_dm16_fast(a_ax0, ax0);
    } else {
        c.write_dm16_any(a_ax0, ax0);
    }

    {
        let d = c.dag_mut();
        d.i[0] = i0;
        d.i[4] = i4;
        d.i[7] = i7;
        d.m[3] = m3;
    }
    let r = c.regs_mut();
    r.ar = 0;
    r.ay0 = ay0;
    r.mx0 = mx0;
    r.mx1 = mx1;
    r.my0 = my0;
    r.si = si;
    r.se = se;
    r.mr = Acc40::new(mr);
    // SR0 was overwritten by `SR0 = MR0` at 0x095C.
    let sr_fin = (sr & !0xFFFF) | i64::from(sr0);
    r.sr = Acc40::new(sr_fin);
}

/// Executes the verified stereo high-pass filter (`0x0886..=0x08FE`).
fn run_hpf_0886(c: &mut Core) -> u64 {
    let ar0 = c.regs().ar;
    if ar0 == 0 {
        return 7;
    }
    let my1 = ar0;
    let mod_base = c.read_dm16_fast(0xF813);
    let mod_val = c.read_dm16_any(0x0017u16.wrapping_add(mod_base));
    // SR = ASHIFT AY0 BY -9 (HI): pos = -9 + 16 = +7
    let sr_mod = shift40(i64::from(mod_val as i16), 7);
    let mut sr0 = mr0(sr_mod);
    let sr1 = mr1(sr_mod);
    // AR = MY1 + SR1 + C (C=0 after AR = SR0 + 0)
    let mut idx = my1.wrapping_add(sr1);
    if (idx as i16) < 0 {
        idx = 0;
        sr0 = 0;
    } else if (idx as i16) > 0x54 {
        idx = 0x54;
        sr0 = 0;
    }
    let mx1 = sr0;
    let prod = (u32::from(idx) * 10) << 1; // MX0=10 * AR (UU, M_MODE=0)
    let off = (prod & 0xFFFF) >> 1; // LSHIFT SR0 BY -1 (LO)
    let mut i7 = 0x2369u16.wrapping_add(off as u16);
    let frac = mx1 >> 1; // SR0 = LSHIFT MX1 BY -1 (LO)

    // Linearly interpolate 6 biquad coefficients into DM(0xF763..=0xF76C)
    let interp = |c: &Core, i7: &mut u16, step_back: i16| -> u16 {
        let ax1 = c.read_dm16_any(*i7);
        *i7 = i7.wrapping_add(10);
        let ay1 = c.read_dm16_any(*i7);
        *i7 = i7.wrapping_add(step_back as u16);
        let diff = ay1.wrapping_sub(ax1);
        let p = mul_su(diff, frac);
        mr1(p).wrapping_add(ax1)
    };
    let c0 = interp(c, &mut i7, -9);
    c.write_dm16_fast(0xF763, c0);
    c.write_dm16_fast(0xF765, c0);
    let c1 = interp(c, &mut i7, -8);
    c.write_dm16_fast(0xF764, c1);
    let c2 = interp(c, &mut i7, -9);
    c.write_dm16_fast(0xF766, c2);
    let c3 = interp(c, &mut i7, -6);
    c.write_dm16_fast(0xF767, c3);
    let c4 = interp(c, &mut i7, -9);
    c.write_dm16_fast(0xF76B, c4);
    let ax1 = c.read_dm16_any(i7);
    let ay1 = c.read_dm16_any(i7.wrapping_add(10));
    let c5 = mr1(mul_su(ay1.wrapping_sub(ax1), frac)).wrapping_add(ax1);
    c.write_dm16_fast(0xF76C, c5);

    let mut i3 = c.dag().i[3];
    // Channel 0 (Left): state at 0xF74A.. (L0 = 0xC), pointer DM(0xF749)
    {
        let x0 = c.read_dm16_any(i3);
        let p = mul_ss(x0, 0x0800);
        {
            let r = c.regs_mut();
            r.ax0 = mr1(p);
            r.ax1 = mr0(p);
        }
        let p0 = c.read_dm16_fast(0xF749);
        {
            let d = c.dag_mut();
            d.i[0] = p0;
            d.l[0] = 0xC;
            d.b[0] = 0xF74A;
            d.i[4] = 0xF763;
            d.i[7] = 0x2367;
            d.m[0] = 5;
            d.m[2] = 2;
            d.m[3] = 0xFFFB;
            d.m[4] = 0xFFFF;
            d.m[6] = 2;
            d.m[7] = 0xFFFC;
        }
        run_biquad_093f(c, 2);
        let mr_v = c.regs().mr.value();
        let m1v = mr1(mr_v);
        let s1 = shift40(i64::from(m1v as i16), 4);
        let s2 = or40(s1, shift40(i64::from(m1v), -12));
        let mr_sat = sat_mr(wrap40(
            (i64::from(mr1(s2) as i16) << 32) | (i64::from(mr0(s2)) << 16) | i64::from(mr0(mr_v)),
        ));
        c.write_dm16_fast(0xF749, c.dag().i[0]);
        c.write_dm16_any(i3, mr1(mr_sat));
        i3 = i3.wrapping_add(1);
        c.write_dm16_any(i3, 0);
        i3 = i3.wrapping_add(3);
    }

    // Channel 1 (Right): state at 0xF757.. (L0 = 0xC), pointer DM(0xF756)
    {
        let x1 = c.read_dm16_any(i3);
        let p = mul_ss(x1, 0x0800);
        {
            let r = c.regs_mut();
            r.ax0 = mr1(p);
            r.ax1 = mr0(p);
        }
        let p1 = c.read_dm16_fast(0xF756);
        {
            let d = c.dag_mut();
            d.i[0] = p1;
            d.l[0] = 0xC;
            d.b[0] = 0xF757;
            d.i[4] = 0xF763;
            d.i[7] = 0x2367;
            d.m[3] = 0xFFFB;
        }
        run_biquad_093f(c, 2);
        let mr_v = c.regs().mr.value();
        let m1v = mr1(mr_v);
        let s1 = shift40(i64::from(m1v as i16), 4);
        let s2 = or40(s1, shift40(i64::from(m1v), -12));
        let mr_sat = sat_mr(wrap40(
            (i64::from(mr1(s2) as i16) << 32) | (i64::from(mr0(s2)) << 16) | i64::from(mr0(mr_v)),
        ));
        c.write_dm16_fast(0xF756, c.dag().i[0]);
        c.write_dm16_any(i3, mr1(mr_sat));
        i3 = i3.wrapping_add(1);
        c.write_dm16_any(i3, 0);
        c.regs_mut().mr = Acc40::new(mr_sat);
    }

    {
        let d = c.dag_mut();
        d.i[3] = i3;
        d.m[6] = 0;
        d.l[0] = 0;
    }
    c.set_cntr(0);
    240
}

/// Delay-line lengths matching the ADSP-2191 firmware buffers.
const HQ_FB_LEN: usize = 0x600;
const HQ_DELAY_LEN: usize = 0xBC00;

/// 23-tap equiripple half-band FIR for 2× oversampled HQ Output Distortion & Grunge
/// (48 ↔ 96 kHz, `fp = 18 kHz`, −54.2 dB stopband, unity DC gain).
const HQ_HB_CENTER: f64 = 0.500_976_338_380_289_1;
const HQ_HB_ODD: [f64; 6] = [
    0.314_582_106_765_616_2,
    -0.093_822_872_063_429_0,
    0.044_711_562_985_615_5,
    -0.022_091_177_626_126_5,
    0.009_936_000_548_697_6,
    -0.003_803_789_800_518_3,
];

/// Optional high-quality 48 kHz DSP FX state (`BoardParams::hq_dsp_fx = true`).
///
/// Replaces stock 16-bit integer-delay Tuned Feedback, linear-interpolated mono 3-tap
/// delay, hard-clipping Output Distortion, and aliased wraparound Grunge with floating-point
/// fractional/cubic/ADAA equivalents while keeping stock mode (`None`) 100% bit-exact.
#[derive(Debug, Clone)]
pub struct HqFxState {
    /// Stereo `f32` Tuned Feedback ring buffer (`0x600` = 1536 samples/channel).
    fb_buf: Box<[[f32; HQ_FB_LEN]; 2]>,
    fb_wr: usize,
    /// Stereo `f32` 3-tap delay ring buffer (`0xBC00` = 48128 samples/channel).
    delay_buf: [Box<[f32]>; 2],
    delay_wr: usize,
    delay_prev_fb: [f32; 2],
    /// 2× half-band + 1st-order ADAA `ln_cosh` Output Distortion histories (L/R).
    dist_in: [[f64; 12]; 2],
    dist_out: [[f64; 24]; 2],
    dist_prev_u: [f64; 2],
    /// 2× half-band + 1st-order ADAA wraparound Grunge histories (L/R).
    grunge_in: [[f64; 12]; 2],
    grunge_out: [[f64; 24]; 2],
    grunge_prev_u: [f64; 2],
}

impl Default for HqFxState {
    fn default() -> Self {
        Self::new()
    }
}

impl HqFxState {
    /// Creates a zero-initialized HQ DSP FX processor state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            fb_buf: vec![[0.0f32; HQ_FB_LEN]; 2]
                .into_boxed_slice()
                .try_into()
                .expect("2 channels"),
            fb_wr: 0,
            delay_buf: [
                vec![0.0f32; HQ_DELAY_LEN].into_boxed_slice(),
                vec![0.0f32; HQ_DELAY_LEN].into_boxed_slice(),
            ],
            delay_wr: 0,
            delay_prev_fb: [0.0; 2],
            dist_in: [[0.0; 12]; 2],
            dist_out: [[0.0; 24]; 2],
            dist_prev_u: [0.0; 2],
            grunge_in: [[0.0; 12]; 2],
            grunge_out: [[0.0; 24]; 2],
            grunge_prev_u: [0.0; 2],
        }
    }

    #[inline]
    fn fb_push(&mut self, l: f32, r: f32) {
        self.fb_buf[0][self.fb_wr] = l;
        self.fb_buf[1][self.fb_wr] = r;
        self.fb_wr += 1;
        if self.fb_wr == HQ_FB_LEN {
            self.fb_wr = 0;
        }
    }

    /// Reads stereo fractional Tuned Feedback at `delay` samples (`delay >= 2.0`) using
    /// passive 4-point cubic Lagrange interpolation (`|H(w)| <= 1`, `< 0.05 cent` error).
    #[inline]
    fn fb_read_frac(&self, delay: f64) -> [f32; 2] {
        let d = delay.clamp(2.0, (HQ_FB_LEN - 3) as f64);
        let n = d.floor() as usize;
        let f = (d - n as f64) as f32;
        let idx = |off: usize| -> usize {
            if self.fb_wr >= off {
                self.fb_wr - off
            } else {
                self.fb_wr + HQ_FB_LEN - off
            }
        };
        let i_m1 = idx(n - 1);
        let i0 = idx(n);
        let i1 = idx(n + 1);
        let i2 = idx(n + 2);
        [
            lagrange4_f32(
                self.fb_buf[0][i_m1],
                self.fb_buf[0][i0],
                self.fb_buf[0][i1],
                self.fb_buf[0][i2],
                f,
            ),
            lagrange4_f32(
                self.fb_buf[1][i_m1],
                self.fb_buf[1][i0],
                self.fb_buf[1][i1],
                self.fb_buf[1][i2],
                f,
            ),
        ]
    }

    /// Reads stereo delay tap at `int_delay + frac` samples using 4-point Catmull–Rom
    /// cubic interpolation (and continuous linear interpolation on `[0, 1)`).
    #[inline]
    fn delay_read_cubic(&self, int_delay: usize, frac: f32) -> [f32; 2] {
        if int_delay == 0 {
            let i0 = self.delay_wr;
            let i1 = if i0 == 0 { HQ_DELAY_LEN - 1 } else { i0 - 1 };
            let a = 1.0 - frac;
            return [
                a * self.delay_buf[0][i0] + frac * self.delay_buf[0][i1],
                a * self.delay_buf[1][i0] + frac * self.delay_buf[1][i1],
            ];
        }
        let d = int_delay.clamp(1, HQ_DELAY_LEN - 3);
        let idx = |off: usize| -> usize {
            if self.delay_wr >= off {
                self.delay_wr - off
            } else {
                self.delay_wr + HQ_DELAY_LEN - off
            }
        };
        let i_m1 = idx(d - 1);
        let i0 = idx(d);
        let i1 = idx(d + 1);
        let i2 = idx(d + 2);
        [
            catmull_rom_f32(
                self.delay_buf[0][i_m1],
                self.delay_buf[0][i0],
                self.delay_buf[0][i1],
                self.delay_buf[0][i2],
                frac,
            ),
            catmull_rom_f32(
                self.delay_buf[1][i_m1],
                self.delay_buf[1][i0],
                self.delay_buf[1][i1],
                self.delay_buf[1][i2],
                frac,
            ),
        ]
    }

    /// Processes one sample on channel `ch` through 2× half-band oversampled 1st-order
    /// ADAA `tanh(drive * x)` (`ln_cosh` antiderivative), suppressing 40–53 dB of 48 kHz
    /// foldback aliasing.
    #[inline]
    fn process_dist(&mut self, ch: usize, x: f64, drive: f64) -> f64 {
        let hi = &mut self.dist_in[ch];
        hi.copy_within(1..12, 0);
        hi[11] = x;
        let x_ev = hi[5];
        let mut x_od = 0.0;
        for (m, &c) in HQ_HB_ODD.iter().enumerate() {
            x_od = c.mul_add(hi[5 - m] + hi[6 + m], x_od);
        }
        x_od *= 2.0;
        let u_ev = drive * x_ev;
        let u_od = drive * x_od;
        let ya = adaa1_tanh(self.dist_prev_u[ch], u_ev);
        let yb = adaa1_tanh(u_ev, u_od);
        self.dist_prev_u[ch] = u_od;
        let ho = &mut self.dist_out[ch];
        ho.copy_within(2..24, 0);
        ho[22] = ya;
        ho[23] = yb;
        let mut y = HQ_HB_CENTER * ho[11];
        for (m, &c) in HQ_HB_ODD.iter().enumerate() {
            let off = 2 * m + 1;
            y = c.mul_add(ho[11 - off] + ho[11 + off], y);
        }
        y
    }

    /// Processes one sample on channel `ch` through 2× half-band oversampled 1st-order
    /// ADAA two's-complement wraparound (`F1(x) = 0.5 * wrap(x)^2`), keeping the iconic
    /// Evolver Grunge character while suppressing ~28 dB of foldback aliasing.
    #[inline]
    fn process_grunge(&mut self, ch: usize, x: f64) -> f64 {
        let hi = &mut self.grunge_in[ch];
        hi.copy_within(1..12, 0);
        hi[11] = x;
        let x_ev = hi[5];
        let mut x_od = 0.0;
        for (m, &c) in HQ_HB_ODD.iter().enumerate() {
            x_od = c.mul_add(hi[5 - m] + hi[6 + m], x_od);
        }
        x_od *= 2.0;
        let ya = adaa1_wrap(self.grunge_prev_u[ch], x_ev);
        let yb = adaa1_wrap(x_ev, x_od);
        self.grunge_prev_u[ch] = x_od;
        let ho = &mut self.grunge_out[ch];
        ho.copy_within(2..24, 0);
        ho[22] = ya;
        ho[23] = yb;
        let mut y = HQ_HB_CENTER * ho[11];
        for (m, &c) in HQ_HB_ODD.iter().enumerate() {
            let off = 2 * m + 1;
            y = c.mul_add(ho[11 - off] + ho[11 + off], y);
        }
        y
    }
}

#[inline]
fn lagrange4_f32(y_m1: f32, y0: f32, y1: f32, y2: f32, f: f32) -> f32 {
    let fm1 = f - 1.0;
    let fm2 = f - 2.0;
    let fp1 = f + 1.0;
    let c_m1 = -f * fm1 * fm2 * (1.0 / 6.0);
    let c0 = fp1 * fm1 * fm2 * 0.5;
    let c1 = -fp1 * f * fm2 * 0.5;
    let c2 = fp1 * f * fm1 * (1.0 / 6.0);
    c_m1 * y_m1 + c0 * y0 + c1 * y1 + c2 * y2
}

#[inline]
fn catmull_rom_f32(y_m1: f32, y0: f32, y1: f32, y2: f32, t: f32) -> f32 {
    let c0 = y0;
    let c1 = 0.5 * (y1 - y_m1);
    let c2 = y_m1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
    let c3 = 0.5 * (y2 - y_m1) + 1.5 * (y0 - y1);
    ((c3 * t + c2) * t + c1) * t + c0
}

#[inline]
fn ln_cosh(u: f64) -> f64 {
    let a = u.abs();
    a + (-2.0 * a).det_exp().det_ln_1p() - std::f64::consts::LN_2
}

#[inline]
fn adaa1_tanh(u0: f64, u1: f64) -> f64 {
    let d = u1 - u0;
    if d.abs() < 1e-4 {
        (0.5 * (u0 + u1)).det_tanh()
    } else {
        (ln_cosh(u1) - ln_cosh(u0)) / d
    }
}

#[inline]
fn wrap_unit(x: f64) -> f64 {
    x - 2.0 * ((x + 1.0) * 0.5).floor()
}

#[inline]
fn adaa1_wrap(x0: f64, x1: f64) -> f64 {
    let d = x1 - x0;
    if d.abs() < 1e-5 {
        wrap_unit(0.5 * (x0 + x1))
    } else {
        let u0 = wrap_unit(x0);
        let u1 = wrap_unit(x1);
        0.5 * (u1 * u1 - u0 * u0) / d
    }
}

#[inline]
fn f64_to_i16_sat(v: f64) -> u16 {
    (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16 as u16
}

/// Computes one delay tap's `(int_delay, frac_u16)` (`0x05D8..=0x063E`).
#[inline]
fn calc_delay_tap_pos_05d8(c: &Core, time_param: u16, mod_idx: u16, mod_base: u16) -> (u16, u16) {
    if (time_param as i16) < 0x97 {
        // Tempo-unsynced delay time (0..=150)
        let my1 = time_param;
        let ay0 = c.read_dm16_any(mod_idx.wrapping_add(mod_base));
        // SR = ASHIFT AY0 BY -9 (HI) -> pos = +7
        let sr_m = shift40(i64::from(ay0 as i16), 7);
        let neg_sr0 = 0u16.wrapping_sub(mr0(sr_m));
        let borrow = u16::from(mr0(sr_m) != 0);
        let mut idx = my1.wrapping_sub(mr1(sr_m)).wrapping_sub(borrow);
        let mut frac = neg_sr0;
        if (idx as i16) < 0 {
            idx = 0;
            frac = 0;
        } else if (idx as i16) > 0x96 {
            idx = 0x96;
            frac = 0;
        }
        let tab = 0x201Fu16.wrapping_add(idx);
        let ax0 = c.read_dm16_any(tab);
        let ay0_t = c.read_dm16_any(tab.wrapping_add(1));
        let diff = ay0_t.wrapping_sub(ax0);
        let p = mul_uu(diff, frac >> 1);
        (mr1(p).wrapping_add(ax0), mr0(p))
    } else {
        // Tempo-synced delay time (>= 151)
        let ax1 = time_param.wrapping_sub(0x97);
        let bpm = c.read_dm16_fast(0xF6F1);
        let pm_addr = bpm.wrapping_sub(0x1E).wrapping_add(0x20B7);
        let pm24 = c.read_pm24_fast(pm_addr);
        let si = ((pm24 >> 8) & 0xFFFF) as u16;
        let px = (pm24 & 0xFF) as u16;
        // SR = (SI << 8) | PX (40-bit unsigned in SR1:SR0)
        let sr_bpm = or40(shift40(i64::from(px), 0), shift40(i64::from(si), 8));
        let sr0_b = mr0(sr_bpm);
        let sr1_b = mr1(sr_bpm);
        let clk_div = c.read_dm16_fast(0xF6F2);
        let div_off = c.read_dm16_any(0x2224u16.wrapping_add(clk_div));
        let mult = c.read_dm16_any(0x2194u16.wrapping_add(div_off.wrapping_add(ax1)));
        let mut mr = mul_uu(mult, sr0_b);
        mr >>= 16;
        mr = wrap40(mr + mul_us(mult, sr1_b));
        let mut sr0 = mr0(mr);
        let mut sr1 = mr1(mr);
        while sr1 != 0 {
            sr0 = (sr0 >> 1) | ((sr1 & 1) << 15);
            sr1 >>= 1;
        }
        sr1 = sr0;
        sr0 = 0;
        while sr1 >= 0xBB80 {
            sr0 = (sr0 >> 1) | ((sr1 & 1) << 15);
            sr1 >>= 1;
        }
        // Shift SR1:SR0 right by 8
        let s_hi = (sr1 >> 8) & 0xFF;
        let s_lo = ((sr1 & 0xFF) << 8) | (sr0 >> 8);
        // Apply delay-time modulation (`0x0629..0x063E`)
        let ay0 = c.read_dm16_any(mod_idx.wrapping_add(mod_base));
        let m_sh = shift40(i64::from(ay0 as i16), 3);
        let m_lo = mr0(m_sh);
        let m_hi = mr1(m_sh);
        let (lo_diff, borrow) = s_lo.overflowing_sub(m_lo);
        let (hi_diff, b1) = s_hi.overflowing_sub(m_hi);
        let (hi_diff, b2) = hi_diff.overflowing_sub(u16::from(borrow));
        let no_borrow = !(b1 || b2);
        let (mut ar_h, mut sr0_l) = if !no_borrow {
            (0u16, 0u16)
        } else if (hi_diff as i16) > 0xBB {
            (0xBB, 0)
        } else {
            (hi_diff, lo_diff)
        };
        let s_out = or40(shift40(i64::from(sr0_l), 8), shift40(i64::from(ar_h), 24));
        ar_h = mr1(s_out);
        sr0_l = mr0(s_out);
        (ar_h, sr0_l)
    }
}

/// Executes one delay tap lookup & linear interpolation (`0x05D8..=0x0653`).
#[inline]
fn run_delay_tap_05d8(c: &Core, time_param: u16, mod_idx: u16, mod_base: u16) -> u16 {
    let (sr1_fin, sr0_fin) = calc_delay_tap_pos_05d8(c, time_param, mod_idx, mod_base);
    // Read circular delay buffer `[0x2E00, 0xEA00)` (length 0xBC00)
    let wr_ptr = c.read_dm16_fast(0xF782);
    let mut rd_ptr = if sr1_fin == 0 {
        wr_ptr
    } else {
        let rel = wr_ptr.wrapping_sub(0x2E00);
        let (mut d, borrow) = rel.overflowing_sub(sr1_fin);
        if borrow {
            d = d.wrapping_add(0xBC00);
        }
        d.wrapping_add(0x2E00)
    };
    let a0 = dag_mod(&mut rd_ptr, 0xFFFF, 0xBC00, 0x2E00);
    let ax1 = c.read_dm16_any(a0);
    let ay1 = c.read_dm16_any(rd_ptr);
    let diff = ax1.wrapping_sub(ay1);
    let p = mul_su(diff, sr0_fin >> 1);
    ax1.wrapping_sub(mr1(p))
}

/// Executes the verified 3-tap stereo delay engine (`0x056C..=0x05D7`), short-circuiting
/// silent taps (`lv_i == 0`) and silent delay (`lv1 == lv2 == lv3 == 0`) while keeping
/// the circular delay write buffer bit-exact.
fn run_delay_056c(c: &mut Core) -> u64 {
    let mod_base = c.read_dm16_fast(0xF813);

    // Feedback amount
    let fb_p = c.read_dm16_fast(0xF647);
    let fb_base = mr0(mul_uu(fb_p, 0x00A3));
    let fb_mod = c.read_dm16_any(0x0024u16.wrapping_add(mod_base));
    let fb = clamp_nonneg(add_sat16(fb_base, fb_mod));

    // Write mono sum + feedback into circular delay buffer `[0x2E00, 0xEA00)`
    let in_l = c.read_dm16_fast(0xF610);
    let in_r = c.read_dm16_fast(0xF614);
    let prev_fb = c.read_dm16_fast(0xF783);
    let mut mr = mul_ss(in_l, 0x4000);
    mr = wrap40(mr + mul_ss(in_r, 0x4000));
    if fb != 0 && prev_fb != 0 {
        mr = wrap40(mr + mul_ss(fb, prev_fb));
    }
    mr = sat_mr(mr);
    let mut i4 = c.read_dm16_fast(0xF782);
    let _ = dag_mod(&mut i4, 1, 0xBC00, 0x2E00);
    c.write_dm16_any(i4, mr1(mr));
    c.write_dm16_fast(0xF782, i4);

    // Tap levels (with mod) — evaluated before taps so zero-level taps are skipped bit-exactly.
    let lv1 = clamp_nonneg(add_sat16(
        mr0(mul_uu(c.read_dm16_fast(0xF646), 0x00A3)),
        c.read_dm16_any(0x0020u16.wrapping_add(mod_base)),
    ));
    let lv2 = clamp_nonneg(add_sat16(
        mr0(mul_uu(c.read_dm16_fast(0xF686), 0x00A3)),
        c.read_dm16_any(0x0021u16.wrapping_add(mod_base)),
    ));
    let lv3 = clamp_nonneg(add_sat16(
        mr0(mul_uu(c.read_dm16_fast(0xF688), 0x00A3)),
        c.read_dm16_any(0x0022u16.wrapping_add(mod_base)),
    ));

    if lv1 == 0 && lv2 == 0 && lv3 == 0 {
        c.write_dm16_fast(0xF783, 0);
        c.dag_mut().l[4] = 0;
        c.regs_mut().mr = Acc40::ZERO;
        c.regs_mut().ar = in_r;
        return 220;
    }

    // Sum active taps with per-tap saturation (zero-level taps contribute 0 bit-exactly).
    let mut sum = 0i64;
    if lv1 != 0 {
        let t1 = run_delay_tap_05d8(c, c.read_dm16_fast(0xF645), 0x1C, mod_base);
        c.write_dm16_fast(0xF784, t1);
        sum = sat_mr(mul_ss(t1, lv1));
    }
    if lv2 != 0 {
        let t2 = run_delay_tap_05d8(c, c.read_dm16_fast(0xF685), 0x1D, mod_base);
        c.write_dm16_fast(0xF785, t2);
        sum = sat_mr(wrap40(sum + mul_ss(t2, lv2)));
    }
    if lv3 != 0 {
        let t3 = run_delay_tap_05d8(c, c.read_dm16_fast(0xF687), 0x1E, mod_base);
        c.write_dm16_fast(0xF786, t3);
        sum = sat_mr(wrap40(sum + mul_ss(t3, lv3)));
    }
    let s_lo = mr0(sum);
    let s_hi = mr1(sum);
    c.write_dm16_fast(0xF783, s_hi);

    // Double-precision saturating add into L (`0xF610:0xF611`) and R (`0xF614:0xF615`)
    let (l_lo, l_c) = c.read_dm16_fast(0xF611).overflowing_add(s_lo);
    c.write_dm16_fast(0xF611, l_lo);
    let l_hi = addc_sat16(c.read_dm16_fast(0xF610), s_hi, u32::from(l_c));
    c.write_dm16_fast(0xF610, l_hi);

    let (r_lo, r_c) = c.read_dm16_fast(0xF615).overflowing_add(s_lo);
    c.write_dm16_fast(0xF615, r_lo);
    let r_hi = addc_sat16(c.read_dm16_fast(0xF614), s_hi, u32::from(r_c));
    c.write_dm16_fast(0xF614, r_hi);

    c.dag_mut().l[4] = 0;
    c.regs_mut().mr = Acc40::new(sum);
    c.regs_mut().ar = r_hi;
    220
}

/// Executes HQ 3-tap stereo `f32` delay with 4-point Catmull–Rom cubic interpolation and
/// gentle `tanh` soft-saturation in the feedback loop (`hq_dsp_fx = true`).
fn run_delay_hq(c: &mut Core, hq: &mut HqFxState) {
    let mod_base = c.read_dm16_fast(0xF813);
    let fb = clamp_nonneg(add_sat16(
        mr0(mul_uu(c.read_dm16_fast(0xF647), 0x00A3)),
        c.read_dm16_any(0x0024u16.wrapping_add(mod_base)),
    ));
    let in_l_i16 = c.read_dm16_fast(0xF610);
    let in_r_i16 = c.read_dm16_fast(0xF614);
    let in_l = f32::from(in_l_i16 as i16) * (1.0 / 32768.0);
    let in_r = f32::from(in_r_i16 as i16) * (1.0 / 32768.0);
    let fb_g = f32::from(fb) * (1.0 / 32768.0);

    let wr_next = if hq.delay_wr + 1 == HQ_DELAY_LEN {
        0
    } else {
        hq.delay_wr + 1
    };
    let w_l = (in_l + fb_g * hq.delay_prev_fb[0]).det_tanh();
    let w_r = (in_r + fb_g * hq.delay_prev_fb[1]).det_tanh();
    hq.delay_buf[0][wr_next] = w_l;
    hq.delay_buf[1][wr_next] = w_r;
    hq.delay_wr = wr_next;

    // Mirror mono sum into stock DM delay buffer so fallback frames stay warm.
    let mut i4 = c.read_dm16_fast(0xF782);
    let _ = dag_mod(&mut i4, 1, 0xBC00, 0x2E00);
    c.write_dm16_any(i4, f64_to_i16_sat(0.5 * f64::from(w_l + w_r)));
    c.write_dm16_fast(0xF782, i4);

    let lv1 = clamp_nonneg(add_sat16(
        mr0(mul_uu(c.read_dm16_fast(0xF646), 0x00A3)),
        c.read_dm16_any(0x0020u16.wrapping_add(mod_base)),
    ));
    let lv2 = clamp_nonneg(add_sat16(
        mr0(mul_uu(c.read_dm16_fast(0xF686), 0x00A3)),
        c.read_dm16_any(0x0021u16.wrapping_add(mod_base)),
    ));
    let lv3 = clamp_nonneg(add_sat16(
        mr0(mul_uu(c.read_dm16_fast(0xF688), 0x00A3)),
        c.read_dm16_any(0x0022u16.wrapping_add(mod_base)),
    ));

    if lv1 == 0 && lv2 == 0 && lv3 == 0 {
        hq.delay_prev_fb = [0.0; 2];
        c.write_dm16_fast(0xF783, 0);
        c.dag_mut().l[4] = 0;
        return;
    }

    let mut sum_l = 0.0f32;
    let mut sum_r = 0.0f32;
    for (lv, time_addr, mod_idx) in [
        (lv1, 0xF645u16, 0x1Cu16),
        (lv2, 0xF685u16, 0x1Du16),
        (lv3, 0xF687u16, 0x1Eu16),
    ] {
        if lv == 0 {
            continue;
        }
        let (int_del, frac_u16) =
            calc_delay_tap_pos_05d8(c, c.read_dm16_fast(time_addr), mod_idx, mod_base);
        let frac = f32::from(frac_u16) * (1.0 / 65536.0);
        let [tl, tr] = hq.delay_read_cubic(usize::from(int_del), frac);
        let g = f32::from(lv) * (1.0 / 32768.0);
        sum_l += tl * g;
        sum_r += tr * g;
    }
    sum_l = sum_l.clamp(-1.0, 1.0);
    sum_r = sum_r.clamp(-1.0, 1.0);
    hq.delay_prev_fb = [sum_l, sum_r];
    let mono_sum = f64_to_i16_sat(0.5 * f64::from(sum_l + sum_r));
    c.write_dm16_fast(0xF783, mono_sum);

    // Add stereo wet sum into L (`0xF610:0xF611`) and R (`0xF614:0xF615`) in Q1.31.
    for (hi_a, lo_a, wet) in [(0xF610u16, 0xF611u16, sum_l), (0xF614u16, 0xF615u16, sum_r)] {
        let cur =
            (i64::from(c.read_dm16_fast(hi_a) as i16) << 16) | i64::from(c.read_dm16_fast(lo_a));
        let add = (f64::from(wet) * 2_147_483_648.0).round() as i64;
        let tot = (cur + add).clamp(-0x8000_0000, 0x7FFF_FFFF);
        c.write_dm16_fast(hi_a, ((tot >> 16) & 0xFFFF) as u16);
        c.write_dm16_fast(lo_a, (tot & 0xFFFF) as u16);
    }
    c.dag_mut().l[4] = 0;
}

/// Computes Output Distortion gain (`0x06AD..=0x06C6`) and stores to `DM(0xF789)`.
#[inline]
fn run_dist_gain_06ad(c: &mut Core, dist: u16, mod_base: u16) -> u16 {
    let pm24 = c.read_pm24_fast(0x22FDu16.wrapping_add(dist));
    let ax0 = ((pm24 >> 4) & 0xFFFF) as u16;
    let mod44 = ((c.read_dm16_any(0x0044u16.wrapping_add(mod_base)) as i16) >> 3) as u16;
    let mut ar = add_sat16(ax0, mod44);
    if (ar as i16) < 0x10 {
        ar = 0x10;
    }
    c.write_dm16_fast(0xF789, ar);
    ar
}

/// Bit-exact stock Output Distortion hard-clipper (`0x06C7..=0x06D4`).
#[inline]
fn run_dist_shape_06c7(x: u16, gain: u16) -> u16 {
    let mr0_sat = sat_mr(mul_ss(x, gain));
    let m1 = mr1(mr0_sat);
    let m0 = mr0(mr0_sat);
    let mut sr = or40(
        shift40(i64::from(m1 as i16), 11),
        shift40(i64::from(m0), -5),
    );
    let sr1_cur = mr1(sr);
    let abs_sr1 = i32::from((sr1_cur as i16).wrapping_abs());
    if abs_sr1 >= 0x80 {
        sr = shift40(i64::from(sr1_cur as i16), 9);
    }
    let mr_fin = sat_mr(wrap40(
        (i64::from(mr1(sr) as i16) << 32) | (i64::from(mr0(sr)) << 16) | i64::from(m0),
    ));
    mr1(mr_fin)
}

/// Bit-exact stock Output Distortion noise gate (`0x06D5..=0x071C`).
#[inline]
fn run_dist_gate_06d5(c: &mut Core, m0_reg: u16) -> u16 {
    let raw = c.read_dm16_fast(0xF7EF);
    let abs_x = if raw == 0x8000 {
        0x7FFF
    } else {
        (raw as i16).wrapping_abs() as u16
    };
    c.write_dm16_fast(0xF7EF, abs_x);
    let old_pk = c.read_dm16_fast(0xF7F0);
    let pk = if (abs_x as i16) < (old_pk as i16) {
        old_pk
    } else {
        abs_x
    };
    c.write_dm16_fast(0xF7F0, pk);

    if (abs_x as i16) >= 0x7A {
        c.write_dm16_fast(0xF7EC, 1);
        c.write_dm16_fast(0xF7EE, m0_reg);
        if (pk as i16) > 0x199 {
            return 0x8000;
        }
        let g = 0xD000u16.wrapping_add(mr0(mul_uu(pk, 0x0037)));
        c.write_dm16_fast(0xF7F1, g);
        return g;
    }

    let st = c.read_dm16_fast(0xF7EC);
    if st == 0 {
        return 0;
    }
    if st == 1 {
        let g = if (pk as i16) > 0x199 {
            0x8000
        } else {
            let v = 0xD000u16.wrapping_add(mr0(mul_uu(pk, 0x0037)));
            c.write_dm16_fast(0xF7F1, v);
            v
        };
        let mut cnt = c.read_dm16_fast(0xF7EE).wrapping_add(1);
        if (abs_x as i16) > 0x21 {
            cnt = 0;
        }
        c.write_dm16_fast(0xF7EE, cnt);
        if cnt == 0x0800 {
            c.write_dm16_fast(0xF7ED, 0x2000);
            c.write_dm16_fast(0xF7EC, 2);
        }
        return g;
    }

    let rel = c.read_dm16_fast(0xF7ED).wrapping_sub(1);
    c.write_dm16_fast(0xF7ED, rel);
    let tmp = mr0(mul_uu(rel, 2));
    let g = mr1(mul_uu(tmp, c.read_dm16_fast(0xF7F1)));
    if rel == 0 {
        c.write_dm16_fast(0xF7EC, 0);
        c.write_dm16_fast(0xF7F0, 0);
    }
    g
}

/// Bit-exact 1-stage post-distortion biquad (`0x091F..=0x093E` with `CNTR = 1`).
#[inline]
fn run_dist_biquad_091f(c: &mut Core, x: u16, ptr_addr: u16, base: u16) -> u16 {
    let mut i0 = c.read_dm16_fast(ptr_addr);
    let mut i4 = 0x2365u16;
    let mut i7 = 0x2361u16;

    let mut mx0 = c.read_dm16_fast(dag_mod(&mut i0, 2, 8, base));
    let mut my0 = c.read_dm16_any(i4);
    i4 = i4.wrapping_add(1);
    let se = c.read_dm16_any(i7);
    i7 = i7.wrapping_add(1);
    let _ = i7;

    let mut mr = mul_us(mx0, my0);
    mx0 = c.read_dm16_fast(dag_mod(&mut i0, 0xFFFB, 8, base));
    my0 = c.read_dm16_any(i4);
    i4 = i4.wrapping_add(0xFFFC);

    mr = wrap40(mr + mul_us(mx0, my0));
    my0 = c.read_dm16_any(i4);
    i4 = i4.wrapping_add(1);

    mr >>= 16;

    mr = wrap40(mr + mul_ss(x, my0));
    mx0 = c.read_dm16_fast(dag_mod(&mut i0, 2, 8, base));
    my0 = c.read_dm16_any(i4);
    i4 = i4.wrapping_add(1);

    mr = wrap40(mr + mul_ss(mx0, my0));
    mx0 = c.read_dm16_fast(dag_mod(&mut i0, 2, 8, base));
    my0 = c.read_dm16_any(i4);
    i4 = i4.wrapping_add(1);

    mr = wrap40(mr + mul_ss(mx0, my0));
    mx0 = c.read_dm16_fast(dag_mod(&mut i0, 2, 8, base));
    my0 = c.read_dm16_any(i4);
    i4 = i4.wrapping_add(1);

    mr = wrap40(mr + mul_ss(mx0, my0));
    mx0 = c.read_dm16_fast(dag_mod(&mut i0, 0xFFFB, 8, base));
    my0 = c.read_dm16_any(i4);
    let _ = i4;

    mr = sat_mr(wrap40(mr + mul_ss(mx0, my0)));

    let sh = i32::from(se as i8);
    let m1v = mr1(mr);
    let m0v = mr0(mr);
    let sr_lo = shift40(i64::from(m1v as i16), sh);
    let si = mr1(sr_lo);
    let sr_hi = or40(
        shift40(i64::from(m1v as i16), sh + 16),
        shift40(i64::from(m0v), sh),
    );
    mr = sat_mr(wrap40(
        (i64::from(si as i16) << 32) | (i64::from(mr1(sr_hi)) << 16) | i64::from(mr0(sr_hi)),
    ));
    let out = mr1(mr);
    let a_lo = dag_mod(&mut i0, 1, 8, base);
    c.write_dm16_fast(a_lo, mr0(mr));
    let a_hi = dag_mod(&mut i0, 5, 8, base);
    c.write_dm16_fast(a_hi, out);
    let _ = dag_mod(&mut i0, 2, 8, base);
    let _ = dag_mod(&mut i0, 0xFFFD, 8, base);
    let a_x = dag_mod(&mut i0, 2, 8, base);
    c.write_dm16_fast(a_x, x);
    let _ = dag_mod(&mut i0, 1, 8, base);
    c.write_dm16_fast(ptr_addr, i0);
    out
}

/// Executes the stereo post-distortion LPF (`0x08FF..=0x091E`).
#[inline]
fn run_dist_lpf_08ff(c: &mut Core) {
    let x_l = c.read_dm16_fast(0xF610);
    let y_l = run_dist_biquad_091f(c, x_l, 0xF76D, 0xF76E);
    c.write_dm16_fast(0xF610, y_l);

    let x_r = c.read_dm16_fast(0xF614);
    let y_r = run_dist_biquad_091f(c, x_r, 0xF776, 0xF777);
    c.write_dm16_fast(0xF614, y_r);

    let d = c.dag_mut();
    d.m[0] = 5;
    d.m[2] = 2;
    d.m[3] = 0xFFFD;
    d.m[4] = 0xFFFF;
    d.m[6] = 0;
    d.m[7] = 0xFFFC;
    d.l[0] = 0;
}

/// Executes Output Distortion (`0x0687..=0x06AC`), in either bit-exact stock mode
/// (`hq == None`) or 2× half-band ADAA `tanh` HQ mode (`hq == Some`).
#[inline]
fn run_dist_0687(c: &mut Core, dist: u16, mod_base: u16, hq: Option<&mut HqFxState>) {
    if dist == 0 {
        return;
    }
    let m0_reg = c.dag().m[0];
    if dist == 1 {
        let x_l = c.read_dm16_fast(0xF610);
        c.write_dm16_fast(0xF7EF, x_l);
        let my0 = run_dist_gate_06d5(c, m0_reg);
        c.write_dm16_fast(0xF610, mr1(sat_mr(mul_su(x_l, my0))));
        let x_r = c.read_dm16_fast(0xF614);
        c.write_dm16_fast(0xF614, mr1(sat_mr(mul_su(x_r, my0))));
        return;
    }

    let gain = run_dist_gain_06ad(c, dist, mod_base);
    let x_l = c.read_dm16_fast(0xF610);
    let x_r = c.read_dm16_fast(0xF614);
    c.write_dm16_fast(0xF7EF, x_l);

    if let Some(hq) = hq {
        let drive = f64::from(gain) * (1.0 / 16.0);
        let my0 = run_dist_gate_06d5(c, m0_reg);
        let gate_g = f64::from(my0) * (1.0 / 32768.0);
        let y_l = hq.process_dist(0, f64::from(x_l as i16) * (1.0 / 32768.0), drive) * gate_g;
        let y_r = hq.process_dist(1, f64::from(x_r as i16) * (1.0 / 32768.0), drive) * gate_g;
        c.write_dm16_fast(0xF610, f64_to_i16_sat(y_l));
        c.write_dm16_fast(0xF614, f64_to_i16_sat(y_r));
    } else {
        let s_l = run_dist_shape_06c7(x_l, gain);
        let s_r = run_dist_shape_06c7(x_r, gain);
        let my0 = run_dist_gate_06d5(c, m0_reg);
        c.write_dm16_fast(0xF610, mr1(sat_mr(mul_su(s_l, my0))));
        c.write_dm16_fast(0xF614, mr1(sat_mr(mul_su(s_r, my0))));
    }
    c.write_dm16_fast(0xF611, 0);
    c.write_dm16_fast(0xF615, 0);
    run_dist_lpf_08ff(c);
}

/// Executes one stock wavetable oscillator (`0x1024..=0x109C` for Osc 3, `0x109D..=0x1118`
/// for Osc 4) bit-for-bit, returning `(out_sample, phase_lo)` (where Osc 4's `phase_lo`
/// is left in `AX0` for the stock Grunge routine).
#[inline]
#[allow(clippy::too_many_arguments)]
fn run_stock_dig_osc(
    c: &mut Core,
    mod_base: u16,
    fm_mod_off: u16,
    pitch_mod_off: u16,
    freq_addr: u16,
    note_addr: u16,
    fm_param_addr: u16,
    fm_src_addr: u16,
    fine_addr: u16,
    glide_addr: u16,
    slop_addr: u16,
    ph_lo_addr: u16,
    ph_hi_addr: u16,
    wt_base: u16,
    out_addr: u16,
    is_osc4: bool,
) -> (u16, u16) {
    let fm_mod = c.read_dm16_any(fm_mod_off.wrapping_add(mod_base));
    let pitch_mod = ((c.read_dm16_any(pitch_mod_off.wrapping_add(mod_base)) as i16) >> 1) as u16;
    c.write_dm16_fast(0xF7B7, pitch_mod);

    let freq = c.read_dm16_fast(freq_addr);
    let note = c.read_dm16_fast(note_addr);
    let mut ar = freq
        .wrapping_add(note)
        .wrapping_add(c.read_dm16_fast(0xF6F6));
    let mut ay1 = c.read_dm16_fast(0xF659);
    if note == 0 {
        ay1 = 0;
    }
    ar = ar.wrapping_add(ay1);
    let sub = if ay1 == 0 { 0x24 } else { 0x49 };
    ar = ar.wrapping_sub(sub);
    if (ar as i16) < 0 {
        ar = 0;
    }
    while (ar as i16) >= 0x79 {
        ar = ar.wrapping_sub(12);
    }
    let sr0_base = ar << 8;

    let fm_base = mr0(mul_uu(c.read_dm16_fast(fm_param_addr), 0x00A3));
    let fm_amt = clamp_nonneg(add_sat16(fm_base, fm_mod));
    let fm_src = c.read_dm16_fast(fm_src_addr);
    let fm_prod = mr1(mul_ss(fm_amt, fm_src));
    let sr0 = clamp_nonneg(fm_prod.wrapping_add(sr0_base));

    let slop = c.read_dm16_fast(slop_addr);
    c.write_dm16_fast(0xF7B8, slop);
    let fine = c.read_dm16_fast(fine_addr);
    let glide = c.read_dm16_fast(glide_addr);
    let pitch = calc_osc_pitch_1220(c, sr0, fine, glide, pitch_mod, slop);
    let mx0 = pitch & 0xFF;
    let note_idx = (pitch >> 8).min(0x7E);

    // 24-bit PM pitch table linear interpolation (`0x1061..0x107F` / `0x10DB..0x10F9`)
    let tab = 0x18C0u16.wrapping_add(note_idx);
    let pm0 = c.read_pm24_fast(tab);
    let pm1 = c.read_pm24_fast(tab.wrapping_add(1));
    let ax1 = ((pm0 >> 16) & 0xFF) as u16;
    let ax0 = (pm0 & 0xFFFF) as u16;
    let ay1_p = ((pm1 >> 16) & 0xFF) as u16;
    let ay0_p = (pm1 & 0xFFFF) as u16;
    let (my0, b0) = ay0_p.overflowing_sub(ax0);
    let my1 = ay1_p.wrapping_sub(ax1).wrapping_sub(u16::from(b0));
    let p_hi = mr0(mul_uu(mx0, my1));
    let mr = wrap40((i64::from(p_hi) << 16) + mul_uu(mx0, my0));
    let m1 = mr1(mr);
    let m0 = mr0(mr);
    let sr1 = m1 >> 9;
    let sr0_inc = ((m1 & 0x1FF) << 7) | (m0 >> 9);
    let (inc_lo, c1) = ax0.overflowing_add(sr0_inc);
    let inc_hi = ax1.wrapping_add(sr1).wrapping_add(u16::from(c1));

    let (ph_lo, c2) = c.read_dm16_fast(ph_lo_addr).overflowing_add(inc_lo);
    let mut ph_hi = c
        .read_dm16_fast(ph_hi_addr)
        .wrapping_add(inc_hi)
        .wrapping_add(u16::from(c2));
    if is_osc4 {
        if (ph_hi as i16) >= 0x80 {
            ph_hi = ph_hi.wrapping_sub(0x80);
        }
    } else {
        ph_hi &= 0x7F;
    }
    c.write_dm16_fast(ph_lo_addr, ph_lo);
    c.write_dm16_fast(ph_hi_addr, ph_hi);

    // 128-word wavetable linear interpolation
    let mut i7 = wt_base.wrapping_add(ph_hi);
    let a0 = dag_mod(&mut i7, 1, 0x80, wt_base);
    let s0 = ((c.read_dm16_fast(a0) as i16) >> 2) as u16;
    let s1 = ((c.read_dm16_fast(i7) as i16) >> 2) as u16;
    let diff = s1.wrapping_sub(s0);
    let interp = mr1(mul_su(diff, ph_lo >> 1));
    let out = add_sat16(interp, s0).wrapping_shl(2);
    c.write_dm16_fast(out_addr, out);
    (out, ph_lo)
}

/// Executes the verified shared pitch calculation (`0x1220..=0x124F`) returning final pitch `AR`.
#[inline]
fn calc_osc_pitch_1220(
    c: &Core,
    sr0_in: u16,
    fine_param: u16,
    glide_param: u16,
    pitch_mod: u16,
    slop_byte: u16,
) -> u16 {
    let fine_t = c.read_dm16_any(0x1A72u16.wrapping_add(fine_param));
    let ax1 = add_sat16(sr0_in, fine_t);
    let global_fine = c.read_dm16_any(0x1A72u16.wrapping_add(c.read_dm16_fast(0xF6E7)));
    let mut ar = clamp_nonneg(sub_sat16(add_sat16(ax1, global_fine), 0x0100));
    let bend_val = c.read_dm16_fast(0xF7A6);
    let bend_rng = c.read_dm16_fast(0xF668);
    let mr_b = mul_uu(bend_val, bend_rng);
    let bend_sr0 = ((mr_b >> 6) & 0xFFFF) as u16;
    ar = add_sat16(ar, bend_sr0);
    ar = clamp_nonneg(sub_sat16(ar, bend_rng << 8));
    ar = add_sat16(ar, glide_param);
    ar = clamp_nonneg(add_sat16(ar, pitch_mod));
    let slop_sext = i16::from(slop_byte as i8) as u16;
    clamp_nonneg(add_sat16(ar, slop_sext))
}

/// Computes Osc 3 or Osc 4 `(fm, pitch)` for `MathOsc` (`0x1024..0x1060` / `0x109D..0x10DA`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn calc_dig_osc_ctl(
    c: &mut Core,
    mod_base: u16,
    fm_mod_off: u16,
    pitch_mod_off: u16,
    freq_addr: u16,
    note_addr: u16,
    fm_param_addr: u16,
    fine_addr: u16,
    glide_addr: u16,
    slop_addr: u16,
) -> (f64, f64) {
    let fm_mod = c.read_dm16_any(fm_mod_off.wrapping_add(mod_base));
    let pitch_mod = ((c.read_dm16_any(pitch_mod_off.wrapping_add(mod_base)) as i16) >> 1) as u16;
    c.write_dm16_fast(0xF7B7, pitch_mod);

    let freq = c.read_dm16_fast(freq_addr);
    let note = c.read_dm16_fast(note_addr);
    let mut ar = freq
        .wrapping_add(note)
        .wrapping_add(c.read_dm16_fast(0xF6F6));
    let mut ay1 = c.read_dm16_fast(0xF659);
    if note == 0 {
        ay1 = 0;
    }
    ar = ar.wrapping_add(ay1);
    let sub = if ay1 == 0 { 0x24 } else { 0x49 };
    ar = ar.wrapping_sub(sub);
    if (ar as i16) < 0 {
        ar = 0;
    }
    while (ar as i16) >= 0x79 {
        ar = ar.wrapping_sub(12);
    }
    let sr0 = clamp_nonneg(ar << 8);

    let fm_base = mr0(mul_uu(c.read_dm16_fast(fm_param_addr), 0x00A3));
    let fm_raw = clamp_nonneg(add_sat16(fm_base, fm_mod));
    let fm = f64::from(fm_raw as i16).max(0.0);

    let slop = c.read_dm16_fast(slop_addr);
    c.write_dm16_fast(0xF7B8, slop);
    let fine = c.read_dm16_fast(fine_addr);
    let glide = c.read_dm16_fast(glide_addr);
    let pitch = calc_osc_pitch_1220(c, sr0, fine, glide, pitch_mod, slop);
    (fm, f64::from(pitch))
}

/// Executes the unified 48 kHz DSP audio frame (`0x0200..=0x03AD`) in either `MathOsc`
/// (`math == Some`) or stock wavetable (`math == None`) mode, supporting Output Distortion,
/// Grunge, and optional HQ 48 kHz DSP FX (`hq_fx == Some`).
///
/// Returns `Some(cycles)` on success, or `None` only if external audio input is active or
/// firmware verification failed.
fn run_audio_0200_with(
    c: &mut Core,
    math: Option<&mut MathOsc>,
    tz_tap: Option<&crate::tzfm::TzTap>,
    mut hq_fx: Option<&mut HqFxState>,
) -> Option<u64> {
    // Fast pre-check BEFORE mutating any DSP memory or registers: only Ext In falls back.
    let ext_lv = c.read_dm16_fast(0xF65F);
    let ext_mode = c.read_dm16_fast(0xF658) as i16;
    if ext_lv != 0 || ext_mode == 12 || (6..=9).contains(&ext_mode) {
        return None;
    }

    let mod_base = c.read_dm16_fast(0xF813);

    // 1. Stereo output pan (`0x0200..0x0220`)
    let pan_ptr = 0x2002u16.wrapping_add(c.read_dm16_fast(0xF640).wrapping_shl(1));
    let pan_mod = c.read_dm16_any(0x0019u16.wrapping_add(mod_base));
    let my0 = clamp_nonneg(add_sat16(c.read_dm16_any(pan_ptr), pan_mod));
    let my1 = clamp_nonneg(sub_sat16(c.read_dm16_any(pan_ptr.wrapping_add(1)), pan_mod));
    let adc_l = c.read_dm16_fast(0xF618);
    let adc_r = c.read_dm16_fast(0xF61C);
    let pan_l = wrap40(mul_ss(adc_l, my0) + mul_ss(adc_r, my1));
    let pan_r = wrap40(mul_ss(adc_r, my0) + mul_ss(adc_l, my1));
    c.write_dm16_fast(0xF610, mr1(pan_l));
    c.write_dm16_fast(0xF611, 0);
    c.write_dm16_fast(0xF614, mr1(pan_r));
    c.write_dm16_fast(0xF615, 0);

    // 2. Conditional stereo HPF (`0x0221..0x0226` -> `0x0886`)
    let hpf_param = c.read_dm16_fast(0xF676);
    if (hpf_param as i16) < 0x64 {
        c.regs_mut().ar = hpf_param;
        c.dag_mut().i[3] = 0xF610;
        let _ = run_hpf_0886(c);
    }

    // Precompute Tuned Feedback level (DM(0xF643) + mod 0x1B, unchanged through step 10)
    // so we can skip feedback delay math & reads when fb_lv == 0.
    let fb_lv = clamp_nonneg(add_sat16(
        mr0(mul_uu(c.read_dm16_fast(0xF643), 0x00A3)),
        c.read_dm16_any(0x001Bu16.wrapping_add(mod_base)),
    ));

    // 3. Feedback ring buffer write + delay tap pointer calculation (`0x0227..0x0263`)
    let mut fb_wr_l = c.read_dm16_fast(0xF7C9);
    let fb_in_l = c.read_dm16_fast(0xF610);
    let a_fbl = dag_mod(&mut fb_wr_l, 1, 0x600, 0xEA00);
    c.write_dm16_any(a_fbl, fb_in_l);
    c.write_dm16_fast(0xF7C9, fb_wr_l);

    let mut fb_wr_r = c.read_dm16_fast(0xF7CB);
    let fb_in_r = c.read_dm16_fast(0xF614);
    let a_fbr = dag_mod(&mut fb_wr_r, 1, 0x600, 0xF000);
    c.write_dm16_any(a_fbr, fb_in_r);
    c.write_dm16_fast(0xF7CB, fb_wr_r);

    if let Some(hq) = hq_fx.as_deref_mut() {
        hq.fb_push(
            f32::from(fb_in_l as i16) * (1.0 / 32768.0),
            f32::from(fb_in_r as i16) * (1.0 / 32768.0),
        );
    }

    let mut fb_rd_l = fb_wr_l;
    let mut fb_rd_r = fb_wr_r;
    let mut fb_hq_sample = [0.0f32; 2];
    if fb_lv != 0 {
        let fb_freq_mod = ((c.read_dm16_any(0x001Au16.wrapping_add(mod_base)) as i16) >> 1) as u16;
        let fb_freq_base = c.read_dm16_fast(0xF642) << 8;
        let mut fb_p = i32::from(fb_freq_mod as i16) + i32::from(fb_freq_base as i16);
        if fb_p < 0 {
            fb_p = 0;
        }
        while fb_p > 0x3000 {
            fb_p -= 0x0C00;
        }
        let fb_ax1 = fb_p as u16;
        if let Some(hq) = hq_fx.as_deref() {
            // Exact exponential delay curve matching PM(0x19C0..=0x19F0) / 256.0
            // (1467.747 * 2^(-semi/12) - 79.2 samples) with < 0.05 cent fractional accuracy.
            let semi = f64::from(fb_ax1) * (1.0 / 256.0);
            let delay = 1467.747_f64.mul_add((-semi / 12.0).det_exp2(), -79.2);
            fb_hq_sample = hq.fb_read_frac(delay);
        } else {
            let fb_tab = 0x19C0u16.wrapping_add(fb_ax1 >> 8);
            let fb_t0 = c.read_dm16_any(fb_tab);
            let fb_t1 = c.read_dm16_any(fb_tab.wrapping_add(1));
            let fb_frac = fb_ax1 & 0xFF;
            let fb_interp = mr0(mul_uu(fb_frac, fb_t0.wrapping_sub(fb_t1))) >> 9;
            let fb_del = fb_t0.wrapping_sub(fb_interp);

            fb_rd_l = fb_wr_l.wrapping_sub(fb_del);
            if i32::from(fb_rd_l as i16) - i32::from(0xEA00u16 as i16) < 0 {
                fb_rd_l = fb_rd_l.wrapping_add(0x600);
            }
            c.write_dm16_fast(0xF7CA, fb_rd_l);

            fb_rd_r = fb_wr_r.wrapping_sub(fb_del);
            if i32::from(fb_rd_r as i16) - i32::from(0xF000u16 as i16) < 0 {
                fb_rd_r = fb_rd_r.wrapping_add(0x600);
            }
            c.write_dm16_fast(0xF7CC, fb_rd_r);
        }
    }

    // 3.5 Output Distortion (`0x0264..0x0268` -> `0x0687`)
    let dist = c.read_dm16_fast(0xF689);
    if dist != 0 && (dist as i16) < 0x64 {
        run_dist_0687(c, dist, mod_base, hq_fx.as_deref_mut());
    }

    // 4. 3-tap stereo delay (`0x0269` -> `0x056C`)
    if let Some(hq) = hq_fx.as_deref_mut() {
        run_delay_hq(c, hq);
    } else {
        let _ = run_delay_056c(c);
    }

    // 5. Output hack bitmask (`0x026A..0x0274`)
    let mask = c.read_dm16_any(0x2010u16.wrapping_add(c.read_dm16_fast(0xF649)));
    c.write_dm16_fast(0xF610, c.read_dm16_fast(0xF610) & mask);
    c.write_dm16_fast(0xF614, c.read_dm16_fast(0xF614) & mask);

    // 6. External input off -> clear DAC2 accumulators (`0x0281..0x0285`)
    c.write_dm16_fast(0xF612, 0);
    c.write_dm16_fast(0xF613, 0);
    c.write_dm16_fast(0xF616, 0);
    c.write_dm16_fast(0xF617, 0);

    // 7 & 8. Osc 3 & Osc 4 synthesis + level/RM (`0x02DC..0x0321`)
    let lv0 = clamp_nonneg(add_sat16(
        mr0(mul_uu(c.read_dm16_fast(0xF62D), 0x00A3)),
        c.read_dm16_any(0x0008u16.wrapping_add(mod_base)),
    ));
    let rm0 = clamp_nonneg(add_sat16(
        mr0(mul_uu(c.read_dm16_fast(0xF66D), 0x00A3)),
        c.read_dm16_any(0x0012u16.wrapping_add(mod_base)),
    ));
    let lv1 = clamp_nonneg(add_sat16(
        mr0(mul_uu(c.read_dm16_fast(0xF631), 0x00A3)),
        c.read_dm16_any(0x0009u16.wrapping_add(mod_base)),
    ));
    let rm1 = clamp_nonneg(add_sat16(
        mr0(mul_uu(c.read_dm16_fast(0xF671), 0x00A3)),
        c.read_dm16_any(0x0013u16.wrapping_add(mod_base)),
    ));

    let (osc_add_l, osc_add_r, ax0_for_grunge) = if let Some(s) = math {
        let (fm0, pitch0) = calc_dig_osc_ctl(
            c, mod_base, 0x10, 0x03, 0xF62A, 0xF6FA, 0xF66B, 0xF62B, 0xF6F9, 0xF700,
        );
        let (fm1, pitch1) = calc_dig_osc_ctl(
            c, mod_base, 0x11, 0x04, 0xF62E, 0xF6FC, 0xF66F, 0xF62F, 0xF6FB, 0xF701,
        );
        let prev_osc4 = c.read_dm16_fast(0xF7D2);
        let lv0_rm = clamp_nonneg(add_sat16(lv0, mr1(mul_ss(rm0, prev_osc4))));
        c.write_dm16_fast(0xF7CF, lv0_rm);

        let dac = s.run_direct(
            c,
            [fm0, fm1],
            [pitch0, pitch1],
            [
                f64::from(rm0 as i16).max(0.0),
                f64::from(rm1 as i16).max(0.0),
            ],
            [f64::from(lv0).min(32767.0), f64::from(lv1).min(32767.0)],
        )?;

        let new_osc3 = c.read_dm16_fast(0xF7D0);
        let lv1_rm = clamp_nonneg(add_sat16(lv1, mr1(mul_ss(rm1, new_osc3))));
        c.write_dm16_fast(0xF7D1, lv1_rm);
        (
            (dac[0] * 65536.0).round() as i64,
            (dac[1] * 65536.0).round() as i64,
            0x1A72u16,
        )
    } else {
        let (osc3, _) = run_stock_dig_osc(
            c, mod_base, 0x10, 0x03, 0xF62A, 0xF6FA, 0xF66B, 0xF7D2, 0xF62B, 0xF6F9, 0xF700,
            0xF7B3, 0xF7B4, 0xFAED, 0xF7D0, false,
        );
        let (osc4, osc4_ph_lo) = run_stock_dig_osc(
            c, mod_base, 0x11, 0x04, 0xF62E, 0xF6FC, 0xF66F, 0xF7D0, 0xF62F, 0xF6FB, 0xF701,
            0xF7B5, 0xF7B6, 0xFB6D, 0xF7D2, true,
        );
        if let Some(tz) = tz_tap {
            tz.set_osc(0, osc3 as i16);
            tz.set_osc(1, osc4 as i16);
        }
        let lv0_rm = clamp_nonneg(add_sat16(lv0, mr1(mul_ss(rm0, osc4))));
        c.write_dm16_fast(0xF7CF, lv0_rm);
        let lv1_rm = clamp_nonneg(add_sat16(lv1, mr1(mul_ss(rm1, osc3))));
        c.write_dm16_fast(0xF7D1, lv1_rm);
        (mul_ss(osc3, lv0_rm), mul_ss(osc4, lv1_rm), osc4_ph_lo)
    };

    // 9. 32-bit LCG noise PRNG (`0x0322..0x0331`)
    let prng = (u32::from(c.read_dm16_fast(0xF7CD)) << 16) | u32::from(c.read_dm16_fast(0xF7CE));
    let prng_next = prng.wrapping_mul(0x0019_660D).wrapping_add(0x7FFF);
    let noise_sample = (prng_next >> 16) as u16;
    c.write_dm16_fast(0xF7CD, noise_sample);
    c.write_dm16_fast(0xF7CE, prng_next as u16);

    // 10. Noise & feedback levels (`0x0332..0x034D`)
    let noise_lv = clamp_nonneg(add_sat16(
        mr0(mul_uu(c.read_dm16_fast(0xF65E), 0x00A3)),
        c.read_dm16_any(0x000Bu16.wrapping_add(mod_base)),
    ));
    c.write_dm16_fast(0xF7D3, noise_lv);
    c.write_dm16_fast(0xF7D4, fb_lv);

    // 11. DAC2 Left & Right mix (`0x034E..0x03AD`)
    let grunge = c.read_dm16_fast(0xF644) & 1 != 0;
    let del_fb_ptr = 0x1AD7u16.wrapping_add(c.read_dm16_fast(0xF648));
    let del_sum = c.read_dm16_fast(0xF783);
    let noise_term = if noise_lv != 0 {
        mul_ss(noise_sample, noise_lv)
    } else {
        0
    };
    let del_term = if del_sum != 0 {
        let base_gain = if grunge && hq_fx.is_none() {
            // Stock firmware `0x03A4..0x03A6` omits `AX0 = DM(I7 + 0)` in the Grunge path.
            ax0_for_grunge
        } else {
            c.read_dm16_any(del_fb_ptr)
        };
        let del_fb_gain = clamp_nonneg(add_sat16(
            base_gain,
            c.read_dm16_any(0x0025u16.wrapping_add(mod_base)),
        ));
        mul_ss(del_fb_gain, del_sum)
    } else {
        0
    };

    if grunge {
        if let Some(hq) = hq_fx {
            const INV_Q31: f64 = 1.0 / 2_147_483_648.0;
            let fb_g = f64::from(fb_lv) * (1.0 / 32768.0);
            let common = (noise_term - del_term) as f64 * INV_Q31;
            for (ch, (osc_add, hi_a, lo_a, ptr_a)) in [
                (osc_add_l, 0xF612u16, 0xF613u16, 0xF7CAu16),
                (osc_add_r, 0xF616u16, 0xF617u16, 0xF7CCu16),
            ]
            .into_iter()
            .enumerate()
            {
                let x =
                    2.0 * f64::from(fb_hq_sample[ch]) * fb_g + common + (osc_add as f64) * INV_Q31;
                let y = hq.process_grunge(ch, x);
                let q = (y * 2_147_483_648.0)
                    .round()
                    .clamp(-2_147_483_648.0, 2_147_483_647.0) as i64;
                c.write_dm16_fast(lo_a, (q & 0xFFFF) as u16);
                c.write_dm16_fast(hi_a, ((q >> 16) & 0xFFFF) as u16);
                c.write_dm16_fast(ptr_a, del_fb_ptr);
            }
        } else {
            // Bit-exact stock Grunge (`0x035A`/`0x036D` -> `0x0395..0x03AD`): unsaturating
            // 40-bit MAC accumulation whose MR1:MR0 store wraps modulo 2^32.
            let fb_t_l = if fb_lv != 0 {
                mul_ss(c.read_dm16_any(fb_rd_l), fb_lv)
            } else {
                0
            };
            let mr_l = wrap40(fb_t_l + fb_t_l + noise_term - del_term + osc_add_l);
            c.write_dm16_fast(0xF613, mr0(mr_l));
            c.write_dm16_fast(0xF612, mr1(mr_l));
            c.write_dm16_fast(0xF7CA, del_fb_ptr);

            let fb_t_r = if fb_lv != 0 {
                mul_ss(c.read_dm16_any(fb_rd_r), fb_lv)
            } else {
                0
            };
            let mr_r = wrap40(fb_t_r + fb_t_r + noise_term - del_term + osc_add_r);
            c.write_dm16_fast(0xF617, mr0(mr_r));
            c.write_dm16_fast(0xF616, mr1(mr_r));
            c.write_dm16_fast(0xF7CC, del_fb_ptr);
        }
    } else {
        let fb_terms = if fb_lv == 0 {
            [0i64; 2]
        } else if hq_fx.is_some() {
            let scale = f64::from(fb_lv) * 65536.0;
            [
                (f64::from(fb_hq_sample[0]) * scale).round() as i64,
                (f64::from(fb_hq_sample[1]) * scale).round() as i64,
            ]
        } else {
            [
                mul_ss(c.read_dm16_any(fb_rd_l), fb_lv),
                mul_ss(c.read_dm16_any(fb_rd_r), fb_lv),
            ]
        };

        // Left
        {
            let fb_t = fb_terms[0];
            let mut mr = sat_mr(wrap40(fb_t));
            mr = sat_mr(wrap40(mr + fb_t));
            mr = sat_mr(wrap40(mr + noise_term));
            mr = sat_mr(wrap40(mr - del_term));
            mr = sat_mr(wrap40(mr + osc_add_l));
            c.write_dm16_fast(0xF613, mr0(mr));
            c.write_dm16_fast(0xF612, mr1(mr));
            c.write_dm16_fast(0xF7CA, del_fb_ptr);
        }

        // Right
        {
            let fb_t = fb_terms[1];
            let mut mr = sat_mr(wrap40(fb_t));
            mr = sat_mr(wrap40(mr + fb_t));
            mr = sat_mr(wrap40(mr + noise_term));
            mr = sat_mr(wrap40(mr - del_term));
            mr = sat_mr(wrap40(mr + osc_add_r));
            c.write_dm16_fast(0xF617, mr0(mr));
            c.write_dm16_fast(0xF616, mr1(mr));
            c.write_dm16_fast(0xF7CC, del_fb_ptr);
        }
    }

    c.dag_mut().l[7] = 0;
    Some(16)
}

/// FNV-1a integrity verification table for the unified 48 kHz audio kernel.
const AUDIO_0200_CHECKS: [(usize, usize, u64); 11] = [
    (AUDIO_0200_PC as usize, AUDIO_0200_LEN, AUDIO_0200_HASH),
    (OSC34_1024_PC as usize, OSC34_1024_LEN, OSC34_1024_HASH),
    (
        OSC3_WT_1061_PC as usize,
        OSC3_WT_1061_LEN,
        OSC3_WT_1061_HASH,
    ),
    (
        OSC4_WT_10DB_PC as usize,
        OSC4_WT_10DB_LEN,
        OSC4_WT_10DB_HASH,
    ),
    (PITCH_1220_PC as usize, PITCH_1220_LEN, PITCH_1220_HASH),
    (HPF_0886_PC as usize, HPF_0886_LEN, HPF_0886_HASH),
    (BIQUAD_093F_PC as usize, BIQUAD_093F_LEN, BIQUAD_093F_HASH),
    (DELAY_056C_PC as usize, DELAY_056C_LEN, DELAY_056C_HASH),
    (
        DELAY_TAP_05D8_PC as usize,
        DELAY_TAP_05D8_LEN,
        DELAY_TAP_05D8_HASH,
    ),
    (DIST_0687_PC, DIST_0687_LEN, DIST_0687_HASH),
    (DIST_LPF_08FF_PC, DIST_LPF_08FF_LEN, DIST_LPF_08FF_HASH),
];

/// Direct verified entry point for the unified 48 kHz audio kernel (`0x0200..=0x03AD`),
/// avoiding `Core::run_hook` lookup and per-sample `Mutex::lock`, and supporting both
/// `MathOsc` (`Some`) and stock wavetable (`None`) modes as well as optional HQ FX.
pub fn run_audio_0200_direct(
    state: &mut u8,
    c: &mut Core,
    math: Option<&mut MathOsc>,
    tz_tap: Option<&crate::tzfm::TzTap>,
    hq_fx: Option<&mut HqFxState>,
) -> Option<u64> {
    if *state == 0 {
        let mem = c.mem();
        let ok = AUDIO_0200_CHECKS
            .iter()
            .all(|&(pc, len, hash)| mem.get(pc..pc + len).is_some_and(|s| fnv1a_u32(s) == hash));
        *state = if ok { 1 } else { 2 };
    }
    if *state != 1 {
        return None;
    }
    run_audio_0200_with(c, math, tz_tap, hq_fx)
}

/// Executes the verified 12 kHz LFO kernel (`0x0C86..=0x0D24`).
///
/// Returns `Some((ax0, dst))` to tail-jump into `0x16CE`, or `None` to return via `RTS`.
fn run_lfo_0c86(c: &mut Core) -> Option<(u16, u16)> {
    let ar0 = c.regs().ar;
    let (mut i0, i4, i5, i6) = {
        let d = c.dag();
        (d.i[0], d.i[4], d.i[5], d.i[6])
    };
    let (inc_lo, inc_hi) = if (ar0 as i16) < 0x97 {
        let mod_sh = ((i4 as i16) >> 8) as u16;
        let mut idx = ar0.wrapping_add(mod_sh);
        if (idx as i16) < 0 {
            idx = 0;
        } else if (idx as i16) > 0x96 {
            idx = 0x96;
        }
        let pm24 = c.read_pm24_fast(0x1E8Eu16.wrapping_add(idx));
        let si = ((pm24 >> 8) & 0xFFFF) as u16;
        let px = (pm24 & 0xFF) as u16;
        let inc32 = (u32::from(si) << 10) | (u32::from(px) << 2);
        (inc32 as u16, (inc32 >> 16) as u16)
    } else {
        let ax1 = ar0.wrapping_sub(0x97);
        let bpm = c.read_dm16_fast(0xF6F1);
        let pm24 = c.read_pm24_fast(bpm.wrapping_sub(0x1E).wrapping_add(0x1F25));
        let si = ((pm24 >> 8) & 0xFFFF) as u16;
        let px = (pm24 & 0xFF) as u16;
        let mut v32 = (u32::from(si) << 8) | u32::from(px);
        let clk_div = c.read_dm16_fast(0xF6F2);
        if clk_div == 0 {
            v32 >>= 1;
        } else {
            v32 = v32.wrapping_mul(u32::from(clk_div));
        }
        let sh = i32::from(ax1.wrapping_sub(5) as i8);
        let sr_h = shift40(i64::from((v32 >> 16) & 0xFFFF), sh + 16);
        let sr_l = shift40(i64::from(v32 & 0xFFFF), sh);
        let s = or40(sr_h, sr_l);
        (mr0(s), mr1(s))
    };

    // 32-bit phase accumulator with signed overflow wrap to 0
    let (p0, carry) = c.read_dm16_fast(i6).overflowing_add(inc_lo);
    let p1_old = c.read_dm16_fast(i6.wrapping_add(1));
    let sum1 = u32::from(inc_hi) + u32::from(p1_old) + u32::from(carry);
    let s7 = (u32::from(inc_hi) & 0x7FFF) + (u32::from(p1_old) & 0x7FFF) + u32::from(carry);
    let av = (((s7 >> 15) ^ (sum1 >> 16)) & 1) != 0;
    let (ph0, ph1) = if av { (0u16, 0u16) } else { (p0, sum1 as u16) };
    c.write_dm16_fast(i6, ph0);
    c.write_dm16_fast(i6.wrapping_add(1), ph1);

    // Waveform shaper
    let shape = c.read_dm16_fast(i0);
    i0 = i0.wrapping_add(1);
    let out_lo_addr = i6.wrapping_add(2);
    let out_hi_addr = i6.wrapping_add(3);
    match shape {
        0 => {
            // Triangle
            let (olo, ohi) = if 0x4000i32 - i32::from(ph1 as i16) > 0 {
                (ph0, ph1)
            } else {
                let (lo, b) = 0u16.overflowing_sub(ph0);
                let hi = 0x7FFFu16.wrapping_sub(ph1).wrapping_sub(u16::from(b));
                (lo, hi)
            };
            c.write_dm16_fast(out_lo_addr, olo);
            c.write_dm16_fast(out_hi_addr, ohi.wrapping_shl(1).wrapping_sub(0x4000));
        }
        1 => {
            // Reverse saw
            let (lo, b) = 0u16.overflowing_sub(ph0);
            let hi = 0x7FFFu16.wrapping_sub(ph1).wrapping_sub(u16::from(b));
            c.write_dm16_fast(out_lo_addr, lo);
            c.write_dm16_fast(out_hi_addr, hi);
        }
        2 => {
            // Saw
            c.write_dm16_fast(out_lo_addr, ph0);
            c.write_dm16_fast(out_hi_addr, ph1);
        }
        3 => {
            // Square
            c.write_dm16_fast(out_lo_addr, 0);
            c.write_dm16_fast(out_hi_addr, if ph1 & 0x4000 != 0 { 0x7FFF } else { 0 });
        }
        _ => {
            // S&H Random
            c.write_dm16_fast(out_lo_addr, 0);
            if ph1 == 0 {
                c.write_dm16_fast(out_hi_addr, c.read_dm16_fast(0xF7CD) >> 1);
            }
        }
    }

    let amt_param = c.read_dm16_fast(i0);
    i0 = i0.wrapping_add(1);
    let amt_base = c.read_dm16_any(0x1DC5u16.wrapping_add(amt_param));
    let amt = clamp_nonneg(add_sat16(i5, amt_base));
    if amt == 0 {
        return None;
    }
    let lfo_out = c.read_dm16_fast(out_hi_addr);
    let prod = mr1(mul_ss(lfo_out, amt));
    if prod == 0 {
        return None;
    }
    let dst = c.read_dm16_fast(i0);
    Some((prod, dst))
}

#[inline]
const fn clamp_0_6e(v: u16) -> u16 {
    let s = v as i16;
    if s < 0 {
        0
    } else if s > 0x6E {
        0x6E
    } else {
        v
    }
}

/// Executes the verified 12 kHz ADSR envelope kernel (`0x071D..=0x0866`).
#[allow(clippy::too_many_lines)]
fn run_env_071d(c: &mut Core) {
    let ar0 = c.regs().ar;
    if ar0 == 0 {
        return;
    }
    let (i0, i4, i6) = {
        let d = c.dag();
        (d.i[0], d.i[4], d.i[6])
    };
    let linear = c.read_dm16_fast(0xF67A) != 0;
    if !linear {
        // Exponential envelope (`0x0722..=0x07E2`)
        let do_attack = if ar0 == 0x20 {
            let fl = (c.read_dm16_fast(i6) | 0x02) & !0x10;
            c.write_dm16_fast(i6, fl);
            c.write_dm16_fast(i6.wrapping_add(3), c.read_dm16_fast(i6.wrapping_add(1)));
            c.write_dm16_fast(i6.wrapping_add(4), c.read_dm16_fast(i6.wrapping_add(2)));
            true
        } else if ar0 & 0x20 == 0 {
            // Release (`0x07B9..0x07E2`)
            c.write_dm16_fast(i6, 0x10);
            let rel_p = c.read_dm16_fast(i0.wrapping_add(3));
            let rel_mod = ((c.read_dm16_fast(0xF811) as i16) >> 8) as u16;
            let idx = clamp_0_6e(rel_p.wrapping_sub(rel_mod));
            let pm24 = c.read_pm24_fast(0x1CD6u16.wrapping_add(idx));
            let sr1_raw = ((pm24 >> 8) & 0xFFFF) as u16;
            let sr0_raw = ((pm24 & 0xFF) << 8) as u16;
            let d32 = ((u32::from(sr1_raw) << 16) | u32::from(sr0_raw)) >> 2;
            let sr1 = (d32 >> 16) as u16;
            let sr0 = d32 as u16;
            let ax0 = c.read_dm16_fast(i6.wrapping_add(1));
            let ax1 = c.read_dm16_fast(i6.wrapping_add(2));
            let mut mr = mul_uu(ax1, sr0);
            mr >>= 16;
            mr = wrap40(mr + mul_su(ax0, sr0));
            mr = wrap40(mr + mul_us(ax1, sr1));
            mr >>= 16;
            mr = wrap40(mr + mul_ss(ax0, sr1));
            let (lo, b) = ax1.overflowing_sub(mr0(mr));
            let hi = ax0.wrapping_sub(mr1(mr)).wrapping_sub(u16::from(b));
            c.write_dm16_fast(i6.wrapping_add(1), hi);
            c.write_dm16_fast(i6.wrapping_add(2), lo);
            if hi == 0 {
                let fl = (c.read_dm16_fast(i6) & !0x04) | 0x08;
                c.write_dm16_fast(i6, fl);
            }
            return;
        } else if ar0 & 0x02 != 0 {
            true
        } else if ar0 & 0x10 != 0 {
            // Retrigger from release (`0x0738..0x074E`)
            let ax0 = c.read_dm16_fast(i6.wrapping_add(1));
            let hi_b = ax0 >> 8;
            if hi_b != 0 {
                let mut ptr = 0x1D45u16.wrapping_add(hi_b);
                loop {
                    let ay1 = c.read_dm16_any(ptr);
                    ptr = ptr.wrapping_sub(1);
                    if i32::from(ay1 as i16) - i32::from(ax0 as i16) <= 0 {
                        break;
                    }
                }
                let off = ptr.wrapping_add(1).wrapping_sub(0x1D45) << 8;
                c.write_dm16_fast(i6.wrapping_add(3), off);
            }
            let fl = (c.read_dm16_fast(i6) | 0x02) & !0x10;
            c.write_dm16_fast(i6, fl);
            true
        } else if ar0 & 0x04 != 0 {
            // Decay (`0x078D..0x07B8`)
            let dec_p = c.read_dm16_fast(i0.wrapping_add(1));
            let dec_mod = ((c.read_dm16_fast(0xF810) as i16) >> 8) as u16;
            let idx = clamp_0_6e(dec_p.wrapping_sub(dec_mod));
            let pm24 = c.read_pm24_fast(0x1CD6u16.wrapping_add(idx));
            let sr1 = ((pm24 >> 8) & 0xFFFF) as u16;
            let sr0 = ((pm24 & 0xFF) << 8) as u16;
            let ax0 = c.read_dm16_fast(i6.wrapping_add(1));
            let ax1 = c.read_dm16_fast(i6.wrapping_add(2));
            let sus_p = c.read_dm16_fast(i0.wrapping_add(2));
            let sus = c.read_dm16_any(0x1AD7u16.wrapping_add(sus_p));
            let diff = ax0.wrapping_sub(sus);
            let mut mr = mul_uu(ax1, sr0);
            mr >>= 16;
            mr = wrap40(mr + mul_su(diff, sr0));
            mr = wrap40(mr + mul_us(ax1, sr1));
            mr >>= 16;
            mr = wrap40(mr + mul_ss(diff, sr1));
            let (lo, b) = ax1.overflowing_sub(mr0(mr));
            let hi = ax0.wrapping_sub(mr1(mr)).wrapping_sub(u16::from(b));
            c.write_dm16_fast(i6.wrapping_add(1), hi);
            c.write_dm16_fast(i6.wrapping_add(2), lo);
            if i32::from(hi as i16) - i32::from(sus as i16) <= 0 {
                let fl = (c.read_dm16_fast(i6) & !0x04) | 0x08;
                c.write_dm16_fast(i6, fl);
            }
            return;
        } else {
            // Sustain (`0x072C..0x0737`)
            let sus_p = c.read_dm16_fast(i0.wrapping_add(2));
            let sus = c.read_dm16_any(0x1AD7u16.wrapping_add(sus_p));
            c.write_dm16_fast(i6.wrapping_add(1), sus);
            c.write_dm16_fast(i6.wrapping_add(2), 0);
            return;
        };
        if do_attack {
            let att_p = c.read_dm16_fast(i0);
            let att_mod = ((i4 as i16) >> 9) as u16;
            let idx = clamp_0_6e(att_p.wrapping_sub(att_mod));
            let pm24 = c.read_pm24_fast(0x1C67u16.wrapping_add(idx));
            let inc32 =
                (u32::from((pm24 >> 8) as u16) << 12) | (u32::from((pm24 & 0xFF) as u16) << 4);
            let sr0 = inc32 as u16;
            let sr1 = (inc32 >> 16) as u16;
            let old_lo = c.read_dm16_fast(i6.wrapping_add(4));
            let old_hi = c.read_dm16_fast(i6.wrapping_add(3));
            let (p_lo, carry) = old_lo.overflowing_add(sr0);
            let sum_hi = u32::from(sr1) + u32::from(old_hi) + u32::from(carry);
            let s7 = (u32::from(sr1) & 0x7FFF) + (u32::from(old_hi) & 0x7FFF) + u32::from(carry);
            let av = (((s7 >> 15) ^ (sum_hi >> 16)) & 1) != 0;
            let p_hi = sum_hi as u16;
            c.write_dm16_fast(i6.wrapping_add(4), p_lo);
            c.write_dm16_fast(i6.wrapping_add(3), p_hi);
            let hi_b = p_hi >> 8;
            if av || hi_b == 0x7F {
                c.write_dm16_fast(i6.wrapping_add(1), 0x7FFF);
                c.write_dm16_fast(i6.wrapping_add(2), 0xFFFF);
                let fl = (c.read_dm16_fast(i6) & !0x02) | 0x04;
                c.write_dm16_fast(i6, fl);
            } else {
                let tbl = 0x1D45u16.wrapping_add(hi_b);
                let y0 = c.read_dm16_any(tbl);
                let y1 = c.read_dm16_any(tbl.wrapping_add(1));
                let frac = p_hi & 0xFF;
                let p = mul_su(y1.wrapping_sub(y0), frac);
                let interp = ((p >> 9) & 0xFFFF) as u16;
                c.write_dm16_fast(i6.wrapping_add(1), interp.wrapping_add(y0));
                c.write_dm16_fast(i6.wrapping_add(2), 0);
            }
        }
    } else {
        // Linear envelope (`0x07E3..=0x0866`)
        let do_attack = if ar0 == 0x20 || (ar0 & 0x20 != 0 && ar0 & 0x02 == 0 && ar0 & 0x10 != 0) {
            let fl = (ar0 | 0x02) & !0x10;
            c.write_dm16_fast(i6, fl);
            true
        } else if ar0 & 0x20 == 0 {
            // Linear release (`0x0846..0x0866`)
            c.write_dm16_fast(i6, 0x10);
            let rel_p = c.read_dm16_fast(i0.wrapping_add(3));
            let rel_mod = ((c.read_dm16_fast(0xF811) as i16) >> 8) as u16;
            let idx = clamp_0_6e(rel_p.wrapping_sub(rel_mod));
            let pm24 = c.read_pm24_fast(0x1C67u16.wrapping_add(idx));
            let inc32 =
                (u32::from((pm24 >> 8) as u16) << 10) | (u32::from((pm24 & 0xFF) as u16) << 2);
            let sr0 = inc32 as u16;
            let sr1 = (inc32 >> 16) as u16;
            let old_lo = c.read_dm16_fast(i6.wrapping_add(2));
            let old_hi = c.read_dm16_fast(i6.wrapping_add(1));
            let (lo, b) = old_lo.overflowing_sub(sr0);
            let hi = old_hi.wrapping_sub(sr1).wrapping_sub(u16::from(b));
            c.write_dm16_fast(i6.wrapping_add(2), lo);
            c.write_dm16_fast(i6.wrapping_add(1), hi);
            if hi & 0x8000 != 0 {
                c.write_dm16_fast(i6.wrapping_add(2), 0);
                c.write_dm16_fast(i6.wrapping_add(1), 0);
                c.write_dm16_fast(i6, 0);
            }
            return;
        } else if ar0 & 0x02 != 0 {
            true
        } else if ar0 & 0x04 != 0 {
            // Linear decay (`0x081E..0x0845`)
            let dec_p = c.read_dm16_fast(i0.wrapping_add(1));
            let dec_mod = ((c.read_dm16_fast(0xF810) as i16) >> 8) as u16;
            let idx = clamp_0_6e(dec_p.wrapping_sub(dec_mod));
            let pm24 = c.read_pm24_fast(0x1C67u16.wrapping_add(idx));
            let inc32 =
                (u32::from((pm24 >> 8) as u16) << 12) | (u32::from((pm24 & 0xFF) as u16) << 4);
            let sr0 = inc32 as u16;
            let sr1 = (inc32 >> 16) as u16;
            let old_lo = c.read_dm16_fast(i6.wrapping_add(2));
            let old_hi = c.read_dm16_fast(i6.wrapping_add(1));
            let (lo, b) = old_lo.overflowing_sub(sr0);
            let hi = old_hi.wrapping_sub(sr1).wrapping_sub(u16::from(b));
            c.write_dm16_fast(i6.wrapping_add(2), lo);
            c.write_dm16_fast(i6.wrapping_add(1), hi);
            let sus_p = c.read_dm16_fast(i0.wrapping_add(2));
            let sus = c.read_dm16_any(0x1AD7u16.wrapping_add(sus_p));
            if i32::from(hi as i16) - i32::from(sus as i16) <= 0 {
                c.write_dm16_fast(i6.wrapping_add(2), 0);
                c.write_dm16_fast(i6.wrapping_add(1), sus);
                let fl = (c.read_dm16_fast(i6) & !0x04) | 0x08;
                c.write_dm16_fast(i6, fl);
            }
            return;
        } else {
            // Linear sustain (`0x07ED..0x07F8`)
            let sus_p = c.read_dm16_fast(i0.wrapping_add(2));
            let sus = c.read_dm16_any(0x1AD7u16.wrapping_add(sus_p));
            c.write_dm16_fast(i6.wrapping_add(1), sus);
            c.write_dm16_fast(i6.wrapping_add(2), 0);
            return;
        };
        if do_attack {
            let att_p = c.read_dm16_fast(i0);
            let att_mod = ((i4 as i16) >> 9) as u16;
            let idx = clamp_0_6e(att_p.wrapping_sub(att_mod));
            let pm24 = c.read_pm24_fast(0x1C67u16.wrapping_add(idx));
            let inc32 =
                (u32::from((pm24 >> 8) as u16) << 12) | (u32::from((pm24 & 0xFF) as u16) << 4);
            let sr0 = inc32 as u16;
            let sr1 = (inc32 >> 16) as u16;
            let old_lo = c.read_dm16_fast(i6.wrapping_add(2));
            let old_hi = c.read_dm16_fast(i6.wrapping_add(1));
            let (lo, carry) = old_lo.overflowing_add(sr0);
            let sum_hi = u32::from(sr1) + u32::from(old_hi) + u32::from(carry);
            let s7 = (u32::from(sr1) & 0x7FFF) + (u32::from(old_hi) & 0x7FFF) + u32::from(carry);
            let av = (((s7 >> 15) ^ (sum_hi >> 16)) & 1) != 0;
            let hi = sum_hi as u16;
            c.write_dm16_fast(i6.wrapping_add(2), lo);
            c.write_dm16_fast(i6.wrapping_add(1), hi);
            if av {
                c.write_dm16_fast(i6.wrapping_add(2), 0xFFFF);
                c.write_dm16_fast(i6.wrapping_add(1), 0x7FFF);
                let fl = (c.read_dm16_fast(i6) & !0x02) | 0x04;
                c.write_dm16_fast(i6, fl);
            }
        }
    }
}

/// Executes the verified 12 kHz Filter Cutoff CV kernel (`0x151F..=0x15CA`).
fn run_cv_151f(c: &mut Core) {
    let mut freq = c
        .read_dm16_fast(0xF632)
        .wrapping_add(c.read_dm16_fast(0xF6E2));
    if (freq as i16) > 0xA4 {
        freq = 0xA4;
    }
    if freq != c.read_dm16_fast(0xF73F) {
        c.write_dm16_fast(0xF73F, freq);
        let idx = freq >> 4;
        let frac = freq & 0xF;
        let p_l = 0xF715u16.wrapping_add(idx);
        let a_l = c.read_dm16_fast(p_l);
        let b_l = c.read_dm16_fast(p_l.wrapping_add(1));
        let d_l = ((mul_uu(a_l.wrapping_sub(b_l), frac) >> 5) & 0xFFFF) as u16;
        c.write_dm16_fast(0xF740, a_l.wrapping_sub(d_l));

        let p_r = 0xF721u16.wrapping_add(idx);
        let a_r = c.read_dm16_fast(p_r);
        let b_r = c.read_dm16_fast(p_r.wrapping_add(1));
        let d_r = ((mul_uu(a_r.wrapping_sub(b_r), frac) >> 5) & 0xFFFF) as u16;
        c.write_dm16_fast(0xF741, a_r.wrapping_sub(d_r));
    }

    // Slew DM(0xF739) toward DM(0xF740) and DM(0xF73B) toward DM(0xF741)
    for (tgt_a, cur_a) in [(0xF740u16, 0xF739u16), (0xF741u16, 0xF73Bu16)] {
        let tgt = c.read_dm16_fast(tgt_a);
        let cur = c.read_dm16_fast(cur_a);
        if tgt != cur {
            let diff = i32::from(tgt as i16) - i32::from(cur as i16);
            let mag = (tgt.wrapping_sub(cur) as i16).wrapping_abs();
            let step = if mag > 0x400 { 4u16 } else { 1u16 };
            let next = if diff < 0 {
                cur.wrapping_sub(step)
            } else {
                cur.wrapping_add(step)
            };
            c.write_dm16_fast(cur_a, next);
        }
    }

    let mod_base = c.read_dm16_fast(0xF813);
    let env_amt = add_sat16(
        c.read_dm16_any(0x1B3Cu16.wrapping_add(c.read_dm16_fast(0xF633))),
        c.read_dm16_any(0x0030u16.wrapping_add(mod_base)),
    );
    let env1 = c.read_dm16_fast(0xF802);
    let mut mr = sat_mr(mul_ss(env1, env_amt));
    let mod14 = c.read_dm16_any(0x0014u16.wrapping_add(mod_base));
    mr = sat_mr(wrap40(mr + mul_ss(0x4812, mod14)));

    // Keytrack (`0x157D..0x1595`)
    let mut kt = add_sat16(c.read_dm16_fast(0xF6ED), c.read_dm16_fast(0xF6F6));
    kt = clamp_nonneg(sub_sat16(kt, 0x24));
    if (kt as i16) > 0x7F {
        kt = 0x7F;
    }
    let kt_w = add_sat16(kt << 7, c.read_dm16_fast(0xF6EC) >> 1);
    let kt_amt = c.read_dm16_any(0x1AD7u16.wrapping_add(c.read_dm16_fast(0xF639)));
    let kt_prod = mul_ss(kt_amt, kt_w);
    mr = sat_mr(wrap40(mr + kt_prod));
    mr = sat_mr(wrap40(mr + kt_prod));
    let mx1 = mr1(mr);

    // Stereo split + per-side mod (`0x1596..0x15B2`)
    let split = add_sat16(
        c.read_dm16_any(0x1AD7u16.wrapping_add(c.read_dm16_fast(0xF675))),
        c.read_dm16_any(0x0015u16.wrapping_add(mod_base)),
    );
    let mut mx0 = add_sat16(mx1, split);
    let mut my0 = sub_sat16(mx1, split);
    mx0 = add_sat16(c.read_dm16_any(0x0040u16.wrapping_add(mod_base)), mx0);
    my0 = add_sat16(c.read_dm16_any(0x0041u16.wrapping_add(mod_base)), my0);

    // Scale by calibrated slopes (`DM(0xF743)` right, `DM(0xF742)` left)
    let r_mod = mr1(sat_mr(mul_su(my0, c.read_dm16_fast(0xF743))));
    let l_mod = mr1(sat_mr(mul_su(mx0, c.read_dm16_fast(0xF742))));

    let mut out_r = sub_sat16(c.read_dm16_fast(0xF73B), r_mod);
    if i32::from(out_r as i16) - 0x2000 < 0 {
        out_r = 0x2000;
    }
    c.write_dm16_fast(0xF711, out_r << 1);

    let mut out_l = sub_sat16(c.read_dm16_fast(0xF739), l_mod);
    if i32::from(out_l as i16) - 0x2000 < 0 {
        out_l = 0x2000;
    }
    c.write_dm16_fast(0xF709, out_l << 1);
}

/// Executes the verified 12 kHz VCA CV kernel (`0x15CB..=0x15E9`).
fn run_cv_15cb(c: &mut Core) {
    let mod_base = c.read_dm16_fast(0xF813);
    let env_amt = add_sat16(
        mr0(mul_uu(c.read_dm16_fast(0xF63B), 0x00A3)),
        c.read_dm16_any(0x0031u16.wrapping_add(mod_base)),
    );
    let base_vca = clamp_nonneg(add_sat16(
        mr0(mul_uu(c.read_dm16_fast(0xF63A), 0x00A3)),
        c.read_dm16_any(0x0018u16.wrapping_add(mod_base)),
    ));
    let env2 = c.read_dm16_fast(0xF807);
    let mr0_init = i64::from(base_vca as i16) << 16;
    let mr = sat_mr(wrap40(mr0_init + mul_ss(env2, env_amt)));
    c.write_dm16_fast(0xF70C, mr1(mr).wrapping_add(0x8000));
}

/// Executes the verified 12 kHz Osc 1/2 Shape & Filter Resonance CV kernel (`0x161D..=0x1669`).
fn run_cv_161d(c: &mut Core) {
    let mod_base = c.read_dm16_fast(0xF813);
    // Osc 1 shape -> DM(0xF706)
    let sh1_idx = c
        .read_dm16_fast(0xF624)
        .wrapping_sub(3)
        .wrapping_add(0x1C03);
    let sh1_mod = c.read_dm16_any(0x000Du16.wrapping_add(mod_base)) << 1;
    let sh1 = clamp_nonneg(add_sat16(c.read_dm16_any(sh1_idx), sh1_mod)) | 0x8000;
    c.write_dm16_fast(0xF706, sh1);

    // Osc 2 shape -> DM(0xF70E)
    let sh2_idx = c
        .read_dm16_fast(0xF628)
        .wrapping_sub(3)
        .wrapping_add(0x1C03);
    let sh2_mod = c.read_dm16_any(0x000Eu16.wrapping_add(mod_base)) << 1;
    let sh2 = clamp_nonneg(add_sat16(c.read_dm16_any(sh2_idx), sh2_mod)) | 0x8000;
    c.write_dm16_fast(0xF70E, sh2);

    // Filter resonance L/R -> DM(0xF70B), DM(0xF713)
    let res_base = c.read_dm16_any(0x1AD7u16.wrapping_add(c.read_dm16_fast(0xF638)));
    let res = clamp_nonneg(add_sat16(
        res_base,
        c.read_dm16_any(0x0016u16.wrapping_add(mod_base)),
    ));
    let res_l = clamp_nonneg(add_sat16(
        res,
        c.read_dm16_any(0x0042u16.wrapping_add(mod_base)),
    )) | 0x8000;
    c.write_dm16_fast(0xF70B, res_l);
    let res_r = clamp_nonneg(add_sat16(
        res,
        c.read_dm16_any(0x0043u16.wrapping_add(mod_base)),
    )) | 0x8000;
    c.write_dm16_fast(0xF713, res_r);
}

/// Outcome of [`run_12khz_phase`] after executing one 48 kHz control phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhaseOutcome {
    /// Firmware hash mismatch or unknown phase address — caller should jump to `phase_pc`.
    Fallback,
    /// Phase completed and all rare tail/idle flags are zero: core stays idle at `0x0B80`
    /// with `0x0E03` on the PC stack and `DM(0xF78C) == 0`.
    StayIdle0B80,
    /// Phase completed but one of the rare tail flags (`0x0FDD`) or `DM(0xF7A9)` (`0x0F29`)
    /// is non-zero: caller should pop `0x0E03` and resume at `pc`.
    Jump(u32),
    /// Phase & tail completed, but one of the rare idle flags (`0x0B03`) is non-zero:
    /// caller should keep `0x0E03` on the PC stack and resume at `0x0B03`.
    Call0B03,
}

/// Executes `0x1200..=0x121D` (24-bit PM period lookup + fractional interpolation)
/// writing `(lo, hi)` to `DM(out_addr..=out_addr+1)` and returning `hi`.
#[inline]
fn run_period_1200(c: &mut Core, ay1: u16, mx0: u16, out_addr: u16) -> u16 {
    let tab = 0x1940u16.wrapping_add(ay1);
    let pm0 = c.read_pm24_fast(tab);
    let pm1 = c.read_pm24_fast(tab.wrapping_add(1));
    let ax1 = ((pm0 >> 16) & 0xFF) as u16;
    let ax0 = (pm0 & 0xFFFF) as u16;
    let ay1_p = ((pm1 >> 16) & 0xFF) as u16;
    let ay0_p = (pm1 & 0xFFFF) as u16;
    let (my0, b0) = ax0.overflowing_sub(ay0_p);
    let my1 = ax1.wrapping_sub(ay1_p).wrapping_sub(u16::from(b0));
    let p_hi = mr0(mul_uu(mx0, my1));
    let mr = wrap40((i64::from(p_hi) << 16) + mul_uu(mx0, my0));
    let m1 = mr1(mr);
    let m0 = mr0(mr);
    let sr1 = m1 >> 9;
    let sr0 = ((m1 & 0x1FF) << 7) | (m0 >> 9);
    let (lo, b1) = ax0.overflowing_sub(sr0);
    let hi = ax1.wrapping_sub(sr1).wrapping_sub(u16::from(b1));
    c.write_dm16_fast(out_addr, lo);
    c.write_dm16_fast(out_addr.wrapping_add(1), hi);
    hi
}

/// Executes Osc 1 (`0x1119..=0x118E`) or Osc 2 (`0x118F..=0x11FF`) pitch & timer update.
#[inline]
fn run_osc12_pitch<F>(c: &mut Core, osc2: bool, timer_write: &mut F)
where
    F: FnMut(u16, u16),
{
    let mod_base = c.read_dm16_fast(0xF813);
    let (
        mod_off,
        freq_a,
        note_a,
        slop_a,
        fine_a,
        glide_a,
        flag_a,
        cal_base,
        shape_a,
        dac_buf_a,
        note_hist_a,
        per_lo_a,
        pend_a,
        dac_out_a,
        io_base,
        hook_pcs,
    ) = if !osc2 {
        (
            0x0001u16,
            0xF622u16,
            0xF6EDu16,
            0xF6FEu16,
            0xF623u16,
            0xF6ECu16,
            0xF7A3u16,
            0xF9AAu16,
            0xF624u16,
            0xF79Au16,
            0xF791u16,
            0xF793u16,
            0xF79Cu16,
            0xF705u16,
            0x0204u16,
            [0x1182u32, 0x1183, 0x1185],
        )
    } else {
        (
            0x0002u16,
            0xF626u16,
            0xF6F8u16,
            0xF6FFu16,
            0xF627u16,
            0xF6F7u16,
            0xF7A4u16,
            0xFA2Au16,
            0xF628u16,
            0xF79Bu16,
            0xF796u16,
            0xF798u16,
            0xF79Du16,
            0xF70Du16,
            0x020Cu16,
            [0x11F4u32, 0x11F5, 0x11F7],
        )
    };

    let pitch_mod = ((c.read_dm16_any(mod_off.wrapping_add(mod_base)) as i16) >> 1) as u16;
    c.write_dm16_fast(0xF7B7, pitch_mod);

    let freq = c.read_dm16_fast(freq_a);
    let note = c.read_dm16_fast(note_a);
    let mut ar = freq
        .wrapping_add(note)
        .wrapping_add(c.read_dm16_fast(0xF6F6));
    let mut ay1 = c.read_dm16_fast(0xF659);
    if note == 0 {
        ay1 = 0;
    }
    ar = ar.wrapping_add(ay1);
    let sub = if ay1 == 0 { 0x24 } else { 0x49 };
    ar = ar.wrapping_sub(sub);
    if (ar as i16) < 0 {
        ar = 0;
    }
    while (ar as i16) >= 0x79 {
        ar = ar.wrapping_sub(12);
    }
    let sr0 = ar.wrapping_shl(8);
    let slop = c.read_dm16_fast(slop_a);
    c.write_dm16_fast(0xF7B8, slop);
    let fine = c.read_dm16_fast(fine_a);
    let glide = c.read_dm16_fast(glide_a);
    let pitch = calc_osc_pitch_1220(c, sr0, fine, glide, pitch_mod, slop);
    let mx0 = pitch & 0xFF;
    let note_idx = (pitch >> 8).min(0x7E);

    let above_4f = (note_idx as i16) > 0x4F;
    c.write_dm16_fast(flag_a, u16::from(above_4f));

    // Note: stock Osc 1 (`0x1144..0x1146`) skips the extra `0x4F - AY1` compare that Osc 2
    // (`0x11BC`) performs, so Osc 1 uses backward diff for `note_idx <= 0x4F` while Osc 2
    // uses backward diff only at `note_idx == 0x4F`.
    let use_back = if !osc2 { !above_4f } else { note_idx == 0x4F };
    let cal_a = cal_base.wrapping_add(note_idx);
    let ax0_cal = c.read_dm16_fast(cal_a);
    let cal_diff = if use_back {
        ax0_cal.wrapping_sub(c.read_dm16_fast(cal_a.wrapping_sub(1)))
    } else {
        c.read_dm16_fast(cal_a.wrapping_add(1))
            .wrapping_sub(ax0_cal)
    };
    let mr_cal = mul_uu(mx0, cal_diff);
    let sr0_cal = ((mr_cal as u64 >> 9) & 0xFFFF) as u16;
    let mut cv = ax0_cal.wrapping_add(sr0_cal);

    let shape = c.read_dm16_fast(shape_a);
    let pulse_mode = match shape {
        0 => {
            cv = (cv >> 1).wrapping_add(0x8000);
            false
        }
        1 => {
            cv = cv.wrapping_add(0x8000);
            false
        }
        2 => {
            cv = (cv >> 1).wrapping_add(cv >> 2).wrapping_add(0x8000);
            false
        }
        _ => {
            cv = mr1(mul_uu(cv, 0x7E00)).wrapping_add(0x8000);
            true
        }
    };

    if !osc2 && !pulse_mode && c.read_dm16_fast(0xF795) != 0 {
        c.write_dm16_fast(dac_out_a, cv);
        return;
    }

    c.write_dm16_fast(dac_buf_a, cv);
    let old_note = c.read_dm16_fast(note_hist_a);
    c.write_dm16_fast(note_hist_a, note_idx);

    if !pulse_mode {
        let diff = (old_note as i16).wrapping_sub(note_idx as i16);
        if diff.wrapping_abs() > 2 && diff > 0 {
            let hi = run_period_1200(c, note_idx, mx0, per_lo_a);
            let lo = c.read_dm16_fast(per_lo_a);
            c.set_iopg_fast(5);
            {
                let r = c.regs_mut();
                r.ax0 = lo;
                r.ar = hi;
            }
            let _ = c.run_hook(hook_pcs[0]);
            timer_write(io_base, lo);
            let _ = c.run_hook(hook_pcs[1]);
            timer_write(io_base + 1, hi);
            c.regs_mut().ar = 0x00F0;
            let _ = c.run_hook(hook_pcs[2]);
            timer_write(io_base + 2, 0x00F0);
            c.write_dm16_fast(pend_a, 1);
            return;
        }
    }

    if c.read_dm16_fast(pend_a) == 0 {
        c.write_dm16_fast(dac_out_a, cv);
    }
    let _ = run_period_1200(c, note_idx, mx0, per_lo_a);
}

/// Executes Osc 1 & Osc 2 level CV + TMR0/TMR1 GSR (`0x15EA..=0x161C`).
#[inline]
fn run_osc_lvl_15ea<F>(c: &mut Core, tz_tap: Option<&crate::tzfm::TzTap>, timer_write: &mut F)
where
    F: FnMut(u16, u16),
{
    let mod_base = c.read_dm16_fast(0xF813);
    c.set_iopg_fast(5);

    // Osc 1 level -> IO(5, 0x200) & DM(0xF708)
    let lv1_base = mr0(mul_uu(c.read_dm16_fast(0xF625), 0x00A3));
    let lv1 = clamp_nonneg(add_sat16(
        lv1_base,
        c.read_dm16_any(0x0006u16.wrapping_add(mod_base)),
    ));
    let gsr1 = if let Some(tz) = tz_tap {
        let keep1 = crate::analog_mod::osc_mod_keep_alive(c, Some(tz), 0);
        if lv1 != 0 || keep1 { 0x0100 } else { 0x0200 }
    } else {
        c.regs_mut().ar = if lv1 != 0 { 0x0100 } else { 0x0200 };
        let _ = c.run_hook(crate::tzfm::addr::TMR0_GSR_WRITE);
        c.regs().ar
    };
    timer_write(0x200, gsr1);
    let (out1, ov1) = lv1.overflowing_add(0x3500);
    c.write_dm16_fast(0xF708, if ov1 { 0xFFFF } else { out1 });

    // Osc 2 level -> IO(5, 0x208) & DM(0xF710)
    let lv2_base = mr0(mul_uu(c.read_dm16_fast(0xF629), 0x00A3));
    let lv2 = clamp_nonneg(add_sat16(
        lv2_base,
        c.read_dm16_any(0x0007u16.wrapping_add(mod_base)),
    ));
    let sync = c.read_dm16_fast(0xF663);
    let gsr2 = if let Some(tz) = tz_tap {
        let keep2 = crate::analog_mod::osc_mod_keep_alive(c, Some(tz), 1);
        if lv2 != 0 || sync != 0 || keep2 {
            0x0400
        } else {
            0x0800
        }
    } else {
        c.regs_mut().ar = if lv2 != 0 || sync != 0 {
            0x0400
        } else {
            0x0800
        };
        let _ = c.run_hook(crate::tzfm::addr::TMR1_GSR_WRITE);
        c.regs().ar
    };
    timer_write(0x208, gsr2);
    let (out2, ov2) = lv2.overflowing_add(0x3500);
    c.write_dm16_fast(0xF710, if ov2 { 0xFFFF } else { out2 });
}

/// Executes the verified mod-destination dispatcher (`0x16CE..=0x17C3`), firing the
/// `0x16D3` PC hook (`TzTap::dispatch`) identically to the DSP core.
#[inline]
fn run_mod_dispatch_16ce(c: &mut Core, dest: u16, ax0: u16, seq_ret: Option<u32>) {
    if dest == 0 || ax0 == 0 {
        return;
    }
    let (eff_dest, val) = if dest >= 69 {
        let target0 = 0x16D4u16.wrapping_add(dest);
        {
            let r = c.regs_mut();
            r.ar = dest;
            r.ax0 = ax0;
        }
        c.dag_mut().i[0] = target0;
        if let Some(ret) = seq_ret {
            c.push_pc_stack(ret);
        }
        let _ = c.run_hook(0x16D3);
        if seq_ret.is_some() {
            let _ = c.pop_pc_stack();
        }
        let target = c.dag().i[0];
        if target == 0x16D4 {
            return;
        }
        (target.wrapping_sub(0x16D4), c.regs().ax0)
    } else {
        (dest, ax0)
    };
    let base = c.read_dm16_fast(0xF812);
    let mut acc = |off: u16| {
        let a = off.wrapping_add(base);
        let cur = c.read_dm16_fast(a);
        c.write_dm16_fast(a, add_sat16(cur, val));
    };
    match eff_dest {
        0 | 69..=75 => {}
        5 => {
            for o in [1, 2, 3, 4] {
                acc(o);
            }
        }
        10 => {
            for o in [6, 7, 8, 9] {
                acc(o);
            }
        }
        15 => {
            for o in [0x0D, 0x0E] {
                acc(o);
            }
        }
        31 => {
            for o in [0x1C, 0x1D, 0x1E] {
                acc(o);
            }
        }
        35 => {
            for o in [0x20, 0x21, 0x22] {
                acc(o);
            }
        }
        42 => {
            for o in [0x26, 0x27, 0x28, 0x29] {
                acc(o);
            }
        }
        47 => {
            for o in [0x2B, 0x2C, 0x2D, 0x2E] {
                acc(o);
            }
        }
        51 => {
            for o in [0x30, 0x31, 0x32] {
                acc(o);
            }
        }
        55 => {
            for o in [0x34, 0x35, 0x36] {
                acc(o);
            }
        }
        59 => {
            for o in [0x38, 0x39, 0x3A] {
                acc(o);
            }
        }
        63 => {
            for o in [0x3C, 0x3D, 0x3E] {
                acc(o);
            }
        }
        1..=68 => acc(eff_dest),
        _ => {}
    }
}

/// Executes one verified mod-matrix slot (`0x166A..=0x16CD`), firing both `0x166F`
/// (`AnalogModTap`) and `0x16C6` (`TzTap::apply_mod_amt`).
#[inline]
fn run_mod_slot_166a(
    c: &mut Core,
    slot_addr: u16,
    slot_idx: usize,
    tz_tap: Option<&crate::tzfm::TzTap>,
) {
    let src = c.read_dm16_fast(slot_addr);
    if src == 0 {
        return;
    }
    let amt_addr = slot_addr.wrapping_add(1);
    let dst_addr = slot_addr.wrapping_add(2);
    let my0 = if src >= 23 {
        let target0 = 0x1670u16.wrapping_add(src.wrapping_shl(1));
        c.regs_mut().ar = src;
        {
            let d = c.dag_mut();
            d.i[5] = amt_addr;
            d.i[0] = target0;
        }
        let _ = c.run_hook(0x166F);
        if c.dag().i[0] == 0x16C1 {
            c.regs().my0
        } else {
            match src {
                23 => c.read_dm16_fast(0xF7D0),
                24 => c.read_dm16_fast(0xF7D2),
                _ => 0,
            }
        }
    } else {
        match src {
            0 => c.read_dm16_any(0x1AD7),
            1..=4 => {
                let s = c.read_dm16_fast(0xF6E2u16.wrapping_add(src));
                c.read_dm16_any(0x1AD7u16.wrapping_add(s))
            }
            5 => c.read_dm16_fast(0xF7BC),
            6 => c.read_dm16_fast(0xF7C0),
            7 => c.read_dm16_fast(0xF7C4),
            8 => c.read_dm16_fast(0xF7C8),
            9 => c.read_dm16_fast(0xF802),
            10 => c.read_dm16_fast(0xF807),
            11 => c.read_dm16_fast(0xF80C),
            12 => c.read_dm16_fast(0xF7FC),
            13 => c.read_dm16_fast(0xF7D7),
            14 => c.read_dm16_fast(0xF7A6).wrapping_sub(0x2000),
            15 => c.read_dm16_fast(0xF6EB).wrapping_shl(8),
            16 => c.read_dm16_fast(0xF6F3).wrapping_shl(8),
            17 => c.read_dm16_fast(0xF6F4).wrapping_shl(8),
            18 => c.read_dm16_fast(0xF6F5).wrapping_shl(8),
            19 => c.read_dm16_fast(0xF6EE).wrapping_shl(8),
            20 => {
                let mut ar = c
                    .read_dm16_fast(0xF6ED)
                    .wrapping_add(c.read_dm16_fast(0xF6F6));
                let ax1 = c.read_dm16_fast(0xF659);
                ar = ar.wrapping_add(ax1);
                let sub = if ax1 == 0 { 0x24 } else { 0x49 };
                ar = ar.wrapping_sub(sub);
                if (ar as i16) < 0 {
                    ar = 0;
                }
                while (ar as i16) >= 0x79 {
                    ar = ar.wrapping_sub(12);
                }
                ar.wrapping_shl(8)
            }
            21 => c.read_dm16_fast(0xF6FD).wrapping_shl(8),
            22 => c.read_dm16_fast(0xF7CD),
            _ => 0,
        }
    };
    let amt_idx = c.read_dm16_fast(amt_addr);
    let mx0 = c.read_dm16_any(0x1B3Cu16.wrapping_add(amt_idx));
    let (mx0_eff, my0_eff) = if let Some(tz) = tz_tap {
        let delta = tz.mod_amt(slot_idx);
        if delta == 0 {
            (mx0, my0)
        } else {
            let eff = (i32::from(mx0 as i16) + delta).clamp(-32767, 32767) as i16 as u16;
            (eff, my0)
        }
    } else {
        c.dag_mut().i[5] = dst_addr;
        {
            let r = c.regs_mut();
            r.mx0 = mx0;
            r.my0 = my0;
        }
        let _ = c.run_hook(0x16C6);
        let r = c.regs();
        (r.mx0, r.my0)
    };
    let ax0 = mr1(sat_mr(mul_ss(mx0_eff, my0_eff)));
    let dst = c.read_dm16_fast(dst_addr);
    run_mod_dispatch_16ce(c, dst, ax0, None);
}

#[inline]
fn run_lfo_phase(
    c: &mut Core,
    freq_mod_off: u16,
    amt_mod_off: u16,
    param_addr: u16,
    state_addr: u16,
) {
    let mod_base = c.read_dm16_fast(0xF813);
    let i4 = c.read_dm16_any(freq_mod_off.wrapping_add(mod_base));
    let i5 = c.read_dm16_any(amt_mod_off.wrapping_add(mod_base));
    c.regs_mut().ar = c.read_dm16_fast(param_addr);
    {
        let d = c.dag_mut();
        d.i[0] = param_addr.wrapping_add(1);
        d.i[4] = i4;
        d.i[5] = i5;
        d.i[6] = state_addr;
    }
    if let Some((ax0, dst)) = run_lfo_0c86(c) {
        run_mod_dispatch_16ce(c, dst, ax0, None);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn run_env_phase(
    c: &mut Core,
    att_off: u16,
    amt_off: u16,
    dec_off: u16,
    rel_off: u16,
    gate_addr: u16,
    state_addr: u16,
    param_addr: u16,
) {
    let mod_base = c.read_dm16_fast(0xF813);
    let i4 = c.read_dm16_any(att_off.wrapping_add(mod_base));
    let i5 = c.read_dm16_any(amt_off.wrapping_add(mod_base));
    c.write_dm16_fast(0xF810, c.read_dm16_any(dec_off.wrapping_add(mod_base)));
    c.write_dm16_fast(0xF811, c.read_dm16_any(rel_off.wrapping_add(mod_base)));
    let gate = c.read_dm16_fast(gate_addr);
    let fl = (c.read_dm16_fast(state_addr) & 0xFFDF) | gate;
    c.write_dm16_fast(state_addr, fl);
    c.regs_mut().ar = fl;
    {
        let d = c.dag_mut();
        d.i[0] = param_addr;
        d.i[4] = i4;
        d.i[5] = i5;
        d.i[6] = state_addr;
    }
    run_env_071d(c);
}

#[inline]
fn run_seq_row(c: &mut Core, val_addr: u16, dst_addr: u16, seq_ret: u32) {
    let ax0 = c.read_dm16_fast(val_addr).wrapping_shl(8);
    if ax0 != 0 {
        let dst = c.read_dm16_fast(dst_addr);
        run_mod_dispatch_16ce(c, dst, ax0, Some(seq_ret));
    }
}

#[inline]
fn run_smooth_ctrl(
    c: &mut Core,
    amt_addr: u16,
    raw_addr: u16,
    st_hi: u16,
    st_lo: u16,
    dst_addr: u16,
) {
    let my0 = c.read_dm16_any(0x1B3Cu16.wrapping_add(c.read_dm16_fast(amt_addr)));
    let mut ar = c.read_dm16_fast(raw_addr).wrapping_shl(8);
    if ar == 0x007F {
        ar = 0x7FFF;
    }
    let s_hi = c.read_dm16_fast(st_hi);
    let s_lo = c.read_dm16_fast(st_lo);
    let mut mr = mul_uu(s_lo, 0x7F80);
    mr >>= 16;
    mr = wrap40(mr + mul_su(s_hi, 0x7F80));
    mr = wrap40(mr + mul_ss(ar, 0x0080));
    let n_hi = mr1(mr);
    let n_lo = mr0(mr);
    c.write_dm16_fast(st_hi, n_hi);
    c.write_dm16_fast(st_lo, n_lo);
    let ax0 = mr1(mul_ss(n_hi, my0));
    let dst = c.read_dm16_fast(dst_addr);
    run_mod_dispatch_16ce(c, dst, ax0, None);
}

/// Executes one verified 12 kHz control phase (`0x0E0A`, `0x0E4E`, `0x0E93`, `0x0F40`)
/// directly in Rust, avoiding `Core::run_fast` and DSP JIT entry on steady-state frames.
pub fn run_12khz_phase<F>(
    state: &mut u8,
    c: &mut Core,
    phase_pc: u16,
    tz_tap: Option<&crate::tzfm::TzTap>,
    mut timer_write: F,
) -> PhaseOutcome
where
    F: FnMut(u16, u16),
{
    if !matches!(phase_pc, 0x0E0A | 0x0E4E | 0x0E93 | 0x0F40) {
        return PhaseOutcome::Fallback;
    }
    if *state == 0 {
        const CHECKS: [(usize, usize, u64); 12] = [
            (PHASE_0E0A_PC, PHASE_0E0A_LEN, PHASE_0E0A_HASH),
            (OSC12_1119_PC, OSC12_1119_LEN, OSC12_1119_HASH),
            (PITCH_1220_PC as usize, PITCH_1220_LEN, PITCH_1220_HASH),
            (OSCLVL_15EA_PC, OSCLVL_15EA_LEN, OSCLVL_15EA_HASH),
            (MOD_166A_PC, MOD_166A_LEN, MOD_166A_HASH),
            (LFO_0C86_PC as usize, LFO_0C86_LEN, LFO_0C86_HASH),
            (ENV_071D_PC as usize, ENV_071D_LEN, ENV_071D_HASH),
            (CV_151F_PC as usize, CV_151F_LEN, CV_151F_HASH),
            (CV_15CB_PC as usize, CV_15CB_LEN, CV_15CB_HASH),
            (CV_161D_PC as usize, CV_161D_LEN, CV_161D_HASH),
            (IDLE_0B03_PC, IDLE_0B03_LEN, IDLE_0B03_HASH),
            (IDLE_0B56_PC, IDLE_0B56_LEN, IDLE_0B56_HASH),
        ];
        let mem = c.mem();
        let ok = CHECKS
            .iter()
            .all(|&(pc, len, hash)| mem.get(pc..pc + len).is_some_and(|s| fnv1a_u32(s) == hash));
        *state = if ok { 1 } else { 2 };
    }
    if *state != 1 {
        return PhaseOutcome::Fallback;
    }

    match phase_pc {
        0x0E0A => {
            c.write_dm16_fast(0xF7A7, 0x0E4E);
            run_osc12_pitch(c, false, &mut timer_write);
            run_lfo_phase(c, 0x26, 0x2B, 0xF64A, 0xF7B9);
            run_env_phase(c, 0x34, 0x30, 0x38, 0x3C, 0xF6E8, 0xF801, 0xF634);
            run_seq_row(c, 0xF6E3, 0xF65A, 0x0E48);
            run_mod_slot_166a(c, 0xF677, 0, tz_tap);
        }
        0x0E4E => {
            c.write_dm16_fast(0xF7A7, 0x0E93);
            run_osc12_pitch(c, true, &mut timer_write);
            run_cv_151f(c);
            run_lfo_phase(c, 0x27, 0x2C, 0xF64E, 0xF7BD);
            run_env_phase(c, 0x35, 0x31, 0x39, 0x3D, 0xF6E9, 0xF806, 0xF63C);
            run_seq_row(c, 0xF6E4, 0xF65B, 0x0E8D);
            run_mod_slot_166a(c, 0xF67C, 1, tz_tap);
        }
        0x0E93 => {
            c.write_dm16_fast(0xF7A7, 0x0F40);
            run_osc_lvl_15ea(c, tz_tap, &mut timer_write);
            run_cv_15cb(c);
            run_lfo_phase(c, 0x28, 0x2D, 0xF68A, 0xF7C1);
            run_env_phase(c, 0x36, 0x32, 0x3A, 0x3E, 0xF6EA, 0xF80B, 0xF654);
            // Env 3 -> destination (`0x0EC9..=0x0EDE`)
            let mod_base = c.read_dm16_fast(0xF813);
            let amt = add_sat16(
                c.read_dm16_any(0x1B3Cu16.wrapping_add(c.read_dm16_fast(0xF652))),
                c.read_dm16_any(0x0032u16.wrapping_add(mod_base)),
            );
            let env3_out = mr1(sat_mr(mul_ss(c.read_dm16_fast(0xF80C), amt)));
            run_mod_dispatch_16ce(c, c.read_dm16_fast(0xF653), env3_out, None);
            // Mod wheel & Pressure smoothers
            run_smooth_ctrl(c, 0xF69E, 0xF6F4, 0xF7F6, 0xF7F7, 0xF69F);
            run_smooth_ctrl(c, 0xF6A0, 0xF6F5, 0xF7F8, 0xF7F9, 0xF6A1);
            run_seq_row(c, 0xF6E5, 0xF65C, 0x0F24);
            run_mod_slot_166a(c, 0xF67F, 2, tz_tap);
            if c.read_dm16_fast(0xF7A9) != 0 {
                return PhaseOutcome::Jump(0x0F29);
            }
        }
        0x0F40 => {
            c.write_dm16_fast(0xF7A7, 0x0E0A);
            run_cv_161d(c);
            run_lfo_phase(c, 0x29, 0x2E, 0xF68E, 0xF7C5);
            run_seq_row(c, 0xF6E6, 0xF65D, 0x0F5D);
            run_mod_slot_166a(c, 0xF682, 3, tz_tap);
            // Velocity -> destination + fixed env1/2/3 velocity (`0x0F62..=0x0F90`)
            let vel_sh = c.read_dm16_fast(0xF6EE).wrapping_shl(8);
            let vel_amt = c.read_dm16_any(0x1B3Cu16.wrapping_add(c.read_dm16_fast(0xF698)));
            run_mod_dispatch_16ce(
                c,
                c.read_dm16_fast(0xF699),
                mr1(mul_ss(vel_sh, vel_amt)),
                None,
            );
            for (p, dst) in [(0xF673u16, 0x0030u16), (0xF67B, 0x0031), (0xF693, 0x0032)] {
                let a = c.read_dm16_any(0x1AD7u16.wrapping_add(c.read_dm16_fast(p)));
                run_mod_dispatch_16ce(c, dst, mr1(mul_ss(vel_sh, a)), None);
            }
            // Breath & Foot smoothers
            run_smooth_ctrl(c, 0xF69A, 0xF6EB, 0xF7F4, 0xF7F5, 0xF69B);
            run_smooth_ctrl(c, 0xF69C, 0xF6F3, 0xF7F2, 0xF7F3, 0xF69D);
            // Swap mod double-buffer (`0x0FCD..=0x0FDC`) + `TzTap::swap` hook (`0x0FD9`)
            let (new_wr, new_rd) = if c.read_dm16_fast(0xF812) == 0xF814 {
                (0xF85F, 0xF814)
            } else {
                (0xF814, 0xF85F)
            };
            c.write_dm16_fast(0xF812, new_wr);
            c.write_dm16_fast(0xF813, new_rd);
            c.dag_mut().i[0] = new_wr;
            if let Some(tz) = tz_tap {
                tz.swap(c);
            } else {
                let _ = c.run_hook(0x0FD9);
            }
            let (dm, mem) = c.dm16_and_mem_mut();
            let base = usize::from(new_wr);
            dm[base..base + 0x4B].fill(0);
            mem[base..base + 0x4B].fill(0);
        }
        _ => unreachable!(),
    }

    // Rare tail checks (`0x0FDD..=0x0FFC`)
    let tail_flags = c.read_dm16_fast(0xF78E)
        | c.read_dm16_fast(0xF78D)
        | c.read_dm16_fast(0xF747)
        | c.read_dm16_fast(0xF73D)
        | c.read_dm16_fast(0xFAEC);
    if tail_flags != 0 {
        return PhaseOutcome::Jump(0x0FDD);
    }

    // Rare idle-entry checks (`0x0B03..=0x0B11` + `0x0B56..=0x0B58`)
    let idle_flags = c.read_dm16_fast(0xF7B2)
        | c.read_dm16_fast(0xF7A9)
        | c.read_dm16_fast(0xF7A8)
        | c.read_dm16_fast(0xF7AA)
        | c.read_dm16_fast(0xF7AB);
    if idle_flags != 0 {
        return PhaseOutcome::Call0B03;
    }

    PhaseOutcome::StayIdle0B80
}

/// Installs lean-mode clean-room FNV-1a verified DSP fast kernels on `core`.
///
/// When `hq_fx` is `Some`, the `0x0200` audio-frame hook is always installed so fallback
/// frames that execute outside `FastDsp`'s inline idle loop still advance the shared
/// [`HqFxState`] instead of dropping back to stock mono/hard-clipping FX for one sample.
pub fn install(
    core: &mut Core,
    math_osc: Option<&Arc<Mutex<MathOsc>>>,
    tz_tap: Option<&Arc<crate::tzfm::TzTap>>,
    hq_fx: Option<&Arc<Mutex<HqFxState>>>,
) {
    let lean = core.jit_lean();
    if !lean && hq_fx.is_none() {
        return;
    }

    // 0. Unified 48 kHz audio frame (`0x0200..=0x03AD`) when `MathOsc` or `HqFxState` is enabled
    if (lean && math_osc.is_some()) || hq_fx.is_some() {
        let st = AtomicU8::new(0);
        let math = math_osc.cloned();
        let tz = tz_tap.cloned();
        let hq = hq_fx.cloned();
        core.add_hook(
            AUDIO_0200_PC,
            Box::new(move |c: &mut Core| {
                let ms = c.eff_mstat();
                if ms & (Mstat::M_MODE | Mstat::SEC_REG | Mstat::SEC_DAG) != 0 {
                    return HookAction::Continue;
                }
                if !check_cached(&st, c, &AUDIO_0200_CHECKS) {
                    return HookAction::Continue;
                }
                let mut m_guard = math.as_ref().map(|m| m.lock().expect("math osc"));
                let mut hq_guard = hq.as_ref().map(|h| h.lock().expect("hq fx"));
                if let Some(cyc) = run_audio_0200_with(
                    c,
                    m_guard.as_deref_mut(),
                    tz.as_deref(),
                    hq_guard.as_deref_mut(),
                ) {
                    let ret = c.pop_pc_stack();
                    HookAction::Jump {
                        pc: ret,
                        cycles: cyc,
                    }
                } else {
                    HookAction::Continue
                }
            }),
        );
    }

    if !lean {
        return;
    }

    // 1. Stereo high-pass filter (`0x0886..=0x08FE`)
    {
        let st = AtomicU8::new(0);
        core.add_hook(
            HPF_0886_PC,
            Box::new(move |c: &mut Core| {
                let ms = c.eff_mstat();
                if ms & (Mstat::M_MODE | Mstat::SEC_REG | Mstat::SEC_DAG) != 0 {
                    return HookAction::Continue;
                }
                if !check_cached(
                    &st,
                    c,
                    &[
                        (HPF_0886_PC as usize, HPF_0886_LEN, HPF_0886_HASH),
                        (BIQUAD_093F_PC as usize, BIQUAD_093F_LEN, BIQUAD_093F_HASH),
                    ],
                ) {
                    return HookAction::Continue;
                }
                let cyc = run_hpf_0886(c);
                let ret = c.pop_pc_stack();
                HookAction::Jump {
                    pc: ret,
                    cycles: cyc,
                }
            }),
        );
    }

    // 2. Standalone double-precision biquad cascade (`0x093F..=0x0963`)
    {
        let st = AtomicU8::new(0);
        core.add_hook(
            BIQUAD_093F_PC,
            Box::new(move |c: &mut Core| {
                let ms = c.eff_mstat();
                let cntr = usize::from(c.cntr());
                if cntr == 0 || ms & (Mstat::M_MODE | Mstat::SEC_REG | Mstat::SEC_DAG) != 0 {
                    return HookAction::Continue;
                }
                if !check_cached(
                    &st,
                    c,
                    &[(BIQUAD_093F_PC as usize, BIQUAD_093F_LEN, BIQUAD_093F_HASH)],
                ) {
                    return HookAction::Continue;
                }
                run_biquad_093f(c, cntr);
                let ret = c.pop_pc_stack();
                HookAction::Jump {
                    pc: ret,
                    cycles: 16 + 26 * (cntr as u64),
                }
            }),
        );
    }

    // 3. 3-tap stereo delay engine (`0x056C..=0x05D7`)
    {
        let st = AtomicU8::new(0);
        core.add_hook(
            DELAY_056C_PC,
            Box::new(move |c: &mut Core| {
                let ms = c.eff_mstat();
                if ms & (Mstat::M_MODE | Mstat::SEC_REG | Mstat::SEC_DAG) != 0 {
                    return HookAction::Continue;
                }
                if !check_cached(
                    &st,
                    c,
                    &[
                        (DELAY_056C_PC as usize, DELAY_056C_LEN, DELAY_056C_HASH),
                        (
                            DELAY_TAP_05D8_PC as usize,
                            DELAY_TAP_05D8_LEN,
                            DELAY_TAP_05D8_HASH,
                        ),
                    ],
                ) {
                    return HookAction::Continue;
                }
                let cyc = run_delay_056c(c);
                let ret = c.pop_pc_stack();
                HookAction::Jump {
                    pc: ret,
                    cycles: cyc,
                }
            }),
        );
    }

    // 4. Dead stock Osc 3 & Osc 4 wavetable synthesis skip when `MathOsc` replaces them
    if math_osc.is_some() {
        let st3 = AtomicU8::new(0);
        core.add_hook(
            OSC3_WT_1061_PC,
            Box::new(move |c: &mut Core| {
                if !check_cached(
                    &st3,
                    c,
                    &[(
                        OSC3_WT_1061_PC as usize,
                        OSC3_WT_1061_LEN,
                        OSC3_WT_1061_HASH,
                    )],
                ) {
                    return HookAction::Continue;
                }
                HookAction::Jump {
                    pc: 0x109D,
                    cycles: 60,
                }
            }),
        );
        let st4 = AtomicU8::new(0);
        core.add_hook(
            OSC4_WT_10DB_PC,
            Box::new(move |c: &mut Core| {
                if !check_cached(
                    &st4,
                    c,
                    &[(
                        OSC4_WT_10DB_PC as usize,
                        OSC4_WT_10DB_LEN,
                        OSC4_WT_10DB_HASH,
                    )],
                ) {
                    return HookAction::Continue;
                }
                let ret = c.pop_pc_stack();
                HookAction::Jump {
                    pc: ret,
                    cycles: 66,
                }
            }),
        );
    }

    // 5. 12 kHz LFO engine (`0x0C86..=0x0D24`)
    {
        let st = AtomicU8::new(0);
        core.add_hook(
            LFO_0C86_PC,
            Box::new(move |c: &mut Core| {
                let ms = c.eff_mstat();
                if ms & (Mstat::M_MODE | Mstat::SEC_REG | Mstat::SEC_DAG) != 0 {
                    return HookAction::Continue;
                }
                if !check_cached(
                    &st,
                    c,
                    &[(LFO_0C86_PC as usize, LFO_0C86_LEN, LFO_0C86_HASH)],
                ) {
                    return HookAction::Continue;
                }
                if let Some((ax0, dst)) = run_lfo_0c86(c) {
                    {
                        let r = c.regs_mut();
                        r.ax0 = ax0;
                        r.ar = dst;
                    }
                    {
                        let d = c.dag_mut();
                        d.m[0] = dst;
                        d.i[0] = 0x16D4;
                    }
                    HookAction::Jump {
                        pc: 0x16CE,
                        cycles: 12,
                    }
                } else {
                    let ret = c.pop_pc_stack();
                    HookAction::Jump {
                        pc: ret,
                        cycles: 12,
                    }
                }
            }),
        );
    }

    // 6. 12 kHz ADSR envelope engine (`0x071D..=0x0866`)
    {
        let st = AtomicU8::new(0);
        core.add_hook(
            ENV_071D_PC,
            Box::new(move |c: &mut Core| {
                let ms = c.eff_mstat();
                if ms & (Mstat::M_MODE | Mstat::SEC_REG | Mstat::SEC_DAG) != 0 {
                    return HookAction::Continue;
                }
                if !check_cached(
                    &st,
                    c,
                    &[(ENV_071D_PC as usize, ENV_071D_LEN, ENV_071D_HASH)],
                ) {
                    return HookAction::Continue;
                }
                run_env_071d(c);
                let ret = c.pop_pc_stack();
                HookAction::Jump {
                    pc: ret,
                    cycles: 12,
                }
            }),
        );
    }

    // 7. 12 kHz Filter cutoff CV (`0x151F..=0x15CA`)
    {
        let st = AtomicU8::new(0);
        core.add_hook(
            CV_151F_PC,
            Box::new(move |c: &mut Core| {
                let ms = c.eff_mstat();
                if ms & (Mstat::M_MODE | Mstat::SEC_REG | Mstat::SEC_DAG) != 0 {
                    return HookAction::Continue;
                }
                if !check_cached(&st, c, &[(CV_151F_PC as usize, CV_151F_LEN, CV_151F_HASH)]) {
                    return HookAction::Continue;
                }
                run_cv_151f(c);
                let ret = c.pop_pc_stack();
                HookAction::Jump {
                    pc: ret,
                    cycles: 12,
                }
            }),
        );
    }

    // 8. 12 kHz VCA CV (`0x15CB..=0x15E9`)
    {
        let st = AtomicU8::new(0);
        core.add_hook(
            CV_15CB_PC,
            Box::new(move |c: &mut Core| {
                let ms = c.eff_mstat();
                if ms & (Mstat::M_MODE | Mstat::SEC_REG | Mstat::SEC_DAG) != 0 {
                    return HookAction::Continue;
                }
                if !check_cached(&st, c, &[(CV_15CB_PC as usize, CV_15CB_LEN, CV_15CB_HASH)]) {
                    return HookAction::Continue;
                }
                run_cv_15cb(c);
                let ret = c.pop_pc_stack();
                HookAction::Jump { pc: ret, cycles: 8 }
            }),
        );
    }

    // 9. 12 kHz Osc 1/2 shape & resonance CV (`0x161D..=0x1669`)
    {
        let st = AtomicU8::new(0);
        core.add_hook(
            CV_161D_PC,
            Box::new(move |c: &mut Core| {
                let ms = c.eff_mstat();
                if ms & (Mstat::M_MODE | Mstat::SEC_REG | Mstat::SEC_DAG) != 0 {
                    return HookAction::Continue;
                }
                if !check_cached(&st, c, &[(CV_161D_PC as usize, CV_161D_LEN, CV_161D_HASH)]) {
                    return HookAction::Continue;
                }
                run_cv_161d(c);
                let ret = c.pop_pc_stack();
                HookAction::Jump {
                    pc: ret,
                    cycles: 10,
                }
            }),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rom(Vec<u8>);
    impl adsp2191::Board for Rom {
        fn ext_read(&mut self, _space: adsp2191::Space, addr: u32) -> u16 {
            u16::from(self.0.get(addr as usize).copied().unwrap_or(0xFF))
        }
    }

    #[test]
    fn hpf_0886_matches_interpreter_bit_for_bit() {
        let Some(syx) = bluebox_os::locate::read_private("dsp.syx") else {
            return;
        };
        let image = bluebox_os::DspOs::parse(&syx).unwrap().image;
        let mut chip_ref = adsp2191::Chip::new(Rom(image.clone()), adsp2191::ChipConfig::default());
        chip_ref.boot().unwrap();
        let mut chip_fast = adsp2191::Chip::new(Rom(image), adsp2191::ChipConfig::default());
        chip_fast.boot().unwrap();
        chip_fast.core.set_jit_lean(true);
        install(&mut chip_fast.core, None, None, None);

        for ch in [&mut chip_ref, &mut chip_fast] {
            ch.core.write_dm16_fast(0xF749, 0xF74A);
            ch.core.write_dm16_fast(0xF756, 0xF757);
            ch.core.write_dm16_fast(0xF813, 0xF814);
            ch.core.dag_mut().m[1] = 1;
            ch.core.dag_mut().m[5] = 1;
        }

        for step in 0..50i32 {
            let xl = ((step.wrapping_mul(12345)) ^ 0x5555) as i16 as u16;
            let xr = ((-step.wrapping_mul(23456)) ^ 0x3333) as i16 as u16;
            for ch in [&mut chip_ref, &mut chip_fast] {
                ch.core.write_dm16_fast(0xF610, xl);
                ch.core.write_dm16_fast(0xF611, 0);
                ch.core.write_dm16_fast(0xF614, xr);
                ch.core.write_dm16_fast(0xF615, 0);
                ch.core.regs_mut().ar = 1;
                ch.core.dag_mut().i[3] = 0xF610;
                ch.core.push_pc_stack(0x0227);
                ch.core.set_pc_fast(0x0886);
            }
            while chip_ref.core.pc() != 0x0227 {
                chip_ref.step();
            }
            let _ = chip_fast.core.run_hook(0x0886);
            assert_eq!(
                chip_ref.core.read_dm16_fast(0xF610),
                chip_fast.core.read_dm16_fast(0xF610),
                "L mismatch at step {step}"
            );
            assert_eq!(
                chip_ref.core.read_dm16_fast(0xF614),
                chip_fast.core.read_dm16_fast(0xF614),
                "R mismatch at step {step}"
            );
        }
    }

    #[test]
    fn phases_12khz_match_interpreter_bit_for_bit() {
        let Some(syx) = bluebox_os::locate::read_private("dsp.syx") else {
            return;
        };
        let image = bluebox_os::DspOs::parse(&syx).unwrap().image;
        let mut chip_ref = adsp2191::Chip::new(Rom(image.clone()), adsp2191::ChipConfig::default());
        chip_ref.boot().unwrap();
        let mut chip_fast = adsp2191::Chip::new(Rom(image), adsp2191::ChipConfig::default());
        chip_fast.boot().unwrap();

        // Populate realistic synth state: notes, LFOs (synced + unsynced), envs, seqs, mod slots, smoothers
        for ch in [&mut chip_ref, &mut chip_fast] {
            let c = &mut ch.core;
            c.dag_mut().m[1] = 1;
            c.dag_mut().m[5] = 1;
            c.write_dm16_fast(0xF812, 0xF814);
            c.write_dm16_fast(0xF813, 0xF85F);
            c.write_dm16_fast(0xF7A7, 0x0E0A);
            c.write_dm16_fast(0xF6F1, 120); // BPM
            c.write_dm16_fast(0xF6F2, 4); // clock div
            c.write_dm16_fast(0xF6ED, 60); // note 1
            c.write_dm16_fast(0xF6F8, 64); // note 2
            c.write_dm16_fast(0xF6EE, 100); // velocity
            c.write_dm16_fast(0xF622, 24); // osc1 freq
            c.write_dm16_fast(0xF623, 50); // osc1 fine
            c.write_dm16_fast(0xF624, 50); // osc1 shape (pulse)
            c.write_dm16_fast(0xF625, 80); // osc1 level
            c.write_dm16_fast(0xF626, 36); // osc2 freq
            c.write_dm16_fast(0xF627, 55); // osc2 fine
            c.write_dm16_fast(0xF628, 2); // osc2 shape (saw+tri)
            c.write_dm16_fast(0xF629, 90); // osc2 level
            c.write_dm16_fast(0xF632, 60); // filter cutoff
            c.write_dm16_fast(0xF633, 120); // filter env
            c.write_dm16_fast(0xF638, 40); // filter res
            c.write_dm16_fast(0xF63A, 20); // vca level
            c.write_dm16_fast(0xF63B, 90); // vca env
            c.write_dm16_fast(0xF64A, 40); // lfo1 freq (unsynced)
            c.write_dm16_fast(0xF64B, 0); // tri
            c.write_dm16_fast(0xF64C, 60); // amt
            c.write_dm16_fast(0xF64D, 20); // dst
            c.write_dm16_fast(0xF64E, 156); // lfo2 freq (synced)
            c.write_dm16_fast(0xF64F, 3); // square
            c.write_dm16_fast(0xF650, 40); // amt
            c.write_dm16_fast(0xF651, 16); // dst
            c.write_dm16_fast(0xF6E8, 0x20); // env1 gate on
            c.write_dm16_fast(0xF6E9, 0x20); // env2 gate on
            c.write_dm16_fast(0xF6EA, 0x20); // env3 gate on
            c.write_dm16_fast(0xF652, 130); // env3 amt
            c.write_dm16_fast(0xF653, 14); // env3 dst
            c.write_dm16_fast(0xF6E3, 64); // seq1 val
            c.write_dm16_fast(0xF65A, 1); // seq1 dst
            c.write_dm16_fast(0xF677, 19); // mod1 src = velocity
            c.write_dm16_fast(0xF678, 150); // mod1 amt
            c.write_dm16_fast(0xF679, 5); // mod1 dst = osc all freq
            c.write_dm16_fast(0xF6F4, 90); // mod wheel
            c.write_dm16_fast(0xF69E, 140); // mw amt
            c.write_dm16_fast(0xF69F, 21); // mw dst
            c.write_dm16_fast(0xF698, 140); // vel amt
            c.write_dm16_fast(0xF699, 20); // vel dst
            c.write_dm16_fast(0xF7A6, 0x2000); // center pitch bend
            c.write_dm16_fast(0xF668, 2); // bend range
            for k in 0..128u16 {
                c.write_dm16_fast(0xF9AA + k, 0x1000 + k * 64);
                c.write_dm16_fast(0xFA2A + k, 0x1000 + k * 64);
            }
            for k in 0..16u16 {
                c.write_dm16_fast(0xF715 + k, 0x7000 - k * 256);
                c.write_dm16_fast(0xF721 + k, 0x7000 - k * 256);
            }
            c.write_dm16_fast(0xF742, 0x4000);
            c.write_dm16_fast(0xF743, 0x4000);
        }

        let mut phase_state = 0u8;
        for step in 0..16 {
            let phase = chip_ref.core.read_dm16_fast(0xF7A7);
            assert_eq!(phase, chip_fast.core.read_dm16_fast(0xF7A7));
            chip_ref.core.set_pc_fast(u32::from(phase));
            while chip_ref.core.pc() != 0x0FDD {
                chip_ref.step();
            }
            let mut wr = Vec::new();
            let outcome = run_12khz_phase(
                &mut phase_state,
                &mut chip_fast.core,
                phase,
                None,
                |a, v| {
                    wr.push((a, v));
                },
            );
            assert_eq!(outcome, PhaseOutcome::StayIdle0B80);
            // Compare all CV outputs, mod buffers, LFO/Env states, osc periods, and flags
            for &(lo, hi, label) in &[
                (0xF705u16, 0xF714u16, "CV_DACs"),
                (0xF739, 0xF741, "Filter_slew"),
                (0xF791, 0xF7A7, "Osc12_state"),
                (0xF7B7, 0xF7C9, "LFO_state"),
                (0xF7F2, 0xF8AB, "Smooth_Env_ModBuf"),
            ] {
                for a in lo..=hi {
                    assert_eq!(
                        chip_ref.core.read_dm16_fast(a),
                        chip_fast.core.read_dm16_fast(a),
                        "step {step} phase {phase:#06x} {label} DM({a:#06x}) mismatch"
                    );
                }
            }
        }
    }

    #[test]
    fn audio_0200_dist_grunge_stock_matches_interpreter_bit_for_bit() {
        let Some(syx) = bluebox_os::locate::read_private("dsp.syx") else {
            return;
        };
        let image = bluebox_os::DspOs::parse(&syx).unwrap().image;

        // Test matrix covering:
        //  - Output Distortion: off (0), gate-only (1), mild (2), medium (35), max (99)
        //  - Grunge: off (0) and on (1)
        //  - Delay: all levels 0 (short-circuit), tap 2 only, all 3 taps + feedback
        //  - Tuned Feedback: fb_lv == 0 (short-circuit) and active
        //  - Stock Osc 3/4 wavetable + FM + RM
        let scenarios: [(&str, u16, u16, [u16; 4], u16); 6] = [
            ("stock_clean_delay_shortcircuit", 0, 0, [0, 0, 0, 0], 0),
            ("dist_gate_only_1", 1, 0, [0, 0, 0, 0], 50),
            ("dist_35_and_single_tap_delay", 35, 0, [0, 60, 0, 40], 45),
            ("dist_99_and_full_delay", 99, 0, [70, 50, 40, 65], 80),
            (
                "grunge_on_with_feedback_and_delay",
                0,
                1,
                [60, 40, 30, 50],
                90,
            ),
            ("dist_50_and_grunge_on", 50, 1, [50, 0, 50, 40], 75),
        ];

        for (label, dist, grunge, [dl1, dl2, dl3, dfb], fb_lvl) in scenarios {
            let mut chip_ref =
                adsp2191::Chip::new(Rom(image.clone()), adsp2191::ChipConfig::default());
            chip_ref.boot().unwrap();
            let mut chip_fast =
                adsp2191::Chip::new(Rom(image.clone()), adsp2191::ChipConfig::default());
            chip_fast.boot().unwrap();

            for ch in [&mut chip_ref, &mut chip_fast] {
                let c = &mut ch.core;
                c.dag_mut().m[1] = 1;
                c.dag_mut().m[5] = 1;
                c.write_dm16_fast(0xF813, 0xF814);
                c.write_dm16_fast(0xF749, 0xF74A);
                c.write_dm16_fast(0xF756, 0xF757);
                c.write_dm16_fast(0xF76D, 0xF76E);
                c.write_dm16_fast(0xF776, 0xF777);
                c.write_dm16_fast(0xF782, 0x2E00);
                c.write_dm16_fast(0xF7C9, 0xEA00);
                c.write_dm16_fast(0xF7CB, 0xF000);
                c.write_dm16_fast(0xF640, 3); // center pan
                c.write_dm16_fast(0xF676, 10); // HPF active
                c.write_dm16_fast(0xF689, dist);
                c.write_dm16_fast(0xF644, grunge);
                c.write_dm16_fast(0xF642, 24); // feedback freq
                c.write_dm16_fast(0xF643, fb_lvl);
                c.write_dm16_fast(0xF645, 20); // delay time 1
                c.write_dm16_fast(0xF685, 45); // delay time 2
                c.write_dm16_fast(0xF687, 70); // delay time 3
                c.write_dm16_fast(0xF646, dl1);
                c.write_dm16_fast(0xF686, dl2);
                c.write_dm16_fast(0xF688, dl3);
                c.write_dm16_fast(0xF647, dfb);
                c.write_dm16_fast(0xF648, 30); // delay -> fb
                c.write_dm16_fast(0xF65E, 25); // noise level
                c.write_dm16_fast(0xF62A, 48); // osc3 freq
                c.write_dm16_fast(0xF6FA, 60); // osc3 note
                c.write_dm16_fast(0xF62D, 85); // osc3 level
                c.write_dm16_fast(0xF66B, 25); // osc3 FM
                c.write_dm16_fast(0xF66D, 40); // osc3 RM
                c.write_dm16_fast(0xF62E, 55); // osc4 freq
                c.write_dm16_fast(0xF6FC, 64); // osc4 note
                c.write_dm16_fast(0xF631, 80); // osc4 level
                c.write_dm16_fast(0xF66F, 20); // osc4 FM
                c.write_dm16_fast(0xF671, 35); // osc4 RM
                c.write_dm16_fast(0xF7A6, 0x2000); // center bend
                c.write_dm16_fast(0xF668, 2);
                c.write_dm16_fast(0xF7CD, 0x1234);
                c.write_dm16_fast(0xF7CE, 0x5678);
                // Populate non-trivial stock Osc 3/4 wavetables (saw & triangle)
                for k in 0..128u16 {
                    let saw = ((i32::from(k) * 512) - 32768) as i16 as u16;
                    let tri = if k < 64 {
                        ((i32::from(k) * 1024) - 32768) as i16 as u16
                    } else {
                        (32767 - i32::from(k - 64) * 1024) as i16 as u16
                    };
                    c.write_dm16_fast(0xFAED + k, saw);
                    c.write_dm16_fast(0xFB6D + k, tri);
                }
            }

            let mut state = 0u8;
            for step in 0..120i32 {
                // Sweep from loud -> quiet -> loud so the distortion noise gate exercises
                // open, hold, and threshold states.
                let (xl, xr) = if (50..85).contains(&step) {
                    (0x0010u16, 0xFFF0u16)
                } else {
                    (
                        ((step.wrapping_mul(7919)) ^ 0x4A21) as i16 as u16,
                        ((-step.wrapping_mul(6133)) ^ 0x2B19) as i16 as u16,
                    )
                };
                for ch in [&mut chip_ref, &mut chip_fast] {
                    ch.core.write_dm16_fast(0xF618, xl);
                    ch.core.write_dm16_fast(0xF61C, xr);
                }
                chip_ref.core.push_pc_stack(0x0E08);
                chip_ref.core.set_pc_fast(0x0200);
                while chip_ref.core.pc() != 0x0E08 {
                    chip_ref.step();
                }
                let cyc = run_audio_0200_direct(&mut state, &mut chip_fast.core, None, None, None);
                assert!(cyc.is_some(), "{label}: direct kernel returned None");
                for a in 0xF610..=0xF617u16 {
                    assert_eq!(
                        chip_ref.core.read_dm16_fast(a),
                        chip_fast.core.read_dm16_fast(a),
                        "{label} step {step} DM({a:#06x}) mismatch"
                    );
                }
                for a in [0xF782u16, 0xF783, 0xF7D0, 0xF7D2, 0xF7EC, 0xF7F0] {
                    assert_eq!(
                        chip_ref.core.read_dm16_fast(a),
                        chip_fast.core.read_dm16_fast(a),
                        "{label} step {step} state DM({a:#06x}) mismatch"
                    );
                }
            }
        }
    }

    #[test]
    fn hq_fx_fractional_feedback_cubic_delay_and_adaa_distortion_work() {
        let mut hq = HqFxState::new();
        // 1. Fractional Tuned Feedback tracks exact fractional sample delay (< 0.05 cent)
        let f0 = 1000.0f64;
        let fs = 48_000.0f64;
        for n in 0..256 {
            let v = (std::f64::consts::TAU * f0 * f64::from(n) / fs).det_sin() as f32;
            hq.fb_push(v, -v);
        }
        let target_delay = 37.35f64;
        let [gl, gr] = hq.fb_read_frac(target_delay);
        let want = (std::f64::consts::TAU * f0 * (256.0 - target_delay) / fs).det_sin() as f32;
        assert!(
            (gl - want).abs() < 2e-3 && (gr + want).abs() < 2e-3,
            "fractional fb mismatch: got ({gl}, {gr}) vs ({want}, {})",
            -want
        );

        // 2. HQ ADAA Distortion suppresses 48 kHz foldback aliasing vs hard clipping
        let n = 4096usize;
        let f_test = 1237.0f64;
        let drive = 12.0f64;
        let mut stock_sig = Vec::with_capacity(n);
        let mut hq_sig = Vec::with_capacity(n);
        for i in 0..n + 64 {
            let x = 0.8 * (std::f64::consts::TAU * f_test * (i as f64) / fs).det_sin();
            let y_hq = hq.process_dist(0, x, drive);
            if i >= 64 {
                stock_sig.push((drive * x).clamp(-1.0, 1.0));
                hq_sig.push(y_hq);
            }
        }
        // Check RMS energy at an aliased non-harmonic frequency (e.g. 5*f0 folded or in-band
        // Goertzel probe at 6500 Hz, far from any harmonic k*1237 Hz).
        let goertzel = |sig: &[f64], freq: f64| -> f64 {
            let w = std::f64::consts::TAU * freq / fs;
            let (mut re, mut im) = (0.0, 0.0);
            for (k, &v) in sig.iter().enumerate() {
                let win = 0.35875
                    - 0.48829 * (std::f64::consts::TAU * k as f64 / n as f64).det_cos()
                    + 0.14128 * (2.0 * std::f64::consts::TAU * k as f64 / n as f64).det_cos()
                    - 0.01168 * (3.0 * std::f64::consts::TAU * k as f64 / n as f64).det_cos();
                let (s, c) = (w * k as f64).det_sin_cos();
                re += v * win * c;
                im -= v * win * s;
            }
            20.0 * (re.det_hypot(im) / n as f64).max(1e-12).det_log10()
        };
        // 39*1237 = 48243 -> aliases to 243 Hz; 41*1237 = 50717 -> aliases to 2717 Hz!
        let alias_f = 41.0 * f_test - fs;
        let a_stock = goertzel(&stock_sig, alias_f);
        let a_hq = goertzel(&hq_sig, alias_f);
        assert!(
            a_hq < a_stock - 25.0,
            "HQ ADAA distortion must suppress foldback alias by >25 dB: stock={a_stock:.1} dB vs hq={a_hq:.1} dB"
        );
    }
}
