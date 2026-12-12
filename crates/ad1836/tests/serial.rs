//! Serial-port timing and slot mapping in every mode, against hand-computed edge
//! positions (MCLK half periods from the first frame start).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]

use ad1836::{Ad1836, AnalogParams, Config, ControlWord, Oversampling, Pins, Reg};

/// `[1L, 1R, 2L, 2R]`: MSB+LSB, two MSBs, two LSBs, MSB−1.
const ADC: [i32; 4] = [
    0x80_0001u32 as i32,
    0xC0_0000u32 as i32,
    0x00_0003,
    0x40_0000,
];

fn codec() -> Ad1836 {
    let mut c = Ad1836::new(Config {
        init_mclks: 0,
        oversampling: Oversampling::X2,
        analog: AnalogParams::ideal(),
        ..Config::default()
    });
    c.force_adc_words(Some(ADC.map(|w| (w << 8) >> 8)));
    c
}

fn write(c: &mut Ad1836, reg: Reg, v: u16) {
    c.spi_transfer(ControlWord::write(reg, v).encode());
}

/// Pin snapshots after each of `edges` steps.
fn trace(c: &mut Ad1836, edges: usize) -> Vec<Pins> {
    (0..edges)
        .map(|_| {
            c.step();
            c.pins
        })
        .collect()
}

/// Edge indices where `f` goes high / low.
fn transitions(t: &[Pins], f: impl Fn(&Pins) -> bool) -> (Vec<usize>, Vec<usize>) {
    let mut prev = false;
    let (mut up, mut down) = (Vec::new(), Vec::new());
    for (i, p) in t.iter().enumerate() {
        let v = f(p);
        if v && !prev {
            up.push(i);
        }
        if !v && prev {
            down.push(i);
        }
        prev = v;
    }
    (up, down)
}

/// `(ALRCLK, ASDATA1, ASDATA2)` at each sampling edge (rising ABCLK, or falling in TDM).
fn sample(t: &[Pins], falling: bool) -> Vec<(bool, bool, bool)> {
    let (up, down) = transitions(t, |p| p.abclk);
    let at = if falling { down } else { up };
    at.into_iter()
        .map(|i| (t[i].alrclk, t[i].asdata[0], t[i].asdata[1]))
        .collect()
}

fn ones(bits: &[(bool, bool, bool)], f: impl Fn(&(bool, bool, bool)) -> bool) -> Vec<usize> {
    bits.iter()
        .enumerate()
        .filter(|(_, b)| f(b))
        .map(|(i, _)| i)
        .collect()
}

struct Expect {
    sout: u16,
    width: u16,
    bits: usize,
    lr_high: Vec<usize>,
    d1: Vec<usize>,
    d2: Vec<usize>,
}

fn check(e: &Expect, clock: u16) {
    let mut c = codec();
    write(&mut c, Reg::AdcCtrl3, clock << 6);
    write(&mut c, Reg::AdcCtrl2, e.sout << 6 | e.width << 4);
    let k = [1usize, 2, 3][usize::from(clock)];
    let frame = 512 * k;
    let t = trace(&mut c, frame + 1);
    let tdm = e.sout == 6;
    let bits = sample(&t[..frame], tdm);
    assert_eq!(bits.len(), e.bits, "mode {} clock {clock}", e.sout);
    assert_eq!(ones(&bits, |b| b.0), e.lr_high, "LRCLK, mode {}", e.sout);
    assert_eq!(ones(&bits, |b| b.1), e.d1, "ASDATA1, mode {}", e.sout);
    assert_eq!(ones(&bits, |b| b.2), e.d2, "ASDATA2, mode {}", e.sout);

    // BCLK edges: a bit lasts 512/bits ticks of `k` MCLK edges.
    let t_bit = 512 / e.bits * k;
    let (up, down) = transitions(&t[..frame], |p| p.abclk);
    let (first_up, first_down) = if tdm {
        (0, t_bit / 2)
    } else {
        (t_bit / 2, t_bit)
    };
    assert_eq!(up[0], first_up);
    assert_eq!(down[0], first_down);
    assert!(up.windows(2).all(|w| w[1] - w[0] == t_bit), "BCLK period");
    // The frame repeats: the edge after the frame starts the next one.
    if tdm {
        assert!(t[frame].abclk, "next frame starts with a rising BCLK");
        let (fs_up, fs_down) = transitions(&t, |p| p.alrclk);
        assert_eq!(fs_up, vec![frame - t_bit]);
        assert_eq!(fs_down, vec![frame]);
    }
}

fn range(a: usize, b: usize) -> Vec<usize> {
    (a..b).collect()
}

#[test]
fn i2s() {
    let e = Expect {
        sout: 0,
        width: 0,
        bits: 64,
        lr_high: range(32, 64),
        d1: vec![1, 24, 33, 34],
        d2: vec![23, 24, 34],
    };
    for clock in 0..3 {
        check(&e, clock);
    }
}

#[test]
fn left_justified() {
    let e = Expect {
        sout: 3,
        width: 0,
        bits: 64,
        lr_high: range(0, 32),
        d1: vec![0, 23, 32, 33],
        d2: vec![22, 23, 33],
    };
    for clock in 0..3 {
        check(&e, clock);
    }
}

#[test]
fn right_justified_24_and_16() {
    check(
        &Expect {
            sout: 1,
            width: 0,
            bits: 64,
            lr_high: range(0, 32),
            d1: vec![8, 31, 40, 41],
            d2: vec![30, 31, 41],
        },
        0,
    );
    // 16 bits: the top 16 bits of each word end at the LRCLK edge.
    check(
        &Expect {
            sout: 1,
            width: 2,
            bits: 64,
            lr_high: range(0, 32),
            d1: vec![16, 48, 49],
            d2: vec![49],
        },
        1,
    );
}

#[test]
fn dsp_mode() {
    check(
        &Expect {
            sout: 2,
            width: 0,
            bits: 64,
            lr_high: vec![0, 32],
            d1: vec![1, 24, 33, 34],
            d2: vec![23, 24, 34],
        },
        2,
    );
}

#[test]
fn twenty_bit_words_are_truncated() {
    check(
        &Expect {
            sout: 0,
            width: 1,
            bits: 64,
            lr_high: range(32, 64),
            d1: vec![1, 33, 34],
            d2: vec![34],
        },
        0,
    );
}

#[test]
fn packed_128() {
    check(
        &Expect {
            sout: 5,
            width: 0,
            bits: 128,
            lr_high: range(0, 64),
            d1: vec![0, 23, 54, 55, 64, 65, 97],
            d2: vec![],
        },
        0,
    );
}

#[test]
fn packed_256() {
    check(
        &Expect {
            sout: 4,
            width: 0,
            bits: 256,
            lr_high: range(128, 256),
            d1: vec![1, 24, 55, 56, 129, 130, 162],
            d2: vec![],
        },
        1,
    );
}

#[test]
fn packed_aux_tdm() {
    for clock in 0..3 {
        check(
            &Expect {
                sout: 6,
                width: 0,
                bits: 256,
                lr_high: vec![255],
                d1: vec![0, 23, 54, 55, 128, 129, 161],
                d2: vec![],
            },
            clock,
        );
    }
}

#[test]
fn i2s_at_96k_halves_the_frame() {
    let mut c = codec();
    write(&mut c, Reg::AdcCtrl1, 1 << 6);
    let t = trace(&mut c, 256);
    let bits = sample(&t, false);
    assert_eq!(bits.len(), 64);
    assert_eq!(ones(&bits, |b| b.0), range(32, 64));
    assert_eq!(ones(&bits, |b| b.1), vec![1, 24, 33, 34]);
    // Forced words bypass the converter, so ASDATA2 still carries them.
    assert_eq!(ones(&bits, |b| b.2), vec![23, 24, 34]);
    let (up, _) = transitions(&t, |p| p.abclk);
    assert_eq!(&up[..3], &[2, 6, 10]);
}

#[test]
fn port_idles_during_initialisation() {
    let mut c = Ad1836::new(Config {
        oversampling: Oversampling::X2,
        ..Config::default()
    });
    let t = trace(&mut c, 9000 + 8);
    let (up, _) = transitions(&t, |p| p.abclk);
    // 4500 MCLKs = 9000 edges, then the first rising BCLK half a bit (4 edges) later.
    assert_eq!(up, vec![9004]);
}

/// Words received by the DAC: `[1L, 1R, 2L, 2R, 3L, 3R]`.
const DAC: [u32; 6] = [
    0x12_3456, 0xFE_DCBA, 0x80_0001, 0x7F_FFFF, 0x00_0F0F, 0xA5_A5A5,
];

/// Bit `b` of a frame as an external DAC-port master drives it: `(DLRCLK, DSDATA1–3)`.
fn dac_bit(mode: u16, w: u32, b: usize) -> (bool, [bool; 3]) {
    let bit = |word: u32, i: Option<usize>, n: u32| {
        i.is_some_and(|i| i < n as usize && (word >> (23 - i)) & 1 != 0)
    };
    match mode {
        5 => {
            // Packed 128: 20-bit slots, LJ.
            let (right, k) = (b >= 64, b % 64);
            let (slot, i) = (k / 20, k % 20);
            let d = slot < 3 && bit(DAC[2 * slot + usize::from(right)], Some(i), w.min(20));
            (!right, [d, false, false])
        }
        4 => {
            let (right, k) = (b >= 128, b % 128);
            let d = k.checked_sub(1).is_some_and(|q| {
                let slot = q / 32;
                slot < 3 && bit(DAC[2 * slot + usize::from(right)], Some(q % 32), w)
            });
            (right, [d, false, false])
        }
        _ => {
            let (right, k) = (b >= 32, b % 32);
            let (lr, i) = match mode {
                1 => (!right, k.checked_sub(32 - w as usize)),
                2 => (k == 0, k.checked_sub(1)),
                3 => (!right, Some(k)),
                _ => (right, k.checked_sub(1)),
            };
            let d = core::array::from_fn(|j| bit(DAC[2 * j + usize::from(right)], i, w));
            (lr, d)
        }
    }
}

fn run_dac(mode: u16, width: u16) {
    let mut c = codec();
    write(&mut c, Reg::DacCtrl1, mode << 5 | width << 3);
    let w = [24u32, 20, 16][usize::from(width)];
    let bits = match mode {
        5 => 128,
        4 => 256,
        _ => 64,
    };
    // An external master with an 8-edge BCLK: falling edge (data change) at the start of
    // each bit, rising (sample) half-way.
    for _frame in 0..3 {
        for b in 0..bits {
            let (lr, d) = dac_bit(mode, w, b);
            for e in 0..8 {
                c.pins.dbclk = e >= 4;
                c.pins.dlrclk = lr;
                c.pins.dsdata = d;
                c.step();
            }
        }
    }
    let slot_w = if mode == 5 { w.min(20) } else { w };
    let mask = (0xFF_FFFFu32 >> (24 - slot_w)) << (24 - slot_w);
    let want = DAC.map(|x| (((x & mask) << 8) as i32) >> 8);
    assert_eq!(c.dac_words(), want, "mode {mode} width {width}");
}

#[test]
fn dac_port_all_modes() {
    for mode in 0..6 {
        for width in 0..3 {
            run_dac(mode, width);
        }
    }
}

#[test]
fn dac_tdm_slots_and_aux_words() {
    let mut c = codec();
    write(&mut c, Reg::AdcCtrl2, 0x380);
    // TDM DSDATA1 slots: 1L 2L 3L AUX-L 1R 2R 3R AUX-R. At 256·fs step n is tick
    // n mod 512: even = rising ABCLK (bit n/2 starts), odd = falling (bit sampled).
    let slots = [
        DAC[0], DAC[2], DAC[4], 0x31_4159, DAC[1], DAC[3], DAC[5], 0x27_1828,
    ];
    for n in 0..=2 * 512 {
        let b = n % 512 / 2;
        let (slot, k) = (b / 32, b % 32);
        c.pins.dsdata[0] = k < 24 && (slots[slot] >> (23 - k)) & 1 != 0;
        c.step();
    }
    assert_eq!(c.dac_words(), DAC.map(|x| ((x << 8) as i32) >> 8));
    assert_eq!(c.aux_dac_words(), [0x31_4159, 0x27_1828]);
}

/// Phase of the auxiliary I²S frame at TDM tick `p` (256·fs: one tick per edge):
/// `(aux bit 0–63, tick within the 8-tick aux bit)`.
const fn aux_pos(p: usize) -> (usize, usize) {
    let a = (p + 9) % 512;
    (a / 8, a % 8)
}

#[test]
fn aux_master_clocks_and_data_paths() {
    let mut c = codec();
    write(&mut c, Reg::AdcCtrl2, 0x380);
    // Aux ADC words on AAUXDATA1/2 (I²S) and aux DAC words in TDM slots 3/7.
    let aux_adc = [0xAB_CDEFu32, 0x12_3456, 0x0F_0F0F, 0x80_0001]; // A1L A1R A2L A2R
    let aux_dac = [0x31_4159u32, 0x27_1828];
    let frames = 4;
    let mut tdm_out = vec![[0u32; 8]; frames];
    let mut daux = [0u32; 2];
    let mut t = Vec::new();
    for n in 0..frames * 512 {
        let p = n % 512;
        // External aux ADCs change data on falling AUXBCLK (I²S: MSB at bit 1).
        let (ab, _) = aux_pos(p);
        let (right, k) = (ab >= 32, ab % 32);
        let bit = |w: u32| (1..=24).contains(&k) && (w >> (24 - k)) & 1 != 0;
        c.pins.dsdata[1] = bit(aux_adc[usize::from(right)]);
        c.pins.dsdata[2] = bit(aux_adc[2 + usize::from(right)]);
        // The DSP's TDM slots on DSDATA1.
        let (slot, kk) = (p / 2 / 32, p / 2 % 32);
        let w = match slot {
            3 => aux_dac[0],
            7 => aux_dac[1],
            _ => 0,
        };
        c.pins.dsdata[0] = kk < 24 && (w >> (23 - kk)) & 1 != 0;
        c.step();
        t.push(c.pins);
        // Receive TDM ASDATA1 on falling ABCLK (odd ticks).
        if p % 2 == 1 {
            let b = p / 2;
            let s = &mut tdm_out[n / 512][b / 32];
            *s = (*s << 1) | u32::from(c.pins.asdata[0]);
        }
        // Receive DAUXDATA on rising AUXBCLK in the last frame.
        let (ab, sub) = aux_pos(p);
        if n / 512 == frames - 1 && sub == 4 && (1..=24).contains(&(ab % 32)) {
            let d = &mut daux[usize::from(ab >= 32)];
            *d = (*d << 1) | u32::from(c.pins.asdata[1]);
        }
    }
    assert!(
        t.iter().all(|p| p.aux_clk_drive),
        "master drives AUXBCLK/AUXLRCLK"
    );
    let last = tdm_out[frames - 1].map(|s| s >> 8);
    assert_eq!(
        [last[2], last[3], last[6], last[7]],
        [aux_adc[0], aux_adc[2], aux_adc[1], aux_adc[3]]
    );
    assert_eq!(daux, aux_dac);

    // Timing: AUXLRCLK falls 3½ TDM BCLKs (7 edges) before FSTDM rises; AUXBCLK is
    // 64·fs (8 edges per period), falling with AUXLRCLK.
    let (fs_up, _) = transitions(&t, |p| p.alrclk);
    let (lr_up, lr_down) = transitions(&t, |p| p.auxlrclk);
    let (bclk_up, bclk_down) = transitions(&t, |p| p.auxbclk);
    for &f in &fs_up {
        assert!(lr_down.contains(&(f - 7)), "FS at {f}");
    }
    assert_eq!(lr_down[0], 503);
    assert_eq!(lr_up[0], 503 - 256);
    assert_eq!(bclk_up[0], 3);
    assert!(bclk_down.windows(2).all(|w| w[1] - w[0] == 8));
    assert!(bclk_down.contains(&503));
}

#[test]
fn aux_slave_follows_the_external_lrclk() {
    let mut c = codec();
    write(&mut c, Reg::AdcCtrl2, 0x180); // Packed AUX, slave
    let mut t = Vec::new();
    for n in 0..2000 {
        // External AUXLRCLK: high, then falling at edge 1000.
        c.pins.dlrclk = n < 1000;
        c.step();
        t.push(c.pins);
    }
    assert!(
        t.iter().all(|p| !p.aux_clk_drive),
        "slave does not drive the aux clocks"
    );
    let (fs_up, _) = transitions(&t, |p| p.alrclk);
    // Free-running first (FS at 510), then re-phased: FS 7 edges after the falling edge.
    assert_eq!(fs_up, vec![510, 1007, 1007 + 512]);
}
