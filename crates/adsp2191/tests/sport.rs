//! SPORT0 in multichannel (TDM) mode against an external codec, as the instrument's
//! AD1836 drives it: 16 × 16-bit channels per frame, channels 0–3 and 8–11 active.

#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

mod common;

use adsp2191::Source;
use adsp2191::board::TdmCodec;
use adsp2191::sport::{self, stat};
use common::{Rig, irq_bit};

const TCR: u16 = 0x200;
const RCR: u16 = 0x201;
const TX: u16 = 0x202;
const RX: u16 = 0x203;
const STATR: u16 = 0x208;
const MTCS0: u16 = 0x209;
const MRCS0: u16 = 0x211;
const MCMC1: u16 = 0x219;
const MCMC2: u16 = 0x21A;

const ACTIVE: [usize; 8] = [0, 1, 2, 3, 8, 9, 10, 11];

struct Run {
    /// Words the chip read from RX.
    rx: Vec<u16>,
    /// IRPTL bits seen per HCLK.
    irqs: Vec<u16>,
    rig: Rig<TdmCodec>,
}

/// Configures SPORT0 like the 3.5 firmware does and runs `frames` codec frames.
fn run(mfd: u16, frames: usize) -> Run {
    let mut codec = TdmCodec::new(0, 16, 16, 2);
    codec.early_fs = mfd == 1;
    codec.drive_tfs = false;
    codec.drive_rising = true;
    for f in 0..frames {
        codec
            .tx_frames
            .push_back((0..16).map(|s| (f as u32) << 8 | s as u32).collect());
    }
    let mut r = Rig::new(codec);
    r.wr(2, MTCS0, 0x0F0F);
    r.wr(2, MRCS0, 0x0F0F);
    r.wr(2, MCMC1, 0x0021 | mfd << 1); // MCE, WSIZE = 1 (16 channels), MFD
    r.wr(2, MCMC2, 0x000C);
    let mut next_tx = 0x1000u16;
    r.wr(2, TX, next_tx);
    next_tx += 1;
    r.wr(2, TCR, 0x09E1);
    r.wr(2, RCR, 0x01E1);
    let mut rx = Vec::new();
    let mut irqs = Vec::new();
    let frame_hclk = 16 * 16 * 2 * 2;
    for _ in 0..frames * frame_hclk {
        irqs.push(r.tick());
        let s = r.rd(2, STATR);
        if s & stat::RXS != 0 {
            rx.push(r.rd(2, RX));
        }
        if s & stat::TXS == 0 {
            r.wr(2, TX, next_tx);
            next_tx += 1;
        }
    }
    assert_eq!(r.rd(2, STATR) & (stat::ROVF | stat::TUVF), 0, "kept up");
    Run { rx, irqs, rig: r }
}

fn check(mfd: u16) {
    let frames = 6;
    let mut out = run(mfd, frames);
    // The codec's first frame precedes the first frame sync the SPORT honours.
    let first = out
        .rx
        .first()
        .map(|w| usize::from(w >> 8))
        .expect("received");
    let want: Vec<u16> = (first..frames)
        .flat_map(|f| ACTIVE.map(|s| (f << 8 | s) as u16))
        .take(out.rx.len())
        .collect();
    assert!(
        out.rx.len() >= 8 * (frames - 2),
        "MFD={mfd}: {} words",
        out.rx.len()
    );
    assert_eq!(out.rx, want, "MFD={mfd}: RX words in channel order");

    // DT carries the chip's words in active slots, three-state (read as 0) elsewhere.
    let got = &out.rig.b.rx_frames;
    let start = got
        .iter()
        .position(|f| f[0] == 0x1000)
        .expect("first TX word in slot 0");
    let mut w = 0x1000u32;
    for frame in &got[start..] {
        for (slot, &v) in frame.iter().enumerate() {
            if ACTIVE.contains(&slot) {
                assert_eq!(v, w, "MFD={mfd}: slot {slot}");
                w += 1;
            } else {
                assert_eq!(v, 0, "MFD={mfd}: inactive slot {slot}");
            }
        }
    }
    assert!(w >= 0x1000 + 8 * 3);

    // One SP0RX interrupt per received word.
    let rx_irqs = out
        .irqs
        .iter()
        .filter(|&&b| b & irq_bit(Source::Sport0Rx) != 0)
        .count();
    assert_eq!(rx_irqs, out.rx.len());
    out.rig.wr(2, RCR, 0);
    assert_eq!(
        out.rig.rd(2, STATR) & stat::RXS,
        0,
        "disable clears RX status"
    );
}

#[test]
fn tdm_frame_rx_tx_mfd1() {
    check(1);
}

#[test]
fn tdm_frame_rx_tx_mfd0() {
    check(0);
}

/// Core-mode TX as the 3.5 firmware's SPORT0 interrupt handler does it: on each SP0TX
/// interrupt it reads `STATR.CHNL` and writes one TX word. HWR p9-19: the TX buffer
/// is loaded into the output shifter as soon as the previous word has been
/// transmitted, and the interrupt comes with that load. So the word for channel 8 is
/// loaded (and the next one requested) right after channel 3, in channel 4, and the
/// word for channel 0 of the next frame right after channel 11, in channel 12. The
/// firmware relies on this: it treats the second interrupt with CHNL >= 11 of a frame
/// as the frame boundary.
#[test]
fn core_tx_shifter_loads_as_soon_as_the_previous_word_is_out() {
    let frames = 8;
    let mut codec = TdmCodec::new(0, 16, 16, 2);
    codec.early_fs = true;
    codec.drive_tfs = false;
    codec.drive_rising = true;
    for _ in 0..frames {
        codec.tx_frames.push_back(vec![0; 16]);
    }
    let mut r = Rig::new(codec);
    r.wr(2, MTCS0, 0x0F0F);
    r.wr(2, MRCS0, 0x0F0F);
    r.wr(2, MCMC1, 0x0023);
    r.wr(2, MCMC2, 0x000C);
    r.wr(2, RCR, 0x01E1);
    r.wr(2, TCR, 0x09E1);
    let mut next_tx = 0x1000u16;
    let mut chnl = Vec::new();
    // The handler runs a few HCLKs after the request (interrupt latency).
    let mut isr_in = None;
    for _ in 0..frames * 16 * 16 * 2 * 2 {
        if r.tick() & irq_bit(Source::Sport0Tx) != 0 {
            isr_in = Some(4);
        }
        isr_in = match isr_in {
            Some(0) => {
                chnl.push((r.rd(2, STATR) >> 4) & 0x7F);
                r.wr(2, TX, next_tx);
                next_tx += 1;
                None
            }
            k => k.map(|k| k - 1),
        };
    }
    assert_eq!(r.rd(2, STATR) & stat::TUVF, 0, "no underflow: {chnl:?}");
    // Steady state: eight interrupts per frame at these channel numbers.
    let start = chnl
        .windows(8)
        .position(|w| w == [1, 2, 3, 4, 9, 10, 11, 12])
        .unwrap_or_else(|| panic!("CHNL at the TX interrupts: {chnl:?}"));
    let steady = &chnl[start..chnl.len() - 8];
    assert!(steady.len() >= 8 * (frames - 4), "{chnl:?}");
    for (i, &c) in steady.iter().enumerate() {
        assert_eq!(c, [1, 2, 3, 4, 9, 10, 11, 12][i % 8], "{chnl:?}");
    }
    // The words still go out in write order in the active slots.
    let got = &r.b.rx_frames;
    let first = got
        .iter()
        .flat_map(|f| ACTIVE.map(|s| f[s]))
        .position(|w| w == 0x1000)
        .expect("first word sent");
    let sent: Vec<u32> = got
        .iter()
        .flat_map(|f| ACTIVE.map(|s| f[s]))
        .skip(first)
        .collect();
    let want: Vec<u32> = (0x1000..).take(sent.len()).collect();
    assert_eq!(sent, want);
}

#[test]
fn tx_enable_raises_interrupt() {
    let mut r = Rig::new(adsp2191::NullBoard);
    r.wr(2, TCR, 0x0001 | 15 << 5);
    assert_ne!(r.tick() & irq_bit(Source::Sport0Tx), 0);
}

#[test]
fn companding_g711() {
    // µ-law: 14-bit linear; full scale and zero.
    assert_eq!(sport::ulaw_encode(0), 0xFF);
    assert_eq!(sport::ulaw_decode(0xFF), 0);
    assert_eq!(sport::ulaw_encode(8158), 0x80);
    assert_eq!(sport::ulaw_encode(-8158), 0x00);
    // A-law: 13-bit linear, even bits inverted.
    assert_eq!(sport::alaw_encode(0), 0xD5);
    assert_eq!(sport::alaw_encode(-1), 0x55);
    for x in (-8000i16..8000).step_by(37) {
        let u = sport::ulaw_decode(sport::ulaw_encode(x));
        assert!(
            (i32::from(u) - i32::from(x)).abs() <= i32::from(x).abs() / 16 + 2,
            "µ {x} {u}"
        );
        let a = sport::alaw_decode(sport::alaw_encode(x / 2));
        let x2 = x / 2;
        assert!(
            (i32::from(a) - i32::from(x2)).abs() <= i32::from(x2).abs() / 16 + 2,
            "A {x2} {a}"
        );
    }
}
