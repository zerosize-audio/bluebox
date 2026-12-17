//! The codec as serial master of the ADSP-2191's SPORT0, configured exactly as the
//! the original firmware does: 16-slot multichannel, MCMC1 = 0x0023 (MFD = 1),
//! MTCS0 = MRCS0 = 0x0F0F, TCR = 0x09E1, RCR = 0x01E1 (16-bit words), against the
//! codec in Packed AUX (TDM) master mode as the PIC programs it (ADC Control 2 =
//! 0x380). The codec drives TCLK/RCLK, RFS and DR through `adsp2191::board::SportPins`
//! and samples DT.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]

use ad1836::{Ad1836, AnalogParams, ClockBridge, Config, ControlWord, Oversampling, Reg};
use adsp2191::clock::Straps;
use adsp2191::sport::stat;
use adsp2191::{Board, Peripherals, Pins};

/// 12.288 MHz MCLK (48 kHz at 256·fs) against an 80 MHz HCLK (160 MHz core).
const MCLK_HZ: u64 = 12_288_000;
const HCLK_HZ: u64 = 80_000_000;

const TCR: u16 = 0x200;
const RCR: u16 = 0x201;
const TX: u16 = 0x202;
const RX: u16 = 0x203;
const STATR: u16 = 0x208;
const MTCS0: u16 = 0x209;
const MRCS0: u16 = 0x211;
const MCMC1: u16 = 0x219;

/// ADC words `[1L, 1R, 2L, 2R]` (24-bit).
const ADC: [i32; 4] = [0x12_3456, -0x76_5433, 0x00_FF00, 0x7F_FFFF];

/// The board: SPORT0 wired to the codec's TDM pins.
struct CodecBoard {
    codec: Ad1836,
    bridge: ClockBridge,
    /// DAC words seen at each frame sync, `[1L, 1R, 2L, 2R, 3L, 3R]`.
    frames: Vec<[i32; 6]>,
    hclk: u64,
    /// HCLK numbers of the rising frame syncs.
    fs_at: Vec<u64>,
}

impl Board for CodecBoard {
    fn hclk(&mut self, pins: &mut Pins) {
        self.hclk += 1;
        let sp = &mut pins.sport[0];
        // DSDATA1 ← DT (three-state reads low).
        self.codec.pins.dsdata[0] = sp.dt_en && sp.dt_out;
        let was_fs = self.codec.pins.alrclk;
        for _ in 0..self.bridge.tick() {
            self.codec.step();
        }
        let c = self.codec.pins;
        if c.alrclk && !was_fs {
            self.frames.push(self.codec.dac_words());
            self.fs_at.push(self.hclk);
        }
        sp.tclk_in = c.abclk;
        sp.rclk_in = c.abclk;
        sp.rfs_in = c.alrclk;
        sp.tfs_in = false; // TFS not connected (Figure 10)
        sp.dr_in = c.asdata[0];
    }
}

struct Rig {
    p: Peripherals,
    b: CodecBoard,
    hclk: u64,
}

impl Rig {
    fn tick(&mut self) {
        self.hclk += 1;
        self.p.tick_hclk(&mut self.b, self.hclk);
    }
    fn wr(&mut self, addr: u16, v: u16) {
        self.p.io_write(2, addr, v, self.hclk);
    }
    fn rd(&mut self, addr: u16) -> u16 {
        self.p.io_read(2, addr, self.hclk)
    }
}

fn rig() -> Rig {
    let mut codec = Ad1836::new(Config {
        oversampling: Oversampling::X2,
        analog: AnalogParams::ideal(),
        ..Config::default()
    });
    codec.spi_transfer(ControlWord::write(Reg::AdcCtrl2, 0x380).encode());
    codec.force_adc_words(Some(ADC));
    Rig {
        p: Peripherals::new(16e6, Straps::default()),
        b: CodecBoard {
            codec,
            bridge: ClockBridge::new(MCLK_HZ, HCLK_HZ),
            frames: Vec::new(),
            hclk: 0,
            fs_at: Vec::new(),
        },
        hclk: 0,
    }
}

/// The DSP's view of one frame's active RX slots 0–3, 8–11: the upper and lower 16
/// bits of the codec's 32-bit slots 0 (1L), 1 (2L), 4 (1R), 5 (2R).
fn expected_rx() -> [u16; 8] {
    let slot = |w: i32| (w.cast_unsigned() & 0xFF_FFFF) << 8;
    let s = [slot(ADC[0]), slot(ADC[2]), slot(ADC[1]), slot(ADC[3])];
    [
        (s[0] >> 16) as u16,
        s[0] as u16,
        (s[1] >> 16) as u16,
        s[1] as u16,
        (s[2] >> 16) as u16,
        s[2] as u16,
        (s[3] >> 16) as u16,
        s[3] as u16,
    ]
}

#[test]
fn sport0_exchanges_tdm_slots_with_the_codec() {
    let mut r = rig();
    // Let the codec finish its 4500-MCLK initialisation first (the DSP would be held
    // in reset by the PIC meanwhile).
    let init_hclk = 4500 * HCLK_HZ / MCLK_HZ + 10;
    for _ in 0..init_hclk {
        r.tick();
    }
    r.wr(MTCS0, 0x0F0F);
    r.wr(MRCS0, 0x0F0F);
    r.wr(MCMC1, 0x0023);
    let mut next_tx = 0x1000u16;
    r.wr(TX, next_tx);
    next_tx += 1;
    r.wr(TCR, 0x09E1);
    r.wr(RCR, 0x01E1);

    let frames = 8u64;
    let frame_hclk = 256 * HCLK_HZ / MCLK_HZ + 1;
    let mut rx = Vec::new();
    for _ in 0..frames * frame_hclk {
        r.tick();
        let s = r.rd(STATR);
        if s & stat::RXS != 0 {
            rx.push(r.rd(RX));
        }
        if s & stat::TXS == 0 {
            r.wr(TX, next_tx);
            next_tx += 1;
        }
    }
    assert_eq!(r.rd(STATR) & (stat::ROVF | stat::TUVF), 0, "DSP kept up");

    // RX: whole frames of the eight active slots, in channel order.
    let want = expected_rx();
    let start = rx
        .windows(8)
        .position(|w| w == want)
        .expect("frame pattern received");
    assert!(
        start < 8,
        "aligned from the first full frame (start {start})"
    );
    let full = &rx[start..];
    assert!(
        full.len() >= 8 * (frames as usize - 2),
        "{} words",
        full.len()
    );
    for (i, chunk) in full.as_chunks::<8>().0.iter().enumerate() {
        assert_eq!(*chunk, want, "RX frame {i}");
    }

    // TX: each frame carries eight consecutive words in slots 0–3, 8–11; slots 4–7 and
    // 12–15 are three-stated (read as 0). Codec slot k = DSP slots 2k, 2k+1.
    let joined = |hi: u16, lo: u16| (((u32::from(hi) << 16) | u32::from(lo)) >> 8) as i32;
    let sext = |w: i32| (w << 8) >> 8;
    let first =
        r.b.frames
            .iter()
            .position(|f| f[0] == sext(joined(0x1000, 0x1001)))
            .expect("first TX frame reached the DAC");
    let got = &r.b.frames[first..];
    assert!(got.len() >= 4, "{} frames", got.len());
    for (i, f) in got.iter().enumerate() {
        let a = 0x1000 + 8 * i as u16;
        let want = [
            sext(joined(a, a + 1)),     // DAC1L ← slots 0, 1
            sext(joined(a + 4, a + 5)), // DAC1R ← slots 8, 9
            sext(joined(a + 2, a + 3)), // DAC2L ← slots 2, 3
            sext(joined(a + 6, a + 7)), // DAC2R ← slots 10, 11
            0,                          // DAC3L ← slots 4, 5 (inactive)
            0,                          // DAC3R ← slots 12, 13 (inactive)
        ];
        assert_eq!(*f, want, "DAC frame {i}");
    }

    // Frame syncs are exactly 256 MCLK apart: 256 · 80 / 12.288 = 1666.67 HCLK, so
    // consecutive syncs are 1666 or 1667 HCLK apart.
    for w in r.b.fs_at.windows(2) {
        assert!((1666..=1667).contains(&(w[1] - w[0])), "{w:?}");
    }
}
