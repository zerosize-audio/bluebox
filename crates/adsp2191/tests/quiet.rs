//! Randomized checks of the quiet-window predictions that let a board tick SPORT0 and
//! SPI0 on its own between full HCLK edges ([`Sport::quiet_clock_edges`],
//! [`Spi::quiet_slave_edges`]): every edge inside a predicted window must leave the
//! port with no interrupt request and nothing in flight, exactly as the reference
//! (every-edge) model runs it.

// Random register values are drawn as u64 and narrowed.
#![allow(clippy::cast_possible_truncation, clippy::many_single_char_names)]

use adsp2191::board::{SpiPins, SportPins};
use adsp2191::spi::{Spi, ctl};
use adsp2191::sport::{Sport, cr};

/// xorshift64*.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn chance(&mut self, num: u64, den: u64) -> bool {
        self.below(den) < num
    }
}

/// External clock and frame sync levels, one entry per clock edge: the clock toggles
/// on every entry; the frame sync rises with a rising clock every `frame` bits.
fn sport_inputs(rng: &mut Rng, edges: usize) -> Vec<(bool, bool, bool)> {
    let frame = 64 + 16 * rng.below(24) as usize;
    let jitter = rng.chance(1, 4);
    let mut v = Vec::with_capacity(edges);
    let mut bit = rng.below(frame as u64) as usize;
    for k in 0..edges {
        let clk = k % 2 == 0;
        if clk {
            bit += 1;
            if jitter && rng.chance(1, 200) {
                bit += 1;
            }
        }
        let fs = bit % frame == frame - 1;
        v.push((clk, fs, rng.chance(1, 2)));
    }
    v
}

fn set_pins(p: &mut SportPins, (clk, fs, dr): (bool, bool, bool)) {
    p.tclk_in = clk;
    p.rclk_in = clk;
    p.rfs_in = fs;
    p.tfs_in = false;
    p.dr_in = dr;
}

#[test]
fn sport_quiet_edges_never_cover_an_interrupt() {
    let mut checked = 0u64;
    for seed in 1..=60u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let mut s = Sport::new();
        let slen = 7 + rng.below(9) as u16;
        let base = cr::SPEN | (slen << cr::SLEN_SHIFT);
        let wsize = rng.below(4) as u16;
        let woff = 8 * rng.below(2) as u16;
        let mfd = rng.below(3) as u16;
        let mcmc1 = 1 | (mfd << 1) | (wsize << 5) | (woff << 9);
        s.write(0x19, mcmc1);
        s.write(0x1A, rng.below(16) as u16 & !0x0C);
        for k in 0..8u16 {
            let m = rng.next() as u16;
            s.write(0x09 + k, m);
            s.write(
                0x11 + k,
                if rng.chance(1, 2) {
                    m
                } else {
                    rng.next() as u16
                },
            );
        }
        s.write(0x01, base);
        s.write(0x00, base);
        let inputs = sport_inputs(&mut rng, 40_000);
        let mut pins = SportPins::default();
        for (i, &inp) in inputs.iter().enumerate() {
            // The core's side: writes and reads at random times (always followed by a
            // full tick, as an access is).
            if rng.chance(1, 40) {
                s.write(0x02, rng.next() as u16);
            }
            if rng.chance(1, 40) {
                let _ = s.read(0x03);
            }
            set_pins(&mut pins, inp);
            s.tick(&mut pins);
            // A tick right after a pulse clears it, as the next HCLK edge would.
            if s.needs_tick(&pins) {
                s.tick(&mut pins);
            }
            let Some((drive, sample)) = s.quiet_clock_edges() else {
                continue;
            };
            // Replay the predicted window on a copy, edge by edge.
            let mut c = s.clone();
            let mut p = pins;
            let (mut d, mut m) = (0, 0);
            for &next in &inputs[i + 1..] {
                let rising = next.0;
                if (rising && d >= drive) || (!rising && m >= sample) {
                    break;
                }
                if rising {
                    d += 1;
                } else {
                    m += 1;
                }
                set_pins(&mut p, next);
                c.tick(&mut p);
                assert!(
                    !c.tx_irq() && !c.rx_irq(),
                    "seed {seed} edge {i}: interrupt inside a quiet window ({drive}, {sample})",
                );
                assert!(
                    !c.needs_tick(&p),
                    "seed {seed} edge {i}: work left in flight"
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 100_000, "only {checked} edges checked");
}

#[test]
fn spi_quiet_slave_edges_never_cover_a_transfer_boundary() {
    let mut checked = 0u64;
    for seed in 1..=60u64 {
        let mut rng = Rng(seed.wrapping_mul(0xD1B5_4A32_D192_ED03) | 1);
        let mut spi = Spi::new(0);
        let cpol = rng.chance(1, 2);
        let mut c = ctl::SPE | ctl::EMISO;
        if cpol {
            c |= ctl::CPOL;
        }
        if rng.chance(1, 3) {
            c |= ctl::SIZE;
        }
        if rng.chance(1, 3) {
            c |= ctl::LSBF;
        }
        spi.write(0x00, c);
        let mut pins = SpiPins::default();
        let mut sck = cpol;
        let mut ss = true;
        // Levels per HCLK edge: SCK toggles every `half` edges while selected.
        let half = 2 + rng.below(6);
        let mut levels = Vec::new();
        for k in 0..30_000u64 {
            if k % 997 == 0 {
                ss = !ss;
            }
            if !ss && k % half == 0 {
                sck = !sck;
            }
            levels.push((sck, rng.chance(1, 2), ss));
        }
        for (i, &(sck, mosi, ss)) in levels.iter().enumerate() {
            if rng.chance(1, 30) {
                spi.write(0x01, rng.next() as u16);
            }
            if rng.chance(1, 30) {
                let _ = spi.read(0x02);
            }
            pins.sck_in = sck;
            pins.mosi_in = mosi;
            spi.tick(&mut pins, ss);
            while spi.needs_tick(pins, ss) {
                spi.tick(&mut pins, ss);
            }
            let next_ss = levels.get(i + 1).map_or(ss, |l| l.2);
            if ss || next_ss {
                continue;
            }
            let window: Vec<_> = levels[i + 1..]
                .iter()
                .take_while(|l| !l.2)
                .take(64)
                .collect();
            // One SCK level per change, as the board's net reports them.
            let mut changes = Vec::new();
            let mut prev = sck;
            for (k, l) in window.iter().enumerate() {
                if l.0 != prev {
                    changes.push(k);
                    prev = l.0;
                }
            }
            let Some(safe) = spi.quiet_slave_edges(changes.iter().map(|&k| window[k].0)) else {
                continue;
            };
            let end = changes.get(safe as usize).copied().unwrap_or(window.len());
            let (mut c, mut p) = (spi.clone(), pins);
            let (st, irq) = (c.status(), c.irq());
            for l in &window[..end] {
                p.sck_in = l.0;
                p.mosi_in = l.1;
                c.tick(&mut p, false);
                assert_eq!(c.status(), st, "seed {seed} at {i}: status changed");
                assert_eq!(c.irq(), irq, "seed {seed} at {i}: interrupt changed");
                assert!(
                    !c.needs_tick(p, false),
                    "seed {seed} at {i}: work in flight"
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 50_000, "only {checked} edges checked");
}
