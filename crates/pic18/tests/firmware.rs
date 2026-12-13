//! Smoke run of the real main-board firmware (PIC18F452, version 3.0).
//!
//! The HEX file lives in the service documentation next to the workspace; set
//! `PIC18_FIRMWARE_HEX` to point elsewhere. The test is skipped if the file is missing.

// Report formatting: times printed as floating-point ms/µs.
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use std::time::Instant;

use pic18::{Board, ConfigWords, FirmwareImage, Pic18, PinEvent, Port, SpiTransfer, sfr};

/// Inputs idle high (no keys), everything the PIC does is recorded. With `answer` set,
/// SDI shifts that byte out in every SPI transfer (a stand-in for the DSP's reply).
#[derive(Default)]
struct Recorder {
    answer: Option<u8>,
    /// Active→idle SCK edges since the last completed transfer.
    sck_falls: u32,
    spi: Vec<SpiTransfer>,
    tx: Vec<(u64, u16)>,
    /// `(t, RA2, RA1)` chip-select changes.
    selects: Vec<(u64, u8)>,
    pin_events: u64,
    /// `(t, level)` of the first PORTD output changes (RD7 = DSP reset).
    port_d: Vec<(u64, u8)>,
}

impl Board for Recorder {
    fn read_port(&mut self, port: Port, _t: u64) -> u8 {
        match (port, self.answer) {
            // SDI is sampled before the edge of the same instant is reported, so during
            // sample i exactly i falling edges have been seen (CKP = 0, CKE = 0).
            (Port::C, Some(a)) if a.checked_shl(self.sck_falls).unwrap_or(0) & 0x80 == 0 => 0xEF,
            _ => 0xFF,
        }
    }

    fn pin_event(&mut self, ev: &PinEvent) {
        self.pin_events += 1;
        if ev.port == Port::C && ev.changed & 0x08 != 0 && ev.level & 0x08 == 0 {
            self.sck_falls += 1;
        }
        if ev.port == Port::A && ev.changed & 0x06 != 0 {
            self.selects.push((ev.t, ev.level & 0x06));
        }
        if ev.port == Port::D && self.port_d.len() < 16 {
            self.port_d.push((ev.t, ev.level));
        }
    }

    fn spi_transfer(&mut self, xfer: &SpiTransfer) {
        self.sck_falls = 0;
        self.spi.push(*xfer);
    }

    fn usart_tx(&mut self, t: u64, data: u16) {
        self.tx.push((t, data));
    }
}

fn load() -> Option<FirmwareImage> {
    let bytes = bluebox_os::locate::read_private("main.hex")?;
    let text = String::from_utf8(bytes).expect("HEX is ASCII");
    Some(FirmwareImage::from_hex(&text).expect("valid HEX"))
}

#[test]
fn hex_matches_flat_binary() {
    let Some(img) = load() else { return };
    assert_eq!(
        &img.flash[..4],
        &[0x0C, 0xEF, 0x00, 0xF0],
        "reset: GOTO 0x18"
    );
    assert!(img.config.is_none(), "the 3.0 HEX carries no configuration");
}

const TCY: u64 = 5_000_000;

#[test]
fn firmware_smoke_run() {
    let Some(img) = load() else { return };
    let pic = run(&img, None, TCY);
    let stats = pic.stats();
    assert_eq!(
        stats.invalid_opcodes, 0,
        "illegal opcode at {:?}",
        stats.first_invalid
    );
    assert_eq!(stats.stack_overflows, 0);
    assert_eq!(stats.stack_underflows, 0);
    assert_eq!(stats.resets, 0);
    assert!(stats.instructions > 1_000_000);
    let spi = &pic.board().spi;
    assert!(!spi.is_empty(), "the firmware talks to the DSP over SPI");
    // With nobody answering, the boot stops in the F0 poll: the PIC keeps sending the
    // complemented poll byte (wire 0xF0) at Fosc/4.
    let last = spi.last().unwrap();
    assert_eq!((last.half_period, last.cke), (2, false));
    assert!(spi.iter().rev().take(10).any(|x| x.mosi == !0xF0));
    assert_eq!(
        pic.peek_data(sfr::INTCON) & sfr::INTCON_GIEH,
        0,
        "interrupts still off"
    );
}

#[test]
fn firmware_with_dsp_answering_f0() {
    let Some(img) = load() else { return };
    let pic = run(&img, Some(0xF0), 4 * TCY);
    let stats = pic.stats();
    assert_eq!(
        stats.invalid_opcodes, 0,
        "illegal opcode at {:?}",
        stats.first_invalid
    );
    assert_eq!(
        stats.stack_overflows + stats.stack_underflows + stats.resets,
        0
    );
    assert_ne!(
        pic.peek_data(sfr::INTCON) & sfr::INTCON_GIEH,
        0,
        "boot completed"
    );
    assert!(stats.irq_high > 0, "interrupt-driven scheduler running");
}

/// Busy-loop fast-forwarding changes nothing: the firmware, with the DSP answering,
/// ends every run in the same state either way.
#[test]
fn firmware_fast_forward_matches_interpretation() {
    let Some(img) = load() else { return };
    let chip = |ff: bool| {
        let board = Recorder {
            answer: Some(0xF0),
            ..Recorder::default()
        };
        let mut pic = Pic18::new(board, ConfigWords::default());
        pic.load_image(&img);
        pic.set_fast_forward(ff);
        pic
    };
    let (mut on, mut off) = (chip(true), chip(false));
    let mut t = 0;
    for k in 0..2000u64 {
        // 0.1 ms to ~10 ms runs: 400 ms in all.
        t += 4_000 + (k * 7_919) % 16_000;
        on.run_until(t);
        off.run_until(t);
        let state = |p: &Pic18<Recorder>| {
            (
                (p.now(), p.pc(), p.w(), p.status(), p.bsr()),
                [p.fsr(0), p.fsr(1), p.fsr(2)],
                (p.stack_pointer(), p.tos(), p.stats().clone()),
            )
        };
        assert_eq!(state(&on), state(&off), "run {k}");
        assert!(
            (0..0x1000).all(|a| on.peek_data(a) == off.peek_data(a)),
            "data, run {k}"
        );
        let (a, b) = (on.board(), off.board());
        assert_eq!(
            (&a.spi, &a.tx, &a.selects, a.pin_events),
            (&b.spi, &b.tx, &b.selects, b.pin_events),
            "board, run {k}"
        );
    }
    assert!(
        on.stats().irq_high > 0,
        "interrupt-driven scheduler running"
    );
}

/// Runs `tcy` instruction cycles and prints a summary.
#[allow(clippy::too_many_lines)]
fn run(img: &FirmwareImage, answer: Option<u8>, tcy: u64) -> Pic18<Recorder> {
    let board = Recorder {
        answer,
        ..Recorder::default()
    };
    let mut pic = Pic18::new(board, ConfigWords::default());
    pic.load_image(img);

    let start = Instant::now();
    pic.run_cycles(tcy);
    let elapsed = start.elapsed();

    let stats = pic.stats().clone();
    eprintln!(
        "ran {} instructions / {} TCY ({:.1} ms emulated) in {:.3} s = {:.1} M instr/s (debug={})",
        stats.instructions,
        pic.tcy(),
        pic.now() as f64 / 40_000.0,
        elapsed.as_secs_f64(),
        stats.instructions as f64 / elapsed.as_secs_f64() / 1e6,
        cfg!(debug_assertions),
    );
    eprintln!(
        "pc={:#06x} state={:?} sp={} irq_high={} irq_low={} invalid={} first_invalid={:?} \
         stack_overflows={} stack_underflows={} resets={}",
        pic.pc(),
        pic.state(),
        pic.stack_pointer(),
        stats.irq_high,
        stats.irq_low,
        stats.invalid_opcodes,
        stats.first_invalid,
        stats.stack_overflows,
        stats.stack_underflows,
        stats.resets,
    );
    let mut hist: Vec<(u16, u64)> = stats
        .sfr_writes
        .iter()
        .enumerate()
        .filter(|&(_, &n)| n > 0)
        .map(|(i, &n)| (0xF80 + i as u16, n))
        .collect();
    hist.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    eprintln!("SFR write histogram:");
    for (addr, n) in &hist {
        eprintln!(
            "  {:>9} ({addr:#05x}) {n:>9}  now={:#04x}",
            sfr::name(*addr).unwrap_or("?"),
            pic.peek_data(*addr)
        );
    }
    let intcon = pic.peek_data(sfr::INTCON);
    eprintln!(
        "INTCON={intcon:#04x} RCON={:#04x} PIE1={:#04x} PIE2={:#04x} IPR1={:#04x} IPR2={:#04x} \
         T0CON={:#04x} T1CON={:#04x} T2CON={:#04x} T3CON={:#04x} SSPCON1={:#04x} SSPSTAT={:#04x} \
         TXSTA={:#04x} RCSTA={:#04x} SPBRG={:#04x}",
        pic.peek_data(sfr::RCON),
        pic.peek_data(sfr::PIE1),
        pic.peek_data(sfr::PIE2),
        pic.peek_data(sfr::IPR1),
        pic.peek_data(sfr::IPR2),
        pic.peek_data(sfr::T0CON),
        pic.peek_data(sfr::T1CON),
        pic.peek_data(sfr::T2CON),
        pic.peek_data(sfr::T3CON),
        pic.peek_data(sfr::SSPCON1),
        pic.peek_data(sfr::SSPSTAT),
        pic.peek_data(sfr::TXSTA),
        pic.peek_data(sfr::RCSTA),
        pic.peek_data(sfr::SPBRG),
    );
    let board = pic.board();
    eprintln!(
        "{} SPI transfers, {} USART TX bytes, {} pin events, {} chip-select changes",
        board.spi.len(),
        board.tx.len(),
        board.pin_events,
        board.selects.len()
    );
    for (t, l) in &board.port_d {
        eprintln!("  PORTD -> {l:#04x} at {:.3} ms", *t as f64 / 40_000.0);
    }
    eprintln!("first SPI transfers (t in µs, CS = RA2:RA1 levels at the time):");
    for x in board.spi.iter().take(80) {
        let cs = board
            .selects
            .iter()
            .rev()
            .find(|&&(t, _)| t <= x.t_start)
            .map_or(0xFF, |&(_, l)| l);
        eprintln!(
            "  {:>12.3} µs  mosi={:#04x} (wire ~{:#04x})  miso={:#04x}  cs={cs:#04x} cke={} h={}",
            x.t_start as f64 / 40.0,
            x.mosi,
            !x.mosi,
            x.miso,
            u8::from(x.cke),
            x.half_period
        );
    }
    eprintln!("first USART TX bytes:");
    for (t, d) in board.tx.iter().take(40) {
        eprintln!("  {:>12.3} µs  {d:#04x}", *t as f64 / 40.0);
    }

    pic
}
