//! Register-level A/D converter, byte-mode SPI boards, MSSP clock sources and disable,
//! USART aborts and 9-bit frames, TMR2/TMR3 register access, and the board helpers.

// SFR addresses are 12-bit; `as u8` takes the access-bank operand of 0xF80..=0xFFF.
#![allow(clippy::cast_possible_truncation)]

mod common;

use common::{chip, with_board};
use pic18::sfr::*;
use pic18::{Board, MidiLoopback, NullBoard, PinEvent, Port, SpiTransfer, UartWave};

// ------------------------------------------------------------------ A/D

/// Returns `0x200 | channel << 4 | 5` and records every sample.
#[derive(Default)]
struct Analog {
    samples: Vec<(u8, u64)>,
}

impl Board for Analog {
    fn analog_input(&mut self, channel: u8, t: u64) -> u16 {
        self.samples.push((channel, t));
        0x200 | u16::from(channel) << 4 | 5
    }
}

#[test]
fn adc_conversion_timing_and_right_justified_result() {
    let mut pic = with_board(Analog::default(), &[]);
    pic.write_data(ADCON1, ADCON1_ADFM);
    // Channel 3, ADCS = 00 (Fosc/2): 12 TAD = 24 Fosc after the next cycle boundary.
    pic.write_data(ADCON0, 3 << 3 | ADCON0_GO | ADCON0_ADON);
    assert_ne!(pic.peek_data(ADCON0) & ADCON0_GO, 0);
    pic.run_until(24);
    assert_eq!(pic.board().samples, [] as [(u8, u64); 0]);
    assert_ne!(pic.peek_data(ADCON0) & ADCON0_GO, 0);
    pic.run_until(28);
    assert_eq!(pic.board().samples, [(3, 28)]);
    assert_eq!(pic.peek_data(ADCON0), 3 << 3 | ADCON0_ADON);
    assert_eq!((pic.peek_data(ADRESH), pic.peek_data(ADRESL)), (0x02, 0x35));
    assert_ne!(pic.peek_data(PIR1) & PIR1_ADIF, 0);
}

#[test]
fn adc_left_justified_result() {
    let mut pic = with_board(Analog::default(), &[]);
    pic.write_data(ADCON0, 7 << 3 | ADCON0_GO | ADCON0_ADON);
    pic.run_until(100);
    // 0x275 = 10_0111_0101 → ADRESH = 1001_1101, ADRESL = 01xx_xxxx.
    assert_eq!((pic.peek_data(ADRESH), pic.peek_data(ADRESL)), (0x9D, 0x40));
}

#[test]
fn adc_clock_select_sets_the_conversion_time() {
    // (ADCON1 ADCS2, ADCON0 ADCS1:0, TAD in Fosc)
    for (adcs2, adcs10, tad) in [
        (0u8, 0u8, 2u64),
        (0, 1, 8),
        (0, 2, 32),
        (0, 3, 160), // internal RC: adc_rc_conversion / 12
        (1, 0, 4),
        (1, 1, 16),
        (1, 2, 64),
        (1, 3, 160),
    ] {
        let mut pic = with_board(Analog::default(), &[]);
        pic.write_data(ADCON1, adcs2 << 6);
        pic.write_data(ADCON0, adcs10 << 6 | ADCON0_GO | ADCON0_ADON);
        let done = 4 + 12 * tad;
        pic.run_until(done - 4);
        assert!(pic.board().samples.is_empty(), "ADCS {adcs2}{adcs10}");
        pic.run_until(done);
        assert_eq!(pic.board().samples.len(), 1, "ADCS {adcs2}{adcs10}");
    }
}

#[test]
fn adc_go_without_adon_and_abort() {
    let mut pic = with_board(Analog::default(), &[]);
    pic.write_data(ADCON0, ADCON0_GO);
    assert_eq!(pic.peek_data(ADCON0), 0, "GO without ADON does not start");
    // Bit 1 is unimplemented.
    pic.write_data(ADCON0, 0x02 | ADCON0_ADON);
    assert_eq!(pic.peek_data(ADCON0), ADCON0_ADON);
    // While converting, writes that keep GO are ignored; clearing GO aborts.
    pic.write_data(ADCON0, ADCON0_GO | ADCON0_ADON);
    pic.write_data(ADCON0, 5 << 3 | ADCON0_GO | ADCON0_ADON);
    assert_eq!(pic.peek_data(ADCON0), ADCON0_GO | ADCON0_ADON);
    pic.write_data(ADCON0, 2 << 3 | ADCON0_ADON);
    assert_eq!(pic.peek_data(ADCON0), 2 << 3 | ADCON0_ADON);
    pic.run_until(10_000);
    assert_eq!(pic.board().samples, [] as [(u8, u64); 0]);
    assert_eq!(pic.peek_data(PIR1) & PIR1_ADIF, 0);
}

#[test]
fn null_board_reads_analog_zero() {
    let mut pic = chip(&[]);
    pic.write_data(ADCON1, ADCON1_ADFM);
    pic.write_data(ADCON0, ADCON0_GO | ADCON0_ADON);
    pic.write_data(ADRESL, 0x55);
    pic.run_until(100);
    assert_eq!((pic.peek_data(ADRESH), pic.peek_data(ADRESL)), (0, 0));
}

// ------------------------------------------------------------------ SPI

/// A byte-level SPI slave answering `reply`, recording pin events and transfers.
struct ByteSlave {
    reply: u8,
    asked: Vec<SpiTransfer>,
    done: Vec<SpiTransfer>,
    port_c: Vec<PinEvent>,
}

impl ByteSlave {
    fn new(reply: u8) -> Self {
        Self {
            reply,
            asked: Vec::new(),
            done: Vec::new(),
            port_c: Vec::new(),
        }
    }
}

impl Board for ByteSlave {
    fn spi_byte_mode(&self) -> bool {
        true
    }

    fn spi_byte(&mut self, xfer: &SpiTransfer) -> u8 {
        self.asked.push(*xfer);
        self.reply
    }

    fn spi_transfer(&mut self, xfer: &SpiTransfer) {
        self.done.push(*xfer);
    }

    fn pin_event(&mut self, ev: &PinEvent) {
        if ev.port == Port::C {
            self.port_c.push(*ev);
        }
    }
}

#[test]
fn byte_mode_spi_exchanges_the_whole_byte_at_the_end() {
    let mut pic = with_board(ByteSlave::new(0x3C), &[]);
    pic.write_data(TRISC, 0x90);
    pic.write_data(SSPSTAT, SSPSTAT_CKE);
    pic.write_data(SSPCON1, SSPCON1_SSPEN | SSPCON1_CKP); // Fosc/4: half period 2
    pic.run_until(400);
    let before = pic.board().port_c.len();
    pic.write_data(SSPBUF, 0xA5); // ts = 404, end = 404 + 16·2
    pic.run_until(432);
    assert_eq!(pic.board().asked, [] as [pic18::SpiTransfer; 0]);
    assert_eq!(pic.board().port_c.len(), before, "no edges during the byte");
    pic.run_until(436);
    let want = SpiTransfer {
        t_start: 404,
        t_end: 436,
        mosi: 0xA5,
        miso: 0,
        half_period: 2,
        ckp: true,
        cke: true,
        smp: false,
    };
    assert_eq!(pic.board().asked, [want]);
    assert_eq!(pic.board().done, [SpiTransfer { miso: 0x3C, ..want }]);
    assert_eq!(pic.peek_data(SSPBUF), 0x3C);
    assert_ne!(pic.peek_data(SSPSTAT) & SSPSTAT_BF, 0);
    assert_ne!(pic.peek_data(PIR1) & PIR1_SSPIF, 0);
    // SDO (RC5) ends on bit 0 of 0xA5.
    let last = pic.board().port_c.last().unwrap();
    assert_eq!((last.t, last.level & 0x20), (436, 0x20));
    // Reading SSPBUF clears BF.
    assert_eq!(pic.read_data(SSPBUF), 0x3C);
    assert_eq!(pic.peek_data(SSPSTAT) & SSPSTAT_BF, 0);
}

#[test]
fn spi_clock_from_tmr2_uses_the_match_period() {
    let mut pic = with_board(ByteSlave::new(0), &[]);
    pic.write_data(PR2, 9);
    pic.write_data(T2CON, T2CON_TMR2ON | 1); // prescale 4: match every 4·10·4 Fosc
    pic.write_data(SSPCON1, SSPCON1_SSPEN | 0x03);
    pic.write_data(SSPBUF, 0x01);
    pic.run_until(4 + 16 * 160);
    let done = &pic.board().done;
    assert_eq!(done.len(), 1);
    assert_eq!((done[0].half_period, done[0].t_end), (160, 4 + 16 * 160));
}

#[test]
fn spi_half_periods_for_fosc_16_and_64() {
    for (sspm, half) in [(1u8, 8u64), (2, 32)] {
        let mut pic = with_board(ByteSlave::new(0), &[]);
        pic.write_data(SSPCON1, SSPCON1_SSPEN | sspm);
        pic.write_data(SSPBUF, 0);
        pic.run_until(4 + 16 * half);
        assert_eq!(pic.board().done[0].half_period, half);
        assert_eq!(pic.board().done[0].t_end, 4 + 16 * half);
    }
}

#[test]
fn disabling_the_mssp_cancels_a_transfer() {
    let mut pic = with_board(ByteSlave::new(0x77), &[]);
    pic.write_data(SSPCON1, SSPCON1_SSPEN | 0x02);
    pic.write_data(SSPBUF, 0x12);
    pic.run_until(100);
    pic.write_data(SSPCON1, 0x02);
    pic.run_until(2000);
    assert_eq!(pic.board().done, [] as [pic18::SpiTransfer; 0]);
    assert_eq!(pic.peek_data(PIR1) & PIR1_SSPIF, 0);
    // Re-enabled, the next write starts a fresh transfer without a collision.
    pic.write_data(SSPCON1, SSPCON1_SSPEN);
    pic.write_data(SSPBUF, 0x34);
    assert_eq!(pic.peek_data(SSPCON1) & SSPCON1_WCOL, 0);
    pic.run_until(2100);
    assert_eq!(pic.board().done.len(), 1);
    assert_eq!(pic.board().done[0].mosi, 0x34);
}

#[test]
fn slave_mode_sspbuf_is_register_only() {
    let mut pic = with_board(ByteSlave::new(0x77), &[]);
    pic.write_data(SSPCON1, SSPCON1_SSPEN | 0x04);
    pic.write_data(SSPBUF, 0x5A);
    pic.run_until(10_000);
    assert_eq!(pic.board().asked, [] as [pic18::SpiTransfer; 0]);
    assert_eq!(pic.peek_data(SSPBUF), 0x5A);
    assert_eq!(pic.peek_data(PIR1) & PIR1_SSPIF, 0);
}

// ------------------------------------------------------------------ USART

const BIT: u64 = 1280;

fn usart<B: Board>(pic: &mut pic18::Pic18<B>, txsta: u8) {
    pic.write_data(TRISC, 0x90);
    pic.write_data(SPBRG, 0x4F);
    pic.write_data(TXSTA, txsta | TXSTA_TXEN | TXSTA_BRGH);
    pic.write_data(RCSTA, RCSTA_SPEN);
}

fn tx_levels(events: &[PinEvent]) -> Vec<(u64, bool)> {
    events
        .iter()
        .filter(|e| e.port == Port::C && e.changed & 0x40 != 0)
        .map(|e| (e.t, e.level & 0x40 != 0))
        .collect()
}

#[test]
fn nine_bit_transmit_sends_tx9d() {
    let mut pic = with_board(MidiLoopback::new(), &[]);
    usart(&mut pic, TXSTA_TX9 | TXSTA_TX9D);
    pic.write_data(TXREG, 0xA5);
    pic.run_until(BIT + 12 * BIT);
    assert_eq!(pic.board().sent, [(BIT, 0x1A5)]);
    // 0x1A5 LSb first: start 0, 1 0 1 0 0 1 0 1, bit 8 = 1, stop 1.
    let tx: Vec<(u64, bool)> = tx_levels(&pic.board().pin_events)
        .into_iter()
        .filter(|&(t, _)| t > 0)
        .collect();
    let edges: Vec<(u64, bool)> = [
        (0, false),
        (1, true),
        (2, false),
        (3, true),
        (4, false),
        (6, true),
        (7, false),
        (8, true),
    ]
    .into_iter()
    .map(|(i, l)| (BIT + i * BIT, l))
    .collect();
    assert_eq!(tx, edges);
    assert_ne!(pic.peek_data(TXSTA) & TXSTA_TRMT, 0);
}

#[test]
fn clearing_txen_aborts_the_frame() {
    let mut pic = with_board(MidiLoopback::new(), &[]);
    usart(&mut pic, 0);
    pic.enable_pin_trace();
    pic.write_data(TXREG, 0x00);
    pic.write_data(TXREG, 0x00); // queued in TXREG
    pic.run_until(BIT + 2 * BIT);
    pic.write_data(TXSTA, TXSTA_BRGH);
    assert_eq!(pic.peek_data(PIR1) & PIR1_TXIF, 0);
    let t_abort = pic.now();
    pic.run_until(20 * BIT);
    let tx = tx_levels(&pic.take_pin_trace());
    // Start bit at BIT, low through the data bits, back high at the abort.
    assert_eq!(tx, [(BIT, false), (t_abort, true)]);
    assert_eq!(pic.board().sent.len(), 1, "the queued byte is dropped");
    assert_ne!(pic.peek_data(TXSTA) & TXSTA_TRMT, 0);
}

#[test]
fn clearing_spen_aborts_transmit_and_receive() {
    let mut pic = with_board(MidiLoopback::new(), &[]);
    usart(&mut pic, 0);
    pic.write_data(RCSTA, RCSTA_SPEN | RCSTA_CREN);
    pic.write_data(TXREG, 0x00);
    pic.run_until(BIT + 3 * BIT);
    pic.write_data(RCSTA, 0);
    assert_eq!(pic.peek_data(PIR1) & PIR1_TXIF, 0);
    pic.run_until(30 * BIT);
    assert_eq!(pic.peek_data(PIR1) & PIR1_RCIF, 0, "nothing received");
    assert_eq!(pic.peek_data(RCSTA), 0);
    // Re-enabling SPEN with TXEN still set lets a new byte go out.
    pic.write_data(RCSTA, RCSTA_SPEN);
    pic.write_data(TXREG, 0x42);
    pic.run_until(50 * BIT);
    assert_eq!(pic.board().sent.last().map(|&(_, d)| d), Some(0x42));
}

#[test]
fn clearing_cren_drops_a_frame_in_progress() {
    let mut pic = with_board(MidiLoopback::new(), &[]);
    usart(&mut pic, 0);
    pic.write_data(RCSTA, RCSTA_SPEN | RCSTA_CREN);
    pic.write_data(TXREG, 0x5A);
    pic.run_until(BIT + 4 * BIT);
    pic.write_data(RCSTA, RCSTA_SPEN);
    pic.run_until(20 * BIT);
    assert_eq!(pic.peek_data(PIR1) & PIR1_RCIF, 0);
    assert_eq!(pic.read_data(RCREG), 0, "empty FIFO reads 0");
}

// ------------------------------------------------------------------ TMR2 / TMR3 access

#[test]
fn tmr2_register_reads_and_writes() {
    let mut pic = chip(&[]);
    pic.write_data(PR2, 99);
    pic.write_data(T2CON, T2CON_TMR2ON);
    pic.run_cycles(150);
    assert_eq!(pic.read_data(TMR2), 50);
    assert_eq!(pic.peek_data(TMR2), 50);
    // A TMR2 write restarts the count from the written value.
    pic.write_data(TMR2, 90);
    pic.run_cycles(5);
    assert_eq!(pic.read_data(TMR2), 95);
    pic.run_cycles(10);
    assert_eq!(pic.read_data(TMR2), 5);
}

#[test]
fn tmr3_register_reads() {
    let mut pic = chip(&[]);
    pic.write_data(T3CON, 0x01); // on, prescale 1, internal clock, 8-bit reads
    pic.run_cycles(0x1234);
    let lo = pic.read_data(TMR3L);
    let hi = pic.read_data(TMR3H);
    assert_eq!(u16::from(hi) << 8 | u16::from(lo), 0x1234);
    // Writing TMR3H then TMR3L loads both.
    pic.write_data(TMR3H, 0xFF);
    pic.write_data(TMR3L, 0xF0);
    pic.run_cycles(0x20);
    assert_ne!(pic.peek_data(PIR2) & PIR2_TMR3IF, 0);
    assert_eq!(pic.peek_data(TMR3L), 0x10);
    assert_eq!(pic.peek_data(TMR3H), 0x00);
}

// ------------------------------------------------------------------ board helpers

#[test]
fn null_board_defaults() {
    let mut b = NullBoard;
    let xfer = SpiTransfer {
        t_start: 0,
        t_end: 32,
        mosi: 1,
        miso: 0,
        half_period: 2,
        ckp: false,
        cke: false,
        smp: false,
    };
    assert!(!b.spi_byte_mode());
    assert_eq!(b.spi_byte(&xfer), 0xFF);
    assert_eq!(b.analog_input(0, 0), 0);
    assert_eq!(b.read_port(Port::B, 0), 0xFF);
    assert_eq!(b.next_input_change(0), None);
}

#[test]
fn uart_wave_queues_frames_and_reports_idle() {
    let mut wave = UartWave::new(100);
    assert_eq!(wave.bit_time(), 100);
    assert!(wave.is_idle());
    assert!(wave.level_at(0));
    // 0xFF: only the start bit is low.
    let end = wave.send(50, &[0xFF, 0x00]);
    assert_eq!(end, 50 + 2000);
    assert!(!wave.is_idle());
    // A later send starts after the queued data, not at the requested time.
    assert_eq!(wave.send(0, &[0xFF]), end + 1000);
    assert_eq!(wave.next_change_after(0), Some(50));
    assert_eq!(wave.next_change_after(50), Some(150));
    assert!(!wave.level_at(50));
    assert!(wave.level_at(150));
    // Second frame 0x00: low from its start bit through bit 7, high at the stop bit.
    assert!(!wave.level_at(1050));
    assert!(!wave.level_at(1949));
    assert!(wave.level_at(1950));
    assert!(!wave.level_at(end));
    assert!(wave.level_at(end + 100));
    assert!(wave.is_idle());
    assert_eq!(wave.next_change_after(0), None);
}

#[test]
fn port_indices_follow_port_order() {
    for (i, p) in Port::ALL.into_iter().enumerate() {
        assert_eq!(p.index(), i);
    }
    assert_eq!(Port::ALL, [Port::A, Port::B, Port::C, Port::D, Port::E]);
}
