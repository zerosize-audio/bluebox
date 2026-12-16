//! Lock-step differential tests verifying that the Cranelift PIC18 JIT matches the
//! interpreter on every register, flag, RAM byte, stack slot, cycle count and board event.

#![cfg(feature = "jit")]

use pic18::{
    Board, ConfigWords, FirmwareImage, NullBoard, Pic18, PinEvent, Port, SpiTransfer, asm, sfr,
};

fn run_pair(words: &[u16], cycles: u64) {
    let make = |jit: bool| {
        let mut p = Pic18::new(NullBoard, ConfigWords::default());
        p.load_words(0, words);
        p.set_jit(jit);
        p
    };
    let (mut a, mut b) = (make(true), make(false));
    let mut t = 0u64;
    let end = 4 * cycles;
    let step = (end / 17).max(4);
    while t < end {
        t = (t + step).min(end);
        a.run_until(t);
        b.run_until(t);
        assert_eq!(
            (
                a.now(),
                a.pc(),
                a.w(),
                a.status(),
                a.bsr(),
                a.stack_pointer(),
                a.tos()
            ),
            (
                b.now(),
                b.pc(),
                b.w(),
                b.status(),
                b.bsr(),
                b.stack_pointer(),
                b.tos()
            ),
            "CPU state mismatch at t={t}"
        );
        assert_eq!(
            [a.fsr(0), a.fsr(1), a.fsr(2)],
            [b.fsr(0), b.fsr(1), b.fsr(2)],
            "FSR mismatch at t={t}"
        );
        assert_eq!(a.stats(), b.stats(), "stats mismatch at t={t}");
        for addr in 0..0x600u16 {
            assert_eq!(
                a.peek_data(addr),
                b.peek_data(addr),
                "GPR 0x{addr:03X} mismatch at t={t}"
            );
        }
        assert_eq!(
            (a.peek_data(sfr::PRODL), a.peek_data(sfr::PRODH)),
            (b.peek_data(sfr::PRODL), b.peek_data(sfr::PRODH)),
            "PROD mismatch at t={t}"
        );
    }
}

#[test]
fn jit_matches_interpreter_on_alu_indirect_banked_movff_and_calls() {
    // Exercises ALU flags, banked GPRs, FSR/INDF/POSTINC/POSTDEC/PREINC/PLUSW,
    // MOVFF, RCALL/RETURN, RETLW, skips (over 1- and 2-word ops), and loops past HOT.
    let prog = asm::program([
        // Init loop counter in 0x20 = 40 (exceeds HOT threshold so JIT compiles and runs).
        asm::movlw(40).into(),
        asm::movwf(0x20, asm::ACCESS).into(),
        asm::movlw(0x13).into(),
        asm::movwf(0x21, asm::ACCESS).into(),
        asm::clrf(0x22, asm::ACCESS).into(),
        // Main loop head (word 5, byte 0x0A):
        asm::movlb(2).into(),
        asm::movf(0x21, asm::W, asm::ACCESS).into(),
        asm::addlw(0x37).into(),
        asm::movwf(0x40, asm::BANKED).into(), // RAM[0x240]
        asm::sublw(0xA5).into(),
        asm::iorwf(0x40, asm::F, asm::BANKED).into(),
        asm::xorlw(0x5A).into(),
        asm::andwf(0x40, asm::W, asm::BANKED).into(),
        asm::addwf(0x22, asm::F, asm::ACCESS).into(),
        asm::rrcf(0x22, asm::F, asm::ACCESS).into(),
        asm::rlcf(0x21, asm::F, asm::ACCESS).into(),
        asm::swapf(0x21, asm::W, asm::ACCESS).into(),
        asm::mullw(0x07).into(),
        // Indirect write & read via FSR0 (POSTINC0 / POSTDEC0 / PLUSW0)
        asm::lfsr(0, 0x0100).into(),
        asm::movff(sfr::PRODL, sfr::POSTINC0).into(),
        asm::movff(sfr::PRODH, sfr::INDF0).into(),
        asm::movlw(0xFF).into(), // -1 signed for PLUSW0 -> 0x0100
        asm::addwf((sfr::PLUSW0 & 0xFF) as u8, asm::W, asm::ACCESS).into(),
        asm::movwf(0x23, asm::ACCESS).into(),
        // RCALL small helper at +4 words
        asm::rcall(4).into(),
        asm::addwf(0x21, asm::F, asm::ACCESS).into(),
        asm::decfsz(0x20, asm::F, asm::ACCESS).into(),
        asm::goto(0x0A).into(),
        asm::bra(-1).into(),
        // Helper subroutine:
        asm::incf(0x23, asm::F, asm::ACCESS).into(),
        asm::retlw(0x11).into(),
    ]);
    run_pair(&prog, 4_000);
}

#[derive(Default)]
struct TraceBoard {
    spi: Vec<u8>,
    pins: Vec<PinEvent>,
}

impl Board for TraceBoard {
    fn pin_event(&mut self, ev: &PinEvent) {
        self.pins.push(*ev);
    }

    fn spi_byte(&mut self, x: &SpiTransfer) -> u8 {
        self.spi.push(x.mosi);
        !0xF0
    }

    fn read_port(&mut self, _port: Port, _t: u64) -> u8 {
        0xFF
    }
}

#[test]
fn jit_matches_interpreter_on_the_real_firmware() {
    let Ok(dir) = std::env::var("BLUEBOX_OS_DIR") else {
        return;
    };
    let path = std::path::Path::new(&dir).join("main.hex");
    let Ok(text) = std::fs::read_to_string(&path) else {
        return;
    };
    let img = FirmwareImage::from_hex(&text).expect("valid main.hex");
    let make = |jit: bool| {
        let mut p = Pic18::new(TraceBoard::default(), ConfigWords::default());
        p.load_image(&img);
        p.set_jit(jit);
        p
    };
    let (mut jit_pic, mut interp_pic) = (make(true), make(false));
    let mut t = 0u64;
    for k in 0..400u64 {
        t += 20_000 + (k * 3_571) % 40_000;
        jit_pic.run_until(t);
        interp_pic.run_until(t);
        assert_eq!(
            (
                jit_pic.now(),
                jit_pic.pc(),
                jit_pic.w(),
                jit_pic.status(),
                jit_pic.bsr(),
                jit_pic.stack_pointer(),
                jit_pic.tos(),
            ),
            (
                interp_pic.now(),
                interp_pic.pc(),
                interp_pic.w(),
                interp_pic.status(),
                interp_pic.bsr(),
                interp_pic.stack_pointer(),
                interp_pic.tos(),
            ),
            "CPU state mismatch at chunk {k}"
        );
        assert_eq!(
            jit_pic.stats(),
            interp_pic.stats(),
            "stats mismatch at chunk {k}"
        );
        assert_eq!(
            (&jit_pic.board().spi, &jit_pic.board().pins),
            (&interp_pic.board().spi, &interp_pic.board().pins),
            "board mismatch at chunk {k}"
        );
    }
}

/// Compiles asynchronously on a worker thread: run in short chunks, giving the worker
/// time between them, so the endless test loop is executed compiled for most chunks.
/// Compares every GPR with the interpreter after each chunk.
fn run_pair_compiled(prepare: impl Fn(&mut Pic18<NullBoard>), words: &[u16]) {
    let make = |jit: bool| {
        let mut p = Pic18::new(NullBoard, ConfigWords::default());
        p.set_jit(jit);
        prepare(&mut p);
        p.load_words(0, words);
        p
    };
    let (mut a, mut b) = (make(true), make(false));
    for k in 0..200u64 {
        let t = a.now() + 4 * 200;
        a.run_until(t);
        b.run_until(t);
        assert_eq!(
            (a.now(), a.pc(), a.w()),
            (b.now(), b.pc(), b.w()),
            "chunk {k}"
        );
        for addr in 0..0x600u16 {
            assert_eq!(
                a.peek_data(addr),
                b.peek_data(addr),
                "GPR 0x{addr:03X}, chunk {k}"
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// The USART status registers are computed (live TRMT, FERR, OERR, RX9D), not stored:
/// compiled reads and bit read-modify-writes of them must see what the interpreter sees.
/// The overrun-clear idiom (`BCF RCSTA,CREN` / `BSF RCSTA,CREN`) must keep SPEN set.
#[test]
fn jit_reads_and_modifies_usart_status_like_the_interpreter() {
    let txsta = (sfr::TXSTA & 0xFF) as u8;
    let rcsta = (sfr::RCSTA & 0xFF) as u8;
    let prog = asm::program([
        asm::movlw(sfr::TXSTA_TXEN | sfr::TXSTA_BRGH).into(),
        asm::movwf(txsta, asm::ACCESS).into(),
        asm::movlw(sfr::RCSTA_SPEN | sfr::RCSTA_CREN).into(),
        asm::movwf(rcsta, asm::ACCESS).into(),
        // Endless loop from word 4 (byte 0x08).
        asm::bcf(rcsta, 4, asm::ACCESS).into(),
        asm::bsf(rcsta, 4, asm::ACCESS).into(),
        asm::bsf(txsta, 5, asm::ACCESS).into(),
        asm::movf(rcsta, asm::W, asm::ACCESS).into(),
        asm::movwf(0x30, asm::ACCESS).into(),
        asm::movf(txsta, asm::W, asm::ACCESS).into(),
        asm::movwf(0x31, asm::ACCESS).into(),
        asm::incf(0x32, asm::F, asm::ACCESS).into(),
        asm::goto(0x08).into(),
    ]);
    run_pair_compiled(|_| {}, &prog);
    let mut p = Pic18::new(NullBoard, ConfigWords::default());
    p.load_words(0, &prog);
    p.run_until(4 * 200);
    assert_eq!(p.peek_data(0x30), sfr::RCSTA_SPEN | sfr::RCSTA_CREN);
    assert_eq!(
        p.peek_data(0x31),
        sfr::TXSTA_TXEN | sfr::TXSTA_BRGH | sfr::TXSTA_TRMT
    );
}

/// A power-on reset clears the output latches; compiled code reading `LATx` afterwards must
/// see 0, as the interpreter does, even though RAM survives the reset.
#[test]
fn jit_sees_cleared_latches_after_power_on_reset() {
    let latb = (sfr::LATB & 0xFF) as u8;
    let set = asm::program([
        asm::movlw(0x55).into(),
        asm::movwf(latb, asm::ACCESS).into(),
        asm::bra(-1).into(),
    ]);
    let read = asm::program([
        // Endless loop from word 0.
        asm::movf(latb, asm::W, asm::ACCESS).into(),
        asm::movwf(0x30, asm::ACCESS).into(),
        asm::incf(0x31, asm::F, asm::ACCESS).into(),
        asm::bra(-4).into(),
    ]);
    run_pair_compiled(
        |p| {
            p.load_words(0, &set);
            p.run_until(400);
            p.reset(pic18::ResetKind::PowerOn);
        },
        &read,
    );
}
