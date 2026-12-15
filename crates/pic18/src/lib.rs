//! Cycle-accurate PIC18F452 emulator.
//!
//! The model follows the Microchip PIC18FXX2 data sheet (DS39564C); a condensed reference
//! lives in `analysis/ref/pic18f452.md`.
//!
//! * **Core**: all 75 standard instructions with their exact encodings, flags and cycle
//!   counts (two-word instructions, 2-/3-cycle skips, PC-writing instructions), banked and
//!   access RAM, FSR0–2 with INDF/POSTINC/POSTDEC/PREINC/PLUSW, the 31-level return stack
//!   with STKFUL/STKUNF and STVREN, the fast register stack, TBLRD/TBLWT, PCLATH/PCLATU,
//!   PRODH:PRODL, two-level interrupt priority (IPEN, GIEH/GIEL, vectors 0x0008/0x0018),
//!   SLEEP, CLRWDT and the watchdog.
//! * **Time base**: Fosc cycles (40 MHz default); one instruction cycle (TCY) = 4 Fosc.
//!   Every peripheral event is scheduled at an exact Fosc time.
//! * **Peripherals**: ports A–E (pin-level [`Board`] interface with timestamped
//!   [`PinEvent`]s), Timer0–3, USART asynchronous mode (bit-level TX waveform and
//!   majority-sampled RX with FERR/OERR and the 2-deep FIFO), MSSP SPI master (every
//!   SCK/SDO edge timestamped, SDI sampled from the board), data EEPROM and flash
//!   self-programming (EECON1/EECON2 unlock, 8-byte holding registers, 64-byte row erase,
//!   CPU stall), INT0–2 and RB-change interrupts. The A/D converter and CCP modules are
//!   register-level only.
//! * **Firmware**: [`FirmwareImage`] parses Intel HEX (INHX32) or flat binaries.
//! * **Busy loops**: [`Pic18::run_until`] skips the iterations of a few polling and
//!   counting loop shapes that end before the next scheduled event, with the same
//!   result as interpreting them ([`Pic18::set_fast_forward`]).
//!
//! # Example
//!
//! ```
//! use pic18::{asm, ConfigWords, NullBoard, Pic18};
//!
//! let mut pic = Pic18::new(NullBoard, ConfigWords::default());
//! // Count down from 3 in 0x20 with DECFSZ; then spin.
//! pic.load_words(0, &[
//!     asm::movlw(3),
//!     asm::movwf(0x20, asm::ACCESS),
//!     asm::decfsz(0x20, asm::F, asm::ACCESS),
//!     asm::bra(-2),
//!     asm::bra(-1),
//! ]);
//! assert!(pic.run_to_pc(8, 100));
//! assert_eq!(pic.peek_data(0x20), 0);
//! // movlw, movwf, 2×(decfsz + bra), final decfsz skip = 1+1+2×3+2 TCY
//! assert_eq!(pic.tcy(), 10);
//! ```
//!
//! # Timing conventions
//!
//! An instruction that starts in instruction cycle `c` starts at Fosc time `4c`. Its data
//! reads and writes, port output changes and SFR side effects are all applied at `4c`.
//! Events (timer overflows, serial bit boundaries, SPI edges, board input changes) are
//! processed in time order before the instruction whose start time is at or after them;
//! flags they set are therefore seen by that instruction. Interrupt vectoring takes two
//! instruction cycles.
//!
//! # Open questions
//!
//! Points where the data sheet is ambiguous or silent; each is marked
//! `ASSUMPTION(ref)` (or `ASSUMPTION(DS39564C …)`) in the source.
//!
//! 1. **MSSP CKE**: the SSPSTAT register text and the SPI waveform figures disagree.
//!    Resolved as CKE = 1 → data valid before the first SCK edge, changing on the
//!    active→idle edge; CKE = 0 → data changes on the idle→active edge.
//! 2. **SPI start and idle**: the first SDO bit appears one TCY after the SSPBUF write;
//!    SDO keeps the last bit after a transfer and starts low when the module is enabled.
//!    With SSPM = 0011 the SCK half period is one TMR2 match period, phase ignored.
//! 3. **TMR0 write inhibit**: "inhibited for two instruction cycles" is modelled as
//!    dropping the ticks of the two cycles following the write cycle.
//! 4. **Timer start**: a timer switched on in cycle `c` counts the ticks of cycles ≥ `c`.
//!    External clock synchronisers (2 TCY) are not modelled; T1OSC is not modelled.
//! 5. **USART BRG phase**: the BRG restarts at an SPBRG write; a TXREG → TSR transfer takes
//!    one TCY and the start bit begins at the next BRG tick. RX start-bit detection is
//!    taken at the exact falling-edge time; the three majority samples are at the bit
//!    centre and ±1/16 bit.
//! 6. **USART pins**: with SPEN set the USART drives RC6 and RC7 is an input regardless of
//!    TRISC<7:6>.
//! 7. **TXIF** is modelled as "TXREG empty": cleared by a TXREG write, set at the
//!    TXREG → TSR transfer and when TXEN is set.
//! 8. **INTx latency**: the flag is set one TCY after the instruction-cycle boundary
//!    following the edge.
//! 9. **RETFIE with IPEN = 1** sets GIEH if it is clear, otherwise GIEL.
//! 10. **DAW**: C is set on a decimal carry and otherwise left unchanged.
//! 11. **Flash programming** ANDs the holding registers into the 8-byte block, resets the
//!     holding registers to 0xFF, and stalls the CPU for `Timing::flash_write` (TIW 2 ms).
//!     A configuration write takes the holding register selected by TBLPTR<2:0>. The
//!     55h/AAh unlock writes need not be in consecutive instructions.
//! 12. **Write-only instructions** (CLRF, SETF, MOVWF) do not perform the Q2 dummy read,
//!     so they have no read side effects.
//! 13. **PCL read** latches PCH/PCU into PCLATH/PCLATU except when the instruction's
//!     destination is PCL itself (ADDWF PCL,F keeps a pre-loaded PCLATH).
//! 14. **Invalid opcodes** execute as one-cycle NOPs and are counted in [`Stats`].
//! 15. **Power-up timers** (PWRT, OST, PLL lock) are not modelled at reset; wake from SLEEP
//!     costs `Timing::wake_delay` (1024 Tosc of the 10 MHz crystal = 4096 Fosc).
//! 16. **WDT period** is the typical 18 ms; peripherals that keep running in SLEEP
//!     (USART/MSSP slave, external timer clocks) are not modelled beyond flags.
//! 17. **Slave SPI, I²C, synchronous USART, PSP, CCP and A/D** are register-level only
//!     (the A/D completes after 12 TAD with a value from [`Board::analog_input`]).
//! 18. **RB-change latch** starts equal to the pin levels at power-on (no spurious RBIF).
//! 19. **TOS writes** with an empty stack (STKPTR = 0) are ignored.
//! 20. **Peripheral pins**: SCK/SDO levels come from the MSSP while their output enable
//!     stays under TRISC<3>/<5>; RA4 drives only low (open drain); pins configured as
//!     analog read 0; with T1OSCEN set RC0/RC1 are inputs.
//! 21. **Board time**: an instruction's port writes are reported at the start of its
//!     instruction cycle (`4c`); all callbacks reach the board in non-decreasing time.

// Register-level emulation narrows and reinterprets integers everywhere (bytes of
// 16/22-bit addresses, signed branch offsets), and every module refers to the SFR map.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::wildcard_imports,
    // Register and bit mnemonics (PORTx, LSb, INTx, ...) are not code identifiers.
    clippy::doc_markdown
)]

mod board;
mod chip;
mod config;
mod exec;
mod hex;
#[cfg(feature = "jit")]
mod jit;
mod loops;
mod mssp;
mod nvm;
mod ports;
mod timers;
mod usart;

pub mod asm;
pub mod sfr;

pub use board::{Board, MidiLoopback, NullBoard, PinEvent, Port, SpiTransfer, UartWave};
pub use chip::{CpuState, Pic18, ResetKind, Stats};
pub use config::{ConfigWords, Oscillator, Timing};
pub use exec::{is_invalid, is_two_word};
pub use hex::{FirmwareImage, HexError};
