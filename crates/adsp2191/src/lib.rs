//! ADSP-2191 on-chip peripherals around the [`adsp219x`] core.
//!
//! [`Chip`] owns an [`adsp219x::Core`], the [`Peripherals`] and a [`Board`], and
//! implements [`adsp219x::Bus`] for the core. Each core cycle, the clock tree
//! ([`clock`]) decides whether an HCLK edge occurs (HCLK = CCLK or CCLK/2 per
//! `PLLCTL.IOSEL`); on each HCLK edge the board drives its pins and every peripheral
//! advances: timers ([`timer`]), SPI ([`spi`]), SPORTs ([`sport`]), flags ([`flags`]),
//! UART ([`uart`]), then the interrupt controller ([`sic`]) routes the source levels
//! onto IRPTL bits 4–15. DMA ([`dma`]) runs once per HCLK and steals core cycles for
//! each word it moves. External memory goes through the EMI ([`emi`]) to the board one
//! bus cycle at a time. [`boot`] is a functional model of the EPROM boot kernel.
//!
//! Page references are to the ADSP-219x/2191 DSP Hardware Reference (HWR, rev. 1.1).
//!
//! # Open questions
//!
//! Every modelling choice the manual leaves open is marked `ASSUMPTION(ref)` in the
//! code. Summary:
//!
//! 1. **Boot code → SYSCR** (`clock`): BMODE2 → SYSCR b0 (OPMODE), BMODE1:0 → b2:1.
//! 2. **PLL straps** (`clock`): Table B-1's PLLCTL 0x0010 is the all-straps-low value;
//!    MSEL/DF/BYPASS are latched from the pins. LOCKCNT resets to 0x200, counts CLKIN
//!    cycles and reads the remaining count while locking.
//! 3. **SYSCR writes** (`clock`): RMODE/OPMODE/PFMODE writable, BMODE read-only; a
//!    soft reset keeps PLLCTL/LOCKCNT.
//! 4. **SIC** (`sic`): a request is latched on the rising edge of its source; a falling
//!    source never withdraws an IRPTL bit.
//! 5. **Timers** (`timer`): the three GSR addresses are one global register; `PWM_OUT`
//!    period/width read back the buffered values; configuration writes are ignored
//!    while enabled.
//! 6. **SPI** (`spi`): RXS comes 2 HCLK after the last sampling edge ("a few");
//!    back-to-back CPHA = 0 slave words with SPISS held low start on the trailing edge.
//! 7. **SPORT** (`sport`): TCR/RCR writes only change SPEN while enabled; FSDIV/MCMC
//!    writes are ignored while enabled; underflow repeats the last word; in multichannel
//!    mode a frame sync during the last bit of a frame starts the next one after MFD
//!    edges.
//! 8. **Flags** (`flags`): one HCLK input synchronisation; FLAGC/FLAGS act on the
//!    edge latches of inputs; FLAG reads the polarity-corrected level or the latch;
//!    Table B-1's FSPRC/FSPRS and FSBERC/FSBERS pairs are treated as plain registers.
//! 9. **EMI reset** (`emi`): `E_STAT` reads 0x0200 (Table B-1 says 0x0300); MEMPG10/32
//!    reset to the default banking (0x4001/0xC080) rather than the table's 0; MS3CTL
//!    and IOMSCTL reset to 0 as tabled; EMISTAT always reads idle.
//! 10. **EMI timing** (`emi`): a bus cycle is (2 + ws)·2^CDS HCLK, waitstates count in
//!     the "waitstates"/"both" modes only (ACK is always ready); core latency is the
//!     fit `r·(n·A + h) + c`; writes are posted (1 stall cycle plus any pending write).
//! 11. **Boot ROM** (`emi`, `boot`): the ROM contents are not modelled (boot-space page
//!     0xFF reads 0); the EPROM kernel runs functionally. On a 16-bit boot device the
//!     stream is read as little-endian bytes of 16-bit words. 16-bit blocks loaded into
//!     24-bit memory land in bits 23:8 (`BootImage` keeps them zero-extended). No-boot
//!     modes jump to 0x010000 with default EMI settings.
//! 12. **DMA** (`dma`, `chip`): every access (descriptor loads and write-backs
//!     included) steals the core for its cost; the controller arbitrates once per HCLK;
//!     a HEAD without DOWN stops the channel until the next DR write (no polling);
//!     16-bit words go to bits 23:8 of 24-bit internal memory.
//! 13. **Sysregs** (`chip`): CNT0–3 (0x62–0x65) is the cycle counter, latched by a CNT0
//!     read; other unknown system registers read 0.
//! 14. **Unmodelled registers** (`peripherals`): DMA bus bridge, trace buffer, JTAG
//!     and reserved I/O addresses read back what was written.
//! 15. **UART** (`uart`): no modem inputs (MSR reads 0); TXD is not driven bit by bit,
//!     characters are timed and collected in `Uart::sent`.

#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

pub mod board;
pub mod boot;
pub mod chip;
pub mod clock;
pub mod dma;
pub mod emi;
pub mod flags;
pub mod peripherals;
pub mod sic;
pub mod spi;
pub mod sport;
pub mod timer;
pub mod uart;

pub use board::{Board, NullBoard, Pins, Space, SpiMaster, TdmCodec};
pub use boot::{BootError, BootReport};
pub use chip::{Chip, ChipConfig, ChipIo, ChipStats};
pub use clock::Straps;
pub use peripherals::{Peripherals, Touch};
pub use sic::Source;
pub use timer::TimerEvent;
