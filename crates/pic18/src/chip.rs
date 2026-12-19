//! The [`Pic18`] chip: CPU state, data/program memory, the event scheduler, the run
//! loop, resets and interrupt arbitration.

use crate::board::{Board, PinEvent, Port};
use crate::config::{ConfigWords, Timing};
use crate::hex::{EEPROM_SIZE, FLASH_SIZE, FirmwareImage};
use crate::loops::Loop;
use crate::mssp::Mssp;
use crate::nvm::Nvm;
use crate::ports::Ports;
use crate::sfr::*;
use crate::timers::{Counter, Timer2};
use crate::usart::Usart;

/// Execution state of the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuState {
    /// Fetching and executing instructions.
    Running,
    /// After `SLEEP`; the oscillator is stopped until a wake-up event.
    Sleeping,
    /// Instruction fetch is halted until the given Fosc time (flash self-programming, or
    /// oscillator restart after a wake-up). Peripherals keep running.
    Stalled {
        /// Fosc time at which execution resumes.
        until: u64,
    },
}

/// Kind of device reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetKind {
    /// Power-on reset.
    PowerOn,
    /// External MCLR reset.
    Mclr,
    /// `RESET` instruction.
    Instruction,
    /// Watchdog time-out in run mode.
    Watchdog,
    /// Stack full (31st push) with `STVREN` set.
    StackFull,
    /// Stack underflow with `STVREN` set.
    StackUnderflow,
}

/// Counters collected while running.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stats {
    /// Instructions executed (a skipped instruction is not counted).
    pub instructions: u64,
    /// High-priority (0x0008) interrupt vectorings.
    pub irq_high: u64,
    /// Low-priority (0x0018) interrupt vectorings.
    pub irq_low: u64,
    /// Executions of words that are not PIC18FXX2 instructions (they act as NOP).
    pub invalid_opcodes: u64,
    /// `(pc, opcode)` of the first invalid opcode.
    pub first_invalid: Option<(u32, u16)>,
    /// Pushes that set STKFUL (the 31st push, or a push onto a full stack).
    pub stack_overflows: u64,
    /// Pops from an empty stack.
    pub stack_underflows: u64,
    /// Resets of any kind after power-on.
    pub resets: u64,
    /// Writes by instructions to each SFR, index = address − 0xF80.
    pub sfr_writes: [u64; 128],
}

impl Default for Stats {
    fn default() -> Self {
        Self {
            instructions: 0,
            irq_high: 0,
            irq_low: 0,
            invalid_opcodes: 0,
            first_invalid: None,
            stack_overflows: 0,
            stack_underflows: 0,
            resets: 0,
            sfr_writes: [0; 128],
        }
    }
}

/// Scheduled event sources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Ev {
    Tmr0,
    Tmr1,
    Tmr2,
    Tmr3,
    UsartTx,
    UsartTxif,
    UsartRx,
    Spi,
    Nvm,
    Wdt,
    Board,
    IntSync,
    Adc,
}

const N_EV: usize = 13;
const EVS: [Ev; N_EV] = [
    Ev::Tmr0,
    Ev::Tmr1,
    Ev::Tmr2,
    Ev::Tmr3,
    Ev::UsartTx,
    Ev::UsartTxif,
    Ev::UsartRx,
    Ev::Spi,
    Ev::Nvm,
    Ev::Wdt,
    Ev::Board,
    Ev::IntSync,
    Ev::Adc,
];

/// Number of data-memory bytes implemented as GPR (banks 0–5).
pub(crate) const GPR_END: u16 = 0x600;
/// Effective address that reads 0 and ignores writes (indirect access to an INDF).
pub(crate) const NULL_EA: u16 = 0x1000;
pub(crate) const PC_MASK: u32 = 0x1F_FFFE;

/// Rounds a Fosc time up to the next instruction-cycle boundary.
pub(crate) const fn round_up4(t: u64) -> u64 {
    (t + 3) & !3
}

/// A PIC18F452 attached to a [`Board`].
///
/// Time is counted in oscillator cycles (Fosc); an instruction cycle is 4 of them.
///
/// # Examples
///
/// ```
/// use pic18::{asm, ConfigWords, NullBoard, Pic18};
///
/// let mut pic = Pic18::new(NullBoard, ConfigWords::default());
/// pic.load_words(0, &[asm::movlw(0x2A), asm::addlw(0x01), asm::bra(-1)]);
/// pic.run_instructions(2);
/// assert_eq!(pic.w(), 0x2B);
/// assert_eq!(pic.now(), 8); // two single-cycle instructions
/// ```
#[allow(clippy::struct_excessive_bools)]
pub struct Pic18<B: Board> {
    pub(crate) board: B,
    pub(crate) config: ConfigWords,
    pub(crate) timing: Timing,

    // --- CPU ---
    pub(crate) pc: u32,
    pub(crate) w: u8,
    pub(crate) status: u8,
    pub(crate) bsr: u8,
    pub(crate) fsr: [u16; 3],
    pub(crate) fsr_pending: Option<(usize, u16)>,
    pub(crate) stack: [u32; 32],
    pub(crate) sp: u8,
    pub(crate) stk_flags: u8,
    pub(crate) shadow: [u8; 3],
    pub(crate) pclath: u8,
    pub(crate) pclatu: u8,
    pub(crate) tblptr: u32,
    pub(crate) tablat: u8,
    pub(crate) pc_written: bool,
    pub(crate) pcl_latch_inhibit: bool,

    // --- memories ---
    pub(crate) ram: Box<[u8; 0x1000]>,
    pub(crate) flash: Box<[u8]>,
    pub(crate) flash_words: Box<[u16]>,
    pub(crate) id: [u8; 8],
    pub(crate) eeprom: [u8; EEPROM_SIZE],

    // --- time ---
    pub(crate) now: u64,
    pub(crate) ctx_t: u64,
    pub(crate) state: CpuState,
    pub(crate) irq_pending: bool,
    pub(crate) irq_hold: bool,
    pub(crate) events: [u64; N_EV],
    pub(crate) active_events: u16,
    pub(crate) next_event: u64,
    pub(crate) board_t: u64,
    pub(crate) input_sampled_at: u64,
    pub(crate) in_service: bool,
    pub(crate) osc_off: bool,

    // --- peripherals ---
    pub(crate) tmr0: Counter,
    pub(crate) tmr0h_buf: u8,
    pub(crate) tmr1: Counter,
    pub(crate) tmr1h_buf: u8,
    pub(crate) tmr3: Counter,
    pub(crate) tmr3h_buf: u8,
    pub(crate) tmr2: Timer2,
    pub(crate) usart: Usart,
    pub(crate) mssp: Mssp,
    pub(crate) nvm: Nvm,
    pub(crate) ports: Ports,
    pub(crate) wdt_base: u64,
    pub(crate) int_sync_mask: [u8; 2],

    pub(crate) stats: Stats,
    pub(crate) trace: Option<Vec<PinEvent>>,

    // --- busy-loop fast-forwarding (see `loops`) ---
    /// Decoded loop shape per flash word (loop heads only).
    pub(crate) loops: Box<[Loop]>,
    /// The last instruction was a backward `BRA`.
    pub(crate) back_branch: bool,
    /// End of the current [`Self::run_until`] (0 outside it: no fast-forwarding).
    pub(crate) ff_end: u64,
    /// Fast-forwarding is allowed ([`Self::set_fast_forward`]).
    pub(crate) ff_enabled: bool,
    #[cfg(feature = "jit")]
    pub(crate) jit: Option<Box<crate::jit::PicJit>>,
    #[cfg(feature = "jit")]
    pub(crate) jit_enabled: bool,
    #[cfg(feature = "jit")]
    pub(crate) jit_dirty: bool,
    #[cfg(feature = "jit")]
    pub(crate) jit_end: u64,
}

impl<B: Board> Pic18<B> {
    /// A powered-on chip with erased flash and EEPROM, held at the reset vector.
    #[must_use]
    pub fn new(board: B, config: ConfigWords) -> Self {
        Self::with_timing(board, config, Timing::default())
    }

    /// Like [`Self::new`] with explicit [`Timing`].
    #[must_use]
    pub fn with_timing(board: B, config: ConfigWords, timing: Timing) -> Self {
        let mut pic = Self {
            board,
            config,
            timing,
            pc: 0,
            w: 0,
            status: 0,
            bsr: 0,
            fsr: [0; 3],
            fsr_pending: None,
            stack: [0; 32],
            sp: 0,
            stk_flags: 0,
            shadow: [0; 3],
            pclath: 0,
            pclatu: 0,
            tblptr: 0,
            tablat: 0,
            pc_written: false,
            pcl_latch_inhibit: false,
            ram: Box::new([0; 0x1000]),
            flash: vec![0xFF; FLASH_SIZE].into_boxed_slice(),
            flash_words: vec![0xFFFF; FLASH_SIZE / 2].into_boxed_slice(),
            id: [0xFF; 8],
            eeprom: [0xFF; EEPROM_SIZE],
            now: 0,
            ctx_t: 0,
            state: CpuState::Running,
            irq_pending: false,
            irq_hold: false,
            events: [u64::MAX; N_EV],
            active_events: 0,
            next_event: u64::MAX,
            board_t: 0,
            input_sampled_at: 0,
            in_service: false,
            osc_off: false,
            tmr0: Counter::default(),
            tmr0h_buf: 0,
            tmr1: Counter::default(),
            tmr1h_buf: 0,
            tmr3: Counter::default(),
            tmr3h_buf: 0,
            tmr2: Timer2::default(),
            usart: Usart::default(),
            mssp: Mssp::default(),
            nvm: Nvm::default(),
            ports: Ports::default(),
            wdt_base: 0,
            int_sync_mask: [0; 2],
            stats: Stats::default(),
            trace: None,
            loops: vec![Loop::Unknown; FLASH_SIZE / 2].into_boxed_slice(),
            back_branch: false,
            ff_end: 0,
            ff_enabled: true,
            #[cfg(feature = "jit")]
            jit: None,
            #[cfg(feature = "jit")]
            jit_enabled: true,
            #[cfg(feature = "jit")]
            jit_dirty: false,
            #[cfg(feature = "jit")]
            jit_end: 0,
        };
        pic.reset(ResetKind::PowerOn);
        pic
    }

    // ------------------------------------------------------------------ loading

    /// Loads a firmware image (flash, IDs, and EEPROM / configuration when present) and
    /// performs a power-on reset.
    pub fn load_image(&mut self, img: &FirmwareImage) {
        self.flash.copy_from_slice(&img.flash);
        self.id = img.id;
        if let Some(cfg) = img.config {
            self.config = cfg;
        }
        if let Some(ee) = &img.eeprom {
            self.eeprom.copy_from_slice(ee);
        }
        self.forget_loops();
        self.reset(ResetKind::PowerOn);
    }

    /// Copies `bytes` into flash at byte address `addr` (no reset).
    ///
    /// # Panics
    ///
    /// If the range exceeds the 32 KB flash.
    pub fn load_program(&mut self, addr: usize, bytes: &[u8]) {
        self.flash[addr..addr + bytes.len()].copy_from_slice(bytes);
        self.forget_loops();
    }

    /// Writes instruction words (little-endian) into flash at byte address `addr`.
    ///
    /// # Panics
    ///
    /// If the range exceeds the 32 KB flash.
    pub fn load_words(&mut self, addr: usize, words: &[u16]) {
        for (i, w) in words.iter().enumerate() {
            self.flash[addr + 2 * i..addr + 2 * i + 2].copy_from_slice(&w.to_le_bytes());
        }
        self.forget_loops();
    }

    // ------------------------------------------------------------------ accessors

    /// The board.
    pub const fn board(&self) -> &B {
        &self.board
    }

    /// The board, mutably. Call [`Self::refresh_board`] after changing its input schedule.
    pub const fn board_mut(&mut self) -> &mut B {
        &mut self.board
    }

    /// Re-reads the board's next input change (needed after the board was modified from
    /// outside between runs; the run functions do this on entry).
    pub fn refresh_board(&mut self) {
        self.refresh_board_event();
    }

    /// Consumes the chip, returning the board.
    pub fn into_board(self) -> B {
        self.board
    }

    /// Configuration words in effect.
    pub const fn config(&self) -> &ConfigWords {
        &self.config
    }

    /// Timing parameters.
    pub const fn timing(&self) -> &Timing {
        &self.timing
    }

    /// Current Fosc time (start of the next instruction cycle).
    pub const fn now(&self) -> u64 {
        self.now
    }

    /// Current instruction-cycle count (`now / 4`).
    pub const fn tcy(&self) -> u64 {
        self.now / 4
    }

    /// Program counter (address of the next instruction).
    pub const fn pc(&self) -> u32 {
        self.pc
    }

    /// Sets the program counter (bit 0 is cleared).
    pub const fn set_pc(&mut self, pc: u32) {
        self.pc = pc & PC_MASK;
    }

    /// WREG.
    pub const fn w(&self) -> u8 {
        self.w
    }

    /// Sets WREG.
    pub const fn set_w(&mut self, w: u8) {
        self.w = w;
    }

    /// STATUS (N OV Z DC C in bits 4..0).
    pub const fn status(&self) -> u8 {
        self.status
    }

    /// Sets STATUS.
    pub const fn set_status(&mut self, s: u8) {
        self.status = s & 0x1F;
    }

    /// BSR.
    pub const fn bsr(&self) -> u8 {
        self.bsr
    }

    /// FSR`n` (12 bits).
    pub const fn fsr(&self, n: usize) -> u16 {
        self.fsr[n]
    }

    /// Stack pointer (0..=31).
    pub const fn stack_pointer(&self) -> u8 {
        self.sp
    }

    /// Top-of-stack entry (0 when the stack is empty).
    pub const fn tos(&self) -> u32 {
        self.stack[self.sp as usize]
    }

    /// Stack entry `level` (1..=31).
    pub const fn stack_entry(&self, level: usize) -> u32 {
        self.stack[level]
    }

    /// 22-bit table pointer.
    pub const fn tblptr(&self) -> u32 {
        self.tblptr
    }

    /// Table latch.
    pub const fn tablat(&self) -> u8 {
        self.tablat
    }

    /// Fast-register-stack shadows `[WS, STATUSS, BSRS]`.
    pub const fn shadows(&self) -> [u8; 3] {
        self.shadow
    }

    /// CPU state.
    pub const fn state(&self) -> CpuState {
        self.state
    }

    /// Run statistics.
    pub const fn stats(&self) -> &Stats {
        &self.stats
    }

    /// Program flash (32 KB).
    pub fn flash(&self) -> &[u8] {
        &self.flash
    }

    /// Data EEPROM.
    pub const fn eeprom(&self) -> &[u8; EEPROM_SIZE] {
        &self.eeprom
    }

    /// Data EEPROM, mutably.
    pub const fn eeprom_mut(&mut self) -> &mut [u8; EEPROM_SIZE] {
        &mut self.eeprom
    }

    /// Whether [`Self::run_until`] may skip iterations of busy loops (on by default).
    /// The result is the same either way: the iterations skipped are those that the
    /// interpreter would have executed, with the same state, time and instruction count
    /// (see the `loops` module); turning it off only makes runs slower.
    pub fn set_fast_forward(&mut self, on: bool) {
        if self.ff_enabled != on {
            self.ff_enabled = on;
            #[cfg(feature = "jit")]
            self.invalidate_jit();
        }
    }

    /// Starts recording every [`PinEvent`] (in addition to passing it to the board).
    pub fn enable_pin_trace(&mut self) {
        self.trace.get_or_insert_with(Vec::new);
    }

    /// Takes the recorded pin events.
    pub fn take_pin_trace(&mut self) -> Vec<PinEvent> {
        self.trace.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Reads a data-memory byte as an instruction would, with all side effects (e.g.
    /// reading RCREG pops the FIFO). Indirect registers are resolved through their FSR.
    pub fn read_data(&mut self, addr: u16) -> u8 {
        self.ctx_t = self.now;
        let ea = self.resolve(addr & 0xFFF);
        let v = self.read(ea);
        self.commit_fsr();
        v
    }

    /// Writes a data-memory byte as an instruction would, with all side effects.
    pub fn write_data(&mut self, addr: u16, value: u8) {
        self.ctx_t = self.now;
        let ea = self.resolve(addr & 0xFFF);
        self.commit_fsr();
        self.write(ea, value);
    }

    /// Reads a data-memory byte without side effects (timers are computed for the current
    /// time, FIFOs are not popped, PCLATH is not updated).
    pub fn peek_data(&self, addr: u16) -> u8 {
        self.peek_sfr(addr & 0xFFF)
    }

    /// Value of an SFR register's raw storage, a GPR, or the computed value of a timer.
    pub(crate) fn peek_sfr(&self, addr: u16) -> u8 {
        let c = self.now / 4;
        match addr {
            a if a < 0xF80 => self.ram[a as usize],
            TOSU => (self.tos() >> 16) as u8,
            TOSH => (self.tos() >> 8) as u8,
            TOSL => self.tos() as u8,
            STKPTR => self.stk_flags | self.sp,
            PCLATU => self.pclatu,
            PCLATH => self.pclath,
            PCL => self.pc as u8,
            TBLPTRU => (self.tblptr >> 16) as u8,
            TBLPTRH => (self.tblptr >> 8) as u8,
            TBLPTRL => self.tblptr as u8,
            TABLAT => self.tablat,
            FSR0H => (self.fsr[0] >> 8) as u8,
            FSR0L => self.fsr[0] as u8,
            FSR1H => (self.fsr[1] >> 8) as u8,
            FSR1L => self.fsr[1] as u8,
            FSR2H => (self.fsr[2] >> 8) as u8,
            FSR2L => self.fsr[2] as u8,
            WREG => self.w,
            BSR => self.bsr,
            STATUS => self.status,
            TMR0L => self.peek_tmr0(c) as u8,
            TMR0H => self.tmr0h_buf,
            TMR1L => self.peek_tmr13(1, c) as u8,
            TMR1H => self.peek_tmr13h(1, c),
            TMR3L => self.peek_tmr13(3, c) as u8,
            TMR3H => self.peek_tmr13h(3, c),
            TMR2 => self.peek_tmr2(c),
            SSPBUF => self.mssp.buf,
            RCREG => self.usart.fifo_top().map_or(0, |e| e.data as u8),
            TXSTA => self.txsta_value(),
            RCSTA => self.rcsta_value(),
            EECON2 => 0,
            TRISA | TRISB | TRISC | TRISD => {
                self.ports.tris[(addr - TRISA) as usize]
                    & self.port_mask(Port::ALL[(addr - TRISA) as usize])
            }
            TRISE => self.ports.trise_hi | (self.ports.tris[4] & 7),
            LATA..=LATE => {
                self.ports.lat[(addr - LATA) as usize]
                    & self.port_mask(Port::ALL[(addr - LATA) as usize])
            }
            PORTA..=PORTE => self.peek_port(Port::ALL[(addr - PORTA) as usize]),
            _ => self.ram[addr as usize],
        }
    }

    // ------------------------------------------------------------------ memory map

    /// Effective address of file operand `f` with access bit `a`; indirect registers are
    /// resolved through their FSR (the FSR update is queued until [`Self::commit_fsr`]).
    #[inline]
    pub(crate) fn ea(&mut self, f: u8, banked: bool) -> u16 {
        let addr = if banked {
            u16::from(self.bsr) << 8 | u16::from(f)
        } else if f < 0x80 {
            u16::from(f)
        } else {
            0xF00 | u16::from(f)
        };
        self.resolve(addr)
    }

    #[inline]
    pub(crate) fn resolve(&mut self, addr: u16) -> u16 {
        if (0xFDB..=0xFEF).contains(&addr) && addr & 7 >= 3 {
            self.resolve_indirect(addr)
        } else {
            addr
        }
    }

    fn resolve_indirect(&mut self, addr: u16) -> u16 {
        let n = 2 - usize::from((addr - 0xFD8) >> 3);
        let fsr = self.fsr[n];
        let target = match addr & 7 {
            7 => fsr,
            6 => {
                self.fsr_pending = Some((n, fsr.wrapping_add(1) & 0xFFF));
                fsr
            }
            5 => {
                self.fsr_pending = Some((n, fsr.wrapping_sub(1) & 0xFFF));
                fsr
            }
            4 => {
                let t = fsr.wrapping_add(1) & 0xFFF;
                self.fsr_pending = Some((n, t));
                t
            }
            _ => fsr.wrapping_add_signed(i16::from(self.w as i8)) & 0xFFF,
        };
        if (0xFDB..=0xFEF).contains(&target) && target & 7 >= 3 {
            NULL_EA
        } else {
            target
        }
    }

    /// Applies a queued FSR post/pre-modification.
    #[inline]
    pub(crate) fn commit_fsr(&mut self) {
        if let Some((n, v)) = self.fsr_pending.take() {
            self.fsr[n] = v;
        }
    }

    /// Reads an effective address.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn read(&mut self, ea: u16) -> u8 {
        if ea < 0xF80 {
            self.ram[ea as usize]
        } else {
            self.read_sfr(ea)
        }
    }

    /// Writes an effective address.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn write(&mut self, ea: u16, v: u8) {
        if ea < GPR_END {
            self.ram[ea as usize] = v;
        } else if (0xF80..0x1000).contains(&ea) {
            self.stats.sfr_writes[(ea - 0xF80) as usize] += 1;
            self.write_sfr(ea, v);
        }
    }

    pub(crate) fn read_sfr(&mut self, addr: u16) -> u8 {
        match addr {
            SSPBUF => return self.read_sspbuf(),
            STATUS => return self.status,
            WREG => return self.w,
            BSR => return self.bsr,
            FSR0L => return self.fsr[0] as u8,
            FSR0H => return (self.fsr[0] >> 8) as u8,
            FSR1L => return self.fsr[1] as u8,
            FSR1H => return (self.fsr[1] >> 8) as u8,
            FSR2L => return self.fsr[2] as u8,
            FSR2H => return (self.fsr[2] >> 8) as u8,
            TABLAT => return self.tablat,
            TBLPTRL => return self.tblptr as u8,
            TBLPTRH => return (self.tblptr >> 8) as u8,
            TBLPTRU => return (self.tblptr >> 16) as u8,
            PCLATH => return self.pclath,
            PCLATU => return self.pclatu,
            INTCON | PIR1 | PIR2 | SSPSTAT | PRODL | PRODH => return self.ram[addr as usize],
            LATA..=LATE => {
                return self.ports.lat[(addr - LATA) as usize]
                    & self.port_mask(Port::ALL[(addr - LATA) as usize]);
            }
            _ => {}
        }
        self.ctx_t = self.now;
        let c = self.now / 4;
        match addr {
            PCL => {
                if !self.pcl_latch_inhibit {
                    self.pclath = (self.pc >> 8) as u8;
                    self.pclatu = (self.pc >> 16) as u8 & 0x1F;
                }
                self.pc as u8
            }
            TMR0L => self.read_tmr0l(c),
            TMR1L => self.read_tmr13l(1, c),
            TMR1H => self.read_tmr13h(1, c),
            TMR3L => self.read_tmr13l(3, c),
            TMR3H => self.read_tmr13h(3, c),
            TMR2 => self.read_tmr2(c),
            SSPBUF => self.read_sspbuf(),
            RCREG => self.read_rcreg(),
            PORTA..=PORTE => self.read_port_reg(Port::ALL[(addr - PORTA) as usize]),
            NULL_EA => 0,
            _ => self.peek_sfr(addr),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn write_sfr(&mut self, addr: u16, v: u8) {
        // Hot pure-register SFRs need neither ctx_t nor cycle division.
        match addr {
            FSR2L => {
                self.fsr[2] = (self.fsr[2] & 0xF00) | u16::from(v);
                return;
            }
            FSR2H => {
                self.fsr[2] = (self.fsr[2] & 0xFF) | u16::from(v & 0x0F) << 8;
                return;
            }
            FSR1L => {
                self.fsr[1] = (self.fsr[1] & 0xF00) | u16::from(v);
                return;
            }
            FSR1H => {
                self.fsr[1] = (self.fsr[1] & 0xFF) | u16::from(v & 0x0F) << 8;
                return;
            }
            FSR0L => {
                self.fsr[0] = (self.fsr[0] & 0xF00) | u16::from(v);
                return;
            }
            FSR0H => {
                self.fsr[0] = (self.fsr[0] & 0xFF) | u16::from(v & 0x0F) << 8;
                return;
            }
            PRODH | PRODL | SSPADD | SSPCON2 | ADRESH | ADRESL | CCPR1H | CCPR1L | CCPR2H
            | CCPR2L => {
                self.ram[addr as usize] = v;
                return;
            }
            WREG => {
                self.w = v;
                return;
            }
            BSR => {
                self.bsr = v & 0x0F;
                return;
            }
            STATUS => {
                self.status = v & 0x1F;
                return;
            }
            TABLAT => {
                self.tablat = v;
                return;
            }
            TBLPTRL => {
                self.tblptr = (self.tblptr & 0x3F_FF00) | u32::from(v);
                return;
            }
            TBLPTRH => {
                self.tblptr = (self.tblptr & 0x3F_00FF) | u32::from(v) << 8;
                return;
            }
            TBLPTRU => {
                self.tblptr = (self.tblptr & 0x00_FFFF) | u32::from(v & 0x3F) << 16;
                return;
            }
            PCLATH => {
                self.pclath = v;
                return;
            }
            PCLATU => {
                self.pclatu = v & 0x1F;
                return;
            }
            _ => {}
        }
        self.ctx_t = self.now;
        let c = self.now / 4;
        match addr {
            TOSU => self.set_tos((self.tos() & 0x00_FFFF) | u32::from(v & 0x1F) << 16),
            TOSH => self.set_tos((self.tos() & 0x1F_00FF) | u32::from(v) << 8),
            TOSL => self.set_tos((self.tos() & 0x1F_FF00) | u32::from(v)),
            STKPTR => {
                // ASSUMPTION(ref): STKFUL/STKUNF are "R/C": writing 0 clears, 1 is ignored.
                self.stk_flags &= v & 0xC0;
                self.sp = v & 0x1F;
            }
            PCL => {
                self.pc =
                    (u32::from(self.pclatu) << 16 | u32::from(self.pclath) << 8 | u32::from(v))
                        & PC_MASK;
                self.pc_written = true;
            }
            INTCON => {
                self.ram[addr as usize] = v;
                self.rb_mismatch_check();
                self.update_irq();
            }
            INTCON2 => {
                self.ram[addr as usize] = v & 0xF5;
                self.update_irq();
            }
            INTCON3 => {
                self.ram[addr as usize] = v & 0xDB;
                self.update_irq();
            }
            TMR0H => self.tmr0h_buf = v,
            TMR0L => self.write_tmr0l(c, v),
            T0CON => self.write_t0con(c, v),
            OSCCON => self.ram[addr as usize] = v & 0x01,
            WDTCON => {
                self.ram[addr as usize] = v & 0x01;
                self.schedule_wdt();
            }
            RCON => {
                // TO and PD are read-only.
                let ro = RCON_TO | RCON_PD;
                self.ram[addr as usize] = (self.ram[addr as usize] & ro) | (v & 0x93 & !ro);
                self.update_irq();
            }
            TMR1L => self.write_tmr13l(1, c, v),
            TMR1H => self.write_tmr13h(1, c, v),
            T1CON => self.write_txcon(1, c, v & 0xBF),
            TMR3L => self.write_tmr13l(3, c, v),
            TMR3H => self.write_tmr13h(3, c, v),
            T3CON => self.write_txcon(3, c, v),
            TMR2 => self.write_tmr2(c, v),
            PR2 => self.write_pr2(c, v),
            T2CON => self.write_t2con(c, v & 0x7F),
            SSPBUF => self.write_sspbuf(v),
            SSPSTAT => {
                self.ram[addr as usize] = (self.ram[addr as usize] & 0x3F) | (v & 0xC0);
            }
            SSPCON1 => self.write_sspcon1(v),
            ADCON0 => self.write_adcon0(v & 0xFD),
            ADCON1 => {
                self.ram[addr as usize] = v & 0xCF;
                self.update_all_ports();
            }
            LVDCON | CCP1CON | CCP2CON => self.ram[addr as usize] = v & 0x3F,
            SPBRG => self.write_spbrg(v),
            TXREG => self.write_txreg(v),
            TXSTA => self.write_txsta(v),
            RCSTA => self.write_rcsta(v),
            EEADR | EEDATA => {
                if !self.nvm.ee_busy {
                    self.ram[addr as usize] = v;
                }
            }
            EECON2 => self.write_eecon2(v),
            EECON1 => self.write_eecon1(v),
            IPR2 | PIR2 | PIE2 => {
                self.ram[addr as usize] = v & 0x1F;
                self.update_irq();
            }
            PIR1 => {
                // TXIF and RCIF are read-only (hardware status of TXREG/RCREG).
                let ro = PIR1_TXIF | PIR1_RCIF;
                self.ram[addr as usize] = (self.ram[addr as usize] & ro) | (v & !ro);
                self.update_irq();
            }
            IPR1 | PIE1 => {
                self.ram[addr as usize] = v;
                self.update_irq();
            }
            TRISA..=TRISD => self.write_tris(Port::ALL[(addr - TRISA) as usize], v),
            TRISE => {
                // IBF/OBF are read-only, IBOV and PSPMODE writable (PSP is register-only).
                self.ports.trise_hi = (self.ports.trise_hi & 0xC0) | (v & 0x30);
                self.write_tris(Port::E, v & 0x07);
            }
            LATA..=LATE => self.write_lat(Port::ALL[(addr - LATA) as usize], v),
            PORTA..=PORTE => self.write_lat(Port::ALL[(addr - PORTA) as usize], v),
            // Unimplemented SFR addresses and read-only registers.
            _ => {}
        }
    }

    // ------------------------------------------------------------------ program memory

    /// Fetches the instruction word at byte address `addr` (0 above the flash).
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn fetch(&self, addr: u32) -> u16 {
        let idx = (addr >> 1) as usize;
        if idx < FLASH_SIZE / 2 {
            self.flash_words[idx]
        } else {
            0
        }
    }

    pub(crate) fn sync_flash_words(&mut self) {
        for (dst, src) in self
            .flash_words
            .iter_mut()
            .zip(self.flash.as_chunks::<2>().0)
        {
            *dst = u16::from_le_bytes(*src);
        }
    }

    // ------------------------------------------------------------------ stack

    fn set_tos(&mut self, v: u32) {
        // ASSUMPTION(ref): with SP = 0 there is no stack RAM; TOS writes are ignored.
        if self.sp != 0 {
            self.stack[self.sp as usize] = v & 0x1F_FFFF;
        }
    }

    /// Pushes a return address. Returns `false` if a stack-full reset was taken.
    pub(crate) fn push(&mut self, addr: u32) -> bool {
        if self.sp >= 31 {
            // Already full: STVREN = 0 keeps SP at 31 and does not overwrite entry 31.
            self.stats.stack_overflows += 1;
            self.stk_flags |= STKPTR_STKFUL;
            if self.config.stvren() {
                self.reset(ResetKind::StackFull);
                return false;
            }
            return true;
        }
        self.sp += 1;
        self.stack[self.sp as usize] = addr & 0x1F_FFFF;
        if self.sp == 31 {
            self.stk_flags |= STKPTR_STKFUL;
            self.stats.stack_overflows += 1;
            if self.config.stvren() {
                self.reset(ResetKind::StackFull);
                return false;
            }
        }
        true
    }

    /// Pops a return address (0 and STKUNF on underflow). `None` if an underflow reset
    /// was taken.
    pub(crate) fn pop(&mut self) -> Option<u32> {
        if self.sp == 0 {
            self.stats.stack_underflows += 1;
            self.stk_flags |= STKPTR_STKUNF;
            if self.config.stvren() {
                self.reset(ResetKind::StackUnderflow);
                return None;
            }
            return Some(0);
        }
        let v = self.stack[self.sp as usize];
        self.sp -= 1;
        Some(v)
    }

    // ------------------------------------------------------------------ scheduler

    #[inline]
    pub(crate) fn schedule(&mut self, ev: Ev, t: u64) {
        let i = ev as usize;
        self.events[i] = t;
        self.active_events |= 1u16 << i;
        if t < self.next_event {
            self.next_event = t;
        }
    }

    #[inline]
    pub(crate) fn cancel(&mut self, ev: Ev) {
        let i = ev as usize;
        let old = self.events[i];
        self.events[i] = u64::MAX;
        self.active_events &= !(1u16 << i);
        if old == self.next_event {
            let mut bt = u64::MAX;
            let mut m = self.active_events;
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                m &= m - 1;
                bt = bt.min(self.events[k]);
            }
            self.next_event = bt;
        }
    }

    /// Runs every event due at or before `upto`, in time order.
    pub(crate) fn service(&mut self, upto: u64) {
        if self.next_event > upto {
            return;
        }
        let was = self.in_service;
        self.in_service = true;
        loop {
            let mut best = 0;
            let mut bt = u64::MAX;
            let mut second_t = u64::MAX;
            let mut m = self.active_events;
            while m != 0 {
                let i = m.trailing_zeros() as usize;
                m &= m - 1;
                let t = self.events[i];
                if t < bt {
                    second_t = bt;
                    bt = t;
                    best = i;
                } else if t < second_t {
                    second_t = t;
                }
            }
            if bt > upto {
                self.next_event = bt;
                break;
            }
            self.events[best] = u64::MAX;
            self.active_events &= !(1u16 << best);
            self.next_event = second_t;
            self.ctx_t = bt;
            self.dispatch(EVS[best], bt);
            if self.next_event > upto {
                break;
            }
        }
        self.in_service = was;
        self.ctx_t = self.now;
    }

    fn dispatch(&mut self, ev: Ev, t: u64) {
        match ev {
            Ev::Tmr0 => self.tmr0_event(t),
            Ev::Tmr1 => self.tmr13_event(1, t),
            Ev::Tmr3 => self.tmr13_event(3, t),
            Ev::Tmr2 => self.tmr2_event(t),
            Ev::UsartTx => self.usart_tx_event(t),
            Ev::UsartTxif => self.usart_txif_event(t),
            Ev::UsartRx => self.usart_rx_event(t),
            Ev::Spi => self.spi_event(t),
            Ev::Nvm => self.nvm_event(t),
            Ev::Wdt => self.wdt_event(t),
            Ev::Board => self.board_input_event(t),
            Ev::IntSync => self.int_sync_event(),
            Ev::Adc => self.adc_event(t),
        }
    }

    /// Board time: never earlier than any time already given to the board.
    #[inline]
    pub(crate) fn board_time(&mut self, t: u64) -> u64 {
        if t > self.board_t {
            self.board_t = t;
        }
        self.board_t
    }

    pub(crate) fn refresh_board_event(&mut self) {
        match self.board.next_input_change(self.input_sampled_at) {
            Some(t) => self.schedule(Ev::Board, t),
            None => self.cancel(Ev::Board),
        }
    }

    fn board_input_event(&mut self, t: u64) {
        let t = self.board_time(t);
        self.sample_inputs(t);
        self.input_sampled_at = t;
        self.refresh_board_event();
    }

    // ------------------------------------------------------------------ run loop

    /// Runs until the Fosc time reaches `t_end` (the last instruction may end later).
    pub fn run_until(&mut self, t_end: u64) {
        self.refresh_board_event();
        if self.ff_enabled {
            self.ff_end = t_end;
        }
        while self.now < t_end {
            if self.next_event <= self.now {
                self.service(self.now);
                if self.now >= t_end {
                    break;
                }
            }
            if self.state == CpuState::Running && !self.irq_pending && !self.irq_hold {
                let mut stop = t_end.min(self.next_event);
                while self.now < stop {
                    #[cfg(feature = "jit")]
                    if self.jit_enabled && self.run_jit(t_end, stop) {
                        if self.irq_pending || self.state != CpuState::Running {
                            break;
                        }
                        stop = t_end.min(self.next_event);
                        continue;
                    }
                    self.execute();
                    if self.irq_pending || self.state != CpuState::Running {
                        break;
                    }
                    stop = t_end.min(self.next_event);
                }
            } else if !self.tick(t_end) {
                break;
            }
        }
        self.ff_end = 0;
        self.settle();
    }

    /// Processes every event due at the current time, so that the observable state is
    /// the state at [`Self::now`].
    fn settle(&mut self) {
        if self.next_event <= self.now {
            self.service(self.now);
        }
    }

    /// Runs for `tcy` instruction cycles.
    pub fn run_cycles(&mut self, tcy: u64) {
        self.run_until(self.now + 4 * tcy);
    }

    /// Executes `n` instructions (interrupt vectorings do not count). Returns early if
    /// the chip sleeps with no pending event.
    pub fn run_instructions(&mut self, n: u64) {
        self.refresh_board_event();
        let target = self.stats.instructions + n;
        while self.stats.instructions < target {
            if !self.tick(u64::MAX) {
                break;
            }
        }
        self.settle();
    }

    /// Runs until the PC equals `pc` at an instruction boundary, or `max_tcy` cycles
    /// elapse. Returns `true` if the PC was reached.
    pub fn run_to_pc(&mut self, pc: u32, max_tcy: u64) -> bool {
        self.refresh_board_event();
        let end = self.now + 4 * max_tcy;
        while self.now < end {
            if self.pc == pc && self.state == CpuState::Running {
                break;
            }
            if !self.tick(end) {
                break;
            }
        }
        self.settle();
        self.pc == pc
    }

    /// Executes one instruction (or one interrupt vectoring), first advancing through any
    /// stall or sleep. Returns the number of instruction cycles it took, or `None` if the
    /// chip sleeps with nothing scheduled.
    pub fn step(&mut self) -> Option<u64> {
        self.refresh_board_event();
        loop {
            let before = self.now;
            let ran = self.state == CpuState::Running;
            if !self.tick(u64::MAX) {
                return None;
            }
            if ran && self.now > before {
                self.settle();
                return Some((self.now - before) / 4);
            }
        }
    }

    /// One scheduling quantum. Returns `false` if nothing can ever happen again.
    // Kept in the run loops: out of line it costs a call per instruction.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn tick(&mut self, t_end: u64) -> bool {
        if self.next_event <= self.now {
            self.service(self.now);
        }
        match self.state {
            CpuState::Running => {
                if self.irq_pending && !self.irq_hold {
                    self.take_interrupt();
                } else {
                    self.irq_hold = false;
                    self.ctx_t = self.now;
                    self.execute();
                    if self.back_branch {
                        self.back_branch = false;
                        let i = (self.pc >> 1) as usize;
                        if i < FLASH_SIZE / 2 && self.loops[i] != Loop::None {
                            self.fast_forward();
                        }
                    }
                }
                true
            }
            CpuState::Stalled { until } => {
                if self.now >= until {
                    self.state = CpuState::Running;
                } else {
                    let target = self.next_event.min(until).min(t_end);
                    self.now = round_up4(target).max(self.now + 4).min(round_up4(until));
                }
                true
            }
            CpuState::Sleeping => {
                // Nothing executes: jump to the next event (or the end of the run).
                let target = self.next_event.min(t_end);
                if target == u64::MAX {
                    return false;
                }
                self.now = round_up4(target).max(self.now + 4);
                true
            }
        }
    }

    // ------------------------------------------------------------------ interrupts

    /// Recomputes the pending-interrupt state and wakes the chip from SLEEP if any
    /// enabled source has its flag set.
    #[inline]
    pub(crate) fn update_irq(&mut self) {
        let ic = self.ram[INTCON as usize];
        let ic2 = self.ram[INTCON2 as usize];
        let ic3 = self.ram[INTCON3 as usize];
        let p1 = self.ram[PIR1 as usize] & self.ram[PIE1 as usize];
        let p2 = self.ram[PIR2 as usize] & self.ram[PIE2 as usize] & 0x1F;
        let tmr0 = ic & INTCON_TMR0IE != 0 && ic & INTCON_TMR0IF != 0;
        let int0 = ic & INTCON_INT0IE != 0 && ic & INTCON_INT0IF != 0;
        let rb = ic & INTCON_RBIE != 0 && ic & INTCON_RBIF != 0;
        let int1 = ic3 & INTCON3_INT1IE != 0 && ic3 & INTCON3_INT1IF != 0;
        let int2 = ic3 & INTCON3_INT2IE != 0 && ic3 & INTCON3_INT2IF != 0;
        let any = tmr0 || int0 || rb || int1 || int2 || p1 != 0 || p2 != 0;
        let glob_high = ic & INTCON_GIEH != 0;
        let glob_low = ic & INTCON_GIEL != 0;
        self.irq_pending = if self.ram[RCON as usize] & RCON_IPEN != 0 {
            let (hi, lo) = self.priority_requests(tmr0, int0, rb, int1, int2, p1, p2, ic2, ic3);
            glob_high && (hi || (lo && glob_low))
        } else {
            let core = tmr0 || int0 || rb || int1 || int2;
            glob_high && (core || (glob_low && (p1 != 0 || p2 != 0)))
        };
        if any && self.state == CpuState::Sleeping {
            self.wake();
        }
    }

    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn priority_requests(
        &self,
        tmr0: bool,
        int0: bool,
        rb: bool,
        int1: bool,
        int2: bool,
        p1: u8,
        p2: u8,
        ic2: u8,
        ic3: u8,
    ) -> (bool, bool) {
        let ipr1 = self.ram[IPR1 as usize];
        let ipr2 = self.ram[IPR2 as usize];
        let t0p = ic2 & INTCON2_TMR0IP != 0;
        let rbp = ic2 & INTCON2_RBIP != 0;
        let i1p = ic3 & INTCON3_INT1IP != 0;
        let i2p = ic3 & INTCON3_INT2IP != 0;
        let hi = int0
            || (tmr0 && t0p)
            || (rb && rbp)
            || (int1 && i1p)
            || (int2 && i2p)
            || p1 & ipr1 != 0
            || p2 & ipr2 != 0;
        let lo = (tmr0 && !t0p)
            || (rb && !rbp)
            || (int1 && !i1p)
            || (int2 && !i2p)
            || p1 & !ipr1 != 0
            || p2 & !ipr2 != 0;
        (hi, lo)
    }

    /// Vectors to the highest-priority pending interrupt (two instruction cycles).
    fn take_interrupt(&mut self) {
        let ic = self.ram[INTCON as usize];
        let (vector, clear) = if self.ram[RCON as usize] & RCON_IPEN == 0 {
            (0x08, INTCON_GIEH)
        } else {
            let ic2 = self.ram[INTCON2 as usize];
            let ic3 = self.ram[INTCON3 as usize];
            let p1 = self.ram[PIR1 as usize] & self.ram[PIE1 as usize];
            let p2 = self.ram[PIR2 as usize] & self.ram[PIE2 as usize] & 0x1F;
            let (hi, _) = self.priority_requests(
                ic & INTCON_TMR0IE != 0 && ic & INTCON_TMR0IF != 0,
                ic & INTCON_INT0IE != 0 && ic & INTCON_INT0IF != 0,
                ic & INTCON_RBIE != 0 && ic & INTCON_RBIF != 0,
                ic3 & INTCON3_INT1IE != 0 && ic3 & INTCON3_INT1IF != 0,
                ic3 & INTCON3_INT2IE != 0 && ic3 & INTCON3_INT2IF != 0,
                p1,
                p2,
                ic2,
                ic3,
            );
            if hi {
                (0x08, INTCON_GIEH)
            } else {
                (0x18, INTCON_GIEL)
            }
        };
        if vector == 0x08 {
            self.stats.irq_high += 1;
        } else {
            self.stats.irq_low += 1;
        }
        self.shadow = [self.w, self.status, self.bsr];
        self.ram[INTCON as usize] = ic & !clear;
        if self.push(self.pc) {
            self.pc = vector;
        }
        self.now += 8;
        self.update_irq();
    }

    /// True if any source has both its flag and its enable bit set (SLEEP wake condition).
    pub(crate) fn any_enabled_flag(&self) -> bool {
        let ic = self.ram[INTCON as usize];
        let ic3 = self.ram[INTCON3 as usize];
        (ic >> 3) & ic & 0x07 != 0
            || ((ic3 >> 3) & ic3 & 0x03) != 0
            || self.ram[PIR1 as usize] & self.ram[PIE1 as usize] != 0
            || self.ram[PIR2 as usize] & self.ram[PIE2 as usize] & 0x1F != 0
    }

    pub(crate) fn set_flag(&mut self, reg: u16, mask: u8) {
        let r = &mut self.ram[reg as usize];
        if *r & mask != mask {
            *r |= mask;
            if self.state != CpuState::Running
                || match reg {
                    PIR1 => self.ram[PIE1 as usize] & mask != 0,
                    PIR2 => self.ram[PIE2 as usize] & mask != 0,
                    _ => true,
                }
            {
                self.update_irq();
            }
        }
    }

    pub(crate) fn clear_flag(&mut self, reg: u16, mask: u8) {
        let r = &mut self.ram[reg as usize];
        if *r & mask != 0 {
            *r &= !mask;
            self.update_irq();
        }
    }

    // ------------------------------------------------------------------ sleep / WDT

    pub(crate) fn enter_sleep(&mut self) {
        let c = self.now / 4 + 1;
        self.set_clock_running(c, false);
        self.state = CpuState::Sleeping;
    }

    fn wake(&mut self) {
        let t = round_up4(self.ctx_t.max(self.now));
        self.state = CpuState::Stalled {
            until: t + round_up4(self.timing.wake_delay),
        };
        self.irq_hold = true;
        self.set_clock_running(t / 4, true);
    }

    pub(crate) fn wdt_on(&self) -> bool {
        self.config.wdt_enabled() || self.ram[WDTCON as usize] & 1 != 0
    }

    pub(crate) fn clear_wdt(&mut self) {
        self.wdt_base = self.now;
        self.schedule_wdt();
    }

    pub(crate) fn schedule_wdt(&mut self) {
        if self.wdt_on() {
            let period = self.timing.wdt_period * u64::from(self.config.wdt_postscale());
            self.schedule(Ev::Wdt, self.wdt_base + period.max(1));
        } else {
            self.cancel(Ev::Wdt);
        }
    }

    fn wdt_event(&mut self, t: u64) {
        if !self.wdt_on() {
            return;
        }
        if self.state == CpuState::Sleeping {
            // WDT wake-up: TO = 0, PD = 0, continue after SLEEP.
            self.ram[RCON as usize] &= !(RCON_TO | RCON_PD);
            self.ctx_t = t;
            self.wake();
            self.irq_hold = true;
            self.wdt_base = t;
            self.schedule_wdt();
        } else {
            self.now = round_up4(t.max(self.now));
            self.reset(ResetKind::Watchdog);
        }
    }

    // ------------------------------------------------------------------ reset

    /// Applies a device reset (DS39564C Table 3-3). RAM, flash and EEPROM are kept.
    #[allow(clippy::too_many_lines)]
    pub fn reset(&mut self, kind: ResetKind) {
        let por = kind == ResetKind::PowerOn;
        if !por {
            self.stats.resets += 1;
        }
        let c = self.now / 4;
        self.pc = 0;
        self.state = CpuState::Running;
        self.irq_hold = false;
        self.fsr_pending = None;
        self.pclath = 0;
        self.pclatu = 0;
        self.tblptr = 0;
        self.tablat = 0;
        self.bsr = 0;
        self.sp = 0;
        match kind {
            ResetKind::PowerOn => {
                self.stk_flags = 0;
                self.stack = [0; 32];
            }
            ResetKind::StackFull => self.stk_flags |= STKPTR_STKFUL,
            ResetKind::StackUnderflow => self.stk_flags |= STKPTR_STKUNF,
            _ => {}
        }
        // RCON per Table 3-2.
        let rcon = self.ram[RCON as usize] & 0x1F;
        self.ram[RCON as usize] = match kind {
            ResetKind::PowerOn => RCON_RI | RCON_TO | RCON_PD,
            ResetKind::Mclr | ResetKind::StackFull | ResetKind::StackUnderflow => rcon,
            ResetKind::Instruction => rcon & !RCON_RI,
            ResetKind::Watchdog => (rcon & !(RCON_TO | RCON_PD)) | RCON_PD,
        };
        let ram = &mut self.ram;
        let set = |ram: &mut [u8; 0x1000], a: u16, v: u8| ram[a as usize] = v;
        set(ram, INTCON, ram[INTCON as usize] & INTCON_RBIF);
        if por {
            set(ram, INTCON, 0);
        }
        set(ram, INTCON2, 0xF5);
        set(ram, INTCON3, 0xC0);
        set(ram, T0CON, 0xFF);
        set(ram, OSCCON, 0);
        set(ram, LVDCON, 0x05);
        set(ram, WDTCON, 0);
        if por {
            set(ram, T1CON, 0);
            set(ram, T3CON, 0);
        }
        set(ram, PR2, 0xFF);
        set(ram, T2CON, 0);
        set(ram, SSPADD, 0);
        set(ram, SSPSTAT, 0);
        set(ram, SSPCON1, 0);
        set(ram, SSPCON2, 0);
        set(ram, ADCON0, 0);
        set(ram, ADCON1, 0);
        set(ram, CCP1CON, 0);
        set(ram, CCP2CON, 0);
        set(ram, SPBRG, 0);
        set(ram, TXREG, 0);
        set(ram, TXSTA, 0x02);
        set(ram, RCSTA, 0);
        set(ram, EEADR, 0);
        set(ram, EEDATA, 0);
        set(ram, IPR2, 0x1F);
        set(ram, PIR2, 0);
        set(ram, PIE2, 0);
        set(ram, IPR1, 0xFF);
        set(ram, PIR1, 0);
        set(ram, PIE1, 0);
        // EECON1: xx-0 x000 / uu-0 u000; WRERR set if a write was interrupted.
        let ee = ram[EECON1 as usize];
        let wrerr = if self.nvm.ee_busy || self.nvm.stalled {
            EECON1_WRERR
        } else {
            0
        };
        ram[EECON1 as usize] = if por {
            0
        } else {
            (ee & (EECON1_EEPGD | EECON1_CFGS | EECON1_WRERR)) | wrerr
        };
        // Timers.
        self.tmr0 = Counter::default();
        self.tmr0h_buf = 0;
        if por {
            self.tmr1 = Counter::default();
            self.tmr3 = Counter::default();
            self.tmr1h_buf = 0;
            self.tmr3h_buf = 0;
        }
        self.tmr2 = Timer2::default();
        for c_ in [&mut self.tmr0, &mut self.tmr1, &mut self.tmr3] {
            c_.synced = c;
            c_.hold = c;
        }
        self.tmr2.synced = c;
        self.usart = Usart::default();
        self.usart.brg_origin = self.now;
        self.mssp = Mssp::default();
        self.nvm = Nvm::default();
        // Ports: TRIS all input, PORTE/TRISE per table.
        self.ports.tris = [0x7F, 0xFF, 0xFF, 0xFF, 0x07];
        self.ports.trise_hi = 0;
        self.events = [u64::MAX; N_EV];
        self.active_events = 0;
        self.next_event = u64::MAX;
        self.int_sync_mask = [0; 2];
        self.wdt_base = self.now;
        self.osc_off = false;
        if por {
            self.ports = Ports::default();
            // The JIT reads LATx from its RAM mirror; clear it with the latches.
            self.ram[LATA as usize..=LATE as usize].fill(0);
        }
        self.apply_timer_config(c);
        self.schedule_wdt();
        self.update_all_ports();
        self.update_irq();
        self.refresh_board_event();
    }
}
