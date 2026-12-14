//! Memory map and bus traffic: the internal 24/16-bit blocks, page registers, external,
//! I/O and system-register accesses, register masks and the inert defaults of [`Bus`].

use adsp219x::core::{
    Access, Bus, Core, Event, ExtRead, INTERNAL_WORDS, IrqLines, NullBus, Stats, names::*, sstat,
};
use adsp219x::decode;

/// Every bus call, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Call {
    Read(u32, Access),
    Write(u32, u32, Access),
    IoRead(u8, u16),
    IoWrite(u8, u16, u16),
    SysRead(u8),
    SysWrite(u8, u16),
}

#[derive(Default)]
struct Rec {
    calls: Vec<Call>,
    /// Value and waits every external read returns, unless `code` holds the address.
    ext: ExtRead,
    /// External words by address (instruction fetches and data).
    code: Vec<(u32, u32)>,
    write_waits: u32,
}

impl Bus for Rec {
    fn ext_read(&mut self, addr: u32, access: Access) -> ExtRead {
        self.calls.push(Call::Read(addr, access));
        match self.code.iter().find(|&&(a, _)| a == addr) {
            Some(&(_, value)) => ExtRead {
                value,
                waits: self.ext.waits,
            },
            None => self.ext,
        }
    }
    fn ext_write(&mut self, addr: u32, value: u32, access: Access) -> u32 {
        self.calls.push(Call::Write(addr, value, access));
        self.write_waits
    }
    fn io_read(&mut self, page: u8, addr: u16) -> u16 {
        self.calls.push(Call::IoRead(page, addr));
        0x5A5A
    }
    fn io_write(&mut self, page: u8, addr: u16, value: u16) {
        self.calls.push(Call::IoWrite(page, addr, value));
    }
    fn sysreg_read(&mut self, addr: u8) -> u16 {
        self.calls.push(Call::SysRead(addr));
        0x0BAD
    }
    fn sysreg_write(&mut self, addr: u8, value: u16) {
        self.calls.push(Call::SysWrite(addr, value));
    }
}

fn image(fill: u32) -> Box<[u32; INTERNAL_WORDS]> {
    vec![fill; INTERNAL_WORDS]
        .into_boxed_slice()
        .try_into()
        .expect("invariant: the vector has INTERNAL_WORDS elements")
}

fn core() -> Core {
    Core::new(&image(0))
}

/// Puts `words` at 0 followed by a NOP and runs them, stalls included, up to that NOP.
fn run<B: Bus>(c: &mut Core, bus: &mut B, words: &[u32]) {
    let mut end = 0u16;
    for &w in words {
        c.write_mem(end, w);
        end += 1;
    }
    c.write_mem(end, 0);
    c.set_pc(0);
    let start = c.cycles();
    loop {
        let e = c.step(bus).event;
        if matches!(e, Event::Exec { pc, .. } if pc == u32::from(end)) {
            break;
        }
        assert!(c.cycles() - start < 100, "program did not finish");
    }
}

const DM_READ_I0: u32 = 0x60_0000; // AX0 = DM(I0 += M0)
const DM_WRITE_I0: u32 = 0x68_0000; // DM(I0 += M0) = AX0
const PM_READ_I4: u32 = 0x15_E000; // AX0 = PM(I4 += M4)
const PM_WRITE_I4: u32 = 0x15_F000; // PM(I4 += M4) = AX0

#[test]
fn test_words_mean_what_the_tests_assume() {
    let t = |w| decode(w, 0).to_string();
    assert_eq!(t(DM_READ_I0), "AX0 = DM(I0 += M0)");
    assert_eq!(t(DM_WRITE_I0), "DM(I0 += M0) = AX0");
    assert_eq!(t(PM_READ_I4), "AX0 = PM(I4 += M4)");
    assert_eq!(t(PM_WRITE_I4), "PM(I4 += M4) = AX0");
}

#[test]
fn dm_bus_sees_bits_23_8_of_a_24_bit_block_and_whole_16_bit_words() {
    let mut c = core();
    c.write_mem(0x0100, 0xAB_CDEF);
    c.write_mem(0x8100, 0x1_2345); // 16-bit block keeps 16 bits
    assert_eq!(c.mem()[0x8100], 0x2345);
    c.set_reg(I0, 0x0100);
    c.set_reg(M0, 0x8000);
    c.set_reg(PX, 0x77);
    run(&mut c, &mut NullBus, &[DM_READ_I0]);
    assert_eq!(c.reg(AX0), 0xABCD);
    assert_eq!(c.reg(I0), 0x8100);
    assert_eq!(c.reg(PX), 0x77, "DM reads leave PX alone");
    run(&mut c, &mut NullBus, &[DM_READ_I0]);
    assert_eq!(c.reg(AX0), 0x2345);
}

#[test]
fn dm_writes_to_a_24_bit_block_zero_the_low_byte() {
    let mut c = core();
    c.write_mem(0x0200, 0xFF_FFFF);
    c.set_reg(I0, 0x0200);
    c.set_reg(M0, 0x8000);
    c.set_reg(AX0, 0x1234);
    run(&mut c, &mut NullBus, &[DM_WRITE_I0]);
    assert_eq!(c.mem()[0x0200], 0x12_3400);
    run(&mut c, &mut NullBus, &[DM_WRITE_I0]);
    assert_eq!(c.mem()[0x8200], 0x1234);
}

#[test]
fn pm_bus_exchanges_the_low_byte_through_px() {
    let mut c = core();
    c.write_mem(0x0300, 0xAB_CDEF);
    c.write_mem(0x8300, 0x4321);
    c.set_reg(I4, 0x0300);
    c.set_reg(M4, 0x8000);
    run(&mut c, &mut NullBus, &[PM_READ_I4]);
    assert_eq!((c.reg(AX0), c.reg(PX)), (0xABCD, 0xEF));
    // From a 16-bit block: the word itself, PX cleared.
    run(&mut c, &mut NullBus, &[PM_READ_I4]);
    assert_eq!((c.reg(AX0), c.reg(PX)), (0x4321, 0));

    c.set_reg(I4, 0x0400);
    c.set_reg(AX0, 0x1234);
    c.set_reg(PX, 0x56);
    run(&mut c, &mut NullBus, &[PM_WRITE_I4]);
    assert_eq!(c.mem()[0x0400], 0x12_3456);
    // To a 16-bit block only the register lands.
    run(&mut c, &mut NullBus, &[PM_WRITE_I4]);
    assert_eq!(c.mem()[0x8400], 0x1234);
}

#[test]
fn page_registers_route_dag_accesses_to_the_bus() {
    let mut c = core();
    let mut bus = Rec {
        ext: ExtRead {
            value: 0xBE_EF42,
            waits: 2,
        },
        write_waits: 3,
        ..Rec::default()
    };
    c.set_reg(DMPG1, 0x12);
    c.set_reg(DMPG2, 0x34);
    c.set_reg(I0, 0x5678);
    c.set_reg(M0, 1);
    c.set_reg(I4, 0x9ABC);
    c.set_reg(M4, 0xFFFF); // -1
    c.set_reg(AX0, 0x1357);
    c.set_reg(PX, 0x9A);
    for (a, w) in (0u16..).zip([DM_READ_I0, PM_READ_I4, DM_WRITE_I0, PM_WRITE_I4]) {
        c.write_mem(a, w);
    }
    // The NOP after the program executes once every wait has been served.
    while !matches!(c.step(&mut bus).event, Event::Exec { pc: 4, .. }) {}
    let cycles = c.cycles() - 1;
    // The PM read leaves AX0 = 0xBEEF and PX = 0x42 for the writes.
    assert_eq!(
        bus.calls,
        [
            Call::Read(0x12_5678, Access::Dm),
            Call::Read(0x34_9ABC, Access::Pm),
            Call::Write(0x12_5679, 0xBEEF, Access::Dm),
            Call::Write(0x34_9ABB, 0xBE_EF42, Access::Pm),
        ]
    );
    assert_eq!(c.reg(I0), 0x567A);
    assert_eq!(c.reg(I4), 0x9ABA);
    assert_eq!(c.stats().wait_stalls, 2 + 2 + 3 + 3);
    // Four instructions, ten wait states, and a fetch conflict for each PM-bus access.
    assert_eq!(c.stats().conflict_stalls, 2);
    assert_eq!(cycles, 4 + 10 + 2);
}

#[test]
fn direct_addressing_uses_dmpg1() {
    let mut c = core();
    let mut bus = Rec::default();
    c.set_reg(DMPG1, 0x01);
    c.set_reg(AR, 0x4242);
    // AR = DM(0x1234); DM(0x1234) = AR
    run(&mut c, &mut bus, &[0x81_234A, 0x91_234A]);
    assert_eq!(
        bus.calls,
        [
            Call::Read(0x01_1234, Access::Dm),
            Call::Write(0x01_1234, 0, Access::Dm)
        ]
    );
    c.set_reg(DMPG1, 0);
    c.write_mem(0x1234, 0x55_6677);
    run(&mut c, &mut bus, &[0x81_234A]);
    assert_eq!(c.reg(AR), 0x5566);
}

#[test]
fn immediate_stores_reach_both_buses() {
    let mut c = core();
    let mut bus = Rec::default();
    c.set_reg(DMPG1, 0x02);
    c.set_reg(I0, 0x10);
    c.set_reg(M0, 1);
    // DM(I0 += M0) = 0x1234 ; PM(I4 += M4) = 0xabcdef
    let prog = [0x07_8340, 0x1_2000, 0x07_ECD0, 0xA_B0EF];
    assert_eq!(
        decode(prog[0], prog[1]).to_string(),
        "DM(I0 += M0) = 0x1234"
    );
    assert_eq!(
        decode(prog[2], prog[3]).to_string(),
        "PM(I4 += M4) = 0xabcdef"
    );
    c.set_reg(I4, 0x20);
    run(&mut c, &mut bus, &prog);
    assert_eq!(bus.calls, [Call::Write(0x02_0010, 0x1234, Access::Dm)]);
    assert_eq!(c.mem()[0x20], 0xAB_CDEF);
    assert_eq!(c.reg(I0), 0x11);
    assert_eq!(c.stats().two_cycle_stalls, 2);
}

#[test]
fn io_accesses_carry_iopg() {
    let mut c = core();
    let mut bus = Rec::default();
    c.set_reg(IOPG, 0x1C3); // masked to 8 bits
    assert_eq!(c.reg(IOPG), 0xC3);
    c.set_reg(AR, 0x7777);
    // AX0 = IO(0x012); IO(0x3ff) = AR
    run(&mut c, &mut bus, &[0x06_8120, 0x06_FFFA]);
    assert_eq!(
        bus.calls,
        [
            Call::IoRead(0xC3, 0x012),
            Call::IoWrite(0xC3, 0x3FF, 0x7777)
        ]
    );
    assert_eq!(c.reg(AX0), 0x5A5A);
}

#[test]
fn base_registers_and_cactl_live_in_the_core() {
    let mut c = core();
    let mut bus = Rec::default();
    c.set_reg(AR, 0x1234);
    // REG(0x05) = AR; AX0 = REG(0x05); AX1 = REG(0x0F); REG(0x20) = AR; MX0 = REG(0x20)
    run(
        &mut c,
        &mut bus,
        &[0x06_105A, 0x06_0050, 0x06_00F1, 0x06_120A, 0x06_0202],
    );
    assert_eq!(c.dag().b[5], 0x1234);
    assert_eq!(c.reg(AX0), 0x1234);
    assert_eq!(c.reg(AX1), 0x00A0, "CACTL reset value");
    assert_eq!(c.reg(MX0), 0x0BAD);
    assert_eq!(
        bus.calls,
        [Call::SysWrite(0x20, 0x1234), Call::SysRead(0x20)]
    );
}

#[test]
fn instructions_fetch_from_external_memory_with_waits() {
    let mut c = core();
    let mut bus = Rec {
        ext: ExtRead { value: 0, waits: 1 },
        code: vec![(0x01_0000, 0x40_0050), (0x01_0001, 0x40_0061)],
        ..Rec::default()
    };
    c.set_pc(0x01_0000);
    let mut events = Vec::new();
    for _ in 0..4 {
        events.push(format!("{:?}", c.step(&mut bus).event));
    }
    assert_eq!(c.reg(AX0), 5);
    assert_eq!(c.reg(AX1), 6);
    assert_eq!(c.pc(), 0x01_0002);
    assert!(events[0].starts_with("Stall"), "{events:?}");
    assert!(events[1].starts_with("Exec"), "{events:?}");
    assert_eq!(
        bus.calls,
        [
            Call::Read(0x01_0000, Access::Fetch),
            Call::Read(0x01_0001, Access::Fetch)
        ]
    );
    assert_eq!(c.stats().wait_stalls, 2);
}

#[test]
fn a_fetch_from_a_16_bit_block_sees_the_word_in_bits_23_8() {
    let mut c = core();
    // 0x4005 << 8 = 0x400500: AX0 = 0x50
    c.write_mem(0x8000, 0x4005);
    c.set_pc(0x8000);
    c.step(&mut NullBus);
    assert_eq!(c.reg(AX0), 0x50);
    assert_eq!(c.pc(), 0x8001);
}

#[test]
fn memory_images_are_masked_per_block() {
    let mut img = image(0xFFFF_FFFF);
    img[0] = 0;
    let mut c = Core::new(&img);
    assert_eq!(c.mem()[0], 0);
    assert_eq!(c.mem()[1], 0xFF_FFFF);
    assert_eq!(c.mem()[0x7FFF], 0xFF_FFFF);
    assert_eq!(c.mem()[0x8000], 0xFFFF);
    assert_eq!(c.mem()[0xFFFF], 0xFFFF);
    c.write_mem(0x7FFF, 0x1234_5678);
    c.write_mem(0x8000, 0x1234_5678);
    assert_eq!(c.mem()[0x7FFF], 0x34_5678);
    assert_eq!(c.mem()[0x8000], 0x5678);
    img[5] = 0x40_0050;
    c.load_internal(&img);
    assert_eq!(c.mem()[0x7FFF], 0xFF_FFFF);
    assert_eq!(c.mem()[5], 0x40_0050);
}

#[test]
fn register_masks_and_reserved_codes() {
    let mut c = core();
    for (r, v, want) in [
        (PX, 0xFFFF, 0xFF),
        (DMPG1, 0x1FF, 0xFF),
        (DMPG2, 0x2FF, 0xFF),
        (IJPG, 0xFFFF, 0xFF),
        (STACKP, 0xFFFF, 0xFF),
        (LPSTACKP, 0xFFFF, 0x80FF),
        (CCODE, 0xFFFF, 0xFFFF),
        (STACKA, 0x1234, 0x1234),
        (LPSTACKA, 0x4321, 0x4321),
        (CNTR, 0x0099, 0x0099),
        (L3, 0x0010, 0x0010),
        (L7, 0x0020, 0x0020),
        (MR2, 0xFFFF, 0xFFFF),
    ] {
        c.set_reg(r, v);
        assert_eq!(c.reg(r), want, "{r}");
    }
    // Reserved codes (group 2 12/13, group 3 12-14) read 0 and ignore writes.
    for r in [
        adsp219x::Reg::new(2, 12),
        adsp219x::Reg::new(2, 13),
        adsp219x::Reg::new(3, 12),
        adsp219x::Reg::new(3, 13),
        adsp219x::Reg::new(3, 14),
    ] {
        c.set_reg(r, 0xFFFF);
        assert_eq!(c.reg(r), 0, "{r}");
    }
    // SSTAT is read-only and reports the empty stacks after reset.
    let s = c.reg(SSTAT);
    c.set_reg(SSTAT, 0);
    assert_eq!(c.reg(SSTAT), s);
    assert_eq!(
        s,
        sstat::PCSTKEMPTY | sstat::PCSTKLVL | sstat::LPSTKEMPTY | sstat::STSSTKEMPTY
    );
}

#[test]
fn mr1_loads_sign_extend_into_mr2() {
    let mut c = core();
    c.set_reg(MR1, 0x8000);
    assert_eq!(c.reg(MR2), 0xFFFF);
    c.set_reg(SR1, 0x7FFF);
    assert_eq!(c.reg(SR2), 0x0000);
    c.set_reg(MR0, 0x1234);
    assert_eq!(c.regs().mr.r0(), 0x1234);
}

#[test]
fn reset_clears_registers_but_keeps_memory_and_cycles() {
    let mut c = core();
    c.write_mem(0x10, 0x12_3456);
    c.set_reg(AX0, 1);
    c.set_reg(I3, 2);
    c.set_reg(DMPG1, 3);
    c.set_reg(IMASK, 4);
    c.run(&mut NullBus, 7);
    c.set_pc(0x1234);
    c.reset();
    assert_eq!(c.pc(), 0);
    assert_eq!(c.cycles(), 7);
    assert_eq!(c.mem()[0x10], 0x12_3456);
    for r in [AX0, I3, DMPG1, IMASK, ASTAT, MSTAT] {
        assert_eq!(c.reg(r), 0, "{r}");
    }
    assert!(c.pc_stack().is_empty());
    assert!(c.loop_stack().is_empty());
    assert!(c.status_stack().is_empty());
    assert_eq!(c.in_service(), 0);
    assert!(!c.is_idle());
    assert!(c.effects_settled());
}

#[test]
fn set_pc_masks_to_24_bits() {
    let mut c = core();
    c.set_pc(0xFF12_3456);
    assert_eq!(c.pc(), 0x12_3456);
}

#[test]
fn null_bus_is_inert() {
    let mut b = NullBus;
    for a in [Access::Fetch, Access::Pm, Access::Dm] {
        assert_eq!(b.ext_read(0x12_3456, a), ExtRead::default());
        assert_eq!(b.ext_write(0x12_3456, 1, a), 0);
    }
    assert_eq!(b.io_read(1, 2), 0);
    b.io_write(1, 2, 3);
    assert_eq!(b.sysreg_read(0x40), 0);
    b.sysreg_write(0x40, 1);
    assert_eq!(b.tick(99), IrqLines::NONE);
    assert_eq!(b.pf_inputs(), 0);
    assert_eq!(b.run_limit(), 0);
    b.skip_quiet(5);
    assert!(b.keep_running());
    assert!(b.rmode());
    b.fast_at(1);
    assert_eq!(b.fast_sync(), (0, u64::MAX));
    assert_eq!(b.fast_deadline(10), None);
    assert_eq!(b.fast_mask(10, 0xFFFF), (0, u64::MAX));
    assert_eq!(IrqLines::default(), IrqLines::NONE);
}

#[test]
fn stats_start_at_zero_and_count_instructions() {
    let mut c = core();
    assert_eq!(*c.stats(), Stats::default());
    c.run(&mut NullBus, 10);
    assert_eq!(c.stats().instructions, 10);
    assert_eq!(c.cycles(), 10);
    assert_eq!(c.pc(), 10);
}
