//! Regression tests of the board's small parts through their public API: the boot flash
//! command sets, timestamped nets, the MIDI line coder and decoder, the panel decoding
//! and inputs, and the x-gate onset tap.

use bluebox_board::flash::{
    FLASH_SIZE, Flash, FlashFamily, FlashOp, FlashOpKind, FlashParams, FlashWrite, SectorMap,
};
use bluebox_board::midi::{BAUD, BIT, MidiIn, MidiOutDecoder};
use bluebox_board::net::Net;
use bluebox_board::panel::{Button, Digit, Mm5450, Panel, PanelInputs};
use bluebox_board::time::{TICK_HZ, Time};
use bluebox_board::xgate::{VCA_WORD, VOLTS_PER_CODE, XGateTap, ZERO_CODE};

// ---- flash ------------------------------------------------------------------------

fn byte_params() -> FlashParams {
    FlashParams {
        family: FlashFamily::ByteProgram,
        ..FlashParams::default()
    }
}

fn seq(f: &mut Flash, t: Time, cycles: &[(u32, u8)]) {
    for &(a, d) in cycles {
        f.write(a, d, t);
    }
}

const UNLOCK: [(u32, u8); 2] = [(0x555, 0xAA), (0x2AA, 0x55)];

fn cmd(f: &mut Flash, t: Time, c: u8) {
    seq(f, t, &UNLOCK);
    f.write(0x555, c, t);
}

fn erase_cmd(f: &mut Flash, t: Time, addr: u32, c: u8) {
    cmd(f, t, 0x80);
    seq(f, t, &UNLOCK);
    f.write(addr, c, t);
}

#[test]
fn default_flash_params_are_the_page_write_part() {
    let p = FlashParams::default();
    assert_eq!(
        p.family,
        FlashFamily::PageWrite {
            page: 256,
            byte_load_window: Time::from_us(150.0),
            page_write: Time::from_ms(10.0),
        }
    );
    assert_eq!(p.byte_program, Time::from_us(14.0));
    assert_eq!(p.sector_erase, Time::from_ms(18.0));
    assert_eq!(p.block_erase, Time::from_ms(18.0));
    assert_eq!(p.chip_erase, Time::from_ms(70.0));
    assert_eq!(p.sectors, SectorMap::Uniform(0x1000));
    assert_eq!(p.unlock_mask, 0x7FF);
    assert_eq!(p.id, [0x1F, 0xBA]);
    assert_eq!(FLASH_SIZE, 0x4_0000);
}

#[test]
fn sector_maps_cover_every_boundary() {
    let bottom = [
        (0x0_0000, 0x4000),
        (0x0_4000, 0x2000),
        (0x0_6000, 0x2000),
        (0x0_8000, 0x8000),
        (0x1_0000, 0x1_0000),
        (0x2_0000, 0x1_0000),
        (0x3_0000, 0x1_0000),
    ];
    let top = [
        (0x0_0000, 0x1_0000),
        (0x1_0000, 0x1_0000),
        (0x2_0000, 0x1_0000),
        (0x3_0000, 0x8000),
        (0x3_8000, 0x2000),
        (0x3_A000, 0x2000),
        (0x3_C000, 0x4000),
    ];
    for (map, table) in [(SectorMap::BottomBoot, bottom), (SectorMap::TopBoot, top)] {
        let mut covered = 0;
        for (s, l) in table {
            assert_eq!(map.sector(s), (s, l), "{map:?} first byte of {s:#x}");
            assert_eq!(map.sector(s + l - 1), (s, l), "{map:?} last byte of {s:#x}");
            covered += l;
        }
        assert_eq!(covered as usize, FLASH_SIZE, "{map:?} tiles the array");
    }
    for size in [0x100, 0x1000, 0x1_0000] {
        let m = SectorMap::Uniform(size);
        assert_eq!(m.sector(0), (0, size));
        assert_eq!(m.sector(size - 1), (0, size));
        assert_eq!(m.sector(size), (size, size));
        assert_eq!(m.sector(0x3_FFFF), (0x4_0000 - size, size));
    }
    // Addresses wrap at the array size.
    assert_eq!(
        SectorMap::Uniform(0x1000).sector(0x4_1234),
        (0x1000, 0x1000)
    );
    assert_eq!(
        SectorMap::TopBoot.sector(0x4_0000 + 0x3_C001),
        (0x3_C000, 0x4000)
    );
}

#[test]
fn image_is_loaded_from_zero_and_the_rest_is_erased() {
    let f = Flash::with_image(&[1, 2, 3], FlashParams::default());
    assert_eq!(&f.contents()[..4], &[1, 2, 3, 0xFF]);
    assert_eq!(f.contents().len(), FLASH_SIZE);
    assert!(f.contents()[3..].iter().all(|&b| b == 0xFF));
    assert!(!f.is_dirty());
    assert!(f.ops().is_empty() && f.writes().is_empty());
    assert_eq!(f.params(), FlashParams::default());
    assert!(!f.data_protection(), "parts ship with data protection off");
}

#[test]
#[should_panic(expected = "image larger than the flash")]
fn oversized_image_panics() {
    let _ = Flash::with_image(&vec![0; FLASH_SIZE + 1], FlashParams::default());
}

#[test]
#[should_panic(expected = "flash contents must be 256 KB")]
fn wrong_sized_contents_panic() {
    let _ = Flash::from_contents(vec![0; 100], FlashParams::default());
}

#[test]
fn reads_wrap_at_the_array_size_and_are_counted() {
    let mut f = Flash::with_image(&[0x5A, 0x6B], FlashParams::default());
    assert_eq!(f.read(0x4_0001, Time::ZERO), 0x6B);
    assert_eq!(f.read(0, Time::ZERO), 0x5A);
    assert_eq!(f.stats.reads, 2);
    assert_eq!(f.stats.writes, 0);
}

fn temp_dir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!(
        "bluebox-board-{name}-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("temp dir");
    d
}

#[test]
fn load_or_falls_back_to_the_image_and_save_round_trips() {
    let dir = temp_dir("flash-load");
    let path = dir.join("flash.bin");
    let p = byte_params();

    // Missing file: the image.
    let mut f = Flash::load_or(&path, &[9, 8, 7], p).expect("missing is fine");
    assert_eq!(&f.contents()[..3], &[9, 8, 7]);

    // Program a byte, save, reload: the saved array wins over the image.
    cmd(&mut f, Time::ZERO, 0xA0);
    f.write(0x100, 0x42, Time::ZERO);
    assert!(!f.busy(p.byte_program));
    assert!(f.is_dirty());
    f.save(&path).expect("save");
    assert!(!f.is_dirty(), "saving clears the dirty flag");
    let g = Flash::load_or(&path, &[1, 1, 1], p).expect("load");
    assert_eq!(g.contents(), f.contents());
    assert!(!g.is_dirty());

    // A file of the wrong size is ignored.
    std::fs::write(&path, [0u8; 10]).expect("write");
    let h = Flash::load_or(&path, &[4, 5], p).expect("load");
    assert_eq!(&h.contents()[..3], &[4, 5, 0xFF]);

    // A directory in place of the file is an I/O error.
    assert!(Flash::load_or(&dir, &[], p).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn byte_program_status_polling_and_completion() {
    let p = byte_params();
    let mut f = Flash::with_image(&[], p);
    let t = Time::from_us(5.0);
    cmd(&mut f, t, 0xA0);
    f.write(0x1234, 0x3C, t);
    assert_eq!(
        f.ops(),
        &[FlashOp {
            t,
            done: t + p.byte_program,
            kind: FlashOpKind::Program {
                addr: 0x1234,
                data: 0x3C
            },
        }]
    );
    // Bit 7 of the data is 0: DQ7 reads 1; DQ6 toggles from 1; DQ3 stays 0.
    assert_eq!(f.read(0x1234, t), 0xC0);
    assert_eq!(f.read(0x1234, t), 0x80);
    assert_eq!(f.read(0, t + p.byte_program - Time(1)), 0xC0);
    assert_eq!(f.stats.status_reads, 3);
    // Writes while busy are ignored (but logged).
    f.write(0x1234, 0x00, t + Time(1));
    assert_eq!(f.read(0x1234, t + p.byte_program), 0x3C);
    assert_eq!(f.stats.programs, 1);
    assert_eq!(f.stats.writes, 5);
    assert_eq!(f.writes().len(), 5);
    assert_eq!(
        f.writes()[3],
        FlashWrite {
            t,
            addr: 0x1234,
            data: 0x3C
        }
    );
}

#[test]
fn byte_program_dq7_is_the_complement_of_bit_seven() {
    let p = byte_params();
    let mut f = Flash::with_image(&[], p);
    cmd(&mut f, Time::ZERO, 0xA0);
    f.write(0x20, 0x80, Time::ZERO);
    assert_eq!(f.read(0x20, Time::ZERO) & 0x80, 0, "bit 7 set: DQ7 reads 0");
}

#[test]
fn programming_a_zero_bit_to_one_is_counted_and_has_no_effect() {
    let p = byte_params();
    let mut f = Flash::with_image(&[0x0F], p);
    cmd(&mut f, Time::ZERO, 0xA0);
    f.write(0, 0xF3, Time::ZERO);
    assert_eq!(f.read(0, p.byte_program), 0x03);
    assert_eq!(f.stats.zero_to_one, 1);
    // Programming a byte that only clears bits is not counted.
    cmd(&mut f, Time::from_ms(1.0), 0xA0);
    f.write(0, 0x01, Time::from_ms(1.0));
    assert_eq!(f.read(0, Time::from_ms(2.0)), 0x01);
    assert_eq!(f.stats.zero_to_one, 1);
}

#[test]
fn byte_program_block_and_chip_erase() {
    let p = byte_params();
    let mut f = Flash::with_image(&vec![0u8; FLASH_SIZE], p);
    let t = Time::from_ms(1.0);
    erase_cmd(&mut f, t, 0x1_2345, 0x50);
    assert_eq!(
        f.ops()[0].kind,
        FlashOpKind::Erase {
            start: 0x1_0000,
            len: 0x1_0000
        }
    );
    // Erasing: DQ7 = 0, DQ6 toggles, DQ3 = 1.
    assert_eq!(f.read(0, t), 0x48);
    assert_eq!(f.read(0, t), 0x08);
    let t = t + p.block_erase;
    assert_eq!(f.read(0x0_FFFF, t), 0x00);
    assert_eq!(f.read(0x1_0000, t), 0xFF);
    assert_eq!(f.read(0x1_FFFF, t), 0xFF);
    assert_eq!(f.read(0x2_0000, t), 0x00);
    assert_eq!(f.stats.erases, 1);

    erase_cmd(&mut f, t, 0x555, 0x10);
    assert_eq!(f.ops()[1].kind, FlashOpKind::ChipErase);
    assert_eq!(f.ops()[1].done, t + p.chip_erase);
    assert!(f.busy(t + p.chip_erase - Time(1)));
    assert!(!f.busy(t + p.chip_erase));
    assert!(f.contents().iter().all(|&b| b == 0xFF));
    assert_eq!(f.stats.chip_erases, 1);
}

#[test]
fn byte_program_sector_erase_follows_the_sector_map() {
    let p = FlashParams {
        sectors: SectorMap::BottomBoot,
        ..byte_params()
    };
    let mut f = Flash::with_image(&vec![0u8; FLASH_SIZE], p);
    erase_cmd(&mut f, Time::ZERO, 0x6100, 0x30);
    assert_eq!(
        f.ops()[0].kind,
        FlashOpKind::Erase {
            start: 0x6000,
            len: 0x2000
        }
    );
    let t = p.sector_erase;
    assert_eq!(f.read(0x5FFF, t), 0x00);
    assert_eq!(f.read(0x6000, t), 0xFF);
    assert_eq!(f.read(0x7FFF, t), 0xFF);
    assert_eq!(f.read(0x8000, t), 0x00);
}

#[test]
fn byte_program_reset_and_broken_sequences() {
    let p = byte_params();
    let mut f = Flash::with_image(&[0x11], p);
    // F0 resets from the middle of an erase setup without counting a bad sequence.
    cmd(&mut f, Time::ZERO, 0x80);
    f.write(0, 0xF0, Time::ZERO);
    assert_eq!(f.stats.bad_sequences, 0);
    assert_eq!(f.read(0, Time::ZERO), 0x11);
    // A wrong second unlock cycle breaks the sequence: back to reading the array.
    f.write(0x555, 0xAA, Time::ZERO);
    f.write(0x123, 0x00, Time::ZERO);
    assert_eq!(f.stats.bad_sequences, 1);
    // The next byte is not programmed (no A0 command in progress).
    f.write(0, 0x00, Time::ZERO);
    assert_eq!(f.stats.bad_sequences, 2);
    assert_eq!(f.read(0, Time::from_ms(1.0)), 0x11);
    assert_eq!(f.ops(), []);
}

#[test]
fn unlock_addresses_are_compared_under_the_mask() {
    // The SST/Atmel spelling 5555/2AAA and higher address bits are accepted.
    let p = byte_params();
    let mut f = Flash::with_image(&[], p);
    seq(
        &mut f,
        Time::ZERO,
        &[(0x3_5555, 0xAA), (0x1_2AAA, 0x55), (0x5555, 0xA0)],
    );
    f.write(0x40, 0x00, Time::ZERO);
    assert_eq!(f.read(0x40, p.byte_program), 0x00);
    // With only A7..A0 compared, any address ending in 55/AA unlocks, and one that
    // differs in those bits breaks the sequence.
    let q = FlashParams {
        unlock_mask: 0xFF,
        ..p
    };
    let mut g = Flash::with_image(&[], q);
    seq(
        &mut g,
        Time::ZERO,
        &[(0x7055, 0xAA), (0x01AA, 0x55), (0x0155, 0xA0)],
    );
    g.write(0x41, 0x00, Time::ZERO);
    assert_eq!(g.read(0x41, q.byte_program), 0x00);
    seq(&mut g, Time::from_ms(1.0), &[(0x554, 0xAA)]);
    assert_eq!(g.stats.bad_sequences, 1);
}

#[test]
fn byte_program_autoselect_reports_the_id() {
    let p = FlashParams {
        id: [0xBF, 0xD6],
        ..byte_params()
    };
    let mut f = Flash::with_image(&[0x77], p);
    cmd(&mut f, Time::ZERO, 0x90);
    assert_eq!(f.read(0, Time::ZERO), 0xBF);
    assert_eq!(f.read(1, Time::ZERO), 0xD6);
    assert_eq!(f.read(0x101, Time::ZERO), 0xD6, "only A7..A0 decoded");
    assert_eq!(f.read(2, Time::ZERO), 0x00);
    // Unlock + F0 leaves autoselect.
    cmd(&mut f, Time::ZERO, 0xF0);
    assert_eq!(f.read(0, Time::ZERO), 0x77);
}

#[test]
fn log_limit_caps_the_operation_and_write_logs() {
    let p = byte_params();
    let mut f = Flash::with_image(&[], p);
    f.set_log_limit(5);
    for k in 0..3u32 {
        let t = Time::from_ms(f64::from(k));
        cmd(&mut f, t, 0xA0);
        f.write(k, 0, t);
    }
    assert_eq!(f.writes().len(), 5);
    assert_eq!(f.ops().len(), 3);
    assert_eq!(f.stats.writes, 12);
    assert_eq!(f.stats.programs, 3);
    f.set_log_limit(0);
    cmd(&mut f, Time::from_ms(10.0), 0xA0);
    f.write(9, 0, Time::from_ms(10.0));
    assert_eq!(f.ops().len(), 3);
    assert_eq!(f.read(9, Time::from_ms(11.0)), 0, "still programmed");
}

fn page_timing(p: FlashParams) -> (u32, Time, Time) {
    let FlashFamily::PageWrite {
        page,
        byte_load_window,
        page_write,
    } = p.family
    else {
        unreachable!("page-write family")
    };
    (page, byte_load_window, page_write)
}

#[test]
fn page_write_without_protection_loads_on_a_plain_write() {
    let p = FlashParams::default();
    let (page, window, write) = page_timing(p);
    let mut f = Flash::with_image(&vec![0u8; FLASH_SIZE], p);
    let t = Time::from_us(1.0);
    f.write(0x305, 0x42, t);
    assert!(f.busy(t + window), "still loading at the window's end");
    assert!(f.busy(t + window + Time(1)), "writing the page");
    let done = t + window + write;
    assert!(!f.busy(done));
    assert_eq!(
        f.ops(),
        &[FlashOp {
            t: t + window,
            done,
            kind: FlashOpKind::PageWrite {
                start: 0x300,
                loaded: 1
            },
        }]
    );
    assert_eq!(f.read(0x305, done), 0x42);
    assert_eq!(f.read(0x300, done), 0xFF, "unloaded bytes erased");
    assert_eq!(f.read(0x300 + page - 1, done), 0xFF);
    assert_eq!(f.read(0x300 + page, done), 0x00, "next page untouched");
    assert_eq!(f.read(0x2FF, done), 0x00, "previous page untouched");
    assert!(
        !f.data_protection(),
        "a plain write does not enable protection"
    );
    assert_eq!((f.stats.pages, f.stats.programs), (1, 1));
    assert!(f.is_dirty());
}

#[test]
fn page_write_ignores_bytes_outside_the_page_being_loaded() {
    let p = FlashParams::default();
    let (_, window, write) = page_timing(p);
    let mut f = Flash::with_image(&[], p);
    let t = Time::from_us(1.0);
    cmd(&mut f, t, 0xA0);
    f.write(0x1000, 0x01, t);
    f.write(0x1001, 0x02, t + Time::from_us(10.0));
    // Another page: ignored and does not extend the load window.
    f.write(0x2000, 0x03, t + Time::from_us(100.0));
    assert_eq!(f.stats.bad_sequences, 1);
    let start = t + Time::from_us(10.0) + window;
    assert!(f.busy(start + Time(1)));
    let op = f.ops()[0];
    assert_eq!(op.t, start);
    assert_eq!(
        op.kind,
        FlashOpKind::PageWrite {
            start: 0x1000,
            loaded: 2
        }
    );
    let done = start + write;
    assert_eq!(f.read(0x1001, done), 0x02);
    assert_eq!(f.read(0x2000, done), 0xFF);
    assert!(f.data_protection());
}

#[test]
fn page_write_status_reads_while_writing() {
    let p = FlashParams::default();
    let (_, window, _) = page_timing(p);
    let mut f = Flash::with_image(&[], p);
    cmd(&mut f, Time::ZERO, 0xA0);
    f.write(0x10, 0x80, Time::ZERO);
    let t = window + Time(1);
    // Last byte 0x80: DQ7 reads 0; DQ6 toggles; no DQ3.
    assert_eq!(f.read(0x10, t), 0x40);
    assert_eq!(f.read(0x10, t), 0x00);
    assert_eq!(f.stats.status_reads, 2);
}

#[test]
fn page_write_protection_can_be_disabled_again() {
    let p = FlashParams::default();
    let (_, window, write) = page_timing(p);
    let mut f = Flash::with_image(&[], p);
    cmd(&mut f, Time::ZERO, 0xA0);
    f.write(0, 0x00, Time::ZERO);
    let t = window + write + Time(1);
    assert!(!f.busy(t));
    assert!(f.data_protection());
    // With protection on, a plain write is a broken sequence.
    f.write(0x400, 0x00, t);
    assert_eq!(f.stats.bad_sequences, 1);
    assert_eq!(f.read(0x400, t + Time::from_ms(20.0)), 0xFF);
    // AA 55 80 AA 55 20 turns it off; a plain write then loads a page.
    let t = t + Time::from_ms(20.0);
    erase_cmd(&mut f, t, 0x555, 0x20);
    assert!(!f.data_protection());
    assert!(
        f.ops().len() == 1,
        "disabling protection is not an operation"
    );
    f.write(0x400, 0x00, t);
    assert!(f.busy(t));
    assert_eq!(f.read(0x400, t + window + write + Time(1)), 0x00);
}

#[test]
fn page_write_chip_erase_and_unsupported_sector_erase() {
    let p = FlashParams::default();
    let mut f = Flash::with_image(&vec![0u8; FLASH_SIZE], p);
    // Sector erase is not in the page-write command set.
    erase_cmd(&mut f, Time::ZERO, 0x1000, 0x30);
    assert_eq!(f.stats.bad_sequences, 1);
    assert_eq!(f.ops(), []);
    // Chip erase is.
    erase_cmd(&mut f, Time::ZERO, 0x555, 0x10);
    assert_eq!(f.ops()[0].kind, FlashOpKind::ChipErase);
    assert_eq!(f.read(0, Time::ZERO), 0x48, "erasing status");
    assert!(!f.busy(p.chip_erase));
    assert!(f.contents().iter().all(|&b| b == 0xFF));
}

#[test]
fn page_write_autoselect_and_exit() {
    let p = FlashParams::default();
    let mut f = Flash::with_image(&[0x33, 0x44], p);
    cmd(&mut f, Time::ZERO, 0x90);
    assert_eq!(f.read(0, Time::ZERO), 0x1F);
    assert_eq!(f.read(1, Time::ZERO), 0xBA);
    assert_eq!(f.read(7, Time::ZERO), 0x00);
    // A bare F0 is not a reset in this family: it breaks the sequence instead.
    f.write(0, 0xF0, Time::ZERO);
    assert_eq!(f.stats.bad_sequences, 1);
    assert_eq!(f.read(1, Time::ZERO), 0x44);
    // Unlock + F0 from autoselect.
    cmd(&mut f, Time::ZERO, 0x90);
    cmd(&mut f, Time::ZERO, 0xF0);
    assert_eq!(f.read(0, Time::ZERO), 0x33);
}

// ---- nets ---------------------------------------------------------------------------

#[test]
fn net_drops_changes_to_its_final_level() {
    let mut n = Net::new(false);
    n.drive(Time(10), false);
    assert_eq!(n.pending_len(), 0);
    n.drive(Time(10), true);
    n.drive(Time(15), true);
    n.drive(Time(20), false);
    n.drive(Time(30), true);
    assert_eq!(n.pending_len(), 3);
    assert!(n.last());
    assert!(!n.current());
    assert_eq!(
        n.pending().collect::<Vec<_>>(),
        [(Time(10), true), (Time(20), false), (Time(30), true)]
    );
    assert_eq!(n.next_change(), Some(Time(10)));
    assert_eq!(n.next_change_after(Time(10)), Some(Time(20)));
    assert_eq!(n.next_change_after(Time(30)), None);
    assert!(n.at(Time(15)));
    assert_eq!(n.pending_len(), 2);
    assert!(n.current());
    assert!(!n.peek(Time(25)));
    assert!(n.peek(Time(15)));
    assert!(n.peek(Time(99)));
    assert_eq!(n.pending_len(), 2, "peek consumes nothing");
    assert!(n.at(Time(30)));
    assert_eq!(n.next_change(), None);
}

#[test]
fn net_overtaking_change_sets_the_final_level_from_the_latest() {
    let mut n: Net<u8> = Net::new(0);
    n.drive(Time(100), 1);
    n.drive(Time(50), 2);
    assert_eq!(
        n.pending().collect::<Vec<_>>(),
        [(Time(50), 2), (Time(100), 1)]
    );
    assert_eq!(
        n.last(),
        1,
        "the latest change in time decides the final level"
    );
    // A change to the final level is dropped.
    n.drive(Time(200), 1);
    assert_eq!(n.pending_len(), 2);
    assert_eq!(n.at(Time(60)), 2);
    assert_eq!(n.at(Time(100)), 1);
}

#[test]
fn net_of_options_models_a_three_state_line() {
    let mut n: Net<Option<bool>> = Net::new(None);
    n.drive(Time(5), Some(true));
    n.drive(Time(9), None);
    assert_eq!(n.peek(Time(4)), None);
    assert_eq!(n.peek(Time(5)), Some(true));
    assert_eq!(n.at(Time(9)), None);
}

// ---- MIDI ---------------------------------------------------------------------------

#[test]
fn midi_bit_time_is_exact() {
    assert_eq!(BAUD, 31_250);
    assert_eq!(BIT.ticks() * BAUD, TICK_HZ);
    assert_eq!(BIT, Time::from_us(32.0));
}

#[test]
fn midi_in_queues_only_level_changes_with_the_opto_delay() {
    let d = Time(7);
    let mut m = MidiIn::new(d, BIT);
    assert!(m.level_at(Time::ZERO), "idle high");
    assert_eq!(m.end(), Time::ZERO);
    let end = m.send(Time(100), &[0xFF]);
    assert_eq!(end, Time(100 + 10 * BIT.ticks()));
    assert_eq!(m.end(), end);
    assert_eq!(m.bytes, 1);
    // 0xFF: only the start bit is low.
    assert_eq!(m.next_change_after(Time::ZERO), Some(Time(107)));
    assert_eq!(
        m.next_change_after(Time(107)),
        Some(Time(107 + BIT.ticks()))
    );
    assert_eq!(m.next_change_after(Time(107 + BIT.ticks())), None);
    assert!(!m.level_at(Time(107)));
    assert!(m.level_at(Time(107 + BIT.ticks())));

    // A later send that starts earlier is queued after the data already queued.
    let end2 = m.send(Time::ZERO, &[0x00]);
    assert_eq!(end2, end + Time(10 * BIT.ticks()));
    assert_eq!(m.bytes, 2);
    assert!(!m.level_at(end + d));
    assert!(!m.level_at(end + d + Time(8 * BIT.ticks())), "bit 7 low");
    assert!(m.level_at(end + d + Time(9 * BIT.ticks())), "stop bit");

    // Pruning keeps the level.
    m.prune(end + d);
    assert!(!m.level_at(end + d));
    assert_eq!(
        m.next_change_after(Time::ZERO),
        Some(end + d + Time(9 * BIT.ticks()))
    );
}

#[test]
fn midi_decoder_flags_a_missing_stop_bit() {
    let mut dec = MidiOutDecoder::new(BIT);
    assert!(dec.level());
    let t0 = Time(1000);
    dec.edge(t0, false);
    // Held low through the stop bit (a break).
    dec.flush(t0 + Time(10 * BIT.ticks()));
    assert_eq!(dec.bytes.len(), 1);
    assert_eq!(dec.bytes[0].t, t0);
    assert_eq!(dec.bytes[0].data, 0x00);
    assert!(!dec.bytes[0].framed);
    // The line staying low does not start another byte; the rising edge does neither.
    dec.flush(t0 + Time(30 * BIT.ticks()));
    dec.edge(t0 + Time(31 * BIT.ticks()), true);
    dec.flush(t0 + Time(50 * BIT.ticks()));
    assert_eq!(dec.bytes.len(), 1);
    assert!(dec.level());
}

#[test]
fn midi_decoder_samples_bit_centres() {
    // 0x55 = 0101_0101, LSB first after the start bit.
    let mut dec = MidiOutDecoder::new(BIT);
    let b = BIT.ticks();
    let t0 = 5000;
    let frame: u16 = (0x55 << 1) | 0x200;
    let mut level = true;
    for i in 0..10 {
        let l = frame >> i & 1 != 0;
        if l != level {
            dec.edge(Time(t0 + i * b), l);
            level = l;
        }
    }
    // Not complete before the stop bit's centre.
    dec.flush(Time(t0 + 9 * b + b / 2));
    assert_eq!(dec.bytes, [] as [bluebox_board::midi::MidiByte; 0]);
    dec.flush(Time(t0 + 9 * b + b / 2 + 1));
    assert_eq!(dec.bytes.len(), 1);
    assert_eq!((dec.bytes[0].data, dec.bytes[0].framed), (0x55, true));
}

// ---- panel --------------------------------------------------------------------------

/// Driver outputs lighting `segments` (bit 0 = A … bit 6 = G) on the digit whose
/// segment G is output `first`.
fn digit_outputs(segments: u8, first: u32) -> u64 {
    (0..7)
        .filter(|b| segments >> b & 1 != 0)
        .fold(0, |acc, b| acc | 1 << (first + 6 - b))
}

#[test]
fn digit_font_round_trips_and_unknown_shapes_are_marked() {
    for (seg, c) in [
        (0x3F, '0'),
        (0x06, '1'),
        (0x7F, '8'),
        (0x77, 'A'),
        (0x7C, 'b'),
        (0x58, 'c'),
        (0x40, '-'),
        (0x08, '_'),
        (0x63, '°'),
        (0x00, ' '),
    ] {
        assert_eq!(
            Digit {
                segments: seg,
                dp: false
            }
            .to_char(),
            c
        );
    }
    let d = Digit {
        segments: 0x80 | 0x3F,
        dp: true,
    };
    assert_eq!(d.to_char(), '0', "bit 7 is not a segment");
    assert_eq!(
        Digit {
            segments: 0x7E,
            dp: false
        }
        .to_char(),
        '?'
    );
}

#[test]
fn panel_decodes_digits_leds_and_port_pins() {
    let driver = digit_outputs(0x06, 1)
        | digit_outputs(0x5B, 9)
        | digit_outputs(0x4F, 17)
        | 1 << 8 // second digit's decimal point
        | 1 << 31 // row LED 1
        | 1 << 25 // row LED 7
        | 1 << 33; // sequence
    let p = Panel::from_hw(driver, 0b1111_1010, false, true);
    assert_eq!(p.display(), "12.3");
    assert_eq!(
        p.row_leds,
        [true, false, false, false, false, false, true, false]
    );
    assert_eq!(
        p.col_leds,
        [true, false, true, false, false, false, false, false]
    );
    assert!(p.main2, "RA0 low lights the second Main LED");
    assert!(!p.clip, "RE2 high leaves Clip dark");
    assert!(p.seq && !p.main && !p.start_stop);
    assert_eq!((p.driver_outputs, p.latch), (driver, 0b1111_1010));
    assert_eq!(
        p.to_string(),
        "[12.3] rows *.....*. cols *.*..... main 0 main2 1 seq 1 start/stop 0 clip 0"
    );
    // First digit's decimal point is output 16; the third digit has none.
    let q = Panel::from_hw(1 << 16 | 1 << 32 | 1 << 34, 0xFF, true, false);
    assert_eq!(q.display(), " .  ");
    assert!(q.main && q.start_stop && q.clip && !q.main2);
    assert_eq!(Panel::default().display(), "   ");
}

#[test]
fn button_matrix_positions() {
    let cases = [
        (Button::Row(1), Some((0, 0))),
        (Button::Row(4), Some((3, 0))),
        (Button::Row(5), Some((0, 1))),
        (Button::Row(8), Some((3, 1))),
        (Button::Row(0), None),
        (Button::Row(9), None),
        (Button::Main, Some((0, 2))),
        (Button::Sequence, Some((1, 2))),
        (Button::StartStop, Some((2, 2))),
        (Button::Reset, Some((3, 2))),
        (Button::Shift, None),
    ];
    for (b, m) in cases {
        assert_eq!(b.matrix(), m, "{b:?}");
    }
}

#[test]
fn switch_matrix_columns_and_release() {
    let mut p = PanelInputs::default();
    let t = Time::from_ms(1.0);
    p.button(t, Button::Row(1), true);
    p.button(t, Button::Row(6), true);
    p.button(t, Button::Row(9), true); // not in the matrix: no effect
    p.advance(t);
    assert_eq!(p.rows(0b001), 0x0E);
    assert_eq!(p.rows(0b010), 0x0D);
    assert_eq!(p.rows(0b011), 0x0C);
    assert_eq!(p.rows(0b100), 0x0F);
    assert_eq!(p.rows(0), 0x0F, "no column driven");
    assert!(p.shift_pin());
    p.button(t + Time(1), Button::Row(1), false);
    p.button(t + Time(1), Button::Shift, true);
    p.advance(t);
    assert_eq!(p.rows(0b001), 0x0E, "not yet released");
    p.advance(t + Time(1));
    assert_eq!(p.rows(0b001), 0x0F);
    assert!(!p.shift_pin());
}

#[test]
fn encoder_turns_queue_and_reverse() {
    let mut p = PanelInputs::default();
    let step = Time::from_us(100.0);
    let t0 = Time::from_ms(1.0);
    p.turn(t0, 5, -1, step);
    // A second turn of the same encoder starts after the first ends.
    p.turn(t0, 5, 1, step);
    assert_eq!(p.next_change_after(Time::ZERO), Some(t0 + step));
    let mut seen = Vec::new();
    for k in 1..=8u32 {
        let t = t0 + Time(step.ticks() * u64::from(k));
        p.advance(t);
        seen.push(p.encoder_pins(5));
    }
    let ccw = [(true, false), (false, false), (false, true), (true, true)];
    let cw = [(false, true), (false, false), (true, false), (true, true)];
    assert_eq!(&seen[..4], &ccw);
    assert_eq!(&seen[4..], &cw);
    // Encoder 6 (0-based) is the third of group 1: bits 4 and 5 of buffer byte 1.
    // Zero detents schedule nothing.
    p.turn(t0 + Time::from_ms(5.0), 5, 0, step);
    p.turn(t0 + Time::from_ms(5.0), 6, 1, step);
    p.advance(t0 + Time::from_ms(5.0) + Time(2 * step.ticks()));
    assert_eq!(p.buffer_byte(1), 0b1100_1111);
    assert_eq!(p.buffer_byte(0), 0xFF);
    // Pruning forgets change times up to the reader's time.
    let late = t0 + Time::from_ms(5.0) + Time(2 * step.ticks());
    p.prune(late);
    assert_eq!(
        p.next_change_after(Time::ZERO),
        Some(late + step),
        "the remaining steps of the turn"
    );
}

#[test]
fn mm5450_needs_a_start_bit_and_keeps_its_count_while_disabled() {
    let mut m = Mm5450::default();
    let clock = |m: &mut Mm5450, data: bool, en_n: bool| {
        m.clock(false, data, en_n);
        m.clock(true, data, en_n)
    };
    // Zeros before the start bit are not counted.
    for _ in 0..5 {
        assert!(!clock(&mut m, false, false));
    }
    assert!(!m.in_frame());
    clock(&mut m, true, false);
    assert!(m.in_frame());
    // 10 data bits, then disabled clocks, then the remaining 25.
    for n in 1..=10 {
        clock(&mut m, n == 3, false);
    }
    for _ in 0..7 {
        clock(&mut m, true, true);
    }
    let mut loaded = false;
    for n in 11..=35 {
        loaded = clock(&mut m, n == 20, false);
    }
    assert!(loaded);
    assert!(!m.in_frame());
    assert_eq!(m.outputs, 1 << 3 | 1 << 20);
    assert_eq!(m.frames, 1);
    // Holding the clock high is not another edge.
    assert!(!m.clock(true, true, false));
}

// ---- x-gate tap ---------------------------------------------------------------------

#[test]
fn xgate_threshold_is_clamped_to_the_positive_codes() {
    assert_eq!(VCA_WORD, 0xF70C);
    assert_eq!(ZERO_CODE, 0x8000);
    assert!((VOLTS_PER_CODE * 32_768.0 - 5.0).abs() < 1e-12);
    assert_eq!(XGateTap::new(-1.0).closed_code(), ZERO_CODE);
    assert_eq!(XGateTap::new(0.0).closed_code(), ZERO_CODE);
    assert_eq!(XGateTap::new(100.0).closed_code(), ZERO_CODE + 32_767);
    assert_eq!(XGateTap::new(1.0).closed_code(), ZERO_CODE + 6553);
}

#[test]
fn xgate_reads_only_the_low_sixteen_bits_of_the_word() {
    let tap = XGateTap::new(0.01);
    let mut mem = vec![0u32; 0x1_0000];
    // Upper bits set but the code below zero volts: closed.
    mem[VCA_WORD] = 0xFF_0000 | 0x7FFF;
    assert!(!tap.observe(&mem));
    mem[VCA_WORD] = 0x1_0000 | (ZERO_CODE + 100);
    assert!(tap.observe(&mem));
    assert!(!tap.observe(&mem), "staying open is not another onset");
    mem[VCA_WORD] = ZERO_CODE + 65; // exactly at the threshold: closed
    assert!(!tap.observe(&mem));
    mem[VCA_WORD] = ZERO_CODE + 66;
    assert!(tap.observe(&mem));
    assert_eq!(tap.onsets(), 2);
}
