use adsp219x::walk::{CodeMap, VECTOR_WORDS, VECTORS};
use adsp219x::{Instr, decode};
use bluebox_os::{DspOs, boot::BootImage};

fn boot(name: &str) -> Option<BootImage> {
    let bytes = bluebox_os::locate::read_private(name)?;
    let os = DspOs::parse(&bytes).expect("syx");
    Some(BootImage::parse(&os.image).expect("boot stream"))
}

fn walk(name: &str) -> Option<(BootImage, CodeMap)> {
    let b = boot(name)?;
    let entries = (0..VECTORS)
        .map(|v| v * VECTOR_WORDS)
        .filter(|&a| b.memory[a as usize] != 0);
    let (map, _vars) = CodeMap::explore_with_dispatch(&b.memory[..0x8000], entries);
    Some((b, map))
}

#[test]
fn reset_vector_decodes_to_register_init() {
    let Some(b) = boot("dsp.syx") else {
        return;
    };
    let text: Vec<String> = (0..4)
        .map(|a| decode(b.memory[a], b.memory[a + 1]).to_string())
        .collect();
    assert_eq!(text, ["DMPG2 = 0x0", "DMPG1 = 0x0", "L0 = 0x0", "L1 = 0x0"]);
}

#[test]
fn reachable_code_has_no_undefined_opcodes() {
    for name in ["dsp.syx", "dsp-3.4.syx"] {
        let Some((b, map)) = walk(name) else {
            return;
        };
        let bad: Vec<String> = map
            .undefined
            .iter()
            .map(|&a| format!("{a:05x}: {:06x}", b.memory[a as usize]))
            .collect();
        assert!(
            bad.is_empty(),
            "{name}: undefined opcodes reached:\n{}",
            bad.join("\n")
        );
        assert!(
            map.wild.is_empty(),
            "{name}: branches leave memory: {:x?}",
            map.wild
        );
        assert!(
            map.insns.len() > 4000,
            "{name}: only {} instructions reached",
            map.insns.len()
        );
    }
}

/// Writes listings to `target/` for inspection (`cargo test -- --ignored`).
#[test]
#[ignore = "writes listing files"]
fn write_listings() {
    for (name, out) in [("dsp.syx", "dsp35.lst"), ("dsp-3.4.syx", "dsp34.lst")] {
        let Some((b, map)) = walk(name) else {
            return;
        };
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/").to_owned() + out;
        std::fs::write(&path, map.listing(&b.memory[..])).expect("write listing");
        let n = map
            .insns
            .values()
            .filter(|i| !matches!(i, Instr::Nop))
            .count();
        eprintln!(
            "{name}: {} insns ({n} non-NOP), {} calls, {} indirect",
            map.insns.len(),
            map.calls.len(),
            map.indirect.len()
        );
        for blk in b
            .blocks
            .iter()
            .filter(|k| k.kind == bluebox_os::boot::BlockKind::Pm24 && !k.zero_init && k.count > 8)
        {
            let range = blk.addr..blk.addr + u32::from(blk.count);
            let hit = range.clone().filter(|a| map.insns.contains_key(a)).count();
            let undef = range
                .clone()
                .filter(|&a| matches!(decode(b.memory[a as usize], 0), Instr::Undefined(_)))
                .count();
            eprintln!(
                "  PM {:05x}..{:05x} n={:5} reached={:5} undefined-if-decoded={:4}",
                range.start, range.end, blk.count, hit, undef
            );
        }
    }
}
