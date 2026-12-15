//! Analog oscillators (osc 1 and osc 2) as modulation-matrix sources 25 and 26 on the
//! full board (PIC + DSP + analog voice board). Skips without the private firmware.

use bluebox_board::{BoardParams, Machine, Time, VoiceLinkParams};

fn board() -> Option<Machine> {
    let mut b = Machine::from_private(BoardParams::default()).expect("firmware parses")?;
    b.connect_voices(VoiceLinkParams::default());
    Some(b)
}

fn param_msg(n: u8, v: u8) -> [u8; 9] {
    [0xF0, 0x01, 0x20, 0x01, 0x01, n, v & 0x0F, v >> 4, 0xF7]
}

fn run_with_source(source: u8) -> Option<(Vec<[f64; 2]>, u32)> {
    let mut b = board()?;
    b.run_until(Time::from_ms(1500.0));
    // Key on (no transpose), MIDI triggers, open filter, osc 1 & 2 at low audible pitch
    // with level 0 (so audio output comes purely from osc 3), osc 3 sine at level 100,
    // Mod 1: source -> Osc 3 Freq (dest 3) with full positive amount (+99 = 198).
    let edits: &[(u8, u8)] = &[
        (0, 24),   // Osc 1 freq (C)
        (2, 0),    // Osc 1 saw
        (3, 100),  // Osc 1 level
        (4, 31),   // Osc 2 freq (G)
        (6, 1),    // Osc 2 tri
        (7, 100),  // Osc 2 level
        (8, 60),   // Osc 3 freq
        (10, 0),   // Osc 3 sine (math osc wave 1)
        (11, 100), // Osc 3 level 100
        (15, 0),   // Osc 4 level 0
        (16, 140), // Filter cutoff open
        (25, 100), // VCA env amt
        (26, 0),   // VCA attack
        (28, 100), // VCA sustain
        (31, 100), // Volume
        (54, 2),   // MIDI trigger
        (55, 37),  // Keys on, transpose 0
        (85, source),
        (86, 198), // Mod 1 amount +99
        (87, 3),   // Mod 1 dest = OSC 3 FREQ
    ];
    let mut end = b.now();
    for &(n, v) in edits {
        end = b.midi_send(&param_msg(n, v));
    }
    b.run_until(end + Time::from_ms(120.0));
    b.midi_send(&[0x90, 48, 100]);
    b.run_for(Time::from_ms(80.0));
    let _ = b.take_audio();
    b.run_for(Time::from_ms(100.0));
    let audio: Vec<[f64; 2]> = b.take_audio().into_iter().map(|f| f.main).collect();
    let routed = b
        .codec()
        .analog_mod
        .as_ref()
        .map_or(0, |t| t.routed.load(std::sync::atomic::Ordering::Relaxed));
    Some((audio, routed))
}

#[test]
fn osc1_and_osc2_modulate_through_the_dsp_mod_matrix() {
    let Some((base, base_routed)) = run_with_source(0) else {
        eprintln!("skipping: no private firmware");
        return;
    };
    let (m1, r1) = run_with_source(25).expect("firmware present");
    let (m2, r2) = run_with_source(26).expect("firmware present");

    assert_eq!(base_routed, 0, "source 0 should not invoke analog mod hook");
    assert!(
        r1 > 500,
        "OSC 1 (source 25) should route at 12 kHz, got {r1}"
    );
    assert!(
        r2 > 500,
        "OSC 2 (source 26) should route at 12 kHz, got {r2}"
    );

    let rms_diff = |a: &[[f64; 2]], b: &[[f64; 2]]| {
        let n = a.len().min(b.len());
        let sum: f64 = a[..n]
            .iter()
            .zip(&b[..n])
            .map(|(x, y)| (x[0] - y[0]).powi(2))
            .sum();
        #[allow(clippy::cast_precision_loss)]
        (sum / n as f64).sqrt()
    };
    let d1 = rms_diff(&base, &m1);
    let d2 = rms_diff(&base, &m2);
    let d12 = rms_diff(&m1, &m2);
    assert!(
        d1 > 0.05,
        "OSC 1 modulation had no audible effect (diff {d1})"
    );
    assert!(
        d2 > 0.05,
        "OSC 2 modulation had no audible effect (diff {d2})"
    );
    assert!(
        d12 > 0.02,
        "OSC 1 and OSC 2 (at different pitches) should modulate differently (diff {d12})"
    );
}

#[test]
fn osc_to_osc_freq_redirects_to_tzfm_when_enabled() {
    let mut params = BoardParams::default();
    params.extensions.tzfm = true;
    let Some(mut b) = Machine::from_private(params).expect("firmware parses") else {
        eprintln!("skipping: no private firmware");
        return;
    };
    b.connect_voices(VoiceLinkParams::default());
    b.run_until(Time::from_ms(1500.0));
    // Mod 1: OSC 2 (26) -> OSC 1 FREQ (1), amount +50 (149) => TZFM 2->1 (lane 4)
    // Mod 2: OSC 1 (25) -> OSC 2 FREQ (2), amount +50 (149) => TZFM 1->2 (lane 5)
    // Mod 3: OSC 4 (24) -> OSC 1 FREQ (1), amount +30 (129) => cross-side TZFM 4->1
    let edits: &[(u8, u8)] = &[
        (0, 24),
        (2, 1), // Osc 1 tri
        (3, 100),
        (4, 31),
        (6, 1), // Osc 2 tri
        (7, 100),
        (16, 140),
        (25, 100),
        (28, 100),
        (31, 100),
        (54, 2),
        (55, 37),
        (85, 26),
        (86, 149),
        (87, 1),
        (90, 25),
        (91, 149),
        (92, 2),
        (93, 24),
        (94, 129),
        (95, 1),
    ];
    let mut end = b.now();
    for &(n, v) in edits {
        end = b.midi_send(&param_msg(n, v));
    }
    b.run_until(end + Time::from_ms(80.0));
    let routed_before = b
        .codec()
        .analog_mod
        .as_ref()
        .map_or(0, |t| t.routed.load(std::sync::atomic::Ordering::Relaxed));
    b.midi_send(&[0x90, 48, 100]);
    b.run_for(Time::from_ms(60.0));

    let routed_after = b
        .codec()
        .analog_mod
        .as_ref()
        .map_or(0, |t| t.routed.load(std::sync::atomic::Ordering::Relaxed));
    assert_eq!(
        routed_after - routed_before,
        0,
        "osc->osc freq must bypass 12 kHz analog_mod when TZFM is on"
    );
    let rec = b.codec().tz_tap.as_ref().expect("tz tap").record();
    assert!(
        rec.depth[4] > 1000 && rec.depth[5] > 1000,
        "OSC 1 <-> OSC 2 freq should populate TZFM 2->1 and 1->2 depths: {:?}",
        rec.depth
    );
    assert!(
        rec.cross_dig[0] > 500,
        "OSC 4 -> OSC 1 freq should populate cross-side TZFM depth: {:?}",
        rec.cross_dig
    );

    // Turning thru_zero OFF keeps explicit FM 69..=74 active while returning
    // OSC -> OSC FREQ mod slots to the DSP mod matrix.
    b.codec()
        .tz_tap
        .as_ref()
        .expect("tz tap")
        .set_thru_zero(false);
    // Mod 4: Source OFF (0), Amount +50 (149), Dest 73 (FM 2->1) stays active.
    let end2 = b.midi_send(&param_msg(96, 0));
    let end2 = b.midi_send(&param_msg(97, 149)).max(end2);
    let end2 = b.midi_send(&param_msg(98, 73)).max(end2);
    b.run_until(end2 + Time::from_ms(40.0));
    let routed_off_before = b
        .codec()
        .analog_mod
        .as_ref()
        .map_or(0, |t| t.routed.load(std::sync::atomic::Ordering::Relaxed));
    b.run_for(Time::from_ms(40.0));
    let routed_off_after = b
        .codec()
        .analog_mod
        .as_ref()
        .map_or(0, |t| t.routed.load(std::sync::atomic::Ordering::Relaxed));
    assert!(
        routed_off_after > routed_off_before + 100,
        "OSC -> OSC FREQ should use DSP mod matrix when thru_zero is OFF"
    );
    let rec_off = b.codec().tz_tap.as_ref().expect("tz tap").record();
    assert!(
        rec_off.depth[4] > 1000 && rec_off.depth[5] == 0,
        "explicit FM 2->1 (dest 73) must stay active when thru_zero is OFF, while redirected 1->2 clears: {:?}",
        rec_off.depth
    );
}

#[test]
fn mod_slot_amount_destinations_modulate_slot_depth_and_static_fm() {
    let run_case = |env3_dest: u8| -> Option<(Vec<[f64; 2]>, i32, i16)> {
        let mut params = BoardParams::default();
        params.extensions.tzfm = true;
        let mut b = Machine::from_private(params).expect("firmware parses")?;
        b.connect_voices(VoiceLinkParams::default());
        b.run_until(Time::from_ms(1500.0));
        // Mod 1: OSC 1 (25) -> OSC 3 FREQ (3) with BASE AMOUNT = 0 (raw 99).
        // Mod 3: OFF (0) -> FM 2->1 (73) with BASE AMOUNT = 0 (raw 99).
        // Env 3: instant full sustain (+99 = 198) -> `env3_dest` (0 = OFF, 79 = MOD ALL AMT).
        let edits: &[(u8, u8)] = &[
            (0, 24),
            (2, 0),
            (3, 100),
            (4, 31),
            (6, 1),
            (7, 100),
            (8, 60),
            (10, 0),
            (11, 100),
            (15, 0),
            (16, 140),
            (25, 100),
            (26, 0),
            (28, 100),
            (31, 100),
            (48, 198),       // Env 3 amount +99
            (49, env3_dest), // Env 3 dest
            (50, 0),         // Env 3 attack 0
            (52, 100),       // Env 3 sustain 100
            (54, 2),
            (55, 37),
            (85, 25), // Mod 1 src = OSC 1
            (86, 99), // Mod 1 base amount = 0
            (87, 3),  // Mod 1 dest = OSC 3 FREQ
            (93, 0),  // Mod 3 src = OFF (static FM slot)
            (94, 99), // Mod 3 base amount = 0
            (95, 73), // Mod 3 dest = FM 2->1
        ];
        let mut end = b.now();
        for &(n, v) in edits {
            end = b.midi_send(&param_msg(n, v));
        }
        b.run_until(end + Time::from_ms(80.0));
        b.midi_send(&[0x90, 48, 100]);
        b.run_for(Time::from_ms(80.0));
        let _ = b.take_audio();
        b.run_for(Time::from_ms(80.0));
        let audio: Vec<[f64; 2]> = b.take_audio().into_iter().map(|f| f.main).collect();
        let tap = b.codec().tz_tap.as_ref().expect("tz tap");
        Some((audio, tap.mod_amt(0), tap.record().depth[4]))
    };

    let Some((base_audio, base_amt, base_fm)) = run_case(0) else {
        eprintln!("skipping: no private firmware");
        return;
    };
    let (mod_audio, mod_amt, mod_fm) = run_case(79).expect("firmware present");

    assert_eq!(base_amt, 0);
    assert_eq!(base_fm, 0);
    assert!(
        mod_amt > 10_000,
        "Env 3 -> MOD ALL AMT (79) should drive mod_amt(0), got {mod_amt}"
    );
    assert!(
        mod_fm > 10_000,
        "Env 3 -> MOD ALL AMT (79) should drive static FM slot Mod 3 depth, got {mod_fm}"
    );
    let n = base_audio.len().min(mod_audio.len());
    #[allow(clippy::cast_precision_loss)]
    let diff = (base_audio[..n]
        .iter()
        .zip(&mod_audio[..n])
        .map(|(a, b)| (a[0] - b[0]).powi(2))
        .sum::<f64>()
        / n as f64)
        .sqrt();
    assert!(
        diff > 0.05,
        "MOD ALL AMT modulation of Mod 1 (base amount 0) should audibly modulate Osc 3 (diff {diff})"
    );
}
