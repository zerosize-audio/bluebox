//! The waveshapes of oscillators 3 and 4, imported from an instrument's own wave dumps.
//!
//! The instrument keeps 128 waves of 128 samples in the DSP's flash. No OS file holds them,
//! so the emulated flash has none. An Evolver sends any of them when asked (`F0 01 20 01 0B
//! <wave> F7`), as a wave dump: command 0x0A, the wave (0–127) and 256 bytes in packed MS
//! bit format. Imported dumps are kept in `waves.syx` in the data folder and written to the
//! emulated flash at power-on, where the firmware plays them as the instrument does (STOCK);
//! HQ plays the same waves band-limited.
//!
//! A wave that was not imported plays as the one Bluebox has for that number
//! ([`bluebox_mathosc::evolver`]).

use std::collections::BTreeMap;
use std::path::Path;

use std::sync::Arc;

use bluebox_board::flash::{WAVE_COUNT, WAVE_LEN};
use bluebox_board::mathosc::WavetableBank;
use bluebox_mathosc::evolver;

use crate::settings::DigitalOsc;
use crate::{banks, engine};

/// The file in the data folder.
const FILE: &str = "waves.syx";
/// The command of a wave dump.
const DUMP: u8 = 0x0A;
/// The first user wave; the instrument ships with waves 1–32 in the user waves.
const USER: u8 = 96;

/// A wave as it is sent and stored: 128 16-bit samples, low byte first.
type Wave = [u8; WAVE_LEN];

/// The imported waves by number (0–127).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Waves(BTreeMap<u8, Wave>);

impl Waves {
    /// The complete wave dumps in the `.syx` data `bytes`; the last one of a wave counts.
    pub fn parse(bytes: &[u8]) -> Self {
        let wave = |m: &[u8]| {
            let n = m[5];
            let data = bluebox_os::unpack_8to7(&m[6..m.len() - 1]);
            (m[4] == DUMP && usize::from(n) < WAVE_COUNT)
                .then(|| Some((n, data.try_into().ok()?)))?
        };
        // A dump has a wave number and data before its end mark.
        let long = |m: &&[u8]| m.len() > 7;
        Self(
            banks::messages(bytes)
                .filter(long)
                .filter_map(wave)
                .collect(),
        )
    }

    /// The waves kept in the data folder `data`; none when there is no file.
    pub fn load(data: &Path) -> Self {
        std::fs::read(data.join(FILE)).map_or_else(|_| Self::default(), |b| Self::parse(&b))
    }

    /// The waves in the user's data folder.
    pub fn installed() -> Self {
        crate::settings::data_dir().map_or_else(Self::default, |d| Self::load(&d))
    }

    /// Writes the waves to the data folder `data`.
    pub fn save(&self, data: &Path) -> std::io::Result<()> {
        banks::write(&data.join(FILE), &self.syx())
    }

    /// The waves as wave dumps.
    fn syx(&self) -> Vec<u8> {
        let dump = |(&n, wave): (&u8, &Wave)| {
            let mut m = vec![0xF0, 0x01, 0x20, 0x01, DUMP, n];
            m.extend(engine::pack_7to8(wave));
            m.push(0xF7);
            m
        };
        self.0.iter().flat_map(dump).collect()
    }

    /// Adds `new`, replacing waves of the same number; returns how many waves that changed.
    pub fn add(&mut self, new: Self) -> usize {
        let changed = |(n, wave)| self.0.insert(n, wave) != Some(wave);
        new.0.into_iter().map(changed).filter(|&c| c).count()
    }

    /// How many waves there are.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// The imported wave that plays as number `n`: its own, or for a user wave that was not
    /// imported the one the instrument ships with there.
    fn imported(&self, n: u8) -> Option<&Wave> {
        self.0.get(&n).or_else(|| self.0.get(&n.checked_sub(USER)?))
    }

    /// Whether number `n` plays an imported wave.
    pub fn has(&self, n: u8) -> bool {
        self.imported(n).is_some()
    }

    /// The samples that play as number `n`.
    pub fn samples(&self, n: u8) -> [i16; WAVE_LEN / 2] {
        self.imported(n).map_or_else(
            || evolver::wave(n),
            |w| std::array::from_fn(|i| i16::from_le_bytes([w[2 * i], w[2 * i + 1]])),
        )
    }

    /// The flash for the DSP's boot image `image`, every wave in it where the firmware looks,
    /// and for HQ the waves band-limited.
    pub fn for_engine(
        &self,
        image: &[u8],
        osc: DigitalOsc,
    ) -> (Vec<u8>, Option<Arc<WavetableBank>>) {
        let flash = bluebox_board::flash::with_waves(image, |n| self.samples(n));
        (
            flash,
            (osc == DigitalOsc::Hq).then(|| WavetableBank::waves(|n| self.samples(n))),
        )
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A made-up wave dump: a ramp that starts at `first`.
    pub fn dump(n: u8, first: i16) -> Vec<u8> {
        Waves([(n, ramp(first))].into()).syx()
    }

    fn ramp(first: i16) -> Wave {
        let mut w = [0; WAVE_LEN];
        for (s, v) in w.as_chunks_mut().0.iter_mut().zip(first..) {
            *s = v.to_le_bytes();
        }
        w
    }

    #[test]
    fn a_dump_is_the_instruments_message() {
        let d = dump(96, -3);
        assert_eq!(d.len(), 300);
        assert_eq!(d[..6], [0xF0, 0x01, 0x20, 0x01, 0x0A, 96]);
        // −3 = 0xFFFD, −2 = 0xFFFE, −1 = 0xFFFF, 0: the high bits come first.
        assert_eq!(d[6..14], [0x3F, 0x7D, 0x7F, 0x7E, 0x7F, 0x7F, 0x7F, 0]);
        assert_eq!(d[299], 0xF7);
    }

    #[test]
    fn only_complete_dumps_of_waves_are_read() {
        let file = [
            dump(0, 5),
            engine::program_dump_message(0, 0, &[0; 192]),
            dump(3, 1)[..200].to_vec(),
            [&dump(4, 1)[..200], &[0xF7]].concat(),
            vec![0xF0, 0x01, 0x20, 0x01, 0x0A, 0xF7],
            vec![0xF0, 0x01, 0x20, 0x01, 0x0B, 7, 0xF7],
            dump(127, 9),
            dump(0, 6),
        ]
        .concat();
        let w = Waves::parse(&file);
        assert_eq!(w.0, [(0, ramp(6)), (127, ramp(9))].into());
        assert_eq!(Waves::parse(&w.syx()), w);
    }

    #[test]
    fn a_new_dump_replaces_the_wave_of_its_number() {
        let mut w = Waves::parse(&[dump(1, 10), dump(2, 20)].concat());
        assert_eq!(w.add(Waves::parse(&[dump(2, 20), dump(3, 30)].concat())), 1);
        assert_eq!(w.add(Waves::parse(&dump(1, 11))), 1);
        assert_eq!(w.len(), 3);
        assert_eq!(w.samples(1)[..3], [11, 12, 13]);
    }

    #[test]
    fn every_number_plays_something() {
        let w = Waves::parse(&[dump(2, 20), dump(97, 7)].concat());
        // User waves fall back to the wave the instrument ships there.
        assert!(w.has(2) && w.has(98) && w.has(97) && !w.has(1) && !w.has(96));
        assert_eq!(w.samples(98), w.samples(2));
        assert_eq!(w.samples(97)[0], 7);
        // The others are Bluebox's own.
        for n in 0..128 {
            let s = w.samples(n);
            // Wave 95 is blank on the instrument as well.
            assert_eq!(s.iter().all(|&v| v == 0), n == 94, "wave {n}");
        }
        let (flash, bank) = w.for_engine(&[1, 2, 3], DigitalOsc::Stock);
        assert!(bank.is_none());
        assert_eq!(flash[..4], [1, 2, 3, 0xFF]);
        assert_eq!(flash.len(), 0x1_8000);
        assert_eq!(flash[0x1_0200..0x1_0204], [20, 0, 21, 0]);
    }
}
