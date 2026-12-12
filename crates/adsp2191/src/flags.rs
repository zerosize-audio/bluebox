//! Programmable flags PF0–PF15 (HWR ch. 14 "Programmable Flag Pins", HWR p14-39..14-46, Appendix B p. B-96).
//!
//! Registers on IO page 6: DIR (0x000, alias 0x001), FLAGC (0x002, write 1 = clear),
//! FLAGS (0x003, write 1 = set), MASKAC/MASKAS (0x004/0x005), MASKBC/MASKBS
//! (0x006/0x007), FSPR (0x008, alias 0x009: 1 = active low / falling), FSSR (0x00A,
//! alias 0x00B: 1 = edge-sensitive), FSBER (0x00C, alias 0x00D: 1 = both edges).

/// PF state.
#[derive(Debug, Clone, Default)]
pub struct Flags {
    dir: u16,
    out: u16,
    mask_a: u16,
    mask_b: u16,
    fspr: u16,
    fssr: u16,
    fsber: u16,
    latch: u16,
    /// Synchronised input levels (one HCLK behind the pins).
    sync: u16,
    prev: u16,
    /// Written since the last [`Self::take_dirty`].
    dirty: bool,
}

impl Flags {
    /// After reset: all inputs, everything clear.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Direction register (1 = output).
    #[must_use]
    pub const fn dir(&self) -> u16 {
        self.dir
    }

    /// Output latch.
    #[must_use]
    pub const fn out(&self) -> u16 {
        self.out
    }

    /// Pin levels as the chip sees them: outputs from the latch, inputs synchronised.
    #[must_use]
    pub const fn levels(&self) -> u16 {
        (self.out & self.dir) | (self.sync & !self.dir)
    }

    /// The FLAG value read through FLAGC/FLAGS.
    ///
    // ASSUMPTION(HWR p14-44..14-45 FSPR/FSSR): an input bit reads its polarity-corrected level
    // when level-sensitive and its edge latch when edge-sensitive; outputs read back the
    // output latch.
    #[must_use]
    pub const fn value(&self) -> u16 {
        let level = (self.sync ^ self.fspr) & !self.fssr;
        let edge = self.latch & self.fssr;
        (self.out & self.dir) | ((level | edge) & !self.dir)
    }

    /// Interrupt A request (`FLAG & MASKA ≠ 0`).
    #[must_use]
    pub const fn irq_a(&self) -> bool {
        self.value() & self.mask_a != 0
    }

    /// Interrupt B request.
    #[must_use]
    pub const fn irq_b(&self) -> bool {
        self.value() & self.mask_b != 0
    }

    /// Whether [`Self::tick`] with these inputs could change anything: `false` once the
    /// inputs have been stable for two ticks (synchroniser and edge detector settled).
    #[inline]
    #[must_use]
    pub const fn needs_tick(&self, pins_in: u16) -> bool {
        pins_in != self.sync || self.sync != self.prev
    }

    /// Samples the PF pins for one HCLK edge.
    pub const fn tick(&mut self, pins_in: u16) {
        // ASSUMPTION(HWR p14-41): one HCLK of
        // synchronisation delay.
        let now = self.sync;
        self.sync = pins_in;
        let rise = now & !self.prev;
        let fall = !now & self.prev;
        self.prev = now;
        let active_edge = (rise & !self.fspr) | (fall & self.fspr) | ((rise | fall) & self.fsber);
        self.latch |= active_edge & self.fssr & !self.dir;
    }

    /// Reads a page-6 flag register (0x000–0x00D).
    #[must_use]
    pub const fn read(&self, addr: u16) -> u16 {
        match addr {
            0x000 | 0x001 => self.dir,
            0x002 | 0x003 => self.value(),
            0x004 | 0x005 => self.mask_a,
            0x006 | 0x007 => self.mask_b,
            0x008 | 0x009 => self.fspr,
            0x00A | 0x00B => self.fssr,
            0x00C | 0x00D => self.fsber,
            _ => 0,
        }
    }

    /// Whether a register was written since the last [`Self::take_dirty`].
    #[must_use]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Whether a register was written since the last call.
    pub const fn take_dirty(&mut self) -> bool {
        std::mem::replace(&mut self.dirty, false)
    }

    /// Writes a page-6 flag register.
    pub const fn write(&mut self, addr: u16, v: u16) {
        self.dirty = true;
        match addr {
            0x000 | 0x001 => {
                // HWR p14-42: a pin switched to output keeps its current level.
                let newly_out = v & !self.dir;
                self.out = (self.out & !newly_out) | (self.sync & newly_out);
                self.dir = v;
            }
            0x002 => {
                self.out &= !(v & self.dir);
                // ASSUMPTION(HWR p14-43): FLAGC on an edge-sensitive input clears its latch.
                self.latch &= !(v & !self.dir);
            }
            0x003 => {
                self.out |= v & self.dir;
                // ASSUMPTION(HWR p14-43): FLAGS on an edge-sensitive input sets its latch.
                self.latch |= v & !self.dir & self.fssr;
            }
            0x004 => self.mask_a &= !v,
            0x005 => self.mask_a |= v,
            0x006 => self.mask_b &= !v,
            0x007 => self.mask_b |= v,
            // ASSUMPTION(HWR Table B-1 vs p. B-98): the table lists FSPRC/FSPRS and
            // FSBERC/FSBERS clear/set pairs, the register text plain FSPR/FSBER at 0x008
            // and 0x00C; both addresses of each pair are plain writes here.
            0x008 | 0x009 => self.fspr = v,
            0x00A | 0x00B => self.fssr = v,
            0x00C | 0x00D => self.fsber = v,
            _ => {}
        }
    }
}
