//! The 2191 instruction cache (HWR "Instruction Cache", pp3-9–3-13, Figure 3-3).
//!
//! 64 instruction/address pairs in 32 two-way sets indexed by address bits 4:0, each
//! set with one LRU bit. The cache is consulted only on a fetch conflict: a PM-bus data
//! access, or a DM-bus access to the memory block the sequencer is fetching from. On a
//! hit the conflicting fetch is free; on a miss it costs one cycle and the fetched word
//! is cached (unless the relevant CACTL enable is off or the cache is frozen).
//!
//! The emulator executes from predecoded memory, so the cache is functionally
//! transparent; only tags are kept, to decide hit or miss.

pub(super) const SETS: usize = 32;
const INVALID: u32 = u32::MAX;

/// Cache tags and LRU bits plus hit/miss counters.
#[derive(Debug, Clone)]
pub struct ICache {
    tags: [[u32; 2]; SETS],
    /// Per set: the entry to replace next ("indicates which entry was not used last").
    lru: [u8; SETS],
    /// Conflicting fetches satisfied by the cache.
    pub hits: u64,
    /// Conflicting fetches that cost a cycle.
    pub misses: u64,
}

impl Default for ICache {
    fn default() -> Self {
        Self::new()
    }
}

impl ICache {
    /// Byte offsets of the tags, the LRU bits and the hit counter (compiled code looks
    /// up the cache itself and calls out only on a miss).
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    pub(super) const TAGS: usize = std::mem::offset_of!(Self, tags);
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    pub(super) const LRU: usize = std::mem::offset_of!(Self, lru);
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    pub(super) const HITS: usize = std::mem::offset_of!(Self, hits);

    /// Tags and replacement state (for loop fast-forward).
    pub(super) const fn state(&self) -> (&[[u32; 2]; SETS], &[u8; SETS]) {
        (&self.tags, &self.lru)
    }

    /// An empty cache: "after a DSP reset, the cache is cleared" (HWR p3-12).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tags: [[INVALID; 2]; SETS],
            lru: [0; SETS],
            hits: 0,
            misses: 0,
        }
    }

    const fn set(addr: u32) -> usize {
        (addr & 0x1F) as usize
    }

    /// Looks `addr` up; on a hit marks the other entry as least recently used.
    pub fn lookup(&mut self, addr: u32) -> bool {
        let s = Self::set(addr);
        if let Some(e) = self.tags[s].iter().position(|&t| t == addr) {
            self.lru[s] = u8::from(e == 0);
            self.hits += 1;
            true
        } else {
            self.misses += 1;
            false
        }
    }

    /// Loads `addr` into the least recently used entry of its set and toggles the LRU bit.
    pub fn fill(&mut self, addr: u32) {
        let s = Self::set(addr);
        let e = usize::from(self.lru[s]);
        self.tags[s][e] = addr;
        self.lru[s] = 1 - self.lru[s];
    }

    /// `FLUSH CACHE`: invalidates every entry (ISR p7-67).
    pub fn flush(&mut self) {
        self.tags = [[INVALID; 2]; SETS];
        self.lru = [0; SETS];
    }

    /// Whether `addr` is currently cached (no LRU update).
    #[must_use]
    pub fn contains(&self, addr: u32) -> bool {
        self.tags[Self::set(addr)].contains(&addr)
    }
}
