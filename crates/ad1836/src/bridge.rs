//! Exact conversion between a host clock and MCLK edges.

/// Converts host clock ticks (for example the DSP's HCLK) into MCLK half periods
/// with exact integer (Bresenham) arithmetic, so the codec's serial edges fall on the
/// host ticks nearest to their true times and never drift.
///
/// ```
/// use ad1836::ClockBridge;
/// // 12.288 MHz MCLK against an 80 MHz host clock.
/// let mut b = ClockBridge::new(12_288_000, 80_000_000);
/// let edges: u64 = (0..80_000).map(|_| u64::from(b.tick())).sum();
/// assert_eq!(edges, 2 * 12_288); // one millisecond of MCLK half periods
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClockBridge {
    edge_rate: u64,
    host_hz: u64,
    acc: u64,
}

impl ClockBridge {
    /// A bridge from a host clock of `host_hz` to an MCLK of `mclk_hz`.
    ///
    /// # Panics
    /// If `host_hz` is zero.
    #[must_use]
    pub const fn new(mclk_hz: u64, host_hz: u64) -> Self {
        assert!(host_hz > 0, "host clock must be non-zero");
        Self {
            edge_rate: 2 * mclk_hz,
            host_hz,
            acc: 0,
        }
    }

    /// MCLK edges (half periods) that elapse during the next host tick.
    pub const fn tick(&mut self) -> u32 {
        self.acc += self.edge_rate;
        let n = self.acc / self.host_hz;
        self.acc %= self.host_hz;
        n as u32
    }
}
