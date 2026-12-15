//! General-purpose timers 0–2 (HWR ch. 12): `PWM_OUT`, `WDTH_CAP` and `EXT_CLK` modes.
//!
//! IO page 5, eight registers per timer at 0x200 + 8·n: GSR, CFGR, CNTL, CNTH, PRDL,
//! PRDH, WLR, WHR. Everything advances on HCLK.

/// `T_CFGRx` bits (HWR p. B-90).
pub mod cfg {
    /// TMODE field (bits 1:0).
    pub const TMODE: u16 = 3;
    /// `PWM_OUT` mode.
    pub const PWM_OUT: u16 = 1;
    /// `WDTH_CAP` mode.
    pub const WDTH_CAP: u16 = 2;
    /// `EXT_CLK` mode.
    pub const EXT_CLK: u16 = 3;
    /// Positive active pulse.
    pub const PULSE_HI: u16 = 1 << 2;
    /// PWM: interrupt and repeat every period; capture: interrupt on period capture.
    pub const PERIOD_CNT: u16 = 1 << 3;
    /// Interrupt request enable.
    pub const IRQ_ENA: u16 = 1 << 4;
    /// Capture input from UART RXD instead of the `TMRx` pin.
    pub const TIN_SEL: u16 = 1 << 5;
}

/// A level change on a timer output pin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimerEvent {
    /// Core cycle of the HCLK edge that changed the pin.
    pub cycle: u64,
    /// Timer 0–2.
    pub timer: u8,
    /// New pin level.
    pub level: bool,
}

/// HCLK edges from TIMEN to the counter's first increment (HWR p12-3).
const START_DELAY: u8 = 3;
/// HCLK edges from TIMEN to the plausibility-check error (HWR p12-7).
const ERROR_DELAY: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Phase {
    #[default]
    Off,
    /// Enabled, waiting `n` HCLK edges before starting.
    Starting(u8),
    /// Plausibility error to report after `n` edges.
    Failing(u8),
    /// PWM: pulse (asserted) part of the period.
    PwmActive,
    /// PWM: rest of the period.
    PwmIdle,
    /// Capture: waiting for the first leading edge.
    CapArm,
    /// Capture: counting.
    CapRun,
    /// External clock: waiting for the first edge.
    ExtArm,
    /// External clock: counting edges.
    ExtRun,
}

#[derive(Debug, Clone, Default)]
struct Timer {
    cfg: u16,
    count: u32,
    period: u32,
    width: u32,
    /// Buffered PRD/WHR halves, committed by a `T_WLR` write (HWR p12-6, p12-9).
    sh_period: u32,
    sh_width: u32,
    phase: Phase,
    pin: bool,
    prev_in: bool,
}

/// The three timers and their shared status register.
#[derive(Debug, Clone, Default)]
pub struct Timers {
    t: [Timer; 3],
    timil: u8,
    ovf: u8,
    events: Vec<TimerEvent>,
    /// Whether to record pin events.
    pub record: bool,
    /// Written since the last tick.
    dirty: bool,
}

impl Timers {
    /// After reset.
    #[must_use]
    pub fn new() -> Self {
        Self {
            record: true,
            ..Self::default()
        }
    }

    /// Takes the recorded pin events.
    pub fn take_events(&mut self) -> Vec<TimerEvent> {
        std::mem::take(&mut self.events)
    }

    /// Recorded pin events so far.
    #[must_use]
    pub fn events(&self) -> &[TimerEvent] {
        &self.events
    }

    /// Whether timer `n` is enabled.
    #[must_use]
    pub fn enabled(&self, n: usize) -> bool {
        self.t[n].phase != Phase::Off
    }

    /// Interrupt request of timer `n` (`TIMIL` with `IRQ_ENA`).
    #[must_use]
    pub fn irq(&self, n: usize) -> bool {
        self.timil & (1 << n) != 0 && self.t[n].cfg & cfg::IRQ_ENA != 0
    }

    /// Whether timer `n` requests an interrupt when it flags (`IRQ_ENA`).
    #[must_use]
    pub const fn irq_enabled(&self, n: usize) -> bool {
        self.t[n].cfg & cfg::IRQ_ENA != 0
    }

    /// Output pin levels.
    #[must_use]
    pub fn pins(&self) -> [bool; 3] {
        [self.t[0].pin, self.t[1].pin, self.t[2].pin]
    }

    // ASSUMPTION(HWR p12-3 "a single read to check the status of all three timers"): the three GSR addresses are views of one
    // global status register holding every timer's TIMIL/OVF_ERR/TIMEN bits.
    fn gsr(&self) -> u16 {
        let mut v = u16::from(self.timil & 7) | (u16::from(self.ovf & 7) << 4);
        for n in 0..3 {
            if self.enabled(n) {
                v |= 1 << (8 + 2 * n);
            }
        }
        v
    }

    /// Reads a timer register (page 5, 0x200–0x217).
    #[must_use]
    pub fn read(&self, addr: u16) -> u16 {
        let n = usize::from((addr - 0x200) / 8);
        let t = &self.t[n];
        let pwm = t.cfg & cfg::TMODE == cfg::PWM_OUT;
        match addr & 7 {
            0 => self.gsr(),
            1 => t.cfg,
            2 => t.count as u16,
            3 => (t.count >> 16) as u16,
            // ASSUMPTION(HWR p12-9): in PWM_OUT mode the period/width registers read back
            // the buffered values being written; in capture modes the captured values.
            4 => (if pwm { t.sh_period } else { t.period }) as u16,
            5 => ((if pwm { t.sh_period } else { t.period }) >> 16) as u16,
            6 => (if pwm { t.sh_width } else { t.width }) as u16,
            _ => ((if pwm { t.sh_width } else { t.width }) >> 16) as u16,
        }
    }

    /// Writes a timer register.
    /// Whether writing `v` to timer register `addr` (`0x200`–`0x217`) is either a pure
    /// shadow-register update or a no-op that cannot change active timer state, pins, or
    /// interrupts. Returns `Some(true)` if the write is a complete no-op, `Some(false)` if
    /// it only updates shadow registers (call [`Self::write`] directly without catching up
    /// timers or invalidating deadlines), or `None` if active timer state may change.
    #[must_use]
    pub fn classify_write(&self, addr: u16, v: u16) -> Option<bool> {
        let n = usize::from((addr - 0x200) / 8);
        match addr & 7 {
            0 => {
                // GSR: W1C flags in bits 2:0 (TIMIL) and 6:4 (OVF); enable/disable in 13:8.
                if (v & 0x0077) != 0 {
                    return None;
                }
                for k in 0..3 {
                    let en = v & (1 << (8 + 2 * k)) != 0;
                    let dis = v & (1 << (9 + 2 * k)) != 0;
                    if dis && self.enabled(k) {
                        return None;
                    }
                    if en && !dis && !self.enabled(k) {
                        return None;
                    }
                }
                Some(true)
            }
            1 => self.enabled(n).then_some(true),
            2 | 3 => Some(true),
            4 | 5 | 7 => Some(false),
            6 => {
                let t = &self.t[n];
                let new_w = (t.sh_width & 0xFFFF_0000) | u32::from(v);
                (t.sh_period == t.period && new_w == t.width).then_some(true)
            }
            _ => None,
        }
    }

    pub fn write(&mut self, addr: u16, v: u16, cycle: u64) {
        self.dirty = true;
        let n = usize::from((addr - 0x200) / 8);
        match addr & 7 {
            0 => self.write_gsr(v, cycle),
            1 => {
                // ASSUMPTION(HWR p12-16): configuration changes are ignored while enabled.
                if !self.enabled(n) {
                    self.t[n].cfg = v & 0x3F;
                }
            }
            // Counter registers are read-only.
            2 | 3 => {}
            4 => self.t[n].sh_period = (self.t[n].sh_period & 0xFFFF_0000) | u32::from(v),
            5 => {
                self.t[n].sh_period = (self.t[n].sh_period & 0xFFFF) | (u32::from(v) << 16);
            }
            6 => {
                let t = &mut self.t[n];
                t.sh_width = (t.sh_width & 0xFFFF_0000) | u32::from(v);
                // Writing the width low word commits period and width together.
                t.period = t.sh_period;
                t.width = t.sh_width;
            }
            _ => self.t[n].sh_width = (self.t[n].sh_width & 0xFFFF) | (u32::from(v) << 16),
        }
    }

    fn write_gsr(&mut self, v: u16, cycle: u64) {
        self.timil &= !(v & 7) as u8;
        self.ovf &= !((v >> 4) & 7) as u8;
        for n in 0..3 {
            let en = v & (1 << (8 + 2 * n)) != 0;
            let dis = v & (1 << (9 + 2 * n)) != 0;
            if dis {
                self.stop(n, cycle);
            } else if en && !self.enabled(n) {
                self.start(n);
            }
        }
    }

    fn start(&mut self, n: usize) {
        let t = &mut self.t[n];
        let mode = t.cfg & cfg::TMODE;
        // HWR p12-7: the check is independent of PERIOD_CNT.
        let bad = mode == cfg::PWM_OUT && (t.width == 0 || t.period <= t.width);
        t.phase = match (mode, bad) {
            (0, _) => Phase::Off,
            (_, true) => Phase::Failing(ERROR_DELAY),
            _ => Phase::Starting(START_DELAY),
        };
    }

    fn stop(&mut self, n: usize, cycle: u64) {
        self.t[n].phase = Phase::Off;
        // HWR p12-8: a disabled PWM_OUT pin is driven low.
        self.set_pin(n, false, cycle);
    }

    fn set_pin(&mut self, n: usize, level: bool, cycle: u64) {
        if self.t[n].pin != level {
            self.t[n].pin = level;
            if self.record {
                self.events.push(TimerEvent {
                    cycle,
                    timer: n as u8,
                    level,
                });
            }
        }
    }

    fn flag(&mut self, n: usize) {
        self.timil |= 1 << n;
    }

    /// HCLK edges from now until the first whose [`Self::tick`] is more than a pure
    /// count, assuming the input pins keep their levels (1 = the next edge;
    /// `u64::MAX` = never).
    #[must_use]
    pub fn quiet_edges(&self) -> u64 {
        if self.dirty {
            return 1;
        }
        self.t
            .iter()
            .map(|t| match t.phase {
                Phase::Off | Phase::CapArm | Phase::ExtArm | Phase::ExtRun => u64::MAX,
                Phase::Starting(_) | Phase::Failing(_) => 1,
                Phase::PwmActive | Phase::PwmIdle | Phase::CapRun => u64::from(u32::MAX - t.count),
            })
            .min()
            .unwrap_or(u64::MAX)
    }

    /// As [`Self::quiet_edges`], but of the timers that are counting only those in
    /// `want` are considered (a timer starting or failing still counts as the next
    /// edge), and a register write is not waited for: the edges before the result only
    /// count or change the timer pins. With `want` the timers whose interrupt could be
    /// recognised, this is the next edge at which an interrupt request may rise from
    /// the timers' own progress (a write changes [`Self::irq`] at once).
    #[must_use]
    pub fn quiet_edges_of(&self, want: [bool; 3]) -> u64 {
        self.t
            .iter()
            .zip(want)
            .map(|(t, w)| match t.phase {
                Phase::Starting(_) | Phase::Failing(_) => 1,
                Phase::PwmActive | Phase::PwmIdle | Phase::CapRun if w => {
                    u64::from(u32::MAX - t.count)
                }
                _ => u64::MAX,
            })
            .min()
            .unwrap_or(u64::MAX)
    }

    /// Whether timer `n` reacts to its input pin in its current state.
    #[must_use]
    pub fn watches_input(&self, n: usize) -> bool {
        matches!(
            self.t[n].phase,
            Phase::CapArm | Phase::CapRun | Phase::ExtArm | Phase::ExtRun
        )
    }

    /// Whether timer `n` reacts to its input pin now or may come to without a register
    /// write (it is starting, or in a capture or external-clock state).
    #[must_use]
    pub fn may_watch_input(&self, n: usize) -> bool {
        !matches!(
            self.t[n].phase,
            Phase::Off | Phase::PwmActive | Phase::PwmIdle
        )
    }

    /// Applies `edges` HCLK edges that are pure counts (fewer than
    /// [`Self::quiet_edges`], with the input pins unchanged since the last tick).
    pub fn advance(&mut self, edges: u64) {
        debug_assert!(edges < self.quiet_edges());
        let e = u32::try_from(edges).unwrap_or(u32::MAX);
        for t in &mut self.t {
            if matches!(t.phase, Phase::PwmActive | Phase::PwmIdle | Phase::CapRun) {
                t.count += e;
            }
        }
    }

    /// Advances one HCLK edge. `inputs` are the `TMRx` pin levels, `rxd` the UART input.
    /// Returns whether anything the interrupt sources depend on may have changed
    /// (a timer flagged, or a register was written since the last tick).
    pub fn tick(&mut self, inputs: [bool; 3], rxd: bool, cycle: u64) -> bool {
        let timil = self.timil;
        for (n, pin) in inputs.into_iter().enumerate() {
            let t = &self.t[n];
            let input = if t.cfg & cfg::TIN_SEL != 0 { rxd } else { pin };
            // A stopped timer only tracks its input.
            if t.phase == Phase::Off && t.prev_in == input {
                continue;
            }
            self.tick_one(n, input, cycle);
        }
        std::mem::replace(&mut self.dirty, false) || self.timil != timil
    }

    #[allow(clippy::too_many_lines)]
    fn tick_one(&mut self, n: usize, input: bool, cycle: u64) {
        let cf = self.t[n].cfg;
        let hi = cf & cfg::PULSE_HI != 0;
        let periodic = cf & cfg::PERIOD_CNT != 0;
        let prev = std::mem::replace(&mut self.t[n].prev_in, input);
        let phase = self.t[n].phase;
        let lead = if hi { input && !prev } else { !input && prev };
        let trail = if hi { !input && prev } else { input && !prev };
        match phase {
            Phase::Off => {}
            Phase::Failing(k) => {
                if k <= 1 {
                    self.ovf |= 1 << n;
                    self.flag(n);
                    self.t[n].phase = Phase::Off;
                } else {
                    self.t[n].phase = Phase::Failing(k - 1);
                }
            }
            Phase::Starting(k) if k > 1 => self.t[n].phase = Phase::Starting(k - 1),
            Phase::Starting(_) => match cf & cfg::TMODE {
                cfg::PWM_OUT => {
                    let t = &mut self.t[n];
                    t.count = u32::MAX - t.width;
                    t.phase = Phase::PwmActive;
                    self.set_pin(n, hi, cycle);
                }
                cfg::WDTH_CAP => {
                    self.t[n].count = 1;
                    self.t[n].phase = Phase::CapArm;
                }
                _ => self.t[n].phase = Phase::ExtArm,
            },
            Phase::PwmActive | Phase::PwmIdle => {
                let t = &mut self.t[n];
                t.count = t.count.wrapping_add(1);
                if t.count != u32::MAX {
                    return;
                }
                if t.phase == Phase::PwmActive {
                    // End of the pulse.
                    if periodic {
                        t.count = u32::MAX - (t.period - t.width);
                        t.phase = Phase::PwmIdle;
                        self.set_pin(n, !hi, cycle);
                    } else {
                        t.phase = Phase::Off;
                        self.set_pin(n, !hi, cycle);
                        self.flag(n);
                    }
                } else {
                    // End of the period: interrupt, next pulse with the committed values.
                    if t.width == 0 || t.period <= t.width {
                        t.phase = Phase::Off;
                        self.ovf |= 1 << n;
                        self.flag(n);
                        self.set_pin(n, false, cycle);
                        return;
                    }
                    t.count = u32::MAX - t.width;
                    t.phase = Phase::PwmActive;
                    self.set_pin(n, hi, cycle);
                    self.flag(n);
                }
            }
            Phase::CapArm => {
                if lead {
                    self.t[n].count = 1;
                    self.t[n].phase = Phase::CapRun;
                }
            }
            Phase::CapRun => {
                // HWR p12-13: captured registers hold while an enabled interrupt is pending.
                let sticky = cf & cfg::IRQ_ENA != 0 && self.timil & (1 << n) != 0;
                let t = &mut self.t[n];
                if trail {
                    if !sticky {
                        t.width = t.count;
                    }
                    if !periodic {
                        self.flag(n);
                    }
                } else if lead {
                    if !sticky {
                        t.period = t.count;
                    }
                    t.count = 1;
                    if periodic {
                        self.flag(n);
                    }
                    return;
                }
                let t = &mut self.t[n];
                t.count = t.count.wrapping_add(1);
                if t.count == u32::MAX {
                    t.phase = Phase::Off;
                    self.ovf |= 1 << n;
                    self.flag(n);
                }
            }
            Phase::ExtArm | Phase::ExtRun => {
                if !input || prev {
                    return;
                }
                let t = &mut self.t[n];
                if t.phase == Phase::ExtArm || t.count == u32::MAX - 1 {
                    t.count = u32::MAX - t.period;
                    t.phase = Phase::ExtRun;
                } else {
                    t.count += 1;
                }
                if t.count == u32::MAX - 1 {
                    self.flag(n);
                }
            }
        }
    }
}
