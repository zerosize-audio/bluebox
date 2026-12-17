//! I/O ports A–E: TRIS/LAT/PORT, peripheral pin overrides, input sampling and the
//! edge-triggered inputs (INT0–2, RB4–7 change, T0CKI, T13CKI, RX).

use crate::board::{Board, PinEvent, Port};
use crate::chip::{Ev, Pic18, round_up4};
use crate::sfr::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Ports {
    pub tris: [u8; 5],
    /// TRISE<7:4> (PSP status/control, register-only).
    pub trise_hi: u8,
    pub lat: [u8; 5],
    /// Last levels read from the board.
    pub sampled: [u8; 5],
    /// Last emitted `(level & enable, enable)` per port.
    pub out: [(u8, u8); 5],
    /// Effective pin levels (driven or sampled).
    pub pin: [u8; 5],
    /// PORTB value latched by the last PORTB read (RB change mismatch reference).
    pub rb_latch: u8,
}

impl Default for Ports {
    fn default() -> Self {
        Self {
            tris: [0x7F, 0xFF, 0xFF, 0xFF, 0x07],
            trise_hi: 0,
            lat: [0; 5],
            sampled: [0xFF; 5],
            out: [(0, 0); 5],
            pin: [0xFF; 5],
            rb_latch: 0xFF,
        }
    }
}

/// Analog-pin mask per PCFG3:0, bit `i` = AN`i` (Register 17-2).
const PCFG_ANALOG: [u8; 16] = [
    0xFF, 0xFF, 0x1F, 0x1F, 0x0B, 0x0B, 0x00, 0x00, 0xFF, 0x3F, 0x3F, 0x3F, 0x1F, 0x0F, 0x01, 0x0D,
];

impl<B: Board> Pic18<B> {
    /// Implemented pins of `p`.
    #[inline]
    pub(crate) const fn port_mask(&self, p: Port) -> u8 {
        match p {
            Port::A => {
                if self.config.oscillator().ra6_is_io() {
                    0x7F
                } else {
                    0x3F
                }
            }
            Port::E => 0x07,
            _ => 0xFF,
        }
    }

    /// Pins of `p` configured as analog inputs (they read 0).
    #[inline]
    fn analog_pins(&self, p: Port) -> u8 {
        let an = PCFG_ANALOG[(self.ram[ADCON1 as usize] & 0x0F) as usize];
        match p {
            Port::A => (an & 0x0F) | (an & 0x10) << 1,
            Port::E => an >> 5,
            _ => 0,
        }
    }

    /// Output level and output-enable of each pin of `p`.
    #[inline]
    pub(crate) fn port_drive(&self, p: Port) -> (u8, u8) {
        let i = p.index();
        let mask = self.port_mask(p);
        let mut level = self.ports.lat[i];
        let mut oe = !self.ports.tris[i] & mask;
        match p {
            Port::A => {
                // RA4 is open drain: it only drives low.
                if level & 0x10 != 0 {
                    oe &= !0x10;
                }
            }
            Port::C => {
                if self.ram[T1CON as usize] & T1CON_T1OSCEN != 0 {
                    oe &= !0x03;
                }
                if self.spi_enabled() {
                    let master = self.spi_master();
                    oe &= !0x10; // SDI is always an input
                    if master {
                        level = (level & !0x08) | if self.mssp.sck { 0x08 } else { 0 };
                    }
                    level = (level & !0x20) | if self.mssp.sdo { 0x20 } else { 0 };
                }
                if self.usart_owns_tx() {
                    // ASSUMPTION(DS39564C §16): with SPEN set the USART drives TX and RX is
                    // an input regardless of TRISC<7:6>.
                    oe = (oe | 0x40) & !0x80;
                    level = (level & !0x40) | if self.usart.tx_line { 0x40 } else { 0 };
                }
            }
            _ => {}
        }
        (level & oe, oe)
    }

    /// Recomputes a port's outputs, emitting a [`PinEvent`] on change.
    #[inline]
    pub(crate) fn update_port(&mut self, p: Port) {
        let i = p.index();
        let (level, oe) = self.port_drive(p);
        let (old_level, old_oe) = self.ports.out[i];
        if (level, oe) != (old_level, old_oe) {
            self.ports.out[i] = (level, oe);
            let t = self.board_time(self.ctx_t);
            let ev = PinEvent {
                t,
                port: p,
                level,
                output_enable: oe,
                changed: (level ^ old_level) | (oe ^ old_oe),
            };
            if let Some(tr) = &mut self.trace {
                tr.push(ev);
            }
            if self.board.pin_event_refresh(&ev) {
                self.refresh_board_event();
            }
            self.recompute_pins(p, t);
        }
    }

    pub(crate) fn update_all_ports(&mut self) {
        for p in Port::ALL {
            self.update_port(p);
        }
    }

    #[inline]
    fn recompute_pins(&mut self, p: Port, t: u64) {
        let i = p.index();
        let (level, oe) = self.ports.out[i];
        let new = level | (self.ports.sampled[i] & !oe);
        let old = self.ports.pin[i];
        if new != old {
            self.ports.pin[i] = new;
            let diff = old ^ new;
            let interesting = match p {
                Port::A => diff & 0x10 != 0,
                Port::B => true,
                Port::C => diff & 0x81 != 0,
                Port::D | Port::E => false,
            };
            if interesting {
                self.pins_changed(p, old, new, t);
            }
        }
    }

    /// Samples every port from the board at `t` and runs the edge detectors.
    pub(crate) fn sample_inputs(&mut self, t: u64) {
        for p in Port::ALL {
            let v = self.board.read_port(p, t);
            self.ports.sampled[p.index()] = v;
            self.recompute_pins(p, t);
        }
    }

    /// Instruction read of PORTx.
    #[inline]
    pub(crate) fn read_port_reg(&mut self, p: Port) -> u8 {
        let i = p.index();
        let t = self.board_time(self.ctx_t);
        let sampled = self.board.read_port(p, t);
        if sampled != self.ports.sampled[i] {
            self.ports.sampled[i] = sampled;
            self.recompute_pins(p, t);
        }
        let v = self.ports.pin[i] & self.port_mask(p) & !self.analog_pins(p);
        if p == Port::B {
            self.ports.rb_latch = v;
            self.rb_mismatch_check();
        }
        v
    }

    /// PORTx value without side effects.
    pub(crate) fn peek_port(&self, p: Port) -> u8 {
        let i = p.index();
        let (level, oe) = self.port_drive(p);
        (level | (self.ports.sampled[i] & !oe)) & self.port_mask(p) & !self.analog_pins(p)
    }

    pub(crate) fn write_tris(&mut self, p: Port, v: u8) {
        self.ports.tris[p.index()] = v;
        self.update_port(p);
        if p == Port::B {
            self.rb_mismatch_check();
        }
    }

    #[inline]
    pub(crate) fn write_lat(&mut self, p: Port, v: u8) {
        let i = p.index();
        if v == self.ports.lat[i] {
            return;
        }
        self.ports.lat[i] = v;
        self.ram[LATA as usize + i] = v & self.port_mask(p);
        self.update_port(p);
    }

    /// Sets RBIF while an RB7:RB4 input differs from the last PORTB read.
    #[inline]
    pub(crate) fn rb_mismatch_check(&mut self) {
        let inputs = self.ports.tris[1] & 0xF0;
        if (self.ports.pin[1] ^ self.ports.rb_latch) & inputs != 0 {
            self.set_flag(INTCON, INTCON_RBIF);
        }
    }

    fn pins_changed(&mut self, p: Port, old: u8, new: u8, t: u64) {
        let rose = !old & new;
        let fell = old & !new;
        match p {
            Port::A => {
                let t0con = self.ram[T0CON as usize];
                let edge = if t0con & T0CON_T0SE != 0 { fell } else { rose };
                if edge & 0x10 != 0 {
                    self.tmr0_ext_tick();
                }
            }
            Port::B => {
                let ic2 = self.ram[INTCON2 as usize];
                let mut sync = [0u8; 2];
                for (bit, edg, reg, flag) in [
                    (0x01, INTCON2_INTEDG0, 0, INTCON_INT0IF),
                    (0x02, INTCON2_INTEDG1, 1, INTCON3_INT1IF),
                    (0x04, INTCON2_INTEDG2, 1, INTCON3_INT2IF),
                ] {
                    let edge = if ic2 & edg != 0 { rose } else { fell };
                    if edge & bit != 0 {
                        sync[reg] |= flag;
                    }
                }
                if sync != [0, 0] {
                    // ASSUMPTION(ref): the INTx flag is set one TCY after the edge (input
                    // synchroniser), giving the 3–4 TCY latency of §8.
                    self.int_sync_mask[0] |= sync[0];
                    self.int_sync_mask[1] |= sync[1];
                    if self.events[Ev::IntSync as usize] == u64::MAX {
                        self.schedule(Ev::IntSync, round_up4(t + 1) + 4);
                    }
                }
                if (old ^ new) & 0xF0 != 0 {
                    self.rb_mismatch_check();
                }
            }
            Port::C => {
                if rose & 0x01 != 0 {
                    self.tmr13_ext_tick();
                }
                if (old ^ new) & 0x80 != 0 {
                    self.usart_rx_edge(t, new & 0x80 != 0);
                }
            }
            _ => {}
        }
    }

    pub(crate) fn int_sync_event(&mut self) {
        let [a, b] = std::mem::take(&mut self.int_sync_mask);
        if a != 0 {
            self.set_flag(INTCON, a);
        }
        if b != 0 {
            self.set_flag(INTCON3, b);
        }
    }
}
