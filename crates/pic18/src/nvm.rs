//! Data EEPROM, flash self-programming, table reads/writes and configuration space.

use crate::board::Board;
use crate::chip::{CpuState, Ev, Pic18, round_up4};
use crate::config::CONFIG_MASK;
use crate::hex::FLASH_SIZE;
use crate::sfr::*;

/// Device ID: DEVID2 = 0x04, DEVID1 = 001 (PIC18F452) in bits 7:5, revision 0.
const DEVID: [u8; 2] = [0x20, 0x04];

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Nvm {
    /// Unlock sequence progress: 0 none, 1 after 0x55, 2 after 0xAA.
    pub unlock: u8,
    /// A data EEPROM write is in progress.
    pub ee_busy: bool,
    /// A flash / configuration write is stalling the CPU.
    pub stalled: bool,
    /// Address and data of the pending EEPROM write.
    pub ee_pending: (u8, u8),
    /// The 8 flash holding registers.
    pub holding: [u8; 8],
}

impl Default for Nvm {
    fn default() -> Self {
        Self {
            unlock: 0,
            ee_busy: false,
            stalled: false,
            ee_pending: (0, 0),
            holding: [0xFF; 8],
        }
    }
}

impl<B: Board> Pic18<B> {
    /// Program-space byte as seen by `TBLRD` (flash, ID, configuration, device ID).
    #[must_use]
    pub fn read_program_byte(&self, addr: u32) -> u8 {
        let a = addr as usize;
        match addr {
            _ if a < FLASH_SIZE => self.flash[a],
            0x20_0000..=0x20_0007 => self.id[a - 0x20_0000],
            0x30_0000..=0x30_000D => self.config.bytes[a - 0x30_0000],
            0x3F_FFFE..=0x3F_FFFF => DEVID[a - 0x3F_FFFE],
            _ => 0,
        }
    }

    /// `TBLWT`: loads a holding register (or the configuration latch).
    pub(crate) fn table_write(&mut self, addr: u32, v: u8) {
        self.nvm.holding[(addr & 7) as usize] = v;
    }

    pub(crate) fn write_eecon2(&mut self, v: u8) {
        self.nvm.unlock = match (self.nvm.unlock, v) {
            (_, 0x55) => 1,
            (1, 0xAA) => 2,
            _ => 0,
        };
    }

    pub(crate) fn write_eecon1(&mut self, v: u8) {
        let old = self.ram[EECON1 as usize];
        if self.nvm.ee_busy {
            // EECON1 cannot be modified during a data EEPROM write.
            return;
        }
        // WR and RD can only be set by software; WRERR is writable.
        let keep = old & EECON1_WR;
        let new =
            (v & (EECON1_EEPGD | EECON1_CFGS | EECON1_FREE | EECON1_WRERR | EECON1_WREN)) | keep;
        self.ram[EECON1 as usize] = new;
        if v & EECON1_RD != 0 && new & (EECON1_EEPGD | EECON1_CFGS) == 0 {
            let a = self.ram[EEADR as usize];
            self.ram[EEDATA as usize] = self.eeprom[a as usize];
        }
        let unlocked = self.nvm.unlock == 2;
        self.nvm.unlock = 0;
        // ASSUMPTION(DS39564C §5.4/§6.5): the 55h/AAh writes must precede the WR write but
        // need not be in consecutive instructions; WREN must already be set.
        if v & EECON1_WR != 0 && keep == 0 && unlocked && old & EECON1_WREN != 0 {
            self.start_nvm_write(new);
        }
    }

    fn start_nvm_write(&mut self, con: u8) {
        self.ram[EECON1 as usize] = con | EECON1_WR;
        let t0 = round_up4(self.ctx_t) + 4;
        if con & (EECON1_EEPGD | EECON1_CFGS) == 0 {
            let addr = self.ram[EEADR as usize];
            let data = self.ram[EEDATA as usize];
            self.nvm.ee_pending = (addr, data);
            self.nvm.ee_busy = true;
            self.schedule(Ev::Nvm, t0 + self.timing.eeprom_write);
            return;
        }
        let ptr = self.tblptr;
        if con & EECON1_CFGS != 0 {
            let idx = ptr.wrapping_sub(0x30_0000) as usize;
            if idx < 14 {
                // ASSUMPTION(ref): a configuration write takes the holding register that
                // matches TBLPTR<2:0>.
                let v = self.nvm.holding[(ptr & 7) as usize];
                self.config.bytes[idx] = v & CONFIG_MASK[idx];
            }
        } else if con & EECON1_FREE != 0 {
            let base = (ptr & !0x3F) as usize;
            if base < FLASH_SIZE {
                self.flash[base..base + 64].fill(0xFF);
                self.forget_loops();
            }
        } else {
            let base = (ptr & !7) as usize;
            // ASSUMPTION(ref): programming can only clear bits, so the holding registers
            // are ANDed into the flash; they are reset to 0xFF afterwards.
            if base < FLASH_SIZE {
                for (dst, &src) in self.flash[base..base + 8].iter_mut().zip(&self.nvm.holding) {
                    *dst &= src;
                }
                self.forget_loops();
            } else if (0x20_0000..0x20_0008).contains(&ptr) {
                for (dst, &src) in self.id.iter_mut().zip(&self.nvm.holding) {
                    *dst &= src;
                }
            }
            self.nvm.holding = [0xFF; 8];
        }
        let until = t0 + round_up4(self.timing.flash_write);
        self.nvm.stalled = true;
        self.state = CpuState::Stalled { until };
        self.schedule(Ev::Nvm, until);
    }

    pub(crate) fn nvm_event(&mut self, _t: u64) {
        if self.nvm.ee_busy {
            let (a, d) = self.nvm.ee_pending;
            self.eeprom[a as usize] = d;
            self.nvm.ee_busy = false;
        }
        self.nvm.stalled = false;
        let con = &mut self.ram[EECON1 as usize];
        *con &= !(EECON1_WR | EECON1_FREE);
        self.set_flag(PIR2, PIR2_EEIF);
    }

    // ------------------------------------------------------------------ A/D (register level)

    pub(crate) fn write_adcon0(&mut self, v: u8) {
        let old = self.ram[ADCON0 as usize];
        if old & ADCON0_GO != 0 {
            // A conversion is in progress: clearing GO aborts it, other bits stick.
            if v & ADCON0_GO == 0 {
                self.cancel(Ev::Adc);
                self.ram[ADCON0 as usize] = v;
            }
            return;
        }
        self.ram[ADCON0 as usize] = v;
        if v & (ADCON0_GO | ADCON0_ADON) == ADCON0_GO | ADCON0_ADON {
            let adcs = (self.ram[ADCON1 as usize] >> 4 & 4) | (v >> 6);
            let tad = match adcs {
                0 => 2,
                1 => 8,
                2 => 32,
                4 => 4,
                5 => 16,
                6 => 64,
                _ => self.timing.adc_rc_conversion / 12,
            };
            // ASSUMPTION(ref): a 10-bit conversion takes 12 TAD from the GO write.
            self.schedule(Ev::Adc, round_up4(self.ctx_t) + 4 + 12 * tad);
        } else if v & ADCON0_GO != 0 {
            self.ram[ADCON0 as usize] &= !ADCON0_GO;
        }
    }

    pub(crate) fn adc_event(&mut self, t: u64) {
        let ch = (self.ram[ADCON0 as usize] >> 3) & 7;
        let tb = self.board_time(t);
        let v = self.board.analog_input(ch, tb) & 0x3FF;
        let (h, l) = if self.ram[ADCON1 as usize] & ADCON1_ADFM != 0 {
            ((v >> 8) as u8, v as u8)
        } else {
            ((v >> 2) as u8, (v << 6) as u8)
        };
        self.ram[ADRESH as usize] = h;
        self.ram[ADRESL as usize] = l;
        self.ram[ADCON0 as usize] &= !ADCON0_GO;
        self.set_flag(PIR1, PIR1_ADIF);
        self.refresh_board_event();
    }
}
