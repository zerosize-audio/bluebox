//! The SPI register file (data sheet Tables 12–20).
//!
//! Sixteen 10-bit registers selected by the address field of the control word. All
//! control registers reset to zero ("all control registers default to zero at
//! power-up"); the four ADC peak registers are read-only and the last address is
//! reserved.

/// One of the sixteen register addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Reg {
    /// DAC Control 1: de-emphasis, serial mode, word width, power-down, interpolator.
    DacCtrl1 = 0,
    /// DAC Control 2: per-channel mute.
    DacCtrl2 = 1,
    /// DAC1 left volume.
    Dac1LVol = 2,
    /// DAC1 right volume.
    Dac1RVol = 3,
    /// DAC2 left volume.
    Dac2LVol = 4,
    /// DAC2 right volume.
    Dac2RVol = 5,
    /// DAC3 left volume.
    Dac3LVol = 6,
    /// DAC3 right volume.
    Dac3RVol = 7,
    /// ADC1 left peak level (read-only).
    Adc1LPeak = 8,
    /// ADC1 right peak level (read-only).
    Adc1RPeak = 9,
    /// ADC2 left peak level (read-only).
    Adc2LPeak = 10,
    /// ADC2 right peak level (read-only).
    Adc2RPeak = 11,
    /// ADC Control 1: high-pass filter, power-down, sample rate, PGA gains.
    AdcCtrl1 = 12,
    /// ADC Control 2: AUX master/slave, serial mode, word width, per-channel mute.
    AdcCtrl2 = 13,
    /// ADC Control 3: clock mode and ADC2 input configuration.
    AdcCtrl3 = 14,
    /// Reserved.
    Reserved = 15,
}

impl Reg {
    /// Every address in order.
    pub const ALL: [Self; 16] = [
        Self::DacCtrl1,
        Self::DacCtrl2,
        Self::Dac1LVol,
        Self::Dac1RVol,
        Self::Dac2LVol,
        Self::Dac2RVol,
        Self::Dac3LVol,
        Self::Dac3RVol,
        Self::Adc1LPeak,
        Self::Adc1RPeak,
        Self::Adc2LPeak,
        Self::Adc2RPeak,
        Self::AdcCtrl1,
        Self::AdcCtrl2,
        Self::AdcCtrl3,
        Self::Reserved,
    ];

    /// The register at a 4-bit address (the upper bits are ignored).
    #[must_use]
    pub const fn from_addr(addr: u8) -> Self {
        Self::ALL[(addr & 0xF) as usize]
    }

    /// The 4-bit address.
    #[must_use]
    pub const fn addr(self) -> u8 {
        self as u8
    }

    /// Whether this is one of the read-only ADC peak registers.
    #[must_use]
    pub const fn is_peak(self) -> bool {
        matches!(self as u8, 8..=11)
    }

    /// Whether this is a DAC register (addresses 0–7).
    #[must_use]
    pub const fn is_dac(self) -> bool {
        (self as u8) < 8
    }

    /// Value after reset: every register reads zero.
    #[must_use]
    pub const fn reset_value(self) -> u16 {
        0
    }
}

/// Mask of the 10-bit data field.
pub const DATA_MASK: u16 = 0x3FF;

/// A control word as it travels on CDATA: `addr[15:12] | R/W[11] | 0[10] | data[9:0]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ControlWord {
    /// Register.
    pub reg: Reg,
    /// `true` = read (bit 11 set).
    pub read: bool,
    /// The 10-bit data field.
    pub data: u16,
}

impl ControlWord {
    /// A write of `data` (masked to 10 bits) to `reg`.
    #[must_use]
    pub const fn write(reg: Reg, data: u16) -> Self {
        Self {
            reg,
            read: false,
            data: data & DATA_MASK,
        }
    }

    /// A read of `reg`.
    #[must_use]
    pub const fn read(reg: Reg) -> Self {
        Self {
            reg,
            read: true,
            data: 0,
        }
    }

    /// The 16-bit word, MSB first on the wire.
    #[must_use]
    pub const fn encode(self) -> u16 {
        ((self.reg as u16) << 12) | ((self.read as u16) << 11) | (self.data & DATA_MASK)
    }

    /// Decodes a 16-bit word (bit 10, reserved, is ignored).
    #[must_use]
    pub const fn decode(word: u16) -> Self {
        Self {
            reg: Reg::from_addr((word >> 12) as u8),
            read: word & (1 << 11) != 0,
            data: word & DATA_MASK,
        }
    }
}

/// A serial data format (DAC Control 1 bits 7:5, ADC Control 2 bits 8:6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SerialMode {
    /// I²S: LRCLK low = left, MSB one BCLK after the LRCLK edge.
    #[default]
    I2s,
    /// Right-justified: LRCLK high = left, LSB on the last BCLK of the half frame.
    RightJustified,
    /// DSP: one-BCLK LRCLK pulse at 2·fs, MSB one BCLK after it, left first.
    Dsp,
    /// Left-justified: LRCLK high = left, MSB with the LRCLK edge.
    LeftJustified,
    /// Packed mode 256: one 256-BCLK frame per sample on one data pin.
    Packed256,
    /// Packed mode 128: one 128-BCLK frame per sample on one data pin.
    Packed128,
    /// Packed AUX (TDM) mode: 8 × 32-bit slots for a single DSP serial port plus the
    /// auxiliary I²S interface. ADC Control 2 only; it overrides the DAC serial mode.
    PackedAux,
}

impl SerialMode {
    /// Decodes a 3-bit field.
    ///
    // ASSUMPTION(Table 14, Table 18): the reserved codes (110/111 for the DAC, 111 for
    // the ADC) behave as I²S, the reset format.
    #[must_use]
    pub const fn from_bits(bits: u16, adc: bool) -> Self {
        match bits & 7 {
            1 => Self::RightJustified,
            2 => Self::Dsp,
            3 => Self::LeftJustified,
            4 => Self::Packed256,
            5 => Self::Packed128,
            6 if adc => Self::PackedAux,
            _ => Self::I2s,
        }
    }

    /// The 3-bit code.
    #[must_use]
    pub const fn bits(self) -> u16 {
        match self {
            Self::I2s => 0,
            Self::RightJustified => 1,
            Self::Dsp => 2,
            Self::LeftJustified => 3,
            Self::Packed256 => 4,
            Self::Packed128 => 5,
            Self::PackedAux => 6,
        }
    }
}

/// Serial word width (DAC Control 1 bits 4:3, ADC Control 2 bits 5:4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WordWidth {
    /// 24 bits (reset).
    #[default]
    W24,
    /// 20 bits.
    W20,
    /// 16 bits.
    W16,
}

impl WordWidth {
    /// Decodes a 2-bit field.
    ///
    // ASSUMPTION(Table 14, Table 18): the reserved code 11 behaves as 24 bits.
    #[must_use]
    pub const fn from_bits(bits: u16) -> Self {
        match bits & 3 {
            1 => Self::W20,
            2 => Self::W16,
            _ => Self::W24,
        }
    }

    /// Number of bits.
    #[must_use]
    pub const fn bits(self) -> u32 {
        match self {
            Self::W24 => 24,
            Self::W20 => 20,
            Self::W16 => 16,
        }
    }
}

/// De-emphasis curve selection (DAC Control 1 bits 9:8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Deemphasis {
    /// Off.
    #[default]
    None,
    /// 50/15 µs at 44.1 kHz.
    Fs44k1,
    /// 50/15 µs at 32 kHz.
    Fs32k,
    /// 50/15 µs at 48 kHz.
    Fs48k,
}

impl Deemphasis {
    /// Decodes a 2-bit field.
    #[must_use]
    pub const fn from_bits(bits: u16) -> Self {
        match bits & 3 {
            1 => Self::Fs44k1,
            2 => Self::Fs32k,
            3 => Self::Fs48k,
            _ => Self::None,
        }
    }
}

/// Master clock ratio (ADC Control 3 bits 7:6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ClockMode {
    /// MCLK = 256·fs (reset); the internal 512·fs clock comes from a doubler.
    #[default]
    X256,
    /// MCLK = 512·fs, used directly.
    X512,
    /// MCLK = 768·fs; doubled to 1536·fs and divided by three.
    X768,
}

impl ClockMode {
    /// Decodes a 2-bit field.
    ///
    // ASSUMPTION(Table 19): the reserved code 11 behaves as 256·fs.
    #[must_use]
    pub const fn from_bits(bits: u16) -> Self {
        match bits & 3 {
            1 => Self::X512,
            2 => Self::X768,
            _ => Self::X256,
        }
    }

    /// MCLK periods per 48 kHz-mode sample.
    #[must_use]
    pub const fn ratio(self) -> u32 {
        match self {
            Self::X256 => 256,
            Self::X512 => 512,
            Self::X768 => 768,
        }
    }

    /// MCLK half periods ("edges") per internal 512·fs clock tick.
    #[must_use]
    pub const fn edges_per_tick(self) -> u32 {
        match self {
            Self::X256 => 1,
            Self::X512 => 2,
            Self::X768 => 3,
        }
    }
}

/// The raw register file with typed views of the control fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Registers {
    raw: [u16; 16],
}

impl Registers {
    /// All registers at their reset value.
    #[must_use]
    pub const fn new() -> Self {
        Self { raw: [0; 16] }
    }

    /// The raw 10-bit value.
    #[must_use]
    pub const fn get(&self, reg: Reg) -> u16 {
        self.raw[reg as usize]
    }

    /// Stores a raw value (masked to 10 bits).
    pub const fn set(&mut self, reg: Reg, v: u16) {
        self.raw[reg as usize] = v & DATA_MASK;
    }

    const fn field(&self, reg: Reg, shift: u16, mask: u16) -> u16 {
        (self.raw[reg as usize] >> shift) & mask
    }

    /// DAC de-emphasis.
    #[must_use]
    pub const fn deemphasis(&self) -> Deemphasis {
        Deemphasis::from_bits(self.field(Reg::DacCtrl1, 8, 3))
    }

    /// DAC serial mode as programmed (Packed AUX in ADC Control 2 overrides it).
    #[must_use]
    pub const fn dac_mode(&self) -> SerialMode {
        SerialMode::from_bits(self.field(Reg::DacCtrl1, 5, 7), false)
    }

    /// DAC word width.
    #[must_use]
    pub const fn dac_width(&self) -> WordWidth {
        WordWidth::from_bits(self.field(Reg::DacCtrl1, 3, 3))
    }

    /// DAC digital power-down.
    #[must_use]
    pub const fn dac_power_down(&self) -> bool {
        self.field(Reg::DacCtrl1, 2, 1) != 0
    }

    /// DAC interpolator in 4× (96 kHz) mode.
    #[must_use]
    pub const fn dac_96k(&self) -> bool {
        self.field(Reg::DacCtrl1, 1, 1) != 0
    }

    /// Mute of DAC channel `ch` (0 = 1L, 1 = 1R, 2 = 2L, 3 = 2R, 4 = 3L, 5 = 3R).
    #[must_use]
    pub const fn dac_mute(&self, ch: usize) -> bool {
        self.raw[Reg::DacCtrl2 as usize] & (1 << ch) != 0
    }

    /// Volume of DAC channel `ch` (0–1023).
    #[must_use]
    pub const fn dac_volume(&self, ch: usize) -> u16 {
        self.raw[Reg::Dac1LVol as usize + ch]
    }

    /// ADC high-pass filter enabled.
    #[must_use]
    pub const fn adc_hpf(&self) -> bool {
        self.field(Reg::AdcCtrl1, 8, 1) != 0
    }

    /// ADC digital power-down.
    #[must_use]
    pub const fn adc_power_down(&self) -> bool {
        self.field(Reg::AdcCtrl1, 7, 1) != 0
    }

    /// ADC at 96 kHz (two channels only).
    #[must_use]
    pub const fn adc_96k(&self) -> bool {
        self.field(Reg::AdcCtrl1, 6, 1) != 0
    }

    /// ADC2 PGA gain in dB for side `right`.
    ///
    // ASSUMPTION(Table 17): the reserved gain codes 101–111 behave as 12 dB.
    #[must_use]
    pub const fn pga_gain_db(&self, right: bool) -> u16 {
        let code = if right {
            self.field(Reg::AdcCtrl1, 0, 7)
        } else {
            self.field(Reg::AdcCtrl1, 3, 7)
        };
        if code > 4 { 12 } else { code * 3 }
    }

    /// AUX mode master (`true`) or slave.
    #[must_use]
    pub const fn aux_master(&self) -> bool {
        self.field(Reg::AdcCtrl2, 9, 1) != 0
    }

    /// ADC serial mode.
    #[must_use]
    pub const fn adc_mode(&self) -> SerialMode {
        SerialMode::from_bits(self.field(Reg::AdcCtrl2, 6, 7), true)
    }

    /// ADC word width.
    #[must_use]
    pub const fn adc_width(&self) -> WordWidth {
        WordWidth::from_bits(self.field(Reg::AdcCtrl2, 4, 3))
    }

    /// Mute of ADC channel `ch` (0 = 1L, 1 = 1R, 2 = 2L, 3 = 2R).
    #[must_use]
    pub const fn adc_mute(&self, ch: usize) -> bool {
        self.raw[Reg::AdcCtrl2 as usize] & (1 << ch) != 0
    }

    /// Clock mode.
    #[must_use]
    pub const fn clock_mode(&self) -> ClockMode {
        ClockMode::from_bits(self.field(Reg::AdcCtrl3, 6, 3))
    }

    /// ADC2 input configuration for side `right`.
    #[must_use]
    pub const fn adc2_input(&self, right: bool) -> Adc2Input {
        let r = self.raw[Reg::AdcCtrl3 as usize];
        let (single, enable, select) = if right {
            (r & (1 << 4) != 0, r & (1 << 1) != 0, r & 1 != 0)
        } else {
            (r & (1 << 5) != 0, r & (1 << 3) != 0, r & (1 << 2) != 0)
        };
        match (enable, single) {
            (false, _) => Adc2Input::Direct,
            (true, false) => Adc2Input::DifferentialPga,
            (true, true) => Adc2Input::Mux { input1: select },
        }
    }

    /// The effective DAC serial mode: Packed AUX "affects the entire chip".
    #[must_use]
    pub const fn effective_dac_mode(&self) -> SerialMode {
        match self.adc_mode() {
            SerialMode::PackedAux => SerialMode::PackedAux,
            _ => self.dac_mode(),
        }
    }
}

/// How one side of ADC2 is fed (ADC Control 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Adc2Input {
    /// Direct differential input to the switched-capacitor modulator, no PGA.
    Direct,
    /// Differential input through the PGA.
    DifferentialPga,
    /// Single-ended input through the MUX and PGA; `input1` selects MUX input 1.
    Mux {
        /// MUX input 1 (`true`) or input 0.
        input1: bool,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_word_round_trip() {
        let w = ControlWord::write(Reg::AdcCtrl2, 0x380);
        assert_eq!(w.encode(), 0xD380);
        assert_eq!(ControlWord::decode(0xD380), w);
        assert_eq!(ControlWord::read(Reg::Adc1LPeak).encode(), 0x8800);
    }

    #[test]
    fn board_init_fields() {
        let mut r = Registers::new();
        r.set(Reg::AdcCtrl2, 0x380);
        r.set(Reg::AdcCtrl3, 0x00A);
        r.set(Reg::AdcCtrl1, 0x100);
        assert_eq!(r.adc_mode(), SerialMode::PackedAux);
        assert!(r.aux_master());
        assert_eq!(r.adc_width(), WordWidth::W24);
        assert_eq!(r.effective_dac_mode(), SerialMode::PackedAux);
        assert!(r.adc_hpf());
        assert_eq!(r.adc2_input(false), Adc2Input::DifferentialPga);
        assert_eq!(r.adc2_input(true), Adc2Input::DifferentialPga);
        assert_eq!(r.clock_mode(), ClockMode::X256);
    }
}
