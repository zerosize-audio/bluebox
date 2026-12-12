//! Special function register addresses and bit masks (DS39564C Table 4-1/4-2).
//!
//! Addresses are 12-bit data-memory addresses. Bit constants are masks, named
//! `<REGISTER>_<BIT>`.

#![allow(missing_docs)]

pub const TOSU: u16 = 0xFFF;
pub const TOSH: u16 = 0xFFE;
pub const TOSL: u16 = 0xFFD;
pub const STKPTR: u16 = 0xFFC;
pub const PCLATU: u16 = 0xFFB;
pub const PCLATH: u16 = 0xFFA;
pub const PCL: u16 = 0xFF9;
pub const TBLPTRU: u16 = 0xFF8;
pub const TBLPTRH: u16 = 0xFF7;
pub const TBLPTRL: u16 = 0xFF6;
pub const TABLAT: u16 = 0xFF5;
pub const PRODH: u16 = 0xFF4;
pub const PRODL: u16 = 0xFF3;
pub const INTCON: u16 = 0xFF2;
pub const INTCON2: u16 = 0xFF1;
pub const INTCON3: u16 = 0xFF0;
pub const INDF0: u16 = 0xFEF;
pub const POSTINC0: u16 = 0xFEE;
pub const POSTDEC0: u16 = 0xFED;
pub const PREINC0: u16 = 0xFEC;
pub const PLUSW0: u16 = 0xFEB;
pub const FSR0H: u16 = 0xFEA;
pub const FSR0L: u16 = 0xFE9;
pub const WREG: u16 = 0xFE8;
pub const INDF1: u16 = 0xFE7;
pub const POSTINC1: u16 = 0xFE6;
pub const POSTDEC1: u16 = 0xFE5;
pub const PREINC1: u16 = 0xFE4;
pub const PLUSW1: u16 = 0xFE3;
pub const FSR1H: u16 = 0xFE2;
pub const FSR1L: u16 = 0xFE1;
pub const BSR: u16 = 0xFE0;
pub const INDF2: u16 = 0xFDF;
pub const POSTINC2: u16 = 0xFDE;
pub const POSTDEC2: u16 = 0xFDD;
pub const PREINC2: u16 = 0xFDC;
pub const PLUSW2: u16 = 0xFDB;
pub const FSR2H: u16 = 0xFDA;
pub const FSR2L: u16 = 0xFD9;
pub const STATUS: u16 = 0xFD8;
pub const TMR0H: u16 = 0xFD7;
pub const TMR0L: u16 = 0xFD6;
pub const T0CON: u16 = 0xFD5;
pub const OSCCON: u16 = 0xFD3;
pub const LVDCON: u16 = 0xFD2;
pub const WDTCON: u16 = 0xFD1;
pub const RCON: u16 = 0xFD0;
pub const TMR1H: u16 = 0xFCF;
pub const TMR1L: u16 = 0xFCE;
pub const T1CON: u16 = 0xFCD;
pub const TMR2: u16 = 0xFCC;
pub const PR2: u16 = 0xFCB;
pub const T2CON: u16 = 0xFCA;
pub const SSPBUF: u16 = 0xFC9;
pub const SSPADD: u16 = 0xFC8;
pub const SSPSTAT: u16 = 0xFC7;
pub const SSPCON1: u16 = 0xFC6;
pub const SSPCON2: u16 = 0xFC5;
pub const ADRESH: u16 = 0xFC4;
pub const ADRESL: u16 = 0xFC3;
pub const ADCON0: u16 = 0xFC2;
pub const ADCON1: u16 = 0xFC1;
pub const CCPR1H: u16 = 0xFBF;
pub const CCPR1L: u16 = 0xFBE;
pub const CCP1CON: u16 = 0xFBD;
pub const CCPR2H: u16 = 0xFBC;
pub const CCPR2L: u16 = 0xFBB;
pub const CCP2CON: u16 = 0xFBA;
pub const TMR3H: u16 = 0xFB3;
pub const TMR3L: u16 = 0xFB2;
pub const T3CON: u16 = 0xFB1;
pub const SPBRG: u16 = 0xFAF;
pub const RCREG: u16 = 0xFAE;
pub const TXREG: u16 = 0xFAD;
pub const TXSTA: u16 = 0xFAC;
pub const RCSTA: u16 = 0xFAB;
pub const EEADR: u16 = 0xFA9;
pub const EEDATA: u16 = 0xFA8;
pub const EECON2: u16 = 0xFA7;
pub const EECON1: u16 = 0xFA6;
pub const IPR2: u16 = 0xFA2;
pub const PIR2: u16 = 0xFA1;
pub const PIE2: u16 = 0xFA0;
pub const IPR1: u16 = 0xF9F;
pub const PIR1: u16 = 0xF9E;
pub const PIE1: u16 = 0xF9D;
pub const TRISE: u16 = 0xF96;
pub const TRISD: u16 = 0xF95;
pub const TRISC: u16 = 0xF94;
pub const TRISB: u16 = 0xF93;
pub const TRISA: u16 = 0xF92;
pub const LATE: u16 = 0xF8D;
pub const LATD: u16 = 0xF8C;
pub const LATC: u16 = 0xF8B;
pub const LATB: u16 = 0xF8A;
pub const LATA: u16 = 0xF89;
pub const PORTE: u16 = 0xF84;
pub const PORTD: u16 = 0xF83;
pub const PORTC: u16 = 0xF82;
pub const PORTB: u16 = 0xF81;
pub const PORTA: u16 = 0xF80;

// STATUS
pub const STATUS_C: u8 = 0x01;
pub const STATUS_DC: u8 = 0x02;
pub const STATUS_Z: u8 = 0x04;
pub const STATUS_OV: u8 = 0x08;
pub const STATUS_N: u8 = 0x10;

// INTCON
pub const INTCON_GIEH: u8 = 0x80;
pub const INTCON_GIEL: u8 = 0x40;
pub const INTCON_TMR0IE: u8 = 0x20;
pub const INTCON_INT0IE: u8 = 0x10;
pub const INTCON_RBIE: u8 = 0x08;
pub const INTCON_TMR0IF: u8 = 0x04;
pub const INTCON_INT0IF: u8 = 0x02;
pub const INTCON_RBIF: u8 = 0x01;
// INTCON2
pub const INTCON2_RBPU: u8 = 0x80;
pub const INTCON2_INTEDG0: u8 = 0x40;
pub const INTCON2_INTEDG1: u8 = 0x20;
pub const INTCON2_INTEDG2: u8 = 0x10;
pub const INTCON2_TMR0IP: u8 = 0x04;
pub const INTCON2_RBIP: u8 = 0x01;
// INTCON3
pub const INTCON3_INT2IP: u8 = 0x80;
pub const INTCON3_INT1IP: u8 = 0x40;
pub const INTCON3_INT2IE: u8 = 0x10;
pub const INTCON3_INT1IE: u8 = 0x08;
pub const INTCON3_INT2IF: u8 = 0x02;
pub const INTCON3_INT1IF: u8 = 0x01;

// PIR1/PIE1/IPR1
pub const PIR1_PSPIF: u8 = 0x80;
pub const PIR1_ADIF: u8 = 0x40;
pub const PIR1_RCIF: u8 = 0x20;
pub const PIR1_TXIF: u8 = 0x10;
pub const PIR1_SSPIF: u8 = 0x08;
pub const PIR1_CCP1IF: u8 = 0x04;
pub const PIR1_TMR2IF: u8 = 0x02;
pub const PIR1_TMR1IF: u8 = 0x01;
// PIR2/PIE2/IPR2
pub const PIR2_EEIF: u8 = 0x10;
pub const PIR2_BCLIF: u8 = 0x08;
pub const PIR2_LVDIF: u8 = 0x04;
pub const PIR2_TMR3IF: u8 = 0x02;
pub const PIR2_CCP2IF: u8 = 0x01;

// RCON
pub const RCON_IPEN: u8 = 0x80;
pub const RCON_RI: u8 = 0x10;
pub const RCON_TO: u8 = 0x08;
pub const RCON_PD: u8 = 0x04;
pub const RCON_POR: u8 = 0x02;
pub const RCON_BOR: u8 = 0x01;

// STKPTR
pub const STKPTR_STKFUL: u8 = 0x80;
pub const STKPTR_STKUNF: u8 = 0x40;

// T0CON
pub const T0CON_TMR0ON: u8 = 0x80;
pub const T0CON_T08BIT: u8 = 0x40;
pub const T0CON_T0CS: u8 = 0x20;
pub const T0CON_T0SE: u8 = 0x10;
pub const T0CON_PSA: u8 = 0x08;

// T1CON / T3CON
pub const TXCON_RD16: u8 = 0x80;
pub const T1CON_T1OSCEN: u8 = 0x08;
pub const TXCON_SYNC_N: u8 = 0x04;
pub const TXCON_TMRCS: u8 = 0x02;
pub const TXCON_TMRON: u8 = 0x01;

// T2CON
pub const T2CON_TMR2ON: u8 = 0x04;

// SSPSTAT / SSPCON1
pub const SSPSTAT_SMP: u8 = 0x80;
pub const SSPSTAT_CKE: u8 = 0x40;
pub const SSPSTAT_BF: u8 = 0x01;
pub const SSPCON1_WCOL: u8 = 0x80;
pub const SSPCON1_SSPOV: u8 = 0x40;
pub const SSPCON1_SSPEN: u8 = 0x20;
pub const SSPCON1_CKP: u8 = 0x10;

// TXSTA / RCSTA
pub const TXSTA_CSRC: u8 = 0x80;
pub const TXSTA_TX9: u8 = 0x40;
pub const TXSTA_TXEN: u8 = 0x20;
pub const TXSTA_SYNC: u8 = 0x10;
pub const TXSTA_BRGH: u8 = 0x04;
pub const TXSTA_TRMT: u8 = 0x02;
pub const TXSTA_TX9D: u8 = 0x01;
pub const RCSTA_SPEN: u8 = 0x80;
pub const RCSTA_RX9: u8 = 0x40;
pub const RCSTA_SREN: u8 = 0x20;
pub const RCSTA_CREN: u8 = 0x10;
pub const RCSTA_ADDEN: u8 = 0x08;
pub const RCSTA_FERR: u8 = 0x04;
pub const RCSTA_OERR: u8 = 0x02;
pub const RCSTA_RX9D: u8 = 0x01;

// EECON1
pub const EECON1_EEPGD: u8 = 0x80;
pub const EECON1_CFGS: u8 = 0x40;
pub const EECON1_FREE: u8 = 0x10;
pub const EECON1_WRERR: u8 = 0x08;
pub const EECON1_WREN: u8 = 0x04;
pub const EECON1_WR: u8 = 0x02;
pub const EECON1_RD: u8 = 0x01;

// ADCON0
pub const ADCON0_GO: u8 = 0x04;
pub const ADCON0_ADON: u8 = 0x01;
pub const ADCON1_ADFM: u8 = 0x80;

/// Name of an SFR (for diagnostics), or `None` for an unimplemented address.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn name(addr: u16) -> Option<&'static str> {
    Some(match addr {
        TOSU => "TOSU",
        TOSH => "TOSH",
        TOSL => "TOSL",
        STKPTR => "STKPTR",
        PCLATU => "PCLATU",
        PCLATH => "PCLATH",
        PCL => "PCL",
        TBLPTRU => "TBLPTRU",
        TBLPTRH => "TBLPTRH",
        TBLPTRL => "TBLPTRL",
        TABLAT => "TABLAT",
        PRODH => "PRODH",
        PRODL => "PRODL",
        INTCON => "INTCON",
        INTCON2 => "INTCON2",
        INTCON3 => "INTCON3",
        INDF0 => "INDF0",
        POSTINC0 => "POSTINC0",
        POSTDEC0 => "POSTDEC0",
        PREINC0 => "PREINC0",
        PLUSW0 => "PLUSW0",
        FSR0H => "FSR0H",
        FSR0L => "FSR0L",
        WREG => "WREG",
        INDF1 => "INDF1",
        POSTINC1 => "POSTINC1",
        POSTDEC1 => "POSTDEC1",
        PREINC1 => "PREINC1",
        PLUSW1 => "PLUSW1",
        FSR1H => "FSR1H",
        FSR1L => "FSR1L",
        BSR => "BSR",
        INDF2 => "INDF2",
        POSTINC2 => "POSTINC2",
        POSTDEC2 => "POSTDEC2",
        PREINC2 => "PREINC2",
        PLUSW2 => "PLUSW2",
        FSR2H => "FSR2H",
        FSR2L => "FSR2L",
        STATUS => "STATUS",
        TMR0H => "TMR0H",
        TMR0L => "TMR0L",
        T0CON => "T0CON",
        OSCCON => "OSCCON",
        LVDCON => "LVDCON",
        WDTCON => "WDTCON",
        RCON => "RCON",
        TMR1H => "TMR1H",
        TMR1L => "TMR1L",
        T1CON => "T1CON",
        TMR2 => "TMR2",
        PR2 => "PR2",
        T2CON => "T2CON",
        SSPBUF => "SSPBUF",
        SSPADD => "SSPADD",
        SSPSTAT => "SSPSTAT",
        SSPCON1 => "SSPCON1",
        SSPCON2 => "SSPCON2",
        ADRESH => "ADRESH",
        ADRESL => "ADRESL",
        ADCON0 => "ADCON0",
        ADCON1 => "ADCON1",
        CCPR1H => "CCPR1H",
        CCPR1L => "CCPR1L",
        CCP1CON => "CCP1CON",
        CCPR2H => "CCPR2H",
        CCPR2L => "CCPR2L",
        CCP2CON => "CCP2CON",
        TMR3H => "TMR3H",
        TMR3L => "TMR3L",
        T3CON => "T3CON",
        SPBRG => "SPBRG",
        RCREG => "RCREG",
        TXREG => "TXREG",
        TXSTA => "TXSTA",
        RCSTA => "RCSTA",
        EEADR => "EEADR",
        EEDATA => "EEDATA",
        EECON2 => "EECON2",
        EECON1 => "EECON1",
        IPR2 => "IPR2",
        PIR2 => "PIR2",
        PIE2 => "PIE2",
        IPR1 => "IPR1",
        PIR1 => "PIR1",
        PIE1 => "PIE1",
        TRISE => "TRISE",
        TRISD => "TRISD",
        TRISC => "TRISC",
        TRISB => "TRISB",
        TRISA => "TRISA",
        LATE => "LATE",
        LATD => "LATD",
        LATC => "LATC",
        LATB => "LATB",
        LATA => "LATA",
        PORTE => "PORTE",
        PORTD => "PORTD",
        PORTC => "PORTC",
        PORTB => "PORTB",
        PORTA => "PORTA",
        _ => return None,
    })
}
