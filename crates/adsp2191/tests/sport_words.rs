//! The word-level SPORT model: supported configurations, channel selection, frame
//! syncs after warm-up, the TX buffer → shifter → channel path with its interrupt and
//! underflow, and the two-word RX buffer with overflow and STATR.

use adsp2191::sport::{TxEdge, WARMUP_EDGES, WordPort, cr, stat};

const TCR: u16 = 0x00;
const RCR: u16 = 0x01;
const TX: u16 = 0x02;
const RX: u16 = 0x03;
const STATR: u16 = 0x08;
const MTCS0: u16 = 0x09;
const MRCS0: u16 = 0x11;
const MCMC1: u16 = 0x19;
const MCMC2: u16 = 0x1A;

const SLEN16: u16 = 15 << cr::SLEN_SHIFT;

/// A port in 16-channel multichannel mode with channels 0–3 and 8–11 selected, both
/// directions enabled at core cycle 0.
fn port() -> WordPort {
    let mut p = WordPort::default();
    p.write(MTCS0, 0x0F0F, 0);
    p.write(MRCS0, 0x0F0F, 0);
    p.write(MCMC1, 0x0021 | 1 << 1, 0); // MCE, WSIZE = 1 (16 channels), MFD = 1
    p.write(MCMC2, 0x000C, 0);
    p.write(TCR, cr::SPEN | SLEN16, 0);
    p.write(RCR, cr::SPEN | SLEN16, 0);
    p
}

#[test]
fn configuration_queries() {
    let p = port();
    assert!(p.supported());
    assert!(p.tx_enabled() && p.rx_enabled());
    assert_eq!(p.frame_chans(), 16);
    assert_eq!(p.frame_delay(), 1);
    let sel: Vec<u16> = (0..16).filter(|&c| p.tx_channel(c)).collect();
    assert_eq!(sel, [0, 1, 2, 3, 8, 9, 10, 11]);
    assert_eq!((0..16).filter(|&c| p.rx_channel(c)).count(), 8);
    assert_eq!(WARMUP_EDGES, 3);
    assert_eq!(p.peek(MCMC1), 0x0023);
}

#[test]
fn unsupported_configurations_transfer_nothing() {
    let configs: [(u16, u16, u16); 4] = [
        (0, 0, 0x0021),                // fine
        (cr::ICLK, 0, 0x0021),         // internal clock
        (0, cr::IFS, 0x0021),          // internal frame sync
        (0, 0, 0x0020),                // not multichannel
    ];
    for (i, (t, r, m)) in configs.into_iter().enumerate() {
        let mut p = WordPort::new();
        p.write(MCMC1, m, 0);
        p.write(TCR, cr::SPEN | t, 0);
        p.write(RCR, cr::SPEN | r, 0);
        assert_eq!(p.supported(), i == 0, "config {i}");
        let sync = p.frame_sync(10, 10);
        assert_eq!(sync, if i == 0 { (true, true) } else { (false, false) });
    }
    // More than 16 channels per frame.
    let mut p = WordPort::new();
    p.write(MCMC1, 0x0041, 0);
    assert_eq!(p.frame_chans(), 24);
    assert!(!p.supported());
}

#[test]
fn frame_sync_honoured_only_after_warmup() {
    let mut p = port();
    assert_eq!(p.frame_sync(WARMUP_EDGES, WARMUP_EDGES), (false, false));
    assert!(!p.tx_in_frame() && !p.rx_in_frame());
    assert_eq!(p.frame_sync(WARMUP_EDGES + 1, 0), (true, false));
    assert!(p.tx_in_frame() && !p.rx_in_frame());
    assert_eq!(p.frame_sync(0, WARMUP_EDGES + 1), (false, true));
    assert!(p.rx_in_frame());
}

#[test]
fn enable_records_cycle_and_raises_tx_interrupt_once() {
    let mut p = WordPort::new();
    p.write(TCR, cr::SPEN, 123);
    p.write(RCR, cr::SPEN, 456);
    assert_eq!((p.tx_enabled_at(), p.rx_enabled_at()), (123, 456));
    assert!(p.take_enable_pulse());
    assert!(!p.take_enable_pulse());
    // Re-writing an enabled TCR is not a new enable.
    p.write(TCR, cr::SPEN, 999);
    assert_eq!(p.tx_enabled_at(), 123);
    assert!(!p.take_enable_pulse());
}

#[test]
fn tx_buffer_shifter_and_channel_words() {
    let mut p = port();
    p.frame_sync(10, 10);
    assert_eq!(p.statr() & stat::TXS, 0);
    p.write(TX, 0x1111, 100);
    assert!(p.tx_buf_full());
    assert_eq!(p.tx_buf_at(), 100);
    assert_eq!(p.peek(TX), 0x1111);
    assert_ne!(p.read(STATR) & stat::TXS, 0);
    // A second write to the full buffer replaces the word but keeps its time.
    p.write(TX, 0x2222, 150);
    assert_eq!((p.peek(TX), p.tx_buf_at()), (0x2222, 100));
    assert!(p.tx_refill_waiting());
    // An edge whose predecessor came before the write does not refill.
    assert!(!p.tx_would_refill(99));
    assert_eq!(p.tx_edge(TxEdge::Idle, 99), (false, None));
    assert!(p.tx_would_refill(100));
    // The next one does, with the transmit interrupt, and channel 0 sends it.
    assert_eq!(p.tx_edge(TxEdge::Start(0), 100), (true, Some(0x2222)));
    assert!(p.tx_busy());
    assert!(!p.tx_loaded() && !p.tx_buf_full());
    // While busy the shifter is not refilled.
    p.write(TX, 0x3333, 200);
    assert_eq!(p.tx_edge(TxEdge::Idle, 200), (false, None));
    assert!(p.tx_buf_full());
    // The next channel start frees the shifter, refills it and sends the new word.
    assert_eq!(p.tx_edge(TxEdge::Start(1), 300), (true, Some(0x3333)));
    // Channel 4 is not selected: three-stated, the shifter stays free.
    assert_eq!(p.tx_edge(TxEdge::Start(4), 400), (false, None));
    assert!(!p.tx_busy());
    assert_eq!(p.statr() & stat::TUVF, 0);
}

#[test]
fn tx_underflow_repeats_the_last_word() {
    let mut p = port();
    p.frame_sync(10, 10);
    p.write(TX, 0xABCD, 0);
    assert_eq!(p.tx_edge(TxEdge::Start(0), 0), (true, Some(0xABCD)));
    assert_eq!(p.tx_edge(TxEdge::Start(1), 1), (false, Some(0xABCD)));
    assert_ne!(p.statr() & stat::TUVF, 0);
    // The frame end leaves the frame; later starts send nothing until a new sync.
    assert_eq!(p.tx_edge(TxEdge::End, 2), (false, None));
    assert!(!p.tx_in_frame());
    assert_eq!(p.tx_edge(TxEdge::Start(2), 3), (false, None));
    // Disabling clears the underflow and the buffers.
    p.write(TX, 1, 4);
    p.write(TCR, SLEN16, 5);
    assert!(!p.tx_enabled());
    assert_eq!(p.statr() & (stat::TUVF | stat::TXS), 0);
    assert_eq!(p.tx_edge(TxEdge::Start(0), 6), (false, None));
}

#[test]
fn tx_words_are_companded_on_write() {
    let mut p = port();
    p.write(TCR, 0, 0);
    p.write(TCR, cr::SPEN | 2 << 2 | 7 << cr::SLEN_SHIFT, 0);
    p.write(TX, 0, 1);
    assert_eq!(p.peek(TX), 0xFF, "µ-law of 0");
}

#[test]
fn rx_buffer_overflow_channel_counter_and_formatting() {
    let mut p = port();
    assert!(!p.rx_word(0, 1), "not in a frame yet");
    p.frame_sync(10, 10);
    assert!(p.rx_word(0, 0x0100));
    assert!(p.take_rx_pulse());
    assert!(!p.take_rx_pulse());
    assert!(!p.rx_word(4, 0x0200), "channel 4 not selected");
    assert!(!p.take_rx_pulse());
    assert_eq!(p.statr() >> 4 & 0x7F, 5, "STATR channel counter");
    assert!(p.rx_word(8, 0x0300));
    assert!(p.rx_word(9, 0x0400));
    let s = p.statr();
    assert_eq!(s & (stat::RXS | stat::ROVF), stat::RXS | stat::ROVF);
    assert_eq!(p.peek(RX), 0x0100);
    assert_eq!(p.read(RX), 0x0100);
    assert_eq!(p.read(RX), 0x0400, "third word replaced the second");
    assert_eq!(p.read(RX), 0x0400, "empty buffer: old data");
    assert_eq!(p.peek(RX), 0x0400);
    // The frame ends after channel 15.
    assert!(!p.rx_word(15, 0));
    assert!(!p.rx_in_frame());
    assert!(!p.rx_word(0, 0));
    // Disabling clears ROVF; sign extension per RCR DTYPE.
    p.write(RCR, 0, 0);
    assert_eq!(p.statr() & stat::ROVF, 0);
    p.write(RCR, cr::SPEN | 1 << 2 | 7 << cr::SLEN_SHIFT, 0);
    p.frame_sync(0, 10);
    p.rx_word(0, 0x1F0);
    assert_eq!(p.read(RX), 0xFFF0);
}

#[test]
fn register_file_passes_through() {
    let mut p = WordPort::new();
    p.write(0x04, 7, 0);
    p.write(MTCS0 + 7, 0x8000, 0);
    assert_eq!(p.peek(0x04), 7);
    assert_eq!(p.read(MTCS0 + 7), 0x8000);
    assert_eq!(p.peek(TCR), 0);
    assert_eq!(p.peek(STATR), 0);
}
