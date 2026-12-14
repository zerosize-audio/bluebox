//! Stand-in for the native-code translator when the `jit` feature is off: the fast
//! engine always interprets.

use super::Core;

/// Translator statistics (all zero without the `jit` feature).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JitStats {
    /// Regions compiled.
    pub compiled: u64,
    /// Calls into compiled code.
    pub calls: u64,
    /// Instructions executed by compiled code.
    pub instructions: u64,
    /// Regions discarded because the code under them changed.
    pub invalidated: u64,
    /// Times all compiled code was dropped.
    pub resets: u64,
    /// Bytes of native code generated.
    pub code_bytes: u64,
    /// Wall time spent compiling, in nanoseconds.
    pub compile_ns: u64,
    /// Instructions translated (an instruction in several regions counts in each).
    pub translated: u64,
    /// Calls made straight from an exit's inline cache (included in `calls`).
    pub chained: u64,
}

/// How regions get compiled (no effect without the `jit` feature).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct JitConfig {
    /// Entry visits before a region is compiled.
    pub hot: u8,
    /// Compile on the calling thread.
    pub sync: bool,
}

#[derive(Debug, Clone, Default)]
pub(super) struct Jit(());

// The same signatures as the real translator's, so callers don't change.
#[allow(clippy::unused_self)]
impl Core {
    pub(super) const fn jit_dispatch<B>(
        &mut self,
        _tap: &mut super::fast::Tap<'_, B>,
        _lim: &mut u64,
    ) -> super::fast::JitRun {
        super::fast::JitRun::No
    }

    pub(super) const fn jit_invalidate(&mut self, _addr: usize) -> bool {
        false
    }

    pub(super) const fn jit_reset(&mut self) {}

    /// Turns native-code translation on or off (no effect without the `jit` feature).
    pub const fn set_jit(&mut self, _on: bool) {}

    /// Sets how regions get compiled (no effect without the `jit` feature).
    pub const fn set_jit_config(&mut self, _cfg: JitConfig) {}

    /// Enables or disables real-time lean JIT codegen (no effect without the `jit` feature).
    pub const fn set_jit_lean(&mut self, _lean: bool) {}

    /// Whether real-time lean JIT codegen is enabled.
    #[must_use]
    pub const fn jit_lean(&self) -> bool {
        false
    }

    /// Whether the fast engine uses native-code translation.
    #[must_use]
    pub const fn jit_enabled(&self) -> bool {
        false
    }

    /// Translator statistics.
    #[must_use]
    pub fn jit_stats(&self) -> JitStats {
        JitStats::default()
    }
}
