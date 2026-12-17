//! Native-code translation for [`Pic18::run_until`] with Cranelift.
//!
//! Compiles reachable PIC18 flash superblocks to native code on demand, keeping `W`,
//! `STATUS`, `BSR`, `SP`, `now`, `stop`, `instructions` and the GPR RAM pointer in host
//! registers across `CallConv::Tail` transitions. Any SFR, indirect (`FSR`/`INDF`), table,
//! or bank `>= 6` access delegates to the interpreter's exact [`Pic18::execute`] helper so
//! architectural state, flags, peripheral timing and pin events remain 100% cycle-exact.

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::mem::{ManuallyDrop, offset_of};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I8, I32, I64};
use cranelift_codegen::ir::{
    AbiParam, AliasRegion, Block, InstBuilder, MemFlagsData, Signature, Value,
};
use cranelift_codegen::isa::{CallConv, OwnedTargetIsa, TargetFrontendConfig};
use cranelift_codegen::{Context, ir, settings, settings::Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module, default_libcall_names};

use crate::board::Board;
use crate::chip::{CpuState, PC_MASK, Pic18};
use crate::exec::{is_invalid, is_two_word};
use crate::hex::FLASH_SIZE;
use crate::loops::{Loop, decode_loop_words};
use crate::sfr::{
    BSR, EECON1, EECON2, FSR0H, FSR0L, FSR1H, FSR1L, FSR2H, FSR2L, INDF0, INDF1, INDF2, INTCON,
    INTCON2, INTCON3, IPR1, IPR2, LATA, LATE, PCL, PIE1, PIE2, PIR1, PIR2, PLUSW0, PLUSW1, PLUSW2,
    POSTDEC0, POSTDEC1, POSTDEC2, POSTINC0, POSTINC1, POSTINC2, PR2, PREINC0, PREINC1, PREINC2,
    PRODH, PRODL, RCON, SSPCON1, SSPSTAT, STATUS, STATUS_C, STATUS_N, STATUS_Z, STKPTR, T0CON,
    T1CON, T2CON, T3CON, TOSH, TOSL, TOSU, WREG,
};

const FLASH_WORDS: usize = FLASH_SIZE / 2;
/// Maximum instructions discovered per compiled region.
const MAX_NODES: usize = 128;
/// Visits before a PC is queued for background compilation.
const HOT: u8 = 16;

const ALL_FLAGS: u8 = 0x1F;
const ZN_FLAGS: u8 = STATUS_Z | STATUS_N;
const CZN_FLAGS: u8 = STATUS_C | STATUS_Z | STATUS_N;

/// One slot in the word-indexed dispatch table (`16` bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct DispatchSlot {
    /// Entry pointer of the compiled `CallConv::Tail` region (`0` = not compiled).
    func: usize,
    /// Block index within that region.
    entry: u32,
    _pad: u32,
}

/// Shared execution state passed between Rust and compiled PIC18 regions.
#[repr(C)]
pub(crate) struct JitState {
    pub pc: u32,
    pub w: u8,
    pub status: u8,
    pub bsr: u8,
    pub sp: u8,
    pub now: u64,
    pub stop: u64,
    pub instructions: u64,
    pub ram: *mut u8,
    pub stack: *mut u32,
    pub fsr: *mut u16,
    pub sfr_writes: *mut u64,
    pub pic: *mut c_void,
    pub fallback: unsafe extern "C" fn(*mut JitState) -> u8,
    pub fast_fwd: unsafe extern "C" fn(*mut JitState) -> u8,
    pub read_sfr: unsafe extern "C" fn(*mut c_void, u16, u64) -> u8,
    pub write_sfr: unsafe extern "C" fn(*mut JitState, u16, u8) -> u8,
    pub rmw_port: unsafe extern "C" fn(*mut JitState, u32, u8) -> u8,
    pub dispatch: *const DispatchSlot,
}

/// `extern "C"` trampoline entering a `CallConv::Tail` region from Rust.
type EnterFn = unsafe extern "C" fn(usize, *mut JitState, u32, u32, u64, u64, u64, *mut u8) -> u32;

fn make_isa(opt_level: &str) -> OwnedTargetIsa {
    let mut flags = settings::builder();
    flags.set("opt_level", opt_level).expect("flag");
    flags.set("use_colocated_libcalls", "false").expect("flag");
    flags.set("is_pic", "false").expect("flag");
    // `CallConv::Tail` regions need frame pointers: Cranelift panics while emitting them
    // without (x86-64 Linux and Windows; they are always on for Apple targets).
    flags.set("preserve_frame_pointers", "true").expect("flag");
    flags
        .set(
            "enable_verifier",
            if cfg!(debug_assertions) {
                "true"
            } else {
                "false"
            },
        )
        .expect("flag");
    cranelift_native::builder()
        .unwrap_or_else(|e| panic!("host not supported by Cranelift: {e}"))
        .finish(settings::Flags::new(flags))
        .expect("ISA")
}

/// Process-wide shared executable cache for one `(flash_hash, ff_enabled)` firmware image.
/// Lives for `'static` so finalized function pointers remain valid across all voices.
/// Compilation runs off the main thread on a dedicated background worker (`opt_level = "speed"`).
struct SharedCacheInner {
    dispatch: Box<[DispatchSlot]>,
    queued: Box<[bool]>,
    /// Append-only log of newly published `(word_idx, slot)` entries so instances
    /// sync incrementally in O(delta) instead of copying the 512 KiB table.
    published: Vec<(usize, DispatchSlot)>,
}

struct SharedCache {
    enter: EnterFn,
    target_cfg: TargetFrontendConfig,
    isa: OwnedTargetIsa,
    tx: Sender<usize>,
    ready_gen: AtomicU32,
    inner: Mutex<SharedCacheInner>,
}

// SAFETY: `enter` and finalized dispatch pointers refer to `'static` executable code owned by
// the worker thread's `JITModule`, which lives for `'static`. `Sender` is `Send` and guarded
// behind `Mutex` when accessed through `&SharedCache` (or wrapped in `Mutex<Sender>`).
unsafe impl Sync for SharedCache {}

type SharedCacheMap = HashMap<(u64, bool), Arc<SharedCache>>;

fn shared_caches() -> &'static Mutex<SharedCacheMap> {
    static CACHES: OnceLock<Mutex<SharedCacheMap>> = OnceLock::new();
    CACHES.get_or_init(|| Mutex::new(HashMap::new()))
}

// SAFETY: `JITModule` is moved exclusively into the `'static` worker thread and never freed.
struct SendMod(JITModule);
unsafe impl Send for SendMod {}

fn flash_hash(words: &[u16]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &w in words {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

fn get_shared_cache(words: &[u16], ff_enabled: bool) -> Arc<SharedCache> {
    let key = (flash_hash(words), ff_enabled);
    let mut map = shared_caches()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(c) = map.get(&key) {
        return Arc::clone(c);
    }
    let isa = make_isa("speed");
    let mut module = JITModule::new(JITBuilder::with_isa(isa.clone(), default_libcall_names()));
    let target_cfg = module.target_config();
    let mut ctx = module.make_context();
    let mut fctx = FunctionBuilderContext::new();
    let enter = compile_enter_trampoline(&mut module, &mut ctx, &mut fctx);
    let (tx, rx) = channel::<usize>();
    let cache = Arc::new(SharedCache {
        enter,
        target_cfg,
        isa,
        tx,
        ready_gen: AtomicU32::new(0),
        inner: Mutex::new(SharedCacheInner {
            dispatch: vec![DispatchSlot::default(); FLASH_WORDS].into_boxed_slice(),
            queued: vec![false; FLASH_WORDS].into_boxed_slice(),
            published: Vec::with_capacity(4096),
        }),
    });
    let worker_cache = Arc::clone(&cache);
    let flash_copy: Box<[u16]> = words.to_vec().into_boxed_slice();
    let mut smod = SendMod(module);
    std::thread::Builder::new()
        .name("pic-jit".into())
        .spawn(move || {
            let mut names = 0u32;
            let mut local_dispatch = vec![DispatchSlot::default(); FLASH_WORDS].into_boxed_slice();
            let ptr_ty = target_cfg.pointer_type();
            while let Ok(start_w) = rx.recv() {
                if start_w >= FLASH_WORDS || local_dispatch[start_w].func != 0 {
                    continue;
                }
                let nodes = discover(&flash_copy, start_w, &local_dispatch);
                if nodes.is_empty() {
                    continue;
                }
                ctx.clear();
                ctx.func.signature = region_sig(ptr_ty);
                let leaders = build_ir(
                    &mut ctx.func,
                    &mut fctx,
                    target_cfg,
                    &flash_copy,
                    &nodes,
                    start_w,
                    ptr_ty,
                    ff_enabled,
                );
                names += 1;
                let name = format!("ps{names}");
                let Ok(id) = smod
                    .0
                    .declare_function(&name, Linkage::Local, &ctx.func.signature)
                else {
                    continue;
                };
                if smod.0.define_function(id, &mut ctx).is_err()
                    || smod.0.finalize_definitions().is_err()
                {
                    continue;
                }
                let ptr = smod.0.get_finalized_function(id) as usize;
                let mut inner = worker_cache
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for (entry_idx, &lw) in leaders.iter().enumerate() {
                    if local_dispatch[lw].func == 0 {
                        let slot = DispatchSlot {
                            func: ptr,
                            entry: entry_idx as u32,
                            _pad: 0,
                        };
                        local_dispatch[lw] = slot;
                        if inner.dispatch[lw].func == 0 {
                            inner.dispatch[lw] = slot;
                            inner.published.push((lw, slot));
                        }
                        inner.queued[lw] = true;
                    }
                }
                worker_cache
                    .ready_gen
                    .store(inner.published.len() as u32, Ordering::Release);
            }
            // Keep executable pages alive for `'static`.
            let _ = ManuallyDrop::new(smod.0);
        })
        .expect("spawn pic-jit worker");
    map.insert(key, Arc::clone(&cache));
    cache
}

/// Private fallback module used only if flash is modified at runtime (`invalidate_jit`).
struct PrivateModule {
    module: ManuallyDrop<JITModule>,
    names: u32,
}

impl Drop for PrivateModule {
    fn drop(&mut self) {
        let module = unsafe { ManuallyDrop::take(&mut self.module) };
        unsafe {
            module.free_memory();
        }
    }
}

/// Compiled PIC18 code cache owned by a [`Pic18`].
pub(crate) struct PicJit {
    shared: Option<Arc<SharedCache>>,
    shared_gen: u32,
    private: Option<PrivateModule>,
    enter: EnterFn,
    target_cfg: TargetFrontendConfig,
    isa: OwnedTargetIsa,
    ctx: Context,
    fctx: FunctionBuilderContext,
    dispatch: Box<[DispatchSlot]>,
    heat: Box<[u8]>,
}

impl PicJit {
    pub(crate) fn for_firmware(words: &[u16], ff_enabled: bool) -> Self {
        let shared = get_shared_cache(words, ff_enabled);
        let (dispatch, shared_gen) = {
            let inner = shared
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (inner.dispatch.clone(), inner.published.len() as u32)
        };
        Self {
            enter: shared.enter,
            target_cfg: shared.target_cfg,
            isa: shared.isa.clone(),
            shared: Some(shared),
            shared_gen,
            private: None,
            ctx: Context::new(),
            fctx: FunctionBuilderContext::new(),
            dispatch,
            heat: vec![0; FLASH_WORDS].into_boxed_slice(),
        }
    }

    pub(crate) fn clear(&mut self) {
        // Flash was modified at runtime: detach from the process-wide immutable cache.
        self.shared = None;
        let isa = make_isa("speed");
        let mut module = JITModule::new(JITBuilder::with_isa(isa.clone(), default_libcall_names()));
        self.isa = isa;
        self.target_cfg = module.target_config();
        self.enter = compile_enter_trampoline(&mut module, &mut self.ctx, &mut self.fctx);
        self.private = Some(PrivateModule {
            module: ManuallyDrop::new(module),
            names: 0,
        });
        self.dispatch.fill(DispatchSlot::default());
        self.heat.fill(0);
    }

    #[inline]
    fn sync_shared(&mut self) {
        let Some(shared) = &self.shared else {
            return;
        };
        let g = shared.ready_gen.load(Ordering::Acquire);
        if g != self.shared_gen {
            let inner = shared
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let from = self.shared_gen as usize;
            for &(lw, slot) in &inner.published[from..] {
                if self.dispatch[lw].func == 0 {
                    self.dispatch[lw] = slot;
                }
            }
            self.shared_gen = inner.published.len() as u32;
        }
    }

    fn compile_region(&mut self, words: &[u16], entry_pc: u32, ff_enabled: bool) -> bool {
        let start_w = (entry_pc >> 1) as usize;
        if start_w >= FLASH_WORDS {
            return false;
        }
        if let Some(shared) = &self.shared {
            let mut inner = shared
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if inner.dispatch[start_w].func != 0 {
                let from = self.shared_gen as usize;
                for &(lw, slot) in &inner.published[from..] {
                    if self.dispatch[lw].func == 0 {
                        self.dispatch[lw] = slot;
                    }
                }
                self.shared_gen = inner.published.len() as u32;
                return self.dispatch[start_w].func != 0;
            }
            if !inner.queued[start_w] {
                inner.queued[start_w] = true;
                let _ = shared.tx.send(start_w);
            }
            return false;
        }
        let Some(priv_mod) = &mut self.private else {
            return false;
        };
        let nodes = discover(words, start_w, &self.dispatch);
        if nodes.is_empty() {
            return false;
        }
        let cfg = self.target_cfg;
        let ptr_ty = cfg.pointer_type();
        self.ctx.clear();
        self.ctx.func.signature = region_sig(ptr_ty);
        let leaders = build_ir(
            &mut self.ctx.func,
            &mut self.fctx,
            cfg,
            words,
            &nodes,
            start_w,
            ptr_ty,
            ff_enabled,
        );
        priv_mod.names += 1;
        let name = format!("pp{}", priv_mod.names);
        let Ok(id) =
            priv_mod
                .module
                .declare_function(&name, Linkage::Local, &self.ctx.func.signature)
        else {
            return false;
        };
        if priv_mod.module.define_function(id, &mut self.ctx).is_err()
            || priv_mod.module.finalize_definitions().is_err()
        {
            return false;
        }
        let ptr = priv_mod.module.get_finalized_function(id) as usize;
        for (entry_idx, &lw) in leaders.iter().enumerate() {
            if self.dispatch[lw].func == 0 {
                self.dispatch[lw] = DispatchSlot {
                    func: ptr,
                    entry: entry_idx as u32,
                    _pad: 0,
                };
            }
        }
        self.dispatch[start_w].func != 0
    }
}

fn region_sig(ptr_ty: ir::Type) -> Signature {
    // 7 arguments fit in ARM64 / x86_64 registers across CallConv::Tail transitions:
    // (state, entry, packed_regs, now, stop, instrs, ram) -> u32
    let mut sig = Signature::new(CallConv::Tail);
    sig.params.push(AbiParam::new(ptr_ty)); // state
    sig.params.push(AbiParam::new(I32)); // entry
    sig.params.push(AbiParam::new(I32)); // w | (status << 8) | (bsr << 16) | (sp << 24)
    sig.params.push(AbiParam::new(I64)); // now
    sig.params.push(AbiParam::new(I64)); // stop
    sig.params.push(AbiParam::new(I64)); // instrs
    sig.params.push(AbiParam::new(ptr_ty)); // ram
    sig.returns.push(AbiParam::new(I32));
    sig
}

fn helper_sig(ptr_ty: ir::Type) -> Signature {
    let mut sig = Signature::new(CallConv::SystemV);
    #[cfg(target_os = "windows")]
    {
        sig.call_conv = CallConv::WindowsFastcall;
    }
    sig.params.push(AbiParam::new(ptr_ty));
    sig.returns.push(AbiParam::new(I8));
    sig
}

fn read_sfr_sig(ptr_ty: ir::Type) -> Signature {
    let mut sig = Signature::new(CallConv::SystemV);
    #[cfg(target_os = "windows")]
    {
        sig.call_conv = CallConv::WindowsFastcall;
    }
    sig.params.push(AbiParam::new(ptr_ty)); // pic
    sig.params.push(AbiParam::new(I32)); // ea (u16 in low bits)
    sig.params.push(AbiParam::new(I64)); // now
    sig.returns.push(AbiParam::new(I8));
    sig
}

fn write_sfr_sig(ptr_ty: ir::Type) -> Signature {
    let mut sig = Signature::new(CallConv::SystemV);
    #[cfg(target_os = "windows")]
    {
        sig.call_conv = CallConv::WindowsFastcall;
    }
    sig.params.push(AbiParam::new(ptr_ty)); // state
    sig.params.push(AbiParam::new(I32)); // ea (u16 in low bits)
    sig.params.push(AbiParam::new(I8)); // val
    sig.returns.push(AbiParam::new(I8));
    sig
}

fn compile_enter_trampoline(
    module: &mut JITModule,
    ctx: &mut Context,
    fctx: &mut FunctionBuilderContext,
) -> EnterFn {
    let cfg = module.target_config();
    let ptr_ty = cfg.pointer_type();
    ctx.clear();
    let mut sig = module.make_signature();
    sig.params.push(AbiParam::new(ptr_ty)); // func
    sig.params.push(AbiParam::new(ptr_ty)); // state
    sig.params.push(AbiParam::new(I32)); // entry
    sig.params.push(AbiParam::new(I32)); // regs
    sig.params.push(AbiParam::new(I64)); // now
    sig.params.push(AbiParam::new(I64)); // stop
    sig.params.push(AbiParam::new(I64)); // instrs
    sig.params.push(AbiParam::new(ptr_ty)); // ram
    sig.returns.push(AbiParam::new(I32));
    ctx.func.signature = sig;

    let rsig = region_sig(ptr_ty);
    let mut b = FunctionBuilder::new(&mut ctx.func, fctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    b.seal_block(entry);
    let p = b.block_params(entry).to_vec();
    let sig_ref = b.import_signature(rsig);
    let call = b.ins().call_indirect(sig_ref, p[0], &p[1..]);
    let ret = b.inst_results(call)[0];
    b.ins().return_(&[ret]);
    b.finalize(cfg);

    let id = module
        .declare_function("pic18_enter", Linkage::Local, &ctx.func.signature)
        .expect("declare enter");
    module.define_function(id, ctx).expect("define enter");
    module.finalize_definitions().expect("finalize enter");
    let ptr = module.get_finalized_function(id);
    // SAFETY: signature matches `EnterFn`.
    unsafe { std::mem::transmute::<*const u8, EnterFn>(ptr) }
}

/// Discovers reachable word addresses from `start_w` without overlapping existing regions.
fn discover(words: &[u16], start_w: usize, dispatch: &[DispatchSlot]) -> Vec<usize> {
    let mut out = Vec::with_capacity(64);
    let mut seen = std::collections::HashSet::with_capacity(64);
    let mut q = VecDeque::new();
    seen.insert(start_w);
    q.push_back(start_w);

    while let Some(w) = q.pop_front() {
        if out.len() >= MAX_NODES {
            break;
        }
        if w >= FLASH_WORDS {
            continue;
        }
        if w != start_w && dispatch[w].func != 0 {
            continue;
        }
        out.push(w);
        let op = words[w];
        let two = is_two_word(op);
        let next_w = w + if two { 2 } else { 1 };
        let mut push = |target: usize| {
            if target < FLASH_WORDS
                && dispatch[target].func == 0
                && seen.len() < MAX_NODES * 2
                && !seen.contains(&target)
            {
                seen.insert(target);
                q.push_back(target);
            }
        };
        match op >> 8 {
            // RETURN / RETFIE / RETLW / RESET / SLEEP stop fall-through
            0x00 if matches!(op, 0x0003 | 0x0010..=0x0013 | 0x00FF) => {}
            0x0C => {}
            // BRA
            0xD0..=0xD7 => {
                let off = i32::from(((op << 5) as i16) >> 5);
                let target = ((w as i32) + 1 + off) as usize;
                push(target);
            }
            // RCALL
            0xD8..=0xDF => {
                let off = i32::from(((op << 5) as i16) >> 5);
                let target = ((w as i32) + 1 + off) as usize;
                push(next_w);
                push(target);
            }
            // Conditional branches
            0xE0..=0xE7 => {
                let off = i32::from((op as u8) as i8);
                let target = ((w as i32) + 1 + off) as usize;
                push(next_w);
                push(target);
            }
            // CALL
            0xEC | 0xED => {
                let w2 = if w + 1 < FLASH_WORDS { words[w + 1] } else { 0 };
                let target =
                    ((usize::from(w2 & 0xFFF) << 8) | usize::from(op & 0xFF)) & (FLASH_WORDS - 1);
                push(next_w);
                push(target);
            }
            // GOTO
            0xEF => {
                let w2 = if w + 1 < FLASH_WORDS { words[w + 1] } else { 0 };
                let target =
                    ((usize::from(w2 & 0xFFF) << 8) | usize::from(op & 0xFF)) & (FLASH_WORDS - 1);
                push(target);
            }
            // Skip instructions
            0x2C..=0x2F | 0x3C..=0x3F | 0x48..=0x4F | 0x60..=0x67 | 0xA0..=0xBF => {
                push(next_w);
                if next_w < FLASH_WORDS {
                    let skip_w = next_w + if is_two_word(words[next_w]) { 2 } else { 1 };
                    push(skip_w);
                }
            }
            _ => push(next_w),
        }
    }
    out.sort_unstable();
    out
}

/// Indirect addressing mode for `FSR0..2`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum IndMode {
    Indf,
    PostInc,
    PostDec,
    PreInc,
    PlusW,
}

/// Classification of a file-register operand at compile time.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FileLoc {
    /// Direct GPR at fixed RAM offset `< 0x600`, or `PRODL`/`PRODH`.
    DirectRam(u16),
    /// Plain-RAM SFR safe for direct reads; writes call `h_write_sfr`.
    ReadOnlyRam(u16),
    /// General peripheral SFR (`SSPBUF`, `PORTx`, `LATx`, `TMRx`, etc.): calls `h_read_sfr`/`h_write_sfr`.
    DirectSfr(u16),
    /// Access-bank `WREG`, `STATUS`, or `BSR` (live in SSA vars).
    RegW,
    RegStatus,
    RegBsr,
    /// `FSRnL` / `FSRnH` (`n = 0..3`).
    FsrLo(u8),
    FsrHi(u8),
    /// Indirect access through `FSRn` (`fast path when ea < 0x600`).
    Indirect(u8, IndMode),
    /// Banked GPR (`a == 1`): fast path when `bsr < 6`, else fallback.
    Banked(u8),
    /// Any other SFR: must use interpreter fallback.
    Fallback,
}

const fn classify_abs(ea: u16) -> FileLoc {
    if ea < 0x600 {
        return FileLoc::DirectRam(ea);
    }
    match ea {
        WREG => FileLoc::RegW,
        STATUS => FileLoc::RegStatus,
        BSR => FileLoc::RegBsr,
        PRODL | PRODH => FileLoc::DirectRam(ea),
        FSR0L => FileLoc::FsrLo(0),
        FSR0H => FileLoc::FsrHi(0),
        FSR1L => FileLoc::FsrLo(1),
        FSR1H => FileLoc::FsrHi(1),
        FSR2L => FileLoc::FsrLo(2),
        FSR2H => FileLoc::FsrHi(2),
        INDF0 => FileLoc::Indirect(0, IndMode::Indf),
        POSTINC0 => FileLoc::Indirect(0, IndMode::PostInc),
        POSTDEC0 => FileLoc::Indirect(0, IndMode::PostDec),
        PREINC0 => FileLoc::Indirect(0, IndMode::PreInc),
        PLUSW0 => FileLoc::Indirect(0, IndMode::PlusW),
        INDF1 => FileLoc::Indirect(1, IndMode::Indf),
        POSTINC1 => FileLoc::Indirect(1, IndMode::PostInc),
        POSTDEC1 => FileLoc::Indirect(1, IndMode::PostDec),
        PREINC1 => FileLoc::Indirect(1, IndMode::PreInc),
        PLUSW1 => FileLoc::Indirect(1, IndMode::PlusW),
        INDF2 => FileLoc::Indirect(2, IndMode::Indf),
        POSTINC2 => FileLoc::Indirect(2, IndMode::PostInc),
        POSTDEC2 => FileLoc::Indirect(2, IndMode::PostDec),
        PREINC2 => FileLoc::Indirect(2, IndMode::PreInc),
        PLUSW2 => FileLoc::Indirect(2, IndMode::PlusW),
        LATA..=LATE
        | INTCON
        | INTCON2
        | INTCON3
        | PIR1
        | PIR2
        | PIE1
        | PIE2
        | IPR1
        | IPR2
        | SSPSTAT
        | SSPCON1
        | RCON
        | T0CON
        | T1CON
        | T2CON
        | T3CON
        | PR2 => FileLoc::ReadOnlyRam(ea),
        PCL | TOSL | TOSH | TOSU | STKPTR | EECON1 | EECON2 => FileLoc::Fallback,
        // Includes TXSTA and RCSTA: they live in the USART (with live TRMT, FERR, OERR
        // and RX9D bits), not in RAM, so they are read through `h_read_sfr`.
        0xF80..=0xFFF => FileLoc::DirectSfr(ea),
        _ => FileLoc::Fallback,
    }
}

const fn classify_file(op: u16) -> FileLoc {
    let f = op as u8;
    if op & 0x100 == 0 {
        if f < 0x80 {
            FileLoc::DirectRam(f as u16)
        } else {
            classify_abs(0xF00 | (f as u16))
        }
    } else {
        FileLoc::Banked(f)
    }
}

const fn op_writes_file(op: u16) -> bool {
    match op >> 8 {
        0x04..=0x07 | 0x10..=0x5F => op & 0x200 != 0,
        0x68..=0x9F => true,
        _ => false,
    }
}

const fn op_is_write_skip(op: u16) -> bool {
    matches!(op >> 8, 0x2C..=0x2F | 0x3C..=0x3F | 0x48..=0x4F)
}

const fn is_helper_sfr(loc: FileLoc) -> bool {
    matches!(loc, FileLoc::ReadOnlyRam(_) | FileLoc::DirectSfr(_))
}

const fn movff_loc_ok(loc: FileLoc) -> bool {
    !matches!(loc, FileLoc::Banked(_) | FileLoc::Fallback)
}

/// Whether `op` is compiled natively (not an unconditional fallback instruction).
fn is_native_op(words: &[u16], w: usize) -> bool {
    let op = words[w];
    if is_invalid(op) {
        return false;
    }
    match op >> 8 {
        0x00 => matches!(op, 0x0000 | 0x0012),
        0x01 => op & 0xF0 == 0,
        0x02..=0x07 | 0x10..=0x6F | 0x70..=0xBF => match classify_file(op) {
            FileLoc::Fallback => false,
            loc if is_helper_sfr(loc) && op_writes_file(op) && op_is_write_skip(op) => false,
            _ => true,
        },
        0x08..=0x0F | 0xD0..=0xE7 | 0xEC | 0xEF | 0xF0..=0xFF => true,
        0xC0..=0xCF => {
            let src = classify_abs(op & 0xFFF);
            let dst = classify_abs(if w + 1 < FLASH_WORDS {
                words[w + 1] & 0xFFF
            } else {
                0xFFF
            });
            if !movff_loc_ok(src) || !movff_loc_ok(dst) {
                return false;
            }
            // Avoid two indirect/FSR interactions in one MOVFF (rare; let interpreter handle).
            let src_uses_fsr = matches!(
                src,
                FileLoc::Indirect(_, _) | FileLoc::FsrLo(_) | FileLoc::FsrHi(_)
            );
            let dst_uses_fsr = matches!(
                dst,
                FileLoc::Indirect(_, _) | FileLoc::FsrLo(_) | FileLoc::FsrHi(_)
            );
            !(src_uses_fsr && dst_uses_fsr)
        }
        0xEE => op & 0xC0 == 0 && op & 0x30 != 0x30,
        _ => false,
    }
}

/// Whether a native op may invoke `h_write_sfr` (which can update `stop`/`irq_pending`,
/// ending a coalesced basic block).
fn op_calls_write_sfr(words: &[u16], w: usize) -> bool {
    let op = words[w];
    match op >> 8 {
        0x04..=0x07 | 0x10..=0x5F | 0x68..=0x9F => {
            op_writes_file(op) && is_helper_sfr(classify_file(op))
        }
        0xC0..=0xCF => {
            let dst = classify_abs(if w + 1 < FLASH_WORDS {
                words[w + 1] & 0xFFF
            } else {
                0xFFF
            });
            is_helper_sfr(dst)
        }
        _ => false,
    }
}

/// Static cycle count (in TCY, 1 TCY = 4 Fosc) for a straight-line non-branching native op.
fn straight_tcy(words: &[u16], w: usize) -> Option<u64> {
    if op_calls_write_sfr(words, w) {
        return None;
    }
    let op = words[w];
    match op >> 8 {
        0x00 if op == 0x0000 => Some(1),
        0x01 if op & 0xF0 == 0 => Some(1),
        0x02..=0x0B
        | 0x0D..=0x2B
        | 0x30..=0x3B
        | 0x40..=0x47
        | 0x50..=0x5F
        | 0x68..=0x9F
        | 0xF0..=0xFF => Some(1),
        0xC0..=0xCF | 0xEE => Some(2),
        _ => None,
    }
}

fn mem_state() -> MemFlagsData {
    MemFlagsData::trusted().with_alias_region(Some(AliasRegion::from_u32(0)))
}

fn mem_ram() -> MemFlagsData {
    MemFlagsData::trusted().with_alias_region(Some(AliasRegion::from_u32(1)))
}

fn mem_stack() -> MemFlagsData {
    MemFlagsData::trusted().with_alias_region(Some(AliasRegion::from_u32(2)))
}

fn mem_disp() -> MemFlagsData {
    MemFlagsData::trusted()
        .with_readonly(true)
        .with_can_move(true)
        .with_alias_region(Some(AliasRegion::from_u32(3)))
}

/// Immutable pointer fields inside [`JitState`] (never modified while inside `enter`).
fn mem_state_const() -> MemFlagsData {
    MemFlagsData::trusted()
        .with_readonly(true)
        .with_can_move(true)
        .with_alias_region(Some(AliasRegion::from_u32(4)))
}

/// Per-SFR write counter array (`Pic18::stats.sfr_writes`), disjoint from RAM/stack/FSR.
fn mem_sfr_stats() -> MemFlagsData {
    MemFlagsData::trusted().with_alias_region(Some(AliasRegion::from_u32(5)))
}

struct Emitter<'a> {
    b: FunctionBuilder<'a>,
    ptr_ty: ir::Type,
    sig_tail: ir::SigRef,
    sig_helper: ir::SigRef,
    sig_read_sfr: ir::SigRef,
    sig_write_sfr: ir::SigRef,
    v_state: Value,
    v_ram: Value,
    v_w: Variable,
    v_status: Variable,
    v_bsr: Variable,
    v_sp: Variable,
    v_now: Variable,
    v_stop: Variable,
    v_instrs: Variable,
    pending_sfr_stop: Option<Value>,
}

impl Emitter<'_> {
    fn pack_regs(&mut self) -> Value {
        let w = self.b.use_var(self.v_w);
        let s = self.b.use_var(self.v_status);
        let bsr = self.b.use_var(self.v_bsr);
        let sp = self.b.use_var(self.v_sp);
        let s8 = self.b.ins().ishl_imm_u(s, 8);
        let b16 = self.b.ins().ishl_imm_u(bsr, 16);
        let sp24 = self.b.ins().ishl_imm_u(sp, 24);
        let p0 = self.b.ins().bor(w, s8);
        let p1 = self.b.ins().bor(b16, sp24);
        self.b.ins().bor(p0, p1)
    }

    fn flush_to_state(&mut self, pc: Value) {
        let ms = mem_state();
        let st = self.v_state;
        self.b
            .ins()
            .store(ms, pc, st, offset_of!(JitState, pc) as i32);
        let w = self.b.use_var(self.v_w);
        self.b
            .ins()
            .istore8(ms, w, st, offset_of!(JitState, w) as i32);
        let s = self.b.use_var(self.v_status);
        self.b
            .ins()
            .istore8(ms, s, st, offset_of!(JitState, status) as i32);
        let bsr = self.b.use_var(self.v_bsr);
        self.b
            .ins()
            .istore8(ms, bsr, st, offset_of!(JitState, bsr) as i32);
        let sp = self.b.use_var(self.v_sp);
        self.b
            .ins()
            .istore8(ms, sp, st, offset_of!(JitState, sp) as i32);
        let now = self.b.use_var(self.v_now);
        self.b
            .ins()
            .store(ms, now, st, offset_of!(JitState, now) as i32);
        let instrs = self.b.use_var(self.v_instrs);
        self.b
            .ins()
            .store(ms, instrs, st, offset_of!(JitState, instructions) as i32);
    }

    fn reload_from_state(&mut self) {
        let ms = mem_state();
        let st = self.v_state;
        let w = self
            .b
            .ins()
            .uload8(I32, ms, st, offset_of!(JitState, w) as i32);
        let s = self
            .b
            .ins()
            .uload8(I32, ms, st, offset_of!(JitState, status) as i32);
        let bsr = self
            .b
            .ins()
            .uload8(I32, ms, st, offset_of!(JitState, bsr) as i32);
        let sp = self
            .b
            .ins()
            .uload8(I32, ms, st, offset_of!(JitState, sp) as i32);
        let now = self
            .b
            .ins()
            .load(I64, ms, st, offset_of!(JitState, now) as i32);
        let stop = self
            .b
            .ins()
            .load(I64, ms, st, offset_of!(JitState, stop) as i32);
        let instrs = self
            .b
            .ins()
            .load(I64, ms, st, offset_of!(JitState, instructions) as i32);
        self.b.def_var(self.v_w, w);
        self.b.def_var(self.v_status, s);
        self.b.def_var(self.v_bsr, bsr);
        self.b.def_var(self.v_sp, sp);
        self.b.def_var(self.v_now, now);
        self.b.def_var(self.v_stop, stop);
        self.b.def_var(self.v_instrs, instrs);
    }

    fn emit_exit_const(&mut self, pc: u32) {
        let v_pc = self.b.ins().iconst(I32, i64::from(pc));
        self.flush_to_state(v_pc);
        let z = self.b.ins().iconst(I32, 0);
        self.b.ins().return_(&[z]);
    }

    fn emit_exit_val(&mut self, pc: Value) {
        self.flush_to_state(pc);
        let z = self.b.ins().iconst(I32, 0);
        self.b.ins().return_(&[z]);
    }

    /// Chains to a static target `target_w` outside this region if compiled and `now < stop`.
    fn emit_chain_const(&mut self, target_w: usize) {
        let target_pc = (target_w as u32) << 1;
        if target_w >= FLASH_WORDS {
            self.emit_exit_const(target_pc & PC_MASK);
            return;
        }
        let now = self.b.use_var(self.v_now);
        let stop = self.b.use_var(self.v_stop);
        let ok_time = self.b.ins().icmp(IntCC::UnsignedLessThan, now, stop);
        let b_lookup = self.b.create_block();
        let b_exit = self.b.create_block();
        self.b.set_cold_block(b_exit);
        self.b.ins().brif(ok_time, b_lookup, &[], b_exit, &[]);

        self.b.switch_to_block(b_lookup);
        let disp = self.b.ins().load(
            self.ptr_ty,
            mem_state_const(),
            self.v_state,
            offset_of!(JitState, dispatch) as i32,
        );
        let off = (target_w * std::mem::size_of::<DispatchSlot>()) as i32;
        let func = self.b.ins().load(self.ptr_ty, mem_disp(), disp, off);
        let is_ok = self.b.ins().icmp_imm_u(IntCC::NotEqual, func, 0);
        let b_call = self.b.create_block();
        self.b.ins().brif(is_ok, b_call, &[], b_exit, &[]);

        self.b.switch_to_block(b_call);
        let entry = self.b.ins().load(
            I32,
            mem_disp(),
            disp,
            off + offset_of!(DispatchSlot, entry) as i32,
        );
        let regs = self.pack_regs();
        let now = self.b.use_var(self.v_now);
        let stop = self.b.use_var(self.v_stop);
        let instrs = self.b.use_var(self.v_instrs);
        self.b.ins().return_call_indirect(
            self.sig_tail,
            func,
            &[self.v_state, entry, regs, now, stop, instrs, self.v_ram],
        );

        self.b.switch_to_block(b_exit);
        self.emit_exit_const(target_pc);
    }

    /// Chains to a dynamic PC value (e.g. `RETURN`/`RETLW`) if compiled and `now < stop`.
    fn emit_chain_dynamic(&mut self, pc: Value) {
        let now = self.b.use_var(self.v_now);
        let stop = self.b.use_var(self.v_stop);
        let ok_time = self.b.ins().icmp(IntCC::UnsignedLessThan, now, stop);
        let ok_range = self
            .b
            .ins()
            .icmp_imm_u(IntCC::UnsignedLessThan, pc, FLASH_SIZE as i64);
        let ok = self.b.ins().band(ok_time, ok_range);
        let b_lookup = self.b.create_block();
        let b_exit = self.b.create_block();
        self.b.set_cold_block(b_exit);
        self.b.ins().brif(ok, b_lookup, &[], b_exit, &[]);

        self.b.switch_to_block(b_lookup);
        let disp = self.b.ins().load(
            self.ptr_ty,
            mem_state_const(),
            self.v_state,
            offset_of!(JitState, dispatch) as i32,
        );
        // word index = pc >> 1; slot size = 16 bytes -> byte offset = (pc >> 1) << 4 = (pc & !1) << 3
        let w_idx = self.b.ins().ushr_imm_u(pc, 1);
        let w_ext = if self.ptr_ty == I64 {
            self.b.ins().uextend(I64, w_idx)
        } else {
            w_idx
        };
        let byte_off = self.b.ins().ishl_imm_u(w_ext, 4);
        let slot_ptr = self.b.ins().iadd(disp, byte_off);
        let func = self.b.ins().load(self.ptr_ty, mem_disp(), slot_ptr, 0);
        let is_ok = self.b.ins().icmp_imm_u(IntCC::NotEqual, func, 0);
        let b_call = self.b.create_block();
        self.b.ins().brif(is_ok, b_call, &[], b_exit, &[]);

        self.b.switch_to_block(b_call);
        let entry = self.b.ins().load(
            I32,
            mem_disp(),
            slot_ptr,
            offset_of!(DispatchSlot, entry) as i32,
        );
        let regs = self.pack_regs();
        let now = self.b.use_var(self.v_now);
        let stop = self.b.use_var(self.v_stop);
        let instrs = self.b.use_var(self.v_instrs);
        self.b.ins().return_call_indirect(
            self.sig_tail,
            func,
            &[self.v_state, entry, regs, now, stop, instrs, self.v_ram],
        );

        self.b.switch_to_block(b_exit);
        self.emit_exit_val(pc);
    }

    fn emit_jump_or_chain(&mut self, target_w: usize, node_blocks: &HashMap<usize, Block>) {
        if let Some(flag) = self.pending_sfr_stop.take() {
            let need_exit = self.b.ins().icmp_imm_u(IntCC::NotEqual, flag, 0);
            let b_exit = self.b.create_block();
            let b_cont = self.b.create_block();
            self.b.set_cold_block(b_exit);
            self.b.ins().brif(need_exit, b_exit, &[], b_cont, &[]);
            self.b.switch_to_block(b_exit);
            self.emit_exit_const((target_w as u32) << 1);
            self.b.switch_to_block(b_cont);
        }
        if let Some(&blk) = node_blocks.get(&target_w) {
            self.b.ins().jump(blk, &[]);
        } else {
            self.emit_chain_const(target_w);
        }
    }

    /// Calls `fallback(state)` for the instruction at `pc`, then continues to `next_w` if
    /// execution stayed sequential and did not request exit.
    fn emit_fallback_call(&mut self, pc: u32, next_w: usize, node_blocks: &HashMap<usize, Block>) {
        let v_pc = self.b.ins().iconst(I32, i64::from(pc));
        self.flush_to_state(v_pc);
        let fptr = self.b.ins().load(
            self.ptr_ty,
            mem_state_const(),
            self.v_state,
            offset_of!(JitState, fallback) as i32,
        );
        let call = self
            .b
            .ins()
            .call_indirect(self.sig_helper, fptr, &[self.v_state]);
        let stop_flag = self.b.inst_results(call)[0];
        let b_ret = self.b.create_block();
        let b_cont = self.b.create_block();
        let need_exit = self.b.ins().icmp_imm_u(IntCC::NotEqual, stop_flag, 0);
        self.b.ins().brif(need_exit, b_ret, &[], b_cont, &[]);

        self.b.switch_to_block(b_ret);
        let z = self.b.ins().iconst(I32, 0);
        self.b.ins().return_(&[z]);

        self.b.switch_to_block(b_cont);
        self.reload_from_state();
        let new_pc = self.b.ins().load(
            I32,
            mem_state(),
            self.v_state,
            offset_of!(JitState, pc) as i32,
        );
        let exp_pc = (next_w as u32) << 1;
        let same = self
            .b
            .ins()
            .icmp_imm_u(IntCC::Equal, new_pc, i64::from(exp_pc));
        let b_seq = self.b.create_block();
        let b_dyn = self.b.create_block();
        self.b.ins().brif(same, b_seq, &[], b_dyn, &[]);

        self.b.switch_to_block(b_seq);
        self.emit_jump_or_chain(next_w, node_blocks);

        self.b.switch_to_block(b_dyn);
        self.emit_chain_dynamic(new_pc);
    }

    fn set_status_bits(&mut self, mask: u8, bits: Value) {
        let cur = self.b.use_var(self.v_status);
        let kept = self.b.ins().band_imm_u(cur, i64::from(!mask & 0x1F));
        let masked = self.b.ins().band_imm_u(bits, i64::from(mask));
        let next = self.b.ins().bor(kept, masked);
        self.b.def_var(self.v_status, next);
    }

    fn emit_zn(&mut self, r: Value) {
        let is_z = self.b.ins().icmp_imm_u(IntCC::Equal, r, 0);
        let z_bit = self.b.ins().uextend(I32, is_z);
        let z = self.b.ins().ishl_imm_u(z_bit, 2);
        let n_shift = self.b.ins().ushr_imm_u(r, 3);
        let n = self.b.ins().band_imm_u(n_shift, i64::from(STATUS_N));
        let zn = self.b.ins().bor(z, n);
        self.set_status_bits(ZN_FLAGS, zn);
    }

    /// `a + b + cin` (u32 with low 8 bits valid), updating ALL 5 STATUS flags.
    fn emit_add(&mut self, lhs: Value, rhs: Value, cin: Option<Value>) -> Value {
        let sum0 = self.b.ins().iadd(lhs, rhs);
        let sum = match cin {
            Some(c) => self.b.ins().iadd(sum0, c),
            None => sum0,
        };
        let res = self.b.ins().band_imm_u(sum, 0xFF);
        // C: bit 8 of sum
        let c = self.b.ins().ushr_imm_u(sum, 8);
        // DC: bit 4 of (lhs & 0xF) + (rhs & 0xF) + cin, shifted to bit 1
        let l4 = self.b.ins().band_imm_u(lhs, 0xF);
        let r4 = self.b.ins().band_imm_u(rhs, 0xF);
        let d0 = self.b.ins().iadd(l4, r4);
        let dsum = match cin {
            Some(ci) => self.b.ins().iadd(d0, ci),
            None => d0,
        };
        let dc_shift = self.b.ins().ushr_imm_u(dsum, 3);
        let dc = self.b.ins().band_imm_u(dc_shift, 0x02);
        // Z: (res == 0) << 2
        let is_z = self.b.ins().icmp_imm_u(IntCC::Equal, res, 0);
        let z_ext = self.b.ins().uextend(I32, is_z);
        let z = self.b.ins().ishl_imm_u(z_ext, 2);
        // OV: ((!(lhs ^ rhs) & (lhs ^ res)) & 0x80) >> 4 -> bit 3
        let lr = self.b.ins().bxor(lhs, rhs);
        let not_lr = self.b.ins().bnot(lr);
        let lx = self.b.ins().bxor(lhs, res);
        let ov_raw = self.b.ins().band(not_lr, lx);
        let ov_shift = self.b.ins().ushr_imm_u(ov_raw, 4);
        let ov = self.b.ins().band_imm_u(ov_shift, 0x08);
        // N: (res >> 3) & 0x10
        let n_shift = self.b.ins().ushr_imm_u(res, 3);
        let n = self.b.ins().band_imm_u(n_shift, 0x10);
        let f0 = self.b.ins().bor(c, dc);
        let f1 = self.b.ins().bor(z, ov);
        let f2 = self.b.ins().bor(f0, f1);
        let flags = self.b.ins().bor(f2, n);
        self.b.def_var(self.v_status, flags);
        res
    }

    fn emit_sub(&mut self, a: Value, b: Value, borrow_c: Option<Value>) -> Value {
        let not_b = self.b.ins().bxor_imm_u(b, 0xFF);
        let cin = match borrow_c {
            // `borrow_c` is the C flag ("no borrow"), passed directly as carry-in!
            Some(c) => c,
            None => self.b.ins().iconst(I32, 1),
        };
        self.emit_add(a, not_b, Some(cin))
    }

    fn emit_carry(&mut self) -> Value {
        let s = self.b.use_var(self.v_status);
        self.b.ins().band_imm_u(s, i64::from(STATUS_C))
    }

    /// Computes a banked RAM pointer (`ram + ((bsr << 8) | f)`), branching to `b_fb` if `bsr >= 6`.
    fn emit_banked_ptr(&mut self, f: u8, b_fb: Block) -> Value {
        let bsr = self.b.use_var(self.v_bsr);
        let ok = self.b.ins().icmp_imm_u(IntCC::UnsignedLessThan, bsr, 6);
        let b_ok = self.b.create_block();
        self.b.ins().brif(ok, b_ok, &[], b_fb, &[]);
        self.b.switch_to_block(b_ok);
        let hi = self.b.ins().ishl_imm_u(bsr, 8);
        let ea = self.b.ins().bor_imm_u(hi, i64::from(f));
        let off = if self.ptr_ty == I64 {
            self.b.ins().uextend(I64, ea)
        } else {
            ea
        };
        self.b.ins().iadd(self.v_ram, off)
    }

    /// Computes an indirect RAM pointer through `FSRn`, branching to `b_fb` if `ea >= 0x600`
    /// (before mutating `fsr[n]`). On the fast path (`ea < 0x600`), commits any pre/post
    /// increment/decrement to `fsr[n]` and returns `ram + ea`.
    fn emit_indirect_ptr(&mut self, n: u8, mode: IndMode, b_fb: Block) -> Value {
        let fsr_ptr = self.b.ins().load(
            self.ptr_ty,
            mem_state_const(),
            self.v_state,
            offset_of!(JitState, fsr) as i32,
        );
        let off_n = i32::from(n) * 2;
        let cur = self.b.ins().uload16(I32, mem_stack(), fsr_ptr, off_n);
        let ea = match mode {
            IndMode::Indf | IndMode::PostInc | IndMode::PostDec => cur,
            IndMode::PreInc => {
                let p1 = self.b.ins().iadd_imm_s(cur, 1);
                self.b.ins().band_imm_u(p1, 0xFFF)
            }
            IndMode::PlusW => {
                let vw = self.b.use_var(self.v_w);
                let w8 = self.b.ins().ireduce(I8, vw);
                let sw = self.b.ins().sextend(I32, w8);
                let sum = self.b.ins().iadd(cur, sw);
                self.b.ins().band_imm_u(sum, 0xFFF)
            }
        };
        let ok = self.b.ins().icmp_imm_u(IntCC::UnsignedLessThan, ea, 0x600);
        let b_ok = self.b.create_block();
        self.b.ins().brif(ok, b_ok, &[], b_fb, &[]);
        self.b.switch_to_block(b_ok);
        match mode {
            IndMode::Indf | IndMode::PlusW => {}
            IndMode::PreInc => {
                self.b.ins().istore16(mem_stack(), ea, fsr_ptr, off_n);
            }
            IndMode::PostInc => {
                let n1 = self.b.ins().iadd_imm_s(ea, 1);
                let next = self.b.ins().band_imm_u(n1, 0xFFF);
                self.b.ins().istore16(mem_stack(), next, fsr_ptr, off_n);
            }
            IndMode::PostDec => {
                let n1 = self.b.ins().iadd_imm_s(ea, -1);
                let next = self.b.ins().band_imm_u(n1, 0xFFF);
                self.b.ins().istore16(mem_stack(), next, fsr_ptr, off_n);
            }
        }
        let off = if self.ptr_ty == I64 {
            self.b.ins().uextend(I64, ea)
        } else {
            ea
        };
        self.b.ins().iadd(self.v_ram, off)
    }

    fn emit_dyn_ptr(
        &mut self,
        loc: FileLoc,
        pc: u32,
        next_w: usize,
        node_blocks: &HashMap<usize, Block>,
    ) -> Option<Value> {
        match loc {
            FileLoc::Banked(f) => {
                let b_fb = self.b.create_block();
                self.b.set_cold_block(b_fb);
                let ptr = self.emit_banked_ptr(f, b_fb);
                let cur_blk = self.b.current_block().expect("cur");
                self.b.switch_to_block(b_fb);
                self.emit_fallback_call(pc, next_w, node_blocks);
                self.b.switch_to_block(cur_blk);
                Some(ptr)
            }
            FileLoc::Indirect(n, mode) => {
                let b_fb = self.b.create_block();
                self.b.set_cold_block(b_fb);
                let ptr = self.emit_indirect_ptr(n, mode, b_fb);
                let cur_blk = self.b.current_block().expect("cur");
                self.b.switch_to_block(b_fb);
                self.emit_fallback_call(pc, next_w, node_blocks);
                self.b.switch_to_block(cur_blk);
                Some(ptr)
            }
            _ => None,
        }
    }

    fn load_file(&mut self, loc: FileLoc, dyn_ptr: Option<Value>) -> Value {
        match loc {
            FileLoc::DirectRam(ea) | FileLoc::ReadOnlyRam(ea) => {
                self.b
                    .ins()
                    .uload8(I32, mem_ram(), self.v_ram, i32::from(ea))
            }
            FileLoc::DirectSfr(ea) => {
                let pic = self.b.ins().load(
                    self.ptr_ty,
                    mem_state_const(),
                    self.v_state,
                    offset_of!(JitState, pic) as i32,
                );
                let fptr = self.b.ins().load(
                    self.ptr_ty,
                    mem_state_const(),
                    self.v_state,
                    offset_of!(JitState, read_sfr) as i32,
                );
                let v_ea = self.b.ins().iconst(I32, i64::from(ea));
                let now = self.b.use_var(self.v_now);
                let call = self
                    .b
                    .ins()
                    .call_indirect(self.sig_read_sfr, fptr, &[pic, v_ea, now]);
                let b8 = self.b.inst_results(call)[0];
                self.b.ins().uextend(I32, b8)
            }
            FileLoc::RegW => self.b.use_var(self.v_w),
            FileLoc::RegStatus => self.b.use_var(self.v_status),
            FileLoc::RegBsr => self.b.use_var(self.v_bsr),
            FileLoc::FsrLo(n) => {
                let fsr_ptr = self.b.ins().load(
                    self.ptr_ty,
                    mem_state_const(),
                    self.v_state,
                    offset_of!(JitState, fsr) as i32,
                );
                let cur = self
                    .b
                    .ins()
                    .uload16(I32, mem_stack(), fsr_ptr, i32::from(n) * 2);
                self.b.ins().band_imm_u(cur, 0xFF)
            }
            FileLoc::FsrHi(n) => {
                let fsr_ptr = self.b.ins().load(
                    self.ptr_ty,
                    mem_state_const(),
                    self.v_state,
                    offset_of!(JitState, fsr) as i32,
                );
                let cur = self
                    .b
                    .ins()
                    .uload16(I32, mem_stack(), fsr_ptr, i32::from(n) * 2);
                self.b.ins().ushr_imm_u(cur, 8)
            }
            FileLoc::Banked(_) | FileLoc::Indirect(_, _) => {
                let p = dyn_ptr.expect("dyn ptr");
                self.b.ins().uload8(I32, mem_ram(), p, 0)
            }
            FileLoc::Fallback => unreachable!(),
        }
    }

    fn bump_sfr_write(&mut self, ea: u16) {
        let ptr = self.b.ins().load(
            self.ptr_ty,
            mem_state_const(),
            self.v_state,
            offset_of!(JitState, sfr_writes) as i32,
        );
        let off = i32::from(ea - 0xF80) * 8;
        let cur = self.b.ins().load(I64, mem_sfr_stats(), ptr, off);
        let next = self.b.ins().iadd_imm_s(cur, 1);
        self.b.ins().store(mem_sfr_stats(), next, ptr, off);
    }

    #[allow(clippy::too_many_lines)]
    fn store_file(&mut self, loc: FileLoc, dyn_ptr: Option<Value>, v: Value, flags: u8) {
        match loc {
            FileLoc::DirectRam(ea) => {
                self.b
                    .ins()
                    .istore8(mem_ram(), v, self.v_ram, i32::from(ea));
                if ea >= 0xF80 {
                    self.bump_sfr_write(ea);
                }
            }
            FileLoc::RegW => {
                self.b.def_var(self.v_w, v);
                self.bump_sfr_write(WREG);
            }
            FileLoc::RegStatus => {
                if flags == 0 {
                    let masked = self.b.ins().band_imm_u(v, 0x1F);
                    self.b.def_var(self.v_status, masked);
                    self.bump_sfr_write(STATUS);
                }
            }
            FileLoc::RegBsr => {
                let masked = self.b.ins().band_imm_u(v, 0x0F);
                self.b.def_var(self.v_bsr, masked);
                self.bump_sfr_write(BSR);
            }
            FileLoc::FsrLo(n) => {
                let fsr_ptr = self.b.ins().load(
                    self.ptr_ty,
                    mem_state_const(),
                    self.v_state,
                    offset_of!(JitState, fsr) as i32,
                );
                let off_n = i32::from(n) * 2;
                let cur = self.b.ins().uload16(I32, mem_stack(), fsr_ptr, off_n);
                let hi = self.b.ins().band_imm_u(cur, 0xF00);
                let lo = self.b.ins().band_imm_u(v, 0xFF);
                let next = self.b.ins().bor(hi, lo);
                self.b.ins().istore16(mem_stack(), next, fsr_ptr, off_n);
                let ea = match n {
                    0 => FSR0L,
                    1 => FSR1L,
                    _ => FSR2L,
                };
                self.bump_sfr_write(ea);
            }
            FileLoc::FsrHi(n) => {
                let fsr_ptr = self.b.ins().load(
                    self.ptr_ty,
                    mem_state_const(),
                    self.v_state,
                    offset_of!(JitState, fsr) as i32,
                );
                let off_n = i32::from(n) * 2;
                let cur = self.b.ins().uload16(I32, mem_stack(), fsr_ptr, off_n);
                let lo = self.b.ins().band_imm_u(cur, 0xFF);
                let hi0 = self.b.ins().band_imm_u(v, 0x0F);
                let hi = self.b.ins().ishl_imm_u(hi0, 8);
                let next = self.b.ins().bor(lo, hi);
                self.b.ins().istore16(mem_stack(), next, fsr_ptr, off_n);
                let ea = match n {
                    0 => FSR0H,
                    1 => FSR1H,
                    _ => FSR2H,
                };
                self.bump_sfr_write(ea);
            }
            FileLoc::Banked(_) | FileLoc::Indirect(_, _) => {
                let p = dyn_ptr.expect("dyn ptr");
                self.b.ins().istore8(mem_ram(), v, p, 0);
            }
            FileLoc::ReadOnlyRam(ea) | FileLoc::DirectSfr(ea) => {
                let now = self.b.use_var(self.v_now);
                self.b.ins().store(
                    mem_state(),
                    now,
                    self.v_state,
                    offset_of!(JitState, now) as i32,
                );
                let fptr = self.b.ins().load(
                    self.ptr_ty,
                    mem_state_const(),
                    self.v_state,
                    offset_of!(JitState, write_sfr) as i32,
                );
                let v_ea = self.b.ins().iconst(I32, i64::from(ea));
                let v8 = self.b.ins().ireduce(I8, v);
                let call =
                    self.b
                        .ins()
                        .call_indirect(self.sig_write_sfr, fptr, &[self.v_state, v_ea, v8]);
                let stop_flag = self.b.inst_results(call)[0];
                let new_stop = self.b.ins().load(
                    I64,
                    mem_state(),
                    self.v_state,
                    offset_of!(JitState, stop) as i32,
                );
                self.b.def_var(self.v_stop, new_stop);
                self.pending_sfr_stop = Some(stop_flag);
            }
            FileLoc::Fallback => unreachable!(),
        }
    }

    fn store_alu(&mut self, op: u16, loc: FileLoc, banked_ptr: Option<Value>, v: Value, flags: u8) {
        if op & 0x200 == 0 {
            self.b.def_var(self.v_w, v);
        } else {
            self.store_file(loc, banked_ptr, v, flags);
        }
    }

    fn bump_time(&mut self, tcy: u64) {
        let now = self.b.use_var(self.v_now);
        let n2 = self.b.ins().iadd_imm_s(now, (4 * tcy) as i64);
        self.b.def_var(self.v_now, n2);
        let ins = self.b.use_var(self.v_instrs);
        let i2 = self.b.ins().iadd_imm_s(ins, 1);
        self.b.def_var(self.v_instrs, i2);
    }

    fn emit_skip(
        &mut self,
        cond: Value,
        next_w: usize,
        words: &[u16],
        node_blocks: &HashMap<usize, Block>,
    ) {
        let next_two = next_w < FLASH_WORDS && is_two_word(words[next_w]);
        let skip_w = next_w + if next_two { 2 } else { 1 };
        let skip_tcy = if next_two { 3u64 } else { 2u64 };
        let b_take = self.b.create_block();
        let b_fall = self.b.create_block();
        self.b.ins().brif(cond, b_take, &[], b_fall, &[]);

        self.b.switch_to_block(b_take);
        self.bump_time(skip_tcy);
        self.emit_jump_or_chain(skip_w, node_blocks);

        self.b.switch_to_block(b_fall);
        self.bump_time(1);
        self.emit_jump_or_chain(next_w, node_blocks);
    }
}

/// Builds Cranelift IR for `nodes` and returns the list of leader word indices registered
/// as region entry points.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn build_ir(
    func: &mut ir::Function,
    fctx: &mut FunctionBuilderContext,
    cfg: TargetFrontendConfig,
    words: &[u16],
    nodes: &[usize],
    start_w: usize,
    ptr_ty: ir::Type,
    ff_enabled: bool,
) -> Vec<usize> {
    for (id, what) in [
        (0, "state"),
        (1, "ram"),
        (2, "stack"),
        (3, "dispatch"),
        (4, "state_const"),
        (5, "sfr_stats"),
    ] {
        let r = func.dfg.alias_regions.insert(ir::AliasRegionData {
            user_id: id,
            description: what.into(),
        });
        debug_assert_eq!(r, AliasRegion::from_u32(id));
    }
    let node_set: HashMap<usize, usize> = nodes.iter().enumerate().map(|(i, &w)| (w, i)).collect();

    // Identify basic-block leaders so we perform ONE `now + prefix_fosc < stop` check per
    // straight-line basic block and only register leaders in `dispatch`.
    let mut is_leader = vec![false; nodes.len()];
    is_leader[node_set[&start_w]] = true;
    for (idx, &w) in nodes.iter().enumerate() {
        let op = words[w];
        let native = is_native_op(words, w);
        let two = is_two_word(op);
        let next_w = w + if two { 2 } else { 1 };
        if !native {
            is_leader[idx] = true;
            if let Some(&ni) = node_set.get(&next_w) {
                is_leader[ni] = true;
            }
            continue;
        }
        // Any banked instruction may cold-branch to fallback, which needs exact `now < stop`
        // only if it actually falls back; still safe inside a coalesced block because
        // `now + prefix < stop` guarantees `now < stop` at EVERY instruction in the block!
        match op >> 8 {
            0x00 if op == 0x0012 => {}
            0x0C => {}
            0xD0..=0xD7 => {
                let off = i32::from(((op << 5) as i16) >> 5);
                let target = ((w as i32) + 1 + off) as usize;
                if let Some(&ti) = node_set.get(&target) {
                    is_leader[ti] = true;
                }
            }
            0xD8..=0xDF => {
                let off = i32::from(((op << 5) as i16) >> 5);
                let target = ((w as i32) + 1 + off) as usize;
                if let Some(&ni) = node_set.get(&next_w) {
                    is_leader[ni] = true;
                }
                if let Some(&ti) = node_set.get(&target) {
                    is_leader[ti] = true;
                }
            }
            0xE0..=0xE7 => {
                let off = i32::from((op as u8) as i8);
                let target = ((w as i32) + 1 + off) as usize;
                if let Some(&ni) = node_set.get(&next_w) {
                    is_leader[ni] = true;
                }
                if let Some(&ti) = node_set.get(&target) {
                    is_leader[ti] = true;
                }
            }
            0xEC | 0xED => {
                let w2 = if w + 1 < FLASH_WORDS { words[w + 1] } else { 0 };
                let target =
                    ((usize::from(w2 & 0xFFF) << 8) | usize::from(op & 0xFF)) & (FLASH_WORDS - 1);
                if let Some(&ni) = node_set.get(&next_w) {
                    is_leader[ni] = true;
                }
                if let Some(&ti) = node_set.get(&target) {
                    is_leader[ti] = true;
                }
            }
            0xEF => {
                let w2 = if w + 1 < FLASH_WORDS { words[w + 1] } else { 0 };
                let target =
                    ((usize::from(w2 & 0xFFF) << 8) | usize::from(op & 0xFF)) & (FLASH_WORDS - 1);
                if let Some(&ti) = node_set.get(&target) {
                    is_leader[ti] = true;
                }
            }
            0x2C..=0x2F | 0x3C..=0x3F | 0x48..=0x4F | 0x60..=0x67 | 0xA0..=0xBF => {
                if let Some(&ni) = node_set.get(&next_w) {
                    is_leader[ni] = true;
                }
                if next_w < FLASH_WORDS {
                    let skip_w = next_w + if is_two_word(words[next_w]) { 2 } else { 1 };
                    if let Some(&si) = node_set.get(&skip_w) {
                        is_leader[si] = true;
                    }
                }
            }
            _ => {
                // If previous instruction doesn't fall straight into `next_w`, mark `next_w`.
                if straight_tcy(words, w).is_none()
                    && let Some(&ni) = node_set.get(&next_w)
                {
                    is_leader[ni] = true;
                }
            }
        }
    }
    // Every node with no straight-line predecessor in `nodes` is also a leader.
    let mut has_fallthrough_pred = vec![false; nodes.len()];
    for &w in nodes {
        if is_native_op(words, w) && straight_tcy(words, w).is_some() {
            let next_w = w + if is_two_word(words[w]) { 2 } else { 1 };
            if let Some(&ni) = node_set.get(&next_w) {
                has_fallthrough_pred[ni] = true;
            }
        }
    }
    for (idx, pred) in has_fallthrough_pred.iter().enumerate() {
        if !pred {
            is_leader[idx] = true;
        }
    }

    // For each leader, compute `prefix_fosc` = sum of Fosc of all non-final instructions in
    // its straight-line basic block (so `now + prefix_fosc < stop` guarantees EVERY
    // instruction in the block starts strictly before `stop`!).
    let mut prefix_fosc = vec![0u64; nodes.len()];
    for (idx, &w0) in nodes.iter().enumerate() {
        if !is_leader[idx] {
            continue;
        }
        let mut cur_w = w0;
        let mut sum = 0u64;
        while let Some(&ci) = node_set.get(&cur_w) {
            if ci != idx && is_leader[ci] {
                break;
            }
            let op = words[cur_w];
            if !is_native_op(words, cur_w) {
                break;
            }
            let Some(tcy) = straight_tcy(words, cur_w) else {
                // Terminator instruction is the last instruction in this BB; we don't add
                // its cost to `prefix_fosc` (it only needs to START before `stop`).
                break;
            };
            let next_w = cur_w + if is_two_word(op) { 2 } else { 1 };
            let Some(&ni) = node_set.get(&next_w) else {
                break;
            };
            if is_leader[ni] {
                break;
            }
            sum += 4 * tcy;
            cur_w = next_w;
        }
        prefix_fosc[idx] = sum;
    }

    let mut b = FunctionBuilder::new(func, fctx);
    let sig_tail = b.import_signature(region_sig(ptr_ty));
    let sig_helper = b.import_signature(helper_sig(ptr_ty));
    let sig_read_sfr = b.import_signature(read_sfr_sig(ptr_ty));
    let sig_write_sfr = b.import_signature(write_sfr_sig(ptr_ty));

    let v_w = b.declare_var(I32);
    let v_status = b.declare_var(I32);
    let v_bsr = b.declare_var(I32);
    let v_sp = b.declare_var(I32);
    let v_now = b.declare_var(I64);
    let v_stop = b.declare_var(I64);
    let v_instrs = b.declare_var(I64);

    let entry_blk = b.create_block();
    b.append_block_params_for_function_params(entry_blk);
    b.switch_to_block(entry_blk);
    let params = b.block_params(entry_blk).to_vec();
    let v_state = params[0];
    let v_entry = params[1];
    let v_regs = params[2];
    let v_ram = params[6];

    let w0 = b.ins().band_imm_u(v_regs, 0xFF);
    let s0 = b.ins().ushr_imm_u(v_regs, 8);
    let s0 = b.ins().band_imm_u(s0, 0x1F);
    let bsr0 = b.ins().ushr_imm_u(v_regs, 16);
    let bsr0 = b.ins().band_imm_u(bsr0, 0x0F);
    let sp0 = b.ins().ushr_imm_u(v_regs, 24);
    let sp0 = b.ins().band_imm_u(sp0, 0xFF);

    b.def_var(v_w, w0);
    b.def_var(v_status, s0);
    b.def_var(v_bsr, bsr0);
    b.def_var(v_sp, sp0);
    b.def_var(v_now, params[3]);
    b.def_var(v_stop, params[4]);
    b.def_var(v_instrs, params[5]);

    let mut node_blocks = HashMap::with_capacity(nodes.len());
    for &w in nodes {
        node_blocks.insert(w, b.create_block());
    }

    let mut leaders = Vec::new();
    let mut leader_blocks = Vec::new();
    for (idx, &w) in nodes.iter().enumerate() {
        if is_leader[idx] {
            leaders.push(w);
            leader_blocks.push(node_blocks[&w]);
        }
    }

    if leader_blocks.len() == 1 {
        b.ins().jump(leader_blocks[0], &[]);
    } else {
        let calls: Vec<ir::BlockCall> = leader_blocks
            .iter()
            .map(|&blk| b.func.dfg.block_call(blk, &[]))
            .collect();
        let default = b.func.dfg.block_call(leader_blocks[0], &[]);
        let table = b.create_jump_table(ir::JumpTableData::new(default, &calls));
        b.ins().br_table(v_entry, table);
    }

    let mut em = Emitter {
        b,
        ptr_ty,
        sig_tail,
        sig_helper,
        sig_read_sfr,
        sig_write_sfr,
        v_state,
        v_ram,
        v_w,
        v_status,
        v_bsr,
        v_sp,
        v_now,
        v_stop,
        v_instrs,
        pending_sfr_stop: None,
    };

    for (idx, &w) in nodes.iter().enumerate() {
        let blk = node_blocks[&w];
        em.b.switch_to_block(blk);
        let pc = (w as u32) << 1;
        let op = words[w];
        let two = is_two_word(op);
        let next_w = w + if two { 2 } else { 1 };

        // Leader time guard: guarantees EVERY instruction in this basic block starts
        // strictly before `stop` (exact cycle equivalence to `Pic18::run_until`).
        if is_leader[idx] {
            let now = em.b.use_var(em.v_now);
            let stop = em.b.use_var(em.v_stop);
            let check_t = if prefix_fosc[idx] == 0 {
                now
            } else {
                em.b.ins().iadd_imm_s(now, prefix_fosc[idx] as i64)
            };
            let ok = em.b.ins().icmp(IntCC::UnsignedLessThan, check_t, stop);
            let b_run = em.b.create_block();
            let b_out = em.b.create_block();
            em.b.set_cold_block(b_out);
            em.b.ins().brif(ok, b_run, &[], b_out, &[]);
            em.b.switch_to_block(b_out);
            em.emit_exit_const(pc);
            em.b.switch_to_block(b_run);
        }

        if !is_native_op(words, w) {
            em.emit_fallback_call(pc, next_w, &node_blocks);
            continue;
        }

        let k = i64::from(op & 0xFF);
        match op >> 8 {
            // NOP / second word of 2-word op
            0x00 if op == 0x0000 => {
                em.bump_time(1);
                em.emit_jump_or_chain(next_w, &node_blocks);
            }
            0xF0..=0xFF => {
                em.bump_time(1);
                em.emit_jump_or_chain(next_w, &node_blocks);
            }
            // RETURN 0 / RETLW k
            0x00 | 0x0C => {
                let sp = em.b.use_var(em.v_sp);
                let ok = em.b.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, sp, 0);
                let b_ok = em.b.create_block();
                let b_fb = em.b.create_block();
                em.b.set_cold_block(b_fb);
                em.b.ins().brif(ok, b_ok, &[], b_fb, &[]);

                em.b.switch_to_block(b_fb);
                em.emit_fallback_call(pc, next_w, &node_blocks);

                em.b.switch_to_block(b_ok);
                if op >> 8 == 0x0C {
                    let vk = em.b.ins().iconst(I32, k);
                    em.b.def_var(em.v_w, vk);
                }
                let stack_ptr = em.b.ins().load(
                    em.ptr_ty,
                    mem_state_const(),
                    em.v_state,
                    offset_of!(JitState, stack) as i32,
                );
                let sp_ext = if em.ptr_ty == I64 {
                    em.b.ins().uextend(I64, sp)
                } else {
                    sp
                };
                let off = em.b.ins().ishl_imm_u(sp_ext, 2);
                let slot = em.b.ins().iadd(stack_ptr, off);
                let ret_pc = em.b.ins().load(I32, mem_stack(), slot, 0);
                let ret_pc = em.b.ins().band_imm_u(ret_pc, i64::from(PC_MASK));
                let new_sp = em.b.ins().iadd_imm_s(sp, -1);
                em.b.def_var(em.v_sp, new_sp);
                em.bump_time(2);
                em.emit_chain_dynamic(ret_pc);
            }
            // MOVLB k
            0x01 => {
                let v = em.b.ins().iconst(I32, k & 0x0F);
                em.b.def_var(em.v_bsr, v);
                em.bump_time(1);
                em.emit_jump_or_chain(next_w, &node_blocks);
            }
            // Literal ALU ops
            0x08 => {
                let vk = em.b.ins().iconst(I32, k);
                let vw = em.b.use_var(em.v_w);
                let r = em.emit_sub(vk, vw, None);
                em.b.def_var(em.v_w, r);
                em.bump_time(1);
                em.emit_jump_or_chain(next_w, &node_blocks);
            }
            0x09 => {
                let vw = em.b.use_var(em.v_w);
                let r = em.b.ins().bor_imm_u(vw, k);
                em.emit_zn(r);
                em.b.def_var(em.v_w, r);
                em.bump_time(1);
                em.emit_jump_or_chain(next_w, &node_blocks);
            }
            0x0A => {
                let vw = em.b.use_var(em.v_w);
                let r = em.b.ins().bxor_imm_u(vw, k);
                em.emit_zn(r);
                em.b.def_var(em.v_w, r);
                em.bump_time(1);
                em.emit_jump_or_chain(next_w, &node_blocks);
            }
            0x0B => {
                let vw = em.b.use_var(em.v_w);
                let r = em.b.ins().band_imm_u(vw, k);
                em.emit_zn(r);
                em.b.def_var(em.v_w, r);
                em.bump_time(1);
                em.emit_jump_or_chain(next_w, &node_blocks);
            }
            0x0D => {
                let vw = em.b.use_var(em.v_w);
                let p = em.b.ins().imul_imm_u(vw, k);
                let hi = em.b.ins().ushr_imm_u(p, 8);
                em.b.ins().istore8(mem_ram(), p, em.v_ram, i32::from(PRODL));
                em.b.ins()
                    .istore8(mem_ram(), hi, em.v_ram, i32::from(PRODH));
                em.bump_time(1);
                em.emit_jump_or_chain(next_w, &node_blocks);
            }
            0x0E => {
                let vk = em.b.ins().iconst(I32, k);
                em.b.def_var(em.v_w, vk);
                em.bump_time(1);
                em.emit_jump_or_chain(next_w, &node_blocks);
            }
            0x0F => {
                let vw = em.b.use_var(em.v_w);
                let vk = em.b.ins().iconst(I32, k);
                let r = em.emit_add(vw, vk, None);
                em.b.def_var(em.v_w, r);
                em.bump_time(1);
                em.emit_jump_or_chain(next_w, &node_blocks);
            }
            // MOVFF src, dst
            0xC0..=0xCF => {
                let src_loc = classify_abs(op & 0xFFF);
                let dst_loc = classify_abs(words[w + 1] & 0xFFF);
                let src_ptr = em.emit_dyn_ptr(src_loc, pc, next_w, &node_blocks);
                let dst_ptr = em.emit_dyn_ptr(dst_loc, pc, next_w, &node_blocks);
                let v = em.load_file(src_loc, src_ptr);
                em.store_file(dst_loc, dst_ptr, v, 0);
                em.bump_time(2);
                em.emit_jump_or_chain(next_w, &node_blocks);
            }
            // BRA
            0xD0..=0xD7 => {
                let off = i32::from(((op << 5) as i16) >> 5);
                let target_w = ((w as i32) + 1 + off) as usize;
                let target_pc = (target_w as u32) << 1;
                em.bump_time(2);
                if off < 0
                    && ff_enabled
                    && target_w < FLASH_WORDS
                    && decode_loop_words(words, target_pc) != Loop::None
                {
                    let v_tpc = em.b.ins().iconst(I32, i64::from(target_pc));
                    em.flush_to_state(v_tpc);
                    let fptr = em.b.ins().load(
                        em.ptr_ty,
                        mem_state_const(),
                        em.v_state,
                        offset_of!(JitState, fast_fwd) as i32,
                    );
                    let call = em.b.ins().call_indirect(em.sig_helper, fptr, &[em.v_state]);
                    let stop_flag = em.b.inst_results(call)[0];
                    let b_ret = em.b.create_block();
                    let b_cont = em.b.create_block();
                    let need_exit = em.b.ins().icmp_imm_u(IntCC::NotEqual, stop_flag, 0);
                    em.b.ins().brif(need_exit, b_ret, &[], b_cont, &[]);
                    em.b.switch_to_block(b_ret);
                    let z = em.b.ins().iconst(I32, 0);
                    em.b.ins().return_(&[z]);
                    em.b.switch_to_block(b_cont);
                    em.reload_from_state();
                }
                em.emit_jump_or_chain(target_w, &node_blocks);
            }
            // RCALL / CALL s=0
            0xD8..=0xDF | 0xEC => {
                let target_w = if op >> 8 == 0xEC {
                    let w2 = words[w + 1];
                    ((usize::from(w2 & 0xFFF) << 8) | usize::from(op & 0xFF)) & (FLASH_WORDS - 1)
                } else {
                    let off = i32::from(((op << 5) as i16) >> 5);
                    ((w as i32) + 1 + off) as usize
                };
                let sp = em.b.use_var(em.v_sp);
                // Safe fast push whenever sp < 30 (new sp <= 30 < 31: cannot set STKFUL).
                let ok = em.b.ins().icmp_imm_u(IntCC::UnsignedLessThan, sp, 30);
                let b_ok = em.b.create_block();
                let b_fb = em.b.create_block();
                em.b.set_cold_block(b_fb);
                em.b.ins().brif(ok, b_ok, &[], b_fb, &[]);

                em.b.switch_to_block(b_fb);
                em.emit_fallback_call(pc, next_w, &node_blocks);

                em.b.switch_to_block(b_ok);
                let new_sp = em.b.ins().iadd_imm_s(sp, 1);
                em.b.def_var(em.v_sp, new_sp);
                let stack_ptr = em.b.ins().load(
                    em.ptr_ty,
                    mem_state_const(),
                    em.v_state,
                    offset_of!(JitState, stack) as i32,
                );
                let sp_ext = if em.ptr_ty == I64 {
                    em.b.ins().uextend(I64, new_sp)
                } else {
                    new_sp
                };
                let off = em.b.ins().ishl_imm_u(sp_ext, 2);
                let slot = em.b.ins().iadd(stack_ptr, off);
                let ret_pc = em.b.ins().iconst(I32, i64::from((next_w as u32) << 1));
                em.b.ins().store(mem_stack(), ret_pc, slot, 0);
                em.bump_time(2);
                em.emit_jump_or_chain(target_w, &node_blocks);
            }
            // Conditional branches
            0xE0..=0xE7 => {
                let off = i32::from((op as u8) as i8);
                let target_w = ((w as i32) + 1 + off) as usize;
                let s = em.b.use_var(em.v_status);
                let (mask, want_nz) = match (op >> 8) & 7 {
                    0 => (STATUS_Z, true),
                    1 => (STATUS_Z, false),
                    2 => (STATUS_C, true),
                    3 => (STATUS_C, false),
                    4 => (0x08u8, true),
                    5 => (0x08u8, false),
                    6 => (STATUS_N, true),
                    _ => (STATUS_N, false),
                };
                let bit = em.b.ins().band_imm_u(s, i64::from(mask));
                let cc = if want_nz {
                    IntCC::NotEqual
                } else {
                    IntCC::Equal
                };
                let cond = em.b.ins().icmp_imm_u(cc, bit, 0);
                let b_take = em.b.create_block();
                let b_fall = em.b.create_block();
                em.b.ins().brif(cond, b_take, &[], b_fall, &[]);

                em.b.switch_to_block(b_take);
                em.bump_time(2);
                em.emit_jump_or_chain(target_w, &node_blocks);

                em.b.switch_to_block(b_fall);
                em.bump_time(1);
                em.emit_jump_or_chain(next_w, &node_blocks);
            }
            // LFSR n, k12
            0xEE => {
                let w2 = words[w + 1];
                let n = i32::from((op >> 4) & 3);
                let val = i64::from(((op & 0x0F) << 8) | (w2 & 0xFF));
                let fsr_ptr = em.b.ins().load(
                    em.ptr_ty,
                    mem_state_const(),
                    em.v_state,
                    offset_of!(JitState, fsr) as i32,
                );
                let v = em.b.ins().iconst(I32, val);
                em.b.ins().istore16(mem_stack(), v, fsr_ptr, n * 2);
                em.bump_time(2);
                em.emit_jump_or_chain(next_w, &node_blocks);
            }
            // GOTO
            0xEF => {
                let w2 = words[w + 1];
                let target_w =
                    ((usize::from(w2 & 0xFFF) << 8) | usize::from(op & 0xFF)) & (FLASH_WORDS - 1);
                em.bump_time(2);
                em.emit_jump_or_chain(target_w, &node_blocks);
            }
            // File-register & bit operations
            _ => {
                let loc = classify_file(op);
                let banked_ptr = em.emit_dyn_ptr(loc, pc, next_w, &node_blocks);

                match op >> 8 {
                    // MULWF
                    0x02 | 0x03 => {
                        let v = em.load_file(loc, banked_ptr);
                        let vw = em.b.use_var(em.v_w);
                        let p = em.b.ins().imul(v, vw);
                        let hi = em.b.ins().ushr_imm_u(p, 8);
                        em.b.ins().istore8(mem_ram(), p, em.v_ram, i32::from(PRODL));
                        em.b.ins()
                            .istore8(mem_ram(), hi, em.v_ram, i32::from(PRODH));
                        em.bump_time(1);
                        em.emit_jump_or_chain(next_w, &node_blocks);
                    }
                    // DECF
                    0x04..=0x07 => {
                        let v = em.load_file(loc, banked_ptr);
                        let one = em.b.ins().iconst(I32, 1);
                        let r = em.emit_sub(v, one, None);
                        em.store_alu(op, loc, banked_ptr, r, ALL_FLAGS);
                        em.bump_time(1);
                        em.emit_jump_or_chain(next_w, &node_blocks);
                    }
                    // IORWF / ANDWF / XORWF
                    0x10..=0x1B => {
                        let v = em.load_file(loc, banked_ptr);
                        let vw = em.b.use_var(em.v_w);
                        let r = match op >> 8 {
                            0x10..=0x13 => em.b.ins().bor(v, vw),
                            0x14..=0x17 => em.b.ins().band(v, vw),
                            _ => em.b.ins().bxor(v, vw),
                        };
                        em.emit_zn(r);
                        em.store_alu(op, loc, banked_ptr, r, ZN_FLAGS);
                        em.bump_time(1);
                        em.emit_jump_or_chain(next_w, &node_blocks);
                    }
                    // COMF
                    0x1C..=0x1F => {
                        let v = em.load_file(loc, banked_ptr);
                        let r = em.b.ins().bxor_imm_u(v, 0xFF);
                        em.emit_zn(r);
                        em.store_alu(op, loc, banked_ptr, r, ZN_FLAGS);
                        em.bump_time(1);
                        em.emit_jump_or_chain(next_w, &node_blocks);
                    }
                    // ADDWFC / ADDWF / INCF
                    0x20..=0x2B => {
                        let v = em.load_file(loc, banked_ptr);
                        let r = match op >> 8 {
                            0x20..=0x23 => {
                                let vw = em.b.use_var(em.v_w);
                                let c = em.emit_carry();
                                em.emit_add(v, vw, Some(c))
                            }
                            0x24..=0x27 => {
                                let vw = em.b.use_var(em.v_w);
                                em.emit_add(v, vw, None)
                            }
                            _ => {
                                let one = em.b.ins().iconst(I32, 1);
                                em.emit_add(v, one, None)
                            }
                        };
                        em.store_alu(op, loc, banked_ptr, r, ALL_FLAGS);
                        em.bump_time(1);
                        em.emit_jump_or_chain(next_w, &node_blocks);
                    }
                    // DECFSZ / INCFSZ / INFSNZ / DCFSNZ
                    0x2C..=0x2F | 0x3C..=0x3F | 0x48..=0x4F => {
                        let v = em.load_file(loc, banked_ptr);
                        let delta = if matches!(op >> 8, 0x2C..=0x2F | 0x4C..=0x4F) {
                            -1i64
                        } else {
                            1i64
                        };
                        let r0 = em.b.ins().iadd_imm_s(v, delta);
                        let r = em.b.ins().band_imm_u(r0, 0xFF);
                        em.store_alu(op, loc, banked_ptr, r, 0);
                        let cc = if matches!(op >> 8, 0x2C..=0x2F | 0x3C..=0x3F) {
                            IntCC::Equal
                        } else {
                            IntCC::NotEqual
                        };
                        let cond = em.b.ins().icmp_imm_u(cc, r, 0);
                        em.emit_skip(cond, next_w, words, &node_blocks);
                    }
                    // RRCF / RLCF
                    0x30..=0x37 => {
                        let v = em.load_file(loc, banked_ptr);
                        let c_in = em.emit_carry();
                        let (r, c_out) = if op >> 8 <= 0x33 {
                            let lo = em.b.ins().ushr_imm_u(v, 1);
                            let hi = em.b.ins().ishl_imm_u(c_in, 7);
                            let r = em.b.ins().bor(lo, hi);
                            let co = em.b.ins().band_imm_u(v, 1);
                            (r, co)
                        } else {
                            let hi = em.b.ins().ishl_imm_u(v, 1);
                            let r0 = em.b.ins().bor(hi, c_in);
                            let r = em.b.ins().band_imm_u(r0, 0xFF);
                            let co = em.b.ins().ushr_imm_u(v, 7);
                            (r, co)
                        };
                        em.set_status_bits(STATUS_C, c_out);
                        em.emit_zn(r);
                        em.store_alu(op, loc, banked_ptr, r, CZN_FLAGS);
                        em.bump_time(1);
                        em.emit_jump_or_chain(next_w, &node_blocks);
                    }
                    // SWAPF
                    0x38..=0x3B => {
                        let v = em.load_file(loc, banked_ptr);
                        let lo = em.b.ins().ushr_imm_u(v, 4);
                        let hi0 = em.b.ins().ishl_imm_u(v, 4);
                        let hi = em.b.ins().band_imm_u(hi0, 0xF0);
                        let r = em.b.ins().bor(lo, hi);
                        em.store_alu(op, loc, banked_ptr, r, 0);
                        em.bump_time(1);
                        em.emit_jump_or_chain(next_w, &node_blocks);
                    }
                    // RRNCF / RLNCF
                    0x40..=0x47 => {
                        let v = em.load_file(loc, banked_ptr);
                        let r = if op >> 8 <= 0x43 {
                            let lo = em.b.ins().ushr_imm_u(v, 1);
                            let b0 = em.b.ins().band_imm_u(v, 1);
                            let hi = em.b.ins().ishl_imm_u(b0, 7);
                            em.b.ins().bor(lo, hi)
                        } else {
                            let hi0 = em.b.ins().ishl_imm_u(v, 1);
                            let hi = em.b.ins().band_imm_u(hi0, 0xFF);
                            let b7 = em.b.ins().ushr_imm_u(v, 7);
                            em.b.ins().bor(hi, b7)
                        };
                        em.emit_zn(r);
                        em.store_alu(op, loc, banked_ptr, r, ZN_FLAGS);
                        em.bump_time(1);
                        em.emit_jump_or_chain(next_w, &node_blocks);
                    }
                    // MOVF
                    0x50..=0x53 => {
                        let v = em.load_file(loc, banked_ptr);
                        em.emit_zn(v);
                        em.store_alu(op, loc, banked_ptr, v, ZN_FLAGS);
                        em.bump_time(1);
                        em.emit_jump_or_chain(next_w, &node_blocks);
                    }
                    // SUBFWB / SUBWFB / SUBWF
                    0x54..=0x5F => {
                        let v = em.load_file(loc, banked_ptr);
                        let vw = em.b.use_var(em.v_w);
                        let r = match op >> 8 {
                            0x54..=0x57 => {
                                let c = em.emit_carry();
                                em.emit_sub(vw, v, Some(c))
                            }
                            0x58..=0x5B => {
                                let c = em.emit_carry();
                                em.emit_sub(v, vw, Some(c))
                            }
                            _ => em.emit_sub(v, vw, None),
                        };
                        em.store_alu(op, loc, banked_ptr, r, ALL_FLAGS);
                        em.bump_time(1);
                        em.emit_jump_or_chain(next_w, &node_blocks);
                    }
                    // CPFSLT / CPFSEQ / CPFSGT / TSTFSZ
                    0x60..=0x67 => {
                        let v = em.load_file(loc, banked_ptr);
                        let cond = match op >> 8 {
                            0x60 | 0x61 => {
                                let vw = em.b.use_var(em.v_w);
                                em.b.ins().icmp(IntCC::UnsignedLessThan, v, vw)
                            }
                            0x62 | 0x63 => {
                                let vw = em.b.use_var(em.v_w);
                                em.b.ins().icmp(IntCC::Equal, v, vw)
                            }
                            0x64 | 0x65 => {
                                let vw = em.b.use_var(em.v_w);
                                em.b.ins().icmp(IntCC::UnsignedGreaterThan, v, vw)
                            }
                            _ => em.b.ins().icmp_imm_u(IntCC::Equal, v, 0),
                        };
                        em.emit_skip(cond, next_w, words, &node_blocks);
                    }
                    // SETF
                    0x68 | 0x69 => {
                        let ff = em.b.ins().iconst(I32, 0xFF);
                        em.store_file(loc, banked_ptr, ff, 0);
                        em.bump_time(1);
                        em.emit_jump_or_chain(next_w, &node_blocks);
                    }
                    // CLRF
                    0x6A | 0x6B => {
                        let zbit = em.b.ins().iconst(I32, i64::from(STATUS_Z));
                        em.set_status_bits(STATUS_Z, zbit);
                        if !matches!(loc, FileLoc::RegStatus) {
                            let zero = em.b.ins().iconst(I32, 0);
                            em.store_file(loc, banked_ptr, zero, 0);
                        }
                        em.bump_time(1);
                        em.emit_jump_or_chain(next_w, &node_blocks);
                    }
                    // NEGF
                    0x6C | 0x6D => {
                        let v = em.load_file(loc, banked_ptr);
                        let zero = em.b.ins().iconst(I32, 0);
                        let r = em.emit_sub(zero, v, None);
                        em.store_file(loc, banked_ptr, r, ALL_FLAGS);
                        em.bump_time(1);
                        em.emit_jump_or_chain(next_w, &node_blocks);
                    }
                    // MOVWF
                    0x6E | 0x6F => {
                        let vw = em.b.use_var(em.v_w);
                        em.store_file(loc, banked_ptr, vw, 0);
                        em.bump_time(1);
                        em.emit_jump_or_chain(next_w, &node_blocks);
                    }
                    // BTG / BSF / BCF
                    0x70..=0x9F => {
                        let mask = 1u8 << ((op >> 9) & 7);
                        if let FileLoc::DirectSfr(ea) = loc
                            && (crate::sfr::PORTA..=crate::sfr::PORTE).contains(&ea)
                        {
                            let (and_m, xor_m) = match op >> 8 {
                                0x70..=0x7F => (0xFFu8, mask),
                                0x80..=0x8F => (!mask, mask),
                                _ => (!mask, 0u8),
                            };
                            let now = em.b.use_var(em.v_now);
                            em.b.ins().store(
                                mem_state(),
                                now,
                                em.v_state,
                                offset_of!(JitState, now) as i32,
                            );
                            let fptr = em.b.ins().load(
                                em.ptr_ty,
                                mem_state_const(),
                                em.v_state,
                                offset_of!(JitState, rmw_port) as i32,
                            );
                            let packed = u32::from(ea) | (u32::from(and_m) << 16);
                            let v_packed = em.b.ins().iconst(I32, i64::from(packed));
                            let v_xor = em.b.ins().iconst(I8, i64::from(xor_m));
                            let call = em.b.ins().call_indirect(
                                em.sig_write_sfr,
                                fptr,
                                &[em.v_state, v_packed, v_xor],
                            );
                            let stop_flag = em.b.inst_results(call)[0];
                            let new_stop = em.b.ins().load(
                                I64,
                                mem_state(),
                                em.v_state,
                                offset_of!(JitState, stop) as i32,
                            );
                            em.b.def_var(em.v_stop, new_stop);
                            em.pending_sfr_stop = Some(stop_flag);
                            em.bump_time(1);
                            em.emit_jump_or_chain(next_w, &node_blocks);
                        } else {
                            let mask64 = i64::from(mask);
                            let v = em.load_file(loc, banked_ptr);
                            let r = match op >> 8 {
                                0x70..=0x7F => em.b.ins().bxor_imm_u(v, mask64),
                                0x80..=0x8F => em.b.ins().bor_imm_u(v, mask64),
                                _ => em.b.ins().band_imm_u(v, !mask64 & 0xFF),
                            };
                            em.store_file(loc, banked_ptr, r, 0);
                            em.bump_time(1);
                            em.emit_jump_or_chain(next_w, &node_blocks);
                        }
                    }
                    // BTFSS / BTFSC
                    0xA0..=0xBF => {
                        let mask = 1i64 << ((op >> 9) & 7);
                        let v = em.load_file(loc, banked_ptr);
                        let masked = em.b.ins().band_imm_u(v, mask);
                        let cc = if op >> 8 <= 0xAF {
                            IntCC::NotEqual
                        } else {
                            IntCC::Equal
                        };
                        let cond = em.b.ins().icmp_imm_u(cc, masked, 0);
                        em.emit_skip(cond, next_w, words, &node_blocks);
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    em.b.seal_all_blocks();
    em.b.finalize(cfg);
    leaders
}

unsafe extern "C" fn h_read_sfr<B: Board>(pic: *mut c_void, ea: u16, now: u64) -> u8 {
    // SAFETY: `pic` is valid for the duration of `Pic18::run_jit`.
    let pic = unsafe { &mut *(pic.cast::<Pic18<B>>()) };
    if ea == crate::sfr::SSPBUF {
        return pic.read_sspbuf();
    }
    pic.now = now;
    pic.ctx_t = now;
    pic.read_sfr(ea)
}

unsafe extern "C" fn h_write_sfr<B: Board>(st: *mut JitState, ea: u16, val: u8) -> u8 {
    // SAFETY: `st` and `st.pic` are valid for the duration of `Pic18::run_jit`.
    let st = unsafe { &mut *st };
    let pic = unsafe { &mut *(st.pic.cast::<Pic18<B>>()) };
    pic.now = st.now;
    pic.ctx_t = st.now;
    if ea == crate::sfr::SSPBUF {
        pic.stats.sfr_writes[(crate::sfr::SSPBUF - 0xF80) as usize] += 1;
        pic.write_sspbuf(val);
    } else if (LATA..=LATE).contains(&ea) {
        pic.stats.sfr_writes[(ea - 0xF80) as usize] += 1;
        pic.write_lat(crate::board::Port::ALL[(ea - LATA) as usize], val);
    } else if (crate::sfr::PORTA..=crate::sfr::PORTE).contains(&ea) {
        pic.stats.sfr_writes[(ea - 0xF80) as usize] += 1;
        pic.write_lat(
            crate::board::Port::ALL[(ea - crate::sfr::PORTA) as usize],
            val,
        );
    } else if ea == crate::sfr::PIR1 {
        pic.stats.sfr_writes[(crate::sfr::PIR1 - 0xF80) as usize] += 1;
        let ro = crate::sfr::PIR1_TXIF | crate::sfr::PIR1_RCIF;
        let old = pic.ram[crate::sfr::PIR1 as usize];
        let new = (old & ro) | (val & !ro);
        if new != old {
            pic.ram[crate::sfr::PIR1 as usize] = new;
            if (old ^ new) & pic.ram[crate::sfr::PIE1 as usize] != 0 {
                pic.update_irq();
            }
        }
    } else if ea == crate::sfr::INTCON {
        pic.stats.sfr_writes[(crate::sfr::INTCON - 0xF80) as usize] += 1;
        pic.ram[crate::sfr::INTCON as usize] = val;
        pic.rb_mismatch_check();
        pic.update_irq();
    } else {
        pic.write(ea, val);
    }
    let stop = pic.jit_end.min(pic.next_event);
    st.stop = stop;
    u8::from(pic.jit_dirty || pic.irq_pending || pic.state != CpuState::Running)
}

unsafe extern "C" fn h_rmw_port<B: Board>(st: *mut JitState, ea_and: u32, xor_m: u8) -> u8 {
    // SAFETY: `st` and `st.pic` are valid for the duration of `Pic18::run_jit`.
    let st = unsafe { &mut *st };
    let pic = unsafe { &mut *(st.pic.cast::<Pic18<B>>()) };
    let ea = (ea_and & 0xFFFF) as u16;
    let and_m = ((ea_and >> 16) & 0xFF) as u8;
    let port = crate::board::Port::ALL[(ea - crate::sfr::PORTA) as usize];
    pic.now = st.now;
    pic.ctx_t = st.now;
    let cur = pic.read_port_reg(port);
    let next = (cur & and_m) ^ xor_m;
    pic.stats.sfr_writes[(ea - 0xF80) as usize] += 1;
    pic.write_lat(port, next);
    let stop = pic.jit_end.min(pic.next_event);
    st.stop = stop;
    u8::from(pic.jit_dirty || pic.irq_pending || pic.state != CpuState::Running)
}

unsafe extern "C" fn h_fallback<B: Board>(st: *mut JitState) -> u8 {
    // SAFETY: `st` and `st.pic` are valid for the duration of `Pic18::run_jit`.
    let st = unsafe { &mut *st };
    let pic = unsafe { &mut *(st.pic.cast::<Pic18<B>>()) };
    pic.pc = st.pc;
    pic.w = st.w;
    pic.status = st.status;
    pic.bsr = st.bsr;
    pic.sp = st.sp;
    pic.now = st.now;
    pic.stats.instructions = st.instructions;
    pic.ctx_t = pic.now;
    pic.execute();
    st.pc = pic.pc;
    st.w = pic.w;
    st.status = pic.status;
    st.bsr = pic.bsr;
    st.sp = pic.sp;
    st.now = pic.now;
    st.instructions = pic.stats.instructions;
    let stop = pic.jit_end.min(pic.next_event);
    st.stop = stop;
    u8::from(pic.jit_dirty || pic.irq_pending || pic.state != CpuState::Running || pic.now >= stop)
}

unsafe extern "C" fn h_fast_fwd<B: Board>(st: *mut JitState) -> u8 {
    // SAFETY: `st` and `st.pic` are valid for the duration of `Pic18::run_jit`.
    let st = unsafe { &mut *st };
    let pic = unsafe { &mut *(st.pic.cast::<Pic18<B>>()) };
    let saved_pc = st.pc;
    pic.pc = saved_pc;
    pic.w = st.w;
    pic.status = st.status;
    pic.bsr = st.bsr;
    pic.sp = st.sp;
    pic.now = st.now;
    pic.stats.instructions = st.instructions;
    pic.ctx_t = pic.now;
    pic.fast_forward_and_service();
    st.pc = pic.pc;
    st.w = pic.w;
    st.status = pic.status;
    st.bsr = pic.bsr;
    st.sp = pic.sp;
    st.now = pic.now;
    st.instructions = pic.stats.instructions;
    let stop = pic.jit_end.min(pic.next_event);
    st.stop = stop;
    u8::from(
        pic.pc != saved_pc
            || pic.jit_dirty
            || pic.irq_pending
            || pic.state != CpuState::Running
            || pic.now >= stop,
    )
}

impl<B: Board> Pic18<B> {
    /// Enables or disables the Cranelift JIT compiler (on by default when the `jit`
    /// feature is enabled).
    pub fn set_jit(&mut self, on: bool) {
        self.jit_enabled = on;
        if !on {
            self.jit = None;
        }
    }

    pub(crate) fn invalidate_jit(&mut self) {
        if self.jit.is_some() {
            self.jit_dirty = true;
        }
    }

    /// Runs compiled code from `self.pc` until `stop` (or until an event/interrupt/uncompiled
    /// boundary requires returning to [`Self::run_until`]). Returns `true` if compiled code
    /// advanced time.
    pub(crate) fn run_jit(&mut self, t_end: u64, stop: u64) -> bool {
        let w = (self.pc >> 1) as usize;
        if w >= FLASH_WORDS || self.now >= stop {
            return false;
        }
        if self.jit_dirty {
            // Flash changed outside compiled code (`load_*`): drop the old translations
            // before entering, so the cache is rebuilt for the new flash contents.
            self.jit = None;
            self.jit_dirty = false;
        }
        let jit = self.jit.get_or_insert_with(|| {
            Box::new(PicJit::for_firmware(&self.flash_words, self.ff_enabled))
        });
        let mut slot = jit.dispatch[w];
        if slot.func == 0 {
            jit.sync_shared();
            slot = jit.dispatch[w];
        }
        if slot.func == 0 {
            let h = jit.heat[w].saturating_add(1);
            jit.heat[w] = h;
            if h < HOT {
                return false;
            }
            jit.heat[w] = 0;
            if !jit.compile_region(&self.flash_words, self.pc, self.ff_enabled) {
                return false;
            }
            slot = jit.dispatch[w];
        }
        let enter = jit.enter;
        let disp_ptr = jit.dispatch.as_ptr();
        self.jit_end = t_end;
        let ram_ptr = self.ram.as_mut_ptr();
        let stack_ptr = self.stack.as_mut_ptr();
        let fsr_ptr = self.fsr.as_mut_ptr();
        let sfr_ptr = self.stats.sfr_writes.as_mut_ptr();
        let packed = u32::from(self.w)
            | (u32::from(self.status) << 8)
            | (u32::from(self.bsr) << 16)
            | (u32::from(self.sp) << 24);
        let mut st = JitState {
            pc: self.pc,
            w: self.w,
            status: self.status,
            bsr: self.bsr,
            sp: self.sp,
            now: self.now,
            stop,
            instructions: self.stats.instructions,
            ram: ram_ptr,
            stack: stack_ptr,
            fsr: fsr_ptr,
            sfr_writes: sfr_ptr,
            pic: std::ptr::from_mut::<Self>(self).cast::<c_void>(),
            fallback: h_fallback::<B>,
            fast_fwd: h_fast_fwd::<B>,
            read_sfr: h_read_sfr::<B>,
            write_sfr: h_write_sfr::<B>,
            rmw_port: h_rmw_port::<B>,
            dispatch: disp_ptr,
        };
        let before_now = self.now;
        // SAFETY: `enter` was compiled with `EnterFn`'s exact signature; `st`, `ram_ptr`,
        // `stack_ptr`, `fsr_ptr`, `sfr_ptr`, `disp_ptr` and `self` stay valid for the call.
        // Helpers never reallocate `self.jit` while inside `enter` (only set `jit_dirty`).
        let _ = unsafe {
            enter(
                slot.func,
                &raw mut st,
                slot.entry,
                packed,
                self.now,
                stop,
                self.stats.instructions,
                ram_ptr,
            )
        };
        self.pc = st.pc;
        self.w = st.w;
        self.status = st.status;
        self.bsr = st.bsr;
        self.sp = st.sp;
        self.now = st.now;
        self.stats.instructions = st.instructions;
        if self.jit_dirty {
            if let Some(jit) = self.jit.as_deref_mut() {
                jit.clear();
            }
            self.jit_dirty = false;
        }
        self.now > before_now
    }
}
