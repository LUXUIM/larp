//! Which of the host's processors the title runs on.
//!
//! The console is uniform: eight cores of one kind with two hardware
//! threads each, seven of them the title's, which are the fourteen
//! processors its masks count. The title places its threads by those
//! numbers with `SetThreadGroupAffinity`, its only placement call (the five
//! recording threads share 8 to 12). On the console that only keeps groups
//! of threads apart; it says nothing about which of a host's cores are the
//! better ones, and a host has kinds: cores with a larger shared cache, or
//! cores of a faster class.
//!
//! `LARP_CORES` says what is done:
//! - `fast`, the default: the threads that run the title are bound to the
//!   host's better cores ([`better`]), with the layer's threads that do a
//!   frame's work beside them, and the title's masks are not passed on: the
//!   host's scheduler spreads those threads over those cores. Every other
//!   thread runs on all the processors the process was started with, so
//!   that compiles and writes do not take processors from the title's
//!   threads while the others idle: the layer's pipeline workers, its
//!   writers and watchers, the emulated console units (storage, XMA), and
//!   the host libraries' threads (the host D3D12's, the card driver's, the
//!   host's thread pool). The process itself is not bound: a thread's mask
//!   must lie inside its process's. A new thread starts with its process's
//!   mask, not its creator's (on Windows; Wine's server does the same), so
//!   each thread is bound by itself, before it runs anything of its own:
//!   - the title's main thread first thing (`spawn_main`'s start, [`title_thread`]);
//!   - every thread a title image creates: the title's `CreateThread` is
//!     this module's, which creates it suspended and binds it ([`CreateThread`]);
//!   - the layer's threads that run title code (the task queues' workers,
//!     delayed deliveries and completions, input callbacks, suspend
//!     routines) as each starts ([`title_thread`]);
//!   - the layer's frame threads as each starts (`larp_gpu::on_frame_thread`).
//!
//!   A mask a title image gives a thread with `SetThreadAffinityMask` (the
//!   video library's, for its own threads: one console processor) is not
//!   passed on either ([`SetThreadAffinityMask`]): it would take the thread
//!   off those cores, or put it on one processor of them.
//!
//!   A thread the card driver starts from the host's own side under Proton
//!   is not a Windows thread: it takes its creator's mask (Linux), which is
//!   all of the process's processors unless a bound thread created it. A host
//!   whose cores are all alike to the process binds nothing. A CPU whose
//!   fastest cores sit under several third-level caches of one size (a
//!   symmetric multi-CCD part) counts as all alike: binding the title to one
//!   CCD gave more long frames while streaming (#1802).
//! - `ccd`: as `fast`, but on such a CPU the title's threads are bound to the
//!   first CCD that holds all of the console's processors (the placement of
//!   #1223, for CPU-bound runs that gain from one shared cache).
//! - `title`: the process is not bound, and a mask of console processors is
//!   translated: each console processor is one host core, taken in the
//!   host's order, and the thread may run on every hardware thread of the
//!   cores its mask names. (The call as it was put the five recording
//!   threads on two cores and a half on Windows, which numbers a core's two
//!   hardware threads next to each other: the other hardware thread of a
//!   recording thread's core busy for 76 to 84% of its running time, kernel
//!   traces.) A host that cannot give each console processor
//!   a core of its own gets no placement.
//! - `free`: nothing is bound and no mask is passed on.
#![allow(non_snake_case)]
// Title code calls this through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};

use crate::modules::files::host;
use crate::{HleModule, hle_export};

// `LARP_RECORD_SIDE`: the recording side's priority and processors.
#[path = "recordside.rs"]
mod recordside;

/// `GROUP_AFFINITY`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

/// Processors the console gives a title, numbered from 0.
const CONSOLE_PROCESSORS: usize = 14;

/// Why the host has no core for each console processor.
#[derive(Clone, Copy)]
enum NoCores {
    /// The host would not describe its cores.
    NotTold,
    /// Its processors are in more than one group: a thread's mask names
    /// processors of one group only.
    Groups,
    /// It has this many cores of its fastest kind, fewer than the console
    /// has processors.
    Few(usize),
}

/// The host's cores of its fastest kind in the host's order, as the mask of
/// each core's processors: the first [`CONSOLE_PROCESSORS`] of them, one
/// for each console processor.
fn cores() -> &'static Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    static CORES: OnceLock<Result<[u64; CONSOLE_PROCESSORS], NoCores>> = OnceLock::new();
    CORES.get_or_init(|| {
        let cores = host_cores();
        match &cores {
            Ok(cores) => tracing::info!(
                "thread placement: a console processor is a host core; console processors 0 to {} are the host's \
                 processors {}",
                CONSOLE_PROCESSORS - 1,
                cores.iter().map(|&core| listed(core)).collect::<Vec<_>>().join(", ")
            ),
            Err(why) => tracing::info!(
                "thread placement: the host has no core for each of the console's {CONSOLE_PROCESSORS} processors \
                 ({}); the title's placement of its threads is not passed on",
                match why {
                    NoCores::NotTold => "it would not describe its cores".to_owned(),
                    NoCores::Groups => "its processors are in more than one group".to_owned(),
                    NoCores::Few(cores) => format!("it has {cores} cores of its fastest kind"),
                }
            ),
        }
        cores
    })
}

/// `RelationProcessorCore`.
const CORE: u32 = 0;
/// `RelationCache`.
const CACHE: u32 = 2;

/// The host's description of itself by `relation`
/// (`GetLogicalProcessorInformationEx`): of each entry, its bytes.
fn described(relation: u32) -> Option<Vec<Vec<u8>>> {
    let describe = host!("kernel32.dll", "GetLogicalProcessorInformationEx": extern "system" fn(u32, *mut u8, *mut u32) -> i32);
    let mut len = 0u32;
    describe(relation, std::ptr::null_mut(), &mut len);
    // (In 8-byte words: the entries hold 8-byte masks.)
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    if len == 0 || describe(relation, words.as_mut_ptr().cast(), &mut len) == 0 {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(len as usize).collect();
    let mut entries = Vec::new();
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let size = word(&bytes, at + 4, 4) as usize;
        if size < 8 || at + size > bytes.len() {
            return None;
        }
        if word(&bytes, at, 4) as u32 == relation {
            entries.push(bytes[at..at + size].to_vec());
        }
        at += size;
    }
    Some(entries)
}

/// The `n` bytes of `bytes` at `at` as a number.
fn word(bytes: &[u8], at: usize, n: usize) -> u64 {
    bytes[at..at + n].iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b))
}

/// The host's cores: of each, its efficiency class and its processors.
fn classed_cores() -> Result<Vec<(u8, u64)>, NoCores> {
    /// A `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` of a core with one group:
    /// relationship and size, flags, efficiency class, 20 reserved bytes,
    /// the group count at 30, the group's mask at 32 and its number at 40.
    const ENTRY: usize = 48;
    let mut found = Vec::new();
    for entry in described(CORE).ok_or(NoCores::NotTold)? {
        if entry.len() < ENTRY {
            return Err(NoCores::NotTold);
        }
        if word(&entry, 30, 2) != 1 || word(&entry, 40, 2) != 0 {
            return Err(NoCores::Groups);
        }
        found.push((entry[9], word(&entry, 32, 8)));
    }
    Ok(found)
}

/// The processors under the largest L3 cache(s), restricted to the fastest core class.
///
/// On symmetric multi-CCD CPUs the equally sized L3 domains are unioned (the
/// cores are all alike), unless `one_domain` (`LARP_CORES=ccd`): then the
/// lowest-numbered domain is picked when it can provide all console
/// processors; otherwise the union is kept.
fn largest_cache_mask(caches: &[(u64, u64)], fast: u64, one_domain: bool) -> u64 {
    let largest = caches
        .iter()
        .filter(|(_, mask)| *mask & fast != 0)
        .map(|(size, _)| *size)
        .max();
    let Some(largest) = largest else {
        return 0;
    };
    let mut masks: Vec<u64> = caches
        .iter()
        .filter(|(size, mask)| *size == largest && *mask & fast != 0)
        .map(|(_, mask)| *mask & fast)
        .collect();
    masks.sort_unstable();
    masks.dedup();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if one_domain
        && masks.len() > 1
        && let Some(mask) = masks
            .iter()
            .copied()
            .find(|mask| mask.count_ones() >= CONSOLE_PROCESSORS as u32)
    {
        return mask;
    }
    masks.into_iter().fold(0, |all, mask| all | mask)
}
/// The host's better cores, as a mask of their processors: of its cores of
/// the fastest class, those under the largest third-level cache where cache
/// sizes differ (or, with `LARP_CORES=ccd`, one sufficiently large domain
/// when equal-sized L3 caches span multiple CCDs); otherwise all of that class. `None` where the host
/// does not describe its cores or has several processor groups.
fn better() -> Option<u64> {
    /// A cache's entry: its level at 8, its size at 12, its processors'
    /// mask at 40 and their group at 48.
    const ENTRY: usize = 56;
    let cores = classed_cores().ok()?;
    let fastest = cores.iter().map(|core| core.0).max()?;
    let fast = cores.iter().filter(|core| core.0 == fastest).fold(0, |all, core| all | core.1);
    // (size, the processors under it) of each third-level cache over them.
    let caches: Vec<(u64, u64)> = described(CACHE)
        .unwrap_or_default()
        .iter()
        .filter(|entry| entry.len() >= ENTRY && entry[8] == 3 && word(entry, 48, 2) == 0)
        .map(|entry| (word(entry, 12, 4), word(entry, 40, 8)))
        .filter(|cache| cache.1 & fast != 0)
        .collect();
    let under = largest_cache_mask(&caches, fast, mode() == Mode::Ccd);
    Some(if under & fast != 0 { under & fast } else { fast })
}

/// What `LARP_CORES` asks for (the module's text).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Fast,
    /// `fast`, with one CCD picked on a symmetric multi-CCD CPU.
    Ccd,
    Title,
    Free,
}

/// The mode, read when first asked ([`start`]).
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var_os("LARP_CORES").as_deref());
        if mode == Mode::Free {
            tracing::info!("thread placement: LARP_CORES=free; nothing is bound");
        }
        mode
    })
}

/// `LARP_CORES` (`fast`, `title` or `free`), as [`larp_core::switch::word`]
/// reads it: anything else is [`Mode::Fast`].
fn parse_mode(value: Option<&std::ffi::OsStr>) -> Mode {
    match larp_core::switch::word_in("LARP_CORES", value, &["fast", "ccd", "title", "free"]) {
        Some("ccd") => Mode::Ccd,
        Some("title") => Mode::Title,
        Some("free") => Mode::Free,
        _ => Mode::Fast,
    }
}

/// Reads the mode and, in [`Mode::Fast`], which processors threads are
/// bound to, and has the layer's frame threads bound as they start. Called
/// once, before any title code runs.
pub fn start() {
    if bound_to().is_some() {
        larp_gpu::on_frame_thread(frame_thread);
        #[cfg(feature = "diagnostics")]
        larp_gpu::on_report(report);
    } else if recordside::on() {
        // (Sorted and counted; nothing is bound.)
        larp_gpu::on_frame_thread(frame_thread);
    }
    recordside::start();
    boost_start();
}

/// The processors the title's threads and the layer's frame threads are
/// bound to (the module's text): in [`Mode::Fast`] the host's better cores
/// within the process's processors, where they are fewer than those;
/// otherwise none, and nothing is bound.
fn bound_to() -> Option<usize> {
    static BOUND: OnceLock<Option<usize>> = OnceLock::new();
    *BOUND.get_or_init(|| if matches!(mode(), Mode::Fast | Mode::Ccd) { chosen() } else { None })
}

fn chosen() -> Option<usize> {
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
    let (mut allowed, mut system) = (0usize, 0usize);
    if get(process, &mut allowed, &mut system) == 0 {
        tracing::warn!("thread placement: the host would not say the process's processors; nothing is bound");
        return None;
    }
    let Some(better) = better() else {
        tracing::info!("thread placement: the host does not describe its cores in one group; nothing is bound");
        return None;
    };
    // (Inside what the process was started with.)
    let wanted = better & allowed as u64;
    if wanted == 0 || wanted == allowed as u64 {
        tracing::info!(
            processors = listed(allowed as u64),
            "thread placement: the host's cores are all alike to the process; nothing is bound"
        );
        return None;
    }
    tracing::info!(
        bound = listed(wanted),
        free = listed(allowed as u64),
        "thread placement: the title's threads and the layer's frame threads are bound to the host's better cores \
         as each starts; every other thread (pipeline compiles, the layer's writers, storage and XMA, the host \
         libraries' threads) runs on all of the process's processors"
    );
    Some(wanted as usize)
}

/// Whose a bound thread is: the title's, the layer's frame threads, or (a
/// third side) either's bound by class under `LARP_RECORD_SIDE=1`'s
/// reserve ([`recordside`]).
#[derive(Clone, Copy)]
enum Side {
    Title,
    Layer,
    Record,
}

/// Threads bound so far: the title's, the layer's frame threads, those
/// bound by class (the record side's reserve); and binds the host refused.
static BOUND_THREADS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Binds `thread` to [`bound_to`]'s processors, if any.
fn bind(thread: *mut c_void, side: Side) {
    let Some(mask) = bound_to() else { return };
    bind_mask(thread, side, mask);
}

/// Binds `thread` to `mask`; false where the host refused.
fn bind_mask(thread: *mut c_void, side: Side, mask: usize) -> bool {
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    if set(thread, mask) == 0 {
        if BOUND_THREADS[3].fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                error = %std::io::Error::last_os_error(),
                "thread placement: the host refused to bind a thread; it runs on all of the process's processors"
            );
        }
        return false;
    }
    BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
    true
}

/// Binds `thread` of `class` where `LARP_RECORD_SIDE=1`'s reserve puts it,
/// or, where that does not move it, as [`bind`] does for `side`.
fn bind_class(thread: *mut c_void, side: Side, class: recordside::Class) {
    match recordside::live_mask(class) {
        Some(mask) => {
            if !bind_mask(thread, Side::Record, mask) {
                recordside::bind_refused();
            }
        }
        None => bind(thread, side),
    }
}

fn current_thread() -> *mut c_void {
    host!("kernel32.dll", "GetCurrentThread": extern "system" fn() -> *mut c_void)()
}

/// Binds the calling thread, one that runs title code, where the title's
/// threads run (the module's text), and gives it the console's floating
/// point mode ([`console_float_mode`]). Called first by such a thread.
pub fn title_thread() {
    console_float_mode();
    if recordside::on() {
        // (The first is the title's main thread.)
        recordside::register(current_thread(), recordside::title_thread_class(), 0, false);
    }
    bind(current_thread(), Side::Title);
}

/// MXCSR's flush-to-zero (results) and denormals-are-zero (inputs) bits.
const FTZ_DAZ: u32 = 0x8000 | 0x0040;

/// Whether title threads get [`FTZ_DAZ`]: on unless `LARP_DENORMALS=keep`.
fn flush_denormals() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let keep = std::env::var("LARP_DENORMALS").is_ok_and(|v| v.trim().eq_ignore_ascii_case("keep"));
        tracing::info!(
            flush = !keep,
            "title threads: denormal floats flushed to zero as on the console (LARP_DENORMALS=keep turns it off)"
        );
        !keep
    })
}

/// Sets flush-to-zero and denormals-are-zero on the calling thread, as the
/// console runs title code. A Windows thread starts with both off, and the
/// title's audio (reverb tails, filters and voices fading out) then decays
/// into denormal floats, which the processor handles 10 to 100 times
/// slower: the more tails a session has left decaying, the more CPU the
/// mixer needs, until it misses its 5 ms blocks and the sound crackles
/// (after 20 to 30 minutes of play, the CPU time rising all the while).
pub fn console_float_mode() {
    if !flush_denormals() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let mut csr = 0u32;
        // SAFETY: reads and writes this thread's SSE control word; only the
        // two denormal bits change.
        unsafe {
            std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut csr, options(nostack));
            csr |= FTZ_DAZ;
            std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const csr, options(nostack));
        }
    }
}

/// A title thread's start routine and its parameter, for [`title_start`].
struct Start {
    start: extern "system" fn(*mut c_void) -> u32,
    parameter: *mut c_void,
}

/// Where a title image's new thread starts: the console's floating point
/// mode first, then the title's own start routine.
extern "system" fn title_start(start: *mut c_void) -> u32 {
    // SAFETY: made by `CreateThread` below with `Box::into_raw`, for this
    // thread alone.
    let Start { start, parameter } = *unsafe { Box::from_raw(start.cast::<Start>()) };
    console_float_mode();
    start(parameter)
}

/// [`title_thread`] for a thread of the layer's that does a frame's work
/// (`larp_gpu::on_frame_thread`).
fn frame_thread() {
    if recordside::on() {
        let class = recordside::frame_thread_class();
        recordside::register(current_thread(), class, 0, false);
        bind_class(current_thread(), Side::Layer, class);
        return;
    }
    bind(current_thread(), Side::Layer);
}
/// The processors `LARP_RECORD_SIDE=1`'s reserve keeps for the record side,
/// while it is live (the XMA decoder's line in `audio` says how often the
/// decoder ran on them); `None` otherwise.
pub fn record_reserve_mask() -> Option<usize> {
    recordside::live_mask(recordside::Class::Render)
}

/// What `LARP_BULK_CORES` asks for, for the layer's bulk workers (storage
/// decode here; the pipeline makers and the blob writer in `larp-gpu`, which
/// applies the same rule to itself): off (unset, the default); `report`,
/// the mask is said and nothing bound; `1`, each worker binds itself to
/// the slow cores as it starts; `after_warm`, as `1` but only once the
/// pipeline warm at the menu is over, so a cold start keeps every core.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum BulkMode {
    Off,
    Report,
    On,
    AfterWarm,
}

/// The bulk mode (`LARP_BULK_CORES`), read once.
pub fn bulk_mode() -> BulkMode {
    static MODE: OnceLock<BulkMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LARP_BULK_CORES").as_deref().map(str::trim) {
        Err(_) | Ok("") | Ok("0") => BulkMode::Off,
        Ok("report") => BulkMode::Report,
        Ok("1") => BulkMode::On,
        Ok("after_warm") => BulkMode::AfterWarm,
        Ok(other) => {
            tracing::warn!("bulk cores: LARP_BULK_CORES={other} is none of report, 1 and after_warm; off");
            BulkMode::Off
        }
    })
}

/// The slow cores of a hybrid host, as a mask within the process's
/// processors: its cores of every efficiency class but the fastest
/// ([`classed_cores`]). `None` on a host whose cores are all of one class
/// (no hybrid: nothing is bound), that does not describe them in one group,
/// or where that leaves no processor.
pub fn slow_cores() -> Option<usize> {
    static SLOW: OnceLock<Option<usize>> = OnceLock::new();
    *SLOW.get_or_init(|| {
        let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
        let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
        let (mut allowed, mut system) = (0usize, 0usize);
        if get(process, &mut allowed, &mut system) == 0 {
            return None;
        }
        let cores = classed_cores().ok()?;
        let fastest = cores.iter().map(|core| core.0).max()?;
        if cores.iter().all(|core| core.0 == fastest) {
            return None;
        }
        let slow = cores.iter().filter(|core| core.0 != fastest).fold(0u64, |all, core| all | core.1) & allowed as u64;
        (slow != 0 && slow != allowed as u64).then_some(slow as usize)
    })
}

/// Whether the pipeline warm at the menu is over: the title was held for
/// it (`larp_gpu::pipeline::holding_input`) and is no longer. Only a
/// caller that asks while the hold lasts sees it begin.
fn warm_over() -> bool {
    static SEEN_HOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if larp_gpu::pipeline::holding_input() {
        SEEN_HOLD.store(true, Relaxed);
        return false;
    }
    SEEN_HOLD.load(Relaxed)
}

/// Says a bulk pool's start, once per pool: its threads and the mask its
/// workers bind to (or would, in `report`).
pub fn bulk_pool(pool: &'static str, threads: usize) {
    let mode = bulk_mode();
    if mode == BulkMode::Off {
        return;
    }
    match slow_cores() {
        Some(mask) => tracing::info!(
            pool,
            threads,
            mode = ?mode,
            mask = format_args!("{mask:#x}"),
            processors = listed(mask as u64),
            "bulk cores (LARP_BULK_CORES): this pool's workers {} to the slow cores",
            if mode == BulkMode::Report { "would be bound (report: nothing bound)" } else { "are bound" }
        ),
        None => tracing::info!(
            pool,
            threads,
            mode = ?mode,
            "bulk cores (LARP_BULK_CORES): the host has no slow cores apart from its fast ones (not hybrid); nothing \
             is bound"
        ),
    }
}

/// Binds the calling bulk worker of `pool` to [`slow_cores`] by
/// [`bulk_mode`]: called by the worker as it starts, and before each job
/// (cheap once bound or when nothing is to be bound), so that `after_warm`
/// binds it at its first job after the warm. Says the first bind of each
/// pool with the mask the host had before.
pub fn bulk_thread(pool: &'static str) {
    thread_local! {
        static DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if DONE.get() {
        return;
    }
    let mode = bulk_mode();
    let Some(mask) = slow_cores().filter(|_| matches!(mode, BulkMode::On | BulkMode::AfterWarm)) else {
        DONE.set(true);
        return;
    };
    if mode == BulkMode::AfterWarm && !warm_over() {
        return;
    }
    DONE.set(true);
    static BULK_BOUND: AtomicU64 = AtomicU64::new(0);
    static BULK_REFUSED: AtomicU64 = AtomicU64::new(0);
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    let before = set(current_thread(), mask);
    if before == 0 {
        if BULK_REFUSED.fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                pool,
                error = %std::io::Error::last_os_error(),
                "bulk cores: the host refused to bind a worker; it runs on all of the process's processors"
            );
        }
        return;
    }
    let n = BULK_BOUND.fetch_add(1, Relaxed) + 1;
    static SAID: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.contains(&pool) {
        said.push(pool);
        tracing::info!(
            pool,
            before = listed(before as u64),
            now = listed(mask as u64),
            bulk_threads_bound_so_far = n,
            "bulk cores: a worker of this pool is bound to the slow cores (the first of the pool)"
        );
    }
}


/// The report's line, when threads were bound since the last one.
#[cfg(feature = "diagnostics")]
fn report() {
    static SAID: Mutex<[u64; 4]> = Mutex::new([0; 4]);
    let now: [u64; 4] = std::array::from_fn(|i| BOUND_THREADS[i].load(Relaxed));
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if *said == now {
        return;
    }
    *said = now;
    tracing::debug!(
        "thread placement: bound to the better cores so far: {} title threads, {} of the layer's frame threads, {} \
         by class (LARP_RECORD_SIDE reserve); {} binds refused",
        now[0],
        now[1],
        now[2],
        now[3]
    );
}

/// `CREATE_SUSPENDED`.
const CREATE_SUSPENDED: u32 = 4;

/// A title image's new thread, bound where the title's threads run (the
/// module's text) before it runs: created suspended, bound, then let go
/// unless the title asked for it suspended.
pub extern "system" fn CreateThread(
    attributes: *const c_void,
    stack: usize,
    start: *const c_void,
    parameter: *mut c_void,
    flags: u32,
    id: *mut u32,
) -> *mut c_void {
    let create = host!("kernel32.dll", "CreateThread": extern "system" fn(*const c_void, usize, *const c_void, *mut c_void, u32, *mut u32) -> *mut c_void);
    // (cnf-extras, `LARP_RECORD_SIDE`) The thread's class, by the title's own
    // start and parameter: before they are wrapped below.
    let sorted = recordside::on().then(|| recordside::title_class(start as usize, parameter as usize));
    // The title's start routine behind ours, which sets the console's
    // floating point mode first ([`title_start`]).
    let (start, parameter, wrapped) = if !start.is_null() && flush_denormals() {
        // SAFETY: the title passes a thread start routine.
        let routine = unsafe { std::mem::transmute::<*const c_void, extern "system" fn(*mut c_void) -> u32>(start) };
        let wrapped = Box::into_raw(Box::new(Start { start: routine, parameter }));
        (title_start as *const c_void, wrapped.cast::<c_void>(), Some(wrapped))
    } else {
        (start, parameter, None)
    };
    let free_if_not_made = |thread: *mut c_void| {
        if thread.is_null()
            && let Some(wrapped) = wrapped
        {
            // SAFETY: no thread was made to take it.
            drop(unsafe { Box::from_raw(wrapped) });
        }
        thread
    };
    if bound_to().is_none() && sorted.is_none() {
        return free_if_not_made(create(attributes, stack, start, parameter, flags, id));
    }
    let thread = free_if_not_made(create(attributes, stack, start, parameter, flags | CREATE_SUSPENDED, id));
    if thread.is_null() {
        return thread;
    }
    match sorted {
        Some((class, detail)) => {
            // (Before it runs: its priority under `1` too.)
            recordside::register(thread, class, detail, true);
            recordside::created(thread, class);
            bind_class(thread, Side::Title, class);
        }
        None => bind(thread, Side::Title),
    }
    if flags & CREATE_SUSPENDED == 0 {
        host!("kernel32.dll", "ResumeThread": extern "system" fn(*mut c_void) -> u32)(thread);
    }
    thread
}

/// A title image's mask for a thread: in [`Mode::Fast`] not passed on (the
/// module's text; the answer is the mask the thread is taken to have, the
/// better cores); in the other modes the host's call as it is.
pub extern "system" fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize {
    static SAID: std::sync::Once = std::sync::Once::new();
    if recordside::on() {
        recordside::title_affinity(thread);
    }
    match bound_to() {
        Some(bound) => {
            SAID.call_once(|| {
                tracing::debug!(
                    asked = listed(mask as u64),
                    "thread placement: a title image places a thread with SetThreadAffinityMask; not passed on"
                )
            });
            bound
        }
        None => host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize)(thread, mask),
    }
}

fn host_cores() -> Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    // (efficiency class, the core's processors)
    let found = classed_cores()?;
    // On a host with two kinds of core, the faster kind (the higher class).
    let fastest = found.iter().map(|core| core.0).max().ok_or(NoCores::NotTold)?;
    let mut masks: Vec<u64> = found.iter().filter(|core| core.0 == fastest && core.1 != 0).map(|core| core.1).collect();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if masks.len() < CONSOLE_PROCESSORS {
        return Err(NoCores::Few(masks.len()));
    }
    Ok(std::array::from_fn(|k| masks[k]))
}

/// The processors of `mask` as text: "8-12", "0-7, 13".
fn listed(mask: u64) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut n = 0;
    while n < 64 {
        if mask >> n & 1 == 0 {
            n += 1;
            continue;
        }
        let first = n;
        while n < 64 && mask >> n & 1 == 1 {
            n += 1;
        }
        out.push(if n - 1 == first { format!("{first}") } else { format!("{first}-{}", n - 1) });
    }
    out.join(", ")
}

/// What the layer does with a mask the title places a thread with, in
/// [`Mode::Title`].
enum Placed {
    /// A mask of console processors: these host processors.
    Host(u64),
    /// A mask of console processors on a host with no core for each: the
    /// thread is not placed.
    Dropped,
    /// Not console processors (no processor, or one past the console's:
    /// the title's mask of "all", which it makes from the host's own
    /// count): to the host as it is.
    AsItIs,
}

fn placed(mask: u64) -> Placed {
    if mask == 0 || mask >> CONSOLE_PROCESSORS != 0 {
        return Placed::AsItIs;
    }
    match cores() {
        Ok(cores) => Placed::Host(
            (0..CONSOLE_PROCESSORS).filter(|k| mask >> k & 1 == 1).fold(0, |host, k| host | cores[k]),
        ),
        Err(_) => Placed::Dropped,
    }
}

/// Says each mask of console processors the title places threads with once,
/// with what became of it.
fn said(mask: u64, host: Option<u64>, done: bool) {
    static SAID: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.contains(&mask) {
        return;
    }
    said.push(mask);
    match host {
        Some(host) => tracing::debug!(
            console = listed(mask),
            host = listed(host),
            accepted = done,
            "thread placement: the title places a thread on console processors; it runs on the host's"
        ),
        None => tracing::debug!(console = listed(mask), "thread placement: the title places a thread on console processors; not passed on"),
    }
}

/// The title's placement of a thread: not passed on, or translated from the
/// console's processors to the host's, by the mode (the module's text).
pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    affinity: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    let set = host!("kernel32.dll", "SetThreadGroupAffinity": extern "system" fn(*mut c_void, *const GroupAffinity, *mut GroupAffinity) -> i32);
    if recordside::on() {
        recordside::title_affinity(thread);
    }
    if affinity.is_null() {
        return set(thread, affinity, previous);
    }
    // SAFETY: the title passes a `GROUP_AFFINITY`.
    let asked = unsafe { affinity.read_unaligned() };
    let placed = if mode() == Mode::Title { placed(asked.mask as u64) } else { Placed::Dropped };
    match placed {
        Placed::AsItIs => set(thread, affinity, previous),
        Placed::Host(mask) => {
            // (The group as the title has it: it reads the thread's own
            // first, and the cores are all of group 0.)
            let host = GroupAffinity { mask: mask as usize, ..asked };
            let done = set(thread, &host, previous);
            said(asked.mask as u64, Some(mask), done != 0);
            done
        }
        Placed::Dropped => {
            said(asked.mask as u64, None, true);
            if previous.is_null() {
                return 1;
            }
            // What the thread has, as the call would have told it.
            let get = host!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32);
            get(thread, previous)
        }
    }
}

/// A title image's priority for a thread: the host's call as it is, unless
/// `LARP_RECORD_SIDE` is set, which counts it by the thread's class and,
/// under `1`'s `priority`, holds the render and recording threads at their
/// mapped level ([`recordside`]).
pub extern "system" fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32 {
    let priority = if title_prio_clamp() { clamped_title_priority(priority) } else { priority };
    if !recordside::on() {
        return host!("kernel32.dll", "SetThreadPriority": extern "system" fn(*mut c_void, i32) -> i32)(thread, priority);
    }
    recordside::title_priority(thread, priority)
}

/// `LARP_TITLE_PRIO_CLAMP=1` (opt-in, default off): the priority the title
/// asks for one of its threads is held at above normal at most; time
/// critical (15) and the background mode calls pass as asked. Threads the
/// title lifts to highest can crowd out the ones it waits for (priority
/// inversion; frames over 50 ms 13-28% to 2% on a 6-core host). The layer's
/// own raise of the render and recording threads (`LARP_RECORD_SIDE`'s
/// `priority`) still applies after it. [Androtim/MiniXS b33d725
/// (`LARP_TITLE_PRIORITY_MAX`), by way of ByBogdy/victory-bogdy V1.6
/// `BOGDY_TITLE_PRIO_CLAMP`; GPL-3.0-or-later.]
fn title_prio_clamp() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = title_prio_clamp_from(std::env::var("LARP_TITLE_PRIO_CLAMP").ok().as_deref());
        if on {
            tracing::info!("thread priority: LARP_TITLE_PRIO_CLAMP on; the title's threads at above normal at most");
        }
        on
    })
}

fn title_prio_clamp_from(asked: Option<&str>) -> bool {
    matches!(asked.map(str::trim), Some("1" | "on" | "true"))
}

/// `priority` held at above normal (1) at most; time critical (15) and the
/// background mode begin/end (0x10000, 0x20000) kept.
fn clamped_title_priority(priority: i32) -> i32 {
    const ABOVE_NORMAL: i32 = 1;
    const TIME_CRITICAL: i32 = 15;
    match priority {
        TIME_CRITICAL | 0x10000 | 0x20000 => priority,
        _ => priority.min(ABOVE_NORMAL),
    }
}

/// What `LARP_PRIORITY_BOOST` asks for about the title's
/// `SetProcessPriorityBoost` (the title turns the host's wake boost off for
/// the whole process at its start, 0x1421b5cf7, so the layer's threads lose
/// it too): unset/`0`, passed on as asked; `report`, counted and said, passed
/// on as asked; `keep`, a call asking to turn the boost off is answered done
/// and not passed on (counted), so the boost stays on as on any Windows
/// process; a call asking it on is passed on.
#[derive(Clone, Copy, PartialEq)]
enum Boost {
    Off,
    Report,
    Keep,
}

fn boost_mode() -> Boost {
    static MODE: OnceLock<Boost> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LARP_PRIORITY_BOOST").as_deref().map(str::trim) {
        Err(_) | Ok("") | Ok("0") => Boost::Off,
        Ok("report") => Boost::Report,
        Ok("keep") => Boost::Keep,
        Ok(other) => {
            tracing::warn!("priority boost: LARP_PRIORITY_BOOST={other} is neither report nor keep; off");
            Boost::Off
        }
    })
}

fn boost_text() -> &'static str {
    match boost_mode() {
        Boost::Off => "unset",
        Boost::Report => "report",
        Boost::Keep => "keep",
    }
}

/// The title's `SetProcessPriorityBoost` calls: all, those asking the boost
/// off, those not passed on.
static BOOST_CALLS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// What the title last asked: 0 nothing, 1 the boost on, 2 off.
static BOOST_ASKED: AtomicU64 = AtomicU64::new(0);

/// Whether the title's calls, as the layer passes them on, leave the
/// process's boost off (the record-side cycle's arms other than boost
/// restore this).
fn boost_disabled_as_passed() -> bool {
    BOOST_ASKED.load(Relaxed) == 2 && boost_mode() != Boost::Keep
}

/// Sets this process's wake boost off (`disable` 1) or on (0) with the host's
/// call on the layer's own process handle; whether it was taken (read back).
fn set_boost(disable: i32) -> bool {
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let set = host!("kernel32.dll", "SetProcessPriorityBoost": extern "system" fn(*mut c_void, i32) -> i32);
    set(process, disable) != 0 && boost_now() == Some(disable != 0)
}

/// Whether this process's wake boost is off now (`None`: not told).
fn boost_now() -> Option<bool> {
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let get = host!("kernel32.dll", "GetProcessPriorityBoost": extern "system" fn(*mut c_void, *mut i32) -> i32);
    let mut disabled = 0i32;
    (get(process, &mut disabled) != 0).then_some(disabled != 0)
}

fn boost_now_text() -> &'static str {
    match boost_now() {
        Some(true) => "off",
        Some(false) => "on",
        None => "not told",
    }
}

/// The title's `SetProcessPriorityBoost` ([`Boost`]; under the record-side
/// cycle's boost arm a call asking the boost off is held as under `keep`).
pub extern "system" fn SetProcessPriorityBoost(process: *mut c_void, disable: i32) -> i32 {
    let set = host!("kernel32.dll", "SetProcessPriorityBoost": extern "system" fn(*mut c_void, i32) -> i32);
    let mode = boost_mode();
    if mode == Boost::Off && !recordside::boost_cycle() {
        return set(process, disable);
    }
    BOOST_CALLS[0].fetch_add(1, Relaxed);
    if disable != 0 {
        BOOST_CALLS[1].fetch_add(1, Relaxed);
    }
    BOOST_ASKED.store(if disable != 0 { 2 } else { 1 }, Relaxed);
    let own = {
        let id = host!("kernel32.dll", "GetProcessId": extern "system" fn(*mut c_void) -> u32)(process);
        id != 0 && id == host!("kernel32.dll", "GetCurrentProcessId": extern "system" fn() -> u32)()
    };
    let arm = recordside::boost_arm_now();
    if disable != 0 && (mode == Boost::Keep || arm) {
        BOOST_CALLS[2].fetch_add(1, Relaxed);
        if arm {
            recordside::boost_call_held();
        }
        tracing::info!(
            disable,
            own_process = own,
            calls = BOOST_CALLS[0].load(Relaxed),
            boost_now = boost_now_text(),
            "priority boost (LARP_PRIORITY_BOOST={}{}): the title's SetProcessPriorityBoost asks the wake boost off; \
             answered done, not passed on",
            boost_text(),
            if arm { ", the record-side cycle's boost arm" } else { "" }
        );
        return 1;
    }
    let done = set(process, disable);
    tracing::info!(
        disable,
        own_process = own,
        done,
        calls = BOOST_CALLS[0].load(Relaxed),
        boost_now = boost_now_text(),
        "priority boost (LARP_PRIORITY_BOOST={}): the title's SetProcessPriorityBoost, passed on as asked",
        boost_text()
    );
    done
}

/// Says `LARP_PRIORITY_BOOST`'s mode and has its line said at exit.
fn boost_start() {
    if boost_mode() == Boost::Off {
        return;
    }
    tracing::info!(
        "priority boost (LARP_PRIORITY_BOOST={}): {}; the process's wake boost is {} now; a line at each of the title's \
         calls and at exit",
        boost_text(),
        if boost_mode() == Boost::Keep {
            "the title's calls asking the wake boost off are answered done and not passed on"
        } else {
            "the title's calls are counted and passed on as asked"
        },
        boost_now_text()
    );
    unsafe extern "C" {
        fn atexit(f: extern "C" fn()) -> i32;
    }
    extern "C" fn at_crt_exit() {
        let _ = std::panic::catch_unwind(|| {
            tracing::info!(
                "priority boost (LARP_PRIORITY_BOOST={}, at exit): the title's SetProcessPriorityBoost calls {}, asking \
                 the boost off {}, not passed on {}; the process's wake boost is {} now",
                boost_text(),
                BOOST_CALLS[0].load(Relaxed),
                BOOST_CALLS[1].load(Relaxed),
                BOOST_CALLS[2].load(Relaxed),
                boost_now_text()
            )
        });
    }
    // SAFETY: registers a function of ours with the C runtime.
    unsafe { atexit(at_crt_exit) };
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "placement",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-processtopology-*",
            "api-ms-win-core-processthreads-*",
        ],
        exports: vec![
            hle_export!(SetThreadGroupAffinity),
            hle_export!(SetThreadAffinityMask),
            hle_export!(CreateThread),
            hle_export!(SetThreadPriority),
            hle_export!(SetProcessPriorityBoost),
        ],
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    fn mxcsr() -> u32 {
        let mut csr = 0u32;
        // SAFETY: reads this thread's SSE control word.
        unsafe { std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut csr, options(nostack)) };
        csr
    }

    extern "system" fn report(out: *mut c_void) -> u32 {
        // A denormal times one: kept with the bits off, zero with them on.
        let tiny = std::hint::black_box(f32::from_bits(1));
        // SAFETY: the test passes a `[u32; 2]` that outlives the thread.
        unsafe { out.cast::<[u32; 2]>().write([mxcsr(), (tiny * std::hint::black_box(1.0f32)).to_bits()]) };
        7
    }

    /// A title thread starts with denormals flushed, and its own routine
    /// gets its parameter and gives its exit code.
    #[test]
    fn title_threads_flush_denormals() {
        let mut seen = [0u32; 2];
        let thread = CreateThread(
            std::ptr::null(),
            0,
            report as *const c_void,
            (&raw mut seen).cast(),
            0,
            std::ptr::null_mut(),
        );
        assert!(!thread.is_null());
        let wait = host!("kernel32.dll", "WaitForSingleObject": extern "system" fn(*mut c_void, u32) -> u32);
        let code = host!("kernel32.dll", "GetExitCodeThread": extern "system" fn(*mut c_void, *mut u32) -> i32);
        assert_eq!(wait(thread, 10_000), 0);
        let mut exit = 0;
        assert!(code(thread, &mut exit) != 0);
        assert_eq!(exit, 7);
        assert_eq!(seen[0] & FTZ_DAZ, FTZ_DAZ, "mxcsr {:#x}", seen[0]);
        assert_eq!(seen[1], 0, "the denormal was kept");
        host!("kernel32.dll", "CloseHandle": extern "system" fn(*mut c_void) -> i32)(thread);
    }
}

#[cfg(test)]
mod mode_and_l3_tests {
    use super::{CONSOLE_PROCESSORS, Mode, largest_cache_mask, parse_mode};
    use std::ffi::OsStr;

    #[test]
    fn cores_mode_reads_each_word_whatever_its_case() {
        let mode = |v: &str| parse_mode(Some(OsStr::new(v)));
        assert_eq!(parse_mode(None), Mode::Fast, "unset");
        assert_eq!(mode("fast"), Mode::Fast);
        assert_eq!(mode("title"), Mode::Title);
        assert_eq!(mode("free"), Mode::Free);
        assert_eq!(mode("FREE"), Mode::Free);
        assert_eq!(mode(" Title\r"), Mode::Title);
    }

    #[test]
    fn cores_mode_reads_empty_and_other_values_as_fast() {
        let mode = |v: &str| parse_mode(Some(OsStr::new(v)));
        for value in ["", " ", "fre", "freely", "1"] {
            assert_eq!(mode(value), Mode::Fast, "{value:?}");
        }
    }

    /// A 5950X / 7950X / 9950X: two CCDs of 8 cores (16 processors) under
    /// two 32 MiB caches.
    const FIRST: u64 = 0xffff;
    const SECOND: u64 = 0xffff_0000;

    #[test]
    fn symmetric_l3_domains_are_all_alike_by_default() {
        // #1802: binding the title to one CCD gave more long frames.
        assert_eq!(
            largest_cache_mask(&[(32, SECOND), (32, FIRST)], FIRST | SECOND, false),
            FIRST | SECOND
        );
    }

    #[test]
    fn symmetric_l3_domains_choose_one_console_sized_domain_with_ccd() {
        assert_eq!(
            largest_cache_mask(&[(32, SECOND), (32, FIRST)], FIRST | SECOND, true),
            FIRST
        );
    }

    #[test]
    fn symmetric_l3_domains_smaller_than_console_keep_the_union() {
        let first = 0x0fff;
        let second = 0x0fff_0000;
        for one_domain in [false, true] {
            assert_eq!(
                largest_cache_mask(&[(32, first), (32, second)], first | second, one_domain),
                first | second
            );
        }
    }

    #[test]
    fn symmetric_l3_tie_uses_the_exact_console_processor_threshold() {
        let fourteen = (1u64 << CONSOLE_PROCESSORS) - 1;
        let second_fourteen = fourteen << 16;
        assert_eq!(
            largest_cache_mask(&[(32, second_fourteen), (32, fourteen)], fourteen | second_fourteen, true),
            fourteen
        );

        let thirteen = (1u64 << (CONSOLE_PROCESSORS - 1)) - 1;
        let second_thirteen = thirteen << 16;
        assert_eq!(
            largest_cache_mask(&[(32, second_thirteen), (32, thirteen)], thirteen | second_thirteen, true),
            thirteen | second_thirteen
        );
    }

    #[test]
    fn unequal_l3_sizes_keep_the_largest_domain() {
        // An X3D part: the stacked-cache CCD, in either mode.
        for one_domain in [false, true] {
            assert_eq!(
                largest_cache_mask(&[(32, FIRST), (96, SECOND)], FIRST | SECOND, one_domain),
                SECOND
            );
        }
    }

    #[test]
    fn a_single_largest_l3_domain_keeps_existing_selection() {
        let larger_cache = 0x0fff;
        let smaller_cache = 0xffff_0000;
        for one_domain in [false, true] {
            assert_eq!(
                largest_cache_mask(&[(96, larger_cache), (32, smaller_cache)], larger_cache | smaller_cache, one_domain),
                larger_cache
            );
        }
    }

    #[test]
    fn selected_l3_mask_is_limited_to_the_fastest_class() {
        let first = 0xffff;
        let fastest = 0x00ff;
        assert_eq!(largest_cache_mask(&[(96, first)], fastest, false), fastest);
    }

    #[test]
    fn no_l3_cache_data_returns_an_empty_mask() {
        assert_eq!(largest_cache_mask(&[], u64::MAX, false), 0);
    }
}

#[cfg(test)]
mod title_prio_clamp_tests {
    use super::*;

    #[test]
    fn off_unless_asked() {
        assert!(!title_prio_clamp_from(None));
        assert!(!title_prio_clamp_from(Some("0")));
        assert!(title_prio_clamp_from(Some(" 1 ")));
        assert!(title_prio_clamp_from(Some("on")));
    }

    #[test]
    fn highest_goes_to_above_normal_and_the_rest_pass() {
        assert_eq!(clamped_title_priority(2), 1);
        assert_eq!(clamped_title_priority(1), 1);
        assert_eq!(clamped_title_priority(0), 0);
        assert_eq!(clamped_title_priority(-2), -2);
        assert_eq!(clamped_title_priority(-15), -15);
        assert_eq!(clamped_title_priority(15), 15);
        assert_eq!(clamped_title_priority(0x10000), 0x10000);
        assert_eq!(clamped_title_priority(0x20000), 0x20000);
    }
}
