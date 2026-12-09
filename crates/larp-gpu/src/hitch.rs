//! The hitch line (`LARP_HITCH_MS=<ms>`, off unless set): what the layer's
//! counters did in a frame that took `<ms>` or longer, beside what they do in
//! an ordinary frame.
//!
//! Ported from wizard369op/wizardslop (LARPSLOP 0.5.0), which ported it from its earlier fork's
//! hitch recorder, which split one drive's
//! slow frames into pipelines made in the drive, page-fault storms,
//! texture creation and buffer creation, so each class could be taken on by
//! itself. The frame line and the times between presents say that a frame
//! was long; this says what else happened in it.
//!
//! At every present ([`frame`]) a handful of monotonic counters is read
//! ([`snapshot`]), each frame's changes are kept in a ring of [`RING`]
//! frames, and a frame at or over the threshold is logged at WARN (target
//! `larp_gpu::hitch`) with its changes beside the ring's median of each and
//! the ring's median frame. Timed counters are sums over all threads (four
//! threads waiting 100 ms each show 400 ms). A frame that is long for a
//! reason outside these counters (the title's own work, a load, the driver)
//! shows small changes everywhere, which is an answer too.
//!
//! Cost with the switch set: a dozen relaxed loads, one
//! `K32GetProcessMemoryInfo` and one `GlobalMemoryStatusEx` (together
//! about 10 µs) and a short lock per present, plus two clock reads for each
//! wait our threads note ([`crate::stall::doing`]). Without it: a relaxed
//! add at the counted events (pipeline waits, textures and host lists made)
//! and nothing per frame.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// A counter of ours, added to where its event happens.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum K {
    /// Draws and dispatches that found their pipeline not made, and the
    /// microseconds they waited for it (`pipeline::make::ready`).
    PipelineWaits,
    PipelineWaitUs,
    /// Host objects made (buffers, heaps, allocators, lists) and their bytes (`crate::made::at`).
    Objects,
    ObjectBytes,
    /// Our threads' noted waits (`crate::stall::Doing`), in microseconds.
    WaitCardUs,
    WaitLineUs,
    WaitWideUs,
    WaitPipelineUs,
    MakePipelineUs,
    WaitGuardsUs,
    WaitJournalUs,
    WaitReadingUs,
    WaitChangeUs,
    GuardHandlerUs,
}

const OURS: usize = K::GuardHandlerUs as usize + 1;
static COUNT: [AtomicU64; OURS] = [const { AtomicU64::new(0) }; OURS];

/// What each column is called in the line: ours ([`K`]), then the ones read
/// from elsewhere ([`snapshot`]).
const NAMES: [&str; COLUMNS] = [
    "draws that found their pipeline not made",
    "µs until it was made or they went on",
    "host objects made",
    "their bytes",
    "µs waiting for the card",
    "µs waiting for the line of submissions",
    "µs waiting for refresh jobs",
    "µs waiting for another thread's pipeline",
    "µs making a pipeline on the waiting thread",
    "µs waiting for the guards' lock",
    "µs waiting for the journal's lock",
    "µs reading while a mapping changed",
    "µs changing a mapping while reads ran",
    "µs in guard faults",
    // (Read from elsewhere.)
    "pipelines made or loaded",
    "pipelines made on title threads",
    "draws dropped while their pipeline was made",
    "page faults",
    "private bytes",
    "working set bytes",
];
const COLUMNS: usize = OURS + 6;

/// `n` more of counter `k`.
#[inline]
pub(crate) fn add(k: K, n: u64) {
    COUNT[k as usize].fetch_add(n, Relaxed);
}

/// Adds one to `count` and the microseconds until it is dropped to `us`.
pub(crate) struct Timed {
    count: K,
    us: K,
    since: Instant,
}

impl Timed {
    pub(crate) fn new(count: K, us: K) -> Self {
        Timed { count, us, since: Instant::now() }
    }
}

impl Drop for Timed {
    fn drop(&mut self) {
        add(self.count, 1);
        add(self.us, self.since.elapsed().as_micros() as u64);
    }
}

/// The threshold in milliseconds (`LARP_HITCH_MS`; `None`: off).
fn threshold() -> Option<f32> {
    static AT: OnceLock<Option<f32>> = OnceLock::new();
    *AT.get_or_init(|| {
        let ms = std::env::var("LARP_HITCH_MS").ok()?.trim().parse::<f32>().ok().filter(|&ms| ms > 0.0)?;
        let ms = ms.max(20.0);
        tracing::info!(
            ms,
            "hitch line: a frame at or over this is logged with what the layer did in it (LARP_HITCH_MS)"
        );
        Some(ms)
    })
}

/// Whether the hitch line is on (the waits are timed only then).
#[inline]
pub(crate) fn on() -> bool {
    threshold().is_some()
}

/// The counter a noted wait of kind `what` is timed into (`None`: not
/// timed).
pub(crate) fn wait_counter(what: crate::stall::Doing) -> Option<K> {
    use crate::stall::Doing as D;
    Some(match what {
        D::Nothing | D::Idle => return None,
        D::GuardsLock => K::WaitGuardsUs,
        D::JournalLock => K::WaitJournalUs,
        D::ReadingWait => K::WaitReadingUs,
        D::ChangeWait => K::WaitChangeUs,
        D::Handler => K::GuardHandlerUs,
        D::CardWait => K::WaitCardUs,
        D::LineWait => K::WaitLineUs,
        D::WideWait => K::WaitWideUs,
        D::PipelineWait => K::WaitPipelineUs,
        D::PipelineMake => K::MakePipelineUs,
    })
}

/// Frames kept: ten seconds at 60 frames a second, twenty at 30.
const RING: usize = 600;
/// Frames before the ring is a baseline.
const LEAST: usize = 30;

#[derive(Clone, Copy)]
struct Frame {
    ms: f32,
    values: [u64; COLUMNS],
}

struct State {
    last: [u64; COLUMNS],
    ring: VecDeque<Frame>,
    /// Frames logged, and frames at or over the threshold.
    said: u64,
    over: u64,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// The process's page faults, working set and private bytes
/// (`K32GetProcessMemoryInfo`).
fn memory() -> (u64, u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (u64::from(c.PageFaultCount), c.WorkingSetSize as u64, c.PagefileUsage as u64)
}

/// The PC's free physical memory in bytes (`GlobalMemoryStatusEx`).
fn free_physical() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: a sized structure of our own.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return 0;
    }
    m.ullAvailPhys
}

/// The counters now. The last two (private bytes, working set) are levels;
/// their change from the frame before is what a frame shows.
fn snapshot() -> [u64; COLUMNS] {
    let (faults, working, private) = memory();
    let [made, here, skipped] = crate::pipeline::make::hitch_counts();
    let mut all = [0; COLUMNS];
    for (a, c) in all.iter_mut().zip(&COUNT) {
        *a = c.load(Relaxed);
    }
    all[OURS..].copy_from_slice(&[made, here, skipped, faults, private, working]);
    all
}

/// The middle reading (the upper of the two middle ones of an even count).
fn median(values: &mut [u64]) -> u64 {
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
    values[values.len() / 2]
}

/// `LARP_HITCH_STACKS_MS=<ms>` (off unless set; at least 100): while a frame
/// has been in progress that long, every thread's stack is printed to the
/// log (`larp_loader::dump_stacks`, through [`crate::cpusample::alone`]), so a
/// slow frame the counters above cannot explain (the title's own work, its
/// waits, a file read, the driver) shows where each thread stood in it.
/// `LARP_HITCH_STACKS_MAX` dumps a run (default 6), at least
/// [`STACKS_GAP`] apart, none in the first `LARP_HITCH_STACKS_FROM` seconds
/// after the first present (default 60: the world's load is long anyway).
struct StacksAsked {
    ms: u64,
    max: u32,
    from_s: u64,
}

const STACKS_GAP: std::time::Duration = std::time::Duration::from_secs(5);

fn stacks_asked() -> Option<&'static StacksAsked> {
    static ASKED: OnceLock<Option<StacksAsked>> = OnceLock::new();
    ASKED
        .get_or_init(|| {
            let num = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
            let ms = num("LARP_HITCH_STACKS_MS").filter(|&ms| ms > 0)?.max(100);
            let max = num("LARP_HITCH_STACKS_MAX").map_or(6, |n| n.clamp(1, 50) as u32);
            let from_s = num("LARP_HITCH_STACKS_FROM").unwrap_or(60);
            tracing::info!(
                ms,
                max,
                from_s,
                "hitch stacks: every thread's stack is printed while a frame has been in progress this long (LARP_HITCH_STACKS_MS)"
            );
            Some(StacksAsked { ms, max, from_s })
        })
        .as_ref()
}

/// Presents so far, and the time of the last one (µs after [`epoch`]).
static PRESENTS: AtomicU64 = AtomicU64::new(0);
static PRESENT_AT_US: AtomicU64 = AtomicU64::new(0);

fn epoch() -> Instant {
    static AT: OnceLock<Instant> = OnceLock::new();
    *AT.get_or_init(Instant::now)
}

/// Notes a present for the stacks' watcher, and starts it at the first.
fn present_for_stacks() {
    let Some(asked) = stacks_asked() else { return };
    PRESENT_AT_US.store(epoch().elapsed().as_micros() as u64, Relaxed);
    if PRESENTS.fetch_add(1, Relaxed) == 0 {
        let first = epoch().elapsed();
        let spawned = std::thread::Builder::new()
            .name("larp-hitch-stacks".into())
            .spawn(move || watch_for_stacks(asked, first));
        if let Err(e) = spawned {
            tracing::warn!("hitch stacks: the watcher did not start: {e}");
        }
    }
}

/// Looks every 10 ms whether the frame in progress is over `asked.ms`; prints
/// every thread's stack once for such a frame.
fn watch_for_stacks(asked: &'static StacksAsked, first: std::time::Duration) {
    let Some(print) = crate::stall::stack_printer() else {
        tracing::warn!("hitch stacks: no stack printer registered; nothing will be printed");
        return;
    };
    let from = first + std::time::Duration::from_secs(asked.from_s);
    let mut dumps = 0;
    let mut dumped_for = u64::MAX;
    let mut last_dump: Option<Instant> = None;
    while dumps < asked.max {
        std::thread::sleep(std::time::Duration::from_millis(10));
        let now = epoch().elapsed();
        if now < from {
            continue;
        }
        let presents = PRESENTS.load(Relaxed);
        let since_ms = (now.as_micros() as u64).saturating_sub(PRESENT_AT_US.load(Relaxed)) / 1000;
        if since_ms < asked.ms || presents == dumped_for || last_dump.is_some_and(|t| t.elapsed() < STACKS_GAP) {
            continue;
        }
        dumped_for = presents;
        last_dump = Some(Instant::now());
        dumps += 1;
        tracing::warn!(
            target: "larp_gpu::hitch",
            "hitch stacks: a frame has been in progress for {since_ms} ms (after present {presents}); every thread's stack follows ({dumps} of {})",
            asked.max
        );
        crate::cpusample::alone(print);
        tracing::warn!(target: "larp_gpu::hitch", "hitch stacks: end of dump {dumps}");
    }
}

/// A frame was presented `us` after the one before.
pub(crate) fn frame(us: u32) {
    present_for_stacks();
    let Some(at) = threshold() else { return };
    let ms = us as f32 / 1000.0;
    let now = snapshot();
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = guard.get_or_insert_with(|| State {
        last: now,
        ring: VecDeque::with_capacity(RING + 1),
        said: 0,
        over: 0,
    });
    // (Private bytes and the working set may fall: a fall is a change of 0.)
    let values: [u64; COLUMNS] = std::array::from_fn(|i| now[i].saturating_sub(state.last[i]));
    state.last = now;
    let frames = state.ring.len();
    if ms >= at && frames >= LEAST {
        state.over += 1;
        let mut times: Vec<u64> = state.ring.iter().map(|f| f.ms as u64).collect();
        let middle = median(&mut times);
        // Only the columns this frame or the ring moved: the rest are 0 in both.
        let mut rows = Vec::new();
        for (i, name) in NAMES.iter().enumerate() {
            let mut column: Vec<u64> = state.ring.iter().map(|f| f.values[i]).collect();
            let usual = median(&mut column);
            if values[i] != 0 || usual != 0 {
                rows.push(format!("{name} {} ({usual})", values[i]));
            }
        }
        let (working, private) = (now[COLUMNS - 1], now[COLUMNS - 2]);
        state.said += 1;
        tracing::warn!(
            target: "larp_gpu::hitch",
            nth = state.over,
            being_made = crate::pipeline::make::waiting(),
            "hitch: a frame of {ms:.1} ms against {frames} frames of {middle} ms (median); this frame (the ring's median): \
             {}; timed counters are sums over all threads; private {} MB, in memory {} MB, the PC has {} MB free",
            if rows.is_empty() { "nothing moved".to_owned() } else { rows.join(", ") },
            private >> 20,
            working >> 20,
            free_physical() >> 20,
        );
    }
    state.ring.push_back(Frame { ms, values });
    if state.ring.len() > RING {
        state.ring.pop_front();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_median_is_the_middle_reading() {
        assert_eq!(median(&mut []), 0);
        assert_eq!(median(&mut [7]), 7);
        assert_eq!(median(&mut [9, 3, 5]), 5);
        assert_eq!(median(&mut [9, 3, 5, 7]), 7);
    }

    #[test]
    fn every_column_has_a_name() {
        assert_eq!(NAMES.len(), COLUMNS);
        assert_eq!(OURS, 14);
    }

    #[test]
    fn every_timed_wait_has_its_own_counter() {
        use crate::stall::Doing as D;
        let kinds = [
            D::GuardsLock,
            D::JournalLock,
            D::ReadingWait,
            D::ChangeWait,
            D::Handler,
            D::CardWait,
            D::LineWait,
            D::WideWait,
            D::PipelineWait,
            D::PipelineMake,
        ];
        let mut seen: Vec<usize> = kinds.iter().map(|&k| wait_counter(k).unwrap() as usize).collect();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), kinds.len());
        assert!(wait_counter(D::Idle).is_none() && wait_counter(D::Nothing).is_none());
    }
}
