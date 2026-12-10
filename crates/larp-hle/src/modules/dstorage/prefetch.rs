//! Ported from GimzzyLarp V4.5 (GPL-3.0-or-later, as ours). In this tree the
//! "heavy scene" mark is not recorded (no such signal here): the list is
//! written with `-1` and read in time order. A `dstorage prefetch` line every
//! 30 s while it runs.
//!
//! `LARP_DSTORAGE_PREFETCH_MB=<n>` (off when absent; 6144 is a good value on 32 GB): warms Windows'
//! file cache (the standby list, not memory of ours) with the ranges the
//! title read on a recorded run, so its reads come out of RAM.
//!
//! `LARP_DSTORAGE_PREFETCH_RECORD=1` records the physical reads of the
//! source files in order and writes the list to `<cache>/dstorage/prefetch.bin`
//! every few seconds (a closed window loses at most one interval): text,
//! first line `larp-prefetch 2 <scene_ms>` (`-1` if the heavy scene was not
//! reached), then one `<t_ms> <offset> <len> <path>` per line, the path as
//! the title opened it, ranges in time order, overlaps removed and
//! contiguous neighbours merged. A prefetch reads first the ranges first
//! read from `scene_ms` on (the heavy scene and after), then the rest. A prefetching run only reads the list;
//! it never rewrites it.
//!
//! The prefetch thread (lowest thread priority, low I/O priority hint on its
//! handles) reads the list in order until `n` MB are read, in blocks of up
//! to 4 MiB (gaps of up to 256 KiB between ranges are read through), with
//! normal cached reads into one reused buffer. Before each block it checks
//! the free physical memory (`LARP_DSTORAGE_PREFETCH_MIN_FREE_MB`, default
//! 4096: below it, it stops) and waits while the title's reads are waiting
//! for a worker.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

const HEADER: &str = "larp-prefetch 2";
/// MB prefetched when `LARP_DSTORAGE_PREFETCH_MB` is not set: off (opt-in).
const DEFAULT_MB: u64 = 0;
const GAP: u64 = 256 << 10;
const BLOCK: u64 = 4 << 20;

/// A byte range of a file (`file` indexes the list's names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Range {
    pub file: u32,
    pub offset: u64,
    pub len: u64,
    /// Milliseconds from the start of the run to the first read of it.
    pub t: u32,
}

impl Range {
    fn end(&self) -> u64 {
        self.offset + self.len
    }
}

/// Disjoint ranges of one file, kept merged.
#[derive(Default)]
pub(super) struct RangeSet(BTreeMap<u64, u64>);

impl RangeSet {
    /// The parts of `[start, end)` not in the set.
    fn gaps(&self, start: u64, end: u64) -> Vec<(u64, u64)> {
        let mut at = start;
        if let Some((_, &e)) = self.0.range(..=start).next_back() {
            at = at.max(e);
        }
        let mut out = Vec::new();
        for (&s, &e) in self.0.range(start..) {
            if s >= end {
                break;
            }
            if s > at {
                out.push((at, s));
            }
            at = at.max(e);
        }
        if at < end {
            out.push((at, end));
        }
        out
    }

    fn insert(&mut self, mut start: u64, mut end: u64) {
        if start >= end {
            return;
        }
        if let Some((&s, &e)) = self.0.range(..=start).next_back()
            && e >= start
        {
            start = s;
            end = end.max(e);
            self.0.remove(&s);
        }
        while let Some((&s, &e)) = self.0.range(start..).next() {
            if s > end {
                break;
            }
            end = end.max(e);
            self.0.remove(&s);
        }
        self.0.insert(start, end);
    }

    fn contains(&self, start: u64, end: u64) -> bool {
        self.0.range(..=start).next_back().is_some_and(|(_, &e)| e >= end)
    }
}

/// `events` in time order, with what an earlier event already covered
/// removed and what continues the previous output range joined to it.
pub(super) fn merge(events: &[Range]) -> Vec<Range> {
    let mut sets: HashMap<u32, RangeSet> = HashMap::new();
    let mut out: Vec<Range> = Vec::new();
    for ev in events.iter().filter(|e| e.len > 0) {
        let set = sets.entry(ev.file).or_default();
        let gaps = set.gaps(ev.offset, ev.end());
        set.insert(ev.offset, ev.end());
        for (s, e) in gaps {
            match out.last_mut() {
                Some(last) if last.file == ev.file && last.end() == s => last.len += e - s,
                _ => out.push(Range { file: ev.file, offset: s, len: e - s, t: ev.t }),
            }
        }
    }
    out
}

/// A recorded list.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct List {
    pub names: Vec<Box<str>>,
    pub ranges: Vec<Range>,
    /// When the heavy scene began, in ms of the run.
    pub scene_ms: Option<u32>,
}

/// The list as text.
pub(super) fn format(names: &[Box<str>], ranges: &[Range], scene_ms: Option<u32>) -> String {
    let mut out = format!("{HEADER} {}\n", scene_ms.map_or(-1, i64::from));
    for r in ranges {
        out.push_str(&format!("{} {} {} {}\n", r.t, r.offset, r.len, names[r.file as usize]));
    }
    out
}

/// The list; `None` if the header is not ours. Lines that do not parse are
/// skipped.
pub(super) fn parse(text: &str) -> Option<List> {
    let mut lines = text.lines();
    let scene = lines.next()?.trim_end().strip_prefix(HEADER)?.trim();
    let scene_ms = scene.parse::<i64>().ok().and_then(|v| u32::try_from(v).ok());
    let mut names: Vec<Box<str>> = Vec::new();
    let mut index: HashMap<Box<str>, u32> = HashMap::new();
    let mut ranges = Vec::new();
    for line in lines {
        let mut parts = line.splitn(4, ' ');
        let (Some(t), Some(o), Some(l), Some(path)) = (parts.next(), parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        let (Ok(t), Ok(offset), Ok(len)) = (t.parse::<u32>(), o.parse::<u64>(), l.parse::<u64>()) else {
            continue;
        };
        if path.is_empty() || len == 0 {
            continue;
        }
        let file = *index.entry(path.into()).or_insert_with(|| {
            names.push(path.into());
            names.len() as u32 - 1
        });
        ranges.push(Range { file, offset, len, t });
    }
    Some(List { names, ranges, scene_ms })
}

/// The order to read: what was first read from `scene_ms` on, then the
/// rest, each in time order. Also the bytes of each part.
pub(super) fn prioritize(ranges: &[Range], scene_ms: Option<u32>) -> (Vec<Range>, u64, u64) {
    let Some(scene) = scene_ms else {
        return (ranges.to_vec(), 0, ranges.iter().map(|r| r.len).sum());
    };
    let (late, early): (Vec<Range>, Vec<Range>) = ranges.iter().partition(|r| r.t >= scene);
    let sum = |v: &[Range]| v.iter().map(|r| r.len).sum::<u64>();
    let (a, b) = (sum(&late), sum(&early));
    (late.into_iter().chain(early).collect(), a, b)
}

/// The blocks to read: ranges in list order, joined while they are in the
/// same file, ahead of the block and within `gap` of its end, in blocks of
/// at most `max` bytes, and at most `budget` bytes in all (the last block
/// is cut short).
pub(super) fn plan(ranges: &[Range], budget: u64, gap: u64, max: u64) -> Vec<Range> {
    let max = max.max(1);
    let mut joined: Vec<Range> = Vec::new();
    for r in ranges.iter().filter(|r| r.len > 0) {
        match joined.last_mut() {
            Some(b) if b.file == r.file && r.offset >= b.offset && r.offset <= b.end() + gap => {
                b.len = b.end().max(r.end()) - b.offset;
            }
            _ => joined.push(*r),
        }
    }
    let mut left = budget;
    let mut out = Vec::new();
    'all: for b in joined {
        let mut at = b.offset;
        while at < b.end() {
            let len = (b.end() - at).min(max).min(left);
            if len == 0 {
                break 'all;
            }
            out.push(Range { file: b.file, offset: at, len, t: b.t });
            left -= len;
            at += len;
        }
    }
    out
}

// What the title reads.

struct Recorder {
    names: Vec<Box<str>>,
    index: HashMap<Box<str>, u32>,
    events: Vec<Range>,
    /// Ranges of the list already read, by file name.
    done: HashMap<u32, RangeSet>,
}

static START: OnceLock<Instant> = OnceLock::new();
/// When the heavy scene began (ms), `u32::MAX` before.
static SCENE_MS: AtomicU32 = AtomicU32::new(u32::MAX);
static PART_SCENE: AtomicU64 = AtomicU64::new(0);
static PART_REST: AtomicU64 = AtomicU64::new(0);
static PF_OPEN_FAILED: AtomicU64 = AtomicU64::new(0);
static RECORDER: Mutex<Option<Recorder>> = Mutex::new(None);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static RECORDING: AtomicBool = AtomicBool::new(false);
static PREFETCHING: AtomicBool = AtomicBool::new(false);

static PF_BYTES: AtomicU64 = AtomicU64::new(0);
static PF_PLANNED: AtomicU64 = AtomicU64::new(0);
static PF_MS: AtomicU64 = AtomicU64::new(0);
static PF_WAIT_MS: AtomicU64 = AtomicU64::new(0);
static PF_RAM_STOP: AtomicBool = AtomicBool::new(false);
static PF_FINISHED: AtomicBool = AtomicBool::new(false);
static PF_MIN_AVAIL_MB: AtomicU64 = AtomicU64::new(u64::MAX);
static HIT_READS: AtomicU64 = AtomicU64::new(0);
static HIT_BYTES: AtomicU64 = AtomicU64::new(0);
static ALL_READS: AtomicU64 = AtomicU64::new(0);
static ALL_BYTES: AtomicU64 = AtomicU64::new(0);

fn recorder() -> MutexGuard<'static, Option<Recorder>> {
    RECORDER.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether reads need telling to [`on_read`].
pub(super) fn active() -> bool {
    ACTIVE.load(Relaxed)
}

/// A physical read of the title's source file.
pub(super) fn on_read(name: &str, offset: u64, len: u64) {
    let mut guard = recorder();
    let Some(r) = guard.as_mut() else { return };
    let t = START.get().map_or(0, |s| s.elapsed().as_millis() as u32);
    let file = match r.index.get(name) {
        Some(&f) => f,
        None => {
            r.names.push(name.into());
            let f = r.names.len() as u32 - 1;
            r.index.insert(name.into(), f);
            f
        }
    };
    if PREFETCHING.load(Relaxed) {
        ALL_READS.fetch_add(1, Relaxed);
        ALL_BYTES.fetch_add(len, Relaxed);
        if r.done.get(&file).is_some_and(|s| s.contains(offset, offset + len)) {
            HIT_READS.fetch_add(1, Relaxed);
            HIT_BYTES.fetch_add(len, Relaxed);
        }
    }
    if RECORDING.load(Relaxed) {
        r.events.push(Range { file, offset, len, t });
    }
}

fn mb(bytes: u64) -> f64 {
    bytes as f64 / (1 << 20) as f64
}

/// A line for the stats report; `None` when neither is on.
pub(crate) fn line() -> Option<String> {
    if !active() {
        return None;
    }
    let mut parts = Vec::new();
    if PREFETCHING.load(Relaxed) {
        let min = PF_MIN_AVAIL_MB.load(Relaxed);
        parts.push(format!(
            "prefetched {:.0} of {:.0} MB planned in {:.1} s ({}, waited {:.1} s for the queue), stopped by RAM: {}, \
             lowest free {} MB; real reads in prefetched ranges: {} of {} ({:.0} of {:.0} MB); \
             list: {:.0} MB from the heavy scene on, {:.0} MB before; failed opens {}",
            mb(PF_BYTES.load(Relaxed)),
            mb(PF_PLANNED.load(Relaxed)),
            PF_MS.load(Relaxed) as f64 / 1e3,
            if PF_FINISHED.load(Relaxed) { "finished" } else { "running" },
            PF_WAIT_MS.load(Relaxed) as f64 / 1e3,
            if PF_RAM_STOP.load(Relaxed) { "yes" } else { "no" },
            if min == u64::MAX { "-".to_string() } else { min.to_string() },
            HIT_READS.load(Relaxed),
            ALL_READS.load(Relaxed),
            mb(HIT_BYTES.load(Relaxed)),
            mb(ALL_BYTES.load(Relaxed)),
            mb(PART_SCENE.load(Relaxed)),
            mb(PART_REST.load(Relaxed)),
            PF_OPEN_FAILED.load(Relaxed),
        ));
    }
    if RECORDING.load(Relaxed) {
        let n = recorder().as_ref().map_or(0, |r| r.events.len());
        parts.push(format!("recording: {n} reads"));
    }
    Some(format!("dstorage prefetch: {}", parts.join("; ")))
}

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok()?.trim().parse().ok()
}

/// Starts what the environment asks for; `dir` is the dstorage cache folder.
pub(super) fn start(dir: PathBuf) {
    // Off unless `LARP_DSTORAGE_PREFETCH_MB=<n>` is set. With it set and no
    // list yet, the run records one instead (unless
    // `LARP_DSTORAGE_PREFETCH_RECORD=0`), and the next run prefetches it.
    let have_list = dir.join("prefetch.bin").is_file();
    let record_env = std::env::var_os("LARP_DSTORAGE_PREFETCH_RECORD");
    let mut budget = env_u64("LARP_DSTORAGE_PREFETCH_MB").unwrap_or(DEFAULT_MB).saturating_mul(1 << 20);
    let record = match record_env {
        Some(v) => v == "1",
        None => budget > 0 && !have_list,
    };
    if record && !have_list {
        budget = 0;
    }
    if !record && budget == 0 {
        return;
    }
    *recorder() = Some(Recorder {
        names: Vec::new(),
        index: HashMap::new(),
        events: Vec::new(),
        done: HashMap::new(),
    });
    RECORDING.store(record, Relaxed);
    PREFETCHING.store(budget > 0, Relaxed);
    let _ = START.set(Instant::now());
    ACTIVE.store(true, Relaxed);
    let list = dir.join("prefetch.bin");
    tracing::info!(
        list = %list.display(),
        record,
        prefetch_mb = budget >> 20,
        "dstorage prefetch (LARP_DSTORAGE_PREFETCH_MB): {}",
        if record { "recording this run's reads; the next run prefetches them" } else { "warming the file cache from the recorded list" }
    );
    let _ = std::thread::Builder::new().name("dstorage prefetch report".into()).spawn(|| {
        loop {
            std::thread::sleep(Duration::from_secs(30));
            if let Some(l) = line() {
                tracing::info!("{l}");
            }
        }
    });
    if record {
        let list = list.clone();
        let _ = std::thread::Builder::new()
            .name("dstorage record".into())
            .spawn(move || write_loop(&list));
    }
    if budget > 0 {
        let min_free = env_u64("LARP_DSTORAGE_PREFETCH_MIN_FREE_MB").unwrap_or(4096).saturating_mul(1 << 20);
        let _ = std::thread::Builder::new()
            .name("dstorage prefetch".into())
            .spawn(move || prefetch(&list, budget, min_free));
    }
}

/// Writes the recorded list every 5 s while it grows.
fn write_loop(list: &Path) {
    let mut written = 0;
    loop {
        std::thread::sleep(Duration::from_secs(5));
        let (names, events) = {
            let guard = recorder();
            let Some(r) = guard.as_ref() else { return };
            if r.events.len() == written {
                continue;
            }
            written = r.events.len();
            (r.names.clone(), r.events.clone())
        };
        let scene = SCENE_MS.load(Relaxed);
        let text = format(&names, &merge(&events), (scene != u32::MAX).then_some(scene));
        let tmp = list.with_extension("tmp");
        if let Some(dir) = list.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if std::fs::write(&tmp, text).and_then(|()| std::fs::rename(&tmp, list)).is_err() {
            tracing::warn!(list = %list.display(), "dstorage prefetch: the list cannot be written");
        }
    }
}

fn free_physical() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: a zeroed struct with its length set, as the call wants.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: `m` is valid for writes.
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m.ullAvailPhys)
}

/// Opens `path` for cached reads with a low I/O priority hint.
fn open_low(path: &str) -> Option<std::fs::File> {
    use std::os::windows::io::{AsRawHandle, FromRawHandle};
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_IO_PRIORITY_HINT_INFO, FileIoPriorityHintInfo, IoPriorityHintLow, SetFileInformationByHandle,
    };
    let wide: Vec<u16> = path.encode_utf16().chain(Some(0)).collect();
    // Normal caching: no NO_BUFFERING, so what is read stays in the cache.
    let handle =
        super::super::files::open_w_as_given(wide.as_ptr(), 0x8000_0000, 1, std::ptr::null(), 3, 0, std::ptr::null_mut());
    if handle as isize == -1 {
        return None;
    }
    // SAFETY: a handle we just opened and nobody else owns.
    let file = unsafe { std::fs::File::from_raw_handle(handle) };
    let info = FILE_IO_PRIORITY_HINT_INFO { PriorityHint: IoPriorityHintLow };
    // SAFETY: `info` is valid for the size given. A refusal only keeps the
    // normal priority.
    unsafe {
        SetFileInformationByHandle(
            file.as_raw_handle(),
            FileIoPriorityHintInfo,
            (&raw const info).cast(),
            size_of::<FILE_IO_PRIORITY_HINT_INFO>() as u32,
        )
    };
    Some(file)
}

fn prefetch(list: &Path, budget: u64, min_free: u64) {
    use std::os::windows::fs::FileExt;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST};
    // SAFETY: the pseudo handle of this thread.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST) };
    let Some(List { names, ranges, scene_ms }) = std::fs::read_to_string(list).ok().and_then(|t| parse(&t)) else {
        tracing::warn!(list = %list.display(), "dstorage prefetch: no list to read (record a run first)");
        PF_FINISHED.store(true, Relaxed);
        return;
    };
    let (ranges, a, b) = prioritize(&ranges, scene_ms);
    PART_SCENE.store(a, Relaxed);
    PART_REST.store(b, Relaxed);
    let blocks = plan(&ranges, budget, GAP, BLOCK);
    PF_PLANNED.store(blocks.iter().map(|b| b.len).sum(), Relaxed);
    let started = Instant::now();
    let mut opened = 0u32;
    let mut buffer = vec![0u8; BLOCK as usize];
    let mut open: HashMap<u32, Option<std::fs::File>> = HashMap::new();
    'blocks: for block in &blocks {
        loop {
            if let Some(free) = free_physical() {
                PF_MIN_AVAIL_MB.fetch_min(free >> 20, Relaxed);
                if free < min_free {
                    PF_RAM_STOP.store(true, Relaxed);
                    break 'blocks;
                }
            }
            // The title's reads come first.
            if super::depth_now().0 == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
            PF_WAIT_MS.fetch_add(5, Relaxed);
        }
        if open.len() > 64 {
            open.clear();
        }
        if !open.contains_key(&block.file) {
            let mut file = open_low(&names[block.file as usize]);
            // The title's virtual drives may not be mapped yet: until one
            // file has opened, try again for a minute.
            if file.is_none() && opened == 0 {
                for _ in 0..300 {
                    std::thread::sleep(Duration::from_millis(200));
                    file = open_low(&names[block.file as usize]);
                    if file.is_some() {
                        break;
                    }
                }
            }
            if file.is_some() {
                opened += 1;
            } else {
                PF_OPEN_FAILED.fetch_add(1, Relaxed);
            }
            open.insert(block.file, file);
        }
        let Some(file) = open[&block.file].as_ref() else { continue };
        let out = &mut buffer[..block.len as usize];
        let mut done = 0;
        while done < out.len() {
            match file.seek_read(&mut out[done..], block.offset + done as u64) {
                Ok(0) | Err(_) => break,
                Ok(n) => done += n,
            }
        }
        PF_BYTES.fetch_add(done as u64, Relaxed);
        PF_MS.store(started.elapsed().as_millis() as u64, Relaxed);
        if done > 0
            && let Some(r) = recorder().as_mut()
        {
            let f = map_file(r, &names[block.file as usize]);
            r.done.entry(f).or_default().insert(block.offset, block.offset + done as u64);
        }
    }
    PF_MS.store(started.elapsed().as_millis() as u64, Relaxed);
    PF_FINISHED.store(true, Relaxed);
}

/// The recorder's index for `name`, added if it is new.
fn map_file(r: &mut Recorder, name: &str) -> u32 {
    if let Some(&f) = r.index.get(name) {
        return f;
    }
    r.names.push(name.into());
    let f = r.names.len() as u32 - 1;
    r.index.insert(name.into(), f);
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(file: u32, offset: u64, len: u64) -> Range {
        Range { file, offset, len, t: 0 }
    }

    #[test]
    fn merge_joins_contiguous_and_overlapping_in_time_order() {
        let ev = [r(0, 100, 50), r(0, 150, 50), r(1, 0, 10), r(0, 120, 100), r(0, 500, 10)];
        // 100..150 + 150..200 join; 120..220 adds only 200..220 (contiguous
        // with the first but file 1 came between, so a new range); 500 apart.
        assert_eq!(merge(&ev), vec![r(0, 100, 100), r(1, 0, 10), r(0, 200, 20), r(0, 500, 10)]);
    }

    #[test]
    fn merge_drops_repeats_and_empty_reads() {
        let ev = [r(0, 0, 100), r(0, 0, 100), r(0, 10, 20), r(0, 50, 0)];
        assert_eq!(merge(&ev), vec![r(0, 0, 100)]);
    }

    #[test]
    fn merge_fills_a_hole_between_covered_ranges() {
        let ev = [r(0, 0, 10), r(0, 20, 10), r(0, 0, 30)];
        assert_eq!(merge(&ev), vec![r(0, 0, 10), r(0, 20, 10), r(0, 10, 10)]);
    }

    #[test]
    fn range_set_contains_only_covered_spans() {
        let mut s = RangeSet::default();
        s.insert(10, 20);
        s.insert(20, 30);
        s.insert(50, 60);
        assert!(s.contains(10, 30));
        assert!(!s.contains(10, 31));
        assert!(!s.contains(30, 50));
        assert!(s.contains(55, 60));
    }

    #[test]
    fn the_list_round_trips_paths_with_spaces_times_and_scene() {
        let names: Vec<Box<str>> = vec![r"g:\game dir\a.pak".into(), r"g:\b.pak".into()];
        let ranges = [Range { t: 5, ..r(0, 4096, 100_000) }, r(1, 0, 7), Range { t: 99_000, ..r(0, 1 << 40, 1) }];
        let text = format(&names, &ranges, Some(60_000));
        assert!(text.starts_with("larp-prefetch 2 60000
"));
        assert_eq!(text.lines().nth(1), Some(r"5 4096 100000 g:\game dir\a.pak"));
        let l = parse(&text).unwrap();
        assert_eq!(l, List { names: names.clone(), ranges: ranges.to_vec(), scene_ms: Some(60_000) });
        assert_eq!(parse(&format(&names, &ranges, None)).unwrap().scene_ms, None);
    }

    #[test]
    fn parse_rejects_a_foreign_header_and_skips_bad_lines() {
        assert!(parse("larp-prefetch 1
0 1 x
").is_none());
        let l = parse("larp-prefetch 2 -1
bad line
1 5 0 z
2 8 9 f
").unwrap();
        assert_eq!(l.names, vec!["f".into()]);
        assert_eq!(l.ranges, vec![Range { t: 2, ..r(0, 8, 9) }]);
    }

    #[test]
    fn the_heavy_scene_goes_first_and_the_parts_are_counted() {
        let at = |t, off, len| Range { t, ..r(0, off, len) };
        let rs = [at(10, 0, 100), at(70, 100, 50), at(20, 200, 30), at(90, 300, 5)];
        let (o, scene, rest) = prioritize(&rs, Some(60));
        assert_eq!(o, vec![rs[1], rs[3], rs[0], rs[2]]);
        assert_eq!((scene, rest), (55, 130));
        let (o, scene, rest) = prioritize(&rs, None);
        assert_eq!((o, scene, rest), (rs.to_vec(), 0, 185));
    }

    #[test]
    fn plan_never_exceeds_the_budget_and_cuts_the_last_block() {
        let rs = [r(0, 0, 1000), r(1, 0, 1000), r(2, 0, 1000)];
        let p = plan(&rs, 2500, 0, 4096);
        assert_eq!(p, vec![r(0, 0, 1000), r(1, 0, 1000), r(2, 0, 500)]);
        assert_eq!(p.iter().map(|b| b.len).sum::<u64>(), 2500);
        assert!(plan(&rs, 0, 0, 4096).is_empty());
    }

    #[test]
    fn plan_joins_small_gaps_and_splits_big_blocks() {
        let rs = [r(0, 0, 100), r(0, 150, 100), r(0, 1000, 100), r(1, 0, 25)];
        // gap 50 joins the first two (0..250) but not 1000.
        assert_eq!(plan(&rs, u64::MAX, 50, 1 << 20), vec![r(0, 0, 250), r(0, 1000, 100), r(1, 0, 25)]);
        // max 100 splits.
        assert_eq!(plan(&[r(0, 0, 250)], u64::MAX, 0, 100), vec![r(0, 0, 100), r(0, 100, 100), r(0, 200, 50)]);
    }
}
