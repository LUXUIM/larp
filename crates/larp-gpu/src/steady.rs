//! Generated frames shown at a fixed rate (`frame_gen_target`), whatever the
//! title's own rate does: a thread presents on an even clock and shows, at
//! each tick, the picture whose time is nearest; pictures over are left out,
//! and one is shown again where there is no new one.
//!
//! The pictures are copied to the window on a queue of their own, of high
//! priority: on the title's queue a copy waits for all the title sent before
//! it, so pictures sent evenly reach the screen unevenly.
//!
//! Locks: [`super::PRESENT_CHAIN`], then [`STATE`]; the thread here never takes
//! [`super::PRESENTING`], so the title's present does not hold a tick up.

use super::*;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_QUEUE_DESC, D3D12_COMMAND_QUEUE_PRIORITY_HIGH, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_STATE_COMMON, ID3D12CommandQueue, ID3D12Device,
};

/// A list sent this long before its tick, so the card has run it by then.
const LEAD: Duration = Duration::from_micros(1500);
/// The most a picture is held back for even showing.
const MOST_DELAY: Duration = Duration::from_millis(120);
/// The sets of pictures kept before one that waits is given up.
const SETS: usize = 5;

/// The rate last given to [`ask`]; 0: none.
static ASKED_RATE: AtomicU32 = AtomicU32::new(0);

/// Asks for a rate (30 to 480; else none), from any thread at any time. One
/// rate to another takes effect at the next tick; between none and a rate, at
/// the next swap chain, as it is made for [`queue`] or not.
pub fn ask(rate: Option<u32>) {
    ASKED_RATE.store(rate.filter(|rate| (30..=480).contains(rate)).unwrap_or(0), Relaxed);
}

/// The rate asked for, if any.
pub(crate) fn rate() -> Option<u32> {
    Some(ASKED_RATE.load(Relaxed)).filter(|rate| *rate != 0)
}

/// For the settings menu: how the rate asked for stands; empty with nothing to say.
pub fn status() -> String {
    if rate().is_some() != on() || generator_changed() { NEXT_RESTART.into() } else { String::new() }
}

/// The menu's line for a change that waits.
pub(super) const NEXT_RESTART: &str = "Effect will apply on the next restart.";

/// The generator asked for (`ASKED_GENERATOR`) as the first swap chain on [`queue`] was made.
static FIRST_GENERATOR: OnceLock<u32> = OnceLock::new();

/// Another generator is asked for than the pacer started with.
pub(super) fn generator_changed() -> bool {
    on() && FIRST_GENERATOR.get().is_some_and(|first| *first != super::ASKED_GENERATOR.load(Relaxed))
}

/// The pacer chooses how many frames are generated.
pub fn holds() -> bool {
    on() && rate().is_some()
}

/// The frames to generate to each of the title's, while the pacer chooses it.
pub(super) fn auto_count() -> u32 {
    rate().map_or(3, count_for)
}

/// The frames that make `rate` from a title at 30. Never by the title's own
/// rate: every change of the count starts the generator anew, a hitch.
fn count_for(rate: u32) -> u32 {
    rate.div_ceil(30).saturating_sub(1).clamp(1, MOST_GENERATED)
}

/// The queue pictures are shown on.
pub(crate) fn queue(host: &Host) -> Option<&'static ID3D12CommandQueue> {
    static QUEUE: OnceLock<Option<ID3D12CommandQueue>> = OnceLock::new();
    QUEUE
        .get_or_init(|| {
            let desc = D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                Priority: D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
                ..Default::default()
            };
            // SAFETY: plain object creation.
            match unsafe { host.device.CreateCommandQueue(&desc) } {
                Ok(queue) => Some(queue),
                Err(e) => {
                    tracing::warn!(error = %e, "steady pacer: no queue of its own; off");
                    None
                }
            }
        })
        .as_ref()
}

/// Whether the swap chain presents on [`queue`].
static CHAIN_OURS: AtomicBool = AtomicBool::new(false);

pub(crate) fn chain_made(ours: bool) {
    CHAIN_OURS.store(ours, Relaxed);
    if let (true, Some(rate)) = (ours, rate()) {
        FIRST_GENERATOR.get_or_init(|| super::ASKED_GENERATOR.load(Relaxed));
        tracing::info!(rate, "steady pacer: generated frames are shown at a fixed rate, on a queue of their own");
    }
}

pub(crate) fn on() -> bool {
    CHAIN_OURS.load(Relaxed)
}

/// The title's own presents (no picture of ours). Only the queue a swap chain
/// is made for may write its buffers (another's write removes the device), so
/// the title's queue draws a texture and [`queue`] copies it to the window.
struct Plain {
    fence: ID3D12Fence,
    value: u64,
    texture: Option<(ID3D12Resource, [u32; 2], DXGI_FORMAT)>,
    /// Lists, the fence's value behind their last run, and what they read.
    lists: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList, u64, Option<ID3D12Resource>)>,
}

// SAFETY: free-threaded host objects, used by whoever holds the lock.
unsafe impl Send for Plain {}

static PLAIN: Mutex<Option<Plain>> = Mutex::new(None);

impl Plain {
    fn new(device: &ID3D12Device) -> Option<Plain> {
        // SAFETY: plain object creation.
        let fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        Some(Plain { fence, value: 0, texture: None, lists: Vec::new() })
    }

    /// Behind all `graphics` was sent, copies the texture to the swap
    /// chain's current buffer on `ours`; `graphics` waits for that before it
    /// draws the texture again.
    fn copy(
        &mut self,
        device: &ID3D12Device,
        ours: &ID3D12CommandQueue,
        graphics: &ID3D12CommandQueue,
        chain: &IDXGISwapChain3,
    ) -> windows::core::Result<()> {
        let Some((texture, ..)) = self.texture.clone() else { return Ok(()) };
        // SAFETY: live objects of ours; a list whose last run has finished;
        // the texture and the buffer at rest in the state both queues share.
        unsafe {
            let finished = self.fence.GetCompletedValue();
            let index = match self.lists.iter().position(|l| l.2 <= finished) {
                Some(i) => i,
                None => {
                    let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                    let list: ID3D12GraphicsCommandList =
                        device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                    list.Close()?;
                    self.lists.push((allocator, list, 0, None));
                    self.lists.len() - 1
                }
            };
            let back: ID3D12Resource = chain.GetBuffer(chain.GetCurrentBackBufferIndex())?;
            let (allocator, list, sent, holds) = &mut self.lists[index];
            allocator.Reset()?;
            list.Reset(&*allocator, None)?;
            list.ResourceBarrier(&[
                transition(&texture, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            list.CopyResource(&back, &texture);
            list.ResourceBarrier(&[
                transition(&texture, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
                transition(&back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT),
            ]);
            list.Close()?;
            graphics.Signal(&self.fence, self.value + 1)?;
            ours.Wait(&self.fence, self.value + 1)?;
            ours.ExecuteCommandLists(&[Some(list.cast()?)]);
            ours.Signal(&self.fence, self.value + 2)?;
            self.value += 2;
            *sent = self.value;
            *holds = Some(texture);
            graphics.Wait(&self.fence, self.value)
        }
    }
}

/// What the title's own present draws in place of the window's buffer.
pub(crate) fn stand_in(host: &Host, size: [u32; 2], format: DXGI_FORMAT) -> Option<ID3D12Resource> {
    let mut plain = held(&PLAIN);
    if plain.is_none() {
        *plain = Plain::new(&host.device);
    }
    let plain = plain.as_mut()?;
    if plain.texture.as_ref().is_none_or(|t| (t.1, t.2) != (size, format)) {
        // (No list draws the old one: its size changes behind a settle.)
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        plain.texture = Some((texture(&desc, D3D12_RESOURCE_STATE_COMMON)?, size, format));
    }
    plain.texture.as_ref().map(|t| t.0.clone())
}

/// Before the title's own present: its picture, drawn on `graphics` into
/// [`stand_in`], goes to the window.
pub(crate) fn copy_stand_in(host: &Host, graphics: &ID3D12CommandQueue, chain: &IDXGISwapChain3) {
    let (true, Some(ours)) = (on(), queue(host)) else { return };
    if let Some(Err(e)) = held(&PLAIN).as_mut().map(|p| p.copy(&host.device, ours, graphics, chain)) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(error = %e, "steady pacer: the title's picture was not copied to the window");
        }
    }
}

/// The title's frames' times, evened out: half of what a present is early or
/// late by is taken up at once, and some of it into the interval.
struct Timeline {
    last: Instant,
    interval: Duration,
}

impl Timeline {
    /// The times the frame presented at `now` goes from and to.
    fn next(&mut self, now: Instant) -> (Instant, Instant) {
        let due = self.last + self.interval;
        let late = now.checked_duration_since(due);
        let off = late.unwrap_or_else(|| due - now);
        let (from, to);
        if off > self.interval {
            // A hitch, or frames at once: from here anew.
            to = now.max(self.last + Duration::from_millis(1));
            from = self.last.max(to.checked_sub(self.interval).unwrap_or(self.last));
        } else {
            from = self.last;
            to = if late.is_some() { due + off / 2 } else { due - off / 2 };
            let part = off * 15 / 100;
            self.interval =
                clamp_step(if late.is_some() { self.interval + part } else { self.interval.saturating_sub(part) });
        }
        self.last = to;
        (from, to)
    }
}

/// Of the pictures not shown yet, `newer` by their times, the one to show for
/// `target`; none: the last one again. The next one is kept to while it is
/// within most of a step, so one near the middle between two ticks does not
/// go back and forth.
fn choose(newer: &[Instant], target: Instant, step: Duration) -> Option<usize> {
    let slack = step * 4 / 5;
    let first = *newer.first()?;
    if first > target + slack {
        return None;
    }
    if target <= first + slack {
        return Some(0);
    }
    let off = |at: Instant| if at > target { at - target } else { target - at };
    (0..newer.len()).min_by_key(|&i| off(newer[i]))
}

/// How long the pictures are held back: what nine frames of ten need.
struct Delay {
    needs: VecDeque<Duration>,
    target: Duration,
    now: Duration,
}

impl Delay {
    fn need(&mut self, need: Duration) {
        let first = self.needs.is_empty();
        if self.needs.len() >= 48 {
            self.needs.pop_front();
        }
        self.needs.push_back(need);
        let mut sorted: Vec<Duration> = self.needs.iter().copied().collect();
        sorted.sort_unstable();
        self.target = (sorted[(sorted.len() - 1) * 9 / 10] + Duration::from_millis(1)).min(MOST_DELAY);
        if first {
            self.now = self.target;
        }
    }

    /// A tick's part of the way to the target, too little to be seen.
    fn tick(&mut self) {
        self.now = if self.now < self.target {
            (self.now + Duration::from_micros(400)).min(self.target)
        } else {
            self.now.saturating_sub(Duration::from_micros(50)).max(self.target)
        };
    }
}

/// A frame's pictures, once the card has passed `made` of `fence`.
struct Batch {
    pictures: Arc<Pictures>,
    fence: ID3D12Fence,
    made: u64,
    ready: bool,
    pushed: Instant,
    times: Vec<(Instant, Shown)>,
}

/// A list of ours, and what it names until it has run.
struct Own {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    sent: u64,
    holds: Option<(Arc<Pictures>, Option<Vec<ID3D12Resource>>)>,
}

#[derive(Default)]
struct Counts {
    ticks: u32,
    again: u32,
    left_out: u32,
    card_late: u32,
    card_stuck: u32,
}

struct Steady {
    fence: ID3D12Fence,
    sent: u64,
    lists: Vec<Own>,
    /// The swap chain shown in, its size and format; none: stopped.
    chain: Option<(IDXGISwapChain3, [u32; 2], DXGI_FORMAT)>,
    batches: VecDeque<Batch>,
    /// Every set of pictures, and our fence's value behind its last showing.
    sets: Vec<(Arc<Pictures>, u64)>,
    last: Option<(Arc<Pictures>, Shown, Instant)>,
    timeline: Option<Timeline>,
    step: Duration,
    delay: Delay,
    meter: ShownMeter,
    counts: Counts,
    said: Instant,
}

// SAFETY: free-threaded host objects, used by whoever holds the lock.
unsafe impl Send for Steady {}

static STATE: Mutex<Option<Steady>> = Mutex::new(None);
/// Told when there is a picture to show.
static WAKE: Condvar = Condvar::new();

impl Steady {
    fn new(host: &Host) -> Option<Steady> {
        // SAFETY: plain object creation.
        let fence = unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        Some(Steady {
            fence,
            sent: 0,
            lists: Vec::new(),
            chain: None,
            batches: VecDeque::new(),
            sets: Vec::new(),
            last: None,
            timeline: None,
            step: Duration::from_micros(8_333),
            delay: Delay { needs: VecDeque::new(), target: Duration::ZERO, now: Duration::ZERO },
            meter: ShownMeter::new(),
            counts: Counts::default(),
            said: Instant::now(),
        })
    }

    fn finished(&self) -> u64 {
        // SAFETY: our fence.
        unsafe { self.fence.GetCompletedValue() }
    }

    fn clear(&mut self) {
        self.batches.clear();
        self.last = None;
        self.timeline = None;
    }

    /// The last shown picture's set is shown again: never written.
    fn showing(&self, set: &Arc<Pictures>) -> bool {
        self.last.as_ref().is_some_and(|(last, ..)| Arc::ptr_eq(last, set))
    }

    fn free(&mut self) -> Option<Arc<Pictures>> {
        let finished = self.finished();
        let idle = |s: &Self, set: &Arc<Pictures>, shown: u64| shown <= finished && !s.showing(set);
        let waits = |s: &Self, set: &Arc<Pictures>| s.batches.iter().any(|b| Arc::ptr_eq(&b.pictures, set));
        if let Some((set, _)) = self.sets.iter().find(|(set, shown)| idle(self, set, *shown) && !waits(self, set)) {
            return Some(set.clone());
        }
        if self.sets.len() < SETS {
            return None;
        }
        // All wait: the oldest frame is given up.
        let shown = |s: &Self, set: &Arc<Pictures>| {
            s.sets.iter().find(|(p, _)| Arc::ptr_eq(p, set)).map_or(0, |(_, shown)| *shown)
        };
        let at = (0..self.batches.len()).find(|&i| {
            let set = &self.batches[i].pictures;
            idle(self, set, shown(self, set))
        })?;
        let batch = self.batches.remove(at)?;
        self.counts.left_out += batch.times.len() as u32;
        Some(batch.pictures)
    }

    /// What to show at `tick`, with whether it is generated.
    fn pick(&mut self, tick: Instant) -> Option<(Arc<Pictures>, Shown)> {
        for batch in &mut self.batches {
            if !batch.ready {
                // SAFETY: frame generation's fence.
                if unsafe { batch.fence.GetCompletedValue() } < batch.made {
                    break;
                }
                batch.ready = true;
                if let Some(&(first, _)) = batch.times.first() {
                    self.delay.need(tick.saturating_duration_since(first));
                }
            }
        }
        self.delay.tick();
        let target = tick.checked_sub(self.delay.now)?;
        let after = self.last.as_ref().map(|(.., at)| *at);
        let newer: Vec<(usize, Instant, Shown)> = self
            .batches
            .iter()
            .enumerate()
            .take_while(|(_, b)| b.ready)
            .flat_map(|(i, b)| b.times.iter().map(move |&(at, shown)| (i, at, shown)))
            .filter(|&(_, at, _)| after.is_none_or(|after| at > after))
            .collect();
        let times: Vec<Instant> = newer.iter().map(|n| n.1).collect();
        match choose(&times, target, self.step) {
            Some(i) => {
                self.counts.left_out += i as u32;
                let (batch, at, shown) = newer[i];
                self.batches.drain(..batch);
                self.last = Some((self.batches[0].pictures.clone(), shown, at));
            }
            None => self.counts.again += u32::from(self.last.is_some()),
        }
        self.last.as_ref().map(|(set, shown, _)| (set.clone(), *shown))
    }

    /// Records and sends what `tick` shows; the swap chain to present.
    fn prepare(&mut self, host: &Host, tick: Instant) -> Option<(IDXGISwapChain3, bool)> {
        if self.batches.back().is_some_and(|b| b.pushed.elapsed() > Duration::from_secs(1)) {
            // The title presents nothing (it loads): its last picture stays.
            self.clear();
            return None;
        }
        let (chain, size, format) = self.chain.clone()?;
        self.counts.ticks += 1;
        let finished = self.finished();
        self.counts.card_late += u32::from(finished < self.sent);
        if self.sent.saturating_sub(finished) >= 2 {
            // The card runs none of ours: more would show at once after.
            self.counts.card_stuck += 1;
            return None;
        }
        let (pictures, shown) = self.pick(tick)?;
        let source = match shown {
            Shown::Kept => &pictures.kept,
            Shown::Generated(i) => &pictures.generated[i],
        };
        // SAFETY: our swap chain.
        let back = unsafe { chain.GetBuffer::<ID3D12Resource>(chain.GetCurrentBackBufferIndex()) }.ok()?;
        let whole = [pictures.made_for.0, pictures.made_for.1] == size
            && !crate::planes::exposure_active()
            && crate::planes::aspect_viewport(size).is_none();
        let index = match self.lists.iter().position(|l| l.sent <= finished) {
            Some(i) => i,
            None => {
                // SAFETY: plain object creation.
                let made = unsafe {
                    (|| -> windows::core::Result<Own> {
                        let allocator: ID3D12CommandAllocator =
                            host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                        let list: ID3D12GraphicsCommandList =
                            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                        list.Close()?;
                        Ok(Own { allocator, list, sent: 0, holds: None })
                    })()
                };
                self.lists.push(made.ok()?);
                self.lists.len() - 1
            }
        };
        let queue = queue(host)?;
        let own = &mut self.lists[index];
        own.holds = None;
        let list = &own.list;
        let mut panel = None;
        // SAFETY: the list's last run has finished; the swap chain's current
        // buffer, and textures of ours in their states of rest, which the card
        // has made and nothing writes until our fence passes.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                list.Reset(&own.allocator, None)?;
                let mut state = D3D12_RESOURCE_STATE_PRESENT;
                let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                    if *state != next {
                        list.ResourceBarrier(&[transition(&back, *state, next)]);
                        *state = next;
                    }
                };
                if whole {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    list.CopyResource(&back, source);
                }
                if !whole || !pictures.over.is_empty() {
                    to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    if !whole {
                        crate::planes::record(host, list, &back, size, format, source, DXGI_FORMAT(pictures.made_for.2), false);
                    }
                    for (plane, viewed) in &pictures.over {
                        crate::planes::record(host, list, &back, size, format, plane, *viewed, true);
                    }
                }
                if crate::overlay::shown() {
                    panel = crate::overlay::record(host, list, &back, &mut state, format, size[0], size[1]);
                }
                to(&mut state, D3D12_RESOURCE_STATE_PRESENT);
                list.Close()?;
                queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                queue.Signal(&self.fence, self.sent + 1)
            })()
        };
        own.holds = Some((pictures.clone(), panel));
        if let Err(e) = ran {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(error = %e, "steady pacer: a list did not run");
            }
            // It may name what it holds: not used again.
            self.lists[index].sent = u64::MAX;
            return None;
        }
        self.sent += 1;
        self.lists[index].sent = self.sent;
        if let Some(set) = self.sets.iter_mut().find(|(set, _)| Arc::ptr_eq(set, &pictures)) {
            set.1 = self.sent;
        }
        self.meter.shown(shown, 0, Instant::now());
        let over = self.said.elapsed();
        if over >= Duration::from_secs(5) {
            let c = std::mem::take(&mut self.counts);
            tracing::info!(
                "steady pacer: {:.1} ticks/s; of {} ticks {} showed the last picture again and {} pictures were left out; \
                 the card had not run the picture before at {} ticks ({} skipped for it); held back {:.1} ms, the title's \
                 interval {:.1} ms",
                f64::from(c.ticks) / over.as_secs_f64(),
                c.ticks,
                c.again,
                c.left_out,
                c.card_late,
                c.card_stuck,
                self.delay.now.as_secs_f64() * 1e3,
                self.timeline.as_ref().map_or(0.0, |t| t.interval.as_secs_f64() * 1e3),
            );
            self.said = Instant::now();
        }
        Some((chain, matches!(shown, Shown::Generated(_))))
    }
}

/// A set of pictures no list of ours reads, for the title's next frame.
pub(super) fn free_set() -> Option<Arc<Pictures>> {
    held(&STATE).as_mut()?.free()
}

/// The title's frame, presented at `now`: its pictures, made once the card
/// passes `made` of `fence`; `generated` of them before the title's own.
pub(super) fn push(
    host: &Host,
    chain: (IDXGISwapChain3, [u32; 2], DXGI_FORMAT),
    pictures: Arc<Pictures>,
    (fence, made): (ID3D12Fence, u64),
    generated: u32,
    now: Instant,
) {
    let mut state = held(&STATE);
    if state.is_none() {
        *state = Steady::new(host);
        if state.is_some() {
            let _ = std::thread::Builder::new().name("larp-steady-pacer".into()).spawn(run);
        }
    }
    let Some(s) = state.as_mut() else { return };
    s.chain = Some(chain);
    if !s.sets.iter().any(|(set, _)| Arc::ptr_eq(set, &pictures)) {
        // (Lists and frames that wait keep the sets they name.)
        s.sets.retain(|(set, _)| {
            set.made_for == pictures.made_for
                && set.over_for == pictures.over_for
                && set.generated.len() == pictures.generated.len()
        });
        s.sets.push((pictures.clone(), 0));
    }
    let interval = Duration::from_micros(33_333);
    let timeline =
        s.timeline.get_or_insert_with(|| Timeline { last: now.checked_sub(interval).unwrap_or(now), interval });
    let (from, to) = timeline.next(now);
    s.step = timeline.interval / (generated + 1);
    let span = to - from;
    let times = (0..generated)
        .map(|k| (from + span * (k + 1) / (generated + 1), Shown::Generated(k as usize)))
        .chain([(to, Shown::Kept)])
        .collect();
    s.batches.push_back(Batch { pictures, fence, made, ready: false, pushed: now, times });
    drop(state);
    WAKE.notify_one();
}

/// Nothing of ours is shown from here on, until the next [`push`].
pub(crate) fn stop() {
    if held(&STATE).as_ref().is_none_or(|s| s.chain.is_none()) {
        return;
    }
    let _chain = held(&PRESENT_CHAIN);
    if let Some(s) = held(&STATE).as_mut() {
        s.clear();
        s.chain = None;
    }
}

/// [`stop`], and no list of ours that names a back buffer still runs.
pub(super) fn stop_and_wait() {
    stop();
    let shown = held(&STATE).as_ref().map(|s| (s.fence.clone(), s.sent));
    let plain = held(&PLAIN).as_ref().map(|p| (p.fence.clone(), p.value));
    for (fence, sent) in shown.into_iter().chain(plain) {
        wait_fence(&fence, sent, FenceEvent::new().as_ref(), Duration::from_secs(2));
    }
}

/// The first tick of the clock not before `now`.
fn tick_from(tick: Instant, now: Instant, period: Duration) -> Instant {
    match now.checked_duration_since(tick) {
        Some(behind) if !behind.is_zero() => {
            tick + period * (behind.as_nanos().div_ceil(period.as_nanos()).min(u128::from(u32::MAX)) as u32)
        }
        _ => tick,
    }
}

/// The thread that presents, once per tick.
fn run() {
    use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL};
    crate::host::frame_thread();
    let Some(host) = crate::host::host() else { return };
    // SAFETY: this thread.
    let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) };
    let mut period = Duration::from_secs(1) / 120;
    let mut tick = Instant::now();
    loop {
        {
            let mut state = held(&STATE);
            while state.as_ref().is_none_or(|s| s.batches.is_empty()) {
                state = WAKE.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        }
        // (Off takes effect at the next swap chain: until then, the last rate.)
        if let Some(rate) = rate() {
            period = Duration::from_secs(1) / rate;
        }
        let lead = LEAD.min(period / 4);
        tick = tick_from(tick + period, Instant::now(), period);
        crate::frame::pace_sleep(tick.saturating_duration_since(Instant::now() + lead));
        let _chain = held(&PRESENT_CHAIN);
        let ready = held(&STATE).as_mut().and_then(|s| s.prepare(host, tick));
        if let Some((chain, interpolated)) = ready {
            crate::frame::pace_sleep(tick.saturating_duration_since(Instant::now()));
            present_swap_chain(&chain, interpolated);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: Duration = Duration::from_millis(1);

    #[test]
    fn a_rate_has_one_count() {
        for (rate, times) in [(60, 2), (90, 3), (120, 4), (144, 5), (150, 5), (160, 6), (180, 6), (240, 6)] {
            assert_eq!(count_for(rate) + 1, times, "{rate}");
        }
    }

    /// 2 s of title frames with `interval(i)` between presents, made 5 ms after, 4x, shown at 120:
    /// the content time shown at each tick of the second half.
    fn play(interval: impl Fn(u32) -> Duration) -> Vec<(Duration, bool)> {
        let start = Instant::now();
        let period = Duration::from_secs(1) / 120;
        let mut timeline = Timeline { last: start, interval: Duration::from_micros(33_333) };
        let mut delay = Delay { needs: VecDeque::new(), target: Duration::ZERO, now: Duration::ZERO };
        let (mut present, mut i) = (start + interval(0), 0);
        let mut waiting: VecDeque<(Instant, Vec<Instant>)> = VecDeque::new();
        let mut times: Vec<Instant> = Vec::new();
        let mut last = None;
        let mut shown = Vec::new();
        for n in 1..240u32 {
            let tick = start + period * n;
            while present <= tick {
                let (from, to) = timeline.next(present);
                waiting.push_back((present + 5 * MS, (1..=4).map(|k| from + (to - from) * k / 4).collect()));
                i += 1;
                present += interval(i);
            }
            while waiting.front().is_some_and(|(made, _)| *made <= tick) {
                let (_, batch) = waiting.pop_front().unwrap();
                delay.need(tick.saturating_duration_since(batch[0]));
                times.extend(batch);
            }
            delay.tick();
            let newer: Vec<Instant> = times.iter().copied().filter(|at| last.is_none_or(|l| *at > l)).collect();
            let picked = choose(&newer, tick - delay.now, timeline.interval / 4);
            if let Some(p) = picked {
                last = Some(newer[p]);
            }
            if n > 120 {
                shown.push((last.unwrap() - start, picked.is_some()));
            }
        }
        shown
    }

    #[test]
    fn thirty_frames_make_every_tick_a_new_picture_an_even_step_on() {
        let shown = play(|_| Duration::from_micros(33_333));
        assert!(shown.iter().all(|s| s.1), "{shown:?}");
        for pair in shown.windows(2) {
            let step = (pair[1].0 - pair[0].0).as_micros();
            assert!((8_000..8_700).contains(&step), "{step}");
        }
    }

    #[test]
    fn thirty_to_forty_frames_never_repeat_and_keep_the_pace() {
        // 25 to 33 ms, one frame to the next unlike.
        let shown = play(|i| Duration::from_micros(25_000 + u64::from(i * 7 % 9) * 1_000));
        let again = shown.iter().filter(|s| !s.1).count();
        assert!(again <= 2, "{again} shown again of {}", shown.len());
        let pace = (shown.last().unwrap().0 - shown[0].0).as_secs_f64() / (shown.len() - 1) as f64 * 120.0;
        assert!((0.93..1.07).contains(&pace), "{pace}");
    }

    #[test]
    fn choose_keeps_to_the_next_picture() {
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let newer = [at(8), at(16), at(24)];
        assert_eq!(choose(&newer, at(8), 8 * MS), Some(0));
        assert_eq!(choose(&newer, at(13), 8 * MS), Some(0));
        assert_eq!(choose(&newer, at(17), 8 * MS), Some(1));
        assert_eq!(choose(&newer, t, 8 * MS), None);
        assert_eq!(choose(&[], at(8), 8 * MS), None);
    }

    #[test]
    fn a_rate_out_of_range_is_none() {
        for (asked, got) in [(Some(240), Some(240)), (Some(29), None), (Some(481), None), (None, None)] {
            ask(asked);
            assert_eq!(rate(), got);
        }
    }

    #[test]
    fn a_late_clock_stays_on_its_ticks() {
        let t = Instant::now();
        assert_eq!(tick_from(t + 8 * MS, t, 8 * MS), t + 8 * MS);
        assert_eq!(tick_from(t, t + 17 * MS, 8 * MS), t + 24 * MS);
    }

    #[test]
    fn a_hitch_starts_the_times_anew() {
        let t = Instant::now();
        let mut timeline = Timeline { last: t, interval: 30 * MS };
        let (from, to) = timeline.next(t + 200 * MS);
        assert_eq!((from, to), (t + 170 * MS, t + 200 * MS));
        assert_eq!(timeline.interval, 30 * MS);
    }

    /// On a card: a window whose swap chain is on our queue, its pictures
    /// drawn on another; the device stays.
    #[test]
    #[ignore = "needs a card and a window"]
    fn the_titles_own_presents_keep_the_device() {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::Graphics::Dxgi::*;
        use windows::Win32::UI::WindowsAndMessaging::*;
        use windows::core::w;
        // SAFETY: a test's own objects.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
            let device = device.unwrap();
            let make = || -> ID3D12CommandQueue {
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap()
            };
            let (graphics, ours) = (make(), make());
            let hwnd: HWND = CreateWindowExW(
                WINDOW_EX_STYLE(0), w!("STATIC"), w!("t"), WS_POPUP, 0, 0, 64, 64, None, None, None, None,
            ).unwrap();
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let format = DXGI_FORMAT_R8G8B8A8_UNORM;
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: 64, Height: 64, Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT, BufferCount: 3,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD, ..Default::default()
            };
            let chain: IDXGISwapChain3 =
                factory.CreateSwapChainForHwnd(&ours, hwnd, &desc, None, None).unwrap().cast().unwrap();
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let what = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1,
                MipLevels: 1, Format: format, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..Default::default()
            };
            let mut texture: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &what, D3D12_RESOURCE_STATE_COMMON, None, &mut texture).unwrap();
            let texture = texture.unwrap();
            let rtvs: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default()
            }).unwrap();
            let rtv = rtvs.GetCPUDescriptorHandleForHeapStart();
            let mut plain = Plain::new(&device).unwrap();
            plain.texture = Some((texture.clone(), [64, 64], format));
            let mut kept = Vec::new();
            // `through`: as the fix has it; else the buffer itself, drawn on the wrong queue.
            let mut frame = |plain: &mut Plain, through: bool| {
                let target: ID3D12Resource =
                    if through { texture.clone() } else { chain.GetBuffer(chain.GetCurrentBackBufferIndex()).unwrap() };
                device.CreateRenderTargetView(&target, None, rtv);
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
                list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                list.ClearRenderTargetView(rtv, &[0.2, 0.2, 0.2, 1.0], None);
                list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COMMON)]);
                list.Close().unwrap();
                graphics.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                if through {
                    plain.copy(&device, &ours, &graphics, &chain).unwrap();
                }
                let result = chain.Present(0, DXGI_PRESENT(0));
                kept.push((allocator, list, target));
                std::thread::sleep(8 * MS);
                result.ok().and_then(|()| device.GetDeviceRemovedReason())
            };
            for _ in 0..30 {
                frame(&mut plain, true).unwrap();
            }
            let wrong = (0..10).find_map(|_| frame(&mut plain, false).err());
            println!("drawn on the wrong queue: {wrong:?}");
            let _ = DestroyWindow(hwnd);
            assert!(wrong.is_some(), "the crash this guards against did not show");
        }
    }
}
