// Adapted from Thanos Larp v5.5.1 (GPL-3.0).
//! Intel XeSS frame generation from Intel's `libxess_fg.dll` and `libxell.dll` (`bin\\xess`, or `LARP_XESS_PATH`):
//! named as the frame generator in the menu (`frame_generator = xess`, read at the start, the multiplier then the
//! menu's frame generation, changed while it runs), or `LARP_XESS_FG=<2..4>` (a fixed multiplier, over the menu);
//! 2x to 4x within what the card offers. Unlike [`crate::dlssfg`], whose own pacer shows
//! the frames it generates, XeSS FG is a swap chain: Intel's proxy is made in place of ours ([`swap_chain`]) and
//! generates and paces the frames itself at each present. It needs Intel's latency library (XeLL) beside it, whose
//! markers carry each frame's present id.
//!
//! Each frame's inputs are the ones the upscaler's dispatch gives frame generation ([`crate::dlssfg::dispatched`]:
//! our copies of its depth and motion vectors, its jitter and motion-vector scale, the camera), tagged on the list
//! that copies the frame into the back buffer ([`tag`]), with the picture before the title's interface planes as the
//! HUD-less picture: the interface is kept out of the generated frames. Works with any upscaler of the layer's (FSR,
//! XeSS, DLSS), not with the title's own (no dispatch of ours gives the inputs).

use std::ffi::{CStr, c_char, c_void};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_STATES, ID3D12CommandQueue, ID3D12Device, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::{
    DXGI_SWAP_CHAIN_DESC1, IDXGIFactory2, IDXGISwapChain3, IDXGISwapChain4,
};
use windows::core::{GUID, Interface};

type Handle = *mut c_void;
type LogFn = unsafe extern "C" fn(*const c_char, u32, *mut c_void);

const SUCCESS: i32 = 0;
// xefg_swapchain.h, xefg_swapchain_d3d12.h, xell.h (XeSS SDK 3.0).
const INIT_INVERTED_DEPTH: u32 = 1 << 0;
const INIT_HIGH_RES_MV: u32 = 1 << 2;
const INIT_JITTERED_MV: u32 = 1 << 4;
const RES_HUDLESS_COLOR: u32 = 0;
const RES_DEPTH: u32 = 1;
const RES_MOTION_VECTOR: u32 = 2;
const RV_ONLY_NOW: u32 = 1;
const UI_MODE_BACKBUFFER_HUDLESS: u32 = 4;
const LOG_WARNING: u32 = 2;
const XELL_SIMULATION_START: u32 = 0;
const XELL_SIMULATION_END: u32 = 1;
const XELL_RENDERSUBMIT_START: u32 = 2;
const XELL_RENDERSUBMIT_END: u32 = 3;
const XELL_PRESENT_START: u32 = 4;
const XELL_PRESENT_END: u32 = 5;

#[repr(C)]
struct InitParams {
    application_swap_chain: *mut c_void,
    init_flags: u32,
    max_interpolated_frames: u32,
    creation_node_mask: u32,
    visible_node_mask: u32,
    temp_buffer_heap: *mut c_void,
    buffer_heap_offset: u64,
    temp_texture_heap: *mut c_void,
    texture_heap_offset: u64,
    pipeline_library: *mut c_void,
    ui_mode: u32,
}

#[repr(C)]
struct ResourceData {
    kind: u32,
    validity: u32,
    base: [u32; 2],
    size: [u32; 2],
    resource: *mut c_void,
    incoming_state: i32,
}

#[repr(C)]
struct FrameConstants {
    view: [f32; 16],
    projection: [f32; 16],
    jitter: [f32; 2],
    motion_scale: [f32; 2],
    reset_history: u32,
    frame_render_time: f32,
}

#[repr(C)]
#[derive(Default)]
struct PresentStatus {
    frames_presented: u32,
    frame_gen_result: i32,
    is_frame_gen_enabled: u32,
}

#[repr(C)]
#[derive(Default)]
struct Properties {
    required_descriptor_count: u32,
    temp_buffer_heap_size: u64,
    temp_texture_heap_size: u64,
    constant_buffer_size: u64,
    max_supported_interpolations: u32,
}

#[repr(C)]
#[derive(Default)]
struct Version {
    major: u16,
    minor: u16,
    patch: u16,
    reserved: u16,
}

#[repr(C)]
struct SleepParams {
    minimum_interval_us: u32,
    bits: u32,
}

const _: () = {
    assert!(size_of::<InitParams>() == 72);
    assert!(size_of::<ResourceData>() == 40);
    assert!(size_of::<FrameConstants>() == 152);
    assert!(size_of::<Properties>() == 40);
};

struct Api {
    create: unsafe extern "C" fn(*mut c_void, *mut Handle) -> i32,
    destroy: unsafe extern "C" fn(Handle) -> i32,
    xell_destroy: unsafe extern "C" fn(Handle) -> i32,
    set_logging: unsafe extern "C" fn(Handle, u32, LogFn, *mut c_void) -> i32,
    set_latency: unsafe extern "C" fn(Handle, Handle) -> i32,
    init_from_desc: unsafe extern "C" fn(
        Handle,
        HWND,
        *const DXGI_SWAP_CHAIN_DESC1,
        *const c_void,
        *mut c_void,
        *mut c_void,
        *const InitParams,
    ) -> i32,
    swap_chain_ptr: unsafe extern "C" fn(Handle, *const GUID, *mut *mut c_void) -> i32,
    properties: unsafe extern "C" fn(Handle, *mut Properties) -> i32,
    set_interpolated: unsafe extern "C" fn(Handle, u32) -> i32,
    set_enabled: unsafe extern "C" fn(Handle, u32) -> i32,
    tag_resource: unsafe extern "C" fn(Handle, *mut c_void, u32, *const ResourceData) -> i32,
    tag_constants: unsafe extern "C" fn(Handle, u32, *const FrameConstants) -> i32,
    set_present_id: unsafe extern "C" fn(Handle, u32) -> i32,
    last_status: unsafe extern "C" fn(Handle, *mut PresentStatus) -> i32,
    xell_create: unsafe extern "C" fn(*mut c_void, *mut Handle) -> i32,
    xell_sleep_mode: unsafe extern "C" fn(Handle, *const SleepParams) -> i32,
    xell_marker: unsafe extern "C" fn(Handle, u32, u32) -> i32,
    xell_sleep: unsafe extern "C" fn(Handle, u32) -> i32,
}

static API: OnceLock<Result<Api, String>> = OnceLock::new();
static VERSION: OnceLock<String> = OnceLock::new();

/// `LARP_XESS_FG`'s multiplier: 2 to 4; anything else, 0 (the menu decides).
fn by_env() -> u32 {
    static ASKED: OnceLock<u32> = OnceLock::new();
    *ASKED.get_or_init(|| multiplier(std::env::var("LARP_XESS_FG").ok().as_deref()))
}

/// The multiplier fixed by `LARP_XESS_FG` (the menu's frame generation then changes nothing).
pub(crate) fn by_variable() -> bool {
    by_env() > 0
}

/// XeSS generates by what was asked: by `LARP_XESS_FG`, or as the menu's named generator.
pub(crate) fn generating_named() -> bool {
    by_variable() || crate::dlssfg::xess_named()
}

/// The multiplier asked for now: `LARP_XESS_FG`'s, else the menu's frame generation (1: off), at most 4x.
fn asked() -> u32 {
    match by_env() {
        0 => (crate::dlssfg::asked_count() + 1).min(4),
        n => n,
    }
}

/// For the menu, with XeSS named but its swap chain not made: why.
pub(crate) fn why_not_live() -> String {
    match API.get() {
        Some(Err(why)) => format!("XeSS Frame Generation not there: {why}"),
        Some(Ok(_)) => "XeSS Frame Generation could not make its swap chain (see the log)".into(),
        None => "XeSS Frame Generation starts with the next start (it presents through its own swap chain)".into(),
    }
}

fn multiplier(value: Option<&str>) -> u32 {
    value
        .and_then(|v| v.trim().trim_end_matches(['x', 'X']).parse().ok())
        .filter(|n| (2..=4).contains(n))
        .unwrap_or(0)
}

#[test]
fn xefg_multiplier_is_opt_in_and_bounded() {
    for value in [None, Some("0"), Some("1"), Some("5x"), Some("on")] {
        assert_eq!(multiplier(value), 0);
    }
    assert_eq!(multiplier(Some(" 2X ")), 2);
    assert_eq!(multiplier(Some("4")), 4);
}

/// XeSS frame generation is asked for in this run (the upscaler dispatch then gathers its inputs): by
/// `LARP_XESS_FG`, or its swap chain made for the menu's choice.
pub(crate) fn requested() -> bool {
    by_variable() || on()
}

/// The frames shown to each of the title's while XeSS FG generates now (0: not generating).
static SHOWN_EACH: AtomicU32 = AtomicU32::new(0);
static GENERATED: AtomicU64 = AtomicU64::new(0);

/// For the overlay: XeSS FG's version and the multiplier while it generates.
pub(crate) fn shown_per_frame() -> u32 {
    SHOWN_EACH.load(Relaxed)
}

fn load() -> Result<Api, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW,
    };
    let open = |name: &str| -> Result<_, String> {
        use std::os::windows::ffi::OsStrExt;
        let path = crate::xess::sdk_path(name)?;
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: a terminated path.
        let module =
            unsafe { LoadLibraryExW(wide.as_ptr(), null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
        if module.is_null() {
            Err(format!("no {}", path.display()))
        } else {
            Ok(module)
        }
    };
    let xell = open("libxell.dll")?;
    let fg = open("libxess_fg.dll")?;
    let find = |m, name: &CStr| -> Result<usize, String> {
        // SAFETY: a loaded module and a terminated name.
        unsafe { GetProcAddress(m, name.as_ptr().cast()) }
            .map(|f| f as usize)
            .ok_or_else(|| format!("no {}", name.to_string_lossy()))
    };
    macro_rules! f {
        ($m:expr, $n:literal) => {
            // SAFETY: the SDK's export of the field's signature.
            unsafe { std::mem::transmute::<usize, _>(find($m, $n)?) }
        };
    }
    let mut v = Version::default();
    let get_version: unsafe extern "C" fn(*mut Version) -> i32 = f!(fg, c"xefgSwapChainGetVersion");
    // SAFETY: room for the answer.
    if unsafe { get_version(&mut v) } == SUCCESS {
        let _ = VERSION.set(format!("{}.{}.{}", v.major, v.minor, v.patch));
    }
    Ok(Api {
        create: f!(fg, c"xefgSwapChainD3D12CreateContext"),
        destroy: f!(fg, c"xefgSwapChainDestroy"),
        xell_destroy: f!(xell, c"xellDestroyContext"),
        set_logging: f!(fg, c"xefgSwapChainSetLoggingCallback"),
        set_latency: f!(fg, c"xefgSwapChainSetLatencyReduction"),
        init_from_desc: f!(fg, c"xefgSwapChainD3D12InitFromSwapChainDesc"),
        swap_chain_ptr: f!(fg, c"xefgSwapChainD3D12GetSwapChainPtr"),
        properties: f!(fg, c"xefgSwapChainGetProperties"),
        set_interpolated: f!(fg, c"xefgSwapChainSetNumInterpolatedFrames"),
        set_enabled: f!(fg, c"xefgSwapChainSetEnabled"),
        tag_resource: f!(fg, c"xefgSwapChainD3D12TagFrameResource"),
        tag_constants: f!(fg, c"xefgSwapChainTagFrameConstants"),
        set_present_id: f!(fg, c"xefgSwapChainSetPresentId"),
        last_status: f!(fg, c"xefgSwapChainGetLastPresentStatus"),
        xell_create: f!(xell, c"xellD3D12CreateContext"),
        xell_sleep_mode: f!(xell, c"xellSetSleepMode"),
        xell_marker: f!(xell, c"xellAddMarkerData"),
        xell_sleep: f!(xell, c"xellSleep"),
    })
}

fn api() -> Option<&'static Api> {
    match API.get_or_init(load) {
        Ok(api) => Some(api),
        Err(why) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    why,
                    "XeSS frame generation: not loaded; frames are presented as they are"
                );
            }
            None
        }
    }
}

unsafe extern "C" fn log(message: *const c_char, level: u32, _: *mut c_void) {
    if message.is_null() {
        return;
    }
    // SAFETY: the SDK passes a terminated message for the call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    if level >= 3 {
        tracing::warn!(%text, "XeSS frame generation");
    } else {
        tracing::info!(%text, "XeSS frame generation");
    }
}

/// The running context: XeSS FG's and XeLL's, the present id both carry, the flags it was made with.
pub(crate) struct Running {
    api: &'static Api,
    fg: Handle,
    xell: Handle,
    id: u32,
    flags: u32,
    enabled: bool,
    last_frame: Option<std::time::Instant>,
    /// The frames interpolated to each now (multiplier - 1), and the most the card offers.
    interpolated: u32,
    most: u32,
}

// SAFETY: used under the presenter's lock, one thread at a time.
unsafe impl Send for Running {}

static LIVE: AtomicBool = AtomicBool::new(false);

pub(crate) fn on() -> bool {
    LIVE.load(Relaxed)
}

impl Drop for Running {
    fn drop(&mut self) {
        LIVE.store(false, Relaxed);
        SHOWN_EACH.store(0, Relaxed);
        // SAFETY: the proxy has been released, and the presenter has drained its work.
        unsafe {
            if !self.fg.is_null() {
                (self.api.destroy)(self.fg);
            }
            if !self.xell.is_null() {
                (self.api.xell_destroy)(self.xell);
            }
        }
    }
}

/// Intel's proxy swap chain for `hwnd` in place of a plain one, when XeSS FG is asked for; `None` (asked for or
/// not) leaves the plain one to the caller. Depth inverted, motion vectors at render size without jitter: the
/// title's (1.0.2.1); a frame of another kind is presented without generation.
pub(crate) fn swap_chain(
    factory: &IDXGIFactory2,
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> Option<(IDXGISwapChain3, Running)> {
    // Read at the start: the menu's file is applied before the title makes its swap chain.
    if !generating_named() {
        return None;
    }
    let api = api()?;
    let mut r = Running {
        api,
        fg: null_mut(),
        xell: null_mut(),
        id: 1,
        flags: INIT_INVERTED_DEPTH,
        enabled: false,
        last_frame: None,
        interpolated: 0,
        most: 0,
    };
    // SAFETY: the host device and room for the handle.
    if unsafe { (api.xell_create)(device.as_raw(), &mut r.xell) } != SUCCESS || r.xell.is_null() {
        tracing::warn!("XeSS frame generation: XeLL could not be made; presenting without it");
        return None;
    }
    // SAFETY: a made XeLL context. Latency reduction on: XeSS FG generates nothing without it ("Latency reduction is
    // not enabled"); its sleep is called once a frame ([`tag`]).
    if unsafe {
        (api.xell_sleep_mode)(
            r.xell,
            &SleepParams {
                minimum_interval_us: 0,
                bits: 1,
            },
        )
    } != SUCCESS
    {
        tracing::warn!("XeSS frame generation: XeLL refused low latency mode");
        return None;
    }
    // SAFETY: as above.
    if unsafe { (api.create)(device.as_raw(), &mut r.fg) } < SUCCESS || r.fg.is_null() {
        tracing::warn!(
            "XeSS frame generation: not supported on this device; presenting without it"
        );
        return None;
    }
    let (fg, xell, flags) = (r.fg, r.xell, r.flags);
    let params = InitParams {
        application_swap_chain: null_mut(),
        init_flags: flags,
        // The most the card offers (a fixed number past it is refused: "invalid argument" off Intel cards, which
        // offer one); the multiplier asked is set below within it.
        max_interpolated_frames: u32::MAX,
        creation_node_mask: 0,
        visible_node_mask: 0,
        temp_buffer_heap: null_mut(),
        buffer_heap_offset: 0,
        temp_texture_heap: null_mut(),
        texture_heap_offset: 0,
        pipeline_library: null_mut(),
        ui_mode: UI_MODE_BACKBUFFER_HUDLESS,
    };
    let mut chain = null_mut();
    // SAFETY: live handles; the description, factory and queue outlive the call.
    let code = unsafe {
        (api.set_logging)(fg, LOG_WARNING, log, null_mut());
        let latency = (api.set_latency)(fg, xell);
        if latency != SUCCESS {
            tracing::warn!(latency, "XeSS frame generation: could not attach XeLL");
            return None;
        }
        let code = (api.init_from_desc)(
            fg,
            hwnd,
            desc,
            null(),
            queue.as_raw(),
            factory.as_raw(),
            &params,
        );
        if code == SUCCESS {
            (api.swap_chain_ptr)(fg, &IDXGISwapChain4::IID, &mut chain)
        } else {
            code
        }
    };
    if code != SUCCESS || chain.is_null() {
        tracing::warn!(
            code,
            "XeSS frame generation: its swap chain could not be made; presenting without it"
        );
        return None;
    }
    let mut props = Properties::default();
    // SAFETY: a made context and room for the answer.
    if unsafe { (api.properties)(fg, &mut props) } != SUCCESS
        || props.max_supported_interpolations == 0
    {
        tracing::warn!("XeSS frame generation: the SDK reported no supported interpolation count");
        if !chain.is_null() {
            // SAFETY: release the proxy reference returned by the SDK.
            drop(unsafe { IDXGISwapChain4::from_raw(chain) });
        }
        return None;
    }
    // At least one: frame generation off in the menu pauses it ([`tag`]) rather than asking for none.
    let interpolated = (asked().max(2) - 1).min(props.max_supported_interpolations);
    // SAFETY: as above.
    let proxy = unsafe { IDXGISwapChain4::from_raw(chain) }.cast().ok()?;
    if unsafe { (api.set_interpolated)(fg, interpolated) } != SUCCESS {
        tracing::warn!(
            interpolated,
            "XeSS frame generation: the SDK refused the multiplier"
        );
        return None;
    }
    tracing::info!(
        version = VERSION.get().map_or("?", String::as_str),
        asked = asked(),
        most = props.max_supported_interpolations + 1,
        multiplier = interpolated + 1,
        "XeSS frame generation: its swap chain presents"
    );
    r.interpolated = interpolated;
    r.most = props.max_supported_interpolations;
    LIVE.store(true, Relaxed);
    Some((proxy, r))
}

/// Tags the frame about to be presented, on `list` (the one that copies it into the back buffer): its depth and
/// motion vectors, `hudless` (the picture before the interface planes, in `hudless_state`, `size`) and constants.
/// Without inputs (no dispatch of the layer's upscaler this frame) generation pauses.
pub(crate) fn tag(
    r: &mut Running,
    list: &crate::host::HostList,
    hudless: Option<(&ID3D12Resource, D3D12_RESOURCE_STATES)>,
    size: [u32; 2],
) {
    let api = r.api;
    let id = r.id;
    // SAFETY: a live XeLL context; the frame's sleep, then its markers.
    unsafe {
        (api.xell_sleep)(r.xell, id);
        for marker in [
            XELL_SIMULATION_START,
            XELL_SIMULATION_END,
            XELL_RENDERSUBMIT_START,
        ] {
            (api.xell_marker)(r.xell, id, marker);
        }
    }
    let now = std::time::Instant::now();
    let elapsed_ms = r
        .last_frame
        .replace(now)
        .map_or(0.0, |prev| now.duration_since(prev).as_secs_f32() * 1000.0);
    let input = crate::dlssfg::take_for_xefg();
    // Off in the menu (frame generation off, or another generator named): presented as it is.
    let multiplier = asked();
    if !generating_named() || multiplier < 2 {
        set_enabled(api, r, false);
        return;
    }
    let interpolated = (multiplier - 1).min(r.most);
    if interpolated != r.interpolated {
        // SAFETY: a live context.
        if unsafe { (api.set_interpolated)(r.fg, interpolated) } == SUCCESS {
            tracing::info!(multiplier = interpolated + 1, "XeSS frame generation: multiplier changed");
            r.interpolated = interpolated;
        }
    }
    let (Some(input), Some((hudless, hudless_state))) = (input, hudless) else {
        COUNTS[NO_INPUTS].fetch_add(1, Relaxed);
        set_enabled(api, r, false);
        return;
    };
    let want = (if input.depth_inverted {
        INIT_INVERTED_DEPTH
    } else {
        0
    }) | (if input.vectors_jittered {
        INIT_JITTERED_MV
    } else {
        0
    }) | (if input.vectors_at_output {
        INIT_HIGH_RES_MV
    } else {
        0
    });
    if want != r.flags {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                made = r.flags,
                frame = want,
                "XeSS frame generation: the frame's motion vectors or depth are of another kind; presented as they are (said once)"
            );
        }
        set_enabled(api, r, false);
        return;
    }
    let tag = |kind: u32, res: &ID3D12Resource, size: [u32; 2], state: D3D12_RESOURCE_STATES| {
        ResourceData {
            kind,
            validity: RV_ONLY_NOW,
            base: [0, 0],
            size,
            resource: res.as_raw(),
            incoming_state: state.0,
        }
    };
    let rest = crate::dlssfg::XEFG_INPUT_STATE;
    list.keep(hudless);
    list.keep(&input.depth);
    list.keep(&input.vectors);
    let (view, projection) = input.camera;
    let constants = FrameConstants {
        view,
        projection,
        jitter: input.jitter,
        motion_scale: input.vectors_scale,
        reset_history: u32::from(input.reset || !r.enabled),
        frame_render_time: elapsed_ms,
    };
    let raw = list.list.as_raw();
    // SAFETY: a live context and an open list; the resources live until the list has run (the frame's copies are
    // kept by the next frame's dispatch only after this present).
    let code = unsafe {
        let mut code = (api.tag_resource)(
            r.fg,
            raw,
            id,
            &tag(RES_DEPTH, &input.depth, input.render, rest),
        );
        if code == SUCCESS {
            code = (api.tag_resource)(
                r.fg,
                raw,
                id,
                &tag(RES_MOTION_VECTOR, &input.vectors, input.vectors_size, rest),
            );
        }
        if code == SUCCESS {
            code = (api.tag_resource)(
                r.fg,
                raw,
                id,
                &tag(RES_HUDLESS_COLOR, hudless, size, hudless_state),
            );
        }
        if code == SUCCESS {
            code = (api.tag_constants)(r.fg, id, &constants);
        }
        code
    };
    if code != SUCCESS {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                code,
                "XeSS frame generation: a frame could not be tagged; presented as it is (said once)"
            );
        }
        set_enabled(api, r, false);
        return;
    }
    COUNTS[TAGGED].fetch_add(1, Relaxed);
    set_enabled(api, r, true);
}

/// For the status line ([`report`]): frames tagged, frames without the upscaler's inputs, presents, presents that
/// showed generated frames, and the last present's result and enabled flag from XeSS FG.
const TAGGED: usize = 0;
const NO_INPUTS: usize = 1;
const PRESENTS: usize = 2;
const WITH_GENERATED: usize = 3;
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static LAST_RESULT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
static LAST_ENABLED: AtomicU32 = AtomicU32::new(0);

/// Every 5 s while XeSS FG runs: what it was given and what it answered, so a "waiting" overlay says why.
fn report() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    match *last {
        Some(at) if now.duration_since(at) < std::time::Duration::from_secs(5) => return,
        None => {
            *last = Some(now);
            return;
        }
        _ => *last = Some(now),
    }
    let [tagged, no_inputs, presents, with_generated] =
        COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    tracing::info!(
        presents,
        tagged,
        no_upscaler_inputs = no_inputs,
        with_generated,
        last_result = LAST_RESULT.load(Relaxed),
        reported_enabled = LAST_ENABLED.load(Relaxed),
        "XeSS frame generation: status over the last 5 s"
    );
}

fn set_enabled(api: &Api, r: &mut Running, on: bool) {
    if r.enabled != on {
        // SAFETY: a live context.
        let result = unsafe { (api.set_enabled)(r.fg, u32::from(on)) };
        if result == SUCCESS {
            r.enabled = on;
        } else {
            tracing::warn!(
                result,
                on,
                "XeSS frame generation: enable state could not be changed"
            );
        }
        if !on {
            SHOWN_EACH.store(0, Relaxed);
        }
    }
}

/// Right before the present call: the frame's id handed to the swap chain.
pub(crate) fn before_present(r: &Running) {
    let api = r.api;
    // SAFETY: live contexts.
    unsafe {
        (api.xell_marker)(r.xell, r.id, XELL_RENDERSUBMIT_END);
        (api.set_present_id)(r.fg, r.id);
        (api.xell_marker)(r.xell, r.id, XELL_PRESENT_START);
    }
}

/// Right after the present call: what the present showed.
pub(crate) fn after_present(r: &mut Running, succeeded: bool) {
    let api = r.api;
    let mut status = PresentStatus::default();
    // SAFETY: live contexts and room for the answer.
    unsafe {
        (api.xell_marker)(r.xell, r.id, XELL_PRESENT_END);
        if succeeded {
            (api.last_status)(r.fg, &mut status);
        }
    }
    r.id = r.id.wrapping_add(1);
    COUNTS[PRESENTS].fetch_add(1, Relaxed);
    if status.frames_presented > 1 {
        COUNTS[WITH_GENERATED].fetch_add(1, Relaxed);
    }
    LAST_RESULT.store(status.frame_gen_result, Relaxed);
    LAST_ENABLED.store(status.is_frame_gen_enabled, Relaxed);
    report();
    if r.enabled && status.frame_gen_result < 0 {
        tracing::warn!(
            result = status.frame_gen_result,
            "XeSS frame generation: generating failed; paused for this frame"
        );
        set_enabled(api, r, false);
        return;
    }
    SHOWN_EACH.store(status.frames_presented, Relaxed);
    if status.frames_presented > 1 {
        crate::overlay::perf::presented_besides(status.frames_presented - 1);
        if GENERATED.fetch_add(u64::from(status.frames_presented - 1), Relaxed) == 0 {
            tracing::info!(
                shown = status.frames_presented,
                "XeSS frame generation: generating"
            );
        }
    }
}

/// The HUD-less picture at the back buffer's size, for a frame whose first plane is drawn scaled into a larger
/// picture (the title's world at the render size it was given under an interface plane at its display size): XeSS FG
/// refuses a HUD-less picture of another size than the back buffer ("hudless and backbuffer resource resolutions must
/// match"). The present copies the back buffer into it after the first plane and before the others; at rest it is a
/// shader resource ([`HUDLESS_REST`]). One for every frame: the queue runs their copies and XeSS FG's reads in order.
static HUDLESS: Mutex<Option<(ID3D12Resource, u64, u32, i32)>> = Mutex::new(None);

/// The state [`hudless_like`]'s texture rests in between presents.
pub(crate) const HUDLESS_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(0x40 | 0x80);

/// A texture like the back buffer `back` (its size and format, no other use), made once per size and format.
pub(crate) fn hudless_like(back: &ID3D12Resource) -> Option<ID3D12Resource> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_NONE;
    // SAFETY: a live resource.
    let mut desc = unsafe { back.GetDesc() };
    let mut slot = HUDLESS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((texture, ..)) = slot
        .as_ref()
        .filter(|(_, w, h, f)| (*w, *h, *f) == (desc.Width, desc.Height, desc.Format.0))
    {
        return Some(texture.clone());
    }
    desc.Flags = D3D12_RESOURCE_FLAG_NONE;
    desc.Alignment = 0;
    let made = crate::dlssfg::texture(&desc, HUDLESS_REST)?;
    tracing::info!(
        width = desc.Width,
        height = desc.Height,
        format = desc.Format.0,
        "XeSS frame generation: HUD-less picture made at the back buffer's size"
    );
    *slot = Some((made.clone(), desc.Width, desc.Height, desc.Format.0));
    Some(made)
}
