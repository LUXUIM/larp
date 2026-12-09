//! AMD Radeon Anti-Lag 2 (the F10 menu's option, or `LARP_ANTILAG2=1`; off
//! by default): asks the AMD driver (`amdxc64.dll`,
//! `AmdExtD3DCreateInterface`) to pace each frame's game tick right before
//! the title reads input.
//!
//! Ported from `eikkapine/jaxe` snapshot `amd` `09023980`, via RedHex
//! `9ef8e0d3`; brought in line with AMD's `ffx_antilag2_dx12.h`
//! (`GPUOpen-LibrariesAndSDKs/AntiLag2-SDK`).
//!
//! The SDK's calls, as its header has them, and where each is made here:
//!
//! - `Update` immediately before the application reads the frame's input:
//!   the start of a game tick on the title's update thread ([`tick_start`],
//!   from `apps/larp` `hooks::ingame_ticking`, before `reflex::tick_begin`).
//!   The submit thread runs the frame a tick or two after the update that
//!   read the input, so a call there would pace the wrong frame; the update
//!   thread is where Reflex sleeps for the same reason ([`crate::reflex`]).
//!   `Update` gives the driver the mode (an `APIData_v1`) only when it
//!   changes, and at every frame calls the interface with no data: that
//!   call is the one that inserts the latency-reducing delay.
//! - `MarkEndOfFrameRendering` once the frame's rendering is submitted and
//!   before frame generation presents ([`end_of_frame`], from
//!   [`crate::dlssfg`]'s present, while frames are generated).
//! - `SetFrameGenFrameType` just before each present, saying whether the
//!   picture shown is a generated one ([`frame_type`], from
//!   [`crate::dlssfg`]'s presents). FSR 3.1.1's own swap chain makes this
//!   call for an application; this layer presents generated frames itself,
//!   so it makes it.
//!
//! Outside the game (menus, the loading screen) no tick runs and the driver
//! is not called: the last mode it was given stands until the next tick.
//!
//! - Off by default: nothing is looked for, loaded or called until the
//!   option is asked for ([`set`], from the settings at start or from the
//!   menu while the title runs). The ask reaches the driver at the next
//!   game tick; turning it off gives the driver `MODE_OFF` at that tick,
//!   once, and then nothing more (the interface stays, unused).
//! - Off by itself while frame generation runs (the driver is told off once
//!   as soon as frames are generated, and on again once they stop), unless
//!   `LARP_ANTILAG2_FG=1` asks for the SDK's pairing with it (the two calls
//!   above; experimental: on an RX 9070 XT with FSR FG 4.0.2 it presented
//!   once every 200 ms).
//! - A silent no-op, logged once, when the AMD driver extension is
//!   unavailable: a card of another make (`amdxc64.dll` not loaded) or a
//!   driver that does not export `AmdExtD3DCreateInterface`/refuses the
//!   interface. The tick path then costs one atomically-loaded flag.
//!
//! Windows only; on other targets the module is empty (the caller is the
//! Windows-only title hook in `apps/larp`).

#![cfg(windows)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, PoisonError};

use windows::core::{GUID, HRESULT, Interface};

/// `IAmdExtAntiLagApi` (`44085fbe-e839-40c5-bf38-0ebc5ab4d0a6`).
const IID_ANTI_LAG: GUID = GUID::from_u128(0x44085fbe_e839_40c5_bf38_0ebc5ab4d0a6);

/// SDK `APIData_v1`: 32 bytes. Sets the mode (and the frame cap).
#[repr(C)]
struct ApiDataV1 {
    size: u32,
    version: u32,
    /// [`MODE_ON`] or [`MODE_OFF`].
    mode: u32,
    control: *const u8,
    control_len: u32,
    max_fps: u32,
}
const _: () = assert!(std::mem::size_of::<ApiDataV1>() == 32);

/// SDK `APIData_v2`: 176 bytes. Frame generation's signals.
#[repr(C)]
struct ApiDataV2 {
    size: u32,
    version: u32,
    /// The SDK's `Flags` bit field: [`SIGNAL_FG_FRAME_TYPE`],
    /// [`IS_INTERPOLATED_FRAME`], [`SIGNAL_END_OF_FRAME`].
    flags: u32,
    frame_index: u64,
    reserved: [u64; 19],
}
const _: () = assert!(std::mem::size_of::<ApiDataV2>() == 176);
const _: () = assert!(std::mem::offset_of!(ApiDataV2, frame_index) == 16);

/// `APIData_v2::Flags` bits (bits 0 and 1 are unused).
const SIGNAL_FG_FRAME_TYPE: u32 = 1 << 2;
const IS_INTERPOLATED_FRAME: u32 = 1 << 3;
const SIGNAL_END_OF_FRAME: u32 = 1 << 5;

/// The SDK's modes (`ffx_antilag2_dx12.h`: 1 on, 2 off).
const MODE_ON: u32 = 1;
const MODE_OFF: u32 = 2;

impl ApiDataV1 {
    fn mode(mode: u32) -> ApiDataV1 {
        ApiDataV1 { size: 32, version: 1, mode, control: std::ptr::null(), control_len: 0, max_fps: 0 }
    }
}

impl ApiDataV2 {
    fn flags(flags: u32) -> ApiDataV2 {
        ApiDataV2 { size: 176, version: 2, flags, frame_index: 0, reserved: [0; 19] }
    }
}

/// `IUnknown` + `UpdateAntiLagState`.
#[repr(C)]
struct Vtbl {
    _query: usize,
    _add_ref: usize,
    release: unsafe extern "system" fn(this: *mut c_void) -> u32,
    update: unsafe extern "system" fn(this: *mut c_void, data: *mut c_void) -> HRESULT,
}

// The presenter calls the SDK's frame-type helper with this persistent context.
// That helper reads only the interface pointer; Rust owns the live mode.
#[repr(C)]
struct Api(*mut c_void, bool, u32);
const _: () = assert!(std::mem::size_of::<Api>() == 16);

// SAFETY: a driver interface the SDK calls from the update, render and
// present threads alike (its header takes no lock); mode changes are made
// with GIVING held.
unsafe impl Send for Api {}
// SAFETY: shared through the OnceLock; see `Send`.
unsafe impl Sync for Api {}

impl Api {
    /// `UpdateAntiLagState` with `data` (null: the frame's delay).
    fn call(&self, data: *mut c_void) -> HRESULT {
        // SAFETY: live interface returned by AmdExtD3DCreateInterface; first word is its vtable;
        // `data` is null or lives through the call.
        unsafe {
            let vtbl = *(self.0 as *const *const Vtbl);
            ((*vtbl).update)(self.0, data)
        }
    }

    /// The SDK's `Update` state part: the mode (and no frame cap). Only when
    /// it changes, as the SDK asks.
    fn set_mode(&self, mode: u32) -> HRESULT {
        let mut data = ApiDataV1::mode(mode);
        self.call((&raw mut data).cast())
    }

    /// The SDK's `Update` per-frame part: the call without data, which
    /// inserts the latency-reducing delay (none while the mode is off).
    /// `S_FALSE` counts as success, as in the SDK.
    fn delay(&self) -> HRESULT {
        let hr = self.call(std::ptr::null_mut());
        if hr.0 == 1 { HRESULT(0) } else { hr }
    }

    /// The SDK's `SetFrameGenParamsInternal`.
    fn signal(&self, flags: u32) -> HRESULT {
        let mut data = ApiDataV2::flags(flags);
        self.call((&raw mut data).cast())
    }
}

impl Drop for Api {
    fn drop(&mut self) {
        // SAFETY: `Api` owns the one reference AmdExtD3DCreateInterface handed
        // out; releasing it once here frees an interface `create()` refused.
        unsafe {
            let vtbl = *(self.0 as *const *const Vtbl);
            ((*vtbl).release)(self.0);
        }
    }
}

/// What the layer's settings ask for: off until they give a value (the
/// file, `LARP_ANTILAG2`, or the F10 menu, through `larp_hle::settings`).
static WANTED: AtomicBool = AtomicBool::new(false);
/// The mode last given to the driver ([`MODE_ON`] or [`MODE_OFF`]),
/// [`NONE`] before the first tick that gave one.
static GIVEN: AtomicU32 = AtomicU32::new(NONE);
const NONE: u32 = u32::MAX;
/// Serializes mode changes (never held over the frame's delay, which
/// sleeps in the driver while the present thread signals).
static GIVING: Mutex<()> = Mutex::new(());

/// Asks for Anti-Lag 2 (`on`) or for it off, from any thread at any time:
/// the settings do this at start and the menu while the title runs. The
/// driver hears it at the next game tick; while off, nothing is loaded.
pub fn set(on: bool) {
    WANTED.store(on, Relaxed);
}

/// For the settings menu: how Anti-Lag 2 stands now. Empty while it runs;
/// otherwise why it cannot, or where the last change went.
pub fn status() -> String {
    if crate::xefg::on() {
        return "XeLL handles latency reduction while XeSS Frame Generation is active".into();
    }
    if !wanted() {
        return String::new();
    }
    if let Some(Err(why)) = API.get() {
        return larp_core::i18n::format("status.not_there", &[why]);
    }
    if generating() && !paired() {
        return larp_core::i18n::text("status.antilag2_frame_generation").to_owned();
    }
    match API.get() {
        Some(Ok(_)) if GIVEN.load(Relaxed) == MODE_ON => String::new(),
        _ => larp_core::i18n::text("status.antilag2_next_tick").to_owned(),
    }
}

/// For the F9 panel: `None` while Anti-Lag 2 is not asked for (or XeLL stands in for it); else the key of a
/// word for how it stands: on, paused while frame generation paces the queue, not available (the driver gave
/// no interface; the menu and the log say why), or waiting for the game tick that hands it to the driver.
pub(crate) fn panel_state() -> Option<&'static str> {
    if crate::xefg::on() || !wanted() {
        return None;
    }
    Some(match API.get() {
        Some(Err(_)) => "perf.antilag_unavailable",
        _ if generating() && !paired() => "perf.antilag_paused",
        Some(Ok(_)) if GIVEN.load(Relaxed) == MODE_ON => "menu.choice.on",
        _ => "perf.antilag_waiting",
    })
}

/// The mode a tick gives the driver: on while asked for, except while frame
/// generation runs and the pairing with it (`LARP_ANTILAG2_FG=1`) is not
/// asked for. Without the pairing the driver is told off once as soon as
/// frames are generated and on again once they stop, as before: with the
/// SDK's frame generation signals, a run on an RX 9070 XT (FSR FG 4.0.2)
/// presented once every 200 ms in the world.
pub(crate) fn mode_for(wanted: bool, generating: bool, paired: bool) -> u32 {
    if wanted && (!generating || paired) { MODE_ON } else { MODE_OFF }
}

/// `LARP_ANTILAG2_FG=1`: Anti-Lag 2 stays on while frames are generated,
/// with the SDK's frame generation signals ([`end_of_frame`],
/// [`frame_type`]). Off by default: `dlssfg`'s half-interval hold on
/// `Shown::Kept` creates a positive feedback loop with `amdxc64.dll`'s
/// pacer (~192 ms sleep clamp).
static PROXY_BOUND: AtomicBool = AtomicBool::new(false);

fn paired() -> bool {
    if crate::fsrfg::proxy_requested() && !PROXY_BOUND.load(Relaxed) {
        return false;
    }
    pairing_requested()
}

fn pairing_requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_ANTILAG2_FG").is_ok_and(|v| v.trim() == "1"))
}

/// Whether frames are being generated: the same condition `crate::dlssfg`
/// takes its generation gate by.
///
/// - larp's own NGX/FSR path: a count was taken at a present
///   (`generated_each() != 0`);
/// - Streamline's DLSS-G: it owns the frame generation and a count is asked
///   for (`slfg::live() && dlssfg::asked_count() != 0`).
fn generating() -> bool {
    crate::dlssfg::generated_each() != 0
        || (crate::slfg::live() && crate::dlssfg::asked_count() != 0)
}

fn wanted() -> bool {
    if crate::xefg::on() { return false; }
    WANTED.load(Relaxed)
}

/// The driver's interface, or why there is none; looked for at the first
/// tick that asks for it, and never while the option is off.
static API: OnceLock<Result<Api, String>> = OnceLock::new();

/// The driver's interface: `make` allows the first call to create it.
fn api(make: bool) -> Option<&'static Api> {
    let loaded = if make {
        API.get_or_init(|| {
            let made = crate::host::host()
                .map(|h| h.device.clone())
                .ok_or_else(|| "no host device".to_owned())
                .and_then(|device| create(&device));
            match &made {
                Ok(_) => tracing::info!("Anti-Lag 2 active"),
                Err(why) => tracing::info!("Anti-Lag 2 requested but unavailable: {why}"),
            }
            made
        })
    } else {
        API.get()?
    };
    loaded.as_ref().ok()
}

fn create(device: &windows::Win32::Graphics::Direct3D12::ID3D12Device) -> Result<Api, String> {
    use windows::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    use windows::core::s;
    type Create = unsafe extern "system" fn(
        outer: *mut c_void,
        riid: *const GUID,
        out: *mut *mut c_void,
    ) -> HRESULT;
    // SAFETY: queries already-loaded AMD D3D12 user-mode driver DLL.
    let module = unsafe { GetModuleHandleA(s!("amdxc64.dll")) }
        .map_err(|_| "amdxc64.dll not loaded".to_owned())?;
    // SAFETY: resolves documented AMD extension factory export.
    let proc = unsafe { GetProcAddress(module, s!("AmdExtD3DCreateInterface")) }
        .ok_or_else(|| "driver does not export AmdExtD3DCreateInterface".to_owned())?;
    // SAFETY: matches AMD Anti-Lag 2 SDK factory signature.
    let create_fn: Create = unsafe { std::mem::transmute(proc) };
    let mut out = std::ptr::null_mut();
    // SAFETY: host D3D12 device passed as outer IUnknown; out is local stack storage.
    let hr = unsafe { create_fn(device.as_raw(), &IID_ANTI_LAG, &mut out) };
    if hr.is_err() || out.is_null() {
        return Err(format!("driver returned no IAmdExtAntiLagApi ({hr:?})"));
    }
    let api = Api(out, false, 0);
    // The SDK's `Initialize`: off until the first `Update` turns it on.
    let hr = api.set_mode(MODE_OFF);
    if hr.is_err() {
        return Err(format!("driver refused Anti-Lag 2 initialization ({hr:?})"));
    }
    Ok(api)
}

/// One game tick's start, on the title's update thread, before the tick
/// reads the pad: the SDK's `Update`. The mode is given when it changes;
/// while on, the driver's delay is taken at every tick.
///
/// Outside the game there is no tick, so the driver is not called there;
/// the last mode it was given stands. Turning the option off (the menu) is
/// given at the next tick, once, and then nothing.
pub fn tick_start() {
    let wanted = wanted();
    // Off, and the driver is not on (never told, or already told off):
    // nothing to load or take back. This is all a tick costs without the
    // option, before and after it was ever on.
    if !wanted && GIVEN.load(Relaxed) != MODE_ON {
        return;
    }
    let mode = mode_for(wanted, generating(), paired());
    {
        let _one = GIVING.lock().unwrap_or_else(PoisonError::into_inner);
        let given = GIVEN.load(Relaxed);
        // Only a tick that asks for Anti-Lag 2 may create the interface.
        let Some(api) = api(wanted) else {
            return;
        };
        if given != mode {
            let hr = api.set_mode(mode);
            if hr.is_err() {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!(?hr, mode, "Anti-Lag 2: the driver refused a mode (said once)"));
                return;
            }
            if given != NONE || mode == MODE_ON {
                tracing::info!("Anti-Lag 2 {}", if mode == MODE_ON { "on" } else { "off" });
            }
            GIVEN.store(mode, Relaxed);
        }
    }
    if mode != MODE_ON {
        return;
    }
    // The frame's delay, outside GIVING: the driver may sleep here.
    if let Some(api) = api(false) {
        let t0 = std::time::Instant::now();
        let hr = api.delay();
        let waited_us = t0.elapsed().as_micros() as u64;
        record_delay(waited_us, generating());
        if hr.is_err() {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(?hr, "Anti-Lag 2: the driver refused a tick's delay (said once)"));
        }
    }
}

fn record_delay(waited_us: u64, fg: bool) {
    use std::sync::atomic::AtomicU64;
    static TICKS: AtomicU64 = AtomicU64::new(0);
    static TOTAL_US: AtomicU64 = AtomicU64::new(0);
    static MAX_US: AtomicU64 = AtomicU64::new(0);
    static LAST_LOG: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    TICKS.fetch_add(1, Relaxed);
    TOTAL_US.fetch_add(waited_us, Relaxed);
    MAX_US.fetch_max(waited_us, Relaxed);
    if let Ok(mut last) = LAST_LOG.try_lock() {
        let now = std::time::Instant::now();
        let due = match *last {
            Some(prev) => now.duration_since(prev) >= std::time::Duration::from_secs(5),
            None => {
                *last = Some(now);
                false
            }
        };
        if due {
            *last = Some(now);
            let ticks = TICKS.swap(0, Relaxed);
            let total_us = TOTAL_US.swap(0, Relaxed);
            let max_us = MAX_US.swap(0, Relaxed);
            if ticks > 0 {
                let avg_ms = (total_us as f64) / (ticks as f64 * 1000.0);
                let max_ms = (max_us as f64) / 1000.0;
                tracing::info!(
                    ticks,
                    fg,
                    avg_delay_ms = format_args!("{avg_ms:.2}"),
                    max_delay_ms = format_args!("{max_ms:.2}"),
                    "Anti-Lag 2 pacing (5 s)"
                );
            }
        }
    }
}

/// The interface while the driver was last given [`MODE_ON`] and the
/// pairing with frame generation is asked for: frame generation's signals
/// are sent only then.
fn running() -> Option<&'static Api> {
    if crate::xefg::on() { return None; }
    if GIVEN.load(Relaxed) != MODE_ON || !paired() {
        return None;
    }
    api(false)
}

/// The SDK's DX12 swap chain forwards private data to its actual presenter.
pub(crate) fn bind_fsr_presenter(chain: &windows::Win32::Graphics::Dxgi::IDXGISwapChain3) -> bool {
    const KEY: GUID = GUID::from_u128(0x5083ae5b_8070_4fca_8ee5_3582dd367d13);
    #[repr(C)]
    struct PresenterData {
        context: *const Api,
        enabled: u8,
        padding: [u8; 7],
    }
    if !wanted() || !pairing_requested() {
        return false;
    }
    let Some(api) = api(false) else { return false };
    let data = PresenterData { context: api, enabled: 1, padding: [0; 7] };
    // SAFETY: DXGI copies the bytes; API is process-static.
    let result = unsafe { chain.SetPrivateData(&KEY, std::mem::size_of_val(&data) as u32, (&raw const data).cast()) };
    if result.is_ok() {
        PROXY_BOUND.store(true, Relaxed);
        tracing::info!("Anti-Lag 2: registered with AMD's FSR presenter");
        true
    } else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(?result, "Anti-Lag 2: AMD FSR presenter registration failed"));
        false
    }
}

pub(crate) fn unbind_fsr_presenter() {
    PROXY_BOUND.store(false, Relaxed);
}

/// The SDK's `MarkEndOfFrameRendering`: the title's frame is submitted and
/// frame generation is about to present it and the frames generated from
/// it. On the thread that presents the title's frame.
pub(crate) fn end_of_frame() {
    if let Some(api) = running() {
        signal_said(api, SIGNAL_END_OF_FRAME, "end of frame");
    }
}

/// The SDK's `SetFrameGenFrameType`: the present about to be made shows a
/// generated picture (`interpolated`) or the title's own. Just before the
/// present, on the thread that makes it.
pub(crate) fn frame_type(interpolated: bool) {
    if let Some(api) = running() {
        signal_said(api, frame_type_flags(interpolated), "frame type");
    }
}

fn frame_type_flags(interpolated: bool) -> u32 {
    SIGNAL_FG_FRAME_TYPE | if interpolated { IS_INTERPOLATED_FRAME } else { 0 }
}

fn signal_said(api: &Api, flags: u32, what: &str) {
    let hr = api.signal(flags);
    if hr.is_err() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(?hr, what, "Anti-Lag 2: the driver refused a frame generation signal (said once)"));
    }
}

#[cfg(test)]
mod tests {
    use super::{
        IS_INTERPOLATED_FRAME, MODE_OFF, MODE_ON, SIGNAL_END_OF_FRAME, SIGNAL_FG_FRAME_TYPE, frame_type_flags, mode_for,
        set, wanted,
    };

    #[test]
    fn antilag2_starts_off_is_asked_and_yields_to_framegen_unless_paired() {
        // Off until the settings ask; asking loads nothing.
        assert!(!wanted());
        set(true);
        assert!(wanted());
        set(false);
        assert!(!wanted());

        // (wanted, generating, paired)
        assert_eq!(mode_for(true, false, false), MODE_ON);
        assert_eq!(mode_for(true, true, false), MODE_OFF);
        assert_eq!(mode_for(true, true, true), MODE_ON);
        assert_eq!(mode_for(false, false, true), MODE_OFF);
        assert_eq!(mode_for(false, true, true), MODE_OFF);
    }

    #[test]
    fn frame_generation_signals_match_the_sdk_bit_field() {
        // `APIData_v2::Flags`: unused0, unused1, signalFgFrameType,
        // isInterpolatedFrame, signalGetUserInputIdx, signalEndOfFrameIdx.
        assert_eq!(SIGNAL_FG_FRAME_TYPE, 0b0000_0100);
        assert_eq!(IS_INTERPOLATED_FRAME, 0b0000_1000);
        assert_eq!(SIGNAL_END_OF_FRAME, 0b0010_0000);
        assert_eq!(frame_type_flags(true), 0b1100);
        assert_eq!(frame_type_flags(false), 0b0100);
    }
}
