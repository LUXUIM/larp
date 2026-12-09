//! AMD FSR Ray Regeneration (the FidelityFX denoiser, `amd_fidelityfx_denoiser_dx12.dll`, RX 9000
//! cards) on the title's stochastic reflections, in place of the title's own spatial filter.
//! Opt-in: `LARP_FSR_RR=1`.
//!
//! Where it stands in the title's frame (GI quality high; render 1920x1088, reflections at half
//! that, as a pass record showed): `CS_RayPrePass_Opaque_SSR` and the BVH fallback
//! `RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar` trace one ray per reflection pixel; a
//! shading pass writes the noisy, demodulated reflection radiance (R11G11B10, half size); the two
//! spatial filters `SpatialFilter_Std` (63381c3250b287fa) and `SpatialFilter` (ff6fdf23ce0b9048)
//! read it with the ray hit distances (R16G16_FLOAT) and the G-buffer and write the filtered,
//! full-size result (R11G11B10) that `TemporalResolve2_Opaque_FrameStatistics` then accumulates.
//!
//! After the title's `SpatialFilter` is recorded, this records, on the same host list:
//! 1. a guide pass at the reflections' size: the denoiser's inputs from the title's textures
//!    (radiance and hit distance; signed linear depth, from the title's own; motion vectors in UV
//!    with the linear depth's change; octahedral normals with roughness, from the G-buffer's
//!    24-bit octahedral normals and gloss; the square root of the specular albedo, from F0);
//! 2. the denoiser's dispatch (indirect specular);
//! 3. a composite at full size into the texture the spatial filters wrote: the denoised radiance,
//!    upsampled using depth, normals and roughness to keep different surfaces apart,
//!    where the surface is smooth, the title's where it is rough (the title traces no reflection
//!    there and fills in from elsewhere), blended between by roughness as the title's own cutoff
//!    (`LARP_FSR_RR_ROUGH`, default `0.5,0.75`).
//!
//! `LARP_FSR_RR_SPLIT=1` keeps the title's result on the left half of the screen (an A/B in one
//! picture); `LARP_FSR_RR_VIEW=noisy|weight` shows the guide's input or the blend weight instead.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::ffx::{self, Header, Resource};
use crate::host::HostList;
use crate::object::This;

/// The second of the title's two spatial filters: after it, the denoiser.
pub(crate) const SPATIAL: &str = "ff6fdf23ce0b9048";
/// The ray budgeting pass: its table names the frame's signed linear depth (`t1+6`).
pub(crate) const BUDGET: &str = "03e3e26783a5799b";

// ---------------------------------------------------------------------------------------------
// The denoiser's API (`ffx_denoiser.h`, Ray Regeneration 1.2.0)

const CREATE_DENOISER: u64 = 0x0005_0001;
const DISPATCH_DENOISER: u64 = 0x0005_0041;
const DISPATCH_INDIRECT_SPECULAR: u64 = 0x0005_0048;
const DENOISER_VERSION: u32 = (1 << 22) | (2 << 12);
const SIGNAL_INDIRECT_SPECULAR: u32 = 1 << 5;
const DISPATCH_RESET: u32 = 1 << 0;
const DISPATCH_DEBUG_VIEW: u64 = 0x0005_0042;
const ENABLE_DEBUGGING: u32 = 1 << 0;

/// `ffxDispatchDescDenoiserDebugView`.
#[repr(C)]
struct DispatchDebugView {
    header: Header,
    output: Resource,
    output_size: [u32; 2],
    mode: u32,
    viewport: u32,
}

const _: () = assert!(std::mem::size_of::<DispatchDebugView>() == 80);

/// The denoiser's own debug view (`LARP_FSR_RR_DEBUG=1`, diagnostics builds): its overview of
/// what it reconstructs (virtual hit positions, reprojected confidence, ...), into a texture of
/// ours the pass recorder saves.
fn debug_view() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && flag("LARP_FSR_RR_DEBUG").unwrap_or(false))
}

static DEBUG_TEXTURE: Mutex<Option<(ID3D12Resource, [u32; 2])>> = Mutex::new(None);

fn debug_texture(device: &ID3D12Device, size: [u32; 2]) -> Option<ID3D12Resource> {
    let mut held = DEBUG_TEXTURE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((t, s)) = held.as_ref()
        && *s == size
    {
        return Some(t.clone());
    }
    let t = texture(device, size, DXGI_FORMAT_R8G8B8A8_UNORM).ok()?;
    *held = Some((t.clone(), size));
    Some(t)
}

#[repr(C)]
struct CreateDenoiser {
    header: Header,
    version: u32,
    max_render: [u32; 2],
    signal_flags: u32,
    checkerboard_flags: u32,
    flags: u32,
}

#[repr(C)]
struct DispatchDenoiser {
    header: Header,
    command_list: *mut c_void,
    linear_depth: Resource,
    motion: Resource,
    normals: Resource,
    specular: Resource,
    diffuse: Resource,
    motion_scale: [f32; 3],
    jitter: [f32; 2],
    camera_delta: [f32; 3],
    view: [[f32; 4]; 4],
    projection: [[f32; 4]; 4],
    depth_bounds: [f32; 2],
    render: [u32; 2],
    frame: u32,
    flags: u32,
}

#[repr(C)]
struct DispatchSignal {
    header: Header,
    input: Resource,
    output: Resource,
    checkerboard_origin: u32,
}

const _: () = {
    assert!(std::mem::size_of::<CreateDenoiser>() == 40);
    assert!(std::mem::offset_of!(DispatchDenoiser, linear_depth) == 24);
    assert!(std::mem::offset_of!(DispatchDenoiser, motion_scale) == 264);
    assert!(std::mem::offset_of!(DispatchDenoiser, view) == 296);
    assert!(std::mem::offset_of!(DispatchDenoiser, projection) == 360);
    assert!(std::mem::offset_of!(DispatchDenoiser, depth_bounds) == 424);
    assert!(std::mem::offset_of!(DispatchDenoiser, render) == 432);
    assert!(std::mem::offset_of!(DispatchDenoiser, flags) == 444);
    assert!(std::mem::size_of::<DispatchDenoiser>() == 448);
    assert!(std::mem::offset_of!(DispatchSignal, output) == 64);
    assert!(std::mem::size_of::<DispatchSignal>() == 120);
};

// ---------------------------------------------------------------------------------------------
// Switches and counts

fn flag(name: &str) -> Option<bool> {
    let v = std::env::var(name).ok()?;
    match v.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

/// Given up for the run (the denoiser refused or is missing).
static GIVEN_UP: AtomicBool = AtomicBool::new(false);
static DENOISED: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);

/// Whether the denoiser is asked for and still usable.
pub(crate) fn on() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| {
        let asked = flag("LARP_FSR_RR").unwrap_or(false);
        if asked {
            tracing::info!(
                split = flag("LARP_FSR_RR_SPLIT").unwrap_or(false),
                view = ?std::env::var("LARP_FSR_RR_VIEW").ok(),
                rough = ?rough_cutoffs(),
                "FSR Ray Regeneration: asked for (LARP_FSR_RR); denoises the title's reflections in place of its spatial filter"
            );
        }
        asked
    }) && !GIVEN_UP.load(Relaxed)
}

fn give_up(why: &str) {
    if !GIVEN_UP.swap(true, Relaxed) {
        tracing::warn!("FSR Ray Regeneration: off for the run: {why}");
    }
}

fn skip(why: &str) {
    SKIPPED.fetch_add(1, Relaxed);
    static LAST: Mutex<String> = Mutex::new(String::new());
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last != why {
        tracing::warn!(denoised = DENOISED.load(Relaxed), skipped = SKIPPED.load(Relaxed), "FSR Ray Regeneration: a frame left to the title's filter: {why}");
        why.clone_into(&mut last);
    }
}

fn rough_cutoffs() -> [f32; 2] {
    static CUT: OnceLock<[f32; 2]> = OnceLock::new();
    *CUT.get_or_init(|| {
        let v: Vec<f32> = std::env::var("LARP_FSR_RR_ROUGH")
            .ok()
            .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_default();
        match v.as_slice() {
            [a, b] if *a >= 0.0 && b > a && *b <= 1.0 => [*a, *b],
            _ => [0.5, 0.75],
        }
    })
}

fn view_mode() -> u32 {
    static MODE: OnceLock<u32> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LARP_FSR_RR_VIEW").ok().as_deref().map(str::trim) {
        Some("noisy") => 1,
        Some("weight") => 2,
        _ => 0,
    })
}

// ---------------------------------------------------------------------------------------------
// What the title's passes name

/// The frame's signed linear depth and the frame's before, as the ray budgeting pass names them
/// (two textures the title swaps every frame).
static DEPTHS: Mutex<[usize; 2]> = Mutex::new([0; 2]);

/// The ray budgeting pass names `resource` as the frame's linear depth.
pub(crate) fn note_depth(resource: usize) {
    let mut d = DEPTHS.lock().unwrap_or_else(|e| e.into_inner());
    if d[0] != resource {
        d[1] = d[0];
        d[0] = resource;
    }
}

/// The title's textures at its `SpatialFilter` dispatch.
pub(crate) struct Inputs {
    /// Noisy reflection radiance, half size (`t1+8`).
    pub noisy: usize,
    /// Hit distances from SSR and the ray-traced fallback, half size (`t1+2`: X the distance, Y
    /// the sample's pdf; [`hit_source`]).
    pub hit: usize,
    /// Each ray's packed word (`t1+4`, R32_UINT): bits 0-23 its octahedral direction, 24 and 25
    /// the full-size pixel of the 2x2 it was traced from (x, y), 26-31 flags; all ones where no
    /// ray goes to the BVH fallback (the screen-space pass resolved it, or none was traced).
    pub rays: usize,
    /// The R32_FLOAT buffer beside it (`t1+7`), for `LARP_FSR_RR_HIT=surface`.
    pub hit_surface: usize,
    /// The filters' full-size result (`t1+9`).
    pub output: usize,
    /// The G-buffer's octahedral normals and gloss (`t0+115`) and F0 (`t0+83`), full size.
    pub normals: usize,
    pub specular: usize,
    /// Motion vectors, full size (`t0+66`).
    pub motion: usize,
}

#[derive(Clone, Copy)]
struct MotionGuide {
    scale: [f32; 2],
    render: [u32; 2],
    presented: u64,
    /// The title's motion vector texture the upscaler was given.
    vectors: usize,
}

impl MotionGuide {
    fn to_uv(self, render: [u32; 2], presented: u64) -> Option<[f32; 2]> {
        if self.render != render
            || presented.checked_sub(self.presented)? > 1
            || render.contains(&0)
            || !self.scale.iter().all(|v| v.is_finite() && *v != 0.0)
        {
            return None;
        }
        Some(std::array::from_fn(|i| self.scale[i] / render[i] as f32))
    }
}

/// Reflections precede upscaling, so they normally use the previous frame's scale.
static VECTORS: Mutex<Option<MotionGuide>> = Mutex::new(None);

/// The title's upscaler dispatch gave this motion vector scale for this render size.
pub(crate) fn note_vectors(scale: [f32; 2], render: [u32; 2], vectors: usize) {
    if on() {
        *VECTORS.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(MotionGuide { scale, render, presented: crate::queue::presented(), vectors });
    }
}

/// A factor on the motion vectors (`LARP_FSR_RR_MV_SCALE`, default 1; -1 turns them round).
fn motion_factor() -> f32 {
    static F: OnceLock<f32> = OnceLock::new();
    *F.get_or_init(|| {
        std::env::var("LARP_FSR_RR_MV_SCALE").ok().and_then(|v| v.trim().parse::<f32>().ok()).filter(|v| v.is_finite() && *v != 0.0).unwrap_or(1.0)
    })
}

/// A factor on the hit distance taken from the Y channel (`LARP_FSR_RR_HIT_SCALE`, default 1):
/// 0.01 if the title stores it in centimetres.
fn hit_scale() -> f32 {
    static S: OnceLock<f32> = OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("LARP_FSR_RR_HIT_SCALE").ok().and_then(|v| v.trim().parse::<f32>().ok()).filter(|v| v.is_finite() && *v > 0.0).unwrap_or(1.0)
    })
}

/// The distance given to samples the title marks infinite but shaded (`LARP_FSR_RR_INF_HIT`):
/// metres (above 0), `depth` (-1: the reflecting surface's own distance from the camera), or
/// unset (0: the denoiser's infinity, as before). On glossy paint most samples are such (89 % of
/// a car's bonnet reflecting a tree a few metres off), and at infinity the denoiser blurs and
/// moves them as the horizon.
fn inf_hit() -> f32 {
    static S: OnceLock<f32> = OnceLock::new();
    *S.get_or_init(|| match std::env::var("LARP_FSR_RR_INF_HIT").ok().as_deref().map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("depth") => -1.0,
        Some(v) => v.parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0).unwrap_or(0.0),
        None => 0.0,
    })
}

/// Where the ray hit distance comes from (`LARP_FSR_RR_HIT`): 3 the X channel of the title's
/// per-ray buffer (`t1+2`, default, `x`), 0 its Y channel (`y`, the old default), 1 the
/// reflecting surface's buffer (`t1+7`, `surface`), 2 every traced sample as a hit at infinity
/// (`far`).
///
/// From the title's code (`CS_RayPrePass_Opaque_SSR` 7168dd781ca7efb9, the BVH fallback
/// 6d7fe7745ab9c6d8 and `SpatialFilter` ff6fdf23ce0b9048, read in their console listings): the
/// screen-space trace stores (distance, pdf, 0, 0) to this texture (its u32, 0x2fa4): X the
/// distance from the surface along the sampled ray to the hit, -1 a miss; Y the sample's pdf
/// (the GGX lobe's, 1/2pi on the uniform path, capped by cb+0x1ec: infinite in FP16 on glossy
/// paint). The BVH fallback keeps Y-W and stores X again for the rays it traces (its start
/// offset plus the committed t, -1 a miss; 0xb3a0). The title's own filter reads X alone: below
/// 0 a hit at 10000, and the hit position the surface plus X along the reflected ray.
fn hit_source() -> u32 {
    static S: OnceLock<u32> = OnceLock::new();
    *S.get_or_init(|| match std::env::var("LARP_FSR_RR_HIT").ok().as_deref().map(str::trim) {
        Some("surface") => 1,
        Some("far") => 2,
        Some("y") | Some("ray") => 0,
        _ => 3,
    })
}

/// Whether the guide reads each ray's full-size pixel from the title's ray words (`t1+4`;
/// `LARP_FSR_RR_SUBPIXEL=0`: off, the 2x2's top left as before).
fn subpixel() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| flag("LARP_FSR_RR_SUBPIXEL").unwrap_or(true))
}

/// The frame's jitter in render pixels, as the title last asked FSR for it (f32 bits), and the
/// frame it asked in.
static JITTER: Mutex<Option<([f32; 2], u64)>> = Mutex::new(None);

/// The title's FSR context answered this frame's jitter offset (render pixels).
pub(crate) fn note_jitter(jitter: [f32; 2]) {
    if on() && jitter.iter().all(|v| v.is_finite()) {
        *JITTER.lock().unwrap_or_else(|e| e.into_inner()) = Some((jitter, crate::queue::presented()));
    }
}

/// The jitter for the reflections (half the render's size): the frame's, if the title asked
/// in this frame or the one before it; else none.
fn jitter_now(presented: u64) -> [f32; 2] {
    match *JITTER.lock().unwrap_or_else(|e| e.into_inner()) {
        Some((j, at)) if presented.saturating_sub(at) <= 1 => [j[0] * 0.5, j[1] * 0.5],
        _ => [0.0, 0.0],
    }
}

pub(crate) fn reset_vectors() {
    *VECTORS.lock().unwrap_or_else(|e| e.into_inner()) = None;
    if let Some(ctx) = CONTEXT.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        ctx.last_presented = None;
    }
}

// ---------------------------------------------------------------------------------------------
// The title's own temporal pass on the reflections

/// The title's image base, for the build whose reflection settings are known (0: another build).
// The title's reflection temporal pass, after ours
//
// `TemporalResolve2_Opaque_FrameStatistics` (71883e40620a567a; read from its RDNA2 code) takes
// the texture our composite wrote (`t1+13`) and, each frame:
// - takes as "current" a 3x3 bilateral mean of it (weights 1/(1+5d^2) on a geometry feature),
// - reprojects its history (`t1+8`), clamps it to that mean +- k standard deviations
//   (k = lerp(cb+0x88, cb+0x8C, ...), 1 with the title's tuning) and blends it in by the pixel's
//   sample count (3 bits, capped by cb+0x80), never below a fixed 0.25 (`v_max_f32 v, 0.25, v`),
// - works on `c * e0 / (1 + k * luma(c * e0))` (Reinhard, k = cb+0x90 times the exposure
//   texture) and writes `x / (1 - k * luma(x)) * e1` (e0, e1: dwords 0 and 1 of the constants
//   at `t0+22`) to `t1+16` (floats) or, when cb+0x2A0 is not 0, to `t1+18` (R32_UINT, packed as
//   R9G9B9E5), with its sample count and flags to `t1+17`.
// With the denoiser's own history in front of it, that 3x3 mean and the 0.25 floor blur and lag
// the reflections in motion. No setting turns them off for this pass alone: the globals the title
// fills these constants from (0x6B4DF00..58) and its history flag (cb+0x274) are read by a dozen
// other passes (water, alpha, the ray pre-passes, the upscale and shadow passes). So
// [`after_temporal`] writes, after it, the composite's own value through the same encoding (the
// Reinhard curve cancels: `c * e0 * e1`) where the denoiser's result was used.

/// The title's reflection temporal pass after the spatial filters.
pub(crate) const TEMPORAL: &str = "71883e40620a567a";

// ---------------------------------------------------------------------------------------------
// The camera

#[derive(Clone, Copy)]
struct Camera {
    view: [[f32; 4]; 4],
    projection: [[f32; 4]; 4],
    right: [f32; 3],
    up: [f32; 3],
    back: [f32; 3],
    at: [f32; 3],
    scale: [f32; 2],
}

static LAST_CAMERA: Mutex<Option<Camera>> = Mutex::new(None);

fn camera() -> Option<Camera> {
    let made = crate::dlssfg::camera_now().and_then(|c| {
        let m = c.matrix;
        let axis = |i: usize| [m[i][0], m[i][1], m[i][2]];
        let (right, up, back, at) = (axis(0), axis(1), axis(2), axis(3));
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let unit = |a: [f32; 3]| (dot(a, a) - 1.0).abs() < 0.02;
        if ![right, up, back, at].iter().flatten().all(|v| v.is_finite()) || !(unit(right) && unit(up) && unit(back)) {
            return None;
        }
        let (near, far) = (c.near.min(c.far), c.near.max(c.far));
        let fov = c.fov_degrees.to_radians();
        if !(near > 0.0 && far > near && fov > 0.01 && fov < 3.1 && c.aspect > 0.1) {
            return None;
        }
        // Row vectors, the matrix on the right (FidelityFX's convention and the title's).
        let view = [
            [right[0], up[0], back[0], 0.0],
            [right[1], up[1], back[1], 0.0],
            [right[2], up[2], back[2], 0.0],
            [-dot(at, right), -dot(at, up), -dot(at, back), 1.0],
        ];
        let (sx, sy) = (1.0 / ((fov / 2.0).tan() * c.aspect), 1.0 / (fov / 2.0).tan());
        // Reversed depth (the title's), the camera looking down its negative third axis.
        let (a, b) = (near / (far - near), near * far / (far - near));
        let projection = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]];
        Some(Camera { view, projection, right, up, back, at, scale: [sx, sy] })
    });
    static FRESH: AtomicU64 = AtomicU64::new(0);
    static STALE: AtomicU64 = AtomicU64::new(0);
    let (fresh, stale) = if made.is_some() {
        (FRESH.fetch_add(1, Relaxed) + 1, STALE.load(Relaxed))
    } else {
        (FRESH.load(Relaxed), STALE.fetch_add(1, Relaxed) + 1)
    };
    if fresh + stale == 600 {
        tracing::info!(fresh, stale, "FSR Ray Regeneration: of the first 600 frames, cameras read on the recording thread / the last one again");
    }
    let mut last = LAST_CAMERA.lock().unwrap_or_else(|e| e.into_inner());
    if made.is_some() {
        *last = made;
    }
    *last
}

// ---------------------------------------------------------------------------------------------
// Our passes

const DECODE_NORMAL: &str = r#"
float3 oct24(float3 gba) {
    uint3 b = (uint3)round(saturate(gba) * 255.0);
    uint p = b.x | (b.y << 8) | (b.z << 16);
    float2 e = float2((float)(p & 0xfff), (float)((p >> 12) & 0xfff)) / 2047.5 - 1.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.x -= n.x >= 0.0 ? t : -t;
    n.y -= n.y >= 0.0 ? t : -t;
    return normalize(n);
}
"#;

const GUIDE: &str = r#"
#define RS "RootConstants(num32BitConstants=20, b0), DescriptorTable(SRV(t0, numDescriptors=8), UAV(u0, numDescriptors=5))"
cbuffer Constants : register(b0) {
    uint width;
    uint height;
    float2 motion_to_uv;
    float3 right;
    float scale_x;
    float3 up;
    float scale_y;
    float3 back;
    uint flags;
    float rough_cut;
    float rough_scale;
    float hit_scale;
    float inf_hit;
};
Texture2D<float3> noisy : register(t0);
Texture2D<float2> hit : register(t1);
Texture2D<float> depth_now : register(t2);
Texture2D<float> depth_was : register(t3);
Texture2D<float2> motion : register(t4);
Texture2D<float4> g_normals : register(t5);
Texture2D<float4> g_specular : register(t6);
Texture2D<uint> rays : register(t7);
RWTexture2D<float4> o_signal : register(u0);
RWTexture2D<float> o_depth : register(u1);
RWTexture2D<float4> o_motion : register(u2);
RWTexture2D<float4> o_normals : register(u3);
RWTexture2D<float4> o_specular : register(u4);

float2 octahedron(float3 n) {
    n.xy /= abs(n.x) + abs(n.y) + abs(n.z);
    float2 k = float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    float s = saturate(-n.z);
    n.xy = lerp(n.xy, (1.0 - abs(n.yx)) * k, s);
    return n.xy * 0.5 + 0.5;
}

float3 EnvBRDFApprox2(float3 SpecularColor, float alpha, float NoV) {
    NoV = abs(NoV);
    float4 X = float4(1.0, NoV, NoV * NoV, NoV * NoV * NoV);
    float4 Y = float4(1.0, alpha, alpha * alpha, alpha * alpha * alpha);
    float2x2 M1 = float2x2(0.99044f, -1.28514f, 1.29678f, -0.755907f);
    float3x3 M2 = float3x3(1.f, 2.92338f, 59.4188f, 20.3225f, -27.0302f, 222.592f, 121.563f, 626.13f, 316.627f);
    float2x2 M3 = float2x2(0.0365463f, 3.32707f, 9.0632f, -9.04756f);
    float3x3 M4 = float3x3(1.f, 3.59685f, -1.36772f, 9.04401f, -16.3174f, 9.22949f, 5.56589f, 19.7886f, -20.2123f);
    float bias = dot(mul(M1, X.xy), Y.xy) * rcp(dot(mul(M2, X.xyw), Y.xyw));
    float scale = dot(mul(M3, X.xy), Y.xy) * rcp(dot(mul(M4, X.xzw), Y.xyw));
    bias *= saturate(SpecularColor.g * 50);
    return mad(SpecularColor, max(0, scale), max(0, bias));
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) {
        return;
    }
    uint2 full_size = uint2(width, height) * 2;
    // The full-size pixel the title traced this ray from (its packed word's bits 24 and 25; the
    // title's filter places the hit from that pixel too); all ones (the rays the screen-space
    // pass resolved, most of them): the 2x2's top left.
    uint word = rays[id.xy];
    bool traced = word != 0xffffffffu;
    uint2 sub = traced && (flags & 8u) != 0u ? uint2((word >> 24) & 1u, (word >> 25) & 1u) : uint2(0, 0);
    uint2 full = min(id.xy * 2 + sub, full_size - 1);

    float3 c = noisy[id.xy];
    c = all(isfinite(c)) ? max(c, 0.0) : float3(0.0, 0.0, 0.0);
    // The title's hit distance: above 0 a hit; -1 a miss, the shading pass having filled in the
    // environment (a hit at infinity, as the denoiser marks a fully exposed sample: FP16 max);
    // 0 no ray traced there (budgeted out): negative, the denoiser's "no sample here".
    float a = -1.0;
    if ((flags & 4u) != 0u) {
        // The Y channel: a distance; infinite where the ray missed (the environment filled in:
        // a hit at infinity); 0 or less where no ray was traced (no sample).
        float h = hit[id.xy].y;
        if (isinf(h) && h > 0.0 && any(c > 0.0)) {
            // Infinite with radiance: a miss filled in with the environment, or (most of a
            // glossy surface's samples, the screen-space pass's) a hit whose distance is not
            // in this channel. `inf_hit` (LARP_FSR_RR_INF_HIT): above 0 a distance for them,
            // below 0 the reflecting surface's own distance; 0 the denoiser's infinity.
            if (inf_hit != 0.0) {
                float d = inf_hit > 0.0 ? inf_hit : abs(depth_now[full]) * -inf_hit;
                a = isfinite(d) && d > 0.0 ? min(d, 65504.0) : 65504.0;
            } else {
                a = 65504.0;
            }
        } else if (isfinite(h) && h > 0.0) {
            a = (flags & 2u) != 0u ? 65504.0 : min(h * hit_scale, 65504.0);
        }
    } else {
        // The X channel: the distance along the sampled ray; -1 a miss (the environment filled
        // in: a hit at infinity). Every ray's, the screen-space pass's too: the ray word is all
        // ones for those (only the rays left to the BVH fallback keep theirs), so it does not
        // say whether a ray was traced.
        float h = hit[id.xy].x;
        if (isfinite(h) && h > 0.0) {
            a = (flags & 2u) != 0u ? 65504.0 : h;
        } else if (isfinite(h) && h < 0.0 && any(c > 0.0)) {
            a = 65504.0;
        }
    }
    o_signal[id.xy] = float4(c, a);

    float z = depth_now[full];
    o_depth[id.xy] = z;

    float2 uv = (float2(full) + 0.5) / float2(full_size);
    float2 mv = motion[full] * motion_to_uv;
    float2 was_uv = uv + mv;
    float dz = 0.0;
    if ((flags & 1u) != 0u && all(was_uv >= 0.0) && all(was_uv < 1.0)) {
        dz = depth_was[min((uint2)(was_uv * float2(full_size)), full_size - 1)] - z;
        dz = isfinite(dz) ? dz : 0.0;
    }
    o_motion[id.xy] = float4(mv, dz, 0.0);

    float4 nt = g_normals[full];
    float3 n = oct24(nt.gba);
    float rough = saturate(1.0 - nt.r);
    // Rough pixels (no reflection ray, the title fills them in) a material of their own, so that
    // nothing of them mixes into the traced ones.
    float material = rough > rough_cut ? 1.0 : 0.0;
    // The roughness the denoiser filters by (`LARP_FSR_RR_ROUGH_SCALE`): a lower one keeps its
    // kernel narrower on glossy paint and glass.
    o_normals[id.xy] = float4(octahedron(n), saturate(rough * rough_scale), material);

    float3 f0 = g_specular[full].rgb;
    float3 x2 = f0 * f0;
    f0 = x2 * (2.0 - x2);
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float3 ray = normalize(ndc.x / scale_x * right + ndc.y / scale_y * up - back);
    float nov = saturate(dot(n, -ray));
    float3 spec = EnvBRDFApprox2(f0, rough * rough, nov);
    o_specular[id.xy] = float4(sqrt(saturate(spec)), 1.0);
}
"#;

const COMPOSE: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), DescriptorTable(SRV(t0, numDescriptors=2), UAV(u0, numDescriptors=3))"
cbuffer Constants : register(b0) {
    uint width;
    uint height;
    float rough_from;
    float rough_to;
    uint split_x;
    uint mode;
    float sharpen;
    uint upscale;
};

// Catmull-Rom weight at `t` texels.
float catmull_rom(float t) {
    t = abs(t);
    return t < 1.0 ? (1.5 * t - 2.5) * t * t + 1.0 : (t < 2.0 ? ((-0.5 * t + 2.5) * t - 4.0) * t + 2.0 : 0.0);
}
Texture2D<float4> g_normals : register(t0);
Texture2D<float> g_depth : register(t1);
RWTexture2D<float4> denoised : register(u0);
RWTexture2D<float4> signal : register(u1);
RWTexture2D<float3> output : register(u2);

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height || id.x < split_x) {
        return;
    }
    float4 surface = g_normals[id.xy];
    float rough = saturate(1.0 - surface.r);
    float w = 1.0 - smoothstep(rough_from, rough_to, rough);
    if (mode == 2u) {
        output[id.xy] = float3(w, w, w);
        return;
    }
    if (w <= 0.0) {
        return;
    }
    // The guide was taken at even full-resolution texels: half texel i sits at full texel 2i, so
    // a pixel lies 0 or half a texel past `base` on each axis. A 4x4 neighbourhood, each tap
    // rejected across depth, normal or roughness discontinuities, gives three reconstructions:
    // bilinear (the reference), Catmull-Rom (sharper; `upscale` 1) clamped to the nearest taps'
    // range so that it cannot ring, and a wide tent the result is pushed away from (`sharpen`,
    // limited to the 3x3 range around the pixel so that it cannot overshoot or lift noise
    // beyond what the denoiser left).
    int2 base = int2(id.xy / 2);
    int2 hi = int2(width, height) / 2 - 1;
    float2 fraction = float2(id.xy & 1u) * 0.5;
    float depth = g_depth[id.xy];
    float3 normal = oct24(surface.gba);
    float depth_tolerance = max(0.02, abs(depth) * 0.02);
    float3 near_sum = 0.0;
    float near_weight = 0.0;
    float3 cubic_sum = 0.0;
    float cubic_weight = 0.0;
    float3 wide_sum = 0.0;
    float wide_weight = 0.0;
    float surface_weight = 0.0;
    float3 low = 65504.0;
    float3 high = 0.0;
    float3 low_wide = 65504.0;
    float3 high_wide = 0.0;
    [unroll]
    for (int j = -1; j <= 2; ++j) {
        [unroll]
        for (int i = -1; i <= 2; ++i) {
            float2 d = float2(i, j) - fraction;
            float kb = max(0.0, 1.0 - abs(d.x)) * max(0.0, 1.0 - abs(d.y));
            float kc = catmull_rom(d.x) * catmull_rom(d.y);
            float kw = max(0.0, 1.0 - abs(d.x) * 0.5) * max(0.0, 1.0 - abs(d.y) * 0.5);
            int2 sample_at = clamp(base + int2(i, j), int2(0, 0), hi);
            int2 guide_at = sample_at * 2;
            float4 sample_surface = g_normals[guide_at];
            float e = smoothstep(0.90, 0.99, dot(normal, oct24(sample_surface.gba)));
            e *= saturate(1.0 - abs(surface.r - sample_surface.r) / 0.15);
            float dz = abs(depth - g_depth[guide_at]);
            e *= isfinite(dz) ? saturate(1.0 - dz / depth_tolerance) : 0.0;
            surface_weight += kb * e;
            bool usable = mode == 1u || signal[sample_at].a > 0.0;
            float3 r = mode == 1u ? signal[sample_at].rgb : denoised[sample_at].rgb;
            if (!usable || e <= 0.0 || !all(isfinite(r))) {
                continue;
            }
            r = max(r, 0.0);
            cubic_sum += kc * e * r;
            cubic_weight += kc * e;
            wide_sum += kw * e * r;
            wide_weight += kw * e;
            if (kb > 0.0) {
                near_sum += kb * e * r;
                near_weight += kb * e;
                low = min(low, r);
                high = max(high, r);
            }
            if (abs(d.x) <= 1.5 && abs(d.y) <= 1.5) {
                low_wide = min(low_wide, r);
                high_wide = max(high_wide, r);
            }
        }
    }
    if (near_weight <= 0.001) {
        return;
    }
    float3 radiance = near_sum / near_weight;
    if (upscale == 1u && cubic_weight > 0.25) {
        radiance = clamp(cubic_sum / cubic_weight, low, high);
    }
    if (sharpen > 0.0 && wide_weight > 0.001) {
        radiance = clamp(radiance + sharpen * (radiance - wide_sum / wide_weight), low_wide, high_wide);
    }
    float3 title = output[id.xy];
    output[id.xy] = lerp(title, radiance, w * saturate(near_weight / max(surface_weight, near_weight)));
}
"#;

/// After the title's temporal pass ([`TEMPORAL`]): where the composite used the denoiser's result
/// (the same roughness weight), its value in place of the pass's, encoded as the pass writes it.
/// `PACKED` 1: the R32_UINT target, packed by the title's own R9G9B9E5 encoder.
const BYPASS: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), DescriptorTable(SRV(t0, numDescriptors=2), UAV(u0, numDescriptors=1)), SRV(t2)"
cbuffer Constants : register(b0) {
    uint width;
    uint height;
    float rough_from;
    float rough_to;
    uint split_x;
    float scale;
    uint on_card;
    uint pad1;
};
// The title's exposure pair, as its pass reads it (`on_card` 1; else `scale`).
ByteAddressBuffer exposure : register(t2);
Texture2D<float4> g_normals : register(t0);
Texture2D<float4> composed : register(t1);
#if PACKED
RWTexture2D<uint> output : register(u0);

float3 decode(uint p) {
    float e = exp2(float(int(p >> 27) - 24));
    return float3(p & 0x1ffu, (p >> 9) & 0x1ffu, (p >> 18) & 0x1ffu) * e;
}

// The title's encoder (TemporalResolve2's tail), operation for operation.
uint encode(float3 c) {
    float3 v = clamp(c, 0.0, asfloat(0x477f8000u));
    float m = max(max(asfloat(0x37800000u), v.r), max(v.g, v.b));
    uint e = (asuint(m) + 0x07804000u) & 0x7f800000u;
    float ef = asfloat(e);
    uint r = asuint(ef + v.r);
    uint g = asuint(ef + v.g);
    uint b = asuint(ef + v.b);
    return (b << 18) | ((e << 4) + 0x10000000u) | (g << 9) | (r & 0x1ffu);
}
#else
RWTexture2D<float4> output : register(u0);
#endif

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height || id.x < split_x) {
        return;
    }
    float rough = saturate(1.0 - g_normals[id.xy].r);
    float w = 1.0 - smoothstep(rough_from, rough_to, rough);
    if (w <= 0.0) {
        return;
    }
    float k = on_card != 0u ? asfloat(exposure.Load(0)) * asfloat(exposure.Load(4)) : scale;
    if (!(k > 0.0) || !isfinite(k)) {
        return;
    }
    float3 c = composed[id.xy].rgb * k;
    if (!all(isfinite(c))) {
        return;
    }
    c = max(c, 0.0);
#if PACKED
    float3 title = decode(output[id.xy]);
    output[id.xy] = encode(w >= 1.0 ? c : lerp(title, c, w));
#else
    float3 title = output[id.xy].rgb;
    output[id.xy] = float4(w >= 1.0 ? c : lerp(title, c, w), 0.0);
#endif
}
"#;

struct Made {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Made {}
// SAFETY: as above.
unsafe impl Sync for Made {}

fn make(device: &ID3D12Device, source: &str) -> Result<Made, String> {
    let code = compile_pass(source).map_err(|e| format!("HLSL compile: {e}"))?;
    // SAFETY: a compiled blob holding its root signature.
    unsafe {
        let root: ID3D12RootSignature =
            device.CreateRootSignature(0, &code).map_err(|e| format!("CreateRootSignature: {e}"))?;
        let pso: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
            .map_err(|e| format!("CreateComputePipelineState: {e}"))?;
        Ok(Made { root, pso })
    }
}

fn compile_pass(source: &str) -> windows::core::Result<Vec<u8>> {
    crate::host::compile(&[DECODE_NORMAL, source].concat(), windows::core::s!("main"), windows::core::s!("cs_5_1"))
}

fn passes(device: &ID3D12Device) -> Result<&'static (Made, Made), String> {
    static MADE: OnceLock<Result<(Made, Made), String>> = OnceLock::new();
    MADE.get_or_init(|| Ok((make(device, GUIDE)?, make(device, COMPOSE)?))).as_ref().map_err(Clone::clone)
}

fn bypass_source(packed: bool) -> String {
    format!("#define PACKED {}\n{BYPASS}", u32::from(packed))
}

/// The bypass, for the float target and for the packed one.
fn bypass_passes(device: &ID3D12Device) -> Result<&'static (Made, Made), String> {
    static MADE: OnceLock<Result<(Made, Made), String>> = OnceLock::new();
    MADE.get_or_init(|| Ok((make(device, &bypass_source(false))?, make(device, &bypass_source(true))?)))
        .as_ref()
        .map_err(Clone::clone)
}

/// Our textures, at the reflections' size: the denoiser's signal, linear depth, motion vectors,
/// normals, specular albedo and its output. All live in UNORDERED_ACCESS (legacy) between uses.
struct Targets {
    size: [u32; 2],
    signal: ID3D12Resource,
    depth: ID3D12Resource,
    motion: ID3D12Resource,
    normals: ID3D12Resource,
    specular: ID3D12Resource,
    denoised: ID3D12Resource,
}

// SAFETY: as `Made`.
unsafe impl Send for Targets {}

fn texture(device: &ID3D12Device, size: [u32; 2], format: DXGI_FORMAT) -> windows::core::Result<ID3D12Resource> {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a committed texture of ours.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(size[0]),
                Height: size[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            None,
            &mut made,
        )?;
    }
    made.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))
}

static TARGETS: Mutex<Option<Targets>> = Mutex::new(None);

fn targets(device: &ID3D12Device, size: [u32; 2]) -> Result<[ID3D12Resource; 6], String> {
    let mut held = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = held.as_ref()
        && t.size == size
    {
        return Ok([t.signal.clone(), t.depth.clone(), t.motion.clone(), t.normals.clone(), t.specular.clone(), t.denoised.clone()]);
    }
    let make = |format| texture(device, size, format).map_err(|e| format!("a {}x{} texture: {e}", size[0], size[1]));
    let t = Targets {
        size,
        signal: make(DXGI_FORMAT_R16G16B16A16_FLOAT)?,
        depth: make(DXGI_FORMAT_R32_FLOAT)?,
        motion: make(DXGI_FORMAT_R16G16B16A16_FLOAT)?,
        normals: make(DXGI_FORMAT_R16G16B16A16_FLOAT)?,
        specular: make(DXGI_FORMAT_R8G8B8A8_UNORM)?,
        denoised: make(DXGI_FORMAT_R16G16B16A16_FLOAT)?,
    };
    tracing::info!(?size, "FSR Ray Regeneration: guide and output textures made");
    let out = [t.signal.clone(), t.depth.clone(), t.motion.clone(), t.normals.clone(), t.specular.clone(), t.denoised.clone()];
    *held = Some(t);
    Ok(out)
}

/// The format a typeless title texture is read in.
fn readable(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match format {
        DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R16_TYPELESS => DXGI_FORMAT_R16_FLOAT,
        DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_R16G16_TYPELESS => DXGI_FORMAT_R16G16_FLOAT,
        DXGI_FORMAT_R32G8X24_TYPELESS => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        f => f,
    }
}

fn srv(device: &ID3D12Device, resource: &ID3D12Resource, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    // SAFETY: a live resource.
    let format = readable(unsafe { resource.GetDesc() }.Format);
    srv_as(device, resource, format, at);
}

/// The rays' words as R32_UINT, or (none: flag 8 off, never read) a null view.
fn srv_rays(device: &ID3D12Device, rays: Option<&ID3D12Resource>, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    match rays {
        Some(r) => srv_as(device, r, DXGI_FORMAT_R32_UINT, at),
        // SAFETY: a null view in a slot of our heap.
        None => unsafe {
            device.CreateShaderResourceView(
                None,
                Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_UINT,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
                }),
                at,
            )
        },
    }
}

fn srv_as(device: &ID3D12Device, resource: &ID3D12Resource, format: DXGI_FORMAT, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    // SAFETY: a live resource and a slot of our heap.
    unsafe {
        device.CreateShaderResourceView(
            resource,
            Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
            }),
            at,
        );
    }
}

fn uav(device: &ID3D12Device, resource: &ID3D12Resource, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    // SAFETY: a live resource.
    let format = readable(unsafe { resource.GetDesc() }.Format);
    uav_as(device, resource, format, at);
}

fn uav_as(device: &ID3D12Device, resource: &ID3D12Resource, format: DXGI_FORMAT, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    // SAFETY: a live resource that allows unordered access and a slot of our heap.
    unsafe {
        device.CreateUnorderedAccessView(
            resource,
            None,
            Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
            }),
            at,
        );
    }
}

fn uav_barrier(list: &HostList) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }) },
    };
    // SAFETY: an open list.
    unsafe { list.list.ResourceBarrier(&[barrier]) };
}

/// Descriptor heaps of ours, used in turn (one per denoised frame).
const HEAPS: usize = 32;
const HEAP_SLOTS: u32 = 18;

struct Heaps {
    heaps: Vec<ID3D12DescriptorHeap>,
    next: usize,
}

// SAFETY: as `Made`.
unsafe impl Send for Heaps {}

static RING: Mutex<Heaps> = Mutex::new(Heaps { heaps: Vec::new(), next: 0 });

fn next_heap(device: &ID3D12Device) -> windows::core::Result<ID3D12DescriptorHeap> {
    let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
    if ring.heaps.len() < HEAPS {
        // SAFETY: a private shader-visible heap of ours.
        let heap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: HEAP_SLOTS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                ..Default::default()
            })
        }?;
        ring.heaps.push(heap.clone());
        return Ok(heap);
    }
    let at = ring.next;
    ring.next = (at + 1) % HEAPS;
    Ok(ring.heaps[at].clone())
}

// ---------------------------------------------------------------------------------------------
// The denoiser's context

struct Context {
    handle: ffx::Context,
    size: [u32; 2],
    frame: u32,
    camera_at: Option<[f32; 3]>,
    last_presented: Option<u64>,
}

// SAFETY: the runtime's context, used under its lock.
unsafe impl Send for Context {}

static CONTEXT: Mutex<Option<Context>> = Mutex::new(None);

fn create(size: [u32; 2]) -> Result<ffx::Context, String> {
    ffx::prepare(ffx::Library::Amd)?;
    let api = ffx::api(ffx::Library::Amd).ok_or("no AMD FidelityFX runtime")?;
    let mut backend = ffx::backend().ok_or("no host device")?;
    let mut desc = CreateDenoiser {
        header: Header { kind: CREATE_DENOISER, next: &mut backend.header },
        version: DENOISER_VERSION,
        max_render: size,
        signal_flags: SIGNAL_INDIRECT_SPECULAR,
        checkerboard_flags: 0,
        flags: if debug_view() { ENABLE_DEBUGGING } else { 0 },
    };
    let mut handle = std::ptr::null_mut();
    // SAFETY: descriptions alive for the call.
    let result = unsafe { (api.create)(&mut handle, &mut desc.header, std::ptr::null()) };
    if result != ffx::OK || handle.is_null() {
        let offered = ffx::versions(ffx::Library::Amd, CREATE_DENOISER);
        return Err(format!(
            "creating the denoiser returned FidelityFX {result} (offered {offered:?}; it needs amd_fidelityfx_denoiser_dx12.dll in bin\\fsr and an RX 9000 card)"
        ));
    }
    tracing::info!(?size, versions = ?ffx::versions(ffx::Library::Amd, CREATE_DENOISER), "FSR Ray Regeneration: denoiser context made");
    tune(api, handle);
    Ok(handle)
}

const CONFIGURE_KEYVALUE: u64 = 0x0005_0021;
const QUERY_DEFAULT_KEYVALUE: u64 = 0x0005_0081;

/// `ffxConfigureDescDenoiserKeyValue` and `ffxQueryDescDenoiserGetDefaultKeyValue` (one layout).
#[repr(C)]
struct KeyValue {
    header: Header,
    key: u64,
    count: u64,
    data: *mut c_void,
}

/// The denoiser's tunable settings (`FfxApiConfigureDenoiserKey`) and the switch that overrides each.
const KEYS: [(u64, &str, &str); 6] = [
    (1, "cross bilateral normal strength", "LARP_FSR_RR_NORMAL"),
    (2, "stability bias", "LARP_FSR_RR_STABILITY"),
    (3, "max radiance", "LARP_FSR_RR_MAX_RADIANCE"),
    (4, "radiance clip std k", "LARP_FSR_RR_CLIP_K"),
    (5, "gaussian kernel relaxation", "LARP_FSR_RR_KERNEL"),
    (6, "disocclusion threshold", "LARP_FSR_RR_DISOCCLUSION"),
];

/// The roughness the denoiser is given, as a part of the title's (`LARP_FSR_RR_ROUGH_SCALE`,
/// 0.1 to 1; `LARP_FSR_RR_SHARP=1` without it: 0.75).
fn rough_scale() -> f32 {
    static SCALE: OnceLock<f32> = OnceLock::new();
    *SCALE.get_or_init(|| {
        let asked = std::env::var("LARP_FSR_RR_ROUGH_SCALE").ok().and_then(|v| v.trim().parse::<f32>().ok());
        let sharp = flag("LARP_FSR_RR_SHARP").unwrap_or(false);
        asked.filter(|v| (0.1..=1.0).contains(v)).unwrap_or(if sharp { 0.75 } else { 1.0 })
    })
}

/// How the half-size result is brought to full size (`LARP_FSR_RR_UPSCALE`: `cubic`, the
/// default, or `bilinear`) and how far it is pushed from its wide local mean
/// (`LARP_FSR_RR_UPSHARP`, 0 to 1; `LARP_FSR_RR_SHARP=1` without it: 0.35).
fn upscale() -> (u32, f32) {
    static UPSCALE: OnceLock<(u32, f32)> = OnceLock::new();
    *UPSCALE.get_or_init(|| {
        let cubic = !matches!(std::env::var("LARP_FSR_RR_UPSCALE").ok().as_deref().map(str::trim), Some("bilinear"));
        let asked = std::env::var("LARP_FSR_RR_UPSHARP").ok().and_then(|v| v.trim().parse::<f32>().ok());
        let sharp = flag("LARP_FSR_RR_SHARP").unwrap_or(false);
        let amount = asked.filter(|v| (0.0..=1.0).contains(v)).unwrap_or(if sharp { 0.35 } else { 0.0 });
        (u32::from(cubic), amount)
    })
}

/// Logs the denoiser's defaults and sets what the switches ask: each key's own switch (a number),
/// else with `LARP_FSR_RR_SHARP=1` half the default kernel relaxation and stability bias.
fn tune(api: &ffx::Api, handle: ffx::Context) {
    let sharp = flag("LARP_FSR_RR_SHARP").unwrap_or(false);
    let mut lines = Vec::new();
    for (key, name, switch) in KEYS {
        let mut default = f32::NAN;
        let mut query = KeyValue { header: Header::new(QUERY_DEFAULT_KEYVALUE), key, count: 1, data: (&raw mut default).cast() };
        let mut h = handle;
        // SAFETY: our context; the query writes one float.
        let queried = unsafe { (api.query)(&mut h, &mut query.header) } == ffx::OK;
        let asked = std::env::var(switch).ok().and_then(|v| v.trim().parse::<f32>().ok()).filter(|v| v.is_finite());
        let want = asked.or_else(|| (sharp && queried && matches!(key, 2 | 5)).then_some(default * 0.5));
        let mut set = None;
        if let Some(mut value) = want {
            let mut configure = KeyValue { header: Header::new(CONFIGURE_KEYVALUE), key, count: 1, data: (&raw mut value).cast() };
            let mut h = handle;
            // SAFETY: our context; the description is read during the call.
            let result = unsafe { (api.configure)(&mut h, &configure.header) };
            let _ = &mut configure;
            set = Some((value, result));
        }
        lines.push(match set {
            Some((v, r)) if r == ffx::OK => format!("{name} {v} (default {default})"),
            Some((v, r)) => format!("{name} {v} refused ({r}; default {default})"),
            None => format!("{name} {default}"),
        });
    }
    tracing::info!(rough_scale = rough_scale(), hit_scale = hit_scale(), upscale = ?upscale(), inf_hit = inf_hit(), hit = hit_source(), subpixel = subpixel(), sharp, "FSR Ray Regeneration: settings: {}", lines.join(", "));
}

// ---------------------------------------------------------------------------------------------
// The work

/// After the title's `SpatialFilter` on `list`: the guide pass, the denoiser and the composite.
/// True if anything was recorded (the caller then sets the title's state again).
pub(crate) fn after_spatial(list: &HostList, inputs: &Inputs) -> bool {
    let Some(host) = crate::host::host() else { return false };
    let device = &host.device;
    let as_this = |r: usize| r as This;
    let look = |r: usize, out: bool| {
        if out { crate::dlss::output_resource(list, as_this(r)) } else { crate::dlss::input_resource(list, as_this(r)) }
    };
    let depths = *DEPTHS.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(noisy), Some(hit), Some(output), Some(normals), Some(specular), Some(motion), Some(depth)) = (
        look(inputs.noisy, false),
        look(if hit_source() == 1 { inputs.hit_surface } else { inputs.hit }, false),
        look(inputs.output, true),
        look(inputs.normals, false),
        look(inputs.specular, false),
        look(inputs.motion, false),
        (depths[0] != 0).then(|| look(depths[0], false)).flatten(),
    ) else {
        skip("a texture of the title's has no host copy (or no linear depth was named yet)");
        return false;
    };
    let depth_was = (depths[1] != 0).then(|| look(depths[1], false)).flatten();
    // The rays' words (`LARP_FSR_RR_SUBPIXEL=0`: not read, every ray from its 2x2's top left).
    let rays = (subpixel() && inputs.rays != 0).then(|| look(inputs.rays, false)).flatten().filter(|r| {
        // SAFETY: a live resource.
        let d = unsafe { r.GetDesc() };
        matches!(d.Format, DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R32_TYPELESS)
    });
    // SAFETY: live resources.
    let (nd, hd, od) = unsafe { (noisy.GetDesc(), hit.GetDesc(), output.GetDesc()) };
    let size = [nd.Width as u32, nd.Height];
    let hit_format = if hit_source() == 1 { DXGI_FORMAT_R32_FLOAT } else { DXGI_FORMAT_R16G16_FLOAT };
    if readable(hd.Format) != hit_format || hd.Width != nd.Width || hd.Height != nd.Height {
        skip(&format!("the reflection hit texture is not {hit_format:?} at the signal size"));
        return false;
    }
    if nd.Format != DXGI_FORMAT_R11G11B10_FLOAT
        || od.Format != DXGI_FORMAT_R11G11B10_FLOAT
        || od.Width != u64::from(size[0]) * 2
        || od.Height != size[1] * 2
    {
        skip(&format!(
            "the reflections are {}x{} {:?} and the filters' result {}x{} {:?}, not half and full R11G11B10",
            nd.Width, nd.Height, nd.Format, od.Width, od.Height, od.Format
        ));
        return false;
    }
    let presented = crate::queue::presented();
    let vectors = *VECTORS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(motion_to_uv) = vectors.and_then(|v| v.to_uv([size[0] * 2, size[1] * 2], presented)) else {
        skip("no recent upscaler motion vector scale for this reflection render size");
        return false;
    };
    let motion_to_uv = motion_to_uv.map(|v| v * motion_factor());
    static SAID_VECTORS: AtomicBool = AtomicBool::new(false);
    if let Some(v) = vectors
        && !SAID_VECTORS.swap(true, Relaxed)
    {
        let same = v.vectors == inputs.motion;
        let log = if same { tracing::Level::INFO } else { tracing::Level::WARN };
        if log == tracing::Level::INFO {
            tracing::info!(upscaler = format_args!("{:#x}", v.vectors), ours = format_args!("{:#x}", inputs.motion), factor = motion_factor(), hit = hit_source(),
                "FSR Ray Regeneration: the motion vectors are the upscaler's");
        } else {
            tracing::warn!(upscaler = format_args!("{:#x}", v.vectors), ours = format_args!("{:#x}", inputs.motion), factor = motion_factor(), hit = hit_source(),
                "FSR Ray Regeneration: the motion vectors (t0+66) are not the texture the upscaler is given");
        }
    }
    let Some(cam) = camera() else {
        skip("no camera of the title's yet");
        return false;
    };
    let passes = match passes(device) {
        Ok(p) => p,
        Err(why) => {
            give_up(&format!("our passes: {why}"));
            return false;
        }
    };
    let ours = match targets(device, size) {
        Ok(t) => t,
        Err(why) => {
            give_up(&why);
            return false;
        }
    };
    let Some(api) = ffx::api(ffx::Library::Amd).or_else(|| ffx::prepare(ffx::Library::Amd).ok().and(ffx::api(ffx::Library::Amd))) else {
        give_up("no AMD FidelityFX runtime");
        return false;
    };
    let mut context = CONTEXT.lock().unwrap_or_else(|e| e.into_inner());
    if context.as_ref().is_some_and(|c| c.size != size) {
        if let Some(old) = context.take() {
            let mut h = old.handle;
            // SAFETY: our context; lists that named it hold it (below) until they ran.
            unsafe { (api.destroy)(&mut h, std::ptr::null()) };
        }
    }
    if context.is_none() {
        match create(size) {
            Ok(handle) => *context = Some(Context { handle, size, frame: 0, camera_at: None, last_presented: None }),
            Err(why) => {
                give_up(&why);
                return false;
            }
        }
    }
    let ctx = context.as_mut().expect("made above");

    crate::cardzones::own(list, "layer: FSR Ray Regeneration");
    // The title's filter wrote what we read and overwrite.
    uav_barrier(list);

    // Our heap: the guide's 8 views and 5 targets, the composite's 2 views and 3 targets. One of
    // a ring, reused after HEAPS frames (the card has long finished a list that old by then; the
    // list also keeps it alive until its reset).
    let heap = match next_heap(device) {
        Ok(h) => h,
        Err(e) => {
            skip(&format!("a descriptor heap: {e}"));
            return false;
        }
    };
    // SAFETY: our heap.
    let (cpu, gpu, step) = unsafe {
        (
            heap.GetCPUDescriptorHandleForHeapStart(),
            heap.GetGPUDescriptorHandleForHeapStart(),
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
        )
    };
    let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + i * step };
    let gpu_at = |i: usize| D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu.ptr + (i * step) as u64 };
    let [signal, lin, mvs, nrm, spc, denoised] = &ours;
    for (i, r) in [noisy, hit, depth, depth_was.unwrap_or(depth), motion, normals, specular].into_iter().enumerate() {
        srv(device, r, at(i));
    }
    // The rays' words, or (none) the hit texture again, unread with flag 8 off.
    srv_rays(device, rays, at(7));
    for (i, r) in [signal, lin, mvs, nrm, spc].into_iter().enumerate() {
        uav(device, r, at(8 + i));
    }
    srv(device, normals, at(13));
    srv(device, depth, at(14));
    for (i, r) in [denoised, signal, output].into_iter().enumerate() {
        uav(device, r, at(15 + i));
    }
    list.keep(&heap);
    for r in &ours {
        list.keep(r);
    }

    let cut = rough_cutoffs();
    let bits = f32::to_bits;
    let guide: [u32; 20] = [
        size[0],
        size[1],
        bits(motion_to_uv[0]),
        bits(motion_to_uv[1]),
        bits(cam.right[0]),
        bits(cam.right[1]),
        bits(cam.right[2]),
        bits(cam.scale[0]),
        bits(cam.up[0]),
        bits(cam.up[1]),
        bits(cam.up[2]),
        bits(cam.scale[1]),
        bits(cam.back[0]),
        bits(cam.back[1]),
        bits(cam.back[2]),
        u32::from(depth_was.is_some())
            | (u32::from(hit_source() == 2) << 1)
            | (u32::from(hit_source() == 0) << 2)
            | (u32::from(rays.is_some()) << 3),
        bits(cut[1]),
        bits(rough_scale()),
        bits(hit_scale()),
        bits(inf_hit()),
    ];
    // SAFETY: an open list, our heap, root signature and pipeline.
    unsafe {
        list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.list.SetComputeRootSignature(&passes.0.root);
        list.list.SetPipelineState(&passes.0.pso);
        list.list.SetComputeRoot32BitConstants(0, 20, guide.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(1, gpu_at(0));
        list.list.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
    }
    uav_barrier(list);

    // The denoiser.
    let reset = ctx.last_presented.is_none_or(|last| presented.saturating_sub(last) > 1) || ctx.camera_at.is_some_and(|was| {
        let d = [cam.at[0] - was[0], cam.at[1] - was[1], cam.at[2] - was[2]];
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > 25.0
    });
    let delta = ctx.camera_at.map_or([0.0; 3], |was| [was[0] - cam.at[0], was[1] - cam.at[1], was[2] - cam.at[2]]);
    let state = ffx::STATE_UNORDERED_ACCESS;
    let mut signal_desc = DispatchSignal {
        header: Header::new(DISPATCH_INDIRECT_SPECULAR),
        input: ffx::resource(signal, state),
        output: ffx::resource(denoised, state),
        checkerboard_origin: 0,
    };
    let desc = DispatchDenoiser {
        header: Header { kind: DISPATCH_DENOISER, next: &mut signal_desc.header },
        command_list: list.list.as_raw(),
        linear_depth: ffx::resource(lin, state),
        motion: ffx::resource(mvs, state),
        normals: ffx::resource(nrm, state),
        specular: ffx::resource(spc, state),
        diffuse: Resource::NONE,
        motion_scale: [1.0, 1.0, 1.0],
        jitter: jitter_now(presented),
        camera_delta: if reset { [0.0; 3] } else { delta },
        view: cam.view,
        projection: cam.projection,
        depth_bounds: [0.01, 20000.0],
        render: size,
        frame: ctx.frame,
        flags: if reset { DISPATCH_RESET } else { 0 },
    };
    let debug = debug_view().then(|| debug_texture(device, [size[0] * 2, size[1] * 2])).flatten();
    let mut debug_desc = debug.as_ref().map(|t| DispatchDebugView {
        header: Header::new(DISPATCH_DEBUG_VIEW),
        output: ffx::resource(t, state),
        output_size: [size[0] * 2, size[1] * 2],
        mode: 0,
        viewport: 0,
    });
    if let Some(d) = debug_desc.as_mut() {
        signal_desc.header.next = &mut d.header;
    }
    #[cfg(feature = "diagnostics")]
    let what = format!(
        "frame {} reset {} jitter {:?} motion_to_uv {:?} camera_delta {:?} camera_at {:?} view {:?} projection {:?}",
        ctx.frame, reset, desc.jitter, motion_to_uv, desc.camera_delta, cam.at, cam.view, cam.projection
    );
    let mut handle = ctx.handle;
    // SAFETY: our context, an open list and live resources described as they stand.
    let result = unsafe { (api.dispatch)(&mut handle, &desc.header) };
    ctx.frame = ctx.frame.wrapping_add(1);
    ctx.camera_at = Some(cam.at);
    ctx.last_presented = Some(presented);
    drop(context);
    if result != ffx::OK {
        give_up(&format!("the denoiser's dispatch returned FidelityFX {result}"));
        return true;
    }
    uav_barrier(list);
    #[cfg(feature = "diagnostics")]
    {
        let mut inputs = vec![("title-filtered", output, 0x8, false), ("rr-raw", signal, 0x8, true), ("rr-depth", lin, 0x8, true),
            ("rr-motion", mvs, 0x8, true), ("rr-normals", nrm, 0x8, true), ("rr-specular", spc, 0x8, true), ("rr-denoised", denoised, 0x8, true), ("title-hit", hit, 0x40, false)];
        if let Some(t) = debug.as_ref() {
            inputs.push(("rr-debug", t, 0x8, true));
        }
        if let Some(r) = rays {
            inputs.push(("title-rays", r, 0x40, false));
        }
        crate::passrec::fsrrr(list, "before-composite", what, &inputs);
    }

    // The composite into the title's result.
    let split = if flag("LARP_FSR_RR_SPLIT").unwrap_or(false) { size[0] } else { 0 };
    let (upscale, sharpen) = upscale();
    let compose: [u32; 8] = [size[0] * 2, size[1] * 2, bits(cut[0]), bits(cut[1]), split, view_mode(), bits(sharpen), upscale];
    // SAFETY: as the guide pass; the denoiser left the list with heaps of its own.
    unsafe {
        list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.list.SetComputeRootSignature(&passes.1.root);
        list.list.SetPipelineState(&passes.1.pso);
        list.list.SetComputeRoot32BitConstants(0, 8, compose.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(1, gpu_at(13));
        list.list.Dispatch((size[0] * 2).div_ceil(8), (size[1] * 2).div_ceil(8), 1);
    }
    uav_barrier(list);
    #[cfg(feature = "diagnostics")]
    crate::passrec::fsrrr(list, "after-composite", String::new(), &[("rr-composite", output, 0x8, false), ("title-normals", normals, 0x40, false), ("title-f0", specular, 0x40, false)]);
    *COMPOSED.lock().unwrap_or_else(|e| e.into_inner()) = (view_mode() == 0).then_some(Composed {
        output: inputs.output,
        normals: inputs.normals,
        presented,
        size: [size[0] * 2, size[1] * 2],
        // (In full-size pixels already, as the composite takes it.)
        split,
    });
    let n = DENOISED.fetch_add(1, Relaxed) + 1;
    if n == 1 {
        tracing::info!(?size, ?motion_to_uv, linear_depth_before = depth_was.is_some(), "FSR Ray Regeneration: first frame denoised");
    }
    true
}

// ---------------------------------------------------------------------------------------------
// Past the title's temporal pass

/// This frame's composite, for [`after_temporal`].
#[derive(Clone, Copy)]
struct Composed {
    /// The title's texture it wrote (`t1+9` at the spatial filter).
    output: usize,
    normals: usize,
    presented: u64,
    size: [u32; 2],
    split: u32,
}

static COMPOSED: Mutex<Option<Composed>> = Mutex::new(None);

/// `LARP_FSR_RR_BYPASS_TR` (default on; 0: the title's temporal pass as it is).
fn bypass() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = flag("LARP_FSR_RR_BYPASS_TR").unwrap_or(true);
        tracing::info!(on, "FSR Ray Regeneration: the title's reflection temporal pass bypassed where denoised (LARP_FSR_RR_BYPASS_TR)");
        on
    })
}

fn skip_bypass(why: &str) {
    static LAST: Mutex<String> = Mutex::new(String::new());
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last != why {
        tracing::warn!("FSR Ray Regeneration: the title's temporal pass left as it is this frame: {why}");
        why.clone_into(&mut last);
    }
}

/// The title's textures and constants at its temporal pass ([`TEMPORAL`]).
pub(crate) struct Temporal {
    /// What it reads as the current frame (`t1+13`): our composite's texture.
    pub input: usize,
    /// Its float result (`t1+16`) and its packed one (`t1+18`).
    pub float_out: usize,
    pub packed_out: usize,
    /// cb+0x2A0 (0: the float result is written).
    pub packed: Option<u32>,
    /// Dwords 0 and 1 of the view at `t0+22`: the exposure the current frame is taken in by
    /// and the one its result is written out with, read from title memory (a constant view).
    pub exposure: Option<[f32; 2]>,
    /// The host copy of that view's bytes, read on the card (preferred: what the pass reads).
    pub exposure_on_card: Option<(ID3D12Resource, u64)>,
    /// What kind of view it is (for logs).
    pub exposure_view: &'static str,
}

/// After the title's temporal pass: the composite's value in place of its result where the
/// denoiser's was used (`LARP_FSR_RR_BYPASS_TR=0`: left as it is).
pub(crate) fn after_temporal(list: &HostList, t: &Temporal) -> bool {
    if !bypass() {
        return false;
    }
    let presented = crate::queue::presented();
    let Some(c) = *COMPOSED.lock().unwrap_or_else(|e| e.into_inner()) else { return false };
    if c.presented != presented {
        return false;
    }
    if t.input != c.output {
        skip_bypass(&format!("it reads {:#x}, not the composite's {:#x}", t.input, c.output));
        return false;
    }
    let Some(packed) = t.packed else {
        skip_bypass("its shared constants (cb+0x2A0) were not readable");
        return false;
    };
    let packed = packed != 0;
    let on_card = t.exposure_on_card.as_ref();
    let scale = t.exposure.map_or(0.0, |e| e[0] * e[1]);
    if on_card.is_none() && (!scale.is_finite() || scale <= 0.0) {
        skip_bypass(&format!("its exposure ({} view) has no host copy and reads {:?}", t.exposure_view, t.exposure));
        return false;
    }
    let exposure = t.exposure;
    let Some(host) = crate::host::host() else { return false };
    let device = &host.device;
    let as_this = |r: usize| r as This;
    let out_id = if packed { t.packed_out } else { t.float_out };
    let (Some(output), Some(composed), Some(normals)) = (
        (out_id != 0).then(|| crate::dlss::output_resource(list, as_this(out_id))).flatten(),
        crate::dlss::input_resource(list, as_this(c.output)),
        crate::dlss::input_resource(list, as_this(c.normals)),
    ) else {
        skip_bypass(&format!("a texture has no host copy (packed {packed}, result {out_id:#x})"));
        return false;
    };
    // SAFETY: a live resource.
    let od = unsafe { output.GetDesc() };
    let format = readable(od.Format);
    // The float result too is R9G9B9E5 in an R32_UINT texture on the host (`crate::formatviews`):
    // the console's view of it converts the pass's floats on store.
    let as_words = matches!(od.Format, DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R32_TYPELESS);
    let format_ok = as_words
        || (!packed && matches!(format, DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R32G32B32A32_FLOAT | DXGI_FORMAT_R11G11B10_FLOAT));
    if !format_ok || od.Width != u64::from(c.size[0]) || od.Height != c.size[1] {
        skip_bypass(&format!(
            "its result is {}x{} {:?} (packed {packed}), the composite {}x{}",
            od.Width, od.Height, od.Format, c.size[0], c.size[1]
        ));
        return false;
    }
    let passes = match bypass_passes(device) {
        Ok(p) => p,
        Err(why) => {
            skip_bypass(&format!("our pass: {why}"));
            return false;
        }
    };
    let made = if as_words { &passes.1 } else { &passes.0 };
    let heap = match next_heap(device) {
        Ok(h) => h,
        Err(e) => {
            skip_bypass(&format!("a descriptor heap: {e}"));
            return false;
        }
    };
    // SAFETY: our heap.
    let (cpu, gpu, step) = unsafe {
        (
            heap.GetCPUDescriptorHandleForHeapStart(),
            heap.GetGPUDescriptorHandleForHeapStart(),
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
        )
    };
    let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + i * step };
    srv(device, &normals, at(0));
    srv(device, &composed, at(1));
    if as_words {
        uav_as(device, &output, DXGI_FORMAT_R32_UINT, at(2));
    } else {
        uav(device, &output, at(2));
    }
    list.keep(&heap);
    #[cfg(feature = "diagnostics")]
    crate::passrec::fsrrr(list, "before-bypass", format!("packed {packed} exposure {exposure:?}"), &[("title-temporal", &output, 0x8, false)]);
    crate::cardzones::own(list, "layer: FSR Ray Regeneration bypass");
    uav_barrier(list);
    let cut = rough_cutoffs();
    let bits = f32::to_bits;
    let constants: [u32; 8] = [c.size[0], c.size[1], bits(cut[0]), bits(cut[1]), c.split, bits(scale), u32::from(on_card.is_some()), 0];
    if let Some((buffer, _)) = on_card {
        list.keep(buffer);
    }
    // SAFETY: an open list, our heap, root signature and pipeline.
    unsafe {
        list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.list.SetComputeRootSignature(&made.root);
        list.list.SetPipelineState(&made.pso);
        list.list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(1, gpu);
        list.list.SetComputeRootShaderResourceView(2, on_card.map_or(0, |&(_, at)| at));
        list.list.Dispatch(c.size[0].div_ceil(8), c.size[1].div_ceil(8), 1);
    }
    uav_barrier(list);
    #[cfg(feature = "diagnostics")]
    crate::passrec::fsrrr(list, "after-bypass", String::new(), &[("rr-bypassed", &output, 0x8, false)]);
    static FIRST: AtomicBool = AtomicBool::new(false);
    static LAST_EXPOSURE: Mutex<[f32; 2]> = Mutex::new([0.0; 2]);
    if !FIRST.swap(true, Relaxed) {
        tracing::info!(packed, ?exposure, view = t.exposure_view, on_card = on_card.is_some(), format = ?od.Format, "FSR Ray Regeneration: first frame past the title's temporal pass");
    }
    let mut last = LAST_EXPOSURE.lock().unwrap_or_else(|e| e.into_inner());
    let now = exposure.unwrap_or_default();
    if *last != now {
        tracing::debug!(?exposure, "FSR Ray Regeneration: the temporal pass's exposure (title memory)");
        *last = now;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn our_passes_compile() {
        for (name, source) in
            [("guide", GUIDE.to_owned()), ("composite", COMPOSE.to_owned()), ("bypass", bypass_source(false)), ("bypass packed", bypass_source(true))]
        {
            let code = compile_pass(&source);
            assert!(code.as_ref().is_ok_and(|c| !c.is_empty()), "{name}: {code:?}");
        }
    }

    /// The bypass's packing is the title's: R9G9B9E5 as DXGI reads it.
    #[test]
    fn the_titles_packing_is_r9g9b9e5() {
        fn encode(c: [f32; 3]) -> u32 {
            let v = c.map(|x| x.clamp(0.0, f32::from_bits(0x477f_8000)));
            let m = f32::from_bits(0x3780_0000).max(v[0]).max(v[1]).max(v[2]);
            let e = (m.to_bits().wrapping_add(0x0780_4000)) & 0x7f80_0000;
            let ef = f32::from_bits(e);
            let [r, g, b] = v.map(|x| (ef + x).to_bits());
            (b << 18) | ((e << 4).wrapping_add(0x1000_0000)) | (g << 9) | (r & 0x1ff)
        }
        fn decode(p: u32) -> [f32; 3] {
            let e = 2f32.powi((p >> 27) as i32 - 24);
            [(p & 0x1ff) as f32 * e, ((p >> 9) & 0x1ff) as f32 * e, ((p >> 18) & 0x1ff) as f32 * e]
        }
        for c in [[1.0, 0.5, 0.25], [0.003, 0.02, 0.0], [12.5, 300.0, 7.0], [0.7, 0.7, 0.7]] {
            let d = decode(encode(c));
            let m = c.iter().copied().fold(0.0, f32::max);
            for i in 0..3 {
                assert!((d[i] - c[i]).abs() <= m / 256.0, "{c:?} -> {d:?}");
            }
        }
    }

    #[test]
    fn rough_cutoffs_default_to_the_titles() {
        assert_eq!(rough_cutoffs(), [0.5, 0.75]);
    }

    #[test]
    fn motion_scale_requires_a_recent_frame_at_the_same_resolution() {
        let guide = MotionGuide { scale: [1.0, -1.0], render: [1920, 1088], presented: 10, vectors: 0 };
        assert_eq!(guide.to_uv([1920, 1088], 11), Some([1.0 / 1920.0, -1.0 / 1088.0]));
        assert_eq!(guide.to_uv([1706, 960], 11), None);
        assert_eq!(guide.to_uv([1920, 1088], 12), None);
        assert_eq!(guide.to_uv([1920, 1088], 9), None);
        assert_eq!(MotionGuide { scale: [f32::NAN, 1.0], ..guide }.to_uv([1920, 1088], 10), None);
    }
}
