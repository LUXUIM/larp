//! AMD FSR Ray Regeneration (the FidelityFX denoiser, `amd_fidelityfx_denoiser_dx12.dll`, RX 9000
//! cards) on the title's stochastic reflections, in place of the title's own spatial filter.
//! Opt-in: `LARP_FSR_RR=1`.
//!
//! Where it stands in the title's frame (GI quality high; render 1920x1088, reflections at half
//! that, as a pass record showed): `CS_RayPrePass_Opaque_SSR` and the BVH fallback
//! `RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar` trace one ray per reflection pixel; a
//! shading pass writes the noisy, demodulated reflection radiance (R11G11B10, half size); the two
//! spatial filters `SpatialFilter_Std` (63381c3250b287fa) and `SpatialFilter` (ff6fdf23ce0b9048)
//! read it with the ray hit distances (R32_FLOAT) and the G-buffer and write the filtered,
//! full-size result (R11G11B10) that `TemporalResolve2_Opaque_FrameStatistics` then accumulates.
//!
//! After the title's `SpatialFilter` is recorded, this records, on the same host list:
//! 1. a guide pass at the reflections' size: the denoiser's inputs from the title's textures
//!    (radiance and hit distance; signed linear depth, from the title's own; motion vectors in UV
//!    with the linear depth's change; octahedral normals with roughness, from the G-buffer's
//!    24-bit octahedral normals and gloss; the square root of the specular albedo, from F0);
//! 2. the denoiser's dispatch (indirect specular);
//! 3. a composite at full size into the texture the spatial filters wrote: the denoised radiance
//!    where the surface is smooth, the title's where it is rough (the title traces no reflection
//!    there and fills in from elsewhere), blended between by roughness as the title's own cutoff
//!    (`LARP_FSR_RR_ROUGH`, default `0.5,0.75`).
//!
//! `LARP_FSR_RR_SPLIT=1` keeps the title's result on the left half of the screen (an A/B in one
//! picture); `LARP_FSR_RR_VIEW=noisy|weight` shows the guide's input or the blend weight instead.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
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
    /// Ray hit distances, half size (`t1+7`).
    pub hit: usize,
    /// The filters' full-size result (`t1+9`).
    pub output: usize,
    /// The G-buffer's octahedral normals and gloss (`t0+115`) and F0 (`t0+83`), full size.
    pub normals: usize,
    pub specular: usize,
    /// Motion vectors, full size (`t0+66`).
    pub motion: usize,
}

/// The title's motion vector scale and render size, as its upscaler dispatch last gave them
/// (`crate::fsr`), as f32 bits: scale x, scale y, width, height.
static VECTORS: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];

/// The title's upscaler dispatch gave this motion vector scale for this render size.
pub(crate) fn note_vectors(scale: [f32; 2], render: [u32; 2]) {
    VECTORS[0].store(scale[0].to_bits(), Relaxed);
    VECTORS[1].store(scale[1].to_bits(), Relaxed);
    VECTORS[2].store(render[0], Relaxed);
    VECTORS[3].store(render[1], Relaxed);
}

// ---------------------------------------------------------------------------------------------
// The title's own temporal pass on the reflections

/// The title's image base, for the build whose reflection settings are known (0: another build).
static TITLE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The title at `base` is the build of BLAKE3 `blake3_hex`. Call before the title runs.
pub fn set_title(blake3_hex: &str, base: usize) {
    if blake3_hex.starts_with("b99f876b74d4a77f") {
        TITLE.store(base, Relaxed);
    }
}

/// `.data` of build b99f876b (sov87/larp-rt-ultra `docs/IMPLEMENTATION_GUIDE.md`, its DLSS-RR
/// pass-through column): the title's stochastic-reflection temporal pass, read every frame. With
/// the denoiser's own history in front of it, the title's history (up to 8 frames, a 5% least
/// blend) lags the reflections behind any motion: one sample, a ramp of one frame, 40% least.
/// Each with its stock value, which must be there (or ours) before anything is written.
const TEMPORAL: [(usize, u32, u32); 6] = [
    (0x06B4_DF18, 2, 1),                                 // sample cap (i32)
    (0x06B4_DF1C, 2, 1),                                 // sample cap, second (i32)
    (0x06B4_DF48, 0x4100_0000, 0x3F80_0000),             // ramp, frames (8.0 -> 1.0)
    (0x06B4_DF40, 0x3D4C_CCCD, 0x3ECC_CCCD),             // least blend (0.05 -> 0.40)
    (0x06B4_DF00, 0x3CCC_CCCD, 0x3E19_999A),             // blend bounds (0.025 -> 0.15)
    (0x06B4_DF04, 0x3D4C_CCCD, 0x3E99_999A),             // (0.05 -> 0.30)
];

/// Sets the title's reflection temporal pass for the denoiser (`LARP_FSR_RR_TEMPORAL=0`: left
/// as it is). The title rewrites the caps when its reflection settings reset: set every frame.
fn temporal_for_denoiser() {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| flag("LARP_FSR_RR_TEMPORAL").unwrap_or(true)) {
        return;
    }
    let base = TITLE.load(Relaxed);
    if base == 0 {
        return;
    }
    static REFUSED: AtomicBool = AtomicBool::new(false);
    if REFUSED.load(Relaxed) {
        return;
    }
    // SAFETY: writable `.data` of the verified build's mapped image, read by the title every
    // frame; four-byte aligned words.
    unsafe {
        for &(rva, stock, ours) in &TEMPORAL {
            let word = (base + rva) as *mut u32;
            let now = word.read_volatile();
            if now == ours {
                continue;
            }
            if now != stock {
                REFUSED.store(true, Relaxed);
                tracing::warn!(rva = format_args!("{rva:#x}"), now = format_args!("{now:#x}"), stock = format_args!("{stock:#x}"),
                    "FSR Ray Regeneration: the title's reflection temporal setting is not its stock value; left alone");
                return;
            }
            word.write_volatile(ours);
        }
    }
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::info!("FSR Ray Regeneration: the title's reflection temporal pass set to one frame (LARP_FSR_RR_TEMPORAL=0: as it was)");
    }
}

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

const GUIDE: &str = r#"
#define RS "RootConstants(num32BitConstants=20, b0), DescriptorTable(SRV(t0, numDescriptors=7), UAV(u0, numDescriptors=5))"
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
    float miss_distance;
    float2 pad;
};
Texture2D<float3> noisy : register(t0);
Texture2D<float> hit : register(t1);
Texture2D<float> depth_now : register(t2);
Texture2D<float> depth_was : register(t3);
Texture2D<float2> motion : register(t4);
Texture2D<float4> g_normals : register(t5);
Texture2D<float4> g_specular : register(t6);
RWTexture2D<float4> o_signal : register(u0);
RWTexture2D<float> o_depth : register(u1);
RWTexture2D<float4> o_motion : register(u2);
RWTexture2D<float4> o_normals : register(u3);
RWTexture2D<float4> o_specular : register(u4);

float3 oct24(float3 gba) {
    uint3 b = (uint3)round(saturate(gba) * 255.0);
    uint p = b.x | (b.y << 8) | (b.z << 16);
    float2 e = float2((float)(p & 0xfff), (float)((p >> 12) & 0xfff)) / 2047.5 - 1.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.x -= n.x >= 0.0 ? t : -t;
    n.y -= n.y >= 0.0 ? t : -t;
    return n;
}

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
    uint2 full = min(id.xy * 2, full_size - 1);

    float3 c = noisy[id.xy];
    c = all(isfinite(c)) ? max(c, 0.0) : float3(0.0, 0.0, 0.0);
    float h = hit[id.xy];
    h = (isfinite(h) && h > 0.0) ? h : miss_distance;
    o_signal[id.xy] = float4(c, h);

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
    float ls = dot(n, n);
    n = ls > 1e-12 ? n * rsqrt(ls) : float3(0.0, 0.0, 1.0);
    float rough = saturate(1.0 - nt.r);
    // Rough pixels (no reflection ray, the title fills them in) a material of their own, so that
    // nothing of them mixes into the traced ones.
    float material = rough > rough_cut ? 1.0 : 0.0;
    o_normals[id.xy] = float4(octahedron(n), rough, material);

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
#define RS "RootConstants(num32BitConstants=8, b0), DescriptorTable(SRV(t0, numDescriptors=1), UAV(u0, numDescriptors=3))"
cbuffer Constants : register(b0) {
    uint width;
    uint height;
    float rough_from;
    float rough_to;
    uint split_x;
    uint mode;
    float2 pad;
};
Texture2D<float4> g_normals : register(t0);
RWTexture2D<float4> denoised : register(u0);
RWTexture2D<float4> signal : register(u1);
RWTexture2D<float3> output : register(u2);

float4 bilinear(RWTexture2D<float4> t, float2 at, uint2 size) {
    float2 p = at - 0.5;
    int2 i = (int2)floor(p);
    float2 f = p - (float2)i;
    int2 hi = (int2)size - 1;
    float4 a = t[clamp(i, 0, hi)];
    float4 b = t[clamp(i + int2(1, 0), 0, hi)];
    float4 c = t[clamp(i + int2(0, 1), 0, hi)];
    float4 d = t[clamp(i + int2(1, 1), 0, hi)];
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height || id.x < split_x) {
        return;
    }
    float rough = saturate(1.0 - g_normals[id.xy].r);
    float w = 1.0 - smoothstep(rough_from, rough_to, rough);
    uint2 half_size = uint2(width, height) / 2;
    float2 at = (float2(id.xy) + 0.5) * 0.5;
    if (mode == 2u) {
        output[id.xy] = float3(w, w, w);
        return;
    }
    if (w <= 0.0) {
        return;
    }
    float3 r = mode == 1u ? bilinear(signal, at, half_size).rgb : bilinear(denoised, at, half_size).rgb;
    r = all(isfinite(r)) ? max(r, 0.0) : float3(0.0, 0.0, 0.0);
    float3 title = output[id.xy];
    output[id.xy] = lerp(title, r, w);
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
    let code = crate::host::compile(source, windows::core::s!("main"), windows::core::s!("cs_5_1"))
        .map_err(|e| format!("HLSL compile: {e}"))?;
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

fn passes(device: &ID3D12Device) -> Result<&'static (Made, Made), String> {
    static MADE: OnceLock<Result<(Made, Made), String>> = OnceLock::new();
    MADE.get_or_init(|| Ok((make(device, GUIDE)?, make(device, COMPOSE)?))).as_ref().map_err(Clone::clone)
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
    // SAFETY: a live resource and a slot of our heap.
    unsafe {
        let format = readable(resource.GetDesc().Format);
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
    // SAFETY: a live resource that allows unordered access and a slot of our heap.
    unsafe {
        let format = readable(resource.GetDesc().Format);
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

// ---------------------------------------------------------------------------------------------
// The denoiser's context

struct Context {
    handle: ffx::Context,
    size: [u32; 2],
    frame: u32,
    camera_at: Option<[f32; 3]>,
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
        flags: 0,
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
    Ok(handle)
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
        look(inputs.hit, false),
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
    // SAFETY: live resources.
    let (nd, od) = unsafe { (noisy.GetDesc(), output.GetDesc()) };
    let size = [nd.Width as u32, nd.Height];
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
    let scale = [f32::from_bits(VECTORS[0].load(Relaxed)), f32::from_bits(VECTORS[1].load(Relaxed))];
    let render = [VECTORS[2].load(Relaxed), VECTORS[3].load(Relaxed)];
    if render[0] == 0 || render[1] == 0 {
        skip("the title's upscaler has not given its motion vector scale yet");
        return false;
    }
    let motion_to_uv = [scale[0] / render[0] as f32, scale[1] / render[1] as f32];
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
            Ok(handle) => *context = Some(Context { handle, size, frame: 0, camera_at: None }),
            Err(why) => {
                give_up(&why);
                return false;
            }
        }
    }
    let ctx = context.as_mut().expect("made above");

    temporal_for_denoiser();
    crate::cardzones::own(list, "layer: FSR Ray Regeneration");
    // The title's filter wrote what we read and overwrite.
    uav_barrier(list);

    // Our heap: the guide's 7 views and 5 targets, the composite's view and 3 targets.
    // SAFETY: a private shader-visible heap of ours.
    let heap: ID3D12DescriptorHeap = match unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 16,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ..Default::default()
        })
    } {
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
    for (i, r) in [signal, lin, mvs, nrm, spc].into_iter().enumerate() {
        uav(device, r, at(7 + i));
    }
    srv(device, normals, at(12));
    for (i, r) in [denoised, signal, output].into_iter().enumerate() {
        uav(device, r, at(13 + i));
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
        u32::from(depth_was.is_some()),
        bits(cut[1]),
        bits(1000.0),
        0,
        0,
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
    let reset = ctx.frame == 0 || ctx.camera_at.is_some_and(|was| {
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
        jitter: [0.0, 0.0],
        camera_delta: delta,
        view: cam.view,
        projection: cam.projection,
        depth_bounds: [0.01, 20000.0],
        render: size,
        frame: ctx.frame,
        flags: if reset { DISPATCH_RESET } else { 0 },
    };
    let mut handle = ctx.handle;
    // SAFETY: our context, an open list and live resources described as they stand.
    let result = unsafe { (api.dispatch)(&mut handle, &desc.header) };
    ctx.frame = ctx.frame.wrapping_add(1);
    ctx.camera_at = Some(cam.at);
    drop(context);
    if result != ffx::OK {
        give_up(&format!("the denoiser's dispatch returned FidelityFX {result}"));
        return true;
    }
    uav_barrier(list);

    // The composite into the title's result.
    let split = if flag("LARP_FSR_RR_SPLIT").unwrap_or(false) { size[0] } else { 0 };
    let compose: [u32; 8] = [size[0] * 2, size[1] * 2, bits(cut[0]), bits(cut[1]), split, view_mode(), 0, 0];
    // SAFETY: as the guide pass; the denoiser left the list with heaps of its own.
    unsafe {
        list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.list.SetComputeRootSignature(&passes.1.root);
        list.list.SetPipelineState(&passes.1.pso);
        list.list.SetComputeRoot32BitConstants(0, 8, compose.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(1, gpu_at(12));
        list.list.Dispatch((size[0] * 2).div_ceil(8), (size[1] * 2).div_ceil(8), 1);
    }
    uav_barrier(list);
    let n = DENOISED.fetch_add(1, Relaxed) + 1;
    if n == 1 {
        tracing::info!(?size, ?motion_to_uv, linear_depth_before = depth_was.is_some(), "FSR Ray Regeneration: first frame denoised");
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_guide_and_composite_compile() {
        for (name, source) in [("guide", GUIDE), ("composite", COMPOSE)] {
            let code = crate::host::compile(source, windows::core::s!("main"), windows::core::s!("cs_5_1"));
            assert!(code.as_ref().is_ok_and(|c| !c.is_empty()), "{name}: {code:?}");
        }
    }

    #[test]
    fn rough_cutoffs_default_to_the_titles() {
        assert_eq!(rough_cutoffs(), [0.5, 0.75]);
    }
}
