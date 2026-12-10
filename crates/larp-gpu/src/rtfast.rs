//! `LARP_RT_FAST_TRACE=0|1|all` (off when unset): the flags the host ray
//! tracing structures are built with. Ported from GimzzyLarp V4.5.1
//! (`renderfast.rs` `rt_flags`/`rt_built`, GPL-3.0-or-later as ours), which
//! took it from a newer tree's `rt.rs` `fast_trace_flags`.
//!
//! - unset: the title's flags, nothing counted (one cached load a build).
//! - `0` / `report`: the title's flags, builds counted by kind (a line at exit).
//! - `1`: `PREFER_FAST_TRACE` in place of `PREFER_FAST_BUILD` on top levels and
//!   on bottom levels built without `ALLOW_UPDATE` (never refitted, so built once).
//! - `all`: on every build.
//!
//! Applied in `rt::host_inputs`, which the prebuild and the build both go
//! through, so the sizes the title is told fit the build. The choice takes
//! only the level and `ALLOW_UPDATE`, which a structure's build and its
//! updates share, so an update keeps its build's flags. Same geometry, same
//! picture: a slower build, a faster trace.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const ALLOW_UPDATE: u32 = 0x1;
const PREFER_FAST_TRACE: u32 = 0x4;
const PREFER_FAST_BUILD: u32 = 0x8;
const PERFORM_UPDATE: u32 = 0x20;

/// None: unset; Some(0) counted only; Some(1) top levels and never-refitted
/// bottom levels; Some(2) every build.
fn mode() -> Option<u8> {
    static MODE: OnceLock<Option<u8>> = OnceLock::new();
    *MODE.get_or_init(|| {
        let v = std::env::var("LARP_RT_FAST_TRACE").ok()?;
        let m = match v.trim() {
            "" => return None,
            "0" | "report" => 0,
            "1" => 1,
            "all" | "2" => 2,
            other => {
                tracing::warn!(value = other, "LARP_RT_FAST_TRACE: 0, 1 or all; anything else is unset");
                return None;
            }
        };
        let what = [
            "the title's build flags (builds counted)",
            "PREFER_FAST_TRACE on top levels and on bottom levels built without ALLOW_UPDATE",
            "PREFER_FAST_TRACE on every build",
        ];
        tracing::info!("host ray tracing: LARP_RT_FAST_TRACE={} {}; a line at exit", v.trim(), what[m as usize]);
        crate::stall::on_exit(exit_line);
        Some(m)
    })
}

/// `flags` (the title's) under `mode`: `PREFER_FAST_TRACE` in place of
/// `PREFER_FAST_BUILD` (the two exclude each other); every other flag as asked.
fn fast_trace_flags(mode: u8, top: bool, flags: u32) -> u32 {
    let on = match mode {
        1 => top || flags & ALLOW_UPDATE == 0,
        2 => true,
        _ => false,
    };
    if on { flags & !PREFER_FAST_BUILD | PREFER_FAST_TRACE } else { flags }
}

/// Builds by kind: top full, top update, bottom refittable full, bottom
/// never-refitted full, bottom update.
static BUILDS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static CHANGED: AtomicU64 = AtomicU64::new(0);
static FIRST_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

/// The flags the host is given for a structure of level `top` the title
/// asked `flags` of (prebuild and build alike).
#[inline]
pub(crate) fn flags(top: bool, flags: u32) -> u32 {
    match mode() {
        None | Some(0) => flags,
        Some(m) => fast_trace_flags(m, top, flags),
    }
}

/// A build (or update) recorded on the host with the title's `flags`.
pub(crate) fn built(top: bool, flags: u32) {
    let Some(mode) = mode() else { return };
    let _ = FIRST_FRAME.compare_exchange(u64::MAX, crate::frame::current(), Relaxed, Relaxed);
    let kind = match (top, flags & PERFORM_UPDATE != 0, flags & ALLOW_UPDATE != 0) {
        (true, false, _) => 0,
        (true, true, _) => 1,
        (false, false, true) => 2,
        (false, false, false) => 3,
        (false, true, _) => 4,
    };
    BUILDS[kind].fetch_add(1, Relaxed);
    if fast_trace_flags(mode, top, flags) != flags {
        CHANGED.fetch_add(1, Relaxed);
    }
}

fn exit_line() {
    let first = FIRST_FRAME.load(Relaxed);
    let frames = if first == u64::MAX { 1.0 } else { crate::frame::current().saturating_sub(first).max(1) as f64 };
    let b = BUILDS.each_ref().map(|c| c.load(Relaxed) as f64 / frames);
    tracing::info!(
        "host ray tracing (LARP_RT_FAST_TRACE) per frame over {frames:.0} frames: builds {:.2} (top levels {:.2} full, \
         {:.2} updates; bottom levels {:.2} full refittable, {:.2} full never refitted, {:.2} updates); \
         {:.2} built with PREFER_FAST_TRACE by the switch",
        b.iter().sum::<f64>(),
        b[0],
        b[1],
        b[2],
        b[3],
        b[4],
        CHANGED.load(Relaxed) as f64 / frames,
    );
}

#[cfg(test)]
mod tests {
    use super::fast_trace_flags;

    #[test]
    fn fast_trace_rewrite() {
        for top in [false, true] {
            assert_eq!(fast_trace_flags(0, top, 0x9), 0x9);
        }
        assert_eq!(fast_trace_flags(1, false, 0x8 | 0x2 | 0x10), 0x4 | 0x2 | 0x10);
        assert_eq!(fast_trace_flags(1, false, 0x8 | 0x1), 0x8 | 0x1);
        assert_eq!(fast_trace_flags(1, false, 0x8 | 0x1 | 0x20), 0x8 | 0x1 | 0x20);
        assert_eq!(fast_trace_flags(1, true, 0x8 | 0x1), 0x4 | 0x1);
        assert_eq!(fast_trace_flags(1, true, 0x8 | 0x1 | 0x20), 0x4 | 0x1 | 0x20);
        assert_eq!(fast_trace_flags(2, false, 0x8 | 0x1 | 0x20), 0x4 | 0x1 | 0x20);
        assert_eq!(fast_trace_flags(2, false, 0x0), 0x4);
    }
}
