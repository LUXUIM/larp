//! Compiles D3D12 Memory Allocator and the layer's two C functions over it (`d3d12ma/`), for
//! `src/texheap.rs`. Only a Windows target has D3D12.
//!
//! Compiles the frame-interpolation passes `src/fgcar/swap.rs` swaps in, from the patched
//! FidelityFX sources in `ffx/` (its `README.md`), into `OUT_DIR`. The compiler is dxc: the
//! one `DXC` names, else on a Windows host the newest of the Windows Kits, else `dxc` on the
//! path; `dxil.dll` must be beside it so the output is signed, as drivers refuse unsigned DXIL.

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=d3d12ma");
    version();
    passes();
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .include("d3d12ma")
        .file("d3d12ma/D3D12MemAlloc.cpp")
        .file("d3d12ma/shim.cpp")
        .flag_if_supported("/arch:AVX2")
        .warnings(false);
    if std::env::var("PROFILE").as_deref() != Ok("debug") {
        build.define("NDEBUG", None);
    }
    build.compile("larp_d3d12ma");
}

/// The build the F9 panel and the F10 title row name (`host::build_name`), so a bug report can say which
/// build it saw: `LARP_RELEASE_VERSION` where set (a release), else the checkout's `git describe --tags
/// --always` (the tag it is at, or past it by n commits), else none ("dev"). Watched: HEAD and the branch it
/// names, so a commit or a checkout makes it again.
fn version() {
    println!("cargo:rerun-if-env-changed=LARP_RELEASE_VERSION");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let git = root.join(".git");
    if git.is_dir() {
        let head = git.join("HEAD");
        println!("cargo:rerun-if-changed={}", head.display());
        if let Some(branch) = std::fs::read_to_string(&head).ok().and_then(|h| h.trim().strip_prefix("ref: ").map(str::to_owned)) {
            let branch = git.join(branch);
            if branch.is_file() {
                println!("cargo:rerun-if-changed={}", branch.display());
            }
        }
    }
    let version = std::env::var("LARP_RELEASE_VERSION")
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
        .or_else(|| {
            let out = Command::new("git").args(["describe", "--tags", "--always"]).current_dir(&root).output().ok()?;
            out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned()).filter(|v| !v.is_empty())
        });
    if let Some(version) = version {
        println!("cargo:rustc-env=LARP_VERSION={version}");
    }
}

/// The same search as `apps/larp/build.rs`.
fn dxc() -> PathBuf {
    if let Some(named) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return named.into();
    }
    #[cfg(windows)]
    {
        let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
            .into_iter()
            .flatten()
            .flatten()
            .map(|version| version.path().join("x64").join("dxc.exe"))
            .filter(|exe| exe.is_file())
            .collect();
        found.sort();
        if let Some(newest) = found.pop() {
            return newest;
        }
    }
    "dxc".into()
}

/// Output, shader (`ffx_frameinterpolation_<shader>.hlsl`), extra define.
const PASSES: [(&str, &str, Option<&str>); 4] = [
    ("disocclusion.dxil", "disocclusion_mask_pass", None),
    ("disocclusion-inverted.dxil", "disocclusion_mask_pass", Some("FFX_FRAMEINTERPOLATION_OPTION_INVERTED_DEPTH=1")),
    ("interpolation.dxil", "pass", None),
    ("interpolation-no-edge.dxil", "pass", Some("LARP_NO_EDGE_FADE=1")),
];

fn passes() {
    let fsr3 = Path::new(env!("CARGO_MANIFEST_DIR")).join("ffx/Kits/FidelityFX/framegeneration/fsr3");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    println!("cargo:rerun-if-changed=ffx");
    println!("cargo:rerun-if-env-changed=DXC");
    let compiler = dxc();
    let failed: Vec<String> = std::thread::scope(|scope| {
        let jobs: Vec<_> = PASSES
            .iter()
            .map(|&(name, shader, define)| {
                let (fsr3, to, compiler) = (&fsr3, out.join(name), &compiler);
                scope.spawn(move || compile(compiler, fsr3, shader, define, &to).map_err(|e| format!("{name}: {e}")))
            })
            .collect();
        jobs.into_iter().filter_map(|job| job.join().unwrap().err()).collect()
    });
    assert!(failed.is_empty(), "frame-interpolation passes:\n{}", failed.join("\n"));
}

fn compile(dxc: &Path, fsr3: &Path, shader: &str, define: Option<&str>, to: &Path) -> Result<(), String> {
    let mut command = Command::new(dxc);
    command.args(["-nologo", "-T", "cs_6_2", "-E", "CS", "-O3", "-HV", "2018", "-Qstrip_rootsignature"]);
    command.args(["-DFFX_GPU=1", "-DFFX_HLSL=1", "-DFFX_HALF=0"]);
    if let Some(define) = define {
        command.arg(format!("-D{define}"));
    }
    let run = command
        .arg("-I")
        .arg(fsr3.join("include/gpu"))
        .arg("-Fo")
        .arg(to)
        .arg(fsr3.join(format!("internal/shaders/ffx_frameinterpolation_{shader}.hlsl")))
        .output()
        .map_err(|e| format!("dxc ({}) did not start: {e}; name the compiler in DXC", dxc.display()))?;
    if !run.status.success() {
        return Err(String::from_utf8_lossy(&run.stderr).into_owned());
    }
    let bytes = std::fs::read(to).map_err(|e| format!("{}: {e}", to.display()))?;
    if bytes.get(..4) != Some(b"DXBC") {
        return Err("not a DXBC container".into());
    }
    if bytes[4..20].iter().all(|&b| b == 0) {
        return Err(format!("unsigned (zero checksum): no dxil.dll beside {}", dxc.display()));
    }
    Ok(())
}
