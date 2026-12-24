//! PPU-specific NVRTC compilation and host-memory tuning (gated behind `--features ppu`).
//!
//! Hardware parameters are probed dynamically at runtime rather than hardcoded:
//! - NVRTC compilation derives `--gpu-architecture=compute_<major><minor>`
//!   from the device's compute capability intersected with
//!   `nvrtcGetSupportedArchs` (overridable via `PEGAFLOW_PPU_ARCH`), avoiding
//!   both stock NVRTC's default bitcode output and hardcoded arch strings.
//! - NVRTC library and symbol availability are checked via `dlopen`/`dlsym`
//!   before calling into `cudarc::nvrtc`, so missing libraries or optional
//!   symbols degrade cleanly instead of panicking in `cudarc`'s dynamic loader.
//! - Host pinned pools probe `/sys/kernel/mm/transparent_hugepage/enabled`
//!   before hinting `madvise(MADV_HUGEPAGE)` on NUMA-local `mmap` +
//!   `cudaHostRegister(Mapped)` backings.

use std::ffi::{CStr, CString, c_int, c_void};
use std::fs;
use std::sync::Arc;

use cudarc::driver::{CudaContext, sys};
use cudarc::nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts, sys as nvrtc_sys};
use log::{debug, warn};

type NvrtcGetNumSupportedArchsFn = unsafe extern "C" fn(*mut c_int) -> nvrtc_sys::nvrtcResult;
type NvrtcGetSupportedArchsFn = unsafe extern "C" fn(*mut c_int) -> nvrtc_sys::nvrtcResult;

const NVRTC_CORE_SYMBOLS: &[&CStr] = &[
    c"nvrtcCreateProgram",
    c"nvrtcCompileProgram",
    c"nvrtcGetProgramLogSize",
    c"nvrtcGetProgramLog",
    c"nvrtcGetPTXSize",
    c"nvrtcGetPTX",
    c"nvrtcDestroyProgram",
];

struct DynLib(*mut c_void);

impl DynLib {
    fn open_nvrtc() -> Option<Self> {
        for candidate in cudarc::get_lib_name_candidates("nvrtc") {
            let Ok(c_name) = CString::new(candidate) else {
                continue;
            };
            // SAFETY: `c_name` is a valid NUL-terminated C string.
            let handle =
                unsafe { libc::dlopen(c_name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
            if !handle.is_null() {
                return Some(Self(handle));
            }
        }
        None
    }

    fn symbol(&self, name: &CStr) -> Option<*mut c_void> {
        // SAFETY: `self.0` is a valid `dlopen` handle and `name` is NUL-terminated.
        let ptr = unsafe { libc::dlsym(self.0, name.as_ptr()) };
        (!ptr.is_null()).then_some(ptr)
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        // SAFETY: `self.0` was opened by `dlopen` and is closed once here.
        unsafe {
            let _ = libc::dlclose(self.0);
        }
    }
}

fn parse_thp_enabled(contents: &str) -> bool {
    contents.contains("[always]") || contents.contains("[madvise]")
}

/// Returns `true` if Linux Transparent Huge Pages are enabled (`always` or `madvise`).
pub(crate) fn thp_available() -> bool {
    fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
        .map(|s| parse_thp_enabled(&s))
        .unwrap_or(false)
}

/// Hint Linux Transparent Huge Pages (`MADV_HUGEPAGE`) on a freshly `mmap`'d
/// pinned pool backing before parallel NUMA pre-touch and `cudaHostRegister`.
pub(crate) fn madvise_thp(ptr: *mut libc::c_void, size: usize) {
    // SAFETY: `ptr` is a valid anonymous mapping of `size` bytes from `mmap`.
    let rc = unsafe { libc::madvise(ptr, size, libc::MADV_HUGEPAGE) };
    if rc != 0 {
        warn!(
            "PPU: madvise(MADV_HUGEPAGE, size={size}) failed: {}",
            std::io::Error::last_os_error()
        );
    }
}

/// Resolve both optional NVRTC architecture enumeration symbols together so
/// missing either symbol falls back cleanly instead of panicking in `cudarc`.
fn resolve_arch_symbols_with<F>(mut lookup: F) -> Option<(*mut c_void, *mut c_void)>
where
    F: FnMut(&CStr) -> Option<*mut c_void>,
{
    let get_num = lookup(c"nvrtcGetNumSupportedArchs")?;
    let get_archs = lookup(c"nvrtcGetSupportedArchs")?;
    Some((get_num, get_archs))
}

fn check_core_symbols_with<F>(mut lookup: F) -> Result<(), &'static str>
where
    F: FnMut(&CStr) -> Option<*mut c_void>,
{
    for &sym in NVRTC_CORE_SYMBOLS {
        if lookup(sym).is_none() {
            return Err(sym.to_str().unwrap_or("<non-utf8>"));
        }
    }
    Ok(())
}

fn nvrtc_supported_archs(lib: &DynLib) -> Vec<i32> {
    let Some((num_ptr, archs_ptr)) = resolve_arch_symbols_with(|sym| lib.symbol(sym)) else {
        debug!("NVRTC arch enumeration symbols unavailable; falling back to device CC");
        return Vec::new();
    };
    // SAFETY: both pointers were resolved from `libnvrtc` for the exact C
    // signatures declared in `nvrtc.h`.
    let get_num: NvrtcGetNumSupportedArchsFn = unsafe { std::mem::transmute(num_ptr) };
    // SAFETY: same as above.
    let get_archs: NvrtcGetSupportedArchsFn = unsafe { std::mem::transmute(archs_ptr) };

    let mut num_archs: c_int = 0;
    // SAFETY: `num_archs` is a valid out-pointer.
    let rc = unsafe { get_num(&mut num_archs) };
    if rc != nvrtc_sys::nvrtcResult::NVRTC_SUCCESS || num_archs <= 0 {
        return Vec::new();
    }
    let Ok(len) = usize::try_from(num_archs) else {
        return Vec::new();
    };
    let mut archs = vec![0i32; len];
    // SAFETY: `archs` has length `num_archs` returned by `nvrtcGetNumSupportedArchs`.
    let rc = unsafe { get_archs(archs.as_mut_ptr()) };
    if rc != nvrtc_sys::nvrtcResult::NVRTC_SUCCESS {
        return Vec::new();
    }
    archs
}

/// Pick the highest NVRTC-supported virtual architecture `<= device_cc`,
/// falling back to `device_cc` when no supported list is available.
fn select_nvrtc_arch(device_cc: i32, supported: &[i32]) -> i32 {
    supported
        .iter()
        .copied()
        .filter(|&a| a <= device_cc)
        .max()
        .unwrap_or(device_cc)
}

fn resolve_nvrtc_arch(ctx: &Arc<CudaContext>, lib: &DynLib) -> Result<String, String> {
    if let Ok(arch) = std::env::var("PEGAFLOW_PPU_ARCH") {
        let trimmed = arch.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_owned());
        }
    }
    let major = ctx
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .map_err(|e| format!("query compute capability major failed: {e:?}"))?;
    let minor = ctx
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .map_err(|e| format!("query compute capability minor failed: {e:?}"))?;
    let device_cc = major * 10 + minor;
    let supported = nvrtc_supported_archs(lib);
    let target = select_nvrtc_arch(device_cc, &supported);
    debug!(
        "Resolved PPU NVRTC target architecture: compute_{target} \
         (device_cc={device_cc}, supported={supported:?})"
    );
    Ok(format!("compute_{target}"))
}

/// Compile CUDA C source via NVRTC targeting the architecture dynamically
/// probed for `ctx` (or `PEGAFLOW_PPU_ARCH` when explicitly set).
pub(crate) fn compile_ptx_for_device(ctx: &Arc<CudaContext>, src: &str) -> Result<Ptx, String> {
    let lib = DynLib::open_nvrtc()
        .ok_or_else(|| "PPU NVRTC unavailable: failed to load libnvrtc".to_owned())?;
    if let Err(missing) = check_core_symbols_with(|sym| lib.symbol(sym)) {
        return Err(format!("PPU NVRTC missing required symbol: {missing}"));
    }
    let arch = resolve_nvrtc_arch(ctx, &lib)?;
    let opts = CompileOptions {
        options: vec![format!("--gpu-architecture={arch}")],
        ..Default::default()
    };
    compile_ptx_with_opts(src, opts)
        .map_err(|e| format!("PPU NVRTC compile ({arch}) failed: {e:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_thp_enabled_detects_active_mode() {
        assert!(parse_thp_enabled("[always] madvise never\n"));
        assert!(parse_thp_enabled("always [madvise] never\n"));
        assert!(!parse_thp_enabled("always madvise [never]\n"));
        assert!(!parse_thp_enabled(""));
    }

    #[test]
    fn select_nvrtc_arch_clamps_to_supported_set() {
        assert_eq!(select_nvrtc_arch(89, &[80, 89]), 89);
        assert_eq!(select_nvrtc_arch(120, &[75, 80, 89, 90]), 90);
        assert_eq!(select_nvrtc_arch(89, &[]), 89);
        assert_eq!(select_nvrtc_arch(70, &[80, 89]), 70);
    }

    #[test]
    fn arch_symbol_probe_requires_both_symbols() {
        let dummy = std::ptr::dangling_mut::<c_void>();
        // Missing nvrtcGetSupportedArchs while nvrtcGetNumSupportedArchs exists.
        assert!(
            resolve_arch_symbols_with(|sym| (sym == c"nvrtcGetNumSupportedArchs").then_some(dummy))
                .is_none()
        );
        // Missing nvrtcGetNumSupportedArchs while nvrtcGetSupportedArchs exists.
        assert!(
            resolve_arch_symbols_with(|sym| (sym == c"nvrtcGetSupportedArchs").then_some(dummy))
                .is_none()
        );
        assert!(resolve_arch_symbols_with(|_| Some(dummy)).is_some());
    }

    #[test]
    fn core_symbol_probe_reports_missing_symbol() {
        let dummy = std::ptr::dangling_mut::<c_void>();
        assert_eq!(
            check_core_symbols_with(|sym| (sym != c"nvrtcGetPTX").then_some(dummy)),
            Err("nvrtcGetPTX")
        );
        assert_eq!(check_core_symbols_with(|_| Some(dummy)), Ok(()));
    }
}
