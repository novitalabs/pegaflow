//! PPU-specific transfer, NVRTC compilation, and host-memory tuning (gated behind `--features ppu`).
//!
//! Hardware parameters are probed dynamically at runtime rather than hardcoded:
//! - NVRTC compilation derives `--gpu-architecture=compute_<major><minor>`
//!   from the device's compute capability intersected with
//!   `nvrtcGetSupportedArchs` (overridable via `PEGAFLOW_PPU_ARCH`), avoiding
//!   both stock NVRTC's default bitcode output and hardcoded arch strings.
//! - NVRTC library and symbol availability are checked via `dlopen`/`dlsym`
//!   before calling into `cudarc::nvrtc`, so missing libraries or optional
//!   symbols degrade cleanly instead of panicking in `cudarc`'s dynamic loader.
//! - Multi-stream DMA sizes its auxiliary non-blocking stream pool from
//!   `CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT` (overridable via
//!   `PEGAFLOW_PPU_DMA_STREAMS`) and drains all submitted streams on error.
//! - Zero-copy mapped-descriptor PPU kernel dispatches fragmented small copies
//!   (`< PEGAFLOW_PPU_KERNEL_THRESHOLD`, default 96 KiB) with `>= 2` fragments,
//!   guarding descriptor buffer reuse/growth with a completion event.
//! - Host pinned pools probe `/sys/kernel/mm/transparent_hugepage/enabled`
//!   before hinting `madvise(MADV_HUGEPAGE)` on NUMA-local `mmap` +
//!   `cudaHostRegister(Mapped)` backings.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_int, c_void};
use std::fs;
use std::mem::MaybeUninit;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock, Weak};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg, sys,
};
use cudarc::nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts, sys as nvrtc_sys};
use log::{debug, info, warn};
use parking_lot::Mutex;

use crate::EngineError;
use crate::transfer::{CopyDesc, TransferBackend, TransferMode, quarantine_buffer};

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

/// Upper bound sanity clamp on auxiliary DMA streams per worker.
const MAX_DMA_STREAMS: usize = 16;
/// Heuristic crossover between multi-stream DMA (`>= threshold`) and a single
/// zero-copy copy kernel launch (`< threshold` with `>= 2` fragments).
const DEFAULT_KERNEL_THRESHOLD_BYTES: usize = 96 * 1024;
/// Preferred threadblock width for the batch copy kernel, clamped to the
/// device's `MAX_THREADS_PER_BLOCK`.
const PREFERRED_BLOCK_DIM: u32 = 256;

/// 4x-unrolled `int4` vectorized batch copy kernel with 16-byte alignment check
/// and byte-exact scalar fallback. Reads descriptors directly from mapped pinned
/// host memory (zero descriptor H2D bounce).
const PPU_COPY_KERNEL_SRC: &str = r#"
extern "C" __global__ void pega_batch_copy_ppu(const unsigned long long* __restrict__ descs, int n) {
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        char* dst = (char*)descs[3 * i + 0];
        const char* src = (const char*)descs[3 * i + 1];
        unsigned long long size = descs[3 * i + 2];
        if (((((unsigned long long)dst) | ((unsigned long long)src)) & 15ULL) == 0ULL) {
            int4* __restrict__ dst16 = (int4*)dst;
            const int4* __restrict__ src16 = (const int4*)src;
            unsigned long long n16 = size >> 4;
            unsigned long long step = (unsigned long long)blockDim.x;
            unsigned long long j = (unsigned long long)threadIdx.x;
            for (; j + 3 * step < n16; j += 4 * step) {
                int4 a = src16[j];
                int4 b = src16[j + step];
                int4 c = src16[j + 2 * step];
                int4 d = src16[j + 3 * step];
                dst16[j] = a;
                dst16[j + step] = b;
                dst16[j + 2 * step] = c;
                dst16[j + 3 * step] = d;
            }
            for (; j < n16; j += step) {
                dst16[j] = src16[j];
            }
            for (unsigned long long t = (n16 << 4) + (unsigned long long)threadIdx.x; t < size; t += step) {
                dst[t] = src[t];
            }
        } else {
            for (unsigned long long t = (unsigned long long)threadIdx.x; t < size; t += (unsigned long long)blockDim.x) {
                dst[t] = src[t];
            }
        }
    }
}
"#;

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

/// Coalesce concurrent cold-start initialization per cache key so parallel
/// workers requesting the same key invoke `init` only once.
///
/// The outer map lock is held only to look up or insert the per-key entry
/// mutex; `init` runs under that per-key mutex, leaving unrelated keys
/// uncontended. Failed initializations are not cached.
fn get_or_try_init_cached<K, V, E>(
    cache: &Mutex<HashMap<K, Arc<Mutex<Option<V>>>>>,
    key: K,
    init: impl FnOnce() -> Result<V, E>,
) -> Result<V, E>
where
    K: Eq + std::hash::Hash,
    V: Clone,
{
    let entry = {
        let mut guard = cache.lock();
        Arc::clone(
            guard
                .entry(key)
                .or_insert_with(|| Arc::new(Mutex::new(None))),
        )
    };
    let mut slot = entry.lock();
    if let Some(cached) = slot.as_ref() {
        return Ok(cached.clone());
    }
    let value = init()?;
    *slot = Some(value.clone());
    Ok(value)
}

/// Coalesce concurrent cold-start initialization for weakly-cached `Arc<V>`
/// values (such as per-context `CudaModule` handles).
fn get_or_try_init_weak_cached<K, V, E>(
    cache: &Mutex<HashMap<K, Arc<Mutex<Weak<V>>>>>,
    key: K,
    init: impl FnOnce() -> Result<Arc<V>, E>,
) -> Result<Arc<V>, E>
where
    K: Eq + std::hash::Hash,
{
    let entry = {
        let mut guard = cache.lock();
        // Prune dead entries only when their per-key mutex is not held by another worker.
        guard.retain(|_, cell| {
            Arc::strong_count(cell) > 1
                || cell.try_lock().is_none_or(|weak| weak.strong_count() > 0)
        });
        Arc::clone(
            guard
                .entry(key)
                .or_insert_with(|| Arc::new(Mutex::new(Weak::new()))),
        )
    };
    let mut slot = entry.lock();
    if let Some(existing) = slot.upgrade() {
        return Ok(existing);
    }
    let value = init()?;
    *slot = Arc::downgrade(&value);
    Ok(value)
}

/// Compile CUDA C source via NVRTC targeting the architecture dynamically
/// probed for `ctx` (or `PEGAFLOW_PPU_ARCH` when explicitly set).
///
/// Compiled PTX is cached in-process by `(arch, src)` with per-key coalescing
/// so concurrent cold-start workers compile each `(arch, src)` at most once.
pub(crate) fn compile_ptx_for_device(ctx: &Arc<CudaContext>, src: &str) -> Result<Ptx, String> {
    let lib = DynLib::open_nvrtc()
        .ok_or_else(|| "PPU NVRTC unavailable: failed to load libnvrtc".to_owned())?;
    if let Err(missing) = check_core_symbols_with(|sym| lib.symbol(sym)) {
        return Err(format!("PPU NVRTC missing required symbol: {missing}"));
    }
    let arch = resolve_nvrtc_arch(ctx, &lib)?;
    type PtxCache = Mutex<HashMap<(String, String), Arc<Mutex<Option<Ptx>>>>>;
    static PTX_CACHE: OnceLock<PtxCache> = OnceLock::new();
    let cache = PTX_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (arch.clone(), src.to_owned());
    get_or_try_init_cached(cache, key, || {
        let opts = CompileOptions {
            options: vec![format!("--gpu-architecture={arch}")],
            ..Default::default()
        };
        compile_ptx_with_opts(src, opts)
            .map_err(|e| format!("PPU NVRTC compile ({arch}) failed: {e:?}"))
    })
}

#[derive(Debug, Clone)]
struct PpuTransferConfig {
    dma_streams_override: Option<usize>,
    kernel_threshold_bytes: usize,
    hybrid_in_direct: bool,
}

fn transfer_config() -> &'static PpuTransferConfig {
    static CFG: OnceLock<PpuTransferConfig> = OnceLock::new();
    CFG.get_or_init(|| {
        let dma_streams_override = std::env::var("PEGAFLOW_PPU_DMA_STREAMS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|n| n.clamp(1, MAX_DMA_STREAMS));
        let kernel_threshold_bytes = std::env::var("PEGAFLOW_PPU_KERNEL_THRESHOLD")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(DEFAULT_KERNEL_THRESHOLD_BYTES);
        let hybrid_in_direct = std::env::var("PEGAFLOW_PPU_HYBRID_DIRECT")
            .ok()
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        PpuTransferConfig {
            dma_streams_override,
            kernel_threshold_bytes,
            hybrid_in_direct,
        }
    })
}

fn should_init_kernel(mode: TransferMode, cfg: &PpuTransferConfig) -> bool {
    cfg.kernel_threshold_bytes > 0
        && match mode {
            TransferMode::Kernel => true,
            TransferMode::Direct => cfg.hybrid_in_direct,
        }
}

fn probe_dma_streams(ctx: &Arc<CudaContext>, override_count: Option<usize>) -> usize {
    if let Some(n) = override_count {
        return n;
    }
    ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT)
        .ok()
        .and_then(|n| usize::try_from(n).ok())
        .map_or(1, |n| n.clamp(1, MAX_DMA_STREAMS))
}

/// A coalesced contiguous range carrying both host VA (for DMA) and mapped
/// device VA (for the zero-copy PPU copy kernel).
#[derive(Clone, Copy, Debug)]
struct MergedCopy {
    device: u64,
    host: *mut u8,
    host_device: u64,
    size: usize,
}

/// Returns `true` if any two non-empty copies in `copies` have overlapping
/// destination byte ranges (device addresses for H2D, host addresses for D2H).
/// When destinations overlap, reordering or fanning out across streams would
/// change observable write order or cause a data race.
fn has_overlapping_destinations(copies: &[CopyDesc], host_is_src: bool) -> bool {
    if copies.len() < 2 {
        return false;
    }
    let mut ranges: Vec<(u64, u64)> = copies
        .iter()
        .filter(|c| c.size > 0)
        .map(|c| {
            let start = if host_is_src {
                c.device
            } else {
                c.host as usize as u64
            };
            (start, start.saturating_add(c.size as u64))
        })
        .collect();
    if ranges.len() < 2 {
        return false;
    }
    if !ranges.windows(2).all(|w| w[0].0 <= w[1].0) {
        ranges.sort_unstable_by_key(|&(start, _)| start);
    }
    ranges.windows(2).any(|w| w[0].1 > w[1].0)
}

/// Sort `copies` by `(device_allocation, host_allocation, device)` when out of
/// order, then merge runs contiguous on both device and host sides.
fn sort_and_merge(copies: &[CopyDesc]) -> Vec<MergedCopy> {
    if copies.is_empty() {
        return Vec::new();
    }
    if copies.len() == 1 {
        let c = copies[0];
        return vec![MergedCopy {
            device: c.device,
            host: c.host,
            host_device: c.host_device,
            size: c.size,
        }];
    }

    let already_ordered = copies.windows(2).all(|w| {
        (w[0].device_allocation, w[0].host_allocation, w[0].device)
            <= (w[1].device_allocation, w[1].host_allocation, w[1].device)
    });

    if already_ordered {
        merge_sorted(copies)
    } else {
        let mut sorted: Vec<CopyDesc> = copies.to_vec();
        sorted.sort_unstable_by_key(|c| (c.device_allocation, c.host_allocation, c.device));
        merge_sorted(&sorted)
    }
}

fn merge_sorted(copies: &[CopyDesc]) -> Vec<MergedCopy> {
    let mut out = Vec::with_capacity(copies.len());
    let mut i = 0;
    while i < copies.len() {
        let start = copies[i];
        let mut size = start.size;
        let mut j = i + 1;
        while j < copies.len() {
            let next = copies[j];
            let same_allocations = start.device_allocation == next.device_allocation
                && start.host_allocation == next.host_allocation;
            let device_contiguous = start.device + size as u64 == next.device;
            let host_contiguous = start.host.wrapping_add(size) == next.host;
            let host_device_contiguous = start.host_device + size as u64 == next.host_device;
            if same_allocations && device_contiguous && host_contiguous && host_device_contiguous {
                size += next.size;
                j += 1;
            } else {
                break;
            }
        }
        out.push(MergedCopy {
            device: start.device,
            host: start.host,
            host_device: start.host_device,
            size,
        });
        i = j;
    }
    out
}

/// Split merged copies into `(dma_copies, kernel_copies)` according to
/// `kernel_threshold`. A lone small copy is promoted to DMA to avoid kernel
/// launch overhead.
fn partition_copies(
    merged: Vec<MergedCopy>,
    kernel_threshold: usize,
    use_kernel: bool,
) -> (Vec<MergedCopy>, Vec<MergedCopy>) {
    let (mut large, mut small) = if use_kernel && kernel_threshold > 0 {
        merged.into_iter().partition(|m| m.size >= kernel_threshold)
    } else {
        (merged, Vec::new())
    };

    if small.len() == 1
        && let Some(item) = small.pop()
    {
        large.push(item);
    }

    (large, small)
}

/// Mapped pinned host descriptor array (`[dst, src, size, ...]`) owned via
/// explicit free or quarantine (never freed on `Drop` while GPU reads may
/// still be in flight).
struct MappedDescBuf {
    host: NonNull<MaybeUninit<u64>>,
    device: u64,
    cap_u64: usize,
}

// SAFETY: `MappedDescBuf` points to pinned host memory (or test heap memory)
// uniquely owned by a single GPU worker thread or quarantined permanently.
unsafe impl Send for MappedDescBuf {}

impl MappedDescBuf {
    fn alloc_cuda(min_u64: usize) -> Result<Self, String> {
        let cap_u64 = min_u64.next_power_of_two().max(4096);
        let bytes = cap_u64
            .checked_mul(std::mem::size_of::<u64>())
            .ok_or_else(|| format!("descriptor buffer size overflow for {cap_u64} u64s"))?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid out-pointer; freed explicitly via `free_cuda` once
        // completion is established, or quarantined otherwise.
        let r = unsafe { sys::cuMemHostAlloc(&mut ptr, bytes, sys::CU_MEMHOSTALLOC_DEVICEMAP) };
        if r != sys::cudaError_enum::CUDA_SUCCESS {
            return Err(format!("cuMemHostAlloc(desc, {bytes}B) failed: {r:?}"));
        }
        let Some(host) = NonNull::new(ptr.cast::<MaybeUninit<u64>>()) else {
            return Err("cuMemHostAlloc returned null".to_owned());
        };
        let mut dev: sys::CUdeviceptr = 0;
        // SAFETY: `ptr` came from `cuMemHostAlloc(DEVICEMAP)`.
        let r = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev, ptr, 0) };
        if r != sys::cudaError_enum::CUDA_SUCCESS {
            // SAFETY: `ptr` was allocated by `cuMemHostAlloc` above and never exposed to GPU.
            unsafe {
                let _ = sys::cuMemFreeHost(ptr);
            }
            return Err(format!("cuMemHostGetDevicePointer failed: {r:?}"));
        }
        Ok(Self {
            host,
            device: dev,
            cap_u64,
        })
    }

    fn free_cuda(self) {
        // SAFETY: `self.host` was allocated by `cuMemHostAlloc` and caller has
        // proven no GPU kernel can still read from it.
        unsafe {
            let _ = sys::cuMemFreeHost(self.host.as_ptr().cast::<c_void>());
        }
    }

    /// Populate `[dst, src, size, ...]` directly into uninitialized mapped
    /// pinned memory via `MaybeUninit<u64>` without creating a `&mut [u64]`.
    fn write_descriptors(&mut self, items: &[MergedCopy], host_is_src: bool) {
        let need = items.len() * 3;
        debug_assert!(need <= self.cap_u64);
        // SAFETY: `self.host` is valid for `self.cap_u64` aligned `MaybeUninit<u64>`
        // slots; `MaybeUninit` has no initialization precondition.
        let slice = unsafe { std::slice::from_raw_parts_mut(self.host.as_ptr(), need) };
        for (i, m) in items.iter().enumerate() {
            let (dst, src) = if host_is_src {
                (m.device, m.host_device)
            } else {
                (m.host_device, m.device)
            };
            slice[3 * i].write(dst);
            slice[3 * i + 1].write(src);
            slice[3 * i + 2].write(m.size as u64);
        }
    }
}

/// Low-level CUDA operations abstracted so error draining, descriptor
/// completion guards, and overlap ordering can be fault-injected in CPU tests.
trait TransferOps {
    fn memcpy_htod_async(
        &self,
        dst: u64,
        src: *const u8,
        size: usize,
        stream: sys::CUstream,
    ) -> sys::CUresult;
    fn memcpy_dtoh_async(
        &self,
        dst: *mut u8,
        src: u64,
        size: usize,
        stream: sys::CUstream,
    ) -> sys::CUresult;
    fn event_record(&self, event: sys::CUevent, stream: sys::CUstream) -> sys::CUresult;
    fn event_query(&self, event: sys::CUevent) -> sys::CUresult;
    fn event_synchronize(&self, event: sys::CUevent) -> sys::CUresult;
    fn stream_wait_event(&self, stream: sys::CUstream, event: sys::CUevent) -> sys::CUresult;
    fn stream_synchronize(&self, stream: sys::CUstream) -> sys::CUresult;
    fn alloc_desc_buf(&self, min_u64: usize) -> Result<MappedDescBuf, String>;
    fn free_desc_buf(&self, buf: MappedDescBuf);
    fn launch_copy_kernel(&self, desc_dev: u64, count: i32) -> Result<(), String>;
}

struct RealTransferOps<'a> {
    stream: &'a Arc<CudaStream>,
    kernel: Option<&'a PpuKernel>,
}

impl TransferOps for RealTransferOps<'_> {
    fn memcpy_htod_async(
        &self,
        dst: u64,
        src: *const u8,
        size: usize,
        stream: sys::CUstream,
    ) -> sys::CUresult {
        // SAFETY: addresses and lengths are validated by the caller and kept
        // alive until the stream synchronizes or drains on error.
        unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src.cast::<c_void>(), size, stream) }
    }

    fn memcpy_dtoh_async(
        &self,
        dst: *mut u8,
        src: u64,
        size: usize,
        stream: sys::CUstream,
    ) -> sys::CUresult {
        // SAFETY: same invariants as `memcpy_htod_async`, reversed direction.
        unsafe { sys::cuMemcpyDtoHAsync_v2(dst.cast::<c_void>(), src, size, stream) }
    }

    fn event_record(&self, event: sys::CUevent, stream: sys::CUstream) -> sys::CUresult {
        // SAFETY: `event` and `stream` belong to the active context.
        unsafe { sys::cuEventRecord(event, stream) }
    }

    fn event_query(&self, event: sys::CUevent) -> sys::CUresult {
        // SAFETY: `event` belongs to the active context.
        unsafe { sys::cuEventQuery(event) }
    }

    fn event_synchronize(&self, event: sys::CUevent) -> sys::CUresult {
        // SAFETY: `event` belongs to the active context.
        unsafe { sys::cuEventSynchronize(event) }
    }

    fn stream_wait_event(&self, stream: sys::CUstream, event: sys::CUevent) -> sys::CUresult {
        // SAFETY: `stream` and `event` belong to the active context.
        unsafe { sys::cuStreamWaitEvent(stream, event, 0) }
    }

    fn stream_synchronize(&self, stream: sys::CUstream) -> sys::CUresult {
        // SAFETY: `stream` belongs to the active context.
        unsafe { sys::cuStreamSynchronize(stream) }
    }

    fn alloc_desc_buf(&self, min_u64: usize) -> Result<MappedDescBuf, String> {
        MappedDescBuf::alloc_cuda(min_u64)
    }

    fn free_desc_buf(&self, buf: MappedDescBuf) {
        buf.free_cuda();
    }

    fn launch_copy_kernel(&self, desc_dev: u64, count: i32) -> Result<(), String> {
        let kernel = self
            .kernel
            .ok_or_else(|| "PPU copy kernel not initialized".to_owned())?;
        let grid = u32::try_from(count)
            .unwrap_or(kernel.max_grid)
            .clamp(1, kernel.max_grid);
        let cfg = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (kernel.block_dim, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = self.stream.launch_builder(&kernel.func);
        builder.arg(&desc_dev).arg(&count);
        // SAFETY: `desc_dev` points to mapped pinned host memory holding `3 * count`
        // validated descriptors; `KernelDescState` guards reuse/free with `desc_done_event`.
        unsafe { builder.launch(cfg) }
            .map(|_| ())
            .map_err(|e| format!("PPU copy kernel launch failed: {e:?}"))
    }
}

/// Mutable state guarding descriptor buffer reuse and growth with an explicit
/// CUDA completion event so CPU writes never race an in-flight kernel even if
/// a worker skipped synchronization after a prior submission.
struct KernelDescState {
    buf: Option<MappedDescBuf>,
    done_event: sys::CUevent,
    in_flight: bool,
    poisoned: bool,
}

impl KernelDescState {
    fn new(done_event: sys::CUevent) -> Self {
        Self {
            buf: None,
            done_event,
            in_flight: false,
            poisoned: false,
        }
    }

    /// Ensure any prior kernel launch has finished reading `self.buf` before
    /// overwriting or reallocating it.
    fn wait_for_reuse<O: TransferOps>(&mut self, ops: &O) -> Result<(), String> {
        if self.poisoned {
            return Err("PPU descriptor buffer is poisoned after an unconfirmed sync".to_owned());
        }
        if !self.in_flight {
            return Ok(());
        }
        match ops.event_query(self.done_event) {
            sys::cudaError_enum::CUDA_SUCCESS => {
                self.in_flight = false;
                Ok(())
            }
            sys::cudaError_enum::CUDA_ERROR_NOT_READY => {
                match ops.event_synchronize(self.done_event) {
                    sys::cudaError_enum::CUDA_SUCCESS => {
                        self.in_flight = false;
                        Ok(())
                    }
                    err => {
                        self.poisoned = true;
                        Err(format!(
                            "cuEventSynchronize(desc_done) failed before descriptor reuse: {err:?}"
                        ))
                    }
                }
            }
            err => {
                self.poisoned = true;
                Err(format!(
                    "cuEventQuery(desc_done) failed before descriptor reuse: {err:?}"
                ))
            }
        }
    }

    /// Prepare the mapped descriptor buffer (`wait_for_reuse`, grow/alloc if
    /// needed, and populate descriptors) BEFORE submitting any auxiliary DMA
    /// copies so descriptor allocation or sync errors never leave auxiliary
    /// DMA streams in flight.
    fn prepare<O: TransferOps>(
        &mut self,
        items: &[MergedCopy],
        host_is_src: bool,
        ops: &O,
    ) -> Result<(u64, i32), String> {
        let n = items.len();
        let n_arg =
            i32::try_from(n).map_err(|_| format!("PPU copy kernel batch too large: {n}"))?;
        let need = n
            .checked_mul(3)
            .ok_or_else(|| format!("PPU copy descriptor count overflow: {n}"))?;

        self.wait_for_reuse(ops)?;

        if self.buf.as_ref().is_none_or(|b| b.cap_u64 < need) {
            if let Some(old) = self.buf.take() {
                ops.free_desc_buf(old);
            }
            self.buf = Some(ops.alloc_desc_buf(need)?);
        }
        let buf = self
            .buf
            .as_mut()
            .ok_or_else(|| "PPU descriptor buffer unexpectedly empty".to_owned())?;
        buf.write_descriptors(items, host_is_src);
        Ok((buf.device, n_arg))
    }

    fn launch_prepared<O: TransferOps>(
        &mut self,
        desc_dev: u64,
        n_arg: i32,
        main_stream: sys::CUstream,
        ops: &O,
    ) -> Result<(), String> {
        ops.launch_copy_kernel(desc_dev, n_arg)?;

        // Mark descriptors in flight and record a completion event on `main_stream`.
        // If `event_record` fails right after a successful launch, drain `main_stream`
        // synchronously so the buffer cannot be overwritten while the kernel runs.
        let r = ops.event_record(self.done_event, main_stream);
        if r == sys::cudaError_enum::CUDA_SUCCESS {
            self.in_flight = true;
            return Ok(());
        }
        let sync_rc = ops.stream_synchronize(main_stream);
        if sync_rc == sys::cudaError_enum::CUDA_SUCCESS {
            self.in_flight = false;
            Err(format!("cuEventRecord(desc_done) failed: {r:?}"))
        } else {
            self.in_flight = true;
            self.poisoned = true;
            Err(format!(
                "cuEventRecord(desc_done) failed ({r:?}) and stream sync failed ({sync_rc:?})"
            ))
        }
    }
}

struct PpuKernel {
    func: CudaFunction,
    block_dim: u32,
    max_grid: u32,
}

impl PpuKernel {
    fn load_module_cached(ctx: &Arc<CudaContext>) -> Result<Arc<CudaModule>, String> {
        type ModuleCache = Mutex<HashMap<usize, Arc<Mutex<Weak<CudaModule>>>>>;
        static MODULE_CACHE: OnceLock<ModuleCache> = OnceLock::new();
        let cache = MODULE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let ctx_key = ctx.cu_ctx() as usize;
        get_or_try_init_weak_cached(cache, ctx_key, || {
            let ptx = compile_ptx_for_device(ctx, PPU_COPY_KERNEL_SRC)?;
            ctx.load_module(ptx)
                .map_err(|e| format!("PPU load_module failed: {e:?}"))
        })
    }

    fn new(ctx: &Arc<CudaContext>) -> Result<Self, String> {
        let module = Self::load_module_cached(ctx)?;
        let func = module
            .load_function("pega_batch_copy_ppu")
            .map_err(|e| format!("PPU load_function failed: {e:?}"))?;
        let sm_count_raw = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .map_err(|e| format!("query multiprocessor count failed: {e:?}"))?;
        let sm_count = u32::try_from(sm_count_raw)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("invalid multiprocessor count: {sm_count_raw}"))?;
        let max_threads = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
            .ok()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0)
            .unwrap_or(PREFERRED_BLOCK_DIM);
        let block_dim = PREFERRED_BLOCK_DIM.min(max_threads);
        Ok(Self {
            func,
            block_dim,
            max_grid: sm_count.saturating_mul(4).clamp(32, 65535),
        })
    }
}

fn destroy_cuda_resources(
    streams: &[sys::CUstream],
    events: &[sys::CUevent],
    extra_events: &[sys::CUevent],
) {
    // SAFETY: caller owns these handles and has bound the owning context.
    unsafe {
        for &ev in extra_events {
            let _ = sys::cuEventDestroy_v2(ev);
        }
        for &ev in events {
            let _ = sys::cuEventDestroy_v2(ev);
        }
        for &st in streams {
            let _ = sys::cuStreamDestroy_v2(st);
        }
    }
}

struct TransferCore {
    dma_streams: Vec<sys::CUstream>,
    dma_events: Vec<sys::CUevent>,
    start_event: sys::CUevent,
    desc_state: Option<RefCell<KernelDescState>>,
    kernel_threshold: usize,
    poisoned: Cell<bool>,
    /// True only when the most recent `execute()` submitted GPU work for THAT
    /// call and could not confirm completion. Reset at the start of every call
    /// so subsequent fail-fast rejections never quarantine fresh buffers.
    last_error_unconfirmed: Cell<bool>,
}

impl TransferCore {
    fn is_poisoned(&self) -> bool {
        self.poisoned.get()
    }

    fn last_error_unconfirmed(&self) -> bool {
        self.last_error_unconfirmed.get()
    }

    fn submit_dma<O: TransferOps>(
        ops: &O,
        m: MergedCopy,
        host_is_src: bool,
        cu_stream: sys::CUstream,
    ) -> Result<(), String> {
        let r = if host_is_src {
            ops.memcpy_htod_async(m.device, m.host.cast_const(), m.size, cu_stream)
        } else {
            ops.memcpy_dtoh_async(m.host, m.device, m.size, cu_stream)
        };
        if r != sys::cudaError_enum::CUDA_SUCCESS {
            return Err(format!(
                "cuMemcpy{}Async failed: {r:?}",
                if host_is_src { "HtoD" } else { "DtoH" }
            ));
        }
        Ok(())
    }

    /// Synchronize every stream that has already received work during a failed
    /// submission so callers never release or reuse buffers while DMA/kernel
    /// transfers are still in flight. Poisons the backend if any drain fails,
    /// and marks `last_error_unconfirmed` only when THIS call had submitted
    /// work whose completion could not be confirmed.
    fn drain_submitted_on_error<O: TransferOps>(
        &self,
        ops: &O,
        submitted_dma: usize,
        main_stream: Option<sys::CUstream>,
        err: String,
    ) -> String {
        let mut drain_failed = false;
        for &st in &self.dma_streams[..submitted_dma] {
            let r = ops.stream_synchronize(st);
            if r != sys::cudaError_enum::CUDA_SUCCESS {
                drain_failed = true;
                warn!("PPU error drain: cuStreamSynchronize(dma) failed: {r:?}");
            }
        }
        if let Some(st) = main_stream {
            let r = ops.stream_synchronize(st);
            if r != sys::cudaError_enum::CUDA_SUCCESS {
                drain_failed = true;
                warn!("PPU error drain: cuStreamSynchronize(main) failed: {r:?}");
            }
        }
        let desc_poisoned = self
            .desc_state
            .as_ref()
            .is_some_and(|s| s.borrow().poisoned);
        let had_submitted_work = submitted_dma > 0 || main_stream.is_some();
        if drain_failed || desc_poisoned {
            self.poisoned.set(true);
            // Only quarantine THIS batch's buffers if this call actually
            // submitted GPU work (including a kernel launch whose desc_done
            // event_record + fallback stream_synchronize failed).
            if drain_failed || had_submitted_work {
                self.last_error_unconfirmed.set(true);
            }
            format!("{err} (failed to confirm in-flight GPU completion; backend poisoned)")
        } else {
            // If draining main_stream succeeded, any in-flight kernel descriptors finished too.
            if main_stream.is_some()
                && let Some(ref state) = self.desc_state
            {
                let mut guard = state.borrow_mut();
                if !guard.poisoned {
                    guard.in_flight = false;
                }
            }
            err
        }
    }

    fn execute<O: TransferOps>(
        &self,
        copies: &[CopyDesc],
        host_is_src: bool,
        main_stream: sys::CUstream,
        ops: &O,
    ) -> Result<(), String> {
        self.last_error_unconfirmed.set(false);
        if self.poisoned.get() {
            return Err(
                "PPU transfer backend is poisoned after an unconfirmed GPU failure".to_owned(),
            );
        }
        if copies.is_empty() {
            return Ok(());
        }

        // Preserve exact sequential submission order when destinations overlap.
        if has_overlapping_destinations(copies, host_is_src) {
            let mut submitted_main = false;
            for c in copies {
                if c.size == 0 {
                    continue;
                }
                let m = MergedCopy {
                    device: c.device,
                    host: c.host,
                    host_device: c.host_device,
                    size: c.size,
                };
                if let Err(err) = Self::submit_dma(ops, m, host_is_src, main_stream) {
                    return Err(self.drain_submitted_on_error(
                        ops,
                        0,
                        submitted_main.then_some(main_stream),
                        err,
                    ));
                }
                submitted_main = true;
            }
            return Ok(());
        }

        let merged = sort_and_merge(copies);
        let (large, small) =
            partition_copies(merged, self.kernel_threshold, self.desc_state.is_some());

        // Fast path: 1 DMA range and no kernel work -> zero event overhead.
        if small.is_empty() && large.len() == 1 {
            return Self::submit_dma(ops, large[0], host_is_src, main_stream);
        }

        // Prepare mapped descriptors BEFORE submitting any auxiliary DMA copies
        // so allocation/sync failures never leave partial GPU work in flight.
        let prepared_kernel = if !small.is_empty()
            && let Some(ref state) = self.desc_state
        {
            let mut guard = state.borrow_mut();
            let prep_res = guard.prepare(&small, host_is_src, ops);
            drop(guard);
            match prep_res {
                Ok(prepared) => Some(prepared),
                Err(err) => {
                    return Err(self.drain_submitted_on_error(ops, 0, None, err));
                }
            }
        } else {
            None
        };

        let mut submitted_dma = 0usize;
        let mut submitted_main = false;

        // Fan out DMA copies across the device's hardware copy engines,
        // running concurrently with the small-copy kernel on `main_stream`.
        let active_dma = if large.is_empty() {
            0
        } else if prepared_kernel.is_none() && self.dma_streams.len() <= 1 {
            for m in &large {
                if let Err(err) = Self::submit_dma(ops, *m, host_is_src, main_stream) {
                    return Err(self.drain_submitted_on_error(
                        ops,
                        0,
                        submitted_main.then_some(main_stream),
                        err,
                    ));
                }
                submitted_main = true;
            }
            0
        } else {
            let k = large.len().min(self.dma_streams.len());
            let r = ops.event_record(self.start_event, main_stream);
            if r != sys::cudaError_enum::CUDA_SUCCESS {
                return Err(format!("cuEventRecord(start) failed: {r:?}"));
            }
            for &st in &self.dma_streams[..k] {
                let r = ops.stream_wait_event(st, self.start_event);
                if r != sys::cudaError_enum::CUDA_SUCCESS {
                    return Err(format!("cuStreamWaitEvent(start) failed: {r:?}"));
                }
            }
            for (idx, m) in large.iter().enumerate() {
                let lane = idx % k;
                if let Err(err) = Self::submit_dma(ops, *m, host_is_src, self.dma_streams[lane]) {
                    return Err(self.drain_submitted_on_error(ops, submitted_dma, None, err));
                }
                submitted_dma = submitted_dma.max(lane + 1);
            }
            k
        };

        if let Some((desc_dev, n_arg)) = prepared_kernel
            && let Some(ref state) = self.desc_state
        {
            let mut guard = state.borrow_mut();
            let launch_res = guard.launch_prepared(desc_dev, n_arg, main_stream, ops);
            let kernel_unconfirmed = guard.poisoned;
            drop(guard);
            if let Err(err) = launch_res {
                if kernel_unconfirmed {
                    self.last_error_unconfirmed.set(true);
                }
                return Err(self.drain_submitted_on_error(
                    ops,
                    submitted_dma,
                    submitted_main.then_some(main_stream),
                    err,
                ));
            }
            submitted_main = true;
        }

        // Join every auxiliary DMA stream back onto `main_stream` so a single
        // worker synchronization waits for all DMA engines and the kernel.
        for i in 0..active_dma {
            let r = ops.event_record(self.dma_events[i], self.dma_streams[i]);
            if r != sys::cudaError_enum::CUDA_SUCCESS {
                return Err(self.drain_submitted_on_error(
                    ops,
                    submitted_dma,
                    submitted_main.then_some(main_stream),
                    format!("cuEventRecord(join) failed: {r:?}"),
                ));
            }
            let r = ops.stream_wait_event(main_stream, self.dma_events[i]);
            if r != sys::cudaError_enum::CUDA_SUCCESS {
                return Err(self.drain_submitted_on_error(
                    ops,
                    submitted_dma,
                    submitted_main.then_some(main_stream),
                    format!("cuStreamWaitEvent(join) failed: {r:?}"),
                ));
            }
        }
        Ok(())
    }
}

/// PPU transfer backend combining sorted coalescing, multi-stream DMA (sized
/// from `CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT`), and zero-copy kernel
/// dispatch for small fragmented ranges.
pub(crate) struct PpuTransferBackend {
    ctx: Arc<CudaContext>,
    core: TransferCore,
    kernel: Option<PpuKernel>,
    name: &'static str,
}

// SAFETY: Owned exclusively by one GPU worker thread, matching `KernelBackend`.
unsafe impl Send for PpuTransferBackend {}

impl PpuTransferBackend {
    pub(crate) fn new(ctx: &Arc<CudaContext>, mode: TransferMode) -> Result<Self, String> {
        let cfg = transfer_config();
        ctx.bind_to_thread()
            .map_err(|e| format!("bind ctx failed: {e:?}"))?;

        let dma_stream_count = probe_dma_streams(ctx, cfg.dma_streams_override);

        let want_kernel = should_init_kernel(mode, cfg);
        let kernel = if want_kernel {
            if mode == TransferMode::Direct {
                // Optional hybrid kernel in Direct mode: catch both Err and
                // unexpected dynamic-loader panics and fall back to DMA.
                match catch_unwind(AssertUnwindSafe(|| PpuKernel::new(ctx))) {
                    Ok(Ok(k)) => Some(k),
                    Ok(Err(e)) => {
                        warn!(
                            "PPU hybrid kernel init failed, falling back to multi-stream DMA: {e}"
                        );
                        None
                    }
                    Err(_) => {
                        warn!("PPU hybrid kernel init panicked, falling back to multi-stream DMA");
                        None
                    }
                }
            } else {
                Some(PpuKernel::new(ctx)?)
            }
        } else {
            None
        };

        let mut dma_streams = Vec::with_capacity(dma_stream_count);
        let mut dma_events = Vec::with_capacity(dma_stream_count);
        for _ in 0..dma_stream_count {
            let mut st: sys::CUstream = std::ptr::null_mut();
            // SAFETY: valid out-pointer; owning context is bound above.
            let r = unsafe {
                sys::cuStreamCreate(&mut st, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32)
            };
            if r != sys::cudaError_enum::CUDA_SUCCESS {
                destroy_cuda_resources(&dma_streams, &dma_events, &[]);
                return Err(format!("cuStreamCreate failed: {r:?}"));
            }
            let mut ev: sys::CUevent = std::ptr::null_mut();
            // SAFETY: valid out-pointer; owning context is bound above.
            let r = unsafe {
                sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32)
            };
            if r != sys::cudaError_enum::CUDA_SUCCESS {
                dma_streams.push(st);
                destroy_cuda_resources(&dma_streams, &dma_events, &[]);
                return Err(format!("cuEventCreate failed: {r:?}"));
            }
            dma_streams.push(st);
            dma_events.push(ev);
        }

        let mut start_event: sys::CUevent = std::ptr::null_mut();
        // SAFETY: valid out-pointer; owning context is bound above.
        let r = unsafe {
            sys::cuEventCreate(
                &mut start_event,
                sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32,
            )
        };
        if r != sys::cudaError_enum::CUDA_SUCCESS {
            destroy_cuda_resources(&dma_streams, &dma_events, &[]);
            return Err(format!("cuEventCreate(start) failed: {r:?}"));
        }

        let desc_state = if kernel.is_some() {
            let mut desc_done_event: sys::CUevent = std::ptr::null_mut();
            // SAFETY: valid out-pointer; owning context is bound above.
            let r = unsafe {
                sys::cuEventCreate(
                    &mut desc_done_event,
                    sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32,
                )
            };
            if r != sys::cudaError_enum::CUDA_SUCCESS {
                destroy_cuda_resources(&dma_streams, &dma_events, &[start_event]);
                return Err(format!("cuEventCreate(desc_done) failed: {r:?}"));
            }
            Some(RefCell::new(KernelDescState::new(desc_done_event)))
        } else {
            None
        };

        let name = match (mode, kernel.is_some()) {
            (TransferMode::Kernel, true) => "ppu-kernel-hybrid",
            (TransferMode::Direct, true) => "ppu-direct-hybrid",
            _ => "ppu-direct-multistream",
        };
        info!(
            "Initialized PPU transfer backend: device={} name={name} dma_streams={dma_stream_count} \
             kernel_threshold_bytes={} hybrid_in_direct={}",
            ctx.ordinal(),
            cfg.kernel_threshold_bytes,
            cfg.hybrid_in_direct
        );
        Ok(Self {
            ctx: Arc::clone(ctx),
            core: TransferCore {
                dma_streams,
                dma_events,
                start_event,
                desc_state,
                kernel_threshold: cfg.kernel_threshold_bytes,
                poisoned: Cell::new(false),
                last_error_unconfirmed: Cell::new(false),
            },
            kernel,
            name,
        })
    }
}

impl Drop for PpuTransferBackend {
    fn drop(&mut self) {
        let ctx_bound = self.ctx.bind_to_thread().is_ok();
        let mut extra_events = vec![self.core.start_event];

        if let Some(ref state_cell) = self.core.desc_state {
            let mut state = state_cell.borrow_mut();
            let mut safe_to_free = ctx_bound && !state.poisoned;
            if safe_to_free && state.in_flight {
                // SAFETY: context is bound and `done_event` was created by this backend.
                let r = unsafe { sys::cuEventSynchronize(state.done_event) };
                if r != sys::cudaError_enum::CUDA_SUCCESS {
                    warn!(
                        "PPU Drop: cuEventSynchronize(desc_done) failed ({r:?}); quarantining descriptor buffer"
                    );
                    safe_to_free = false;
                }
            }
            if let Some(buf) = state.buf.take() {
                if safe_to_free {
                    buf.free_cuda();
                } else {
                    quarantine_buffer(Box::new(buf));
                }
            }
            if safe_to_free {
                extra_events.push(state.done_event);
            }
        }

        if ctx_bound && !self.core.poisoned.get() {
            destroy_cuda_resources(&self.core.dma_streams, &self.core.dma_events, &extra_events);
        }
    }
}

impl TransferBackend for PpuTransferBackend {
    fn h2d(&self, copies: &[CopyDesc], stream: &Arc<CudaStream>) -> Result<(), String> {
        let ops = RealTransferOps {
            stream,
            kernel: self.kernel.as_ref(),
        };
        self.core.execute(copies, true, stream.cu_stream(), &ops)
    }

    fn d2h(&self, copies: &[CopyDesc], stream: &Arc<CudaStream>) -> Result<(), String> {
        let ops = RealTransferOps {
            stream,
            kernel: self.kernel.as_ref(),
        };
        self.core.execute(copies, false, stream.cu_stream(), &ops)
    }

    fn name(&self) -> &'static str {
        self.name
    }

    fn is_poisoned(&self) -> bool {
        self.core.is_poisoned()
    }

    fn last_error_unconfirmed(&self) -> bool {
        self.core.last_error_unconfirmed()
    }
}

/// Entry point called by `gpu_worker::build_backend` when `feature = "ppu"` is enabled.
pub(crate) fn build_backend(
    mode: TransferMode,
    ctx: &Arc<CudaContext>,
) -> Result<Box<dyn TransferBackend>, EngineError> {
    let backend = PpuTransferBackend::new(ctx, mode)
        .map_err(|e| EngineError::CudaInit(format!("PPU transfer backend init failed: {e}")))?;
    Ok(Box::new(backend))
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
        assert!(
            resolve_arch_symbols_with(|sym| (sym == c"nvrtcGetNumSupportedArchs").then_some(dummy))
                .is_none()
        );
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

    #[test]
    fn zero_kernel_threshold_skips_kernel_init_for_both_modes() {
        let zero_cfg = PpuTransferConfig {
            dma_streams_override: None,
            kernel_threshold_bytes: 0,
            hybrid_in_direct: true,
        };
        assert!(!should_init_kernel(TransferMode::Direct, &zero_cfg));
        assert!(!should_init_kernel(TransferMode::Kernel, &zero_cfg));

        let nonzero_cfg = PpuTransferConfig {
            dma_streams_override: None,
            kernel_threshold_bytes: DEFAULT_KERNEL_THRESHOLD_BYTES,
            hybrid_in_direct: false,
        };
        assert!(!should_init_kernel(TransferMode::Direct, &nonzero_cfg));
        assert!(should_init_kernel(TransferMode::Kernel, &nonzero_cfg));
    }

    fn desc(
        dev: u64,
        host: *mut u8,
        host_dev: u64,
        size: usize,
        dev_alloc: usize,
        host_alloc: usize,
    ) -> CopyDesc {
        CopyDesc {
            device: dev,
            host,
            host_device: host_dev,
            size,
            device_allocation: dev_alloc,
            host_allocation: host_alloc,
        }
    }

    #[test]
    fn overlapping_destination_detector_catches_h2d_and_d2h_conflicts() {
        let mut buf = [0u8; 32];
        let base = buf.as_mut_ptr();

        // Adjacent H2D destinations do not overlap.
        let disjoint = [
            desc(100, base, 200, 8, 0, 0),
            desc(108, unsafe { base.add(8) }, 208, 8, 0, 1),
        ];
        assert!(!has_overlapping_destinations(&disjoint, true));
        assert!(!has_overlapping_destinations(&disjoint, false));

        // Same H2D device offset from two different host sources overlaps.
        let h2d_overlap = [
            desc(100, base, 200, 16, 0, 0),
            desc(100, unsafe { base.add(16) }, 216, 16, 0, 1),
        ];
        assert!(has_overlapping_destinations(&h2d_overlap, true));
        assert!(!has_overlapping_destinations(&h2d_overlap, false));

        // Partial H2D overlap in reverse order.
        let h2d_partial = [
            desc(108, unsafe { base.add(8) }, 208, 16, 0, 1),
            desc(100, base, 200, 12, 0, 0),
        ];
        assert!(has_overlapping_destinations(&h2d_partial, true));

        // D2H overlap on host destination.
        let d2h_overlap = [
            desc(100, base, 200, 16, 0, 0),
            desc(200, unsafe { base.add(8) }, 208, 16, 1, 0),
        ];
        assert!(!has_overlapping_destinations(&d2h_overlap, true));
        assert!(has_overlapping_destinations(&d2h_overlap, false));
    }

    #[test]
    fn sort_and_merge_coalesces_shuffled_ranges_and_respects_boundaries() {
        let mut buf = [0u8; 32];
        let base = buf.as_mut_ptr();

        let shuffled = vec![
            desc(116, unsafe { base.add(16) }, 216, 8, 0, 0),
            desc(100, base, 200, 8, 0, 0),
            desc(124, unsafe { base.add(24) }, 224, 8, 0, 0),
            desc(108, unsafe { base.add(8) }, 208, 8, 0, 0),
        ];
        let merged = sort_and_merge(&shuffled);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].device, 100);
        assert_eq!(merged[0].host, base);
        assert_eq!(merged[0].host_device, 200);
        assert_eq!(merged[0].size, 32);

        let cases = [
            (
                "different device allocation",
                desc(108, unsafe { base.add(8) }, 208, 8, 1, 0),
            ),
            (
                "different host allocation",
                desc(108, unsafe { base.add(8) }, 208, 8, 0, 1),
            ),
            (
                "non-contiguous host pointer",
                desc(108, unsafe { base.add(16) }, 208, 8, 0, 0),
            ),
            (
                "non-contiguous host device pointer",
                desc(108, unsafe { base.add(8) }, 216, 8, 0, 0),
            ),
        ];
        for (label, second) in cases {
            let pair = [desc(100, base, 200, 8, 0, 0), second];
            assert_eq!(sort_and_merge(&pair).len(), 2, "{label}");
        }
    }

    #[test]
    fn partition_copies_routes_by_threshold_and_promotes_single_small() {
        let mut buf = [0u8; 4];
        let ptr = buf.as_mut_ptr();
        let make = |sizes: &[usize]| -> Vec<MergedCopy> {
            sizes
                .iter()
                .enumerate()
                .map(|(i, &size)| MergedCopy {
                    device: (i * 1024) as u64,
                    host: ptr,
                    host_device: (i * 1024) as u64,
                    size,
                })
                .collect()
        };

        let (large, small) = partition_copies(make(&[4096, 8192]), 96 * 1024, false);
        assert_eq!((large.len(), small.len()), (2, 0));
        let (large, small) = partition_copies(make(&[4096, 8192]), 0, true);
        assert_eq!((large.len(), small.len()), (2, 0));

        let (large, small) = partition_copies(make(&[4096, 128 * 1024]), 96 * 1024, true);
        assert_eq!((large.len(), small.len()), (2, 0));

        let (large, small) = partition_copies(make(&[4096, 42496, 128 * 1024]), 96 * 1024, true);
        assert_eq!((large.len(), small.len()), (1, 2));
        assert_eq!(large[0].size, 128 * 1024);
    }

    // ---- Fault-injection mock tests for TransferCore & KernelDescState ----

    fn fake_stream(id: usize) -> sys::CUstream {
        id as sys::CUstream
    }

    fn fake_event(id: usize) -> sys::CUevent {
        id as sys::CUevent
    }

    #[derive(Default)]
    struct MockOps {
        fail_memcpy_on_call: Option<usize>,
        fail_desc_alloc: Cell<bool>,
        fail_kernel_launch: Cell<bool>,
        fail_join_record: Cell<bool>,
        fail_stream_sync: Cell<bool>,
        event_query_result: Cell<Option<sys::CUresult>>,
        fail_event_sync: Cell<bool>,

        memcpy_calls: RefCell<Vec<(u64, usize, usize)>>,
        kernel_launches: RefCell<Vec<(u64, i32)>>,
        synced_streams: RefCell<Vec<usize>>,
        event_syncs: RefCell<Vec<usize>>,
        freed_desc_bufs: Cell<usize>,
        /// Tracks allocated mock buffers so we can free them cleanly at test end.
        allocs: RefCell<Vec<(*mut MaybeUninit<u64>, usize)>>,
    }

    impl Drop for MockOps {
        fn drop(&mut self) {
            for &(ptr, cap) in self.allocs.borrow().iter() {
                // SAFETY: each entry was allocated via `Box::into_raw(vec.into_boxed_slice())`.
                unsafe {
                    let slice = std::ptr::slice_from_raw_parts_mut(ptr, cap);
                    drop(Box::from_raw(slice));
                }
            }
        }
    }

    impl TransferOps for MockOps {
        fn memcpy_htod_async(
            &self,
            dst: u64,
            _src: *const u8,
            size: usize,
            stream: sys::CUstream,
        ) -> sys::CUresult {
            let call_idx = self.memcpy_calls.borrow().len();
            self.memcpy_calls
                .borrow_mut()
                .push((dst, size, stream as usize));
            if self.fail_memcpy_on_call == Some(call_idx) {
                sys::cudaError_enum::CUDA_ERROR_LAUNCH_FAILED
            } else {
                sys::cudaError_enum::CUDA_SUCCESS
            }
        }

        fn memcpy_dtoh_async(
            &self,
            dst: *mut u8,
            _src: u64,
            size: usize,
            stream: sys::CUstream,
        ) -> sys::CUresult {
            let call_idx = self.memcpy_calls.borrow().len();
            self.memcpy_calls
                .borrow_mut()
                .push((dst as usize as u64, size, stream as usize));
            if self.fail_memcpy_on_call == Some(call_idx) {
                sys::cudaError_enum::CUDA_ERROR_LAUNCH_FAILED
            } else {
                sys::cudaError_enum::CUDA_SUCCESS
            }
        }

        fn event_record(&self, event: sys::CUevent, _stream: sys::CUstream) -> sys::CUresult {
            if self.fail_join_record.get() && (event as usize) >= 200 && (event as usize) < 300 {
                sys::cudaError_enum::CUDA_ERROR_UNKNOWN
            } else {
                sys::cudaError_enum::CUDA_SUCCESS
            }
        }

        fn event_query(&self, _event: sys::CUevent) -> sys::CUresult {
            self.event_query_result
                .get()
                .unwrap_or(sys::cudaError_enum::CUDA_SUCCESS)
        }

        fn event_synchronize(&self, event: sys::CUevent) -> sys::CUresult {
            self.event_syncs.borrow_mut().push(event as usize);
            if self.fail_event_sync.get() {
                sys::cudaError_enum::CUDA_ERROR_LAUNCH_FAILED
            } else {
                sys::cudaError_enum::CUDA_SUCCESS
            }
        }

        fn stream_wait_event(&self, _stream: sys::CUstream, _event: sys::CUevent) -> sys::CUresult {
            sys::cudaError_enum::CUDA_SUCCESS
        }

        fn stream_synchronize(&self, stream: sys::CUstream) -> sys::CUresult {
            self.synced_streams.borrow_mut().push(stream as usize);
            if self.fail_stream_sync.get() {
                sys::cudaError_enum::CUDA_ERROR_LAUNCH_FAILED
            } else {
                sys::cudaError_enum::CUDA_SUCCESS
            }
        }

        fn alloc_desc_buf(&self, min_u64: usize) -> Result<MappedDescBuf, String> {
            if self.fail_desc_alloc.get() {
                return Err("injected desc alloc failure".to_owned());
            }
            let cap_u64 = min_u64.next_power_of_two().max(16);
            let boxed: Box<[MaybeUninit<u64>]> =
                vec![MaybeUninit::uninit(); cap_u64].into_boxed_slice();
            let raw = Box::into_raw(boxed) as *mut MaybeUninit<u64>;
            self.allocs.borrow_mut().push((raw, cap_u64));
            Ok(MappedDescBuf {
                host: NonNull::new(raw).expect("non-null boxed slice"),
                device: raw as usize as u64,
                cap_u64,
            })
        }

        fn free_desc_buf(&self, _buf: MappedDescBuf) {
            self.freed_desc_bufs.set(self.freed_desc_bufs.get() + 1);
        }

        fn launch_copy_kernel(&self, desc_dev: u64, count: i32) -> Result<(), String> {
            self.kernel_launches.borrow_mut().push((desc_dev, count));
            if self.fail_kernel_launch.get() {
                Err("injected kernel launch failure".to_owned())
            } else {
                Ok(())
            }
        }
    }

    fn fake_host_ptr(addr: usize) -> *mut u8 {
        std::ptr::without_provenance_mut(addr)
    }

    fn make_core(with_kernel: bool) -> TransferCore {
        TransferCore {
            dma_streams: vec![fake_stream(10), fake_stream(11), fake_stream(12)],
            dma_events: vec![fake_event(200), fake_event(201), fake_event(202)],
            start_event: fake_event(100),
            desc_state: with_kernel.then(|| RefCell::new(KernelDescState::new(fake_event(300)))),
            kernel_threshold: DEFAULT_KERNEL_THRESHOLD_BYTES,
            poisoned: Cell::new(false),
            last_error_unconfirmed: Cell::new(false),
        }
    }

    #[test]
    fn kernel_launch_failure_drains_all_submitted_dma_streams() {
        let core = make_core(true);
        let ops = MockOps::default();
        ops.fail_kernel_launch.set(true);

        // 2 large ranges (submitted on dma_streams 10 & 11) + 2 small ranges (sent to kernel).
        let copies = [
            desc(
                0x10_0000,
                fake_host_ptr(0x100_0000),
                0x1_0000,
                128 * 1024,
                0,
                0,
            ),
            desc(
                0x20_0000,
                fake_host_ptr(0x200_0000),
                0x2_0000,
                128 * 1024,
                0,
                1,
            ),
            desc(0x30_0000, fake_host_ptr(0x300_0000), 0x3_0000, 4096, 0, 2),
            desc(0x40_0000, fake_host_ptr(0x400_0000), 0x4_0000, 4096, 0, 3),
        ];

        // Descriptor allocation failure must abort BEFORE submitting any DMA work.
        let core_alloc_fail = make_core(true);
        let ops_alloc_fail = MockOps::default();
        ops_alloc_fail.fail_desc_alloc.set(true);
        let err = core_alloc_fail
            .execute(&copies, true, fake_stream(1), &ops_alloc_fail)
            .unwrap_err();
        assert!(err.contains("injected desc alloc failure"), "{err}");
        assert!(ops_alloc_fail.memcpy_calls.borrow().is_empty());
        assert!(ops_alloc_fail.synced_streams.borrow().is_empty());
        assert!(!core_alloc_fail.is_poisoned());
        assert!(!core_alloc_fail.last_error_unconfirmed());

        let err = core
            .execute(&copies, true, fake_stream(1), &ops)
            .unwrap_err();
        assert!(err.contains("injected kernel launch failure"), "{err}");
        // Both DMA streams that received work must be synchronized before returning Err.
        assert_eq!(*ops.synced_streams.borrow(), vec![10, 11]);
        assert!(!core.is_poisoned());
        assert!(!core.last_error_unconfirmed());
    }

    #[test]
    fn partial_dma_and_join_failures_drain_only_submitted_streams() {
        let copies = [
            desc(
                0x10_0000,
                fake_host_ptr(0x100_0000),
                0x1_0000,
                128 * 1024,
                0,
                0,
            ),
            desc(
                0x20_0000,
                fake_host_ptr(0x200_0000),
                0x2_0000,
                128 * 1024,
                0,
                1,
            ),
            desc(
                0x30_0000,
                fake_host_ptr(0x300_0000),
                0x3_0000,
                128 * 1024,
                0,
                2,
            ),
        ];

        // Fail on the 3rd memcpy (index 2): streams 10 and 11 had work submitted.
        let core = make_core(false);
        let mut ops = MockOps::default();
        ops.fail_memcpy_on_call = Some(2);
        assert!(core.execute(&copies, true, fake_stream(1), &ops).is_err());
        assert_eq!(*ops.synced_streams.borrow(), vec![10, 11]);
        assert!(!core.is_poisoned());
        assert!(!core.last_error_unconfirmed());

        // Fail during join after DMA + kernel submitted: both DMA streams + main_stream drained.
        let core_hybrid = make_core(true);
        let ops_join = MockOps::default();
        ops_join.fail_join_record.set(true);
        let hybrid_copies = [
            desc(
                0x10_0000,
                fake_host_ptr(0x100_0000),
                0x1_0000,
                128 * 1024,
                0,
                0,
            ),
            desc(
                0x20_0000,
                fake_host_ptr(0x200_0000),
                0x2_0000,
                128 * 1024,
                0,
                1,
            ),
            desc(0x30_0000, fake_host_ptr(0x300_0000), 0x3_0000, 4096, 0, 2),
            desc(0x40_0000, fake_host_ptr(0x400_0000), 0x4_0000, 4096, 0, 3),
        ];
        assert!(
            core_hybrid
                .execute(&hybrid_copies, true, fake_stream(1), &ops_join)
                .is_err()
        );
        assert_eq!(*ops_join.synced_streams.borrow(), vec![10, 11, 1]);
        assert!(!core_hybrid.is_poisoned());
        assert!(!core_hybrid.last_error_unconfirmed());
    }

    #[test]
    fn failed_drain_poisons_backend_and_only_marks_submitted_batch_unconfirmed() {
        let core = make_core(true);
        let ops = MockOps::default();
        ops.fail_kernel_launch.set(true);
        ops.fail_stream_sync.set(true);

        let copies = [
            desc(
                0x10_0000,
                fake_host_ptr(0x100_0000),
                0x1_0000,
                128 * 1024,
                0,
                0,
            ),
            desc(0x20_0000, fake_host_ptr(0x200_0000), 0x2_0000, 4096, 0, 1),
            desc(0x30_0000, fake_host_ptr(0x300_0000), 0x3_0000, 4096, 0, 2),
        ];

        // First call submits DMA and fails to drain -> poisoned AND last_error_unconfirmed.
        let err = core
            .execute(&copies, true, fake_stream(1), &ops)
            .unwrap_err();
        assert!(err.contains("poisoned"), "{err}");
        assert!(core.is_poisoned());
        assert!(core.last_error_unconfirmed());

        // Subsequent calls fail immediately without touching CUDA, so their
        // buffers were never submitted and must NOT be marked unconfirmed.
        ops.memcpy_calls.borrow_mut().clear();
        for _ in 0..3 {
            let err2 = core
                .execute(&copies, true, fake_stream(1), &ops)
                .unwrap_err();
            assert!(err2.contains("poisoned"), "{err2}");
            assert!(ops.memcpy_calls.borrow().is_empty());
            assert!(core.is_poisoned());
            assert!(!core.last_error_unconfirmed());
        }
    }

    #[test]
    fn descriptor_reuse_and_growth_wait_when_prior_sync_was_skipped() {
        let core = make_core(true);
        let ops = MockOps::default();

        // Launch 1 succeeds; worker hypothetically fails record_event and skips sync.
        let small2 = [
            desc(0x10_0000, fake_host_ptr(0x100_0000), 0x1_0000, 4096, 0, 0),
            desc(0x20_0000, fake_host_ptr(0x200_0000), 0x2_0000, 4096, 0, 1),
        ];
        core.execute(&small2, true, fake_stream(1), &ops).unwrap();

        // Launch 2 arrives while prior kernel is still NOT_READY and triggers buffer growth (>16 u64s).
        ops.event_query_result
            .set(Some(sys::cudaError_enum::CUDA_ERROR_NOT_READY));
        let small8: Vec<CopyDesc> = (0..8)
            .map(|i| {
                desc(
                    0x10_0000 + (i as u64) * 8192,
                    fake_host_ptr(0x100_0000 + i * 8192),
                    0x1_0000 + (i as u64) * 8192,
                    4096,
                    0,
                    i,
                )
            })
            .collect();
        core.execute(&small8, true, fake_stream(1), &ops).unwrap();

        // Must synchronize desc_done_event (300) before freeing/growing the old buffer.
        assert_eq!(*ops.event_syncs.borrow(), vec![300]);
        assert_eq!(ops.freed_desc_bufs.get(), 1);
        assert!(!core.is_poisoned());

        // Launch 3: if event_synchronize fails BEFORE submitting any new work,
        // old descriptor buffer is not freed and backend is poisoned, while THIS
        // unsubmitted batch's buffers are NOT marked unconfirmed.
        ops.fail_event_sync.set(true);
        let err = core
            .execute(&small2, true, fake_stream(1), &ops)
            .unwrap_err();
        assert!(err.contains("poisoned"), "{err}");
        assert_eq!(ops.freed_desc_bufs.get(), 1);
        assert!(core.is_poisoned());
        assert!(!core.last_error_unconfirmed());
    }

    #[test]
    fn concurrent_cold_start_cache_coalesces_initializer_per_key() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicUsize, Ordering};

        type StrongCache = Mutex<HashMap<u32, Arc<Mutex<Option<u32>>>>>;
        type WeakCache = Mutex<HashMap<u32, Arc<Mutex<Weak<u32>>>>>;

        let strong_cache: Arc<StrongCache> = Arc::new(Mutex::new(HashMap::new()));
        let weak_cache: Arc<WeakCache> = Arc::new(Mutex::new(HashMap::new()));
        let strong_inits = Arc::new(AtomicUsize::new(0));
        let weak_inits = Arc::new(AtomicUsize::new(0));
        let threads = 8;
        let barrier = Arc::new(Barrier::new(threads));

        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let strong_cache = Arc::clone(&strong_cache);
            let weak_cache = Arc::clone(&weak_cache);
            let strong_inits = Arc::clone(&strong_inits);
            let weak_inits = Arc::clone(&weak_inits);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                let s = get_or_try_init_cached(&strong_cache, 7u32, || {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    strong_inits.fetch_add(1, Ordering::SeqCst);
                    Ok::<u32, ()>(42)
                })
                .unwrap();
                let w = get_or_try_init_weak_cached(&weak_cache, 9u32, || {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    weak_inits.fetch_add(1, Ordering::SeqCst);
                    Ok::<Arc<u32>, ()>(Arc::new(99))
                })
                .unwrap();
                (s, w)
            }));
        }

        let results: Vec<(u32, Arc<u32>)> =
            handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(strong_inits.load(Ordering::SeqCst), 1);
        assert_eq!(weak_inits.load(Ordering::SeqCst), 1);
        for (s, w) in &results {
            assert_eq!(*s, 42);
            assert_eq!(**w, 99);
            assert!(Arc::ptr_eq(w, &results[0].1));
        }
    }

    #[test]
    fn overlapping_destinations_preserve_order_on_main_stream() {
        let core = make_core(true);
        let ops = MockOps::default();
        let mut buf = [0u8; 64];
        let base = buf.as_mut_ptr();

        // Two different host sources targeting the exact same device address (0x10_0000),
        // interleaved with another copy so sorting would reorder them.
        let copies = [
            desc(0x20_0000, base, 0x2_0000, 4096, 0, 0),
            desc(0x10_0000, base, 0x1_0000, 4096, 0, 1),
            desc(0x10_0000, unsafe { base.add(16) }, 0x1_0010, 4096, 0, 2),
        ];
        core.execute(&copies, true, fake_stream(1), &ops).unwrap();

        // Every copy must run sequentially in original order on main_stream (1) with zero kernel launches.
        assert!(ops.kernel_launches.borrow().is_empty());
        assert_eq!(
            *ops.memcpy_calls.borrow(),
            vec![
                (0x20_0000, 4096, 1),
                (0x10_0000, 4096, 1),
                (0x10_0000, 4096, 1)
            ]
        );
    }

    #[test]
    #[ignore = "requires a PPU or CUDA GPU"]
    fn ppu_backends_match_direct_both_directions() {
        use crate::transfer::MemcpyBackend;
        let ctx = CudaContext::new(0).expect("ctx");
        let stream = ctx.default_stream();
        let ppu_direct = PpuTransferBackend::new(&ctx, TransferMode::Direct).expect("ppu direct");
        let ppu_kernel = PpuTransferBackend::new(&ctx, TransferMode::Kernel).expect("ppu kernel");
        assert_eq!(ppu_kernel.name(), "ppu-kernel-hybrid");
        let direct = MemcpyBackend;

        // Exercise large aligned (128 KiB -> DMA), small aligned (42,496 B -> int4 kernel),
        // non-16B-multiple length (4096 + 13 B -> tail loop), and unaligned offset (+3 B -> scalar loop).
        let specs: Vec<(usize, usize)> = (0..32)
            .map(|i| match i % 4 {
                0 => (0, 128 * 1024),
                1 => (0, 42_496),
                2 => (0, 4096 + 13),
                _ => (3, 4096 + 7),
            })
            .collect();
        // Reserve 16-byte aligned slots with padding so every segment sits at its desired alignment.
        let mut offsets = Vec::with_capacity(specs.len());
        let mut cursor = 0usize;
        for &(align_shift, sz) in &specs {
            let aligned_base = (cursor + 15) & !15;
            let start = aligned_base + align_shift;
            offsets.push((start, sz));
            cursor = start + sz;
        }
        let total = (cursor + 15) & !15;

        let mut h_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { sys::cuMemHostAlloc(&mut h_ptr, total, sys::CU_MEMHOSTALLOC_DEVICEMAP) },
            sys::CUresult::CUDA_SUCCESS
        );
        // SAFETY: `h_ptr` points to `total` writable host-mapped bytes just
        // allocated by `cuMemHostAlloc`; initialize before any slice access.
        unsafe { std::ptr::write_bytes(h_ptr.cast::<u8>(), 0, total) };
        let mut h_dev: sys::CUdeviceptr = 0;
        assert_eq!(
            unsafe { sys::cuMemHostGetDevicePointer_v2(&mut h_dev, h_ptr, 0) },
            sys::CUresult::CUDA_SUCCESS
        );
        let mut d_ptr: sys::CUdeviceptr = 0;
        assert_eq!(
            unsafe { sys::cuMemAlloc_v2(&mut d_ptr, total) },
            sys::CUresult::CUDA_SUCCESS
        );

        // Segment-index-dependent pattern: swapping any two equal-sized segments is caught.
        let mut pattern = vec![0u8; total];
        for (idx, &(start, sz)) in offsets.iter().enumerate() {
            for j in 0..sz {
                pattern[start + j] = ((idx.wrapping_mul(131) ^ j.wrapping_mul(37) ^ (j >> 8))
                    .wrapping_add(11)) as u8;
            }
        }

        let mut descs: Vec<CopyDesc> = offsets
            .iter()
            .enumerate()
            .map(|(idx, &(start, sz))| CopyDesc {
                device: d_ptr + start as u64,
                host: unsafe { h_ptr.cast::<u8>().add(start) },
                host_device: h_dev + start as u64,
                size: sz,
                device_allocation: 0,
                host_allocation: idx,
            })
            .collect();
        descs.reverse();

        // Also include a contiguous run within the same allocation (device_allocation=1,
        // host_allocation=9999) shuffled out of order to exercise sort_and_merge on GPU.
        let contig_seg = 4096usize;
        let contig_count = 4usize;
        let contig_base_start = offsets[0].0;
        let mut contig_descs: Vec<CopyDesc> = (0..contig_count)
            .map(|k| {
                let off = contig_base_start + k * contig_seg;
                CopyDesc {
                    device: d_ptr + off as u64,
                    host: unsafe { h_ptr.cast::<u8>().add(off) },
                    host_device: h_dev + off as u64,
                    size: contig_seg,
                    device_allocation: 1,
                    host_allocation: 9999,
                }
            })
            .collect();
        contig_descs.swap(0, 2);
        contig_descs.swap(1, 3);

        let backends: [&dyn TransferBackend; 3] = [&ppu_direct, &ppu_kernel, &direct];
        for b in backends {
            // Avoid holding a live `&mut [u8]` across GPU DMA; write via raw
            // pointer between synchronized stream phases.
            unsafe {
                std::ptr::copy_nonoverlapping(pattern.as_ptr(), h_ptr.cast::<u8>(), total);
            }
            let zeros = vec![0u8; total];
            assert_eq!(
                unsafe { sys::cuMemcpyHtoD_v2(d_ptr, zeros.as_ptr().cast(), total) },
                sys::CUresult::CUDA_SUCCESS
            );
            b.h2d(&descs, &stream).expect("h2d");
            stream.synchronize().expect("sync");
            let mut got = vec![0u8; total];
            assert_eq!(
                unsafe { sys::cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), d_ptr, total) },
                sys::CUresult::CUDA_SUCCESS
            );
            assert_eq!(got, pattern, "H2D mismatch for {}", b.name());

            // Contiguous same-allocation shuffled H2D check.
            let contig_len = contig_seg * contig_count;
            let contig_zeros = vec![0u8; contig_len];
            assert_eq!(
                unsafe {
                    sys::cuMemcpyHtoD_v2(
                        d_ptr + contig_base_start as u64,
                        contig_zeros.as_ptr().cast(),
                        contig_len,
                    )
                },
                sys::CUresult::CUDA_SUCCESS
            );
            b.h2d(&contig_descs, &stream).expect("contig h2d");
            stream.synchronize().expect("contig sync");
            let mut got_contig = vec![0u8; contig_len];
            assert_eq!(
                unsafe {
                    sys::cuMemcpyDtoH_v2(
                        got_contig.as_mut_ptr().cast(),
                        d_ptr + contig_base_start as u64,
                        contig_len,
                    )
                },
                sys::CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                got_contig,
                &pattern[contig_base_start..contig_base_start + contig_len],
                "contiguous merged H2D mismatch for {}",
                b.name()
            );
        }

        for b in backends {
            assert_eq!(
                unsafe { sys::cuMemcpyHtoD_v2(d_ptr, pattern.as_ptr().cast(), total) },
                sys::CUresult::CUDA_SUCCESS
            );
            unsafe { std::ptr::write_bytes(h_ptr.cast::<u8>(), 0, total) };
            b.d2h(&descs, &stream).expect("d2h");
            stream.synchronize().expect("sync");
            let got_host = unsafe { std::slice::from_raw_parts(h_ptr.cast::<u8>(), total) };
            assert_eq!(got_host, &pattern[..], "D2H mismatch for {}", b.name());

            // Contiguous same-allocation shuffled D2H check.
            let contig_len = contig_seg * contig_count;
            unsafe {
                std::ptr::write_bytes(h_ptr.cast::<u8>().add(contig_base_start), 0, contig_len);
            }
            b.d2h(&contig_descs, &stream).expect("contig d2h");
            stream.synchronize().expect("contig d2h sync");
            let got_contig = unsafe {
                std::slice::from_raw_parts(h_ptr.cast::<u8>().add(contig_base_start), contig_len)
            };
            assert_eq!(
                got_contig,
                &pattern[contig_base_start..contig_base_start + contig_len],
                "contiguous merged D2H mismatch for {}",
                b.name()
            );
        }

        // Overlapping H2D destination check: two distinct host sources target d_ptr + 0;
        // the second write (src_b) must win, matching MemcpyBackend order.
        let seg = 4096usize;
        let src_a: Vec<u8> = (0..seg).map(|i| (i.wrapping_mul(7) ^ 0xAA) as u8).collect();
        let src_b: Vec<u8> = (0..seg)
            .map(|i| (i.wrapping_mul(13) ^ 0x55) as u8)
            .collect();
        unsafe {
            std::ptr::copy_nonoverlapping(src_a.as_ptr(), h_ptr.cast::<u8>(), seg);
            std::ptr::copy_nonoverlapping(src_b.as_ptr(), h_ptr.cast::<u8>().add(seg), seg);
        }
        let overlap_descs = [
            CopyDesc {
                device: d_ptr,
                host: h_ptr.cast::<u8>(),
                host_device: h_dev,
                size: seg,
                device_allocation: 0,
                host_allocation: 0,
            },
            CopyDesc {
                device: d_ptr,
                host: unsafe { h_ptr.cast::<u8>().add(seg) },
                host_device: h_dev + seg as u64,
                size: seg,
                device_allocation: 0,
                host_allocation: 1,
            },
        ];
        for b in backends {
            let zeros = vec![0u8; seg];
            assert_eq!(
                unsafe { sys::cuMemcpyHtoD_v2(d_ptr, zeros.as_ptr().cast(), seg) },
                sys::CUresult::CUDA_SUCCESS
            );
            b.h2d(&overlap_descs, &stream).expect("overlap h2d");
            stream.synchronize().expect("overlap sync");
            let mut got = vec![0u8; seg];
            assert_eq!(
                unsafe { sys::cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), d_ptr, seg) },
                sys::CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                got,
                src_b,
                "overlapping H2D order mismatch for {}",
                b.name()
            );
        }

        unsafe {
            sys::cuMemFree_v2(d_ptr);
            sys::cuMemFreeHost(h_ptr);
        }
    }
}
