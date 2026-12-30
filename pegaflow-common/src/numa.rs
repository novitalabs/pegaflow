// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! NUMA (Non-Uniform Memory Access) utilities
//!
//! This module provides:
//! - NUMA node abstraction (`NumaNode`)
//! - System NUMA topology detection (CPU-to-node mapping)
//! - GPU to NUMA node affinity detection
//! - Thread-to-NUMA-node pinning for first-touch allocation policy

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::fs;
use std::mem;
use std::process::Command;
use std::sync::OnceLock;

/// Represents a NUMA node identifier
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NumaNode(pub u32);

impl NumaNode {
    /// Represents an unknown or invalid NUMA node
    pub const UNKNOWN: NumaNode = NumaNode(u32::MAX);

    /// Check if this is the unknown node
    pub fn is_unknown(&self) -> bool {
        self.0 == u32::MAX
    }

    /// Check if this is a valid NUMA node
    pub fn is_valid(&self) -> bool {
        self.0 != u32::MAX
    }

    /// CPU socket (`physical_package_id`) of this node, read from sysfs once
    /// per process. `None` when unknown.
    pub fn socket(&self) -> Option<u32> {
        static SOCKETS: std::sync::LazyLock<HashMap<u32, u32>> = std::sync::LazyLock::new(|| {
            read_cpu_topology_from_sysfs()
                .unwrap_or_default()
                .into_iter()
                .filter_map(|(node, cpus)| {
                    let path = format!(
                        "/sys/devices/system/cpu/cpu{}/topology/physical_package_id",
                        cpus.first()?
                    );
                    Some((node, fs::read_to_string(path).ok()?.trim().parse().ok()?))
                })
                .collect()
        });
        SOCKETS.get(&self.0).copied()
    }
}

impl std::fmt::Display for NumaNode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_unknown() {
            write!(f, "UNKNOWN")
        } else {
            write!(f, "NUMA{}", self.0)
        }
    }
}

/// Format a list of CPUs into a compact range representation
///
/// Example: [0, 1, 2, 3, 8, 9, 10] -> "0-3,8-10"
pub fn format_cpu_list(cpus: &[usize]) -> String {
    if cpus.is_empty() {
        return String::new();
    }

    let mut result = Vec::new();
    let mut start = cpus[0];
    let mut prev = cpus[0];

    for &cpu in &cpus[1..] {
        if cpu == prev + 1 {
            prev = cpu;
        } else {
            if start == prev {
                result.push(format!("{}", start));
            } else {
                result.push(format!("{}-{}", start, prev));
            }
            start = cpu;
            prev = cpu;
        }
    }

    if start == prev {
        result.push(format!("{}", start));
    } else {
        result.push(format!("{}-{}", start, prev));
    }

    result.join(",")
}

// ============================================================================
// CPU Topology from sysfs
// ============================================================================

/// Read CPU-to-NUMA mapping from sysfs
///
/// Returns a map of NUMA node ID -> list of CPU IDs.
pub fn read_cpu_topology_from_sysfs() -> Result<HashMap<u32, Vec<usize>>, String> {
    let mut node_to_cpus: HashMap<u32, Vec<usize>> = HashMap::new();

    let node_dir = std::path::Path::new("/sys/devices/system/node");
    if !node_dir.exists() {
        return Err("NUMA not supported: /sys/devices/system/node not found".to_string());
    }

    let entries =
        fs::read_dir(node_dir).map_err(|e| format!("Failed to read node directory: {}", e))?;

    for entry in entries.flatten() {
        let path = entry.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");

        if !name.starts_with("node") {
            continue;
        }

        let node_id: u32 = name[4..]
            .parse()
            .map_err(|_| format!("Invalid node directory name: {}", name))?;

        let cpulist_path = path.join("cpulist");
        if !cpulist_path.exists() {
            continue;
        }

        let cpulist = fs::read_to_string(&cpulist_path)
            .map_err(|e| format!("Failed to read {}: {}", cpulist_path.display(), e))?;

        let cpus = parse_cpulist(cpulist.trim())?;
        node_to_cpus.insert(node_id, cpus);
    }

    if node_to_cpus.is_empty() {
        return Err("No NUMA nodes found".to_string());
    }

    Ok(node_to_cpus)
}

/// Parse Linux cpulist format (e.g. "0-3,8-11" -> [0,1,2,3,8,9,10,11])
fn parse_cpulist(cpulist: &str) -> Result<Vec<usize>, String> {
    let mut cpus = Vec::new();

    if cpulist.is_empty() {
        return Ok(cpus);
    }

    for part in cpulist.split(',') {
        if part.contains('-') {
            let range: Vec<&str> = part.split('-').collect();
            if range.len() != 2 {
                return Err(format!("Invalid CPU range format: {}", part));
            }

            let start: usize = range[0]
                .parse()
                .map_err(|_| format!("Invalid CPU ID: {}", range[0]))?;
            let end: usize = range[1]
                .parse()
                .map_err(|_| format!("Invalid CPU ID: {}", range[1]))?;

            for cpu in start..=end {
                cpus.push(cpu);
            }
        } else {
            let cpu: usize = part
                .parse()
                .map_err(|_| format!("Invalid CPU ID: {}", part))?;
            cpus.push(cpu);
        }
    }

    cpus.sort_unstable();
    cpus.dedup();

    Ok(cpus)
}

// ============================================================================
// Thread pinning
// ============================================================================

/// Pin the current thread to CPUs on a specific NUMA node.
///
/// Sets the CPU affinity of the calling thread to only run on CPUs
/// belonging to the specified NUMA node. Critical for ensuring
/// first-touch memory allocations land on the correct node.
pub fn pin_thread_to_numa_node(node: NumaNode) -> Result<(), String> {
    if node.is_unknown() {
        return Err("Cannot pin to unknown NUMA node".to_string());
    }

    let node_to_cpus = read_cpu_topology_from_sysfs()
        .map_err(|e| format!("Failed to get NUMA topology: {}", e))?;

    let cpus = node_to_cpus
        .get(&node.0)
        .ok_or_else(|| format!("No CPUs found for NUMA node {}", node.0))?;

    if cpus.is_empty() {
        return Err(format!("CPU list is empty for NUMA node {}", node.0));
    }

    // SAFETY: cpu_set_t is a plain C struct safe to zero-initialize. CPU_SET
    // writes to valid indices. sched_setaffinity(0, ...) targets the calling
    // thread; the cpu_set is correctly sized.
    unsafe {
        let mut cpu_set: libc::cpu_set_t = mem::zeroed();

        for cpu in cpus {
            libc::CPU_SET(*cpu, &mut cpu_set);
        }

        let result = libc::sched_setaffinity(
            0, // current thread
            mem::size_of::<libc::cpu_set_t>(),
            &cpu_set,
        );

        if result != 0 {
            let err = std::io::Error::last_os_error();
            return Err(format!("sched_setaffinity failed: {}", err));
        }
    }

    Ok(())
}

/// Run a closure on a thread pinned to a specific NUMA node.
///
/// Spawns a temporary thread, pins it to the specified NUMA node,
/// runs the closure, and returns the result. Useful for first-touch
/// memory allocation policy.
pub fn run_on_numa<T, F>(node: NumaNode, f: F) -> Result<T, String>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    if node.is_unknown() {
        return Err("Cannot run on unknown NUMA node".to_string());
    }

    let (tx, rx) = std::sync::mpsc::channel();

    let handle = std::thread::Builder::new()
        .name(format!("numa{}-init", node.0))
        .spawn(move || {
            if let Err(e) = pin_thread_to_numa_node(node) {
                let _ = tx.send(Err(e));
                return;
            }

            let result = f();
            let _ = tx.send(Ok(result));
        })
        .map_err(|e| format!("Failed to spawn NUMA thread: {}", e))?;

    let result = rx
        .recv()
        .map_err(|_| "NUMA thread panicked or closed channel".to_string())?;

    handle
        .join()
        .map_err(|_| "NUMA thread panicked".to_string())?;

    result
}

// ============================================================================
// GPU NUMA affinity
// ============================================================================

/// Get the NUMA node for a GPU device via `nvidia-smi topo`, falling back to
/// reading `/sys/bus/pci/devices/<bdf>/numa_node` from `bdf` when `nvidia-smi`
/// does not report NUMA topology (e.g., older PPU-SMI builds).
fn get_device_numa_node_with_bdf(device_id: u32, bdf: Option<&str>) -> NumaNode {
    if let Ok(out) = Command::new("nvidia-smi")
        .args([
            "topo",
            "--get-numa-id-of-nearby-cpu",
            "-i",
            &device_id.to_string(),
        ])
        .output()
        && out.status.success()
        && let Ok(stdout) = std::str::from_utf8(&out.stdout)
    {
        let node = parse_closest_cpu_numa_node(stdout);
        if node.is_valid() {
            return node;
        }
    }

    bdf.map(read_pci_sysfs_numa_node)
        .unwrap_or(NumaNode::UNKNOWN)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProbedGpuNuma {
    device_id: u32,
    pci_bus_id: Option<String>,
    numa_node: NumaNode,
}

fn parse_nvidia_smi_index_and_bdf(output: &str) -> Vec<(u32, Option<String>)> {
    output
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                return None;
            }
            let (idx_str, bdf_str) = trimmed.split_once(',')?;
            let idx = idx_str.trim().parse::<u32>().ok()?;
            Some((idx, normalize_pci_bus_id(bdf_str)))
        })
        .collect()
}

fn read_pci_sysfs_numa_node(bdf: &str) -> NumaNode {
    let path = format!("/sys/bus/pci/devices/{bdf}/numa_node");
    fs::read_to_string(path)
        .map(|content| parse_sysfs_numa_node(&content))
        .unwrap_or(NumaNode::UNKNOWN)
}

type CuInitFn = unsafe extern "C" fn(c_uint) -> c_int;
type CuDeviceGetCountFn = unsafe extern "C" fn(*mut c_int) -> c_int;
type CuDeviceGetFn = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
type CuDeviceGetPciBusIdFn = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;

struct CudaDriverPciApi {
    cu_init: CuInitFn,
    cu_device_get_count: CuDeviceGetCountFn,
    cu_device_get: CuDeviceGetFn,
    cu_device_get_pci_bus_id: CuDeviceGetPciBusIdFn,
}

fn cuda_driver_pci_api() -> Option<&'static CudaDriverPciApi> {
    static API: OnceLock<Option<CudaDriverPciApi>> = OnceLock::new();
    API.get_or_init(|| {
        const CANDIDATES: &[&CStr] = &[c"libcuda.so.1", c"libcuda.so"];
        for &lib_name in CANDIDATES {
            // SAFETY: `lib_name` is NUL-terminated. `RTLD_NODELETE` ensures
            // `libcuda` is never unloaded once initialized.
            let handle = unsafe {
                libc::dlopen(
                    lib_name.as_ptr(),
                    libc::RTLD_LAZY | libc::RTLD_LOCAL | libc::RTLD_NODELETE,
                )
            };
            if handle.is_null() {
                continue;
            }
            let sym = |name: &CStr| -> Option<*mut c_void> {
                // SAFETY: `handle` is valid and `name` is NUL-terminated.
                let ptr = unsafe { libc::dlsym(handle, name.as_ptr()) };
                (!ptr.is_null()).then_some(ptr)
            };
            let (Some(cu_init), Some(cu_device_get_count), Some(cu_device_get), Some(cu_pci)) = (
                sym(c"cuInit"),
                sym(c"cuDeviceGetCount"),
                sym(c"cuDeviceGet"),
                sym(c"cuDeviceGetPCIBusId"),
            ) else {
                continue;
            };
            // SAFETY: symbols resolved from `libcuda` match the CUDA Driver API signatures.
            return Some(unsafe {
                CudaDriverPciApi {
                    cu_init: mem::transmute::<*mut c_void, CuInitFn>(cu_init),
                    cu_device_get_count: mem::transmute::<*mut c_void, CuDeviceGetCountFn>(
                        cu_device_get_count,
                    ),
                    cu_device_get: mem::transmute::<*mut c_void, CuDeviceGetFn>(cu_device_get),
                    cu_device_get_pci_bus_id: mem::transmute::<*mut c_void, CuDeviceGetPciBusIdFn>(
                        cu_pci,
                    ),
                }
            });
        }
        None
    })
    .as_ref()
}

/// Probe GPU PCI bus IDs and NUMA affinity directly via the CUDA driver API
/// (`cuDeviceGetPCIBusId`) and Linux PCI sysfs (`/sys/bus/pci/devices/<bdf>/numa_node`).
///
/// Device IDs returned here are CUDA ordinals (reflecting `CUDA_VISIBLE_DEVICES`
/// / `PPU_VISIBLE_DEVICES` ordering), and probing works even when `nvidia-smi`
/// is absent or incompatible (e.g., minimal PPU container images).
fn get_gpu_numa_affinity_from_cuda_sysfs() -> Vec<ProbedGpuNuma> {
    let Some(api) = cuda_driver_pci_api() else {
        return Vec::new();
    };
    // SAFETY: `cuInit(0)` is idempotent in the CUDA driver API.
    if unsafe { (api.cu_init)(0) } != 0 {
        return Vec::new();
    }
    let mut count: c_int = 0;
    // SAFETY: `count` is a valid out-pointer.
    if unsafe { (api.cu_device_get_count)(&mut count) } != 0 || count <= 0 {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(count as usize);
    for ordinal in 0..count {
        let mut dev: c_int = 0;
        // SAFETY: `ordinal` is in `0..count` and `dev` is a valid out-pointer.
        if unsafe { (api.cu_device_get)(&mut dev, ordinal) } != 0 {
            out.push(ProbedGpuNuma {
                device_id: ordinal as u32,
                pci_bus_id: None,
                numa_node: NumaNode::UNKNOWN,
            });
            continue;
        }
        let mut buf = [0u8; 64];
        // SAFETY: `buf` is a writable 64-byte buffer for the NUL-terminated PCI bus ID.
        let rc = unsafe {
            (api.cu_device_get_pci_bus_id)(
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len() as c_int,
                dev,
            )
        };
        let pci_bus_id = if rc == 0 {
            CStr::from_bytes_until_nul(&buf)
                .ok()
                .and_then(|s| s.to_str().ok())
                .and_then(normalize_pci_bus_id)
        } else {
            None
        };
        let numa_node = pci_bus_id
            .as_deref()
            .map(read_pci_sysfs_numa_node)
            .unwrap_or(NumaNode::UNKNOWN);
        out.push(ProbedGpuNuma {
            device_id: ordinal as u32,
            pci_bus_id,
            numa_node,
        });
    }
    out
}

fn has_visible_devices_override() -> bool {
    ["CUDA_VISIBLE_DEVICES", "PPU_VISIBLE_DEVICES"]
        .iter()
        .any(|var| {
            std::env::var(var)
                .ok()
                .is_some_and(|val| !val.trim().eq_ignore_ascii_case("all"))
        })
}

/// Correlate `nvidia-smi` and `libcuda` GPU probes by normalized PCI bus ID.
///
/// When `libcuda` is available, CUDA ordinals are authoritative (they follow
/// `CUDA_VISIBLE_DEVICES` / `PPU_VISIBLE_DEVICES` filtering and reordering).
/// Each CUDA device takes its NUMA node from the `nvidia-smi` entry matching
/// the same PCI bus ID when available and valid, falling back to its own
/// sysfs probe otherwise. Never joins across probes by integer device index.
///
/// When `libcuda` fails to enumerate devices and `CUDA_VISIBLE_DEVICES` or
/// `PPU_VISIBLE_DEVICES` is set, physical `nvidia-smi` indices may not match
/// CUDA ordinals; return an empty list so callers fall back to a global pool
/// instead of binding a device to the wrong NUMA node.
fn merge_gpu_numa_affinity(
    smi: Vec<ProbedGpuNuma>,
    cuda: Vec<ProbedGpuNuma>,
    visible_devices_override: bool,
) -> Vec<(u32, NumaNode)> {
    if cuda.is_empty() {
        if visible_devices_override && !smi.is_empty() {
            log::warn!(
                "libcuda GPU PCI probe returned no devices while CUDA_VISIBLE_DEVICES / \
                 PPU_VISIBLE_DEVICES is set; ignoring nvidia-smi physical indices to avoid \
                 misbinding GPU NUMA affinity"
            );
            return Vec::new();
        }
        return smi
            .into_iter()
            .map(|entry| (entry.device_id, entry.numa_node))
            .collect();
    }
    let smi_by_bdf: HashMap<String, NumaNode> = smi
        .into_iter()
        .filter_map(|entry| {
            let bdf = entry.pci_bus_id?;
            entry.numa_node.is_valid().then_some((bdf, entry.numa_node))
        })
        .collect();
    cuda.into_iter()
        .map(|entry| {
            let node = entry
                .pci_bus_id
                .as_deref()
                .and_then(|bdf| smi_by_bdf.get(bdf).copied())
                .unwrap_or(entry.numa_node);
            (entry.device_id, node)
        })
        .collect()
}

/// Normalize an `nvidia-smi` PCI bus ID (e.g. `00000001:03:00.0` or
/// `0000:D7:00.0`) to the lowercase sysfs directory name (`0001:03:00.0`).
fn normalize_pci_bus_id(raw: &str) -> Option<String> {
    let mut parts = raw.trim().split(':');
    let domain_str = parts.next()?;
    let bus_str = parts.next()?;
    let dev_fn_str = parts.next()?;
    if parts.next().is_some() {
        return None;
    }

    let mut dev_fn = dev_fn_str.split('.');
    let dev_str = dev_fn.next()?;
    let func_str = dev_fn.next()?;
    if dev_fn.next().is_some() {
        return None;
    }

    let domain = u32::from_str_radix(domain_str, 16).ok()?;
    let bus = u8::from_str_radix(bus_str, 16).ok()?;
    let dev = u8::from_str_radix(dev_str, 16).ok()?;
    let func = u8::from_str_radix(func_str, 16).ok()?;
    if dev >= 32 || func >= 8 {
        return None;
    }

    Some(format!("{domain:04x}:{bus:02x}:{dev:02x}.{func:x}"))
}

fn parse_sysfs_numa_node(content: &str) -> NumaNode {
    content
        .trim()
        .parse::<i32>()
        .ok()
        .and_then(|node| u32::try_from(node).ok())
        .map(NumaNode)
        .unwrap_or(NumaNode::UNKNOWN)
}

fn parse_closest_cpu_numa_node(output: &str) -> NumaNode {
    output
        .lines()
        .next()
        .and_then(|line| line.split(':').nth(1))
        .and_then(|numa_ids| numa_ids.split(',').next())
        .and_then(|numa_id| numa_id.trim().parse::<u32>().ok())
        .map(NumaNode)
        .unwrap_or(NumaNode::UNKNOWN)
}

/// Get NUMA affinity for all available GPUs.
///
/// Probes CUDA devices via `libcuda` (`cuDeviceGetPCIBusId` + sysfs) and
/// `nvidia-smi` (`index,pci.bus_id` + `topo`), correlating them by normalized
/// PCI bus ID so `CUDA_VISIBLE_DEVICES` / `PPU_VISIBLE_DEVICES` reordering
/// cannot bind a CUDA ordinal to the wrong NUMA node.
fn get_gpu_numa_affinity() -> Vec<(u32, NumaNode)> {
    let cuda = get_gpu_numa_affinity_from_cuda_sysfs();
    let smi = get_gpu_numa_affinity_from_nvidia_smi();
    merge_gpu_numa_affinity(smi, cuda, has_visible_devices_override())
}

fn get_gpu_numa_affinity_from_nvidia_smi() -> Vec<ProbedGpuNuma> {
    let output = match Command::new("nvidia-smi")
        .args(["--query-gpu=index,pci.bus_id", "--format=csv,noheader"])
        .output()
    {
        Ok(out) if out.status.success() => out,
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            log::warn!("nvidia-smi failed: {}", stderr);
            return Vec::new();
        }
        Err(e) => {
            log::warn!("nvidia-smi not found or failed to execute: {}", e);
            return Vec::new();
        }
    };

    let stdout = String::from_utf8_lossy(&output.stdout);
    let entries = parse_nvidia_smi_index_and_bdf(&stdout);
    if entries.is_empty() {
        return Vec::new();
    }

    entries
        .into_iter()
        .map(|(device_id, pci_bus_id)| {
            let numa_node = get_device_numa_node_with_bdf(device_id, pci_bus_id.as_deref());
            ProbedGpuNuma {
                device_id,
                pci_bus_id,
                numa_node,
            }
        })
        .collect()
}

// ============================================================================
// NumaTopology
// ============================================================================

/// GPU-to-NUMA topology for the system.
///
/// Built once during engine initialization. Provides efficient lookup
/// of NUMA affinity for GPU devices.
#[derive(Debug, Clone)]
pub struct NumaTopology {
    gpu_numa_map: HashMap<i32, NumaNode>,
    numa_nodes: Vec<NumaNode>,
}

impl NumaTopology {
    /// Detect and build the GPU-NUMA topology.
    ///
    /// Queries nvidia-smi for GPU NUMA affinity and reads system NUMA topology.
    pub fn detect() -> Self {
        let gpu_affinity = get_gpu_numa_affinity();
        let gpu_numa_map: HashMap<i32, NumaNode> = gpu_affinity
            .into_iter()
            .map(|(dev, node)| (dev as i32, node))
            .collect();

        let numa_nodes = match read_cpu_topology_from_sysfs() {
            Ok(node_to_cpus) => {
                let mut node_ids: Vec<u32> = node_to_cpus.keys().copied().collect();
                node_ids.sort_unstable();
                node_ids.into_iter().map(NumaNode).collect()
            }
            Err(_) => {
                vec![NumaNode(0)]
            }
        };

        Self {
            gpu_numa_map,
            numa_nodes,
        }
    }

    /// Build a topology explicitly from pre-probed GPU and CPU NUMA maps.
    pub fn from_parts(gpu_numa_map: HashMap<i32, NumaNode>, numa_nodes: Vec<NumaNode>) -> Self {
        Self {
            gpu_numa_map,
            numa_nodes,
        }
    }

    /// Total number of detected GPUs (regardless of whether their NUMA node is known).
    pub fn gpu_count(&self) -> usize {
        self.gpu_numa_map.len()
    }

    /// Returns `true` if any detected GPU has unknown NUMA affinity.
    pub fn has_unknown_gpu_numa(&self) -> bool {
        self.gpu_numa_map.values().any(NumaNode::is_unknown)
    }

    /// Get the preferred NUMA node for a GPU device.
    ///
    /// Returns `NumaNode::UNKNOWN` if the device is not found.
    pub fn numa_for_gpu(&self, device_id: i32) -> NumaNode {
        self.gpu_numa_map
            .get(&device_id)
            .copied()
            .unwrap_or(NumaNode::UNKNOWN)
    }

    /// Get all NUMA nodes in the system.
    pub fn numa_nodes(&self) -> &[NumaNode] {
        &self.numa_nodes
    }

    /// Get all valid NUMA nodes that have at least one GPU attached.
    pub fn gpu_numa_nodes(&self) -> Vec<NumaNode> {
        let mut nodes: Vec<NumaNode> = self
            .gpu_numa_map
            .values()
            .copied()
            .filter(NumaNode::is_valid)
            .collect();
        nodes.sort_unstable();
        nodes.dedup();
        nodes
    }

    /// Maximum number of GPUs attached to any single valid NUMA node, or the
    /// count of detected GPUs with unknown NUMA affinity if larger.
    ///
    /// Treating unknown-affinity devices as their own group ensures that
    /// partial or complete NUMA detection failure does not silently collapse
    /// auto-sharding to `1` when multiple unknown-affinity GPUs are present.
    /// Returns `0` when no GPUs were detected.
    pub fn max_gpus_per_numa_node(&self) -> usize {
        let mut per_node: HashMap<NumaNode, usize> = HashMap::new();
        let mut unknown_count = 0usize;
        for &node in self.gpu_numa_map.values() {
            if node.is_valid() {
                *per_node.entry(node).or_default() += 1;
            } else {
                unknown_count += 1;
            }
        }
        per_node.into_values().max().unwrap_or(0).max(unknown_count)
    }

    /// Get the number of NUMA nodes.
    pub fn num_nodes(&self) -> usize {
        self.numa_nodes.len()
    }

    /// Check if this is a multi-NUMA system.
    pub fn is_multi_numa(&self) -> bool {
        self.numa_nodes.len() > 1
    }

    /// Log the detected topology.
    pub fn log_summary(&self) {
        log::info!("=== GPU-NUMA Topology ===");
        log::info!("NUMA nodes: {}", self.num_nodes());

        if self.gpu_numa_map.is_empty() {
            log::warn!("No GPU NUMA affinity detected (nvidia-smi unavailable?)");
        } else {
            let mut devices: Vec<_> = self.gpu_numa_map.iter().collect();
            devices.sort_by_key(|(dev, _)| *dev);
            for (dev, node) in devices {
                log::info!("  GPU {} -> {}", dev, node);
            }
        }
    }
}

impl Default for NumaTopology {
    fn default() -> Self {
        Self::detect()
    }
}

// ============================================================================
// move_pages(2) NUMA query
// ============================================================================

/// Query the NUMA node of each address via `move_pages(2)`.
///
/// Each address is page-aligned internally; only one page per address is
/// queried (suitable for contiguous regions where the first page determines
/// placement). Returns `NumaNode::UNKNOWN` for any address that yields an
/// error status.
pub fn query_pages_numa(addrs: &[*const u8]) -> Vec<NumaNode> {
    if addrs.is_empty() {
        return Vec::new();
    }

    let count = addrs.len();
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;

    // Page-align each address.
    let pages: Vec<*const libc::c_void> = addrs
        .iter()
        .map(|&addr| {
            let aligned = (addr as usize) & !(page_size - 1);
            aligned as *const libc::c_void
        })
        .collect();

    let mut status: Vec<libc::c_int> = vec![0; count];

    // SAFETY: move_pages with nodes=NULL is a query-only operation. We pass
    // page-aligned addresses, correct count, and a properly sized status
    // buffer. pid=0 targets the calling process.
    let ret = unsafe {
        libc::syscall(
            libc::SYS_move_pages,
            0_i32,                           // pid: current process
            count,                           // count
            pages.as_ptr(),                  // pages
            std::ptr::null::<libc::c_int>(), // nodes: NULL = query only
            status.as_mut_ptr(),             // status: output
            0_i32,                           // flags
        )
    };

    if ret != 0 {
        // Syscall itself failed; return all UNKNOWN.
        return vec![NumaNode::UNKNOWN; count];
    }

    status
        .iter()
        .map(|&s| {
            if s >= 0 {
                NumaNode(s as u32)
            } else {
                NumaNode::UNKNOWN
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_numa_node_display() {
        assert_eq!(format!("{}", NumaNode(0)), "NUMA0");
        assert_eq!(format!("{}", NumaNode(7)), "NUMA7");
        assert_eq!(format!("{}", NumaNode::UNKNOWN), "UNKNOWN");
    }

    #[test]
    fn test_pin_unknown_node_fails() {
        let result = pin_thread_to_numa_node(NumaNode::UNKNOWN);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("unknown"));
    }

    #[test]
    fn test_format_cpu_list() {
        assert_eq!(format_cpu_list(&[]), "");
        assert_eq!(format_cpu_list(&[0]), "0");
        assert_eq!(format_cpu_list(&[0, 1, 2, 3]), "0-3");
        assert_eq!(format_cpu_list(&[0, 2, 4]), "0,2,4");
        assert_eq!(format_cpu_list(&[0, 1, 2, 4, 5]), "0-2,4-5");
        assert_eq!(format_cpu_list(&[0, 1, 2, 4, 6, 7, 8]), "0-2,4,6-8");
    }

    #[test]
    fn test_parse_cpulist_range() {
        let cpus = parse_cpulist("0-3").unwrap();
        assert_eq!(cpus, vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_parse_cpulist_list() {
        let cpus = parse_cpulist("0,4,8").unwrap();
        assert_eq!(cpus, vec![0, 4, 8]);
    }

    #[test]
    fn test_parse_cpulist_mixed() {
        let cpus = parse_cpulist("0-2,8,16-17").unwrap();
        assert_eq!(cpus, vec![0, 1, 2, 8, 16, 17]);
    }

    #[test]
    fn test_parse_cpulist_hyperthreading() {
        let cpus = parse_cpulist("0-15,32-47").unwrap();
        assert_eq!(cpus.len(), 32);
        assert_eq!(cpus[0], 0);
        assert_eq!(cpus[15], 15);
        assert_eq!(cpus[16], 32);
        assert_eq!(cpus[31], 47);
    }

    #[test]
    fn test_parse_cpulist_empty() {
        let cpus = parse_cpulist("").unwrap();
        assert!(cpus.is_empty());
    }

    #[test]
    fn test_parse_cpulist_single_cpu() {
        let cpus = parse_cpulist("5").unwrap();
        assert_eq!(cpus, vec![5]);
    }

    #[test]
    fn test_gpu_numa_nodes_are_valid_sorted_unique() {
        let topology = NumaTopology {
            gpu_numa_map: HashMap::from([
                (0, NumaNode(3)),
                (1, NumaNode(3)),
                (2, NumaNode::UNKNOWN),
                (3, NumaNode(0)),
                (4, NumaNode(5)),
            ]),
            numa_nodes: vec![
                NumaNode(0),
                NumaNode(1),
                NumaNode(2),
                NumaNode(3),
                NumaNode(4),
                NumaNode(5),
            ],
        };

        assert_eq!(
            topology.gpu_numa_nodes(),
            vec![NumaNode(0), NumaNode(3), NumaNode(5)]
        );
        assert_eq!(topology.max_gpus_per_numa_node(), 2);

        let empty = NumaTopology {
            gpu_numa_map: HashMap::new(),
            numa_nodes: vec![NumaNode(0)],
        };
        assert_eq!(empty.max_gpus_per_numa_node(), 0);

        let unknown_numa = NumaTopology {
            gpu_numa_map: HashMap::from([(0, NumaNode::UNKNOWN), (1, NumaNode::UNKNOWN)]),
            numa_nodes: vec![NumaNode(0)],
        };
        assert_eq!(unknown_numa.max_gpus_per_numa_node(), 2);

        let partial_unknown = NumaTopology {
            gpu_numa_map: HashMap::from([
                (0, NumaNode(0)),
                (1, NumaNode::UNKNOWN),
                (2, NumaNode::UNKNOWN),
                (3, NumaNode::UNKNOWN),
            ]),
            numa_nodes: vec![NumaNode(0), NumaNode(1)],
        };
        assert_eq!(partial_unknown.max_gpus_per_numa_node(), 3);
        assert_eq!(partial_unknown.gpu_count(), 4);
    }

    #[test]
    fn merge_gpu_numa_affinity_correlates_by_pci_bus_id_under_visible_device_reordering() {
        let probed = |device_id, bdf: Option<&str>, numa_node| ProbedGpuNuma {
            device_id,
            pci_bus_id: bdf.map(str::to_string),
            numa_node,
        };

        // No nvidia-smi: fall back purely to CUDA + sysfs.
        assert_eq!(
            merge_gpu_numa_affinity(
                vec![],
                vec![
                    probed(0, Some("0000:81:00.0"), NumaNode(1)),
                    probed(1, Some("0000:01:00.0"), NumaNode(0)),
                ],
                false,
            ),
            vec![(0, NumaNode(1)), (1, NumaNode(0))]
        );

        // No libcuda without visible-devices override: fall back to nvidia-smi entries.
        assert_eq!(
            merge_gpu_numa_affinity(
                vec![
                    probed(0, Some("0000:01:00.0"), NumaNode(0)),
                    probed(1, Some("0000:81:00.0"), NumaNode(1)),
                ],
                vec![],
                false,
            ),
            vec![(0, NumaNode(0)), (1, NumaNode(1))]
        );

        // No libcuda with CUDA_VISIBLE_DEVICES / PPU_VISIBLE_DEVICES set:
        // do not trust physical nvidia-smi indices; return empty so callers
        // fall back to a global pool instead of binding the wrong NUMA node.
        assert_eq!(
            merge_gpu_numa_affinity(
                vec![
                    probed(0, Some("0000:01:00.0"), NumaNode(0)),
                    probed(1, Some("0000:81:00.0"), NumaNode(1)),
                ],
                vec![],
                true,
            ),
            Vec::<(u32, NumaNode)>::new()
        );

        // CUDA_VISIBLE_DEVICES=1,0 reorders CUDA ordinals relative to nvidia-smi:
        // CUDA ordinal 0 is physical GPU 1 (0000:81:00.0 -> NUMA1),
        // CUDA ordinal 1 is physical GPU 0 (0000:01:00.0 -> NUMA0).
        // Even if sysfs returned UNKNOWN for ordinal 0 and nvidia-smi returned UNKNOWN
        // for ordinal 1, PCI BDF correlation binds each ordinal to its true NUMA node.
        assert_eq!(
            merge_gpu_numa_affinity(
                vec![
                    probed(0, Some("0000:01:00.0"), NumaNode::UNKNOWN),
                    probed(1, Some("0000:81:00.0"), NumaNode(1)),
                ],
                vec![
                    probed(0, Some("0000:81:00.0"), NumaNode::UNKNOWN),
                    probed(1, Some("0000:01:00.0"), NumaNode(0)),
                ],
                true,
            ),
            vec![(0, NumaNode(1)), (1, NumaNode(0))]
        );
    }

    #[test]
    fn parse_nvidia_smi_index_and_bdf_parses_csv_lines() {
        let parsed = parse_nvidia_smi_index_and_bdf(
            "0, 00000000:01:00.0\n1, 00000000:81:00.0\n\n2, invalid-bdf\n",
        );
        assert_eq!(
            parsed,
            vec![
                (0, Some("0000:01:00.0".to_string())),
                (1, Some("0000:81:00.0".to_string())),
                (2, None),
            ]
        );
    }

    #[test]
    fn closest_cpu_numa_node_uses_first_reported_id() {
        assert_eq!(
            parse_closest_cpu_numa_node("NUMA ID of closest CPU: 3\n"),
            NumaNode(3)
        );
        assert_eq!(
            parse_closest_cpu_numa_node("NUMA IDs of closest CPU: 1,18-33\n"),
            NumaNode(1)
        );
    }

    #[test]
    fn normalize_pci_bus_id_handles_nvml_and_sysfs_formats() {
        assert_eq!(
            normalize_pci_bus_id(" 00000001:03:00.0\n").as_deref(),
            Some("0001:03:00.0")
        );
        assert_eq!(
            normalize_pci_bus_id("00000000:D7:00.0").as_deref(),
            Some("0000:d7:00.0")
        );
        assert_eq!(
            normalize_pci_bus_id("0000:95:00.0").as_deref(),
            Some("0000:95:00.0")
        );
        assert_eq!(
            normalize_pci_bus_id("00010000:0a:1f.7").as_deref(),
            Some("10000:0a:1f.7")
        );
        assert_eq!(normalize_pci_bus_id("0000:03:20.0"), None);
        assert_eq!(normalize_pci_bus_id("0000:03:00.8"), None);
        assert_eq!(normalize_pci_bus_id("not-a-bdf"), None);
    }

    #[test]
    fn parse_sysfs_numa_node_rejects_negative_unknown() {
        assert_eq!(parse_sysfs_numa_node("0\n"), NumaNode(0));
        assert_eq!(parse_sysfs_numa_node("1\n"), NumaNode(1));
        assert_eq!(parse_sysfs_numa_node("-1\n"), NumaNode::UNKNOWN);
        assert_eq!(parse_sysfs_numa_node(""), NumaNode::UNKNOWN);
    }

    #[test]
    fn test_query_pages_numa_empty() {
        let result = query_pages_numa(&[]);
        assert!(result.is_empty());
    }

    #[test]
    fn test_query_pages_numa_stack_memory() {
        // Stack memory should reside on a valid NUMA node.
        let buf = [0u8; 4096];
        let addrs = [buf.as_ptr()];
        let nodes = query_pages_numa(&addrs);
        assert_eq!(nodes.len(), 1);
        // After touching the memory, it should be on a valid node.
        assert!(
            nodes[0].is_valid(),
            "stack memory should be on a valid NUMA node"
        );
    }

    #[test]
    fn test_query_pages_numa_heap_memory() {
        let buf = vec![0u8; 8192];
        let addrs = [buf.as_ptr(), unsafe { buf.as_ptr().add(4096) }];
        let nodes = query_pages_numa(&addrs);
        assert_eq!(nodes.len(), 2);
        for node in &nodes {
            assert!(node.is_valid());
        }
    }
}
