//! RPC V2 objects on the block store.
//!
//! An object is keyed by `(namespace, prefix)`, two 32-byte digests. A
//! namespace is one KV kind with all its layers; every device registers the
//! namespaces it holds and its regions once, then saves and loads all layers
//! of an object in one span list of `layers x slice_bytes` bytes. An object is
//! `num_groups x layers` slots of `slice_bytes`; slot `layer x G + group`
//! belongs to group `group`.
//!
//! Each device names, per namespace, the group it loads and whether it saves
//! it; at most one device saves a group. A save copies the device's bytes into
//! one slot per layer, in pinned memory on its NUMA node, and hands them to
//! the insert worker like a KV save; the object seals once every slot arrived.
//! A load reads its group's slots. The engine knows devices only: which bytes
//! a group holds, and which device reads which group, is the client's choice.
//!
//! Sealed objects are [`SealedBlock`]s under the [`BlockKey`]
//! `(hex(namespace), prefix)`, so they share the pinned pool, LRU eviction,
//! the SSD cache, RDMA fetch and MetaServer registration with KV blocks. The
//! engine never interprets a namespace beyond comparing its bytes.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use cudarc::driver::{CudaContext, CudaStream, sys};
use log::{debug, error, info, warn};
use parking_lot::Mutex;
use tokio::sync::{mpsc, oneshot};

use crate::backing::SSD_ALIGNMENT;
use crate::block::{BlockKey, PrefetchStatus, RawBlock, SealedBlock, Segment};
use crate::gpu_worker::{LoadCompletion, build_backend, spawn_pinned_worker, wait_worker_ready};
use crate::metrics::{core_metrics, record_cache_tier_block_requests};
use crate::offload::{RawSaveBatch, RawSaveLayer};
use crate::pinned_pool::{MappedPinnedPtr, PinnedAllocation};
use crate::storage::{MemberCandidates, MembersPoll, column_counts};
use crate::transfer::{CopyDesc, TransferBackend, TransferMode, quarantine_buffer};
use crate::{EngineError, NumaNode, PegaEngine, QueryLeaseId};

/// `(namespace, prefix)`, both 32-byte digests.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ObjectKey {
    pub namespace: [u8; 32],
    pub prefix: [u8; 32],
}

impl ObjectKey {
    /// Hex namespaces never equal a model namespace a KV connector derives.
    fn block_key(&self) -> BlockKey {
        BlockKey::new(hex(&self.namespace), self.prefix.to_vec())
    }
}

/// Keys log as the first 8 bytes of each digest.
impl fmt::Debug for ObjectKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}/{}",
            hex(&self.namespace[..8]),
            hex(&self.prefix[..8])
        )
    }
}

fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    bytes
        .iter()
        .flat_map(|b| [HEX[usize::from(b >> 4)], HEX[usize::from(b & 15)]])
        .map(char::from)
        .collect()
}

/// Convert object keys to [`BlockKey`]s while encoding each distinct namespace
/// digest to hex once.
fn object_block_keys(keys: &[ObjectKey]) -> Vec<BlockKey> {
    let Some(first) = keys.first() else {
        return Vec::new();
    };
    let first_ns = first.namespace;
    let first_hex = hex(&first_ns);
    let mut extra: HashMap<[u8; 32], String> = HashMap::new();
    keys.iter()
        .map(|k| {
            let namespace = if k.namespace == first_ns {
                first_hex.clone()
            } else {
                extra
                    .entry(k.namespace)
                    .or_insert_with(|| hex(&k.namespace))
                    .clone()
            };
            BlockKey::new(namespace, k.prefix.to_vec())
        })
        .collect()
}

/// A contiguous sequence starting at page zero of one registered namespace.
#[derive(Debug)]
pub struct RefreshKeyGroup {
    namespace: [u8; 32],
    pub(crate) keys: Vec<BlockKey>,
    pub(crate) block_tokens: u32,
}

impl RefreshKeyGroup {
    pub fn new(
        namespace: [u8; 32],
        keys: Vec<Vec<u8>>,
        block_tokens: u32,
    ) -> Result<Self, EngineError> {
        if block_tokens == 0 || keys.iter().any(|k| k.len() != 32) {
            return Err(EngineError::InvalidArgument(
                "refresh groups require positive block_tokens and 32-byte keys".into(),
            ));
        }
        let name = hex(&namespace);
        Ok(Self {
            namespace,
            keys: keys
                .into_iter()
                .map(|k| BlockKey::new(name.clone(), k))
                .collect(),
            block_tokens,
        })
    }
}

/// A recovery point in a refresh hint. Each range refers to the member table.
#[derive(Debug)]
pub struct RefreshCandidate {
    pub ranges: Vec<Range<usize>>,
    pub prefix_end: usize,
    pub keep_group: Option<u32>,
}

#[derive(Debug)]
pub struct RefreshPlan {
    pub prefix_groups: Vec<RefreshKeyGroup>,
    pub member_groups: Vec<RefreshKeyGroup>,
    pub candidates: Vec<RefreshCandidate>,
    /// Number of leading member ranges to touch before the prefix segment.
    pub prefix_position: usize,
    pub demote: bool,
}

/// One `(offset, len)` pair inside a region, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub offset: u64,
    pub len: u64,
}

impl Span {
    /// Wire size of one `ObjectSpans.span` element.
    const WIRE_BYTES: usize = 16;

    /// Decode one element: `offset u64 LE` then `len u64 LE`, exactly 16 bytes.
    pub fn decode(raw: &[u8]) -> Result<Self, String> {
        let words: &[u8; Self::WIRE_BYTES] = raw.try_into().map_err(|_| {
            format!(
                "span element is {} bytes, expected {}",
                raw.len(),
                Self::WIRE_BYTES
            )
        })?;
        let (offset, len) = words.split_at(8);
        Ok(Self {
            offset: u64::from_le_bytes(offset.try_into().expect("8-byte half")),
            len: u64::from_le_bytes(len.try_into().expect("8-byte half")),
        })
    }
}

/// Where one object sits in a device's region: spans over every layer of its
/// namespace, in `layer_names` order.
#[derive(Debug, Clone)]
pub struct ObjectSpans {
    pub key: ObjectKey,
    pub region: u32,
    pub spans: Vec<Span>,
}

/// One namespace; every device of an instance registers the same.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamespaceMeta {
    pub namespace: [u8; 32],
    pub layer_names: Vec<String>,
    /// Bytes of one slot: one group's part of one layer.
    pub slice_bytes: u64,
    pub num_groups: u32,
    /// Loads per object; a lease is released after this many.
    pub world_size: u32,
    pub interleave_token: u64,
}

/// What one device does in one namespace: the group it loads, and whether it
/// saves that group.
#[derive(Debug, Clone)]
pub struct NamespaceRole {
    pub meta: NamespaceMeta,
    pub group: u32,
    pub save: bool,
}

#[derive(Debug)]
pub enum ObjectQueryStatus {
    /// Missing objects are being fetched; ask again with the same query id.
    /// A prefix query reports the leading keys its fetch should end with,
    /// from the poll that finds the fetch planned.
    Loading { planned: Option<usize> },
    /// A lease covers the leading prefix or one complete recovery point.
    Ready {
        hits: usize,
        lease: Option<QueryLeaseId>,
        hit_positions: Vec<u32>,
    },
}

/// The slot layout of a namespace: one slot per `(group, layer)`.
#[derive(Debug)]
struct Shape {
    world_size: u32,
    layers: usize,
    slice_bytes: u64,
    groups: u32,
}

impl Shape {
    fn new(meta: &NamespaceMeta) -> Result<Self, String> {
        if meta.world_size == 0 {
            return Err("world_size is 0".into());
        }
        if meta.layer_names.is_empty() {
            return Err("no layers".into());
        }
        if meta.slice_bytes == 0 || meta.num_groups == 0 {
            return Err("slice_bytes and num_groups must be positive".into());
        }
        let layers = meta.layer_names.len();
        (layers as u64)
            .checked_mul(meta.slice_bytes)
            .and_then(|_| layers.checked_mul(meta.num_groups as usize))
            .ok_or("layers x slice_bytes or layers x num_groups overflows")?;
        Ok(Self {
            world_size: meta.world_size,
            layers,
            slice_bytes: meta.slice_bytes,
            groups: meta.num_groups,
        })
    }

    fn total_slots(&self) -> usize {
        self.groups as usize * self.layers
    }

    fn slot(&self, layer: usize, group: u32) -> usize {
        layer * self.groups as usize + group as usize
    }

    /// Bytes one device saves or loads of an object.
    fn object_bytes(&self) -> u64 {
        self.layers as u64 * self.slice_bytes
    }

    /// Pinned base and allocation of `group`'s slot in each layer of `block`.
    fn read_slots(
        &self,
        group: u32,
        block: &SealedBlock,
    ) -> Result<Vec<(MappedPinnedPtr, usize)>, String> {
        if block.slots().len() != self.total_slots() {
            return Err(format!(
                "object has {} slots, its namespace {}",
                block.slots().len(),
                self.total_slots()
            ));
        }
        (0..self.layers)
            .map(|l| {
                let raw = &block.slots()[self.slot(l, group)];
                // Slots may be longer: SSD padding.
                match (
                    raw.segment_mapped_ptr(0),
                    raw.segment_allocation_id(0),
                    raw.segment_size(0),
                ) {
                    (Some(at), Some(alloc), Some(n)) if n as u64 >= self.slice_bytes => {
                        Ok((at, alloc))
                    }
                    _ => Err(format!(
                        "slot of layer {l} is shorter than {}",
                        self.slice_bytes
                    )),
                }
            })
            .collect()
    }
}

/// One span placed in its layer's slot.
#[derive(Debug, PartialEq, Eq)]
struct Piece {
    layer: usize,
    slot_offset: u64,
    region_offset: u64,
    len: u64,
}

/// Place the spans of `o` in their layers: they lie inside a region of
/// `region_size` bytes, none crosses a layer, and together they fill every
/// layer.
fn pieces(
    o: &ObjectSpans,
    region_size: Option<u64>,
    shape: &Shape,
) -> Result<Vec<Piece>, EngineError> {
    let bad = |why: String| EngineError::InvalidArgument(format!("object {:?}: {why}", o.key));
    let Some(size) = region_size else {
        return Err(bad(format!("unknown region {}", o.region)));
    };
    let slice = shape.slice_bytes;
    let mut out = Vec::with_capacity(o.spans.len());
    let mut at = 0u64;
    for s in o.spans.iter().filter(|s| s.len > 0) {
        if !s.offset.checked_add(s.len).is_some_and(|end| end <= size) {
            return Err(bad(format!(
                "span {s:?} is out of region {} of {size} bytes",
                o.region
            )));
        }
        let (layer, slot_offset) = (at / slice, at % slice);
        if layer >= shape.layers as u64 {
            return Err(bad(format!(
                "spans cover more than {} layers x {slice}",
                shape.layers
            )));
        }
        if s.len > slice - slot_offset {
            return Err(bad(format!(
                "span {s:?} crosses layer {layer} at {slot_offset} of {slice}"
            )));
        }
        out.push(Piece {
            layer: layer as usize,
            slot_offset,
            region_offset: s.offset,
            len: s.len,
        });
        at += s.len;
    }
    if at != shape.object_bytes() {
        return Err(bad(format!(
            "spans cover {at} bytes, expected {} layers x {slice}",
            shape.layers
        )));
    }
    Ok(out)
}

/// A device's IPC-opened regions; closed when the device and its last
/// queued copy drop them.
struct Regions {
    ctx: Arc<CudaContext>,
    list: Vec<(sys::CUdeviceptr, u64)>,
}

impl Drop for Regions {
    fn drop(&mut self) {
        if let Err(e) = self.ctx.bind_to_thread() {
            warn!(
                "objects: leaking {} IPC regions, cannot bind context: {e:?}",
                self.list.len()
            );
            return;
        }
        for &(ptr, _) in &self.list {
            // SAFETY: `ptr` came from cuIpcOpenMemHandle in this context and is closed once.
            let r = unsafe { sys::cuIpcCloseMemHandle(ptr) };
            if r != sys::cudaError_enum::CUDA_SUCCESS {
                warn!("objects: cuIpcCloseMemHandle failed: {r:?}");
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Direction {
    Save,
    Load,
}

/// A copy stream of one device and the backend it registered with.
struct Lane {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    backend: Box<dyn TransferBackend>,
}

enum ObjectTransferError {
    Drained(EngineError),
    Unconfirmed(EngineError),
}

fn poisoned_object_worker_error(dir: Direction, device_id: i32) -> EngineError {
    EngineError::Storage(format!(
        "object {dir:?} worker for device {device_id} is poisoned after an unconfirmed GPU transfer failure"
    ))
}

fn classify_object_submit_error(
    err: String,
    backend: &dyn TransferBackend,
    poisoned: &AtomicBool,
) -> ObjectTransferError {
    if backend.is_poisoned() {
        poisoned.store(true, Ordering::Release);
    }
    let err = EngineError::Storage(format!("object copy: {err}"));
    if backend.last_error_unconfirmed() {
        ObjectTransferError::Unconfirmed(err)
    } else {
        ObjectTransferError::Drained(err)
    }
}

fn settle_object_keep(
    keep: Box<dyn Send>,
    outcome: Result<(), ObjectTransferError>,
    poisoned: &AtomicBool,
    quarantine: impl FnOnce(Box<dyn Send>),
) -> Result<(), EngineError> {
    match outcome {
        Ok(()) => {
            drop(keep);
            Ok(())
        }
        Err(ObjectTransferError::Drained(err)) => {
            drop(keep);
            Err(err)
        }
        Err(ObjectTransferError::Unconfirmed(err)) => {
            poisoned.store(true, Ordering::Release);
            quarantine(keep);
            Err(err)
        }
    }
}

impl Lane {
    fn new(ctx: &Arc<CudaContext>, mode: TransferMode) -> Result<Self, EngineError> {
        ctx.bind_to_thread()
            .map_err(|e| EngineError::CudaInit(format!("{e:?}")))?;
        let stream = ctx
            .new_stream()
            .map_err(|e| EngineError::CudaInit(format!("{e:?}")))?;
        Ok(Self {
            ctx: Arc::clone(ctx),
            stream,
            backend: build_backend(mode, ctx)?,
        })
    }

    fn transfer(
        &self,
        copies: &[CopyDesc],
        dir: Direction,
        poisoned: &AtomicBool,
    ) -> Result<(), ObjectTransferError> {
        if copies.is_empty() {
            return Ok(());
        }
        let failed = |e: String| EngineError::Storage(format!("object copy: {e}"));
        self.ctx
            .bind_to_thread()
            .map_err(|e| ObjectTransferError::Drained(failed(format!("{e:?}"))))?;
        let submit = match dir {
            Direction::Save => self.backend.d2h(copies, &self.stream),
            Direction::Load => self.backend.h2d(copies, &self.stream),
        };
        if let Err(err) = submit {
            return Err(classify_object_submit_error(
                err,
                self.backend.as_ref(),
                poisoned,
            ));
        }
        self.stream
            .synchronize()
            .map_err(|e| ObjectTransferError::Unconfirmed(failed(format!("{e:?}"))))
    }
}

struct CopyJob {
    copies: Vec<CopyDesc>,
    /// Pinned memory the copies touch, kept alive until they finish.
    keep: Box<dyn Send>,
    bytes: u64,
    done: LoadCompletion,
}

/// Run a device's copies of one direction in order until the device is
/// dropped. Records load metrics as the KV load worker does; saves record
/// theirs on the RPC path.
fn copy_worker(
    lane: Lane,
    device_id: i32,
    dir: Direction,
    mut jobs: mpsc::UnboundedReceiver<CopyJob>,
    poisoned: Arc<AtomicBool>,
) {
    while let Some(job) = jobs.blocking_recv() {
        let start = Instant::now();
        let outcome = if poisoned.load(Ordering::Acquire) {
            Err(ObjectTransferError::Drained(poisoned_object_worker_error(
                dir, device_id,
            )))
        } else {
            lane.transfer(&job.copies, dir, &poisoned)
        };
        let unconfirmed = matches!(outcome, Err(ObjectTransferError::Unconfirmed(_)));
        let result = settle_object_keep(job.keep, outcome, &poisoned, quarantine_buffer);
        let elapsed = start.elapsed();
        if dir == Direction::Load {
            let m = core_metrics();
            match &result {
                Ok(()) if job.bytes > 0 => {
                    m.load_bytes.add(job.bytes, &[]);
                    m.load_duration_seconds.record(elapsed.as_secs_f64(), &[]);
                }
                Ok(()) => {}
                Err(e) => {
                    error!(
                        "Object load task failed: device={device_id} unconfirmed={unconfirmed} error={e:?}"
                    );
                    m.load_failures.add(1, &[]);
                }
            }
        }
        debug!(
            "Object copy completed: device={device_id} dir={dir:?} copies={} bytes={} elapsed_ms={:.2}",
            job.copies.len(),
            job.bytes,
            elapsed.as_secs_f64() * 1000.0,
        );
        match result {
            Ok(()) => job.done.signal(Ok(())),
            Err(e) if dir == Direction::Load && unconfirmed => job.done.signal_fatal(e),
            Err(e) => job.done.signal(Err(e)),
        }
    }
    info!("Object {dir:?} worker shutting down: device={device_id}");
}

/// What a device does in one namespace.
struct Role {
    shape: Arc<Shape>,
    group: u32,
    save: bool,
}

/// One registered device: its roles, its regions and a save and a load
/// worker, each pinned to the GPU's node with its own stream, so a load never
/// queues behind a save.
pub(crate) struct Device {
    device_id: i32,
    roles: HashMap<[u8; 32], Role>,
    regions: Arc<Regions>,
    /// The GPU's NUMA node; saves allocate there.
    numa: NumaNode,
    save: mpsc::UnboundedSender<CopyJob>,
    load: mpsc::UnboundedSender<CopyJob>,
    save_poisoned: Arc<AtomicBool>,
    load_poisoned: Arc<AtomicBool>,
}

impl Device {
    fn check_healthy(&self, dir: Direction) -> Result<(), EngineError> {
        let flag = match dir {
            Direction::Save => &self.save_poisoned,
            Direction::Load => &self.load_poisoned,
        };
        if flag.load(Ordering::Acquire) {
            return Err(poisoned_object_worker_error(dir, self.device_id));
        }
        Ok(())
    }
    fn role(&self, namespace: &[u8; 32]) -> Result<&Role, EngineError> {
        self.roles.get(namespace).ok_or_else(|| {
            EngineError::InvalidArgument(format!(
                "namespace {} is not registered on this device",
                hex(&namespace[..8])
            ))
        })
    }

    fn region_size(&self, region: u32) -> Option<u64> {
        self.regions.list.get(region as usize).map(|r| r.1)
    }

    /// The copy of `p` of an object in `region` to or from pinned memory at
    /// `slot` of allocation `alloc`.
    fn copy(&self, region: u32, p: &Piece, slot: MappedPinnedPtr, alloc: usize) -> CopyDesc {
        let at = slot.add(p.slot_offset as usize);
        CopyDesc {
            device: self.regions.list[region as usize].0 + p.region_offset,
            host: at.host().as_ptr(),
            host_device: at.device().as_ptr() as u64,
            size: p.len as usize,
            device_allocation: region as usize,
            host_allocation: alloc,
        }
    }

    fn submit(&self, dir: Direction, job: CopyJob) -> Result<(), EngineError> {
        self.check_healthy(dir)?;
        // A queued copy keeps the regions mapped; unregistering an idle
        // device closes them before it returns.
        let job = CopyJob {
            keep: Box::new((job.keep, Arc::clone(&self.regions))),
            ..job
        };
        let worker = match dir {
            Direction::Save => &self.save,
            Direction::Load => &self.load,
        };
        worker
            .send(job)
            .map_err(|_| EngineError::Storage("object copy worker exited".into()))
    }
}

struct Namespace {
    meta: NamespaceMeta,
    shape: Arc<Shape>,
}

/// The namespaces and devices of one instance.
#[derive(Default)]
pub(crate) struct ObjectInstance {
    namespaces: HashMap<[u8; 32], Namespace>,
    devices: HashMap<i32, Arc<Device>>,
    /// The device saving each `(namespace, group)`.
    savers: HashMap<([u8; 32], u32), i32>,
}

impl ObjectInstance {
    fn shape(&self, namespace: &[u8; 32]) -> Result<Arc<Shape>, EngineError> {
        self.namespaces
            .get(namespace)
            .map(|n| Arc::clone(&n.shape))
            .ok_or_else(|| {
                EngineError::InvalidArgument(format!(
                    "namespace {} is not registered",
                    hex(&namespace[..8])
                ))
            })
    }

    /// Device `device_id` with `roles` may join: the device is new, the
    /// namespaces other devices registered match, and no group it saves has
    /// a saver yet.
    fn check_join(
        &self,
        device_id: i32,
        roles: &HashMap<[u8; 32], (Namespace, u32, bool)>,
    ) -> Result<(), EngineError> {
        if self.devices.contains_key(&device_id) {
            return Err(EngineError::InvalidArgument(format!(
                "device {device_id} is already registered"
            )));
        }
        for (ns, (n, group, save)) in roles {
            if self
                .namespaces
                .get(ns)
                .is_some_and(|known| known.meta != n.meta)
            {
                return Err(EngineError::InvalidArgument(format!(
                    "namespace {} differs from what another device registered",
                    hex(&ns[..8])
                )));
            }
            if let Some(d) = self.savers.get(&(*ns, *group)).filter(|_| *save) {
                return Err(EngineError::InvalidArgument(format!(
                    "group {group} of namespace {} already has saver device {d}",
                    hex(&ns[..8])
                )));
            }
        }
        Ok(())
    }
}

/// Registered RPC V2 instances; objects live in the block store.
#[derive(Default)]
pub(crate) struct ObjectStore {
    instances: Mutex<HashMap<String, ObjectInstance>>,
}

impl ObjectStore {
    pub(crate) fn has_instances(&self) -> bool {
        !self.instances.lock().is_empty()
    }

    /// Take `instance` out; dropping it closes its regions once no copy
    /// holds them, so callers drop it outside locks.
    pub(crate) fn remove_instance(&self, instance: &str) -> Option<ObjectInstance> {
        self.instances.lock().remove(instance)
    }

    /// Take every instance out; as [`Self::remove_instance`].
    pub(crate) fn remove_all(&self) -> HashMap<String, ObjectInstance> {
        std::mem::take(&mut *self.instances.lock())
    }

    /// Device `device_id` of `instance`.
    fn device(&self, instance: &str, device_id: i32) -> Result<Arc<Device>, EngineError> {
        let all = self.instances.lock();
        let inst = all
            .get(instance)
            .ok_or_else(|| EngineError::InstanceMissing(instance.to_string()))?;
        inst.devices
            .get(&device_id)
            .cloned()
            .ok_or_else(|| EngineError::InstanceMissing(format!("{instance} (device {device_id})")))
    }

    fn query_consumers(
        &self,
        instance: &str,
        keys: &[ObjectKey],
        prefix: bool,
    ) -> Result<usize, EngineError> {
        let instances = self.instances.lock();
        let inst = instances
            .get(instance)
            .ok_or_else(|| EngineError::InstanceMissing(instance.to_string()))?;
        let Some(first) = keys.first() else {
            return Ok(0);
        };
        let consumers = inst.shape(&first.namespace)?.world_size;
        let mut checked = HashSet::new();
        for key in &keys[1..] {
            if key.namespace == first.namespace || !checked.insert(key.namespace) {
                continue;
            }
            if prefix {
                return Err(EngineError::InvalidArgument(
                    "prefix queries require one namespace".into(),
                ));
            }
            if inst.shape(&key.namespace)?.world_size != consumers
                || inst.devices.values().any(|dev| {
                    dev.roles.contains_key(&first.namespace)
                        != dev.roles.contains_key(&key.namespace)
                })
            {
                return Err(EngineError::InvalidArgument(
                    "member namespaces have different consumers".into(),
                ));
            }
        }
        // Fail fast before minting query leases if any consumer device for
        // these namespaces has a poisoned load worker that will reject loads.
        for dev in inst.devices.values() {
            if dev.roles.contains_key(&first.namespace) {
                dev.check_healthy(Direction::Load)?;
            }
        }
        Ok(consumers as usize)
    }
}

impl PegaEngine {
    /// Register device `device_id` of `instance_id` with its `roles` and
    /// `regions` (IPC handle, size). A device registers once until its
    /// instance is unregistered or its session ends.
    pub fn register_context_v2(
        &self,
        instance_id: &str,
        device_id: i32,
        roles: Vec<NamespaceRole>,
        regions: &[(Vec<u8>, u64)],
        transfer_mode: TransferMode,
    ) -> Result<(), EngineError> {
        let mut table = HashMap::with_capacity(roles.len());
        for NamespaceRole { meta, group, save } in roles {
            let ns = meta.namespace;
            let bad = |e: String| {
                EngineError::InvalidArgument(format!("namespace {}: {e}", hex(&ns[..8])))
            };
            let shape = Shape::new(&meta).map_err(bad)?;
            if group >= shape.groups {
                return Err(bad(format!(
                    "group {group} is outside num_groups {}",
                    shape.groups
                )));
            }
            let n = Namespace {
                meta,
                shape: Arc::new(shape),
            };
            if table.insert(ns, (n, group, save)).is_some() {
                return Err(bad("listed twice".into()));
            }
        }
        // Fail before opening IPC handles; checked again on insert.
        if let Some(inst) = self.objects.instances.lock().get(instance_id) {
            inst.check_join(device_id, &table)?;
        }

        let cuda = |e: cudarc::driver::DriverError| EngineError::CudaInit(format!("{e:?}"));
        let ordinal = usize::try_from(device_id)
            .map_err(|_| EngineError::InvalidArgument(format!("device_id {device_id}")))?;
        let numa = self.gpu_numa(device_id)?;
        let ctx = CudaContext::new(ordinal).map_err(cuda)?;
        ctx.bind_to_thread().map_err(cuda)?;
        let mut opened = Regions {
            ctx: Arc::clone(&ctx),
            list: Vec::with_capacity(regions.len()),
        };
        for (i, (handle, size)) in regions.iter().enumerate() {
            let ptr =
                open_ipc(handle).map_err(|e| EngineError::CudaInit(format!("region {i}: {e}")))?;
            opened.list.push((ptr, *size));
            let mapped = mapped_size(ptr).map_err(EngineError::CudaInit)?;
            if mapped < *size {
                return Err(EngineError::InvalidArgument(format!(
                    "region {i} declares {size} bytes but maps {mapped}"
                )));
            }
        }
        let regions = Arc::new(opened);
        let spawn = |dir: Direction, name: &str| {
            let (tx, rx) = mpsc::unbounded_channel();
            let poisoned = Arc::new(AtomicBool::new(false));
            let worker_poisoned = Arc::clone(&poisoned);
            let ctx = Arc::clone(&ctx);
            let ready = spawn_pinned_worker(
                format!("gpu{device_id}-obj{name}"),
                numa,
                move || Lane::new(&ctx, transfer_mode),
                move |lane| copy_worker(lane, device_id, dir, rx, worker_poisoned),
            )?;
            wait_worker_ready(&format!("object {name}"), device_id, ready)?;
            Ok::<_, EngineError>((tx, poisoned))
        };
        let (save, save_poisoned) = spawn(Direction::Save, "save")?;
        let (load, load_poisoned) = spawn(Direction::Load, "load")?;
        let region_count = regions.list.len();
        let namespace_count = table.len();
        let roles = table
            .iter()
            .map(|(ns, (n, group, save))| {
                let role = Role {
                    shape: Arc::clone(&n.shape),
                    group: *group,
                    save: *save,
                };
                (*ns, role)
            })
            .collect();
        let device = Arc::new(Device {
            device_id,
            roles,
            regions,
            numa,
            save,
            load,
            save_poisoned,
            load_poisoned,
        });
        {
            // Under the instances lock, as unregistering checks for object
            // instances and clears `has_instance` there.
            let _instances = self
                .instances
                .write()
                .expect("instances write lock poisoned");
            let mut all = self.objects.instances.lock();
            let inst = all.entry(instance_id.to_string()).or_default();
            inst.check_join(device_id, &table)?;
            inst.devices.insert(device_id, device);
            for (ns, (n, group, save)) in table {
                if save {
                    inst.savers.insert((ns, group), device_id);
                }
                inst.namespaces.entry(ns).or_insert(n);
            }
            self.storage.set_has_instance(true);
        }
        info!(
            "Registered context v2: instance={instance_id} device={device_id} \
             namespaces={namespace_count} regions={region_count} numa={numa} mode={transfer_mode:?}"
        );
        Ok(())
    }

    /// Query a prefix or the first complete candidate.
    /// Poll a pending fetch with the same id, keys and candidates.
    pub async fn query_object(
        &self,
        instance_id: &str,
        query_id: Option<&str>,
        keys: &[ObjectKey],
        prefix_search: bool,
        columns: Vec<Vec<Range<usize>>>,
    ) -> Result<(String, ObjectQueryStatus), EngineError> {
        let query_id = query_id.map_or_else(|| uuid::Uuid::new_v4().to_string(), str::to_string);
        if prefix_search != columns.is_empty() {
            return Err(EngineError::InvalidArgument(
                "candidates are required only for membership queries".into(),
            ));
        }
        for ranges in &columns {
            if ranges
                .iter()
                .any(|r| r.start >= r.end || r.end > keys.len())
                || ranges.windows(2).any(|w| w[0].end > w[1].start)
            {
                return Err(EngineError::InvalidArgument(
                    "invalid member page range".into(),
                ));
            }
        }
        let consumers = self
            .objects
            .query_consumers(instance_id, keys, prefix_search)?;
        let keys = object_block_keys(keys);
        let tag = format!("objects:{instance_id}:{query_id}");
        let status = if prefix_search && keys.is_empty() {
            ObjectQueryStatus::Ready {
                hits: 0,
                lease: None,
                hit_positions: Vec::new(),
            }
        } else if prefix_search {
            self.query_object_prefix(instance_id, &tag, &keys, consumers)
                .await
        } else {
            self.query_object_members(instance_id, &tag, keys, columns, consumers)
                .await
        };
        Ok((query_id, status))
    }

    async fn query_object_prefix(
        &self,
        instance_id: &str,
        tag: &str,
        keys: &[BlockKey],
        consumers: usize,
    ) -> ObjectQueryStatus {
        let hashes: Vec<Vec<u8>> = keys.iter().map(|k| k.hash.clone()).collect();
        let status = self
            .storage
            .check_prefix_and_prefetch(tag, &keys[0].namespace, &hashes, false)
            .await;
        let PrefetchStatus::Ready { blocks, missing } = status else {
            return ObjectQueryStatus::Loading {
                planned: self.storage.planned_prefix(tag, keys),
            };
        };
        let metrics = core_metrics();
        metrics.cache_block_hits.add(blocks.len() as u64, &[]);
        metrics.cache_block_misses.add(missing as u64, &[]);
        let hits = blocks.len();
        let held: HashMap<BlockKey, Arc<SealedBlock>> = keys.iter().cloned().zip(blocks).collect();
        ObjectQueryStatus::Ready {
            hits,
            lease: (!held.is_empty()).then(|| {
                self.query_leases
                    .create_objects(instance_id, held, consumers)
            }),
            hit_positions: Vec::new(),
        }
    }

    async fn query_object_members(
        &self,
        instance_id: &str,
        tag: &str,
        keys: Vec<BlockKey>,
        mut columns: Vec<Vec<Range<usize>>>,
        consumers: usize,
    ) -> ObjectQueryStatus {
        // A finished fetch answers the query even when it found nothing:
        // starting another one for the same keys would loop forever.
        let (polled, fetched): (bool, HashMap<BlockKey, Arc<SealedBlock>>) =
            match self.storage.poll_members(tag).await {
                MembersPoll::Loading => return ObjectQueryStatus::Loading { planned: None },
                MembersPoll::Done(result) => {
                    // Only the blocks a backing tier brought in: most keys are
                    // candidate checkpoints the client never uses, so their
                    // resident hits and misses would skew the tier mix.
                    record_cache_tier_block_requests(0, result.rdma.len(), result.ssd.len(), 0);
                    (
                        true,
                        result
                            .rdma
                            .into_iter()
                            .chain(result.ssd)
                            .chain(result.resident)
                            .collect(),
                    )
                }
                MembersPoll::Idle => (false, HashMap::new()),
            };
        // Probe without changing LRU order. Only the winning column is touched.
        let found = self
            .storage
            .peek_blocks(&keys)
            .into_iter()
            .zip(&keys)
            .map(|(resident, key)| resident.or_else(|| fetched.get(key).cloned()))
            .collect::<Vec<_>>();
        let best = column_counts(&columns, found.iter().map(Option::is_none))
            .iter()
            .position(|&missing| missing == 0);
        let selected = best
            .map(|i| std::mem::take(&mut columns[i]))
            .unwrap_or_default();
        let indices = selected.iter().cloned().flatten();
        let selected_keys: Vec<_> = indices.clone().map(|i| keys[i].clone()).collect();
        if !polled && best != Some(0) {
            // Only a deeper point can improve on the best local answer.
            columns.truncate(best.unwrap_or(columns.len()));
            let candidates = MemberCandidates::new(keys, &found, columns);
            if self.storage.start_members(tag, candidates) {
                return ObjectQueryStatus::Loading { planned: None };
            }
        }
        let resident = self.storage.get_blocks_aligned(&selected_keys);
        let selected_count = selected_keys.len();
        let mut held = HashMap::with_capacity(selected_count);
        for ((i, key), block) in indices.zip(selected_keys).zip(resident) {
            if let Some(block) = block.or_else(|| found[i].clone()) {
                held.insert(key, block);
            }
        }
        // Unchosen columns can be resident too. These counters describe the
        // probed keys, whereas the response describes only the leased column.
        let hits = found.iter().filter(|block| block.is_some()).count();
        let metrics = core_metrics();
        metrics.cache_block_hits.add(hits as u64, &[]);
        metrics
            .cache_block_misses
            .add((found.len() - hits) as u64, &[]);
        ObjectQueryStatus::Ready {
            hits: selected_count,
            lease: (!held.is_empty()).then(|| {
                self.query_leases
                    .create_objects(instance_id, held, consumers)
            }),
            hit_positions: best.into_iter().map(|i| i as u32).collect(),
        }
    }

    /// Copy `writes` from device `device_id` of `instance_id` into pinned memory on
    /// the device's NUMA node and queue them for the insert worker, as a KV
    /// save does; returns once the copies finish. Writes to objects already
    /// cached copy nothing. An object seals once every group's saver wrote
    /// every layer; unsealed objects expire with KV inflight blocks.
    pub async fn save_objects(
        &self,
        instance_id: &str,
        device_id: i32,
        writes: &[ObjectSpans],
    ) -> Result<(), EngineError> {
        let start = Instant::now();
        let device = self.objects.device(instance_id, device_id)?;
        let mut roles = Vec::with_capacity(writes.len());
        let mut placed = Vec::with_capacity(writes.len());
        for w in writes {
            let role = device.role(&w.key.namespace)?;
            if !role.save {
                return Err(EngineError::InvalidArgument(format!(
                    "device {device_id} does not save namespace {}",
                    hex(&w.key.namespace[..8])
                )));
            }
            placed.push(pieces(w, device.region_size(w.region), &role.shape)?);
            roles.push(role);
        }
        let shapes: Vec<&Shape> = roles.iter().map(|r| &*r.shape).collect();
        let keys: Vec<BlockKey> = writes.iter().map(|w| w.key.block_key()).collect();
        let todo: Vec<usize> = self
            .storage
            .peek_blocks(&keys)
            .iter()
            .enumerate()
            .filter_map(|(i, b)| b.is_none().then_some(i))
            .collect();
        if todo.is_empty() {
            return Ok(());
        }

        // Fail fast before allocating pinned memory when the device's save
        // worker is already poisoned by an unconfirmed GPU transfer failure.
        device.check_healthy(Direction::Save)?;

        // Like KV saves: SSD-aligned slots when SSD is on, and one allocation
        // per (namespace, layer) across this save's objects unless blockwise.
        let pad = self.storage.is_ssd_enabled();
        let stride = |n: u64| {
            if pad {
                n.next_multiple_of(SSD_ALIGNMENT as u64)
            } else {
                n
            }
        };
        // TP shards use different namespace digests. Order groups by their first
        // write in the RPC, including writes already resident on this shard.
        let mut first_write = HashMap::new();
        for (i, write) in writes.iter().enumerate() {
            first_write.entry(write.key.namespace).or_insert(i);
        }
        let mut by_layer: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for &i in &todo {
            let first = first_write[&writes[i].key.namespace];
            for l in 0..shapes[i].layers {
                by_layer.entry((first, l)).or_default().push(i);
            }
        }
        let numa = Some(device.numa);
        let blockwise = self.storage.blockwise_alloc();
        let max_shard_bytes = self.storage.max_shard_allocation_bytes(numa);
        let mut keep: Vec<Arc<PinnedAllocation>> = Vec::new();
        // Pinned base and allocation of each (write, layer) slot.
        let mut slots: HashMap<(usize, usize), (MappedPinnedPtr, usize)> = HashMap::new();
        type Layers = BTreeMap<usize, RawSaveLayer>;
        let mut batches: BTreeMap<usize, (usize, Layers)> = BTreeMap::new();
        let mut padded = 0u64;
        for ((first, layer), list) in &by_layer {
            let len = shapes[list[0]].slice_bytes;
            let slot_len = stride(len);
            let max_chunk = crate::offload::max_blocks_per_contiguous_alloc(
                slot_len as usize,
                list.len(),
                blockwise,
                max_shard_bytes,
            );
            let what = format!("object layer {layer}");
            let mut offset = 0usize;
            while offset < list.len() {
                let want = (list.len() - offset).min(max_chunk);
                let (chunk, alloc) = crate::offload::allocate_contiguous_blocks(
                    &self.storage,
                    slot_len,
                    want,
                    numa,
                    &what,
                )?;
                let group = &list[offset..offset + chunk];
                for (j, &i) in group.iter().enumerate() {
                    let base = alloc.mapped_ptr().add(j * slot_len as usize);
                    if slot_len > len {
                        // SAFETY: the allocation holds `slot_len` bytes at
                        // `base`, and nothing else uses them yet. Zero the SSD
                        // padding so loads and SSD writes never see a previous
                        // user's bytes.
                        unsafe {
                            std::ptr::write_bytes(
                                base.host().as_ptr().add(len as usize),
                                0,
                                (slot_len - len) as usize,
                            );
                        }
                    }
                    slots.insert((i, *layer), (base, Arc::as_ptr(&alloc) as usize));
                    let shape = &shapes[i];
                    let saved = batches
                        .entry(*first)
                        .or_insert_with(|| (shape.total_slots(), Layers::new()))
                        .1
                        .entry(*layer)
                        .or_insert_with(|| RawSaveLayer {
                            slot_id: shape.slot(*layer, roles[i].group),
                            padded_block_size: slot_len as usize,
                            blocks: Vec::new(),
                            block_hashes: Vec::new(),
                        });
                    saved.blocks.push(RawBlock::single_segment(Segment::new(
                        base.host(),
                        slot_len as usize,
                        Arc::clone(&alloc),
                    )));
                    saved.block_hashes.push(keys[i].hash.clone());
                    padded += slot_len;
                }
                keep.push(alloc);
                offset += chunk;
            }
        }
        let mut copies = Vec::new();
        let mut bytes = 0u64;
        for &i in &todo {
            let w = &writes[i];
            for p in &placed[i] {
                let (base, alloc) = slots[&(i, p.layer)];
                copies.push(device.copy(w.region, p, base, alloc));
            }
            bytes += shapes[i].object_bytes();
        }
        let prep = start.elapsed();
        let (reply, done) = oneshot::channel();
        device.submit(
            Direction::Save,
            CopyJob {
                copies,
                keep: Box::new(keep),
                bytes,
                done: LoadCompletion::Channel(reply),
            },
        )?;
        done.await
            .map_err(|_| EngineError::Storage("object copy worker exited".into()))??;

        let metrics = core_metrics();
        metrics.save_bytes.add(padded, &[]);
        metrics
            .save_duration_seconds
            .record(start.elapsed().as_secs_f64(), &[]);
        debug!(
            "save_objects completed: instance_id={instance_id} device={device_id} objects={} \
             bytes={padded} numa={} prep_ms={:.2} total_ms={:.2}",
            todo.len(),
            device.numa,
            prep.as_secs_f64() * 1000.0,
            start.elapsed().as_secs_f64() * 1000.0,
        );
        for (first, (total_slots, layers)) in batches {
            self.storage.send_raw_insert(RawSaveBatch {
                namespace: hex(&writes[first].key.namespace),
                total_slots,
                numa_node: device.numa,
                layers: layers.into_values().collect(),
            });
        }
        Ok(())
    }

    /// Apply an advisory replacement order after previous saves have sealed.
    pub async fn refresh_prefix(
        &self,
        instance_id: &str,
        plan: &RefreshPlan,
    ) -> Result<usize, EngineError> {
        plan.validate()?;
        {
            let instances = self.objects.instances.lock();
            let inst = instances
                .get(instance_id)
                .ok_or_else(|| EngineError::InstanceMissing(instance_id.to_string()))?;
            for group in plan.prefix_groups.iter().chain(&plan.member_groups) {
                inst.shape(&group.namespace)?;
            }
        }
        self.storage.flush_write_pipeline().await;
        Ok(self.storage.refresh_prefix(plan))
    }

    /// Copy the objects `spans` name, held by `leases`, into device
    /// `device_id` of `instance_id`, as a KV load: returns once the request is
    /// checked and sets the `LoadState` at `load_state_shm` when the copies
    /// finish, or right away if checking fails. A validated request consumes
    /// each of its leases once (including when the device's load worker is
    /// poisoned or exited, so leases do not leak until TTL expiry); a request
    /// that fails validation consumes none.
    pub fn load_objects(
        &self,
        instance_id: &str,
        device_id: i32,
        spans: &[ObjectSpans],
        leases: &[QueryLeaseId],
        load_state_shm: &str,
    ) -> Result<(), EngineError> {
        crate::submit_with_load_state(load_state_shm, "load_objects", |done| {
            self.submit_object_loads(instance_id, device_id, spans, leases, done)
        })
    }

    fn submit_object_loads(
        &self,
        instance_id: &str,
        device_id: i32,
        spans: &[ObjectSpans],
        leases: &[QueryLeaseId],
        done: LoadCompletion,
    ) -> Result<(), EngineError> {
        let device = self.objects.device(instance_id, device_id)?;
        let mut placed = Vec::with_capacity(spans.len());
        for s in spans {
            let role = device.role(&s.key.namespace)?;
            placed.push((pieces(s, device.region_size(s.region), &role.shape)?, role));
        }
        let held = self
            .query_leases
            .leased_objects(instance_id, leases)
            .map_err(EngineError::InvalidArgument)?;
        let mut copies = Vec::new();
        let mut objects = Vec::with_capacity(spans.len());
        let mut bytes = 0;
        for (s, (list, role)) in spans.iter().zip(&placed) {
            let block = held.get(&s.key.block_key()).ok_or_else(|| {
                EngineError::InvalidArgument(format!("no lease of this load holds {:?}", s.key))
            })?;
            let slots = role
                .shape
                .read_slots(role.group, block)
                .map_err(|e| EngineError::InvalidArgument(format!("object {:?}: {e}", s.key)))?;
            for p in list {
                let (base, alloc) = slots[p.layer];
                copies.push(device.copy(s.region, p, base, alloc));
            }
            bytes += role.shape.object_bytes();
            objects.push(Arc::clone(block));
        }
        let submit_res = device.submit(
            Direction::Load,
            CopyJob {
                copies,
                keep: Box::new(objects),
                bytes,
                done,
            },
        );
        // Consume this consumer's share of every validated lease whether
        // submission succeeded (the CopyJob now owns the Arc<SealedBlock>) or
        // failed because the load worker is poisoned/exited (so the caller's
        // rejected load does not pin blocks until the 600s lease TTL expires).
        for lease in leases {
            self.query_leases.consume_objects(lease);
        }
        submit_res
    }
}

fn open_ipc(handle: &[u8]) -> Result<sys::CUdeviceptr, String> {
    // SAFETY: CUipcMemHandle is 64 plain bytes.
    let mut h: sys::CUipcMemHandle = unsafe { std::mem::zeroed() };
    if handle.len() != h.reserved.len() {
        return Err(format!("ipc handle has {} bytes", handle.len()));
    }
    for (d, s) in h.reserved.iter_mut().zip(handle) {
        *d = *s as std::ffi::c_char;
    }
    let mut ptr: sys::CUdeviceptr = 0;
    // SAFETY: the current thread is bound to the target context; `ptr` is an out parameter.
    let r = unsafe {
        sys::cuIpcOpenMemHandle_v2(
            &mut ptr,
            h,
            sys::CUipcMem_flags::CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS as u32,
        )
    };
    if r == sys::cudaError_enum::CUDA_SUCCESS {
        Ok(ptr)
    } else {
        Err(format!("cuIpcOpenMemHandle: {r:?}"))
    }
}

/// Bytes mapped from `ptr` to the end of its allocation.
fn mapped_size(ptr: sys::CUdeviceptr) -> Result<u64, String> {
    let (mut base, mut size): (sys::CUdeviceptr, usize) = (0, 0);
    // SAFETY: out parameters only; `ptr` is a mapped device address.
    let r = unsafe { sys::cuMemGetAddressRange_v2(&mut base, &mut size, ptr) };
    if r != sys::cudaError_enum::CUDA_SUCCESS {
        return Err(format!("cuMemGetAddressRange: {r:?}"));
    }
    Ok(base + size as u64 - ptr)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(slice_bytes: u64, num_groups: u32) -> NamespaceMeta {
        NamespaceMeta {
            namespace: [7; 32],
            layer_names: vec!["l0".into(), "l1".into()],
            slice_bytes,
            num_groups,
            world_size: 4,
            interleave_token: 0,
        }
    }

    #[test]
    fn shapes_place_groups_per_layer() {
        let gqa = Shape::new(&meta(16384, 4)).unwrap();
        assert_eq!(
            (gqa.total_slots(), gqa.slot(1, 2), gqa.object_bytes()),
            (8, 6, 32768)
        );
        for (case, m) in [
            ("zero slice", meta(0, 4)),
            ("zero groups", meta(16384, 0)),
            (
                "no layers",
                NamespaceMeta {
                    layer_names: vec![],
                    ..meta(16384, 4)
                },
            ),
            (
                "zero world",
                NamespaceMeta {
                    world_size: 0,
                    ..meta(16384, 4)
                },
            ),
        ] {
            assert!(Shape::new(&m).is_err(), "{case}");
        }
    }

    #[test]
    fn spans_fill_layers_without_crossing() {
        let shape = Shape::new(&meta(16, 4)).unwrap();
        let span = |offset, len| Span { offset, len };
        let obj = |spans: Vec<Span>| ObjectSpans {
            key: ObjectKey {
                namespace: [7; 32],
                prefix: [1; 32],
            },
            region: 0,
            spans,
        };
        let piece = |layer, slot_offset, region_offset, len| Piece {
            layer,
            slot_offset,
            region_offset,
            len,
        };
        // Layer-first K then V: two spans per layer of 8 bytes each.
        assert_eq!(
            pieces(
                &obj(vec![span(0, 8), span(100, 8), span(16, 8), span(116, 8)]),
                Some(200),
                &shape
            )
            .unwrap(),
            [
                piece(0, 0, 0, 8),
                piece(0, 8, 100, 8),
                piece(1, 0, 16, 8),
                piece(1, 8, 116, 8)
            ]
        );
        assert!(pieces(&obj(vec![span(0, 16), span(16, 16)]), Some(32), &shape).is_ok());
        for (case, o, size) in [
            ("unknown region", obj(vec![span(0, 16), span(16, 16)]), None),
            (
                "past the region",
                obj(vec![span(1, 16), span(17, 16)]),
                Some(32),
            ),
            (
                "overflow",
                obj(vec![span(u64::MAX, 2), span(0, 14), span(0, 16)]),
                Some(32),
            ),
            ("crosses a layer", obj(vec![span(0, 32)]), Some(32)),
            (
                "crosses mid-layer",
                obj(vec![span(0, 12), span(12, 20)]),
                Some(32),
            ),
            ("short", obj(vec![span(0, 16), span(16, 15)]), Some(32)),
            (
                "long",
                obj(vec![span(0, 16), span(16, 16), span(0, 1)]),
                Some(32),
            ),
        ] {
            assert!(pieces(&o, size, &shape).is_err(), "{case}");
        }
    }

    #[test]
    fn span_elements_are_16_bytes() {
        let mut raw = 5u64.to_le_bytes().to_vec();
        raw.extend(9u64.to_le_bytes());
        assert_eq!(Span::decode(&raw), Ok(Span { offset: 5, len: 9 }));
        assert!(Span::decode(&raw[..15]).is_err());
        raw.push(0);
        assert!(Span::decode(&raw).is_err());
    }

    #[test]
    fn object_block_keys_preserves_each_namespace() {
        assert!(object_block_keys(&[]).is_empty());

        let input = [
            ObjectKey {
                namespace: [0x11; 32],
                prefix: [1; 32],
            },
            ObjectKey {
                namespace: [0x22; 32],
                prefix: [2; 32],
            },
            ObjectKey {
                namespace: [0x11; 32],
                prefix: [3; 32],
            },
            ObjectKey {
                namespace: [0x33; 32],
                prefix: [4; 32],
            },
            ObjectKey {
                namespace: [0x22; 32],
                prefix: [5; 32],
            },
        ];
        let expected: Vec<_> = input.iter().map(ObjectKey::block_key).collect();
        assert_eq!(object_block_keys(&input), expected);
    }

    #[test]
    fn object_worker_quarantines_keep_only_on_unconfirmed_failure() {
        let poisoned = AtomicBool::new(false);
        let mut quarantined: Vec<Box<dyn Send>> = Vec::new();

        let drained = Arc::new(1u8);
        let res = settle_object_keep(
            Box::new(Arc::clone(&drained)),
            Err(ObjectTransferError::Drained(EngineError::Storage(
                "drained".into(),
            ))),
            &poisoned,
            |b| quarantined.push(b),
        );
        assert!(res.is_err());
        assert!(!poisoned.load(Ordering::Acquire));
        assert_eq!(Arc::strong_count(&drained), 1);
        assert!(quarantined.is_empty());

        let unconfirmed = Arc::new(2u8);
        let res = settle_object_keep(
            Box::new(Arc::clone(&unconfirmed)),
            Err(ObjectTransferError::Unconfirmed(EngineError::Storage(
                "unconfirmed".into(),
            ))),
            &poisoned,
            |b| quarantined.push(b),
        );
        assert!(res.is_err());
        assert!(poisoned.load(Ordering::Acquire));
        assert_eq!(Arc::strong_count(&unconfirmed), 2);
        assert_eq!(quarantined.len(), 1);
    }

    #[test]
    fn object_worker_drops_subsequent_rejected_batches_without_growing_quarantine() {
        use std::cell::Cell;

        struct FakePoisoningBackend {
            poisoned: Cell<bool>,
            last_unconfirmed: Cell<bool>,
        }

        impl FakePoisoningBackend {
            fn fail_submit(&self) -> String {
                if self.poisoned.get() {
                    self.last_unconfirmed.set(false);
                    "already poisoned".into()
                } else {
                    self.poisoned.set(true);
                    self.last_unconfirmed.set(true);
                    "drain failed; poisoned".into()
                }
            }
        }

        impl TransferBackend for FakePoisoningBackend {
            fn h2d(&self, _: &[CopyDesc], _: &Arc<CudaStream>) -> Result<(), String> {
                Err(self.fail_submit())
            }
            fn d2h(&self, _: &[CopyDesc], _: &Arc<CudaStream>) -> Result<(), String> {
                Err(self.fail_submit())
            }
            fn name(&self) -> &'static str {
                "fake"
            }
            fn is_poisoned(&self) -> bool {
                self.poisoned.get()
            }
            fn last_error_unconfirmed(&self) -> bool {
                self.last_unconfirmed.get()
            }
        }

        let poisoned = AtomicBool::new(false);
        let backend = FakePoisoningBackend {
            poisoned: Cell::new(false),
            last_unconfirmed: Cell::new(false),
        };
        let mut quarantined: Vec<Box<dyn Send>> = Vec::new();

        // First failing batch submits DMA and fails drain -> quarantined once.
        let failing = Arc::new(10u8);
        let err = backend.fail_submit();
        let outcome = Err(classify_object_submit_error(err, &backend, &poisoned));
        assert!(
            settle_object_keep(Box::new(Arc::clone(&failing)), outcome, &poisoned, |b| {
                quarantined.push(b);
            })
            .is_err()
        );
        assert!(poisoned.load(Ordering::Acquire));
        assert_eq!(Arc::strong_count(&failing), 2);
        assert_eq!(quarantined.len(), 1);

        // Subsequent rejected batches release their pinned memory immediately.
        for i in 0..5u8 {
            let next = Arc::new(i + 20);
            let err = backend.fail_submit();
            let outcome = Err(classify_object_submit_error(err, &backend, &poisoned));
            assert!(
                settle_object_keep(Box::new(Arc::clone(&next)), outcome, &poisoned, |b| {
                    quarantined.push(b);
                })
                .is_err()
            );
            assert_eq!(Arc::strong_count(&next), 1);
            assert_eq!(quarantined.len(), 1);
        }
    }

    #[test]
    fn poisoned_load_device_rejects_new_queries_and_consumes_inflight_leases() {
        let engine = PegaEngine::new_with_config(
            64 * 1024,
            false,
            crate::storage::StorageConfig {
                enable_numa_affinity: false,
                ..crate::storage::StorageConfig::default()
            },
        )
        .expect("engine");
        let ctx = CudaContext::new(0).expect("cuda ctx 0");
        let ns = [0xAA; 32];
        let ns_meta = NamespaceMeta {
            namespace: ns,
            layer_names: vec!["l0".into()],
            slice_bytes: 64,
            num_groups: 1,
            world_size: 2,
            interleave_token: 0,
        };
        let shape = Arc::new(Shape::new(&ns_meta).unwrap());
        let (save_tx, _save_rx) = mpsc::unbounded_channel();
        let (load_tx, mut load_rx) = mpsc::unbounded_channel();
        let load_poisoned = Arc::new(AtomicBool::new(false));
        let save_poisoned = Arc::new(AtomicBool::new(false));
        let dev0 = Arc::new(Device {
            device_id: 0,
            roles: HashMap::from([(
                ns,
                Role {
                    shape: Arc::clone(&shape),
                    group: 0,
                    save: true,
                },
            )]),
            regions: Arc::new(Regions {
                ctx: Arc::clone(&ctx),
                list: Vec::new(),
            }),
            numa: NumaNode::UNKNOWN,
            save: save_tx,
            load: load_tx,
            save_poisoned: Arc::clone(&save_poisoned),
            load_poisoned: Arc::clone(&load_poisoned),
        });
        let (save_tx1, _save_rx1) = mpsc::unbounded_channel();
        let (load_tx1, mut load_rx1) = mpsc::unbounded_channel();
        let dev1 = Arc::new(Device {
            device_id: 1,
            roles: HashMap::from([(
                ns,
                Role {
                    shape: Arc::clone(&shape),
                    group: 0,
                    save: false,
                },
            )]),
            regions: Arc::new(Regions {
                ctx,
                list: Vec::new(),
            }),
            numa: NumaNode::UNKNOWN,
            save: save_tx1,
            load: load_tx1,
            save_poisoned: Arc::new(AtomicBool::new(false)),
            load_poisoned: Arc::new(AtomicBool::new(false)),
        });
        {
            let mut instances = engine.objects.instances.lock();
            let inst = instances.entry("inst-poison".into()).or_default();
            inst.namespaces.insert(
                ns,
                Namespace {
                    meta: ns_meta,
                    shape,
                },
            );
            inst.devices.insert(0, dev0);
            inst.devices.insert(1, dev1);
        }

        let key = ObjectKey {
            namespace: ns,
            prefix: [1; 32],
        };
        // Healthy devices allow queries; save-only poisoning does not block load queries.
        assert_eq!(
            engine
                .objects
                .query_consumers("inst-poison", &[key], true)
                .expect("healthy query"),
            2
        );
        save_poisoned.store(true, Ordering::Release);
        assert_eq!(
            engine
                .objects
                .query_consumers("inst-poison", &[key], true)
                .expect("save-only poison allows query"),
            2
        );

        // Mint leases before load poisoning (simulating the in-flight race).
        let single_block = Arc::new(SealedBlock::from_slots(Vec::new()));
        let single_lease = engine.query_leases.create_objects(
            "inst-poison",
            HashMap::from([(key.block_key(), Arc::clone(&single_block))]),
            1,
        );
        let shared_block = Arc::new(SealedBlock::from_slots(Vec::new()));
        let shared_lease = engine.query_leases.create_objects(
            "inst-poison",
            HashMap::from([(key.block_key(), Arc::clone(&shared_block))]),
            2,
        );

        // Poison device 0's load worker.
        load_poisoned.store(true, Ordering::Release);

        // New queries for this namespace must now fail fast instead of minting leases.
        let err = engine
            .objects
            .query_consumers("inst-poison", &[key], true)
            .expect_err("poisoned load device must reject new queries");
        assert!(err.to_string().contains("poisoned"), "{err}");

        // Single-consumer lease rejected on device 0 must be consumed immediately
        // so its SealedBlock is not pinned until the 600s lease TTL.
        let (tx, _rx) = oneshot::channel();
        let err = engine
            .submit_object_loads(
                "inst-poison",
                0,
                &[],
                &[single_lease],
                LoadCompletion::Channel(tx),
            )
            .expect_err("poisoned load device must reject submit");
        assert!(err.to_string().contains("poisoned"), "{err}");
        assert_eq!(Arc::strong_count(&single_block), 1);
        assert!(load_rx.try_recv().is_err());

        // Two-consumer lease rejected on device 0 decrements remaining_consumers
        // from 2 to 1 so healthy device 1 still consumes and drops it cleanly.
        let (tx0, _rx0) = oneshot::channel();
        assert!(
            engine
                .submit_object_loads(
                    "inst-poison",
                    0,
                    &[],
                    &[shared_lease],
                    LoadCompletion::Channel(tx0)
                )
                .is_err()
        );
        assert_eq!(Arc::strong_count(&shared_block), 2);

        let (tx1, _rx1) = oneshot::channel();
        engine
            .submit_object_loads(
                "inst-poison",
                1,
                &[],
                &[shared_lease],
                LoadCompletion::Channel(tx1),
            )
            .expect("healthy device 1 should still consume shared lease");
        let job = load_rx1.try_recv().expect("job queued on healthy device 1");
        drop(job);
        assert_eq!(Arc::strong_count(&shared_block), 1);
    }
}
