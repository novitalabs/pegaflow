use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc as std_mpsc};

use cudarc::driver::{CudaContext, CudaStream};
use log::{debug, error, info, warn};
use logforth::diagnostic::ThreadLocalDiagnostic;
use tokio::sync::{mpsc, oneshot};

use crate::EngineError;
use crate::block::{RawBlock, SealedBlock};
use crate::layout::{BlockCopies, KVCacheLayout};
use crate::metrics::core_metrics;
use crate::sync_state::LoadState;
use crate::transfer::{CopyDesc, TransferBackend, TransferMode, quarantine_buffer};
#[cfg(not(feature = "ppu"))]
use crate::transfer::{KernelBackend, MemcpyBackend};
use pegaflow_common::{NumaNode, pin_thread_to_numa_node};

/// A task to load KV blocks from CPU to GPU for multiple layers
pub(crate) struct LoadTask {
    pub layers: Vec<LayerTransferData>,
    pub completion: LoadCompletion,
}

/// How a finished [`LoadTask`] hands its result back to the submitter.
///
/// Loads run on the GPU worker thread, so the outcome has to cross back to
/// whoever requested it. Cross-process callers (the vLLM Python worker) watch a
/// shared-memory `LoadState`; in-process Rust callers await a oneshot, the same
/// way [`SaveTask`] already replies. Exactly one of these fires when the task
/// settles.
pub(crate) enum LoadCompletion {
    /// Signal a shared-memory `LoadState` the caller polls (cross-process).
    Shm(String),
    /// Resolve a oneshot the caller awaits or polls (in-process).
    Channel(oneshot::Sender<Result<(), EngineError>>),
}

impl LoadCompletion {
    /// Deliver the task's terminal result. Consumes self so it fires once.
    pub(crate) fn signal(self, result: Result<(), EngineError>) {
        match self {
            LoadCompletion::Shm(shm) => match LoadState::attach(&shm) {
                Ok(load_state) => match result {
                    Ok(()) => load_state.set_completed(),
                    Err(_) => load_state.set_error(),
                },
                Err(e) => error!("Failed to attach to LoadState shm={shm}: {e:?}"),
            },
            LoadCompletion::Channel(reply) => {
                let _ = reply.send(result);
            }
        }
    }

    /// Deliver an unconfirmed H2D DMA failure (`LOAD_STATE_FATAL = -2`),
    /// warning cross-process callers not to reuse or recompute destination GPU
    /// blocks while in-flight DMA may still overwrite them.
    pub(crate) fn signal_fatal(self, err: EngineError) {
        match self {
            LoadCompletion::Shm(shm) => match LoadState::attach(&shm) {
                Ok(load_state) => load_state.set_fatal(),
                Err(e) => error!("Failed to attach to LoadState shm={shm}: {e:?}"),
            },
            LoadCompletion::Channel(reply) => {
                let _ = reply.send(Err(err));
            }
        }
    }
}

/// One layer in a transfer task (either direction): GPU layout plus the
/// blocks to move.
pub(crate) struct LayerTransferData {
    pub layer_name: String,
    pub layout: KVCacheLayout,
    pub blocks: Vec<TransferBlock>,
}

/// Host-side block image for a GPU transfer.
pub(crate) enum HostBlock {
    /// Save path: uniquely owned, moved through the GPU worker and returned.
    Owned(RawBlock),
    /// Load path: slot borrowed from a cached sealed block.
    Cached {
        sealed: Arc<SealedBlock>,
        slot_id: usize,
        /// Byte offset into the slot's `RawBlock` where this layer begins.
        /// Page-first reads every layer from one page slot at distinct
        /// offsets; layer-first is always 0 (the slot is the layer).
        offset: usize,
    },
}

impl HostBlock {
    pub(crate) fn raw(&self) -> &RawBlock {
        match self {
            Self::Owned(block) => block,
            Self::Cached {
                sealed, slot_id, ..
            } => sealed
                .get_slot(*slot_id)
                .expect("cached slot_id validated at construction"),
        }
    }

    /// Byte offset of this layer within its host slot (0 unless page-first).
    fn host_offset(&self) -> usize {
        match self {
            Self::Owned(_) => 0,
            Self::Cached { offset, .. } => *offset,
        }
    }
}

/// One block in a transfer: the GPU slot index and its host-side image.
/// Loads copy `block` -> GPU slot, saves copy GPU slot -> `block`.
pub(crate) struct TransferBlock {
    pub block_idx: usize,
    pub block: HostBlock,
}

/// A task to save KV blocks from GPU to CPU for multiple layers.
/// Caller pre-allocates the host blocks, worker does the GPU->CPU copy.
/// All layers are copied on the same CUDA stream with a single synchronization.
pub(crate) struct SaveTask {
    pub layers: Vec<LayerTransferData>,
    pub reply: oneshot::Sender<Result<Vec<LayerTransferData>, EngineError>>,
    #[cfg(feature = "tracing")]
    pub trace_ctx: Option<::fastrace::prelude::SpanContext>,
}

/// Per-GPU worker pool with dedicated load and save threads
pub(crate) struct GpuWorkerPool {
    device_id: i32,
    load_tx: mpsc::UnboundedSender<LoadTask>,
    save_tx: mpsc::UnboundedSender<SaveTask>,
    load_poisoned: Arc<AtomicBool>,
    save_poisoned: Arc<AtomicBool>,
}

impl GpuWorkerPool {
    /// Spawn a new worker pool for the given GPU device.
    ///
    /// Worker threads will be pinned to the specified NUMA node for optimal
    /// memory locality during D2H/H2D transfers. If `numa_node` is unknown
    /// or pinning fails, the worker will continue without NUMA affinity.
    ///
    /// `transfer_mode` selects the H2D/D2H backend the workers use for their
    /// lifetime.
    pub(crate) fn spawn(
        device_id: i32,
        numa_node: NumaNode,
        transfer_mode: TransferMode,
    ) -> Result<Self, EngineError> {
        let (load_tx, load_rx) = mpsc::unbounded_channel();
        let (save_tx, save_rx) = mpsc::unbounded_channel();
        let load_poisoned = Arc::new(AtomicBool::new(false));
        let save_poisoned = Arc::new(AtomicBool::new(false));

        let load_poisoned_worker = Arc::clone(&load_poisoned);
        let load_ready = spawn_pinned_worker(
            format!("gpu{}-load", device_id),
            numa_node,
            move || init_worker(device_id, transfer_mode),
            move |runtime| load_worker_loop(device_id, load_rx, runtime, load_poisoned_worker),
        )?;
        let save_poisoned_worker = Arc::clone(&save_poisoned);
        let save_ready = spawn_pinned_worker(
            format!("gpu{}-save", device_id),
            numa_node,
            move || init_worker(device_id, transfer_mode),
            move |runtime| save_worker_loop(device_id, save_rx, runtime, save_poisoned_worker),
        )?;

        wait_worker_ready("load", device_id, load_ready)?;
        wait_worker_ready("save", device_id, save_ready)?;

        info!(
            "GPU worker pool started: device={}, numa_node={}, transfer_mode={:?}",
            device_id, numa_node, transfer_mode
        );
        Ok(Self {
            device_id,
            load_tx,
            save_tx,
            load_poisoned,
            save_poisoned,
        })
    }

    /// Fail fast before allocating pinned buffers when the save worker is
    /// poisoned by a prior unconfirmed GPU transfer failure.
    pub(crate) fn check_save_healthy(&self) -> Result<(), EngineError> {
        if self.save_poisoned.load(Ordering::Acquire) {
            return Err(poisoned_worker_error("save", self.device_id));
        }
        Ok(())
    }

    /// Submit a load task (CPU -> GPU) - fire and forget
    pub(crate) fn submit_load(&self, task: LoadTask) -> Result<(), EngineError> {
        if self.load_poisoned.load(Ordering::Acquire) {
            return Err(poisoned_worker_error("load", self.device_id));
        }
        self.load_tx.send(task).map_err(|_| {
            EngineError::Storage(format!(
                "Load worker channel closed for device {}",
                self.device_id
            ))
        })
    }

    /// Submit a multi-layer save task (GPU -> CPU) - async, wait for completion.
    /// All layers are copied on the same CUDA stream with a single synchronization,
    /// which is significantly faster than submitting individual per-layer tasks.
    pub(crate) async fn batch_save(
        &self,
        layers: Vec<LayerTransferData>,
    ) -> Result<Vec<LayerTransferData>, EngineError> {
        self.check_save_healthy()?;
        let (reply_tx, reply_rx) = oneshot::channel();
        let task = SaveTask {
            layers,
            reply: reply_tx,
            #[cfg(feature = "tracing")]
            trace_ctx: ::fastrace::prelude::SpanContext::current_local_parent(),
        };

        self.save_tx.send(task).map_err(|_| {
            EngineError::Storage(format!(
                "Save worker channel closed for device {}",
                self.device_id
            ))
        })?;

        // Await the result (this is async, won't block tokio runtime)
        reply_rx.await.map_err(|_| {
            EngineError::Storage(format!(
                "Save worker reply channel closed for device {}",
                self.device_id
            ))
        })?
    }
}

fn poisoned_worker_error(kind: &str, device_id: i32) -> EngineError {
    EngineError::Storage(format!(
        "GPU {kind} worker for device {device_id} is poisoned after an unconfirmed GPU transfer failure"
    ))
}

struct WorkerRuntime {
    stream: Arc<CudaStream>,
    backend: Box<dyn TransferBackend>,
}

/// Spawn a worker thread pinned to `numa_node` (when valid) that runs `init`
/// and then, if it succeeded, `run` on its result. The receiver reports how
/// `init` went; pass it to [`wait_worker_ready`].
pub(crate) fn spawn_pinned_worker<R>(
    name: String,
    numa_node: NumaNode,
    init: impl FnOnce() -> Result<R, EngineError> + Send + 'static,
    run: impl FnOnce(R) + Send + 'static,
) -> Result<std_mpsc::Receiver<Result<(), EngineError>>, EngineError> {
    let (ready_tx, ready_rx) = std_mpsc::channel();
    let label = name.clone();
    let spawn_label = name.clone();
    std::thread::Builder::new()
        .name(name)
        .spawn(move || {
            // Pin thread to NUMA node before any allocations
            if numa_node.is_valid()
                && let Err(e) = pin_thread_to_numa_node(numa_node)
            {
                warn!("Failed to pin {label} to {numa_node}: {e}");
            }
            match init() {
                Ok(state) => {
                    let _ = ready_tx.send(Ok(()));
                    run(state);
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                }
            }
        })
        .map_err(|e| EngineError::CudaInit(format!("Failed to spawn {spawn_label} worker: {e}")))?;
    Ok(ready_rx)
}

pub(crate) fn wait_worker_ready(
    worker_name: &str,
    device_id: i32,
    rx: std_mpsc::Receiver<Result<(), EngineError>>,
) -> Result<(), EngineError> {
    rx.recv().map_err(|_| {
        EngineError::CudaInit(format!(
            "{worker_name} worker exited before CUDA initialization on device {device_id}"
        ))
    })?
}

/// Build the configured transfer backend for a worker. The kernel is only
/// compiled when actually selected.
pub(crate) fn build_backend(
    mode: TransferMode,
    ctx: &std::sync::Arc<CudaContext>,
) -> Result<Box<dyn TransferBackend>, EngineError> {
    #[cfg(feature = "ppu")]
    {
        crate::ppu::build_backend(mode, ctx)
    }
    #[cfg(not(feature = "ppu"))]
    match mode {
        TransferMode::Direct => Ok(Box::new(MemcpyBackend)),
        TransferMode::Kernel => {
            let kernel = KernelBackend::new(ctx)
                .map_err(|e| EngineError::CudaInit(format!("kernel backend init failed: {e}")))?;
            Ok(Box::new(kernel))
        }
    }
}

fn init_worker(device_id: i32, transfer_mode: TransferMode) -> Result<WorkerRuntime, EngineError> {
    // Initialize CUDA context for this thread
    let ctx = CudaContext::new(device_id as usize)
        .map_err(|e| EngineError::CudaInit(format!("Failed to create CUDA context: {e:?}")))?;
    let stream = ctx
        .new_stream()
        .map_err(|e| EngineError::CudaInit(format!("Failed to create CUDA stream: {e:?}")))?;

    // Set thread-local diagnostic info
    ThreadLocalDiagnostic::insert("device_id", device_id.to_string());

    let backend = build_backend(transfer_mode, &ctx)?;

    info!(
        "GPU worker initialized: device={} backend={}",
        device_id,
        backend.name()
    );

    Ok(WorkerRuntime { stream, backend })
}

/// Failure outcome of a GPU transfer task, distinguishing whether all
/// submitted GPU work has been drained before returning.
#[derive(Debug)]
enum TaskTransferError {
    Drained(EngineError),
    Unconfirmed(EngineError),
}

fn classify_backend_submit_error(
    err: String,
    backend: &dyn TransferBackend,
    poisoned: &AtomicBool,
) -> TaskTransferError {
    if backend.is_poisoned() {
        poisoned.store(true, Ordering::Release);
    }
    let err = EngineError::Storage(err);
    if backend.last_error_unconfirmed() {
        TaskTransferError::Unconfirmed(err)
    } else {
        TaskTransferError::Drained(err)
    }
}

fn settle_worker_buffers<T: Send + 'static>(
    buffers: T,
    outcome: Result<(), TaskTransferError>,
    poisoned: &AtomicBool,
    quarantine: impl FnOnce(Box<dyn Send>),
) -> Result<T, EngineError> {
    match outcome {
        Ok(()) => Ok(buffers),
        Err(TaskTransferError::Drained(err)) => Err(err),
        Err(TaskTransferError::Unconfirmed(err)) => {
            poisoned.store(true, Ordering::Release);
            quarantine(Box::new(buffers));
            Err(err)
        }
    }
}

fn sync_stream_or_drain(stream: &Arc<CudaStream>) -> Result<(), TaskTransferError> {
    let event_sync = stream
        .record_event(None)
        .map_err(|e| format!("Failed to record event: {e:?}"))
        .and_then(|event| {
            event
                .synchronize()
                .map_err(|e| format!("Failed to synchronize: {e:?}"))
        });
    if let Err(err) = event_sync {
        return match stream.synchronize() {
            Ok(()) => Err(TaskTransferError::Drained(EngineError::Storage(err))),
            Err(sync_err) => Err(TaskTransferError::Unconfirmed(EngineError::Storage(
                format!("{err}; fallback stream synchronize also failed: {sync_err:?}"),
            ))),
        };
    }
    Ok(())
}

/// Load worker thread main loop
fn load_worker_loop(
    device_id: i32,
    mut rx: mpsc::UnboundedReceiver<LoadTask>,
    runtime: WorkerRuntime,
    poisoned: Arc<AtomicBool>,
) {
    while let Some(task) = rx.blocking_recv() {
        let LoadTask { layers, completion } = task;
        let outcome = if poisoned.load(Ordering::Acquire) {
            Err(TaskTransferError::Drained(poisoned_worker_error(
                "load", device_id,
            )))
        } else {
            process_load_task(
                &layers,
                &runtime.stream,
                runtime.backend.as_ref(),
                &poisoned,
            )
        };
        let unconfirmed = matches!(outcome, Err(TaskTransferError::Unconfirmed(_)));
        let result =
            settle_worker_buffers(layers, outcome, &poisoned, quarantine_buffer).map(|_| ());

        if let Err(e) = result {
            error!("Load task failed: device={device_id} unconfirmed={unconfirmed} error={e:?}");
            core_metrics().load_failures.add(1, &[]);
            if unconfirmed {
                completion.signal_fatal(e);
            } else {
                completion.signal(Err(e));
            }
        } else {
            completion.signal(Ok(()));
        }
    }

    info!("Load worker shutting down: device={}", device_id);
}

/// Save worker thread main loop
fn save_worker_loop(
    device_id: i32,
    mut rx: mpsc::UnboundedReceiver<SaveTask>,
    runtime: WorkerRuntime,
    poisoned: Arc<AtomicBool>,
) {
    while let Some(task) = rx.blocking_recv() {
        let SaveTask {
            layers,
            reply,
            #[cfg(feature = "tracing")]
            trace_ctx,
        } = task;
        let outcome = if poisoned.load(Ordering::Acquire) {
            Err(TaskTransferError::Drained(poisoned_worker_error(
                "save", device_id,
            )))
        } else {
            process_save_task(
                &layers,
                &runtime.stream,
                runtime.backend.as_ref(),
                &poisoned,
                #[cfg(feature = "tracing")]
                trace_ctx,
            )
        };
        let result = settle_worker_buffers(layers, outcome, &poisoned, quarantine_buffer);
        let _ = reply.send(result);
    }

    info!("Save worker shutting down: device={}", device_id);
}

/// Build one `CopyDesc` per GPU segment of every block across all layers,
/// pairing device ranges from the layout with the host segments of each
/// block's `RawBlock`. Direction-agnostic: load and save submit the same
/// descriptors to `h2d`/`d2h` respectively.
///
/// Returns `(copies, total_bytes)`.
fn build_copy_descs(layers: &[LayerTransferData]) -> Result<(Vec<CopyDesc>, usize), EngineError> {
    let mut copies: Vec<CopyDesc> = Vec::new();
    let mut total_bytes = 0usize;

    for (layer_index, layer) in layers.iter().enumerate() {
        let layer_name = &layer.layer_name;

        for block in &layer.blocks {
            let block_copies = layer
                .layout
                .block_copies(block.block_idx)
                .map_err(|e| EngineError::Storage(format!("layer {layer_name}: {e}")))?;

            // Page-first reads/writes every layer from one slot at its byte
            // offset; layer-first leaves this 0 (slot == layer).
            let host_offset = block.block.host_offset();

            match block_copies {
                BlockCopies::Split { k, v } => {
                    let raw = block.block.raw();
                    let k_ptr = raw.segment_mapped_ptr(0).unwrap().add(host_offset);
                    // SAFETY: For a contiguous host block (segment 1 absent), the
                    // allocation is 2 * segment size, so k + k.bytes is in bounds.
                    let v_ptr = raw
                        .segment_mapped_ptr(1)
                        .map(|p| p.add(host_offset))
                        .unwrap_or_else(|| k_ptr.add(k.bytes));

                    copies.push(CopyDesc {
                        device: k.addr,
                        host: k_ptr.host().as_ptr(),
                        host_device: k_ptr.device().as_ptr() as u64,
                        size: k.bytes,
                        device_allocation: layer_index,
                        host_allocation: raw.segment_allocation_id(0).unwrap(),
                    });
                    copies.push(CopyDesc {
                        device: v.addr,
                        host: v_ptr.host().as_ptr(),
                        host_device: v_ptr.device().as_ptr() as u64,
                        size: v.bytes,
                        device_allocation: layer_index,
                        host_allocation: raw
                            .segment_allocation_id(1)
                            .unwrap_or_else(|| raw.segment_allocation_id(0).unwrap()),
                    });
                    total_bytes += k.bytes + v.bytes;
                }
                BlockCopies::Contiguous(c) => {
                    let ptr = block
                        .block
                        .raw()
                        .segment_mapped_ptr(0)
                        .unwrap()
                        .add(host_offset);
                    copies.push(CopyDesc {
                        device: c.addr,
                        host: ptr.host().as_ptr(),
                        host_device: ptr.device().as_ptr() as u64,
                        size: c.bytes,
                        device_allocation: layer_index,
                        host_allocation: block.block.raw().segment_allocation_id(0).unwrap(),
                    });
                    total_bytes += c.bytes;
                }
            }
        }
    }

    Ok((copies, total_bytes))
}

/// Process a load task: copy blocks from CPU pinned memory to GPU for multiple
/// layers. All layers and segments are collected into one descriptor batch,
/// handed to a single backend (memcpy or kernel), then synchronized once.
fn process_load_task(
    layers: &[LayerTransferData],
    stream: &Arc<CudaStream>,
    backend: &dyn TransferBackend,
    poisoned: &AtomicBool,
) -> Result<(), TaskTransferError> {
    trace_root!("gpu.load_task", _root);
    let start = std::time::Instant::now();
    // Use the first layer's block count as the physical block count (all layers have the same)
    let total_blocks = layers.first().map(|l| l.blocks.len()).unwrap_or(0);
    let metrics = core_metrics();

    let (copies, total_bytes) = build_copy_descs(layers).map_err(TaskTransferError::Drained)?;

    if let Err(err) = backend.h2d(&copies, stream) {
        return Err(classify_backend_submit_error(err, backend, poisoned));
    }

    sync_stream_or_drain(stream)?;

    let elapsed = start.elapsed();
    let bandwidth_gbps = if elapsed.as_secs_f64() > 0.0 {
        (total_bytes as f64 / 1e9) / elapsed.as_secs_f64()
    } else {
        0.0
    };

    if total_blocks > 0 {
        metrics.load_bytes.add(total_bytes as u64, &[]);
        metrics
            .load_duration_seconds
            .record(elapsed.as_secs_f64(), &[]);
    }

    debug!(
        "Load task completed: layers={} blocks={} copies={} bytes={} elapsed_ms={:.2} bandwidth_gbps={:.2} backend={}",
        layers.len(),
        total_blocks,
        copies.len(),
        total_bytes,
        elapsed.as_secs_f64() * 1000.0,
        bandwidth_gbps,
        backend.name()
    );

    Ok(())
}

/// Process a save task: copy blocks from GPU to CPU pinned memory. All layers
/// and segments are collected into one descriptor batch, handed to a single
/// backend, then synchronized once.
fn process_save_task(
    layers: &[LayerTransferData],
    stream: &Arc<CudaStream>,
    backend: &dyn TransferBackend,
    poisoned: &AtomicBool,
    #[cfg(feature = "tracing")] trace_ctx: Option<::fastrace::prelude::SpanContext>,
) -> Result<(), TaskTransferError> {
    trace_child!("gpu.save_task", trace_ctx);
    let start = std::time::Instant::now();
    let total_blocks: usize = layers.iter().map(|l| l.blocks.len()).sum();

    let (copies, total_bytes) = build_copy_descs(layers).map_err(TaskTransferError::Drained)?;

    if let Err(err) = backend.d2h(&copies, stream) {
        return Err(classify_backend_submit_error(err, backend, poisoned));
    }

    sync_stream_or_drain(stream)?;

    let elapsed = start.elapsed();
    let bandwidth_gbps = if elapsed.as_secs_f64() > 0.0 {
        (total_bytes as f64 / 1e9) / elapsed.as_secs_f64()
    } else {
        0.0
    };

    debug!(
        "Save task completed: layers={} blocks={} copies={} bytes={} elapsed_ms={:.2} bandwidth_gbps={:.2} backend={}",
        layers.len(),
        total_blocks,
        copies.len(),
        total_bytes,
        elapsed.as_secs_f64() * 1000.0,
        bandwidth_gbps,
        backend.name()
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    struct FakePoisoningBackend {
        poisoned: Cell<bool>,
        last_unconfirmed: Cell<bool>,
    }

    impl FakePoisoningBackend {
        fn new() -> Self {
            Self {
                poisoned: Cell::new(false),
                last_unconfirmed: Cell::new(false),
            }
        }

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

    #[test]
    fn worker_quarantines_only_failing_batch_not_subsequent_rejections() {
        use crate::pinned_pool::PinnedAllocator;
        use std::num::NonZeroU64;

        let allocator = PinnedAllocator::new_global(64 * 1024, 1, false, false, None);
        let size = NonZeroU64::new(4096).unwrap();
        let poisoned = AtomicBool::new(false);
        let backend = FakePoisoningBackend::new();
        let mut quarantined: Vec<Box<dyn Send>> = Vec::new();

        // First call fails with unconfirmed DMA -> poisoned, buffer quarantined.
        let first_buf = allocator
            .allocate(size, NumaNode::UNKNOWN)
            .expect("first alloc");
        let err = backend.fail_submit();
        let outcome = Err(classify_backend_submit_error(err, &backend, &poisoned));
        let res = settle_worker_buffers(first_buf, outcome, &poisoned, |b| quarantined.push(b));
        assert!(res.is_err());
        assert!(poisoned.load(Ordering::Acquire));
        assert_eq!(quarantined.len(), 1);
        let used_after_first_quarantine = allocator.usage().0;
        assert!(used_after_first_quarantine >= 4096);

        // Subsequent queued/rejected tasks must drop their buffers normally so
        // repeated rejections never grow pinned-pool occupancy.
        for _ in 0..8 {
            let next_buf = allocator
                .allocate(size, NumaNode::UNKNOWN)
                .expect("subsequent alloc");
            let err = backend.fail_submit();
            let outcome = Err(classify_backend_submit_error(err, &backend, &poisoned));
            let res = settle_worker_buffers(next_buf, outcome, &poisoned, |b| quarantined.push(b));
            assert!(res.is_err());
            assert_eq!(quarantined.len(), 1);
            assert_eq!(allocator.usage().0, used_after_first_quarantine);
        }
    }

    #[test]
    fn worker_quarantines_buffers_only_on_unconfirmed_failure() {
        let poisoned = AtomicBool::new(false);
        let mut quarantined: Vec<Box<dyn Send>> = Vec::new();

        // Drained error drops the buffer normally so it can be reused.
        let drained_buf = Arc::new(1u8);
        let res = settle_worker_buffers(
            Arc::clone(&drained_buf),
            Err(TaskTransferError::Drained(EngineError::Storage(
                "drained".into(),
            ))),
            &poisoned,
            |b| quarantined.push(b),
        );
        assert!(res.is_err());
        assert!(!poisoned.load(Ordering::Acquire));
        assert_eq!(Arc::strong_count(&drained_buf), 1);
        assert!(quarantined.is_empty());

        // Unconfirmed error keeps the buffer quarantined out of reuse and poisons the worker.
        let unconfirmed_buf = Arc::new(2u8);
        let res = settle_worker_buffers(
            Arc::clone(&unconfirmed_buf),
            Err(TaskTransferError::Unconfirmed(EngineError::Storage(
                "unconfirmed".into(),
            ))),
            &poisoned,
            |b| quarantined.push(b),
        );
        assert!(res.is_err());
        assert!(poisoned.load(Ordering::Acquire));
        assert_eq!(Arc::strong_count(&unconfirmed_buf), 2);
        assert_eq!(quarantined.len(), 1);
    }

    #[test]
    fn load_completion_distinguishes_drained_error_and_fatal_unconfirmed_dma() {
        use crate::sync_state::{LOAD_STATE_ERROR, LOAD_STATE_FATAL, LOAD_STATE_SUCCESS};

        let drained_state = LoadState::new().expect("create drained LoadState");
        LoadCompletion::Shm(drained_state.shm_name().to_string())
            .signal(Err(EngineError::Storage("drained".into())));
        assert_eq!(drained_state.get(), LOAD_STATE_ERROR);

        let fatal_state = LoadState::new().expect("create fatal LoadState");
        LoadCompletion::Shm(fatal_state.shm_name().to_string())
            .signal_fatal(EngineError::Storage("unconfirmed".into()));
        assert_eq!(fatal_state.get(), LOAD_STATE_FATAL);

        let ok_state = LoadState::new().expect("create ok LoadState");
        LoadCompletion::Shm(ok_state.shm_name().to_string()).signal(Ok(()));
        assert_eq!(ok_state.get(), LOAD_STATE_SUCCESS);
    }
}
