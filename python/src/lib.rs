use pegaflow_common::grpc::{GRPC_CLIENT_HTTP2_KEEPALIVE_INTERVAL, GRPC_CONNECT_TIMEOUT};
use pegaflow_core::LoadState;
use pegaflow_proto::proto::engine::{
    DeviceRegion, HealthRequest, LeaseLoad, LoadBlockIds, LoadBlockTarget, LoadGroup,
    LoadObjectsRequest, LoadRequest, NamespaceMeta, NamespaceRole, ObjectKey, ObjectSpans,
    PrefixGroupKeys, QueryObjectRequest, QueryRequest, RefreshPrefixRequest,
    RegisterContextRequest, RegisterContextV2, ReleaseRequest, ResponseStatus, SaveLayer,
    SaveObjectsRequest, SaveRequest, SessionEvent, SessionRequest, ShutdownRequest, TransferMode,
    UnregisterRequest, engine_client::EngineClient, load_block_target, query_object_request,
    query_object_response, query_response,
};
use pyo3::{
    create_exception,
    exceptions::{PyException, PyRuntimeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use std::{
    future::Future,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::runtime::{Handle, Runtime};
use tonic::{
    Code, Status as GrpcStatus, Streaming,
    transport::{Channel, Endpoint},
};

#[cfg(feature = "rdma")]
mod pd_rdma;
#[cfg(feature = "rdma")]
mod rdma_v1;

// Custom Python exceptions for error classification
create_exception!(pegaflow, PegaFlowError, PyException);
create_exception!(pegaflow, PegaflowInternal, PegaFlowError);

static TOKIO_RUNTIME: OnceLock<Runtime> = OnceLock::new();
type PyLeaseLoad = (Vec<u8>, Vec<Vec<Option<u32>>>);
/// `((namespace, prefix), region_idx, packed spans)`; spans are `<QQ`
/// `(offset, len)` pairs back to back.
type PyObjectSpans = (PyObjectKey, u32, Vec<u8>);
type PyObjectKey = (Vec<u8>, Vec<u8>);
/// `(namespace, keys, block_tokens, window_tokens, window_start_block)` for `refresh_prefix`.
type PyPrefixGroup = (Vec<u8>, Vec<Vec<u8>>, u32, u32, Option<u32>);
/// Bounded fire-and-forget queue depth for async `refresh_prefix` hints.
const REFRESH_PREFIX_QUEUE_DEPTH: usize = 128;
/// Minimum interval between `warn!` logs emitted by the async `refresh_prefix`
/// path (drops or server rejections), preventing log floods under restart or saturation.
const REFRESH_WARN_INTERVAL: Duration = Duration::from_secs(30);

struct RateLimitedWarn {
    last_warn: Option<Instant>,
    suppressed: u64,
}

impl RateLimitedWarn {
    const fn new() -> Self {
        Self {
            last_warn: None,
            suppressed: 0,
        }
    }

    fn record_and_check(&mut self, now: Instant) -> Option<u64> {
        let should_log = match self.last_warn {
            None => true,
            Some(prev) => now.saturating_duration_since(prev) >= REFRESH_WARN_INTERVAL,
        };
        if should_log {
            let suppressed = self.suppressed;
            self.suppressed = 0;
            self.last_warn = Some(now);
            Some(suppressed)
        } else {
            self.suppressed += 1;
            None
        }
    }
}

/// Get or create the global Tokio runtime (shared across all RPC calls)
fn get_runtime() -> PyResult<&'static Runtime> {
    // First check if already initialized (fast path)
    if let Some(rt) = TOKIO_RUNTIME.get() {
        return Ok(rt);
    }

    // Try to initialize - only one thread will succeed
    let rt = Runtime::new().map_err(runtime_creation_error)?;

    // Try to set it; if another thread beat us, that's fine - use theirs
    let _ = TOKIO_RUNTIME.set(rt);

    // Return whatever is now in the cell
    TOKIO_RUNTIME
        .get()
        .ok_or_else(|| PyRuntimeError::new_err("failed to initialize Tokio runtime"))
}

fn runtime_creation_error(err: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(format!("failed to create Tokio runtime: {err}"))
}

fn transport_connect_error(endpoint: &str, err: impl std::fmt::Display) -> PyErr {
    PegaFlowError::new_err(format!(
        "failed to connect to engine server at {endpoint}: {err}"
    ))
}

fn rpc_status_error(method: &str, err: GrpcStatus) -> PyErr {
    let msg = format!("{method} RPC failed: {err}");
    match err.code() {
        Code::InvalidArgument => PyValueError::new_err(msg),
        Code::Internal => PegaflowInternal::new_err(msg),
        _ => PegaFlowError::new_err(msg),
    }
}

fn expect_status(method: &str, status: Option<ResponseStatus>) -> PyResult<ResponseStatus> {
    status.ok_or_else(|| PyRuntimeError::new_err(format!("{method} response missing status")))
}

fn status_tuple(method: &str, status: Option<ResponseStatus>) -> PyResult<(bool, String)> {
    let status = expect_status(method, status)?;
    Ok((status.ok, status.message))
}

fn transfer_mode(backend: &str) -> PyResult<TransferMode> {
    match backend {
        "direct" => Ok(TransferMode::Direct),
        "kernel" => Ok(TransferMode::Kernel),
        other => Err(PyValueError::new_err(format!(
            "unknown transfer_backend '{other}' (expected 'direct' or 'kernel')"
        ))),
    }
}

/// Raise `ValueError` on a V2 business error; V2 handlers report them in
/// `status` instead of the gRPC status.
fn check_v2_status(method: &str, status: Option<ResponseStatus>) -> PyResult<()> {
    let status = expect_status(method, status)?;
    if status.ok {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "{method} rejected: {}",
            status.message
        )))
    }
}

fn object_key((namespace, prefix): PyObjectKey) -> ObjectKey {
    ObjectKey { namespace, prefix }
}

fn object_spans(objects: Vec<PyObjectSpans>) -> PyResult<Vec<ObjectSpans>> {
    objects
        .into_iter()
        .map(|(key, region_idx, packed)| {
            if packed.len() % 16 != 0 {
                return Err(PyValueError::new_err(format!(
                    "packed spans are {} bytes, not a multiple of 16",
                    packed.len()
                )));
            }
            Ok(ObjectSpans {
                key: Some(object_key(key)),
                region_idx,
                span: packed.chunks_exact(16).map(<[u8]>::to_vec).collect(),
            })
        })
        .collect()
}

fn namespace_role(role: &Bound<'_, PyDict>) -> PyResult<NamespaceRole> {
    fn field<'py, T: FromPyObjectOwned<'py>>(role: &Bound<'py, PyDict>, name: &str) -> PyResult<T> {
        role.get_item(name)?
            .ok_or_else(|| PyValueError::new_err(format!("namespace role misses '{name}'")))?
            .extract()
            .map_err(Into::into)
    }
    let interleave_token = role
        .get_item("interleave_token")?
        .map_or(Ok(0), |v| v.extract())?;
    Ok(NamespaceRole {
        meta: Some(NamespaceMeta {
            namespace: field(role, "namespace")?,
            layer_names: field(role, "layer_names")?,
            slice_bytes: field(role, "slice_bytes")?,
            num_groups: field(role, "num_groups")?,
            world_size: field(role, "world_size")?,
            interleave_token,
        }),
        group: field(role, "group")?,
        save: field(role, "save")?,
    })
}

fn u64_to_usize(value: u64, field: &str) -> PyResult<usize> {
    usize::try_from(value)
        .map_err(|_| PyRuntimeError::new_err(format!("{field}={value} exceeds usize range")))
}

#[pyclass(frozen)]
struct QueryLoading {
    /// Object prefix queries: leading keys the running fetch should end with,
    /// set from the poll that finds the fetch planned.
    #[pyo3(get)]
    planned_hit_blocks: Option<usize>,
}

#[pymethods]
impl QueryLoading {
    #[new]
    #[pyo3(signature = (planned_hit_blocks=None))]
    fn new(planned_hit_blocks: Option<usize>) -> Self {
        Self { planned_hit_blocks }
    }

    fn __repr__(&self) -> String {
        match self.planned_hit_blocks {
            Some(blocks) => format!("QueryLoading(planned_hit_blocks={blocks})"),
            None => "QueryLoading()".to_string(),
        }
    }
}

#[derive(Clone)]
struct PyQueryLease(Vec<u8>);

impl PyQueryLease {
    fn into_proto(self) -> Vec<u8> {
        self.0
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for PyQueryLease {
    type Error = PyErr;

    fn extract(obj: pyo3::Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        let bytes: Vec<u8> = obj.extract()?;
        Ok(Self(bytes))
    }
}

impl<'py> IntoPyObject<'py> for PyQueryLease {
    type Target = pyo3::types::PyBytes;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        Ok(pyo3::types::PyBytes::new(py, &self.0))
    }
}

#[pyclass(frozen)]
struct QueryReady {
    #[pyo3(get)]
    num_hit_blocks: usize,
    lease: PyQueryLease,
    /// Membership queries (group_id > 0) only: indices into the queried
    /// block_hashes whose block is cached; lease block i corresponds to
    /// query position hit_positions[i]. V2 members return the selected column index.
    /// Empty for prefix queries.
    #[pyo3(get)]
    hit_positions: Vec<u32>,
}

#[pymethods]
impl QueryReady {
    #[new]
    #[pyo3(signature = (num_hit_blocks, lease, hit_positions=Vec::new()))]
    fn new(num_hit_blocks: usize, lease: PyQueryLease, hit_positions: Vec<u32>) -> Self {
        Self {
            num_hit_blocks,
            lease,
            hit_positions,
        }
    }

    #[getter]
    fn lease<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        self.lease.clone().into_pyobject(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "QueryReady(num_hit_blocks={}, hits={:?}, has_lease={})",
            self.num_hit_blocks,
            self.hit_positions,
            !self.lease.0.is_empty()
        )
    }
}

#[pyclass]
struct EngineRpcClient {
    endpoint: String,
    client: EngineClient<Channel>,
    rt_handle: Handle,
    /// Bounded fire-and-forget queue for async `refresh_prefix` hints.
    /// Dropped when the client is dropped so the background task exits cleanly.
    refresh_tx: tokio::sync::mpsc::Sender<RefreshPrefixRequest>,
    refresh_dropped: AtomicU64,
    refresh_drop_warn: Mutex<RateLimitedWarn>,
    /// Holds the server-streaming Session response if `start_session_watcher`
    /// was called. We never poll it — the hyper connection driver keeps the
    /// underlying HTTP/2 connection alive on its own. Keeping the Streaming
    /// alive here (instead of dropping it) is what keeps the stream open on
    /// the wire, so server-side disconnect detection only fires when this
    /// process actually dies.
    session_stream: Mutex<Option<Streaming<SessionEvent>>>,
}

impl EngineRpcClient {
    /// Execute an RPC call with shared boilerplate:
    /// - get global runtime
    /// - clone channel
    /// - create client
    /// - block_on the async closure
    fn call<F, Fut, T>(&self, py: Python<'_>, method: &'static str, f: F) -> PyResult<T>
    where
        F: FnOnce(EngineClient<Channel>) -> Fut + Send,
        Fut: Future<Output = Result<T, GrpcStatus>> + Send,
        T: Send,
    {
        let rt_handle = self.rt_handle.clone();
        let client = self.client.clone();
        py.detach(move || {
            rt_handle
                .block_on(async move { f(client).await.map_err(|e| rpc_status_error(method, e)) })
        })
    }
}

#[pymethods]
impl EngineRpcClient {
    #[new]
    #[pyo3(signature = (endpoint = None))]
    fn new(endpoint: Option<String>) -> PyResult<Self> {
        let endpoint = endpoint.unwrap_or_else(|| "http://127.0.0.1:50055".to_string());
        let rt = get_runtime()?;

        // Avoid per-RPC overhead by eager-connecting and reusing a warmed client handle.
        let endpoint_cfg = Endpoint::from_shared(endpoint.clone())
            .map_err(|err| transport_connect_error(&endpoint, err))?
            .connect_timeout(GRPC_CONNECT_TIMEOUT)
            .tcp_nodelay(true)
            .http2_keep_alive_interval(GRPC_CLIENT_HTTP2_KEEPALIVE_INTERVAL)
            .keep_alive_while_idle(true);

        let channel = rt
            .block_on(endpoint_cfg.connect())
            .map_err(|err| transport_connect_error(&endpoint, err))?;
        // Match server's 64 MiB limit to avoid Status::resource_exhausted on large payloads
        const MAX_GRPC_MESSAGE_SIZE: usize = 64 * 1024 * 1024;
        let client = EngineClient::new(channel)
            .max_decoding_message_size(MAX_GRPC_MESSAGE_SIZE)
            .max_encoding_message_size(MAX_GRPC_MESSAGE_SIZE);
        let rt_handle = rt.handle().clone();
        let (refresh_tx, mut refresh_rx) =
            tokio::sync::mpsc::channel::<RefreshPrefixRequest>(REFRESH_PREFIX_QUEUE_DEPTH);
        let mut bg_client = client.clone();
        rt_handle.spawn(async move {
            let mut err_warn = RateLimitedWarn::new();
            while let Some(req) = refresh_rx.recv().await {
                let failure = match bg_client.refresh_prefix(req).await {
                    Ok(resp) => match resp.into_inner().status {
                        Some(st) if st.ok => None,
                        Some(st) => Some(format!("rejected by server: {}", st.message)),
                        None => Some("response missing status".to_string()),
                    },
                    Err(err) => Some(format!("RPC failed: {err}")),
                };
                if let Some(msg) = failure {
                    if let Some(suppressed) = err_warn.record_and_check(Instant::now()) {
                        log::warn!(
                            "async refresh_prefix {msg} (suppressed {suppressed} earlier warnings)"
                        );
                    } else {
                        log::debug!("async refresh_prefix {msg}");
                    }
                }
            }
        });

        Ok(Self {
            endpoint,
            client,
            rt_handle,
            refresh_tx,
            refresh_dropped: AtomicU64::new(0),
            refresh_drop_warn: Mutex::new(RateLimitedWarn::new()),
            session_stream: Mutex::new(None),
        })
    }

    /// Return the configured endpoint.
    fn endpoint(&self) -> String {
        self.endpoint.clone()
    }

    /// Check if the engine server is healthy.
    ///
    /// Returns: (ok: bool, message: str)
    fn health(&self, py: Python<'_>) -> PyResult<(bool, String)> {
        self.call(py, "health", |mut c| async move {
            let resp = c.health(HealthRequest {}).await?;
            Ok(resp.into_inner())
        })
        .and_then(|r| status_tuple("health", r.status))
    }

    /// Register all KV cache layers on a GPU with a single RPC call.
    ///
    /// Workers declare only the layers that actually exist on the device; the
    /// engine derives the instance-wide layer-id space once all `world_size`
    /// workers have registered.
    ///
    /// Argument contract:
    /// - `device_id` must be non-negative.
    /// - `tp_size` and `world_size` must be non-zero.
    /// - `tp_rank` must be less than `tp_size`.
    /// - Per-layer metadata lists must have the same non-zero length.
    ///
    /// Args:
    ///     instance_id: Model instance ID
    ///     namespace: Namespace for block hash isolation
    ///     tp_rank: Tensor parallel rank of the worker
    ///     pp_rank: Pipeline parallel rank of the worker
    ///     tp_size: Total Tensor Parallel size
    ///     world_size: Total worker count (TP * PP * PCP)
    ///     device_id: CUDA device ID of the worker
    ///     layer_names: List of layer names
    ///     wrapper_bytes_list: List of serialized CUDA tensor wrappers
    ///     num_blocks_list: List of block counts per layer
    ///     bytes_per_block_list: List of block sizes per layer
    ///     kv_stride_bytes_list: List of K/V strides per layer
    ///     segments_list: List of segment counts per layer
    ///
    /// Returns: (ok: bool, message: str)
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 binding mirrors the public batch registration call shape"
    )]
    #[pyo3(signature = (instance_id, namespace, tp_rank, pp_rank, tp_size, world_size, device_id, layer_names, wrapper_bytes_list, num_blocks_list, bytes_per_block_list, kv_stride_bytes_list, segments_list, transfer_backend, page_first, layer_group_ids=None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 binding mirrors the public batch registration call shape"
    )]
    fn register_context_batch(
        &self,
        py: Python<'_>,
        instance_id: String,
        namespace: String,
        tp_rank: u32,
        pp_rank: u32,
        tp_size: u32,
        world_size: u32,
        device_id: i32,
        layer_names: Vec<String>,
        wrapper_bytes_list: Vec<Vec<u8>>,
        num_blocks_list: Vec<u64>,
        bytes_per_block_list: Vec<u64>,
        kv_stride_bytes_list: Vec<u64>,
        segments_list: Vec<u32>,
        transfer_backend: &str,
        page_first: bool,
        layer_group_ids: Option<Vec<u32>>,
    ) -> PyResult<(bool, String)> {
        let transfer_mode = transfer_mode(transfer_backend)?;
        self.call(py, "register_context_batch", |mut c| async move {
            let resp = c
                .register_context_batch(RegisterContextRequest {
                    instance_id,
                    namespace,
                    client_version: env!("CARGO_PKG_VERSION").to_string(),
                    tp_rank,
                    tp_size,
                    world_size,
                    device_id,
                    layer_names,
                    wrapper_bytes: wrapper_bytes_list,
                    num_blocks: num_blocks_list,
                    bytes_per_block: bytes_per_block_list,
                    kv_stride_bytes: kv_stride_bytes_list,
                    segments: segments_list,
                    pp_rank,
                    transfer_mode: transfer_mode as i32,
                    page_first,
                    layer_group_ids: layer_group_ids.unwrap_or_default(),
                })
                .await?;
            Ok(resp.into_inner())
        })
        .and_then(|r| status_tuple("register_context_batch", r.status))
    }

    /// Save KV blocks to the engine.
    ///
    /// Argument contract:
    /// - `device_id` must be non-negative.
    /// - Each save tuple must have matching `block_ids` and `block_hashes` lengths.
    ///
    /// Args:
    ///     instance_id: Model instance ID
    ///     tp_rank: Tensor parallel rank
    ///     pp_rank: Pipeline parallel rank
    ///     device_id: CUDA device ID
    ///     saves: List of (layer_name, block_ids, block_hashes) tuples
    ///
    /// Returns: (ok: bool, message: str)
    #[pyo3(signature = (instance_id, tp_rank, pp_rank, device_id, saves))]
    fn save(
        &self,
        py: Python<'_>,
        instance_id: String,
        tp_rank: u32,
        pp_rank: u32,
        device_id: i32,
        saves: Vec<(String, Vec<u32>, Vec<Vec<u8>>)>,
    ) -> PyResult<(bool, String)> {
        let saves = saves
            .into_iter()
            .map(|(layer_name, block_ids, block_hashes)| SaveLayer {
                layer_name,
                block_ids,
                block_hashes,
            })
            .collect();
        self.call(py, "save", |mut c| async move {
            let resp = c
                .save(SaveRequest {
                    instance_id,
                    tp_rank,
                    device_id,
                    saves,
                    pp_rank,
                })
                .await?;
            Ok(resp.into_inner())
        })
        .and_then(|r| status_tuple("save", r.status))
    }

    /// Load KV blocks from the engine.
    ///
    /// Argument contract:
    /// - `device_id` must be non-negative.
    /// - Each lease must be a query lease returned by `query_prefetch`.
    /// - Each lease's block count must match its destination block_ids count.
    ///
    /// Args:
    ///     instance_id: Model instance ID
    ///     tp_rank: Tensor parallel rank
    ///     device_id: CUDA device ID
    ///     load_state_shm: Shared memory name for load state sync
    ///     layer_groups: Cache-group ordered lists of layer names
    ///     loads: List of (lease, block_ids_by_group) pairs
    ///
    /// Returns: (ok: bool, message: str)
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 binding mirrors the connector load request shape"
    )]
    fn load(
        &self,
        py: Python<'_>,
        instance_id: String,
        tp_rank: u32,
        device_id: i32,
        load_state_shm: String,
        layer_groups: Vec<Vec<String>>,
        loads: Vec<PyLeaseLoad>,
    ) -> PyResult<(bool, String)> {
        let loads = loads
            .into_iter()
            .map(|(lease, block_ids_by_group)| LeaseLoad {
                lease,
                block_ids_by_group: block_ids_by_group
                    .into_iter()
                    .map(|targets| LoadBlockIds {
                        targets: targets
                            .into_iter()
                            .map(|block_id| LoadBlockTarget {
                                target: block_id.map(load_block_target::Target::BlockId),
                            })
                            .collect(),
                    })
                    .collect(),
            })
            .collect();
        let groups = layer_groups
            .into_iter()
            .map(|layer_names| LoadGroup { layer_names })
            .collect();
        self.call(py, "load", |mut c| async move {
            let resp = c
                .load(LoadRequest {
                    instance_id,
                    tp_rank,
                    device_id,
                    load_state_shm,
                    groups,
                    loads,
                })
                .await?;
            Ok(resp.into_inner())
        })
        .and_then(|r| status_tuple("load", r.status))
    }

    /// Query prefix cache hits with SSD prefetch support.
    ///
    /// Checks memory cache and triggers backing-store prefetch for missing blocks.
    /// Ready blocks are owned by an opaque lease.
    ///
    /// Argument contract:
    /// - `instance_id` must identify a registered model instance.
    /// - `req_id` must be non-empty and stable across retries for the same request.
    /// - `block_hashes` may be empty; an empty list returns `QueryReady(0, empty lease)`.
    ///
    /// Args:
    ///     instance_id: Model instance ID
    ///     block_hashes: List of block hashes to check
    ///     req_id: Request ID for prefetch correlation
    ///
    /// Returns:
    ///     QueryLoading while backing fetch is in progress, otherwise QueryReady.
    #[pyo3(signature = (instance_id, block_hashes, req_id, wait_for_full_prefix=false, group_id=0))]
    fn query_prefetch(
        &self,
        py: Python<'_>,
        instance_id: String,
        block_hashes: Vec<Vec<u8>>,
        req_id: String,
        wait_for_full_prefix: bool,
        group_id: u32,
    ) -> PyResult<Py<PyAny>> {
        let result = py.detach(|| {
            self.rt_handle.block_on(async {
                let mut client = self.client.clone();
                client
                    .query_prefetch(QueryRequest {
                        instance_id,
                        block_hashes,
                        req_id,
                        wait_for_full_prefix,
                        group_id,
                    })
                    .await
                    .map(|resp| resp.into_inner())
            })
        });

        let response = match result {
            Ok(response) => response,
            Err(status) if matches!(status.code(), Code::Unavailable | Code::DeadlineExceeded) => {
                return Python::attach(|py| {
                    Py::new(
                        py,
                        QueryReady {
                            num_hit_blocks: 0,
                            lease: PyQueryLease(Vec::new()),
                            hit_positions: Vec::new(),
                        },
                    )
                    .map(|obj| obj.into_any())
                });
            }
            Err(status) => return Err(rpc_status_error("query_prefetch", status)),
        };

        Python::attach(|py| match response.outcome {
            Some(query_response::Outcome::Loading(_)) => {
                Py::new(py, QueryLoading::new(None)).map(|obj| obj.into_any())
            }
            Some(query_response::Outcome::Ready(ready)) => Py::new(
                py,
                QueryReady {
                    num_hit_blocks: u64_to_usize(ready.num_hit_blocks, "num_hit_blocks")?,
                    lease: PyQueryLease(ready.lease),
                    hit_positions: ready.hit_positions,
                },
            )
            .map(|obj| obj.into_any()),
            None => Err(PyRuntimeError::new_err(
                "query_prefetch response missing outcome",
            )),
        })
    }

    /// RPC V2: register this device's namespaces and regions.
    ///
    /// Args:
    ///     instance_id: Model instance ID, shared by every device
    ///     device_id: This device's CUDA ordinal; names it in save and load
    ///     roles: One dict per namespace with keys `namespace` (32 bytes),
    ///         `layer_names`, `slice_bytes`, `num_groups`, `world_size`,
    ///         `group`, `save` and optional `interleave_token`
    ///     regions: `(ipc_handle, size, name)` per whole cuMemAlloc allocation;
    ///         span `region_idx` indexes this list
    ///     transfer_backend: "kernel" (default) or "direct"
    ///
    /// Raises:
    ///     ValueError: If the server rejects the registration.
    #[pyo3(signature = (instance_id, device_id, roles, regions, transfer_backend = "kernel"))]
    fn register_context_v2(
        &self,
        py: Python<'_>,
        instance_id: String,
        device_id: u32,
        roles: Vec<Bound<'_, PyDict>>,
        regions: Vec<(Vec<u8>, u64, String)>,
        transfer_backend: &str,
    ) -> PyResult<()> {
        let request = RegisterContextV2 {
            instance_id,
            device_id,
            roles: roles.iter().map(namespace_role).collect::<PyResult<_>>()?,
            regions: regions
                .into_iter()
                .map(|(ipc_handle, size, name)| DeviceRegion {
                    ipc_handle,
                    size,
                    name,
                })
                .collect(),
            client_version: env!("CARGO_PKG_VERSION").to_string(),
            transfer_mode: transfer_mode(transfer_backend)? as i32,
        };
        self.call(py, "register_context_v2", |mut c| async move {
            Ok(c.register_context_v2(request).await?.into_inner())
        })
        .and_then(|r| check_v2_status("register_context_v2", r.status))
    }

    /// RPC V2: copy objects from this device's HBM to the server. Returns once
    /// the copy is done; an object seals once every group's saver wrote it.
    ///
    /// Args:
    ///     instance_id: Model instance ID
    ///     device_id: This device; must save each object's namespace
    ///     writes: `((namespace, prefix), region_idx, spans)` per object, where
    ///         `spans` packs `struct.pack("<QQ", offset, len)` for every layer
    ///         in `layer_names` order, none crossing a layer
    ///
    /// Raises:
    ///     ValueError: If the server rejects the save.
    fn save_objects(
        &self,
        py: Python<'_>,
        instance_id: String,
        device_id: u32,
        writes: Vec<PyObjectSpans>,
    ) -> PyResult<()> {
        let request = SaveObjectsRequest {
            instance_id,
            device_id,
            writes: object_spans(writes)?,
        };
        self.call(py, "save_objects", |mut c| async move {
            Ok(c.save_objects(request).await?.into_inner())
        })
        .and_then(|r| check_v2_status("save_objects", r.status))
    }

    /// Query a FULL prefix or the deepest complete member column.
    #[pyo3(signature = (instance_id, keys, prefix_search, query_id = String::new(), candidates=None))]
    fn query_object(
        &self,
        py: Python<'_>,
        instance_id: String,
        keys: Vec<PyObjectKey>,
        prefix_search: bool,
        query_id: String,
        candidates: Option<Vec<Vec<(u32, u32)>>>,
    ) -> PyResult<(String, Py<PyAny>)> {
        let request = QueryObjectRequest {
            instance_id,
            keys: keys.into_iter().map(object_key).collect(),
            candidates: candidates
                .unwrap_or_default()
                .into_iter()
                .map(|ranges| query_object_request::Candidate {
                    ranges: ranges
                        .into_iter()
                        .map(|(start, end)| query_object_request::candidate::KeyRange {
                            start,
                            end,
                        })
                        .collect(),
                })
                .collect(),
            prefix_search,
            query_id,
        };
        let resp = self.call(py, "query_object", |mut c| async move {
            Ok(c.query_object(request).await?.into_inner())
        })?;
        check_v2_status("query_object", resp.status)?;
        let outcome = match resp.outcome {
            Some(query_object_response::Outcome::Loading(loading)) => {
                let planned = loading
                    .planned_hit_blocks
                    .map(|blocks| u64_to_usize(blocks, "planned_hit_blocks"))
                    .transpose()?;
                Py::new(py, QueryLoading::new(planned))?.into_any()
            }
            Some(query_object_response::Outcome::Ready(ready)) => Py::new(
                py,
                QueryReady {
                    num_hit_blocks: u64_to_usize(ready.num_hit_blocks, "num_hit_blocks")?,
                    lease: PyQueryLease(ready.lease),
                    hit_positions: ready.hit_positions,
                },
            )?
            .into_any(),
            None => {
                return Err(PyRuntimeError::new_err(
                    "query_object response missing outcome",
                ));
            }
        };
        Ok((resp.query_id, outcome))
    }

    /// RPC V2: copy leased objects into this device's HBM. Returns once the
    /// request is accepted; completion lands in the `PyLoadState`. Each lease
    /// is consumed once per call and released after `world_size` calls.
    ///
    /// Args:
    ///     instance_id: Model instance ID
    ///     device_id: This device, as registered
    ///     load_state_shm: `PyLoadState.shm_name()`
    ///     spans: Destinations, shaped like `save_objects` writes
    ///     leases: Leases from `query_object` holding every loaded key
    ///
    /// Raises:
    ///     ValueError: If the server rejects the load.
    fn load_objects(
        &self,
        py: Python<'_>,
        instance_id: String,
        device_id: u32,
        load_state_shm: String,
        spans: Vec<PyObjectSpans>,
        leases: Vec<PyQueryLease>,
    ) -> PyResult<()> {
        let request = LoadObjectsRequest {
            instance_id,
            device_id,
            load_state_shm,
            spans: object_spans(spans)?,
            lease: leases.into_iter().map(PyQueryLease::into_proto).collect(),
        };
        self.call(py, "load_objects", |mut c| async move {
            Ok(c.load_objects(request).await?.into_inner())
        })
        .and_then(|r| check_v2_status("load_objects", r.status))
    }

    /// RPC V2: refresh a finished request's prefix in-class from rightmost to
    /// leftmost and soft-demote superseded intermediate checkpoints / SWA blocks.
    ///
    /// By default (`wait=False`), enqueues onto a bounded background channel and
    /// returns immediately (fire-and-forget; drops the hint if the queue is full).
    /// Pass `wait=True` to wait synchronously for server completion (tests/benchmarks).
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 binding mirrors the RefreshPrefix request shape"
    )]
    #[pyo3(signature = (instance_id, full_groups, checkpoint_groups, window_groups, keep_step_tokens, wait = false))]
    fn refresh_prefix(
        &self,
        py: Python<'_>,
        instance_id: String,
        full_groups: Vec<PyPrefixGroup>,
        checkpoint_groups: Vec<PyPrefixGroup>,
        window_groups: Vec<PyPrefixGroup>,
        keep_step_tokens: u32,
        wait: bool,
    ) -> PyResult<()> {
        let to_proto = |groups: Vec<PyPrefixGroup>| -> Vec<PrefixGroupKeys> {
            groups
                .into_iter()
                .map(
                    |(namespace, keys, block_tokens, window_tokens, window_start_block)| {
                        PrefixGroupKeys {
                            namespace,
                            keys,
                            block_tokens,
                            window_tokens,
                            window_start_block,
                        }
                    },
                )
                .collect()
        };
        let request = RefreshPrefixRequest {
            instance_id,
            full_groups: to_proto(full_groups),
            checkpoint_groups: to_proto(checkpoint_groups),
            window_groups: to_proto(window_groups),
            keep_step_tokens,
        };
        if wait {
            return self
                .call(py, "refresh_prefix", |mut c| async move {
                    Ok(c.refresh_prefix(request).await?.into_inner())
                })
                .and_then(|r| check_v2_status("refresh_prefix", r.status));
        }
        if let Err(err) = self.refresh_tx.try_send(request) {
            let total_dropped = self.refresh_dropped.fetch_add(1, Ordering::Relaxed) + 1;
            let suppressed = self
                .refresh_drop_warn
                .lock()
                .ok()
                .and_then(|mut w| w.record_and_check(Instant::now()));
            if let Some(suppressed) = suppressed {
                log::warn!(
                    "dropping async refresh_prefix hint: {err} (total_dropped={total_dropped}, suppressed={suppressed})"
                );
            } else {
                log::debug!(
                    "dropping async refresh_prefix hint: {err} (total_dropped={total_dropped})"
                );
            }
        }
        Ok(())
    }

    /// Release a query lease.
    fn release(&self, py: Python<'_>, lease: PyQueryLease) -> PyResult<()> {
        self.call(py, "release", |mut c| async move {
            c.release(ReleaseRequest {
                lease: lease.into_proto(),
            })
            .await?;
            Ok(())
        })
    }

    /// Unregister a context/instance.
    ///
    /// Args:
    ///     instance_id: Model instance ID to unregister
    ///
    /// Returns: (ok: bool, message: str)
    fn unregister_context(&self, py: Python<'_>, instance_id: String) -> PyResult<(bool, String)> {
        self.call(py, "unregister_context", |mut c| async move {
            let resp = c
                .unregister_context(UnregisterRequest { instance_id })
                .await?;
            Ok(resp.into_inner())
        })
        .and_then(|r| status_tuple("unregister_context", r.status))
    }

    /// Shutdown the engine server.
    ///
    /// Returns: (ok: bool, message: str)
    fn shutdown(&self, py: Python<'_>) -> PyResult<(bool, String)> {
        self.call(py, "shutdown", |mut c| async move {
            let resp = c.shutdown(ShutdownRequest {}).await?;
            Ok(resp.into_inner())
        })
        .and_then(|r| status_tuple("shutdown", r.status))
    }

    /// Open a liveness session with the engine server.
    ///
    /// Sends one `Session` RPC and retains the resulting server-streaming
    /// response. No polling — the hyper connection driver keeps the HTTP/2
    /// connection alive. When this process dies, the kernel closes the TCP
    /// socket; the server observes disconnect and auto-releases CUDA IPC
    /// mappings for `instance_id`.
    ///
    /// Call once per client, typically from the scheduler role. Calling
    /// again replaces the previous stream (the old Streaming drops and the
    /// server's old session is superseded by the new one).
    #[pyo3(signature = (instance_id, namespace))]
    fn start_session_watcher(
        &self,
        py: Python<'_>,
        instance_id: String,
        namespace: String,
    ) -> PyResult<()> {
        let mut client = self.client.clone();
        let req = SessionRequest {
            instance_id,
            namespace,
        };
        let stream = self.call(py, "session", move |_| async move {
            let resp = client.session(req).await?;
            Ok(resp.into_inner())
        })?;
        *self
            .session_stream
            .lock()
            .map_err(|_| PyRuntimeError::new_err("session_stream mutex poisoned"))? = Some(stream);
        Ok(())
    }
}

/// Python wrapper for LoadState (batch-level sync for async KV cache loading)
///
/// Created by connector worker before starting a load batch.
/// Pass shm_name() to the server, then poll via get()/is_ready() for completion.
///
/// State values:
/// - 0: pending (load in progress)
/// - 1: success (all transfers complete)
/// - <0: error (transfer failed)
#[pyclass]
struct PyLoadState {
    inner: Arc<LoadState>,
}

#[pymethods]
impl PyLoadState {
    /// Create a new LoadState (creates shared memory, initializes to PENDING).
    #[new]
    fn new() -> PyResult<Self> {
        let inner = LoadState::new()
            .map_err(|e| PyRuntimeError::new_err(format!("failed to create LoadState: {e}")))?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Get the shared memory name to pass to the server.
    fn shm_name(&self) -> String {
        self.inner.shm_name().to_string()
    }

    /// Get current state value (non-blocking).
    ///
    /// Returns: 0=pending, 1=success, <0=error
    fn get_state(&self) -> i64 {
        self.inner.get()
    }

    /// Check if load is complete (non-blocking).
    ///
    /// Returns True if state is non-zero (completed or error).
    fn is_ready(&self) -> bool {
        self.inner.get() != 0
    }
}

/// A Python module implemented in Rust.
#[pymodule]
fn pegaflow(m: &Bound<'_, PyModule>) -> PyResult<()> {
    pegaflow_common::logging::init_stderr("info,pegaflow_core=info");
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<EngineRpcClient>()?;
    m.add_class::<PyLoadState>()?;
    #[cfg(feature = "rdma")]
    pd_rdma::add_classes(m)?;
    #[cfg(feature = "rdma")]
    rdma_v1::add_classes(m)?;
    // Register custom exceptions for error classification
    m.add("PegaFlowError", m.py().get_type::<PegaFlowError>())?;
    m.add("PegaflowInternal", m.py().get_type::<PegaflowInternal>())?;
    m.add_class::<QueryLoading>()?;
    m.add_class::<QueryReady>()?;

    Ok(())
}
