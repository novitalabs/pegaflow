"""Type stubs for the pegaflow Rust extension module (PyO3 bindings).

This module provides high-performance KV cache storage and gRPC client
for distributed LLM inference with vLLM.
"""

__version__: str

# Custom exceptions for error classification

class PegaFlowError(Exception):
    """Base exception for all PegaFlow errors."""

    ...

class PegaflowInternal(PegaFlowError):
    """Internal server error."""

    ...

class PegaRdmaV1Handshake:
    status: str
    has_metadata: bool
    @property
    def metadata(self) -> bytes | None: ...

class PegaRdmaV1Engine:
    def __init__(self, *, nics: list[str], qps_per_peer: int = 4) -> None: ...
    def register_memory(self, regions: list[dict[str, int]]) -> None: ...
    def unregister_memory(self, addrs: list[int]) -> None: ...
    def prepare_handshake(self, remote_addr: str) -> PegaRdmaV1Handshake: ...
    def accept_handshake(self, remote_addr: str, remote_metadata: bytes) -> bytes: ...
    def finish_handshake(self, remote_addr: str, remote_metadata: bytes) -> None: ...
    def abort_handshake(self, remote_addr: str) -> None: ...
    def register_local_blocks(self, blocks: list[tuple[int, int, int]]) -> int: ...
    def unregister_local_blocks(self, table_id: int) -> None: ...
    def register_remote_blocks(
        self, engine_id: str, tp_rank: int, blocks: list[tuple[int, int, int]]
    ) -> None: ...
    def unregister_remote_blocks(self, engine_id: str, tp_rank: int | None = None) -> None: ...
    def read_async_indices(
        self,
        remote_addr: str,
        local_table_id: int,
        remote_engine_id: str,
        remote_tp_rank: int,
        local_desc_ids: list[int],
        remote_desc_ids: list[int],
    ) -> tuple[int, int, int]: ...
    def check_read(self, handle: int) -> str: ...
    def release_read(self, handle: int) -> None: ...
    def invalidate_connection(self, remote_addr: str) -> None: ...
    def num_qps(self) -> int: ...

class QueryLoading:
    planned_hit_blocks: int | None
    def __init__(self, planned_hit_blocks: int | None = None) -> None: ...

class QueryReady:
    num_hit_blocks: int
    lease: bytes
    hit_positions: list[int]
    def __init__(
        self,
        num_hit_blocks: int,
        lease: bytes,
        hit_positions: list[int] = ...,
    ) -> None: ...

class EngineRpcClient:
    """gRPC client for remote PegaEngine server communication.

    Provides async RPC methods for KV cache operations including
    registration, save, load, and query with automatic retry support.
    """

    def __init__(self, endpoint: str | None = None) -> None:
        """Create a new gRPC client.

        Args:
            endpoint: gRPC server endpoint (default: "http://127.0.0.1:50055").

        Raises:
            PegaFlowError: If connection to the server fails.
        """
        ...

    def endpoint(self) -> str:
        """Return the configured gRPC endpoint.

        Returns:
            The endpoint URL string.
        """
        ...

    def health(self) -> tuple[bool, str]:
        """Check if the engine server is healthy.

        Returns:
            Tuple of (ok, message) where ok indicates health status.
        """
        ...

    def register_context_batch(
        self,
        instance_id: str,
        namespace: str,
        tp_rank: int,
        pp_rank: int,
        tp_size: int,
        world_size: int,
        device_id: int,
        layer_names: list[str],
        wrapper_bytes_list: list[bytes],
        num_blocks_list: list[int],
        bytes_per_block_list: list[int],
        kv_stride_bytes_list: list[int],
        segments_list: list[int],
        transfer_backend: str,
        page_first: bool,
        layer_group_ids: list[int] | None = None,
    ) -> tuple[bool, str]:
        """Register all KV cache layers on a GPU with a single RPC call.

        Workers declare only the layers that actually exist on the device;
        the engine derives the instance-wide layer-id space once all
        world_size workers have registered.

        Contract: device_id must be non-negative; tp_size and world_size
        must be non-zero; tp_rank must be less than tp_size; per-layer
        metadata lists must have the same non-zero length.

        Args:
            instance_id: Model instance ID.
            namespace: Namespace for model isolation.
            tp_rank: Tensor parallel rank.
            pp_rank: Pipeline parallel rank.
            tp_size: Total tensor parallel size.
            world_size: Total worker count (TP * PP * PCP).
            device_id: CUDA device ID.
            layer_names: List of layer names.
            wrapper_bytes_list: List of serialized CUDA IPC tensor wrappers.
            num_blocks_list: List of block counts per layer.
            bytes_per_block_list: List of block sizes per layer.
            kv_stride_bytes_list: List of K/V strides per layer.
            segments_list: List of segment counts per layer.
            transfer_backend: H2D/D2H backend for this instance's GPU worker
                pools, "direct" or "kernel". Chosen by the connector per model.

        Returns:
            Tuple of (ok, message) indicating success/failure.

        Raises:
            PegaFlowError: If server is unavailable.
            ValueError: If request is invalid or transfer_backend is unknown.
        """
        ...

    def save(
        self,
        instance_id: str,
        tp_rank: int,
        pp_rank: int,
        device_id: int,
        saves: list[tuple[str, list[int], list[bytes]]],
    ) -> tuple[bool, str]:
        """Save KV blocks to the engine.

        Contract: device_id must be non-negative, and each save tuple must
        have matching block_ids and block_hashes lengths.

        Args:
            instance_id: Model instance ID.
            tp_rank: Tensor parallel rank.
            pp_rank: Pipeline parallel rank.
            device_id: CUDA device ID.
            saves: List of (layer_name, block_ids, block_hashes) tuples.
                Each tuple specifies blocks to save for one layer.

        Returns:
            Tuple of (ok, message) indicating success/failure.

        Raises:
            PegaFlowError: If server is unavailable.
            ValueError: If request is invalid.
        """
        ...

    def load(
        self,
        instance_id: str,
        tp_rank: int,
        device_id: int,
        load_state_shm: str,
        layer_groups: list[list[str]],
        loads: list[tuple[bytes, list[list[int | None]]]],
    ) -> tuple[bool, str]:
        """Load KV blocks from the engine.

        Contract: device_id must be non-negative; each lease must be returned
        by query_prefetch; each lease's block count must match the destination
        block_ids count in every cache group.

        Args:
            instance_id: Model instance ID.
            tp_rank: Tensor parallel rank.
            device_id: CUDA device ID.
            load_state_shm: Shared memory name from PyLoadState.shm_name().
            layer_groups: Cache-group ordered lists of layer names to load.
            loads: List of (lease, destination block IDs by group) pairs.

        Returns:
            Tuple of (ok, message) indicating success/failure.

        Raises:
            PegaFlowError: If server is unavailable.
            ValueError: If request is invalid.
        """
        ...

    def query_prefetch(
        self,
        instance_id: str,
        block_hashes: list[bytes],
        req_id: str,
        wait_for_full_prefix: bool = False,
        group_id: int = 0,
    ) -> QueryLoading | QueryReady:
        """Query prefix cache hits with SSD prefetch support.

        Checks memory cache and triggers SSD prefetch for missing blocks.
        Ready hits are owned by an opaque lease consumed by load or release.
        Contract: instance_id must be registered, req_id must be non-empty
        and stable across retries for the same request, and block_hashes may
        be empty.

        Args:
            instance_id: Model instance ID.
            block_hashes: List of block hashes to check.
            req_id: Request ID for tracking and prefetch correlation.
            wait_for_full_prefix: Keep the query loading until the remaining
                prefix is fetchable in full from a remote node. Only waits on
                remote producers discovered via MetaServer (RDMA fetch); does
                not observe saves landing in the local/shared engine, and has
                no effect when RDMA is not configured.

        Returns:
            QueryLoading while backing fetch is in progress, otherwise QueryReady.

        Raises:
            PegaFlowError: If server is unavailable.
            ValueError: If request is invalid.
        """
        ...

    def register_context_v2(
        self,
        instance_id: str,
        device_id: int,
        roles: list[dict[str, object]],
        regions: list[tuple[bytes, int, str]],
        transfer_backend: str = "kernel",
    ) -> None:
        """RPC V2: register this device's namespaces and regions.

        Args:
            instance_id: Model instance ID, shared by every device.
            device_id: This device's CUDA ordinal; names it in save and load.
            roles: One dict per namespace with keys ``namespace`` (32 bytes),
                ``layer_names``, ``slice_bytes``, ``num_groups``,
                ``world_size``, ``group``, ``save`` and optional
                ``interleave_token``.
            regions: ``(ipc_handle, size, name)`` per whole cuMemAlloc
                allocation; span ``region_idx`` indexes this list.
            transfer_backend: ``"kernel"`` (default) or ``"direct"``.

        Raises:
            ValueError: If the server rejects the registration.
        """
        ...

    def save_objects(
        self,
        instance_id: str,
        device_id: int,
        writes: list[tuple[tuple[bytes, bytes], int, bytes]],
    ) -> None:
        """RPC V2: copy objects from this device's HBM to the server.

        Returns once the copy is done. An object seals once every group's
        saver wrote every layer.

        Args:
            instance_id: Model instance ID.
            device_id: This device; must save each object's namespace.
            writes: ``((namespace, prefix), region_idx, spans)`` per object;
                ``spans`` packs ``struct.pack("<QQ", offset, len)`` for every
                layer in ``layer_names`` order, none crossing a layer.

        Raises:
            ValueError: If the server rejects the save.
        """
        ...

    def query_object(
        self,
        instance_id: str,
        keys: list[tuple[bytes, bytes]],
        prefix_search: bool,
        query_id: str = "",
        candidates: list[list[tuple[int, int]]] | None = None,
    ) -> tuple[str, QueryLoading | QueryReady]:
        """Query a FULL prefix or the deepest complete column of member pages.

        Each candidate lists disjoint half-open ranges in keys. The selected candidate
        index is returned in hit_positions. Without candidates a member query returns
        the individual hit key indexes. Poll Loading with the original request.

        Returns:
            ``(query_id, outcome)``.

        Raises:
            ValueError: If the server rejects the query.
        """
        ...

    def load_objects(
        self,
        instance_id: str,
        device_id: int,
        load_state_shm: str,
        spans: list[tuple[tuple[bytes, bytes], int, bytes]],
        leases: list[bytes],
    ) -> None:
        """RPC V2: copy leased objects into this device's HBM.

        Returns once the request is accepted; completion lands in the
        ``PyLoadState``. Each lease is consumed once per call and released
        after ``world_size`` calls.

        Args:
            spans: Destinations, shaped like ``save_objects`` writes.
            leases: Leases from ``query_object`` holding every loaded key.

        Raises:
            ValueError: If the server rejects the load.
        """
        ...

    def refresh_prefix(
        self,
        instance_id: str,
        full_groups: list[tuple[bytes, list[bytes], int, int, int | None]],
        checkpoint_groups: list[tuple[bytes, list[bytes], int, int, int | None]],
        window_groups: list[tuple[bytes, list[bytes], int, int, int | None]],
        keep_step_tokens: int,
        wait: bool = False,
    ) -> None:
        """RPC V2: refresh a finished request's prefix in-class from rightmost
        to leftmost and soft-demote superseded intermediate checkpoints or
        sliding-window blocks into ``reclaimable``.

        Each group entry is ``(namespace, keys, block_tokens, window_tokens, window_start_block)``
        with keys ordered from block 0. A draft window supplies its request-tail start block.
        Other groups leave it as None. ``keep_step_tokens=0``
        disables demotion and performs right-to-left in-class refresh only.
        Fire-and-forget by default (``wait=False``); pass ``wait=True`` to await
        the server response synchronously.
        """
        ...

    def release(
        self,
        lease: bytes,
    ) -> None:
        """Release a query lease.

        Args:
            lease: Opaque lease returned by QueryReady.

        Raises:
            PegaFlowError: If server is unavailable.
        """
        ...

    def unregister_context(self, instance_id: str) -> tuple[bool, str]:
        """Unregister a context/instance.

        Args:
            instance_id: Model instance ID to unregister.

        Returns:
            Tuple of (ok, message) indicating success/failure.

        Raises:
            PegaFlowError: If server is unavailable.
            ValueError: If request is invalid.
        """
        ...

    def shutdown(self) -> tuple[bool, str]:
        """Shutdown the engine server.

        Returns:
            Tuple of (ok, message) indicating success/failure.

        Raises:
            PegaFlowError: If server is unavailable.
        """
        ...

    def start_session_watcher(self, instance_id: str, namespace: str) -> None:
        """Open a liveness Session stream to the engine server.

        The client holds a server-streaming RPC open for the lifetime of
        this process. When the process dies, the kernel closes the TCP
        socket; the server observes disconnect and auto-releases the
        instance's CUDA IPC mappings. No polling on the Python side — the
        hyper connection driver keeps the underlying HTTP/2 connection
        alive on its own.

        Call once, typically from the scheduler role. Calling again
        replaces the previous stream; the server supersedes the prior
        session and the old one becomes a no-op on close.

        Raises:
            PegaFlowError: If the server is unavailable.
            ValueError: If the request is rejected.
        """
        ...

class PyLoadState:
    """Batch-level synchronization for async KV cache loading via shared memory.

    Created by connector worker before starting a load batch.
    Pass shm_name() to the server, then poll via get_state()/is_ready().

    State values:
        - 0: pending (load in progress)
        - 1: success (all transfers complete)
        - <0: error (transfer failed)
    """

    def __init__(self) -> None:
        """Create a new LoadState with shared memory.

        Initializes the state to PENDING (0).

        Raises:
            RuntimeError: If shared memory creation fails.
        """
        ...

    def shm_name(self) -> str:
        """Get the shared memory name to pass to the server.

        Returns:
            The shared memory identifier string.
        """
        ...

    def get_state(self) -> int:
        """Get current state value (non-blocking).

        Returns:
            0 for pending, 1 for success, negative for error.
        """
        ...

    def is_ready(self) -> bool:
        """Check if load is complete (non-blocking).

        Returns:
            True if state is non-zero (completed or error).
        """
        ...

class PdRdmaEngine:
    def __init__(
        self,
        *,
        cuda_device: int = 0,
        numa_node: int | None = None,
        domains: list[str] | None = None,
        device: str = "cuda",
        pin_worker_cpu: int | None = None,
    ) -> None: ...
    def register_local_layers(self, layers: list[dict]) -> list[dict]: ...
    def register_remote(self, req_id: str, handshake_json: str) -> None: ...
    def push_layer(self, req_id: str, layer_idx: int, blocks: list[dict]) -> None: ...
    def wait_for_pushes(self, req_id: str) -> None: ...
    def push_done(self, req_id: str) -> None: ...
    def write_stats(self, req_id: str) -> dict: ...
    def fail_request(self, req_id: str) -> None: ...
    def abort_request(self, req_id: str) -> None: ...
    def wait_done(self, req_id: str) -> None: ...
    def pop_finished_sending(self) -> set[str]: ...
    def pop_finished_recving(self) -> set[str]: ...
    def close_request(self, req_id: str) -> None: ...
    def num_domains(self) -> int: ...
    def num_groups(self) -> int: ...
    def aggregated_link_speed(self) -> int: ...
