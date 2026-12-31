# PegaFlow MetaServer

A gRPC server for managing block hash keys across multi-node PegaFlow instances. The MetaServer provides a centralized registry for tracking which block hashes exist across distributed deployments.

## Overview

The MetaServer acts as a coordination service for distributed PegaFlow deployments. It maintains a global registry of block hash keys, allowing PegaFlow instances to:

- **Insert block hashes**: Register blocks that have been saved locally
- **Remove block hashes**: Deregister blocks on cache eviction (owner-conditional)
- **Query block hashes**: Check which blocks exist and on which nodes (multi-owner aware)
- **Namespace isolation**: Separate blocks by model/namespace

## Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  PegaFlow       │     │  PegaFlow       │     │  PegaFlow       │
│  Instance 1     │     │  Instance 2     │     │  Instance 3     │
│  (Node A)       │     │  (Node B)       │     │  (Node C)       │
└────────┬────────┘     └────────┬────────┘     └────────┬────────┘
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 │
                          gRPC   │
                                 ▼
                    ┌─────────────────────┐
                    │   MetaServer        │
                    │                     │
                    │  - Block Registry   │
                    │  - Hash Storage     │
                    │  - Query Service    │
                    └─────────────────────┘
```

## Building

```bash
# Build debug version
cargo build -p pegaflow-metaserver

# Build release version
cargo build -p pegaflow-metaserver --release

# Run tests
cargo test -p pegaflow-metaserver
```

## Running

### Start the server

```bash
# Default bind address (127.0.0.1:50056)
cargo run -p pegaflow-metaserver

# Custom bind address
cargo run -p pegaflow-metaserver -- --addr 0.0.0.0:50056

# With debug logging
cargo run -p pegaflow-metaserver -- --log-level debug

# Custom node lifecycle timings
cargo run -p pegaflow-metaserver -- --node-stale-secs 30 --ttl-minutes 120 --sweep-interval-secs 600

# Configure the HTTP listener
cargo run -p pegaflow-metaserver -- --addr 0.0.0.0:50056 --http-addr 0.0.0.0:9092

# Show all options
cargo run -p pegaflow-metaserver -- --help
```

### Server Options

- `--addr <ADDR>`: gRPC bind address (default: `127.0.0.1:50056`)
- `--http-addr <ADDR>`: HTTP health, metrics, and maintenance bind address (default: `0.0.0.0:9092`)
- `--log-level <LEVEL>`: Log level: `trace`, `debug`, `info`, `warn`, `error` (default: `info`)
- `--node-stale-secs <SECONDS>`: Hide nodes from query after this many seconds without heartbeat (default: `30`)
- `--ttl-minutes <MINUTES>`: Delete nodes and their owners after this many minutes without node activity (default: `120`); does not expire blocks by registration age
- `--sweep-interval-secs <SECONDS>`: Run the lifecycle sweep at this interval (default: `600`)
- `--min-reclaimable-owner-count <COUNT>`: Return a reclaim hint once this many live owners hold a block (default: `3`, minimum: `2`). `2` reclaims more aggressively than the default; values below `2` are rejected.
- `--enable-decode-backup`: Let idle nodes back up prefill nodes' retained LRU-tail blocks (default: off; env `PEGAFLOW_METASERVER_ENABLE_DECODE_BACKUP`). See [Decode backup](#decode-backup).
- `--backup-target-delay-secs <SECONDS>`: A live node with no inference instance for this long becomes a backup target (default: `180`)

### Experimental Redis HA

Without HA options, the server keeps its in-memory write path and needs no Redis.
Use a dedicated Redis 7 primary with no eviction. Grant MetaServer access to
`pf:{CLUSTER}:*` for Lua scripts, Streams, hashes, strings, expiry, rename,
persist, unlink, and server time. Use the primary endpoint, including after Redis
failover. Keep credentials out of command lines by setting
`PEGAFLOW_METASERVER_REDIS_URL` (also available as `--redis-url`).

```bash
cargo build -p pegaflow-metaserver
export PEGAFLOW_METASERVER_REDIS_URL=redis://127.0.0.1:6379/
meta=target/debug/pegaflow-metaserver

# Start one replica per terminal. Replicas may start concurrently.
"$meta" --addr 127.0.0.1:50056 --http-addr 127.0.0.1:9092
"$meta" --addr 127.0.0.1:50057 --http-addr 127.0.0.1:9093
```

Each replica publishes `http://<addr>` when it becomes leader. Use a unique
client-reachable IP and a nonzero port, for example `--addr "${POD_IP}:50056"`
on IPv4 Kubernetes pods. HA rejects wildcard addresses. Standbys return
`UNAVAILABLE` on business RPCs.

The first replica atomically creates a history if all keys in the namespace
are absent. A completely erased namespace also starts empty on restart.
Check the Redis endpoint and namespace before deployment. Replicas reject
incompatible store settings and incomplete logs. Use the same node timeout,
TTL and reclaim threshold on all replicas.

Each replica replays the log from its snapshot and may acquire the three-second
lease only at the log tail. The leader renews every second and stops serving
before its local deadline. On Linux, lease and metadata clocks include time
spent in system suspend. The lease and leader address change atomically.

On PegaFlow Server, set `PEGAFLOW_METASERVER_REDIS_URL` or
`--metaserver-redis-url`. Both services default to the `default` namespace,
with discovery key `pf:{default}:leader`. For multiple clusters in the same
Redis database, match MetaServer's `--ha-cluster` with PegaFlow Server's
`--metaserver-cluster`.

Use a **separate read-only credential** allowing `GET` on the exact leader
key and the necessary connection handshake. The client never needs access
to the lease, log, snapshots or any other cluster. Use trusted endpoints and
`rediss://` for TLS. For standalone mode use `--metaserver-addr http://meta:50056`
instead and leave the Redis settings unset.

A single background task looks up the leader at startup, when a channel
fails and once more before unregistering at shutdown. The final lookup
shares the three-second unregister timeout. The task retries with jittered
backoff during elections. Normal reads, writes
and heartbeats reuse the cached gRPC channel without polling Redis.
Discovery omits backup candidates so a slow report cannot prevent reconnection.
A successful heartbeat publishes the connection for both reads and writes.
Prefix and membership queries use one 50 ms RPC. If a read times out, the
caller returns immediately and the channel stays available. The background
task checks it with an early heartbeat, coalescing requests to at most one
probe per second. A failed heartbeat, an explicit `UNAVAILABLE` response or
an HTTP/2 transport error reported as `INTERNAL` triggers discovery.
Without a validated channel, queries skip remote lookup
immediately and increment
`pegaflow_metaserver_queries_without_leader`. Explicit full-prefix waits keep
their caller-level timeout.

The background sender keeps its node ID across failover. After a transport
failure or timeout, it can retry an insert or remove chunk once, in order,
only on a different Redis-discovered address validated by a heartbeat. Each
replica must advertise a unique, stable address. Reconnecting to the same
address, overload and stale sessions do not trigger retries. HA discovery and
write attempts share the drain's five-second budget. In standalone mode, a
failed initial connection or reconnect backoff drops the pending batch.
The sender waits for each dispatched insert or remove to finish so a
local deadline cannot let a later update overtake it. A slow standalone write
can delay a flush and fill the bounded queue.

Each session numbers insert and remove chunks in one increasing sequence,
starting at 1. HA requires a positive sequence. A retry reuses the original
number. The log and v1 snapshot preserve the last applied number per session.
A duplicate or older chunk changes no owners and returns a count of zero.
This prevents a delayed insert from undoing a newer removal. Missing numbers
do not block later writes. Reclaim hints from a lost reply can be lost.
Queue overflow and failed attempts can still drop updates. A flush
waits for attempts to finish and does not guarantee delivery.
Only the leader runs sweeps and accepts administrative writes.

The leader groups ready commands in order without a batching timer. It targets
2 MiB of command data in memory and holds at most one overflow request for the
next batch. A larger RPC gets its own entry. When the shared queue of 128
requests is full, new writes receive `RESOURCE_EXHAUSTED`.
One Redis append can overlap local application of the preceding batch. Each
write RPC succeeds only after Redis confirms the append and the leader applies
the command. Queries read the local index. A failed or interrupted RPC may already
be in the log. Standby replay uses the original command timestamps. A gap or
a mismatched predecessor prevents promotion. Monitor
`pegaflow_metaserver_rpc_batch_hashes`, `pegaflow_metaserver_oplog_batch_commands`,
`pegaflow_metaserver_oplog_append_duration_seconds` and
`pegaflow_metaserver_oplog_applied_sequence` on each instance.

#### Snapshots and replacement

HA history format v1 covers both the log and the snapshot. Replicas check
the format and store settings before joining the cluster.

A standby pauses replay to encode a node dictionary and independent chunks
of complete block records (target 1 MiB) in parallel. It resumes replay while
uploading on another connection. The first eligible standby to claim the staging
key wins. A standby more than one log interval behind defers to others unless
the log is full. The builder renews the staging key during encoding and on
each chunk upload. The key expires after 60 seconds of inactivity.

Publication checks the lease and upload ID and atomically rotates two images.
Trimming retains the older image's anchor and all subsequent log entries.
Recovery reads each chunk and its upload ID together, follows the same ID
across rotation and overlaps downloads with up to eight parallel decode jobs. The
standby validates the manifest, anchor, checksums and key count before replacing
its index. A standby whose cursor has fallen behind the retained log first
releases its unusable index in parallel. It remains ineligible for promotion
until the new index is installed and replay catches up. No local volume is required.

A damaged or rotated-out image can fall back to the previous generation or
the complete stream when available. If trimming overtakes replay, the replica
loads a newer image. Promotion requires a continuous history up to the log tail.

New clusters take snapshots after 256 MiB of new log data or five minutes
of changes. Budget for three images, the stream,
allocator overhead and operational headroom. Alert on sustained replay lag,
missing standbys and rising `pegaflow_metaserver_oplog_estimated_bytes`.
Compare `pegaflow_metaserver_oplog_applied_sequence` on each replica against
`pegaflow_metaserver_oplog_tail_sequence` and check that
`pegaflow_metaserver_snapshot_sequence` advances as the log grows.
All replicas refresh the tail, snapshot and size gauges when checking the lease.
The estimate charges payload bytes plus 256 bytes per entry, including the retained anchor. It is not a
Redis memory limit. At 16 times the configured interval the leader rejects
mutations, including heartbeats, with `RESOURCE_EXHAUSTED`. Reads can lose
visibility as sessions expire. Add a standby to resume snapshotting and
free log budget. Never delete log entries manually.

Add a replacement first, verify its sequence catches up, then send SIGTERM
to the old instance. Keep at least one caught-up standby during maintenance.
Use `/health` for liveness and `/ready` for leadership. A stopped replication
task fails the liveness check. Healthy standbys return 200 for liveness and
503 for readiness.

**Limits**. Monitor Redis memory. Recovery assumes a single intact Redis history and
synchronized clocks. A Redis failover that loses acknowledged writes or
leases can lose metadata or allow overlapping leaders. Redis confirmation
does not guarantee persistence or standby acknowledgement.

Run the Redis integration tests against a disposable server. Tests create
random cluster namespaces and exercise deletion of their own stream entries.

```bash
PEGAFLOW_TEST_REDIS_URL=redis://127.0.0.1:6379/ \
  cargo test -p pegaflow-metaserver -- --include-ignored
```

#### Manual failover and load test

Run on a Linux CUDA/RDMA development host. Only the HA run needs an isolated Redis database.
The test starts and terminates its own loopback MetaServers. It leaves the
cluster keys in the test database for inspection. Allow memory for three
replicas, Redis and the test process. Use the same binary and host for both
modes. For CUDA 13, from the repository root, run

```bash
export PEGAFLOW_TEST_REDIS_URL=redis://127.0.0.1:6379/
cargo build --locked --release -p pegaflow-metaserver
export PEGAFLOW_TEST_METASERVER="$PWD/target/release/pegaflow-metaserver"
export HA_KEYS=1000000 HA_SECONDS=30 HA_MIB=16
for rounds in 0 30; do
    HA_ROUNDS=$rounds cargo test --locked --release -p pegaflow-core \
      --no-default-features --features cuda-13,rdma --lib metaserver_ha_stress \
      -- --ignored --nocapture
done
```

`HA_ROUNDS=0` runs standalone. Positive values run three replicas, pause
and resume leaders, then kill the last leader. The driver sends 200 batches
of 256 inserts per second, verifies visibility and removes them, and runs
1,000 prefix queries per second. It checks the complete initial owner set
and deletion after failover and after an empty-process restart. The
unconfirmed updates sent throughout each outage are counted separately.
The driver reports no-leader query latency separately from failover time.
A cold restart includes discovery, lease expiry and replay. Server logs
report combined streaming download and installation time. The driver also
times the first correct owner lookup after restart.

Set `HA_DISCOVERY_URL` to exercise a separate read-only Redis account.
The harness uses a random namespace and sets its snapshot interval directly
in the test database. For 5 million keys, set
`HA_KEYS=5000000 HA_MIB=64`. Keep the snapshot interval small enough for
at least two snapshots during the run. The test requires a trimmed log.

### Decode backup

With `--enable-decode-backup`, the MetaServer splits live nodes by role:
a node that reports an inference instance is a source immediately, and a node
without one becomes a target after `--backup-target-delay-secs`. Sources and
targets are paired by rendezvous hashing with bounded load, recomputed on
demand, so each source has one target and targets share sources evenly.

1. Once its cache is at least 90% full, a source sends its oldest retained
   cache-owned blocks with each heartbeat: enough bytes to bring the
   reclaimable class back to pegaflow-server's `--backup-reclaimable-percent`
   of capacity (default 10%), at most `--backup-max-candidates` blocks
   (default 16384). The sender limits the report to fit a 4 MiB heartbeat
   even with large hashes. Each report replaces that source's previous snapshot.
   The source sends the next report early, at most once per second, when
   targets have copied (or `backed_hashes` covered) half of the previous
   one, or when the first pressure eviction opens a budget after an empty
   report.
2. Reported blocks that already have a live target owner come back in
   `backed_hashes`; the source moves them to its reclaimable class.
3. Pulling a plan validates the current session without refreshing its last-seen time.
   A target calls `PullBackupPlan` with pegaflow-server's
   `--backup-pull-max-bytes` (default 256 MiB) while it gets plans, and once
   a second when idle or after a pull that fetched nothing. The MetaServer
   pops blocks from its paired sources oldest first, skips blocks that
   already have a target owner or whose source is gone, and returns one
   namespace from one source within the byte budget. When several targets
   share a source, each block belongs to one of them by rendezvous hash.
   The target paces pulls to its `--backup-max-bandwidth` (default 2 GiB/s,
   `0` unlimited): the next pull starts `copied bytes / bandwidth` after the
   previous one started, so backup copies leave gaps for KV transfers on the
   same NICs.
4. The target RDMA-reads the blocks with the regular P2P transfer path,
   inserts them as retained, and registers them. On a completed transfer the
   source demotes its copies to reclaimable, so pressure evicts them first
   and later prefix queries recall them from the target. Planned blocks the
   target already holds are registered again instead of copied.

Each leadership term starts with empty candidate queues and round-robin
cursors. HA replicates ownership and node roles. Heartbeats refresh candidates
on the new leader after failover. A block under transfer is pinned on the
source, so it drops out of the next report, and once the transfer completes
it is no longer retained there. A block re-planned anyway goes to the same
target, which pulls one plan at a time and skips what it already holds. A
failed pull is retried from the next report.

A target does not demote blocks it serves, and it only re-pulls blocks that
are still retained on a source, so evicted backups are not copied again.

### Storage Configuration

The MetaServer uses a DashMap-based in-memory store with the following characteristics:

- **Multi-owner**: A block hash can be registered by multiple nodes simultaneously
- **Node lifecycle**: Servers generate a `node_id`, announce it with `HeartbeatNode`, heartbeat periodically, and include the same `node_id` in insert/remove RPCs.
- **Stale filtering**: Nodes stop appearing in query results after 30 seconds without activity by default. Their records remain until node TTL cleanup; the same session can recover before cleanup without reinserting its blocks.
- **Lifecycle sweep**: A background task runs every `--sweep-interval-secs`. It scans the block directory only after deleting an inactive node past `--ttl-minutes`, or when a session takeover needs reconciliation. Otherwise it only inspects nodes. Block registration age never causes automatic deletion.
- **Conditional removal**: `RemoveBlockHashes` only removes the requesting node's ownership; other nodes' entries are untouched.
- **Memory**: Scales with retained block and owner records; there is no hard capacity cap. Use the manual cleanup endpoint below for explicit maintenance.

## HTTP APIs

Health, metrics, and manual cleanup use the `--http-addr` listener. These
endpoints are intended for the internal MetaServer network. Choose distinct
available ports when running multiple MetaServers on one host.

| Default address | Method and path | Purpose |
| --- | --- | --- |
| `0.0.0.0:9092` | `GET /health` | Returns `ok` or 503 if the replication task has stopped |
| `0.0.0.0:9092` | `GET /ready` | 200 when standalone or serving as HA leader, otherwise 503 |
| `0.0.0.0:9092` | `GET /metrics` | Prometheus metrics |
| `0.0.0.0:9092` | `POST /admin/cleanup-expired-blocks` | Remove owner registrations older than one hour |
| `0.0.0.0:9092` | `POST /admin/clear-all-blocks` | Remove every owner registration regardless of age |

### Manual block cleanup

Run this on the standalone server or the current HA leader. Both admin routes
share the unauthenticated `--http-addr` listener with health and metrics.
Restrict access to trusted callers.

```bash
curl --fail-with-body --silent --show-error --request POST \
  http://127.0.0.1:9092/admin/cleanup-expired-blocks
```

The threshold is fixed at one hour and independent of `--ttl-minutes`. The
cleanup pass scans all namespaces and removes owners whose last
`InsertBlockHashes` registration was **strictly more than 3,600 seconds ago**
when the pass started. Reinserting an owner refreshes its registration time;
heartbeats and queries do not.

Cleanup applies even to active nodes and blocks whose KV data still exists.
It removes MetaServer metadata, leaves node records and physical KV data in
place, and removes a block key only when its last owner is deleted. Fresh or
refreshed owners remain. A deleted owner becomes discoverable again after
`InsertBlockHashes` registers it; a heartbeat alone does not restore it.

A successful call waits for the scan to complete and returns HTTP 200, for
example:

```json
{"removed_owners":2,"removed_keys":1}
```

`removed_owners` counts deleted ownership records. `removed_keys` counts block
keys left without any owner. Both are zero if no registration is old enough.
Standbys and overloaded HA writers return HTTP 503. A cleanup worker failure
returns HTTP 500.

Manual cleanup scans the entire block directory on a blocking worker. It
holds a block shard write lock while processing that shard, so concurrent
RPCs accessing the same shard can experience increased latency. Use it for
explicit maintenance and monitor RPC latency during the call.

### Clearing all blocks

`POST /admin/clear-all-blocks` is the age-independent form of the same
operation, equivalent to `pegaflow-server`'s `POST /cache/memory/cleanup` but
acting on cross-node metadata instead of resident KV blocks:

```bash
curl --fail-with-body --silent --show-error --request POST \
  http://127.0.0.1:9092/admin/clear-all-blocks
```

It empties the block directory in every namespace and returns the same
`{"removed_owners":N,"removed_keys":M}` shape, scan behavior, and error codes
as the expiry-based route.

Node sessions are preserved, so live nodes keep serving heartbeats and
`InsertBlockHashes` without a session reset. Physical KV data is also
preserved: cleared blocks stay resident on their nodes and still serve local
hits, but become invisible to `QueryPrefix` until an owner reinserts them.
Clearing does not trigger reinsertion, so to drop both tiers call this route
together with `POST /cache/memory/cleanup` on each `pegaflow-server`.

## gRPC APIs

The MetaServer provides the following gRPC endpoints:

### 1. HeartbeatNode

Register or refresh node liveness for the current session. A different
`node_id` may take over the same node URL after the current session goes
stale or unregisters.

```protobuf
message HeartbeatNodeRequest {
  string node = 1;
  string node_id = 2;
  bool has_instance = 3;                            // Decides the decode backup role
  repeated BackupCandidates backup_candidates = 4;  // Retained LRU-tail blocks, oldest first
}

message HeartbeatNodeResponse {
  uint64 stale_after_secs = 1;
  bool backup_enabled = 2;
  bool backup_target = 3;                           // Pull plans; do not demote served blocks
  repeated BackupCandidates backed_hashes = 4;      // Candidates that already have a backup
}
```

### 2. UnregisterNode

Gracefully remove a node and its matching ownership records. The store
remembers closed and superseded sessions until the node TTL sweep so late
heartbeats cannot register them again. This also covers an unregister that
arrives before the first heartbeat. Replay and v1 snapshots preserve these
records.

```protobuf
message UnregisterNodeRequest {
  string node = 1;
  string node_id = 2;
}
```

### 3. InsertBlockHashes

Register a list of block hashes. The request must include the current `node_id`.

**Request:**
```protobuf
message InsertBlockHashesRequest {
  string namespace = 1;         // Model namespace (part of BlockKey)
  repeated bytes block_hashes = 2;  // List of block hashes to insert (part of BlockKey)
  string node = 3;              // The pegaflow-server gRPC address that owns these blocks
  string node_id = 4;           // Server-generated session id announced by HeartbeatNode
  uint64 sequence = 5;          // Shared by inserts and removes within node_id
}
```

**Response:**
```protobuf
message InsertBlockHashesResponse {
  ResponseStatus status = 1;    // Success/error status
  uint64 inserted_count = 2;    // Number of hashes inserted
  repeated bytes reclaimable_hashes = 3; // New threshold-or-later owner hashes
}
```

### 4. RemoveBlockHashes

Remove block hashes owned by a specific node (conditional delete).

**Request:**
```protobuf
message RemoveBlockHashesRequest {
  string namespace = 1;
  repeated bytes block_hashes = 2;
  string node = 3;              // Only this node's ownership is removed
  string node_id = 4;           // Only matching ownership is removed
  uint64 sequence = 5;          // Shared by inserts and removes within node_id
}
```

**Response:**
```protobuf
message RemoveBlockHashesResponse {
  ResponseStatus status = 1;
  uint64 removed_count = 2;
}
```

### 5. QueryPrefixBlocks

Build an ordered fetch plan for the longest contiguous prefix that is available
from live remote nodes. The requester is excluded from the owner candidates.

**Request:**
```protobuf
message QueryPrefixBlocksRequest {
  string namespace = 1;
  repeated bytes block_hashes = 2;  // Ordered list of block hashes
  string exclude_node = 3;          // Requester address
}
```

**Response:**
```protobuf
message FetchSegment {
  string node = 1;
  uint32 block_count = 2;      // Consecutive hashes fetched from this node
}

message QueryPrefixBlocksResponse {
  reserved 1;
  reserved "nodes";
  repeated FetchSegment segments = 2;
}
```

Segments are ordered and contiguous. Their block counts are cumulative offsets
into the request's `block_hashes`; planning stops at the first hash with no live
remote owner.

### 6. PullBackupPlan

Decode backup targets ask for the next batch of blocks to copy. Returns an
empty response when the node is not a target or nothing is queued.

```protobuf
message PullBackupPlanRequest {
  string node = 1;
  string node_id = 2;
  uint64 max_bytes = 3;
}

message PullBackupPlanResponse {
  string source_node = 1;
  string namespace = 2;
  repeated bytes block_hashes = 3;
}
```

## Storage Implementation

- `blocks: DashMap<BlockKey, SmallVec<[OwnerRecord; 1]>>` stores one owner inline. Each owner records the node address, session ID and registration time.
- `nodes: DashMap<Arc<str>, NodeRecord>` tracks the current session and liveness for each node address.
- **BlockKey**: `{ namespace: String, hash: Vec<u8> }` — matches pegaflow-core's BlockKey
- **Multi-owner**: Multiple nodes can register the same block hash (e.g., after replication or shared prefill)
- **Lifecycle sweep**: An inactive-node deletion or pending takeover triggers a block scan that removes owners with a missing node or a mismatched session. Superseded sessions are immediately hidden from queries and reconciled by the next sweep, even while the replacement session stays active.
- **Concurrency**: DashMap uses shard-level locking for high-throughput concurrent access
- **Persistence**: Standalone keeps state in memory. HA uses Redis snapshots and the operation log.

## Integration with PegaFlow Core

1. **On server startup**: Generate a `node_id` and announce it with `HeartbeatNode`
2. **During server lifetime**: Call `HeartbeatNode` periodically with the same `node_id`
3. **On block save**: Call `InsertBlockHashes` with `{ node, node_id }`
4. **On cache eviction**: Call `RemoveBlockHashes` with `{ node, node_id }`
5. **On block query**: Call `QueryPrefixBlocks` to build an ordered remote fetch plan
6. **On block load**: Fetch each plan segment in order via RDMA, stopping on the first failure

## Environment Variables

- `RUST_LOG`: Control logging (e.g., `RUST_LOG=debug`)
- `PEGAFLOW_METASERVER_MIN_RECLAIMABLE_OWNER_COUNT`: Override the minimum live-owner count for reclaim hints (default `3`, minimum `2`); `2` reclaims more aggressively than the default, and the command-line option takes precedence.

## License

Part of the PegaFlow project.
