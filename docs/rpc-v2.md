# RPC V2: Byte-Addressed Objects

RPC V2 stores KV cache as objects. Each object has a key `(namespace, prefix)`, two 32-byte digests. The client describes where the object's bytes sit in HBM as `[offset, len]` spans. The server does not know the model: it never sees heads, K/V, MLA, or checkpoints. It reads `NamespaceMeta` only to place the client's bytes in per-layer, per-group slots. It knows devices, not ranks.

V2 sits next to the v1 KV block RPCs in the same `Engine` service. A deployment uses one path or the other. V2 objects go through the same insert worker, pinned pool, LRU, SSD cache, RDMA fetch and MetaServer as v1 blocks.

## RPCs

| RPC | Caller | What it does |
|-----|--------|--------------|
| `RegisterContextV2` | Each worker device, once | Registers the device's role in each namespace (`NamespaceRole`: `NamespaceMeta`, `group`, `save`) and its HBM regions (CUDA IPC handles of whole `cuMemAlloc` allocations) |
| `SaveObjects` | Devices that save | Copies each object's spans of every layer into its group's slots in pinned memory; returns after the copy |
| `QueryObject` | Scheduler | Look up a prefix or one complete recovery point. Returns `Loading` during a fetch and `Ready` on completion. |
| `LoadObjects` | Every device | Copies its group's slots of leased objects into the device's HBM; completion lands in a `LoadState` |
| `RefreshPrefix` | Scheduler | Updates the eviction order of a finished request's resident pages |
| `Release`, `Session` | Scheduler | Same as v1. The server only logs `SessionRequest.namespace` |

Business errors come back in `ResponseStatus status` (`ok = false`). The gRPC status is only for transport errors.

## Layout

`NamespaceMeta` is byte-identical on every device of an instance: `namespace`, `layer_names`, `slice_bytes`, `num_groups` (G), `world_size` and `interleave_token`. An object of the namespace is `G × len(layer_names)` slots of `slice_bytes`; slot `layer × G + group` belongs to group `group`. A group is one copy of one part of a layer, e.g. one TP head shard, or the whole MLA latent on one CPU socket.

Each device registers, per namespace, the `group` it loads and whether it saves it (`save`). The server checks that `group < G`, that the meta matches what other devices registered, and that no group gets two savers; it needs no "all registered" step. Groups are per namespace, so one device can hold group 0 of one namespace and group 1 of another. Which group a device takes is the client's choice; the server never sees ranks. Examples:

| Deployment | G | `slice_bytes` | Device `(group, save)` |
|---|---|---|---|
| GQA, 8 KV heads over TP4 | 4 | one page of 2 heads | `(0,✓) (1,✓) (2,✓) (3,✓)` |
| GQA, 4 KV heads over TP8 (heads replicated on 2 ranks) | 4 | one page of 1 head | `(0,✓) (0) (1,✓) (1) (2,✓) (2) (3,✓) (3)` |
| MLA over TP8, one copy | 1 | one page | all group 0, world rank 0 saves |
| MLA over TP8, one copy per socket | 2 | one page | groups `0,0,0,0,1,1,1,1`, world ranks 0 and 4 save |

An object seals, becoming visible to queries, SSD and the MetaServer, once every group's saver has written every layer. Each slot sits on its saver's NUMA node. A group without a saver is a client bug: its objects never seal and expire with unsealed KV blocks.

Spans of one object list every layer of its namespace, in `layer_names` order, `slice_bytes` per layer; no span crosses a layer, and a layer may take several spans. Save and Load use the same spans and the same slot, `layer × G + group`. Each span element is 16 bytes, `offset` then `len` as little-endian u64, with offsets counted from the start of the region's allocation. A load checks that the object has `G × layers` slots of at least `slice_bytes` (slots are padded to the SSD alignment when SSD is on).

A lease is consumed once per `LoadObjects` call that carries it and is released after `world_size` calls, one per device.

## Queries

**Prefix.** Set `prefix_search = true` and send keys from one namespace, in order, with no candidates. If a peer or SSD fills a gap, the completing poll checks RAM from the end of the fetched run. The lease covers the consecutive hits up to the next gap. While the fetch runs, `Loading.planned_hit_blocks` can estimate the prefix length, including a consecutive resident tail. Only `Ready.num_hit_blocks` confirms what can load.

**Membership.** Set `prefix_search = false` and send one or more `candidates`, deepest recovery point first. Each candidate lists ordered, disjoint half-open ranges into the flat `keys` array. Keys can span namespaces with the same consuming devices and world size. Overlapping sliding windows share keys across candidates. A candidate with no ranges needs no external pages.

For example, the key table `[K8, K12, W0, W1, W2]` holds two checkpoints and three window pages. The connector can send these two candidates in one query.

| Candidate index | Resume after | Ranges | Required pages |
| --- | --- | --- | --- |
| 0 | 12 tokens | `[1,2)`, `[3,5)` | K12, W1, W2 |
| 1 | 8 tokens | `[0,1)`, `[2,4)` | K8, W0, W1 |

If W2 is missing everywhere and the other pages are available, the server selects candidate 1. It fetches only missing pages for that point, subject to the SSD prefetch budget. The reply has `hit_positions = [1]`, `num_hit_blocks = 3` and a lease for K8, W0 and W1. A miss returns no positions. A zero-page hit returns its candidate index without a lease.

Poll `Loading` with the returned `query_id`, original keys and candidates. The V2 connector and server must use the same membership contract.

## vLLM Connector

`python/pegaflow/connector_v2` (`kv_connector="PegaKVConnectorV2"`, `kv_connector_module_path="pegaflow.connector_v2"`) is the vLLM client of these RPCs. It handles TP, PCP and DCP (no PP), with full attention, MLA, sliding-window and Mamba (`align`) cache groups.

- Each vLLM cache group is one namespace. The 32-byte namespace hashes the model identity, the group index, its spec without per-rank fields (block size, heads, state and page sizes) and the tokens one object covers, with an additional segment digest for multi-node deployments. The object prefix is the vLLM block hash of the group's last token block.
- `semantics.py` says what resuming at token `p` needs from each group: every block for full attention, the last `W - 1` tokens for a window, and the one state at `p` for a checkpoint. For a DFlash/DSpark draft window, vLLM starts the window at the request end minus its configured reach. A hit ending before that window needs no draft pages. `resolve` picks the largest `p` that every group can back.
- The scheduler asks every FULL group for the prefix beyond the local GPU hit. Once every group and shard has an answer or a plan, it can query checkpoint and window pages together while the prefix loads. It keeps a leased point within the final prefix, retries a point beyond it, and checks a longer prefix if the early query missed. A FULL-only model skips membership entirely.
- Every load is asynchronous. As v1, a failed load of a single-group model reports the GPU blocks it was writing; vLLM cuts the hit at the first one and keeps the local prefix. vLLM takes block ids only with one cache group, so a hybrid model reports a failed receive and the request starts over. As v1, the connector runs under vLLM's default `kv_load_failure_policy=fail`, so a failed load fails the request. Under `recompute` the request recomputes instead and never loads again.
- Saves follow `semantics.saveable`. Mamba states are saved from vLLM's `boundary_state_offloads` at positive multiples of the least common multiple of all transferable group block sizes. For example, 1,408-token KDA pages and 11,264-token DCP attention pages can resume together at 11,264 and 22,528 tokens. Intermediate state offers consume no external storage or GPU pins. vLLM keeps the state near the end of a prompt on a KDA page, which is rarely one of these boundaries, so in such a layout a request asks vLLM (`Request.shared_prefix_boundary`) to keep the state at its last boundary; a stored attention prefix that runs past the resume point is marked first, as in v1. A saved block stays pinned in vLLM's block pool until every rank reports the save done.
- `policy.py` holds the per-model choices, as v1 defaults them. A pure-attention model (full and MLA groups only) saves one copy of each part. A hybrid model (any window or checkpoint group) saves one copy of each part on each CPU socket, so loads read a copy on their own socket. On a replica spanning nodes each process reads the sockets of its own node, and only the workers of a node need its placement: namespaces do not depend on it. MLA models copy with the kernel and all others with direct copies; `pegaflow.transfer_backend` overrides.
- vLLM 0.32 keeps a rank's whole KV cache in one allocation, so each rank registers one region. The page of block `b` in layer `l` starts at `offset_l + b × block_stride_l`. A contiguous layer page uses one span. When heads are interleaved with other layers (BHLNC) or blocks (LHBNC), the worker gathers one span per head in layer order. BHLNC uses a new namespace so pages written with the old contiguous-span assumption cannot be restored.
- Groups: per namespace, each world rank holds one part of a layer: its TP head shard and, for a DCP-sharded group, its DCP rank. vLLM replicates a KV head on `tp / kv_heads` adjacent ranks when TP exceeds the model's KV heads, and those ranks hold the same part. V2 infers this replication for ordinary full attention when the model and draft share a uniform head count. An explicit layer `max_tp_shards` takes precedence. The connector gives each distinct (part, CPU socket) one group, in sorted order, and the lowest world rank of each group saves it. `world_size` is `tp × pcp`. PCP ranks hold the same bytes. Under DCP one vLLM block covers `block_size × dcp` tokens and each DCP rank holds its own share of them; Mamba states are not DCP-sharded. So under TP2 × PCP2 × DCP2 an MLA namespace takes groups `(0, 0, 1, 1)` while a Mamba namespace takes `(0, 1, 0, 1)`.

For a TP replica spanning nodes, run one server per node in the workers' CUDA IPC environment. Set the same engine ID and ordered list of gRPC URLs on both vLLM processes. Use a distinct engine ID for each live replica. For a two-node replica, pass the following JSON to `--kv-transfer-config` with your server hostnames.

```json
{
  "kv_connector": "PegaKVConnectorV2",
  "kv_connector_module_path": "pegaflow.connector_v2",
  "kv_role": "kv_both",
  "engine_id": "kimi-k31-tp8",
  "kv_connector_extra_config": {
    "pegaflow.endpoints": ["http://node-0:50055", "http://node-1:50055"]
  }
}
```

List one endpoint per node in vLLM node-rank order, with equal numbers of consecutive ranks per node. Each worker registers its local device on its node's server. On vLLM 0.35 the connector declares `KVCacheAccess.LEGACY_IPC` so each registered allocation supports CUDA IPC export. Within each node, one rank on each CPU socket saves each distinct part, and the local ranks on that socket holding the same part restore it. With TP8/DCP1 and four ranks on two sockets per node, the replicated MLA and indexer pages have two savers per node, one on each socket. TP-sharded KDA has four savers per node. As in v1, a node's namespace is the instance's plus `tp-shard-<node>-of-<nodes>`. Like the single-node digest it leaves out the parallel layout and the copies of each part. The scheduler queries all servers in parallel. A shard with a longer prefix acquires a lease for exactly the common prefix before releasing its original lease.

For membership, each server chooses its deepest complete point. If the points differ, the scheduler asks the shards with deeper answers once for the shallowest answer. A successful retry is logged as `realigned_hit`. A failed retry or a shard with no point gives a miss. Mixed-group saves allocate and insert groups in order of their first write in the request so the order is independent of each shard's namespace digests.

Each worker loads from its local server using that server's leases. On BLHNC layouts a group containing MLA and indexer pages of different sizes uses one compound slot per saving rank, with one byte span for each physical layer.

### Kimi K3.1 Pro on two four-GPU nodes

On each node, start `pegaflow-server --addr 0.0.0.0:50055 --pool-size "$POOL_BYTES" --enable-prometheus`. Set `POOL_BYTES` to the desired byte capacity per node, using the same value on both servers.

With vLLM 0.35.0, set `HEAD` to the address of node 0, `NODE_RANK` to 0 or 1, and `KV_CONFIG` to the connector JSON above with your gRPC addresses. Set `MODEL` and `DRAFT` to the Kimi-K3.1-Pro and Inferact/Kimi-K3.1-Pro-DSpark weights. Set `TOKENIZER` to the Kimi tokenizer from revision `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`. Launch both processes with the same cache geometry.

```bash
api=(--host 127.0.0.1 --port 8000)
if [[ $NODE_RANK == 1 ]]; then api=(--headless); fi
VLLM_KV_CACHE_LAYOUT=BLHNC OMP_NUM_THREADS=4 vllm serve "$MODEL" \
    --served-model-name kimi-k31-pro --tokenizer "$TOKENIZER" \
    --trust-remote-code --language-model-only \
    --distributed-executor-backend mp --no-numa-bind --nnodes 2 \
    --node-rank "$NODE_RANK" --master-addr "$HEAD" \
    --tensor-parallel-size 8 --decode-context-parallel-size 1 --enable-expert-parallel \
    --max-model-len 278528 --max-num-seqs 32 --max-num-batched-tokens 16384 \
    --enable-prefix-caching --kv-cache-dtype fp8 --num-gpu-blocks-override 1231 \
    --mamba-cache-dtype float32 --mamba-ssm-cache-dtype float32 \
    --attention-config '{"indexer_kv_dtype":"mxfp4"}' \
    --speculative-config "{\"method\":\"dspark\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":4}" \
    --kv-transfer-config "$KV_CONFIG" "${api[@]}"
```

The two-node GPU replay used TP8/DCP1. For TP8/DCP8, DCP reuses the eight TP ranks. Each four-rank node then holds four distinct MLA token partitions. In this Kimi layout the joint restore boundary grows from 1,408 to 11,264 tokens. The DCP8 layout has source-level coverage; the two-node GPU replay results apply to DCP1.

The external-cache replay keeps global prefix caching enabled so vLLM hashes blocks and offers boundary states. Its vLLM 0.35 benchmark subclass overrides the bound cache manager's `prefix_cache_lookup_enabled(request)` to return false for measured requests and calls the original method for controls. This lets the scheduler ask PegaFlow with zero locally computed tokens. Setting `skip_reading_prefix_cache` also prevents the external hit. Verify the replay with `vllm:prompt_tokens_by_source_total` and the change in `pegaflow_load_bytes_total` on each server.

Run the E2E suite with `PEGAFLOW_E2E_CONNECTOR=v2` to exercise the connector.

## Prefix eviction order

Once a request finishes and its last save completes, the scheduler sends a
best-effort `RefreshPrefix` hint to each TP shard. A full queue drops the hint.
The server drains pending writes before updating local replacement order.
Refresh probes RAM only, creates no lease and never fetches missing pages.

Each `RefreshKeyGroup` sends one namespace digest, its ordered prefix digests
and the effective `block_tokens` per page including DCP. Both digests are 32
bytes. Keys start at page zero. Keep a slot for every page even if it has
never been saved. The server derives page ends from the page index and width.

- `prefix_groups` hold FULL pages. A candidate's `prefix_end` counts all
  covered pages across these groups, including partially covered pages.
  Merge by page start, breaking ties by group index. Within each FULL
  segment, touch pages in reverse merge order so the earliest pages of
  every group stay recent.
- `member_groups` hold windows followed by checkpoints. Candidates run from
  shallowest to deepest. Each has one half-open range per group, indexed
  into the concatenation of the **entire** groups. Empty ranges are valid,
  for example when a draft window starts later in the request.
- `prefix_position` counts the leading member groups to touch before the
  FULL segment. Their ranges may overlap across candidates. The remaining
  groups have disjoint ranges and are touched after the FULL segment.

The server keeps the deepest candidate whose members are resident. With
`demote` enabled it also keeps the first complete candidate in each
`keep_group`. Group IDs are nondecreasing and zero is valid. Omit the group
for candidates eligible only as the deepest point. With demotion disabled,
refresh every complete point. A later deepest point can reverse only local
prefix demotions. Peer transfers and MetaServer hints take precedence.

Checkpoints require joint block boundaries. With attention alone, the first
complete window can be the deepest point even between joint boundaries.
If no complete candidate exists, refresh FULL and window pages from deepest
to shallowest page end, including tails beyond the last candidate. At equal
ends touch windows first. Demote gaps from shallowest to deepest page end,
with checkpoints first at equal ends.

For a 64-token request, take FULL pages F1…F8 of 8 tokens, window pages
W1…W16 of 4 tokens with a 20-token reach, and checkpoints C1…C4 of 16 tokens.
The member groups occupy slots `[0,16)` and `[16,20)`. Set `prefix_position = 1`
and `demote = true`. A 32-token retention interval gives the following plan.

| Tokens | prefix_end | keep_group | ranges | Required members |
|---:|---:|---:|---|---|
| 16 | 2 | 0 | [0,4), [16,17) | W1…W4, C1 |
| 32 | 4 | 0 | [3,8), [17,18) | W4…W8, C2 |
| 48 | 6 | 1 | [7,12), [18,19) | W8…W12, C3 |
| 64 | 8 | 1 | [11,16), [19,20) | W12…W16, C4 |

With all pages resident, keep 16 and 48 as group winners plus 64 as the
deepest point. W4 and W8 are shared, so only W5, W6, W7 and C2 move to
`reclaimable`. If C1 is missing, group 0 keeps 32 instead.

`pegaflow.eviction_alpha` defaults to 0.15. The connector estimates an interval
that targets this ratio of intermediate recovery bytes to FULL bytes, rounded
to a joint block boundary. Zero disables demotion while keeping recency refresh
enabled. `PEGAFLOW_EVICT_ALPHA` overrides the setting.

## Known Issues and Non-goals

- An RDMA fetch moves an object slot by slot, so both copies of a per-socket MLA object cross the network. The result is correct, but the traffic is doubled.
- Repeated queries may prefetch remote objects that are never loaded.
- Objects go to the saver's NUMA node only. With one copy of a replicated part (MLA), the pinned pools of the other ranks' nodes stay unused. This matters on hosts with several NUMA nodes per socket; v1 stripes MLA saves over every rank instead.
- No pipeline parallelism.
- No cross-config loads yet. The single-node namespace digest leaves out the parallel layout (TP/PCP/DCP sizes, groups, socket placement, DCP interleave size `cp_kv_cache_interleave_size`), so instances of one model share namespaces across layouts. A multi-node replica adds only its node's index and the node count. Until cross-config loads exist, deployments keep instances that share a namespace on the same layout, copies of each part and interleave size; E2E runs must verify and record it before testing cache sharing. A load across layouts usually fails the slot-count check of `G × layers`; it reads wrong bytes when the slot counts match, as when only the interleave size differs. Same-node deployments always share a config; cross-node re-layout belongs in the RDMA layer.
- `interleave_token` in `NamespaceMeta` is stored but not read; the connector sends 0.
