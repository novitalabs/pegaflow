#[cfg(all(test, feature = "rdma", unix))]
mod ha_stress;
mod leader;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use self::leader::LeaderChannel;
pub use self::leader::MetaServerDiscovery;
#[cfg(feature = "rdma")]
use self::leader::Rpc;
use log::{debug, error, info, warn};
use pegaflow_proto::proto::engine::{
    BackupCandidates, HeartbeatNodeResponse, InsertBlockHashesRequest, RemoveBlockHashesRequest,
    UnregisterNodeRequest,
};
#[cfg(feature = "rdma")]
use pegaflow_proto::proto::engine::{
    PullBackupPlanRequest, PullBackupPlanResponse, QueryPrefixBlocksRequest,
    QueryPrefixBlocksResponse,
};
use tokio::sync::{Notify, mpsc, oneshot};
use tokio::time::Duration;
use uuid::Uuid;

use crate::block::BlockKey;
use crate::metrics::core_metrics;
use crate::storage::{DemotionReason, ReadCache};

// Shared insert/remove command channel depth. Eviction bursts outrun the single
// consumer's per-RPC drain, so a shallow queue silently drops removals.
pub const DEFAULT_METASERVER_QUEUE_DEPTH: usize = 4096;

// Cap hashes per insert/remove RPC. The consumer coalesces a whole queue drain
// per namespace, so without a cap one RPC could reach queue_depth * batch_size
// hashes and blow past the MetaServer's gRPC decode limit. 32-byte sha256 hashes
// keep a full chunk near 0.5 MiB, well under tonic's 4 MiB default.
const MAX_HASHES_PER_RPC: usize = 16_384;

type InsertRegistration = (Vec<u8>, Option<u64>);
type InsertGroups = HashMap<(String, bool), Vec<InsertRegistration>>;

/// Error type for MetaServer client operations.
#[cfg(feature = "rdma")]
#[derive(Debug)]
pub(crate) enum ClientError {
    NoLeader,
    RpcFailed(String),
}

#[cfg(feature = "rdma")]
impl std::fmt::Display for ClientError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ClientError::NoLeader => f.write_str("no MetaServer leader"),
            ClientError::RpcFailed(msg) => write!(f, "RPC failed: {msg}"),
        }
    }
}

const UNREGISTER_TIMEOUT_SECS: u64 = 3;
/// Default cap on backup candidates per heartbeat; at 32-byte hashes a full
/// report is about 0.5 MiB.
pub const DEFAULT_BACKUP_MAX_CANDIDATES: usize = 16_384;

#[cfg(feature = "rdma")]
const QUERY_TIMEOUT: Duration = Duration::from_millis(50);

/// Decode-backup state learned from heartbeats and read by the storage engine.
#[derive(Default)]
struct BackupState {
    has_instance: AtomicBool,
    /// The MetaServer runs with decode backup enabled.
    enabled: AtomicBool,
    /// The MetaServer currently treats this node as a backup target.
    target: AtomicBool,
    /// Candidates carried by the last report.
    reported: AtomicUsize,
    /// Blocks demoted for backup since the last report.
    demoted: AtomicUsize,
    /// Wakes the heartbeat loop to report candidates before the next period.
    refill: Notify,
}

impl BackupState {
    /// This node reports candidates: backup is on and it is a source.
    fn is_source(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
            && self.has_instance.load(Ordering::Relaxed)
            && !self.target.load(Ordering::Relaxed)
    }

    /// Start counting progress against a report of `reported` candidates.
    fn start_report(&self, reported: usize) {
        self.reported.store(reported, Ordering::Relaxed);
        self.demoted.store(0, Ordering::Relaxed);
    }

    /// Count blocks demoted after being backed up. Once half of the last
    /// report has been taken care of, ask for a fresh one: the window has
    /// moved on, and resending it earlier would mostly repeat stale blocks.
    fn record_demotions(&self, blocks: usize) {
        if blocks == 0 {
            return;
        }
        let reported = self.reported.load(Ordering::Relaxed);
        let demoted = self.demoted.fetch_add(blocks, Ordering::Relaxed) + blocks;
        if reported > 0 && demoted.saturating_mul(2) >= reported && self.is_source() {
            self.refill.notify_one();
        }
    }
}

/// What the heartbeat loop needs to report and apply backup state.
struct BackupReporter {
    read_cache: Weak<ReadCache>,
    state: Arc<BackupState>,
    /// Most candidates one heartbeat carries.
    max_candidates: usize,
}

impl BackupReporter {
    /// Retained LRU-tail candidates grouped by namespace, oldest first.
    fn candidates(&self, node: &str, node_id: &str) -> Vec<BackupCandidates> {
        if !self.state.is_source() {
            return Vec::new();
        }
        let Some(cache) = self.read_cache.upgrade() else {
            return Vec::new();
        };
        let budget = cache.backup_report_budget();
        if budget == 0 {
            return Vec::new();
        }
        Self::group_candidates(
            cache.backup_candidates(budget, self.max_candidates),
            node,
            node_id,
        )
    }

    fn group_candidates(
        candidates: impl IntoIterator<Item = (BlockKey, u64)>,
        node: &str,
        node_id: &str,
    ) -> Vec<BackupCandidates> {
        // Keep the whole heartbeat within tonic's default decode limit. For
        // these fields a length-delimited value needs one tag and at most four
        // length bytes. A new group also includes its namespace and a uint64.
        const LIMIT: usize = 4 * 1024 * 1024;
        const PREFIX: usize = 5;
        let header = node.len() + node_id.len() + 2 * PREFIX + 2;
        let mut remaining = LIMIT.saturating_sub(header);
        // A node serves few namespaces; a linear scan beats hashing each key.
        // `block_bytes` sums footprints here and becomes their mean below.
        let mut groups: Vec<BackupCandidates> = Vec::new();
        for (key, bytes) in candidates {
            let slot = groups.iter().position(|g| g.namespace == key.namespace);
            let mut cost = key.hash.len() + PREFIX;
            if slot.is_none() {
                cost += key.namespace.len() + 2 * PREFIX + 11;
            }
            if cost > remaining {
                break;
            }
            remaining -= cost;
            let group = match slot {
                Some(slot) => &mut groups[slot],
                None => {
                    groups.push(BackupCandidates {
                        namespace: key.namespace,
                        ..Default::default()
                    });
                    groups.last_mut().expect("just pushed")
                }
            };
            group.block_hashes.push(key.hash);
            group.block_bytes += bytes;
        }
        let mut reported = 0;
        for group in &mut groups {
            reported += group.block_hashes.len();
            group.block_bytes /= group.block_hashes.len() as u64;
        }
        core_metrics()
            .backup_candidates_reported
            .add(reported as u64, &[]);
        groups
    }

    fn apply(&self, response: &HeartbeatNodeResponse) {
        let state = &self.state;
        state
            .enabled
            .store(response.backup_enabled, Ordering::Relaxed);
        let was_target = state.target.swap(response.backup_target, Ordering::Relaxed);
        if was_target != response.backup_target {
            info!(
                "Decode backup role changed: backup_target={}",
                response.backup_target
            );
        }
        core_metrics()
            .backup_role
            .record(u64::from(response.backup_target), &[]);
        if response.backed_hashes.is_empty() {
            return;
        }
        let Some(cache) = self.read_cache.upgrade() else {
            return;
        };
        let demoted: usize = response
            .backed_hashes
            .iter()
            .map(|group| {
                cache.mark_reclaimable_hashes(
                    &group.namespace,
                    &group.block_hashes,
                    DemotionReason::BackupHint,
                )
            })
            .sum();
        state.record_demotions(demoted);
    }
}

pub struct MetaServerClientConfig {
    pub discovery: MetaServerDiscovery,
    pub advertise_addr: String,
    pub queue_depth: usize,
    pub backup_max_candidates: usize,
}

impl MetaServerClientConfig {
    pub fn new(discovery: impl Into<MetaServerDiscovery>, advertise_addr: String) -> Self {
        Self {
            discovery: discovery.into(),
            advertise_addr,
            queue_depth: DEFAULT_METASERVER_QUEUE_DEPTH,
            backup_max_candidates: DEFAULT_BACKUP_MAX_CANDIDATES,
        }
    }

    pub fn with_queue_depth(mut self, depth: usize) -> Self {
        self.queue_depth = depth;
        self
    }

    pub fn with_backup_max_candidates(mut self, max: usize) -> Self {
        self.backup_max_candidates = max;
        self
    }
}

/// A batch of block hashes grouped by namespace for MetaServer operations.
struct BlockHashBatch {
    groups: Vec<(String, Vec<Vec<u8>>)>,
}

impl BlockHashBatch {
    fn from_entries(entries: Vec<(String, Vec<u8>)>) -> Self {
        let mut groups: HashMap<String, Vec<Vec<u8>>> = HashMap::new();
        for (namespace, hash) in entries {
            groups.entry(namespace).or_default().push(hash);
        }
        Self {
            groups: groups.into_iter().collect(),
        }
    }

    fn single_namespace(namespace: String, hashes: Vec<Vec<u8>>) -> Self {
        Self {
            groups: vec![(namespace, hashes)],
        }
    }

    fn count(&self) -> usize {
        self.groups.iter().map(|(_, hashes)| hashes.len()).sum()
    }
}

/// Command sent to the background MetaServer loop.
enum MetaServerCommand {
    Insert {
        batch: BlockHashBatch,
        apply_reclaimable_hint: bool,
        generations: HashMap<(String, Vec<u8>), u64>,
    },
    Remove(BlockHashBatch),
    /// Barrier: acked once every insert/remove enqueued before it has been
    /// delivered to the MetaServer (or dropped after a failed attempt).
    Flush(oneshot::Sender<()>),
}

/// Unified MetaServer client handling both insert (fire-and-forget) and query (direct RPC).
pub struct MetaServerClient {
    /// Fire-and-forget command channel for insert/remove operations.
    command_tx: mpsc::Sender<MetaServerCommand>,
    stop: Arc<Notify>,
    #[cfg(feature = "rdma")]
    leader: LeaderChannel,
    #[cfg(feature = "rdma")]
    advertise_addr: String,
    /// Session id announced by heartbeats; fixed for this client's lifetime.
    #[cfg(feature = "rdma")]
    node_id: String,
    backup: Arc<BackupState>,
}

impl MetaServerClient {
    /// Create a new client and spawn the background registration loop.
    ///
    /// Must be called from within a tokio runtime context.
    pub(crate) fn new(config: MetaServerClientConfig, read_cache: Weak<ReadCache>) -> Self {
        let leader = LeaderChannel::new();
        let (command_tx, rx) = mpsc::channel(config.queue_depth);
        let node_id = Uuid::new_v4().to_string();
        let backup = Arc::new(BackupState::default());

        let stop = Arc::new(Notify::new());
        tokio::spawn(registration_loop(
            rx,
            stop.clone(),
            config.discovery,
            leader.clone(),
            config.advertise_addr.clone(),
            node_id.clone(),
            BackupReporter {
                read_cache,
                state: Arc::clone(&backup),
                max_candidates: config.backup_max_candidates,
            },
        ));

        info!(
            "MetaServer client started (queue_depth={})",
            config.queue_depth
        );

        #[cfg(not(feature = "rdma"))]
        let _ = node_id;

        Self {
            command_tx,
            stop,
            #[cfg(feature = "rdma")]
            leader,
            #[cfg(feature = "rdma")]
            advertise_addr: config.advertise_addr,
            #[cfg(feature = "rdma")]
            node_id,
            backup,
        }
    }

    /// Record whether an inference instance is registered on this node.
    pub(crate) fn set_has_instance(&self, has_instance: bool) {
        self.backup
            .has_instance
            .store(has_instance, Ordering::Relaxed);
    }

    /// True while the MetaServer treats this node as a decode backup target.
    pub(crate) fn is_backup_target(&self) -> bool {
        self.backup.target.load(Ordering::Relaxed)
    }

    /// Count source blocks demoted after a peer copied them.
    pub(crate) fn record_backup_demotions(&self, blocks: usize) {
        self.backup.record_demotions(blocks);
    }

    /// True when the last report carried no candidates although this node
    /// is a backup source, so a budget that opens up now waits for the
    /// next regular heartbeat unless [`Self::request_backup_report`] runs.
    pub(crate) fn backup_report_idle(&self) -> bool {
        self.backup.reported.load(Ordering::Relaxed) == 0 && self.backup.is_source()
    }

    /// Ask for an early heartbeat carrying backup candidates. The heartbeat
    /// loop keeps it at least one second after the previous heartbeat.
    pub(crate) fn request_backup_report(&self) {
        self.backup.refill.notify_one();
    }

    /// Ask the MetaServer for the next batch of blocks to back up.
    #[cfg(feature = "rdma")]
    pub(crate) async fn pull_backup_plan(
        &self,
        max_bytes: u64,
    ) -> Result<PullBackupPlanResponse, ClientError> {
        let request = PullBackupPlanRequest {
            node: self.advertise_addr.clone(),
            node_id: self.node_id.clone(),
            max_bytes,
        };
        let active = self.leader.current().ok_or(ClientError::NoLeader)?;
        self.leader
            .call(
                &active,
                Rpc::Read(Duration::from_millis(100)),
                active.client.clone().pull_backup_plan(request),
            )
            .await
            .map(tonic::Response::into_inner)
            .map_err(|e| ClientError::RpcFailed(format!("MetaServer pull_backup_plan failed: {e}")))
    }

    /// Fire-and-forget registration of block hashes.
    ///
    /// Accepts one namespace and its block hashes so callers can preserve their
    /// hot-path grouping and enqueue a single MetaServer command.
    #[cfg(test)]
    pub(crate) fn try_register_namespace(&self, namespace: String, hashes: Vec<Vec<u8>>) {
        self.try_register_namespace_with_hint_and_generations(
            namespace,
            hashes,
            true,
            HashMap::new(),
        );
    }

    pub(crate) fn try_register_namespace_with_generations(
        &self,
        namespace: String,
        registrations: Vec<(Vec<u8>, u64)>,
    ) {
        if registrations.is_empty() {
            return;
        }
        let mut hashes = Vec::with_capacity(registrations.len());
        let mut generations = HashMap::with_capacity(registrations.len());
        for (hash, generation) in registrations {
            generations.insert((namespace.clone(), hash.clone()), generation);
            hashes.push(hash);
        }
        self.try_register_namespace_with_hint_and_generations(namespace, hashes, true, generations);
    }

    /// Fire-and-forget registration for blocks fetched from a peer.
    ///
    /// The MetaServer still returns a reclaimable hint for this insert. The
    /// destination block starts retained on this node, so this client path
    /// deliberately ignores that response hint.
    pub(crate) fn try_register_namespace_without_reclaim_hint(
        &self,
        namespace: String,
        hashes: Vec<Vec<u8>>,
    ) {
        self.try_register_namespace_with_hint_and_generations(
            namespace,
            hashes,
            false,
            HashMap::new(),
        );
    }

    fn try_register_namespace_with_hint_and_generations(
        &self,
        namespace: String,
        hashes: Vec<Vec<u8>>,
        apply_reclaimable_hint: bool,
        generations: HashMap<(String, Vec<u8>), u64>,
    ) {
        if hashes.is_empty() {
            return;
        }
        let batch = BlockHashBatch::single_namespace(namespace, hashes);
        let count = batch.count();
        match self.command_tx.try_send(MetaServerCommand::Insert {
            batch,
            apply_reclaimable_hint,
            generations,
        }) {
            Ok(()) => {
                core_metrics()
                    .metaserver_registration_blocks
                    .add(count as u64, &[]);
            }
            Err(mpsc::error::TrySendError::Full(_)) => {
                warn!(
                    "MetaServer registration queue full, dropping {} hashes",
                    count
                );
                core_metrics()
                    .metaserver_registration_queue_full
                    .add(count as u64, &[]);
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                error!(
                    "MetaServer registration loop has exited, dropping {} hashes",
                    count
                );
                core_metrics()
                    .metaserver_registration_queue_full
                    .add(count as u64, &[]);
            }
        }
    }

    /// Fire-and-forget removal of block hashes.
    ///
    /// Called after LRU eviction to notify MetaServer that this node no longer
    /// holds these blocks. Losing an occasional remove message is acceptable;
    /// the node lifecycle sweep is the fallback for node failures.
    pub(crate) fn try_unregister(&self, entries: Vec<(String, Vec<u8>)>) {
        if entries.is_empty() {
            return;
        }
        self.try_send_unregister_batch(BlockHashBatch::from_entries(entries));
    }

    fn try_send_unregister_batch(&self, batch: BlockHashBatch) {
        let count = batch.count();
        match self.command_tx.try_send(MetaServerCommand::Remove(batch)) {
            Ok(()) => {
                core_metrics()
                    .metaserver_removal_blocks
                    .add(count as u64, &[]);
            }
            Err(mpsc::error::TrySendError::Full(_)) => {
                warn!("MetaServer removal queue full, dropping {} hashes", count);
                core_metrics()
                    .metaserver_removal_queue_full
                    .add(count as u64, &[]);
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                error!(
                    "MetaServer removal loop has exited, dropping {} hashes",
                    count
                );
                core_metrics()
                    .metaserver_removal_queue_full
                    .add(count as u64, &[]);
            }
        }
    }

    /// Best-effort graceful unregister of this server's MetaServer node session.
    pub async fn shutdown(&self) {
        self.stop.notify_one();
        let _ = tokio::time::timeout(
            Duration::from_secs(UNREGISTER_TIMEOUT_SECS + 1),
            self.command_tx.closed(),
        )
        .await;
    }

    /// Barrier: resolves once every registration enqueued before this call has
    /// been delivered to the MetaServer — or dropped after a failed attempt.
    /// "Attempted" is the strongest contract the fire-and-forget queue can
    /// offer; on ack, a subsequent MetaServer query observes every hash whose
    /// insert RPC succeeded.
    ///
    /// Returns immediately if the registration loop has already exited.
    pub async fn flush(&self) {
        let (done_tx, done_rx) = oneshot::channel();
        if self
            .command_tx
            .send(MetaServerCommand::Flush(done_tx))
            .await
            .is_err()
        {
            return;
        }
        let _ = done_rx.await;
    }

    /// Query MetaServer for an ordered remote fetch plan; with `members`,
    /// over the hashes peers hold rather than their leading run.
    #[cfg(feature = "rdma")]
    pub(crate) async fn query_plan(
        &self,
        namespace: &str,
        hashes: &[Vec<u8>],
        exclude_node: &str,
        members: bool,
    ) -> Result<QueryPrefixBlocksResponse, ClientError> {
        // Discovery runs on the heartbeat task. An optional cache lookup never waits for it.
        let Some(active) = self.leader.current() else {
            core_metrics().metaserver_queries_without_leader.add(1, &[]);
            return Err(ClientError::NoLeader);
        };
        let request = QueryPrefixBlocksRequest {
            namespace: namespace.to_string(),
            block_hashes: hashes.to_vec(),
            exclude_node: exclude_node.to_string(),
            members,
        };
        let resp = self
            .leader
            .call(
                &active,
                Rpc::Read(QUERY_TIMEOUT),
                active.client.clone().query_prefix_blocks(request),
            )
            .await
            .map_err(|e| ClientError::RpcFailed(format!("MetaServer query failed: {e}")))?
            .into_inner();

        debug!(
            "MetaServer query_plan: namespace={} members={} segments={} found={}",
            namespace,
            members,
            resp.segments.len(),
            resp.found.len()
        );

        Ok(resp)
    }
}

async fn registration_loop(
    mut rx: mpsc::Receiver<MetaServerCommand>,
    shutdown: Arc<Notify>,
    discovery: MetaServerDiscovery,
    leader: LeaderChannel,
    advertise_addr: String,
    node_id: String,
    backup: BackupReporter,
) {
    let last_heartbeat = tokio::select! {
        _ = send_batches(&mut rx, &leader, &advertise_addr, &node_id, &backup.read_cache) => return,
        last = leader.run(&discovery, &advertise_addr, &node_id, &backup, &shutdown) => last,
    };
    if let Some(active) = last_heartbeat {
        let request = UnregisterNodeRequest {
            node: advertise_addr,
            node_id,
        };
        if let Err(e) = discovery.unregister(&active, request).await {
            warn!("MetaServer unregister failed: {e}");
            core_metrics().metaserver_unregister_failures.add(1, &[]);
        }
    }
}

async fn send_batches(
    rx: &mut mpsc::Receiver<MetaServerCommand>,
    leader: &LeaderChannel,
    advertise_addr: &str,
    node_id: &str,
    read_cache: &Weak<ReadCache>,
) {
    // One sequence per session, shared by inserts and removes and reused on retry.
    let mut sequence = 0;
    // Both queues share one connection. Count every dropped chunk, but log
    // only the first failure until a write succeeds again.
    let mut report_failure = true;
    while let Some(cmd) = rx.recv().await {
        let mut net: HashMap<(String, Vec<u8>), PendingOperation> = HashMap::new();
        let mut removes: HashMap<String, Vec<Vec<u8>>> = HashMap::new();
        // Flush barriers drained in this batch; acked after the sends below, so
        // an ack means "everything enqueued before the flush has been attempted".
        let mut flush_acks: Vec<oneshot::Sender<()>> = Vec::new();

        // Drain all pending commands with per-hash last-write-wins semantics.
        // The final insert origin and resident generation must survive batching;
        // grouping by reclaim-hint policy before netting loses that ordering.
        let pending = rx.len();
        for cmd in
            std::iter::once(cmd).chain(std::iter::from_fn(|| rx.try_recv().ok()).take(pending))
        {
            match cmd {
                MetaServerCommand::Insert {
                    batch,
                    apply_reclaimable_hint,
                    generations,
                } => {
                    for (namespace, hashes) in batch.groups {
                        for hash in hashes {
                            let key = (namespace.clone(), hash);
                            let generation = if apply_reclaimable_hint {
                                generations.get(&key).copied()
                            } else {
                                None
                            };
                            net.insert(
                                key,
                                PendingOperation::Insert {
                                    apply_reclaimable_hint,
                                    generation,
                                },
                            );
                        }
                    }
                }
                MetaServerCommand::Remove(batch) => {
                    for (namespace, hashes) in batch.groups {
                        for hash in hashes {
                            net.insert((namespace.clone(), hash), PendingOperation::Remove);
                        }
                    }
                }
                MetaServerCommand::Flush(done) => {
                    flush_acks.push(done);
                }
            }
        }

        let mut inserts: InsertGroups = HashMap::new();
        for ((namespace, hash), operation) in net {
            match operation {
                PendingOperation::Insert {
                    apply_reclaimable_hint,
                    generation,
                } => {
                    inserts
                        .entry((namespace, apply_reclaimable_hint))
                        .or_default()
                        .push((hash, generation));
                }
                PendingOperation::Remove => {
                    removes.entry(namespace).or_default().push(hash);
                }
            }
        }

        // Keep a failover retry ahead of later operations on the same hash.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        for ((namespace, apply_reclaimable_hint), registrations) in &inserts {
            for chunk in registrations.chunks(MAX_HASHES_PER_RPC) {
                let count = chunk.len();
                sequence += 1;
                match leader
                    .write(deadline, |mut c| async move {
                        c.insert_block_hashes(InsertBlockHashesRequest {
                            namespace: namespace.clone(),
                            block_hashes: chunk.iter().map(|(hash, _)| hash.clone()).collect(),
                            node: advertise_addr.to_owned(),
                            node_id: node_id.to_owned(),
                            sequence,
                        })
                        .await
                    })
                    .await
                {
                    Ok(resp) => {
                        report_failure = true;
                        let inner = resp.into_inner();
                        if *apply_reclaimable_hint && !inner.reclaimable_hashes.is_empty() {
                            let generations: HashMap<Vec<u8>, u64> = chunk
                                .iter()
                                .filter_map(|(hash, generation)| {
                                    generation.map(|generation| (hash.clone(), generation))
                                })
                                .collect();
                            if let Some(cache) = read_cache.upgrade() {
                                if generations.is_empty() {
                                    cache.mark_reclaimable_hashes(
                                        namespace,
                                        &inner.reclaimable_hashes,
                                        DemotionReason::ReclaimHint,
                                    );
                                } else {
                                    cache.mark_reclaimable_hashes_if_generation(
                                        namespace,
                                        &inner.reclaimable_hashes,
                                        &generations,
                                    );
                                }
                            }
                        }
                        debug!(
                            "Registered {} block hashes with MetaServer (namespace={}, inserted={}, reclaimable={})",
                            count,
                            namespace,
                            inner.inserted_count,
                            inner.reclaimable_hashes.len()
                        );
                    }
                    Err(e) => {
                        if report_failure {
                            report_failure = false;
                            error!(
                                "MetaServer insert_block_hashes failed (namespace={}, count={}): {e}",
                                namespace, count
                            );
                        }
                        core_metrics()
                            .metaserver_registration_failures
                            .add(count as u64, &[]);
                    }
                }
            }
        }

        for (namespace, hashes) in &removes {
            for chunk in hashes.chunks(MAX_HASHES_PER_RPC) {
                let count = chunk.len();
                sequence += 1;
                match leader
                    .write(deadline, |mut c| async move {
                        c.remove_block_hashes(RemoveBlockHashesRequest {
                            namespace: namespace.clone(),
                            block_hashes: chunk.to_vec(),
                            node: advertise_addr.to_owned(),
                            node_id: node_id.to_owned(),
                            sequence,
                        })
                        .await
                    })
                    .await
                {
                    Ok(resp) => {
                        report_failure = true;
                        let inner = resp.into_inner();
                        debug!(
                            "Removed {} block hashes from MetaServer (namespace={}, removed={})",
                            count, namespace, inner.removed_count
                        );
                    }
                    Err(e) => {
                        if report_failure {
                            report_failure = false;
                            error!(
                                "MetaServer remove_block_hashes failed (namespace={}, count={}): {e}",
                                namespace, count
                            );
                        }
                        core_metrics()
                            .metaserver_removal_failures
                            .add(count as u64, &[]);
                    }
                }
            }
        }
        for done in flush_acks {
            let _ = done.send(());
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PendingOperation {
    Insert {
        apply_reclaimable_hint: bool,
        generation: Option<u64>,
    },
    Remove,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::SealedBlock;
    use pegaflow_proto::proto::engine::HeartbeatNodeRequest;
    use pegaflow_proto::proto::engine::meta_server_server::{MetaServer, MetaServerServer};
    use pegaflow_proto::proto::engine::{
        HeartbeatNodeResponse, InsertBlockHashesResponse, PullBackupPlanRequest,
        PullBackupPlanResponse, QueryPrefixBlocksRequest, QueryPrefixBlocksResponse,
        RemoveBlockHashesResponse, ResponseStatus, UnregisterNodeResponse,
    };
    use std::collections::BTreeMap;
    use std::net::SocketAddr;
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use tokio::net::TcpListener;
    use tokio::sync::{Notify, oneshot};
    use tokio_stream::wrappers::TcpListenerStream;
    use tonic::{Request, Response, Status, async_trait};

    type RequestLog = Mutex<Vec<(String, Vec<Vec<u8>>)>>;
    type RequestSet = BTreeMap<String, Vec<Vec<u8>>>;

    #[derive(Default)]
    struct FakeMetaServerState {
        heartbeat_count: AtomicUsize,
        heartbeat_reports: Mutex<Vec<bool>>,
        unavailable: AtomicBool,
        stall_next_query: AtomicBool,
        stall_next_heartbeat: AtomicBool,
        resume_heartbeat: Notify,
        session: Mutex<String>,
        insert_count: AtomicUsize,
        remove_count: AtomicUsize,
        unregister_count: AtomicUsize,
        fail_insert_with_stale_session: AtomicUsize,
        block_insert_responses: AtomicBool,
        reclaimable_hashes: Mutex<Vec<Vec<u8>>>,
        insert_requests: RequestLog,
        remove_requests: RequestLog,
        query_requests: Mutex<Vec<QueryPrefixBlocksRequest>>,
        heartbeat_notify: Notify,
        insert_notify: Notify,
        release_insert_response: Notify,
        remove_notify: Notify,
    }

    #[derive(Clone)]
    struct FakeMetaServer {
        state: Arc<FakeMetaServerState>,
    }

    #[async_trait]
    impl MetaServer for FakeMetaServer {
        async fn heartbeat_node(
            &self,
            request: Request<HeartbeatNodeRequest>,
        ) -> Result<Response<HeartbeatNodeResponse>, Status> {
            if self.state.unavailable.load(Ordering::SeqCst) {
                return Err(Status::unavailable("standby"));
            }
            let request = request.into_inner();
            self.state
                .heartbeat_reports
                .lock()
                .unwrap()
                .push(!request.backup_candidates.is_empty());
            *self.state.session.lock().unwrap() = request.node_id;
            self.state.heartbeat_count.fetch_add(1, Ordering::SeqCst);
            self.state.heartbeat_notify.notify_waiters();
            if self
                .state
                .stall_next_heartbeat
                .swap(false, Ordering::SeqCst)
            {
                self.state.resume_heartbeat.notified().await;
            }
            Ok(Response::new(HeartbeatNodeResponse {
                stale_after_secs: 30,
                ..Default::default()
            }))
        }

        async fn unregister_node(
            &self,
            _request: Request<UnregisterNodeRequest>,
        ) -> Result<Response<UnregisterNodeResponse>, Status> {
            self.state.unregister_count.fetch_add(1, Ordering::SeqCst);
            Ok(Response::new(UnregisterNodeResponse { removed_owners: 0 }))
        }

        async fn insert_block_hashes(
            &self,
            request: Request<InsertBlockHashesRequest>,
        ) -> Result<Response<InsertBlockHashesResponse>, Status> {
            let request = request.into_inner();
            self.state.insert_count.fetch_add(1, Ordering::SeqCst);
            self.state.insert_notify.notify_waiters();
            if self
                .state
                .fail_insert_with_stale_session
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |remaining| {
                    (remaining > 0).then(|| remaining - 1)
                })
                .is_ok()
            {
                return Err(Status::failed_precondition("stale node session"));
            }
            let inserted_count = request.block_hashes.len() as u64;
            let reclaimable_hashes = self
                .state
                .reclaimable_hashes
                .lock()
                .unwrap()
                .iter()
                .filter(|hash| request.block_hashes.contains(hash))
                .cloned()
                .collect();
            if self.state.block_insert_responses.load(Ordering::SeqCst) {
                self.state.release_insert_response.notified().await;
            }
            self.state
                .insert_requests
                .lock()
                .unwrap()
                .push((request.namespace, request.block_hashes));
            Ok(Response::new(InsertBlockHashesResponse {
                status: Some(ResponseStatus {
                    ok: true,
                    message: String::new(),
                }),
                inserted_count,
                reclaimable_hashes,
            }))
        }

        async fn remove_block_hashes(
            &self,
            request: Request<RemoveBlockHashesRequest>,
        ) -> Result<Response<RemoveBlockHashesResponse>, Status> {
            let request = request.into_inner();
            self.state.remove_count.fetch_add(1, Ordering::SeqCst);
            let removed_count = request.block_hashes.len() as u64;
            self.state
                .remove_requests
                .lock()
                .unwrap()
                .push((request.namespace, request.block_hashes));
            self.state.remove_notify.notify_waiters();
            Ok(Response::new(RemoveBlockHashesResponse {
                status: Some(ResponseStatus {
                    ok: true,
                    message: String::new(),
                }),
                removed_count,
            }))
        }

        async fn query_prefix_blocks(
            &self,
            request: Request<QueryPrefixBlocksRequest>,
        ) -> Result<Response<QueryPrefixBlocksResponse>, Status> {
            if self.state.unavailable.load(Ordering::SeqCst) {
                return Err(Status::unavailable("standby"));
            }
            if self.state.stall_next_query.swap(false, Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
            self.state
                .query_requests
                .lock()
                .unwrap()
                .push(request.into_inner());
            Ok(Response::new(QueryPrefixBlocksResponse::default()))
        }

        async fn pull_backup_plan(
            &self,
            _request: Request<PullBackupPlanRequest>,
        ) -> Result<Response<PullBackupPlanResponse>, Status> {
            Ok(Response::new(PullBackupPlanResponse::default()))
        }
    }

    async fn start_fake_metaserver() -> (String, Arc<FakeMetaServerState>, oneshot::Sender<()>) {
        let state = Arc::new(FakeMetaServerState::default());
        let service = FakeMetaServer {
            state: Arc::clone(&state),
        };
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr: SocketAddr = listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let incoming = TcpListenerStream::new(listener);
        tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(MetaServerServer::new(service))
                .serve_with_incoming_shutdown(incoming, async {
                    let _ = shutdown_rx.await;
                })
                .await
                .unwrap();
        });
        (format!("http://{addr}"), state, shutdown_tx)
    }

    fn collect_requests(requests: &RequestLog) -> RequestSet {
        let mut grouped = BTreeMap::new();
        for (namespace, hashes) in requests.lock().unwrap().iter() {
            let namespace_hashes: &mut Vec<Vec<u8>> = grouped.entry(namespace.clone()).or_default();
            namespace_hashes.extend(hashes.iter().cloned());
        }
        for hashes in grouped.values_mut() {
            hashes.sort();
        }
        grouped
    }

    fn expected_requests(entries: &[(&str, Vec<u8>)]) -> RequestSet {
        let mut grouped: RequestSet = BTreeMap::new();
        for (namespace, hash) in entries {
            grouped
                .entry((*namespace).to_string())
                .or_default()
                .push(hash.clone());
        }
        for hashes in grouped.values_mut() {
            hashes.sort();
        }
        grouped
    }

    async fn wait_for_count(notify: &Notify, count: &AtomicUsize, expected: usize) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        loop {
            if count.load(Ordering::SeqCst) >= expected {
                return;
            }
            tokio::select! {
                _ = notify.notified() => {}
                _ = tokio::time::sleep_until(deadline) => {
                    panic!("timed out waiting for count {expected}");
                }
            }
        }
    }

    #[cfg(feature = "rdma")]
    #[tokio::test]
    async fn discovery_recovers_without_repeating_a_stalled_backup_report() {
        let (addr, service, _stop) = start_fake_metaserver().await;
        let cache = Arc::new(ReadCache::new(1 << 20, false, None));
        for i in 0..2 {
            cache.insert_retained_for_test(
                BlockKey::new("ns".into(), vec![i]),
                Arc::new(SealedBlock::from_slots(Vec::new())),
            );
        }
        cache.remove_lru_batch_for_test(1);
        let client = MetaServerClient::new(
            MetaServerClientConfig::new(addr, "node-a".into()),
            Arc::downgrade(&cache),
        );
        client.leader.wait().await;
        client.set_has_instance(true);
        client.backup.enabled.store(true, Ordering::Relaxed);
        service.stall_next_heartbeat.store(true, Ordering::SeqCst);
        client.request_backup_report();
        wait_for_count(&service.heartbeat_notify, &service.heartbeat_count, 3).await;
        assert_eq!(
            *service.heartbeat_reports.lock().unwrap(),
            [false, true, false]
        );
        client.leader.wait().await;
        client
            .query_plan("ns", &[vec![1]], "node-a", false)
            .await
            .unwrap();
        client.shutdown().await;
    }

    #[tokio::test]
    async fn oversized_backup_report_still_delivers_the_heartbeat() {
        let (addr, service, _stop) = start_fake_metaserver().await;
        let node = "node-a:50055".to_owned();
        let node_id = Uuid::new_v4().to_string();
        let candidates =
            (0..65_536).map(|i| (BlockKey::new(format!("ns-{}", i % 2), vec![1; 64]), 1024));
        let groups = BackupReporter::group_candidates(candidates, &node, &node_id);
        let count: usize = groups.iter().map(|g| g.block_hashes.len()).sum();
        assert!((60_000..65_536).contains(&count));
        assert!(groups.iter().all(|g| g.block_bytes == 1024));
        pegaflow_proto::proto::engine::meta_server_client::MetaServerClient::connect(addr)
            .await
            .unwrap()
            .heartbeat_node(HeartbeatNodeRequest {
                node,
                node_id,
                has_instance: true,
                backup_candidates: groups,
            })
            .await
            .unwrap();
        assert_eq!(service.heartbeat_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn shutdown_unregisters_after_the_last_heartbeat_even_if_the_reply_is_lost() {
        for lost_reply in [false, true] {
            let (addr, service, shutdown_tx) = start_fake_metaserver().await;
            let client = MetaServerClient::new(
                MetaServerClientConfig::new(addr, "node-a:50055".to_string()),
                Weak::new(),
            );

            wait_for_count(&service.heartbeat_notify, &service.heartbeat_count, 1).await;
            service.stall_next_heartbeat.store(true, Ordering::SeqCst);
            client.backup.refill.notify_one();
            wait_for_count(&service.heartbeat_notify, &service.heartbeat_count, 2).await;

            let shutdown = client.shutdown();
            tokio::pin!(shutdown);
            assert!(
                tokio::time::timeout(Duration::from_millis(50), &mut shutdown)
                    .await
                    .is_err()
            );
            assert_eq!(service.unregister_count.load(Ordering::SeqCst), 0);
            if !lost_reply {
                service.resume_heartbeat.notify_one();
            }
            shutdown.await;
            assert_eq!(service.unregister_count.load(Ordering::SeqCst), 1);

            let _ = shutdown_tx.send(());
        }
    }

    #[cfg(feature = "rdma")]
    #[tokio::test]
    async fn standalone_flush_does_not_wait_for_an_election_during_an_outage() {
        let (addr, service, shutdown_tx) = start_fake_metaserver().await;
        service.unavailable.store(true, Ordering::SeqCst);
        let client = MetaServerClient::new(
            MetaServerClientConfig::new(addr, "node-a:50055".to_string()),
            Weak::new(),
        );
        tokio::time::timeout(Duration::from_secs(1), async {
            for i in 0..2 {
                client.try_register_namespace("ns".into(), vec![vec![i]]);
                client.flush().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(service.insert_count.load(Ordering::SeqCst), 0);
        service.unavailable.store(false, Ordering::SeqCst);
        tokio::time::timeout(Duration::from_secs(2), client.leader.wait())
            .await
            .unwrap();
        client.try_register_namespace("ns".into(), vec![vec![3]]);
        client.flush().await;
        assert_eq!(service.insert_count.load(Ordering::SeqCst), 1);
        client.shutdown().await;
        let _ = shutdown_tx.send(());
    }

    #[cfg(feature = "rdma")]
    #[tokio::test]
    #[ignore = "requires a disposable PEGAFLOW_TEST_REDIS_URL"]
    async fn redis_discovery_caches_channels_and_preserves_session() {
        let (addr_a, a, _stop_a) = start_fake_metaserver().await;
        let (addr_b, b, _stop_b) = start_fake_metaserver().await;
        let url = std::env::var("PEGAFLOW_TEST_REDIS_URL").unwrap();
        let cluster = Uuid::new_v4().to_string();
        let discovery = MetaServerDiscovery::redis(&url, &cluster).unwrap();
        let key = pegaflow_common::grpc::metaserver_leader_key(&cluster).unwrap();
        let conn = redis::Client::open(url)
            .unwrap()
            .get_multiplexed_async_connection()
            .await
            .unwrap();
        let publish = |addr: String| {
            let mut conn = conn.clone();
            let key = key.clone();
            async move {
                redis::cmd("SET")
                    .arg(key)
                    .arg(addr)
                    .arg("EX")
                    .arg(15)
                    .query_async::<()>(&mut conn)
                    .await
                    .unwrap();
            }
        };
        publish(addr_a.clone()).await;
        let client = MetaServerClient::new(
            MetaServerClientConfig::new(discovery, "node-a:50055".into()),
            Weak::new(),
        );
        tokio::time::timeout(Duration::from_secs(3), client.leader.wait())
            .await
            .unwrap();
        publish(addr_b).await;
        client
            .query_plan("ns", &[vec![1]], "node-a", false)
            .await
            .unwrap();
        assert_eq!(a.query_requests.lock().unwrap().len(), 1);
        assert_eq!(b.heartbeat_count.load(Ordering::SeqCst), 0);
        let old = client.leader.current().unwrap();
        let session = a.session.lock().unwrap().clone();
        a.unavailable.store(true, Ordering::SeqCst);
        // The query alone must wake discovery, even before the next heartbeat.
        let _ = client.query_plan("ns", &[vec![1]], "node-a", false).await;
        let new = tokio::time::timeout(Duration::from_millis(900), async {
            loop {
                let active = client.leader.wait().await;
                if !Arc::ptr_eq(&active, &old) {
                    break active;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
                let _ = client.query_plan("ns", &[vec![1]], "node-a", false).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(session, *b.session.lock().unwrap());
        let _ = client
            .leader
            .call::<()>(&old, Rpc::Read(QUERY_TIMEOUT), async {
                Err(Status::unavailable("late error"))
            })
            .await;
        assert!(Arc::ptr_eq(&new, &client.leader.current().unwrap()));
        client.try_register_namespace("ns".into(), vec![vec![1]]);
        client.flush().await;
        client
            .query_plan("ns", &[vec![1]], "node-a", false)
            .await
            .unwrap();
        assert_eq!(b.insert_count.load(Ordering::SeqCst), 1);
        assert!(!b.query_requests.lock().unwrap().is_empty());
        // An idle client has not seen another heartbeat since the last failover.
        a.unavailable.store(false, Ordering::SeqCst);
        publish(addr_a).await;
        client.shutdown().await;
        assert_eq!(a.unregister_count.load(Ordering::SeqCst), 1);
        assert_eq!(b.unregister_count.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn stale_session_write_error_triggers_new_heartbeat() {
        let (addr, service, shutdown_tx) = start_fake_metaserver().await;
        service
            .fail_insert_with_stale_session
            .store(1, Ordering::SeqCst);
        let client = MetaServerClient::new(
            MetaServerClientConfig::new(addr, "node-a:50055".to_string()),
            Weak::new(),
        );

        wait_for_count(&service.heartbeat_notify, &service.heartbeat_count, 1).await;
        client.try_register_namespace("ns".to_string(), vec![vec![1]]);
        wait_for_count(&service.heartbeat_notify, &service.heartbeat_count, 2).await;
        client.flush().await;
        assert_eq!(service.insert_count.load(Ordering::SeqCst), 1);

        client.shutdown().await;
        let _ = shutdown_tx.send(());
    }

    #[tokio::test]
    async fn flush_barrier_waits_for_prior_registrations() {
        let (addr, service, shutdown_tx) = start_fake_metaserver().await;
        let client = MetaServerClient::new(
            MetaServerClientConfig::new(addr, "node-a:50055".to_string()),
            Weak::new(),
        );

        client.try_register_namespace("ns".to_string(), vec![vec![1], vec![2]]);
        // On return, the insert enqueued above must have been delivered — no
        // wait_for_count polling; the barrier itself is the synchronization.
        client.flush().await;
        assert_eq!(
            collect_requests(&service.insert_requests),
            expected_requests(&[("ns", vec![1]), ("ns", vec![2])])
        );

        // Flush with an empty queue resolves promptly (no deadlock).
        client.flush().await;

        client.shutdown().await;
        // Flush after shutdown: loop has exited, must return, not hang.
        client.flush().await;
        let _ = shutdown_tx.send(());
    }

    #[tokio::test]
    async fn registration_applies_reclaimable_hashes() {
        let (addr, service, shutdown_tx) = start_fake_metaserver().await;
        let read_cache = Arc::new(ReadCache::new(1 << 20, false, None));
        let hashes: Vec<Vec<u8>> = (0..=MAX_HASHES_PER_RPC as u32)
            .map(|value| value.to_le_bytes().to_vec())
            .collect();
        let hinted_hash = hashes[0].clone();
        let hinted_key = BlockKey::new("ns".to_string(), hinted_hash.clone());
        let remote_hash = vec![0xfe, 0xed];
        let remote_key = BlockKey::new("ns".to_string(), remote_hash.clone());
        read_cache.insert_retained_for_test(
            hinted_key.clone(),
            Arc::new(SealedBlock::from_slots(Vec::new())),
        );
        read_cache.insert_retained_for_test(
            remote_key.clone(),
            Arc::new(SealedBlock::from_slots(Vec::new())),
        );
        *service.reclaimable_hashes.lock().unwrap() = vec![hinted_hash, remote_hash.clone()];
        let client = MetaServerClient::new(
            MetaServerClientConfig::new(addr, "node-a:50055".to_string()),
            Arc::downgrade(&read_cache),
        );

        client.try_register_namespace("ns".to_string(), hashes);
        client.try_register_namespace_without_reclaim_hint("ns".to_string(), vec![remote_hash]);
        client.flush().await;

        assert!(read_cache.is_reclaimable_for_test(&hinted_key));
        assert!(!read_cache.is_reclaimable_for_test(&remote_key));
        assert_eq!(service.insert_count.load(Ordering::SeqCst), 3);
        client.shutdown().await;
        let _ = shutdown_tx.send(());
        drop(service);
    }

    #[tokio::test]
    async fn mixed_netting_preserves_final_p2p_insert_origin() {
        let (addr, service, shutdown_tx) = start_fake_metaserver().await;
        let read_cache = Arc::new(ReadCache::new(1 << 20, false, None));
        let local_hash = vec![0xa1];
        let remote_hash = vec![0xb2];
        let local_key = BlockKey::new("ns".to_string(), local_hash.clone());
        let remote_key = BlockKey::new("ns".to_string(), remote_hash.clone());
        read_cache.insert_retained_for_test(
            local_key.clone(),
            Arc::new(SealedBlock::from_slots(Vec::new())),
        );
        read_cache.insert_retained_for_test(
            remote_key.clone(),
            Arc::new(SealedBlock::from_slots(Vec::new())),
        );
        *service.reclaimable_hashes.lock().unwrap() = vec![local_hash.clone(), remote_hash.clone()];

        let client = MetaServerClient::new(
            MetaServerClientConfig::new(addr, "node-a:50055".to_string()),
            Arc::downgrade(&read_cache),
        );

        client.try_register_namespace("ns".to_string(), vec![remote_hash.clone()]);
        client.try_register_namespace_without_reclaim_hint(
            "ns".to_string(),
            vec![remote_hash.clone(), local_hash.clone()],
        );
        client.try_register_namespace("ns".to_string(), vec![local_hash.clone()]);
        client.try_unregister(vec![("other".to_string(), vec![0xc3])]);
        client.flush().await;

        assert!(read_cache.is_reclaimable_for_test(&local_key));
        assert!(!read_cache.is_reclaimable_for_test(&remote_key));

        client.shutdown().await;
        let _ = shutdown_tx.send(());
    }

    #[tokio::test]
    async fn stale_local_hint_does_not_demote_reinserted_block() {
        let (addr, service, shutdown_tx) = start_fake_metaserver().await;
        let read_cache = Arc::new(ReadCache::new(1 << 20, false, None));
        let hash = vec![0xa1];
        let key = BlockKey::new("ns".to_string(), hash.clone());
        read_cache
            .insert_retained_for_test(key.clone(), Arc::new(SealedBlock::from_slots(Vec::new())));
        let old_generation = read_cache.resident_generation_for_test(&key);
        *service.reclaimable_hashes.lock().unwrap() = vec![hash.clone()];
        service.block_insert_responses.store(true, Ordering::SeqCst);

        let client = MetaServerClient::new(
            MetaServerClientConfig::new(addr, "node-a:50055".to_string()),
            Arc::downgrade(&read_cache),
        );
        client.try_register_namespace_with_generations(
            "ns".to_string(),
            vec![(hash.clone(), old_generation)],
        );
        wait_for_count(&service.insert_notify, &service.insert_count, 1).await;

        read_cache.remove_lru_batch_for_test(1);
        read_cache
            .insert_retained_for_test(key.clone(), Arc::new(SealedBlock::from_slots(Vec::new())));
        service.release_insert_response.notify_one();
        client.flush().await;

        assert!(!read_cache.is_reclaimable_for_test(&key));
        client.shutdown().await;
        let _ = shutdown_tx.send(());
    }

    #[tokio::test]
    async fn flush_barrier_acks_even_when_insert_fails() {
        let (addr, service, shutdown_tx) = start_fake_metaserver().await;
        // A stale session resets discovery without retrying the write.
        service
            .fail_insert_with_stale_session
            .store(usize::MAX, Ordering::SeqCst);
        let client = MetaServerClient::new(
            MetaServerClientConfig::new(addr, "node-a:50055".to_string()),
            Weak::new(),
        );

        client.try_register_namespace("ns".to_string(), vec![vec![1]]);
        // The contract is "delivered or dropped": a failed insert drops the
        // batch and the flush must still resolve instead of hanging.
        client.flush().await;

        client.shutdown().await;
        let _ = shutdown_tx.send(());
    }

    #[cfg(feature = "rdma")]
    #[tokio::test]
    async fn query_without_a_leader_never_waits_for_discovery() {
        use futures::FutureExt;
        let client = MetaServerClient::new(
            MetaServerClientConfig::new("http://127.0.0.1:0".to_owned(), "node-a".to_owned()),
            Weak::new(),
        );
        for members in [false, true] {
            let query = client.query_plan("ns", &[], "node-a", members);
            assert!(matches!(
                query.now_or_never(),
                Some(Err(ClientError::NoLeader))
            ));
        }
    }

    #[cfg(feature = "rdma")]
    #[tokio::test]
    async fn query_timeout_preserves_the_validated_channel() {
        let (addr, service, _stop) = start_fake_metaserver().await;
        let client = MetaServerClient::new(
            MetaServerClientConfig::new(addr, "reader".into()),
            Weak::new(),
        );
        let active = client.leader.wait().await;
        service.stall_next_query.store(true, Ordering::SeqCst);
        let result = client.query_plan("ns", &[vec![1]], "reader", true).await;
        assert!(matches!(result, Err(ClientError::RpcFailed(_))));

        client
            .query_plan("ns", &[vec![1]], "reader", false)
            .await
            .unwrap();
        // The next regular heartbeat is 15 s away. The probe must arrive earlier.
        wait_for_count(&service.heartbeat_notify, &service.heartbeat_count, 2).await;
        assert!(Arc::ptr_eq(&active, &client.leader.current().unwrap()));
        client.shutdown().await;
    }

    #[cfg(feature = "rdma")]
    #[tokio::test]
    async fn query_plan_sends_requester_as_excluded_node() {
        let (addr, service, shutdown_tx) = start_fake_metaserver().await;
        let client = MetaServerClient::new(
            MetaServerClientConfig::new(addr, "node-a:50055".to_string()),
            Weak::new(),
        );
        let hashes = vec![vec![1], vec![2]];

        client.leader.wait().await;
        let resp = client
            .query_plan("ns", &hashes, "node-a:50055", false)
            .await
            .expect("query should succeed");

        assert!(resp.segments.is_empty());
        assert_eq!(
            *service.query_requests.lock().unwrap(),
            vec![QueryPrefixBlocksRequest {
                namespace: "ns".to_string(),
                block_hashes: hashes,
                exclude_node: "node-a:50055".to_string(),
                members: false,
            }]
        );
        client.shutdown().await;
        let _ = shutdown_tx.send(());
    }

    #[tokio::test]
    async fn backup_refill_follows_demotion_progress() {
        async fn refilled(state: &BackupState) -> bool {
            tokio::time::timeout(Duration::from_millis(10), state.refill.notified())
                .await
                .is_ok()
        }
        let source = || {
            let state = BackupState::default();
            state.enabled.store(true, Ordering::Relaxed);
            state.has_instance.store(true, Ordering::Relaxed);
            state
        };

        // Half of the last report demoted, in any number of steps.
        let state = source();
        state.start_report(100);
        state.record_demotions(30);
        assert!(!refilled(&state).await, "30/100 is not enough progress");
        state.record_demotions(20);
        assert!(refilled(&state).await, "50/100 asks for a fresh report");

        // A new report restarts the count.
        state.start_report(100);
        state.record_demotions(49);
        assert!(!refilled(&state).await, "count restarts with each report");

        // Nothing reported: demotions (e.g. prefix recalls) never refill.
        state.start_report(0);
        state.record_demotions(1_000);
        assert!(!refilled(&state).await, "empty report has no progress");

        // A target never reports.
        let state = source();
        state.target.store(true, Ordering::Relaxed);
        state.start_report(10);
        state.record_demotions(10);
        assert!(!refilled(&state).await, "targets do not refill");
    }

    #[tokio::test]
    async fn large_namespace_removal_splits_into_bounded_rpcs() {
        let (addr, service, shutdown_tx) = start_fake_metaserver().await;
        let client = MetaServerClient::new(
            MetaServerClientConfig::new(addr, "node-a:50055".to_string()),
            Weak::new(),
        );
        wait_for_count(&service.heartbeat_notify, &service.heartbeat_count, 1).await;

        // One namespace coalesced past the per-RPC cap. Use sha256-sized (32B)
        // hashes so the full payload (~5 MiB) exceeds tonic's 4 MiB default
        // decode limit: without chunking this single RPC would be rejected.
        // Chunking holds each request to MAX_HASHES_PER_RPC * 32B = 512 KiB.
        let sha256_hash = |i: u32| {
            let mut h = vec![0u8; 32];
            h[..4].copy_from_slice(&i.to_le_bytes());
            h
        };
        let total = MAX_HASHES_PER_RPC * 10 + 1;
        let expected_chunks = total.div_ceil(MAX_HASHES_PER_RPC);
        let entries: Vec<(String, Vec<u8>)> = (0..total as u32)
            .map(|i| ("ns".to_string(), sha256_hash(i)))
            .collect();
        client.try_unregister(entries);

        wait_for_count(
            &service.remove_notify,
            &service.remove_count,
            expected_chunks,
        )
        .await;

        let logged = service.remove_requests.lock().unwrap().clone();
        assert_eq!(
            logged.len(),
            expected_chunks,
            "removal split into wrong RPC count"
        );
        let mut sent: Vec<Vec<u8>> = Vec::with_capacity(total);
        for (namespace, hashes) in &logged {
            assert_eq!(namespace, "ns");
            assert!(
                hashes.len() <= MAX_HASHES_PER_RPC,
                "chunk of {} hashes exceeds cap {MAX_HASHES_PER_RPC}",
                hashes.len()
            );
            sent.extend(hashes.iter().cloned());
        }
        sent.sort();
        let mut expected: Vec<Vec<u8>> = (0..total as u32).map(sha256_hash).collect();
        expected.sort();
        assert_eq!(sent, expected, "chunking lost or duplicated hashes");

        client.shutdown().await;
        let _ = shutdown_tx.send(());
    }

    #[tokio::test]
    async fn mixed_insert_remove_drain_preserves_last_write_per_namespace() {
        let (addr, service, shutdown_tx) = start_fake_metaserver().await;
        let (tx, rx) = mpsc::channel(16);

        let insert_then_remove = vec![0xa0];
        let remove_then_insert = vec![0xb0];
        let remove_only = vec![0xc0];
        let insert_only = vec![0xd0];

        tx.try_send(MetaServerCommand::Insert {
            batch: BlockHashBatch::single_namespace(
                "ns-first".to_string(),
                vec![insert_then_remove.clone()],
            ),
            apply_reclaimable_hint: true,
            generations: HashMap::new(),
        })
        .unwrap();
        tx.try_send(MetaServerCommand::Remove(BlockHashBatch::from_entries(
            vec![("ns-first".to_string(), insert_then_remove.clone())],
        )))
        .unwrap();
        tx.try_send(MetaServerCommand::Remove(BlockHashBatch::from_entries(
            vec![
                ("ns-second".to_string(), remove_then_insert.clone()),
                ("ns-remove".to_string(), remove_only.clone()),
            ],
        )))
        .unwrap();
        tx.try_send(MetaServerCommand::Insert {
            batch: BlockHashBatch::single_namespace(
                "ns-second".to_string(),
                vec![remove_then_insert.clone()],
            ),
            apply_reclaimable_hint: true,
            generations: HashMap::new(),
        })
        .unwrap();
        tx.try_send(MetaServerCommand::Insert {
            batch: BlockHashBatch::single_namespace(
                "ns-insert".to_string(),
                vec![insert_only.clone()],
            ),
            apply_reclaimable_hint: true,
            generations: HashMap::new(),
        })
        .unwrap();

        let loop_task = tokio::spawn(registration_loop(
            rx,
            Arc::default(),
            addr.into(),
            LeaderChannel::new(),
            "node-a:50055".to_string(),
            Uuid::new_v4().to_string(),
            BackupReporter {
                read_cache: Weak::new(),
                state: Arc::default(),
                max_candidates: DEFAULT_BACKUP_MAX_CANDIDATES,
            },
        ));

        wait_for_count(&service.insert_notify, &service.insert_count, 2).await;
        wait_for_count(&service.remove_notify, &service.remove_count, 2).await;

        assert_eq!(
            collect_requests(&service.insert_requests),
            expected_requests(&[
                ("ns-second", remove_then_insert),
                ("ns-insert", insert_only),
            ])
        );
        assert_eq!(
            collect_requests(&service.remove_requests),
            expected_requests(&[("ns-first", insert_then_remove), ("ns-remove", remove_only)])
        );

        drop(tx);
        loop_task.await.unwrap();
        let _ = shutdown_tx.send(());
    }
}
