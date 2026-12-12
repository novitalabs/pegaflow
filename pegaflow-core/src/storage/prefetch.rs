// Per-request prefetch state machine. A single Mutex is sufficient because
// prefetch operations are per-query (low frequency, never a bottleneck).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use log::{info, warn};
use parking_lot::Mutex;
use tokio::task::JoinHandle;

#[cfg(feature = "rdma")]
use crate::backing::{FetchPurpose, RdmaFetchStore};
use crate::backing::{PrefetchResult, SsdBackingStore};
use crate::block::{BlockKey, PrefetchStatus, SealedBlock};
use crate::internode::MetaServerClient;
use crate::metrics::core_metrics;

use super::read_cache::ReadCache;
use super::tier_attribution::{
    AttributionSource, TierAttribution, record_cache_tier_block_requests,
};

const REMOTE_WAIT_POLL_INTERVAL: Duration = Duration::from_millis(10);
const REMOTE_WAIT_TIMEOUT: Duration = Duration::from_secs(30);

#[cfg(feature = "rdma")]
#[derive(Clone)]
pub(super) struct RdmaFetch(Arc<RdmaFetchStore>);
#[cfg(not(feature = "rdma"))]
#[derive(Clone)]
pub(super) struct RdmaFetch;

#[cfg(feature = "rdma")]
impl RdmaFetch {
    pub(super) fn new(store: Arc<RdmaFetchStore>) -> Self {
        Self(store)
    }

    async fn try_fetch_prefix(
        &self,
        req_id: &str,
        namespace: &str,
        remaining_hashes: &[Vec<u8>],
        require_full_prefix: bool,
        planned: impl Fn(usize),
    ) -> Option<(usize, PrefetchResult)> {
        let plan = self.0.query_plan(namespace, remaining_hashes).await?;
        let found = plan.block_count();
        if require_full_prefix && found != remaining_hashes.len() {
            return None;
        }
        planned(found);
        let blocks = self
            .0
            .fetch_plan(
                &plan,
                req_id,
                namespace,
                remaining_hashes,
                FetchPurpose::Prefix,
            )
            .await;
        if require_full_prefix && blocks.len() != found {
            // One planned segment served fewer blocks than the MetaServer
            // promised (stale advertisement or failed fetch). Keep the partial
            // result so poll_existing blacklists RDMA for this request instead
            // of the wait loop retrying the same fetch until timeout.
            warn!(
                "RDMA fetch returned fewer blocks than planned: req_id={} returned={} planned={}",
                req_id,
                blocks.len(),
                found
            );
        }
        Some((found, blocks))
    }

    async fn locate(
        &self,
        namespace: &str,
        hashes: &[Vec<u8>],
        owners: &mut HashMap<BlockKey, String>,
    ) {
        if let Some((found, plan)) = self.0.query_members(namespace, hashes).await {
            for (i, owner) in found.into_iter().zip(plan.owners()) {
                owners.insert(
                    BlockKey::new(namespace.to_owned(), hashes[i].clone()),
                    owner.to_owned(),
                );
            }
        }
    }

    async fn fetch_members(
        &self,
        id: &str,
        ns: &str,
        owner: String,
        hashes: &[Vec<u8>],
    ) -> PrefetchResult {
        let plan = crate::backing::rdma_fetch::FetchPlan::for_owner(owner, hashes.len());
        self.0
            .fetch_plan(&plan, id, ns, hashes, FetchPurpose::Members)
            .await
    }
}

#[cfg(not(feature = "rdma"))]
impl RdmaFetch {
    async fn locate(&self, _: &str, _: &[Vec<u8>], _: &mut HashMap<BlockKey, String>) {}

    async fn fetch_members(&self, _: &str, _: &str, _: String, _: &[Vec<u8>]) -> PrefetchResult {
        Vec::new()
    }

    async fn try_fetch_prefix(
        &self,
        _req_id: &str,
        _namespace: &str,
        _remaining_hashes: &[Vec<u8>],
        _require_full_prefix: bool,
        _planned: impl Fn(usize),
    ) -> Option<(usize, PrefetchResult)> {
        None
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PrefetchSource {
    Ssd,
    Rdma,
}

impl PrefetchSource {
    const fn as_attribution(self) -> AttributionSource {
        match self {
            Self::Ssd => AttributionSource::Ssd,
            Self::Rdma => AttributionSource::Rdma,
        }
    }
}

struct PrefetchEntry {
    handle: JoinHandle<PrefetchTaskResult>,
    started_at: Instant,
    /// Leading requested keys the task should end with: the resident run of
    /// its scan and the run it planned to fetch. Unset until it has a plan.
    planned: Arc<OnceLock<usize>>,
}

struct PrefetchTaskResult {
    source: Option<PrefetchSource>,
    found: usize,
    cache_inserts: PrefetchResult,
    ready_blocks: Vec<Arc<SealedBlock>>,
    /// Blocks of `ready_blocks` the first scan found resident.
    hit: usize,
    /// Requested keys after `ready_blocks`, in order.
    rest: Vec<BlockKey>,
    emit_tier_metrics: bool,
}

struct PrefixScan<'a> {
    req_id: &'a str,
    namespace: &'a str,
    hashes: &'a [Vec<u8>],
    emit_tier_metrics: bool,
    wait_for_full_prefix: bool,
}

struct PrefetchStart<'a> {
    req_id: &'a str,
    namespace: &'a str,
    remaining: &'a [BlockKey],
    prefix_blocks: Vec<Arc<SealedBlock>>,
    emit_tier_metrics: bool,
    wait_for_full_prefix: bool,
}

struct PrefetchTaskDeps {
    rdma_fetch: Option<RdmaFetch>,
    ssd_store: Option<Arc<SsdBackingStore>>,
    prefetch_state: Arc<Mutex<PrefetchState>>,
    max_prefetch_blocks: usize,
}

struct PrefetchTaskInput {
    req_id: String,
    namespace: String,
    remaining_keys: Vec<BlockKey>,
    prefix_blocks: Vec<Arc<SealedBlock>>,
    emit_tier_metrics: bool,
    wait_for_full_prefix: bool,
    planned: Arc<OnceLock<usize>>,
}

/// A membership fetch: unlike a prefix fetch, every key stands on its own.
struct MembersEntry {
    handle: JoinHandle<MembersResult>,
    started_at: Instant,
}

/// Blocks a membership fetch brought in, by the tier that served them.
#[derive(Default)]
struct MembersResult {
    rdma: PrefetchResult,
    /// Blocks the MetaServer said peers hold; `rdma` may come back shorter.
    rdma_planned: usize,
    ssd: PrefetchResult,
}

pub(crate) enum MembersPoll {
    /// No membership fetch of this id.
    Idle,
    Loading,
    /// The fetch ended; its blocks are now in the read cache.
    Done(MembersFetched),
}

/// Blocks a finished membership fetch brought in, by the tier that served them.
pub(crate) struct MembersFetched {
    pub(crate) rdma: PrefetchResult,
    pub(crate) ssd: PrefetchResult,
}

struct PrefetchState {
    active: HashMap<String, PrefetchEntry>,
    /// Membership fetches, by query id.
    members: HashMap<String, MembersEntry>,
    /// Reserved SSD prefetch budget for active background tasks.
    reserved_ssd_prefetch_blocks: usize,
    /// req_ids where the advertised RDMA owner served fewer blocks than the
    /// MetaServer promised (stale advertisement or failed fetch). Prevents
    /// re-triggering RDMA on every subsequent poll for the same request.
    failed_remote: HashMap<String, Instant>,
}

impl PrefetchState {
    fn remove_entry(&mut self, req_id: &str) -> Option<PrefetchEntry> {
        self.active.remove(req_id)
    }
}

struct SsdPrefetchReservation {
    state: Arc<Mutex<PrefetchState>>,
    blocks: usize,
}

impl Drop for SsdPrefetchReservation {
    fn drop(&mut self) {
        let mut state = self.state.lock();
        state.reserved_ssd_prefetch_blocks = state
            .reserved_ssd_prefetch_blocks
            .saturating_sub(self.blocks);
    }
}

pub(super) struct PrefetchScheduler {
    state: Arc<Mutex<PrefetchState>>,
    ssd_store: Option<Arc<SsdBackingStore>>,
    rdma_fetch: Option<RdmaFetch>,
    metaserver_client: Option<Arc<MetaServerClient>>,
    max_prefetch_blocks: usize,
}

impl PrefetchScheduler {
    pub(super) fn new(
        ssd_store: Option<Arc<SsdBackingStore>>,
        rdma_fetch: Option<RdmaFetch>,
        metaserver_client: Option<Arc<MetaServerClient>>,
        max_prefetch_blocks: usize,
    ) -> Self {
        Self {
            state: Arc::new(Mutex::new(PrefetchState {
                active: HashMap::new(),
                members: HashMap::new(),
                reserved_ssd_prefetch_blocks: 0,
                failed_remote: HashMap::new(),
            })),
            ssd_store,
            rdma_fetch,
            metaserver_client,
            max_prefetch_blocks,
        }
    }

    /// Candidates contain missing objects, deepest first. Start at most one
    /// fetch for this query, selecting a complete candidate across tiers.
    pub(super) fn start_members(&self, id: &str, candidates: MemberCandidates) -> bool {
        // As `start_prefetch_task`: a peer that served less than promised
        // for this id is not asked again.
        let rdma_fetch = {
            let state = self.state.lock();
            if state.members.contains_key(id) {
                return true;
            }
            self.rdma_fetch
                .as_ref()
                .filter(|_| !state.failed_remote.contains_key(id))
                .cloned()
        };
        if rdma_fetch.is_none() {
            // No MetaServer to wait on: answer at once when SSD holds none.
            let on_ssd = self.ssd_store.as_ref().is_some_and(|ssd| {
                ssd.contains_keys(candidates.required_keys(candidates.columns.len()))
                    .contains(&true)
            });
            if !on_ssd {
                return false;
            }
        }
        let deps = PrefetchTaskDeps {
            rdma_fetch,
            ssd_store: self.ssd_store.clone(),
            prefetch_state: Arc::clone(&self.state),
            max_prefetch_blocks: self.max_prefetch_blocks,
        };
        let mut state = self.state.lock();
        if state.members.contains_key(id) {
            return true;
        }
        let task_id = id.to_string();
        let handle = tokio::spawn(async move { run_members_task(deps, task_id, candidates).await });
        state.members.insert(
            id.to_string(),
            MembersEntry {
                handle,
                started_at: Instant::now(),
            },
        );
        true
    }

    /// Poll the membership fetch of `id`. A finished one enters the read
    /// cache, and the blocks peers served are announced like local ones.
    pub(super) async fn poll_members(&self, read_cache: &ReadCache, id: &str) -> MembersPoll {
        let entry = {
            let mut state = self.state.lock();
            match state.members.get(id) {
                None => return MembersPoll::Idle,
                Some(e) if !e.handle.is_finished() => return MembersPoll::Loading,
                Some(_) => state.members.remove(id).expect("checked above"),
            }
        };
        let result = entry.handle.await.unwrap_or_else(|e| {
            warn!("Membership prefetch task failed for id={id}: {e}");
            MembersResult::default()
        });
        // As in `poll_existing`: don't ask the peers again for this id.
        if result.rdma.len() < result.rdma_planned {
            self.state
                .lock()
                .failed_remote
                .insert(id.to_string(), Instant::now());
            info!(
                "RDMA membership fetch returned fewer blocks than expected: id={id} returned={} expected={}",
                result.rdma.len(),
                result.rdma_planned
            );
        }
        // As in `poll_existing`: SSD-served blocks were registered when saved here.
        let resident = read_cache.batch_insert_refs(&result.rdma);
        if let Some(client) = &self.metaserver_client {
            for group in resident.chunk_by(|a, b| a.namespace == b.namespace) {
                client.try_register_namespace_without_reclaim_hint(
                    group[0].namespace.clone(),
                    group.iter().map(|k| k.hash.clone()).collect(),
                );
            }
        }
        read_cache.batch_insert(result.ssd.clone());
        MembersPoll::Done(MembersFetched {
            rdma: result.rdma,
            ssd: result.ssd,
        })
    }

    /// Leading keys of `keys` the running prefix fetch of `req_id` should end
    /// with: its plan and the resident run behind it, which a finished fetch
    /// attaches. None until the fetch has a plan.
    pub(super) fn planned_prefix(
        &self,
        read_cache: &ReadCache,
        req_id: &str,
        keys: &[BlockKey],
    ) -> Option<usize> {
        let fetched = *self.state.lock().active.get(req_id)?.planned.get()?;
        let tail = read_cache
            .contains_keys(keys.get(fetched..)?)
            .into_iter()
            .take_while(|&resident| resident)
            .count();
        Some(fetched + tail)
    }

    pub(super) async fn check_and_prefetch(
        &self,
        read_cache: &ReadCache,
        req_id: &str,
        namespace: &str,
        hashes: &[Vec<u8>],
        wait_for_full_prefix: bool,
    ) -> PrefetchStatus {
        // Default: this call may be the first decision and should attribute.
        match self.poll_existing(read_cache, req_id).await {
            PollResult::NoActivePrefetch => {}
            PollResult::StillLoading => {
                return PrefetchStatus::Loading;
            }
            PollResult::Ready(status) => return status,
        }

        self.full_prefix_scan(
            read_cache,
            PrefixScan {
                req_id,
                namespace,
                hashes,
                emit_tier_metrics: true,
                wait_for_full_prefix,
            },
        )
        .await
    }

    async fn poll_existing(&self, read_cache: &ReadCache, req_id: &str) -> PollResult {
        let entry = {
            let mut state = self.state.lock();
            let Some(entry) = state.active.get(req_id) else {
                return PollResult::NoActivePrefetch;
            };
            if !entry.handle.is_finished() {
                return PollResult::StillLoading;
            }
            state
                .remove_entry(req_id)
                .expect("active entry must exist after readiness check")
        };

        let result = match entry.handle.await {
            Ok(result) => result,
            Err(err) => {
                warn!("Prefetch task failed for req_id={}: {}", req_id, err);
                PrefetchTaskResult {
                    source: None,
                    found: 0,
                    cache_inserts: Vec::new(),
                    ready_blocks: Vec::new(),
                    hit: 0,
                    rest: Vec::new(),
                    emit_tier_metrics: false,
                }
            }
        };

        // RDMA remote node can return fewer blocks than MetaServer promised
        // (likely evicted). Don't re-trigger RDMA on subsequent scans.
        if result.source == Some(PrefetchSource::Rdma)
            && result.cache_inserts.len() < result.found
            && result.found > 0
        {
            self.state
                .lock()
                .failed_remote
                .insert(req_id.to_string(), Instant::now());
            info!(
                "RDMA prefetch returned fewer blocks than expected: req_id={} returned={} expected={}",
                req_id,
                result.cache_inserts.len(),
                result.found
            );
        }

        // RDMA-fetched blocks that survive cache admission are now resident on
        // this node. Keep them retained, like local inserts, so a later cache
        // pressure event does not prefer them over blocks exposed as P2P
        // sources. Re-advertise only those resident blocks to the MetaServer
        // so peers can discover and fetch from here too. SSD prefetch is
        // skipped: those blocks were already registered by this node's own save
        // path, and eviction explicitly unregisters them.
        let rdma_registration = if result.source == Some(PrefetchSource::Rdma) {
            let resident_keys = read_cache.batch_insert_refs(&result.cache_inserts);
            rdma_registration_from_resident_keys(result.source, &resident_keys)
        } else {
            read_cache.batch_insert(result.cache_inserts);
            None
        };

        if let Some(client) = &self.metaserver_client
            && let Some((namespace, hashes)) = rdma_registration
        {
            client.try_register_namespace_without_reclaim_hint(namespace, hashes);
        }

        // A fetch ends at the first key no backing tier holds, and a peer plan
        // never counts this node's own copies: blocks past the fetched run can
        // still be resident here. Look once.
        let mut blocks = result.ready_blocks;
        let total = blocks.len() + result.rest.len();
        let fetched = blocks.len() - result.hit;
        let (tail, tail_blocks) = read_cache.get_prefix_blocks(&result.rest);
        blocks.extend(tail_blocks);
        record_tier_attribution(
            total,
            result.hit + tail,
            fetched,
            result.source.map(PrefetchSource::as_attribution),
            result.emit_tier_metrics,
        );

        PollResult::Ready(PrefetchStatus::Ready {
            missing: total - blocks.len(),
            blocks,
        })
    }

    async fn full_prefix_scan(
        &self,
        read_cache: &ReadCache,
        scan: PrefixScan<'_>,
    ) -> PrefetchStatus {
        let total_start = Instant::now();

        let key_build_start = Instant::now();
        let keys: Vec<BlockKey> = scan
            .hashes
            .iter()
            .map(|hash| BlockKey::new(scan.namespace.to_string(), hash.clone()))
            .collect();
        let key_build = key_build_start.elapsed();

        let cache_scan_start = Instant::now();
        let (hit, prefix_blocks) = read_cache.get_prefix_blocks(&keys);
        let cache_scan = cache_scan_start.elapsed();
        let remaining = &keys[hit..];

        let task_start = Instant::now();
        let task_started = !remaining.is_empty()
            && self.start_prefetch_task(PrefetchStart {
                req_id: scan.req_id,
                namespace: scan.namespace,
                remaining,
                prefix_blocks: prefix_blocks.clone(),
                emit_tier_metrics: scan.emit_tier_metrics,
                wait_for_full_prefix: scan.wait_for_full_prefix,
            });
        let task_schedule = task_start.elapsed();

        if task_started {
            info!(
                "Prefetch scheduling timing: req_id={} total_keys={} hit={} remaining={} key_build={:?} cache_scan={:?} task_schedule={:?} total={:?}",
                scan.req_id,
                keys.len(),
                hit,
                remaining.len(),
                key_build,
                cache_scan,
                task_schedule,
                total_start.elapsed()
            );
            PrefetchStatus::Loading
        } else {
            let missing = keys.len() - hit;
            record_tier_attribution(
                keys.len(),
                hit,
                /* loading = */ 0,
                /* loading_source = */ None,
                scan.emit_tier_metrics,
            );

            info!(
                "Prefetch local-hit timing: req_id={} total_keys={} hit={} missing={} key_build={:?} cache_scan={:?} task_schedule={:?} total={:?}",
                scan.req_id,
                keys.len(),
                hit,
                missing,
                key_build,
                cache_scan,
                task_schedule,
                total_start.elapsed()
            );
            PrefetchStatus::Ready {
                blocks: prefix_blocks,
                missing,
            }
        }
    }

    fn start_prefetch_task(&self, start: PrefetchStart<'_>) -> bool {
        if start.remaining.is_empty() {
            return false;
        }

        let mut state = self.state.lock();
        if state.active.contains_key(start.req_id) {
            return true;
        }

        let rdma_fetch = self
            .rdma_fetch
            .as_ref()
            .filter(|_| !state.failed_remote.contains_key(start.req_id))
            .cloned();

        if rdma_fetch.is_none() && self.ssd_store.is_none() {
            return false;
        }

        let planned = Arc::new(OnceLock::new());
        let deps = PrefetchTaskDeps {
            rdma_fetch,
            ssd_store: self.ssd_store.clone(),
            prefetch_state: Arc::clone(&self.state),
            max_prefetch_blocks: self.max_prefetch_blocks,
        };
        let input = PrefetchTaskInput {
            req_id: start.req_id.to_string(),
            namespace: start.namespace.to_string(),
            remaining_keys: start.remaining.to_vec(),
            prefix_blocks: start.prefix_blocks,
            emit_tier_metrics: start.emit_tier_metrics,
            wait_for_full_prefix: start.wait_for_full_prefix,
            planned: Arc::clone(&planned),
        };

        let handle = tokio::spawn(async move { run_prefetch_task(deps, input).await });

        state.active.insert(
            start.req_id.to_string(),
            PrefetchEntry {
                handle,
                started_at: Instant::now(),
                planned,
            },
        );
        true
    }

    /// Drop stale active entries and sweep old `failed_remote` entries.
    ///
    /// Dropping a `JoinHandle` detaches the task; it keeps running so RDMA
    /// transfer locks can still be released by the normal completion path.
    pub(super) fn gc_stale_entries(
        &self,
        active_max_age: std::time::Duration,
        failed_remote_max_age: std::time::Duration,
    ) -> (usize, usize) {
        let mut state = self.state.lock();
        let active_before = state.active.len();
        state
            .active
            .retain(|_, entry| entry.started_at.elapsed() < active_max_age);
        let members_before = state.members.len();
        state
            .members
            .retain(|_, entry| entry.started_at.elapsed() < active_max_age);
        let active_removed =
            active_before - state.active.len() + members_before - state.members.len();

        let failed_before = state.failed_remote.len();
        state
            .failed_remote
            .retain(|_, ts| ts.elapsed() < failed_remote_max_age);
        (active_removed, failed_before - state.failed_remote.len())
    }
}

/// Attribute this `query_prefetch` decision. Skips attribution when:
/// * `emit_tier_metrics == false` (e.g. post-completion fall-through);
/// * `total` is zero (no decision to attribute).
fn record_tier_attribution(
    total: usize,
    hit: usize,
    loading: usize,
    loading_source: Option<AttributionSource>,
    emit_tier_metrics: bool,
) {
    if !emit_tier_metrics || total == 0 {
        return;
    }
    let attribution = TierAttribution::classify(total, hit, loading, loading_source);
    record_cache_tier_block_requests(total, attribution);
}

fn reserve_ssd_prefetch_slots(
    state: Arc<Mutex<PrefetchState>>,
    max_prefetch_blocks: usize,
    requested: usize,
    require_full: bool,
) -> Option<(usize, SsdPrefetchReservation)> {
    if requested == 0 {
        return None;
    }

    let mut guard = state.lock();
    let available = max_prefetch_blocks.saturating_sub(guard.reserved_ssd_prefetch_blocks);

    if available == 0 || (require_full && available < requested) {
        core_metrics()
            .ssd_prefetch_backpressure_blocks
            .add(requested as u64, &[]);
        return None;
    }

    let reserved = requested.min(available);
    let skipped = requested - reserved;
    if skipped > 0 {
        core_metrics()
            .ssd_prefetch_backpressure_blocks
            .add(skipped as u64, &[]);
    }

    guard.reserved_ssd_prefetch_blocks += reserved;
    drop(guard);

    Some((
        reserved,
        SsdPrefetchReservation {
            state,
            blocks: reserved,
        },
    ))
}

/// `found` leading keys of `remaining_keys` were planned from `source`;
/// `cache_inserts` holds the ones that arrived.
fn build_ready_result(
    prefix_blocks: Vec<Arc<SealedBlock>>,
    source: Option<PrefetchSource>,
    found: usize,
    mut remaining_keys: Vec<BlockKey>,
    cache_inserts: PrefetchResult,
    emit_tier_metrics: bool,
) -> PrefetchTaskResult {
    let hit = prefix_blocks.len();
    let mut ready_blocks = prefix_blocks;
    let inserts_by_key: HashMap<_, _> = cache_inserts
        .iter()
        .map(|(key, block)| (key, block))
        .collect();
    ready_blocks.extend(
        remaining_keys[..found]
            .iter()
            .map_while(|key| inserts_by_key.get(key).map(|block| Arc::clone(*block))),
    );
    let rest = remaining_keys.split_off(ready_blocks.len() - hit);
    PrefetchTaskResult {
        source,
        found,
        cache_inserts,
        ready_blocks,
        hit,
        rest,
        emit_tier_metrics,
    }
}

fn rdma_registration_from_resident_keys(
    source: Option<PrefetchSource>,
    resident_keys: &[BlockKey],
) -> Option<(String, Vec<Vec<u8>>)> {
    if source != Some(PrefetchSource::Rdma) || resident_keys.is_empty() {
        return None;
    }

    let namespace = resident_keys[0].namespace.clone();
    let hashes = resident_keys.iter().map(|key| key.hash.clone()).collect();
    Some((namespace, hashes))
}

async fn run_prefetch_task(deps: PrefetchTaskDeps, input: PrefetchTaskInput) -> PrefetchTaskResult {
    let PrefetchTaskInput {
        req_id,
        namespace,
        remaining_keys,
        prefix_blocks,
        emit_tier_metrics,
        wait_for_full_prefix,
        planned: plan,
    } = input;
    let remaining_hashes: Vec<Vec<u8>> = remaining_keys.iter().map(|k| k.hash.clone()).collect();
    let hit = prefix_blocks.len();
    let planned = |found: usize| {
        let _ = plan.set(hit + found);
    };

    if let Some(rdma) = deps.rdma_fetch.as_ref()
        && let Some((found, blocks)) = rdma
            .try_fetch_prefix(
                &req_id,
                &namespace,
                &remaining_hashes,
                wait_for_full_prefix,
                &planned,
            )
            .await
    {
        return build_ready_result(
            prefix_blocks,
            Some(PrefetchSource::Rdma),
            found,
            remaining_keys,
            blocks,
            emit_tier_metrics,
        );
    }

    if let Some(ssd) = deps.ssd_store.as_ref() {
        let found = ssd.prefix_len(&remaining_keys);
        if (!wait_for_full_prefix || found == remaining_keys.len())
            && let Some((reserved, _reservation)) = reserve_ssd_prefetch_slots(
                Arc::clone(&deps.prefetch_state),
                deps.max_prefetch_blocks,
                found,
                wait_for_full_prefix,
            )
        {
            planned(reserved);
            let keys = remaining_keys[..reserved].to_vec();
            let (found, blocks) = ssd.prefetch_prefix(keys).await;
            // wait_for_full_prefix is all-or-nothing: a partial SSD result
            // (backpressured reservation or short read) must not let the
            // caller proceed with a partial prefix.
            if found > 0 && (!wait_for_full_prefix || found == remaining_keys.len()) {
                return build_ready_result(
                    prefix_blocks,
                    Some(PrefetchSource::Ssd),
                    found,
                    remaining_keys,
                    blocks,
                    emit_tier_metrics,
                );
            }
        }
    }

    if wait_for_full_prefix && let Some(rdma) = deps.rdma_fetch {
        let started_at = Instant::now();
        while started_at.elapsed() < REMOTE_WAIT_TIMEOUT {
            tokio::time::sleep(REMOTE_WAIT_POLL_INTERVAL).await;
            if let Some((found, blocks)) = rdma
                .try_fetch_prefix(&req_id, &namespace, &remaining_hashes, true, &planned)
                .await
            {
                return build_ready_result(
                    prefix_blocks,
                    Some(PrefetchSource::Rdma),
                    found,
                    remaining_keys,
                    blocks,
                    emit_tier_metrics,
                );
            }
        }
        warn!(
            "Timed out waiting for remote prefix: req_id={} timeout_secs={}",
            req_id,
            REMOTE_WAIT_TIMEOUT.as_secs()
        );
    }

    build_ready_result(
        prefix_blocks,
        None,
        0,
        remaining_keys,
        Vec::new(),
        emit_tier_metrics,
    )
}

/// One table entry per page. Columns index windows in that table, so adjacent
/// endpoints can refer to the same pages without copying their keys.
pub(crate) struct MemberCandidates {
    pub(crate) missing: Vec<Option<BlockKey>>,
    pub(crate) columns: Vec<Vec<Range<usize>>>,
}

impl MemberCandidates {
    fn required_keys(&self, columns: usize) -> impl Iterator<Item = &BlockKey> {
        let mut boundaries = vec![0isize; self.missing.len() + 1];
        for r in self.columns[..columns].iter().flatten() {
            boundaries[r.start] += 1;
            boundaries[r.end] -= 1;
        }
        let mut active = isize::from(self.columns.is_empty());
        self.missing
            .iter()
            .zip(boundaries)
            .filter_map(move |(key, delta)| {
                active += delta;
                if active > 0 { key.as_ref() } else { None }
            })
    }
}

/// Count flagged pages per column in time proportional to the page table and
/// the number of ranges, independent of the length of overlapping windows.
pub(crate) fn column_counts(
    columns: &[Vec<Range<usize>>],
    flags: impl Iterator<Item = bool>,
) -> Vec<usize> {
    let mut counts = vec![0usize];
    for flag in flags {
        counts.push(counts[counts.len() - 1] + usize::from(flag));
    }
    columns
        .iter()
        .map(|ranges| ranges.iter().map(|r| counts[r.end] - counts[r.start]).sum())
        .collect()
}

impl SsdPrefetchReservation {
    /// Keep the deepest complete column that fits. A local fallback stays
    /// reserved while looking up peers; a deeper winner replaces it atomically.
    fn select_column(&mut self, costs: &[usize], missing: &[usize], limit: usize) -> Option<usize> {
        let mut state = self.state.lock();
        let other = state.reserved_ssd_prefetch_blocks - self.blocks;
        let available = limit.saturating_sub(other);
        let mut refused = 0;
        let selected = costs.iter().zip(missing).position(|(&cost, &missing)| {
            if missing != 0 {
                return false;
            }
            if cost > available {
                refused = refused.max(cost);
                return false;
            }
            true
        });
        if refused != 0 {
            core_metrics()
                .ssd_prefetch_backpressure_blocks
                .add(refused as u64, &[]);
        }
        if let Some(i) = selected {
            self.blocks = costs[i];
            state.reserved_ssd_prefetch_blocks = other + self.blocks;
        }
        selected
    }
}

async fn run_members_task(
    deps: PrefetchTaskDeps,
    id: String,
    candidates: MemberCandidates,
) -> MembersResult {
    let mut out = MembersResult::default();
    let columns = &candidates.columns;
    let independent = columns.is_empty();
    let on_disk: HashSet<&BlockKey> = deps
        .ssd_store
        .as_ref()
        .map(|ssd| {
            let required: Vec<_> = candidates.required_keys(columns.len()).collect();
            let hits = ssd.contains_keys(required.iter().copied());
            required
                .into_iter()
                .zip(hits)
                .filter_map(|(k, hit)| hit.then_some(k))
                .collect()
        })
        .unwrap_or_default();
    let flags = |key: &Option<BlockKey>| key.as_ref().is_some_and(|k| on_disk.contains(k));
    let costs = column_counts(columns, candidates.missing.iter().map(flags));
    let mut reservation = SsdPrefetchReservation {
        state: Arc::clone(&deps.prefetch_state),
        blocks: 0,
    };
    let mut owners = HashMap::new();
    let missing_counts = |cols: &[Vec<Range<usize>>], owners: &HashMap<BlockKey, String>| {
        column_counts(
            cols,
            candidates.missing.iter().map(|key| {
                key.as_ref()
                    .is_some_and(|k| !on_disk.contains(k) && !owners.contains_key(k))
            }),
        )
    };
    let mut selected = reservation.select_column(
        &costs,
        &missing_counts(columns, &owners),
        deps.max_prefetch_blocks,
    );
    let deeper = selected.unwrap_or(columns.len());
    if let Some(rdma) = &deps.rdma_fetch
        && (deeper > 0 || independent)
    {
        let mut by_ns = BTreeMap::<&str, Vec<Vec<u8>>>::new();
        for key in candidates
            .required_keys(deeper)
            .filter(|key| !on_disk.contains(key))
        {
            by_ns
                .entry(&key.namespace)
                .or_default()
                .push(key.hash.clone());
        }
        for (ns, hashes) in by_ns {
            rdma.locate(ns, &hashes, &mut owners).await;
        }
        if !owners.is_empty() && !independent {
            selected = reservation
                .select_column(
                    &costs[..deeper],
                    &missing_counts(&columns[..deeper], &owners),
                    deps.max_prefetch_blocks,
                )
                .or(selected);
        }
    }
    let all = 0..candidates.missing.len();
    let ranges = if independent {
        std::slice::from_ref(&all)
    } else if let Some(i) = selected {
        columns[i].as_slice()
    } else {
        return out;
    };
    let mut on_ssd = Vec::new();
    let mut peers = BTreeMap::<(&str, &str), Vec<Vec<u8>>>::new();
    for i in ranges.iter().cloned().flatten() {
        if let Some(key) = &candidates.missing[i] {
            if on_disk.contains(key) {
                on_ssd.push(key.clone());
            } else if let Some(owner) = owners.get(key) {
                peers
                    .entry((&key.namespace, owner))
                    .or_default()
                    .push(key.hash.clone());
            }
        }
    }
    if let Some(ssd) = &deps.ssd_store
        && !on_ssd.is_empty()
    {
        let _partial_reservation = if independent {
            let (reserved, guard) = reserve_ssd_prefetch_slots(
                Arc::clone(&deps.prefetch_state),
                deps.max_prefetch_blocks,
                on_ssd.len(),
                false,
            )
            .unzip();
            on_ssd.truncate(reserved.unwrap_or(0));
            guard
        } else {
            None
        };
        let needed = on_ssd.len();
        out.ssd = ssd.prefetch_prefix(on_ssd).await.1;
        if !independent && out.ssd.len() != needed {
            return out;
        }
    }
    drop(reservation);
    if let Some(rdma) = &deps.rdma_fetch {
        for ((ns, owner), hashes) in peers {
            out.rdma_planned += hashes.len();
            out.rdma
                .extend(rdma.fetch_members(&id, ns, owner.to_owned(), &hashes).await);
        }
    }
    out
}

enum PollResult {
    NoActivePrefetch,
    StillLoading,
    Ready(PrefetchStatus),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(n: u8) -> BlockKey {
        BlockKey::new("ns".to_string(), vec![n])
    }

    #[test]
    fn member_fallback_fits_remaining_ssd_budget_and_can_be_replaced_by_peer_hit() {
        let pool = PrefetchScheduler::new(None, None, None, 1).state;
        let mut reservation = SsdPrefetchReservation {
            state: Arc::clone(&pool),
            blocks: 0,
        };
        let costs = [2, 0, 1];
        // First column requires two SSD slots; the second needs a peer.
        assert_eq!(reservation.select_column(&costs, &[0, 1, 0], 1), Some(2));
        assert_eq!(pool.lock().reserved_ssd_prefetch_blocks, 1);
        assert_eq!(reservation.select_column(&costs[..2], &[0, 0], 1), Some(1));
        assert_eq!(pool.lock().reserved_ssd_prefetch_blocks, 0);
    }

    fn block() -> Arc<SealedBlock> {
        Arc::new(SealedBlock::from_slots(Vec::new()))
    }

    #[test]
    fn ready_result_rebuilds_prefix_in_requested_key_order() {
        let local = block();
        let k1 = key(1);
        let k2 = key(2);
        let k3 = key(3);
        let b1 = block();
        let b2 = block();
        let b3 = block();

        let result = build_ready_result(
            vec![Arc::clone(&local)],
            Some(PrefetchSource::Ssd),
            3,
            vec![k1.clone(), k2.clone(), k3.clone()],
            vec![
                (k2, Arc::clone(&b2)),
                (k1, Arc::clone(&b1)),
                (k3, Arc::clone(&b3)),
            ],
            true,
        );

        assert_eq!(result.ready_blocks.len(), 4);
        assert!(Arc::ptr_eq(&result.ready_blocks[0], &local));
        assert!(Arc::ptr_eq(&result.ready_blocks[1], &b1));
        assert!(Arc::ptr_eq(&result.ready_blocks[2], &b2));
        assert!(Arc::ptr_eq(&result.ready_blocks[3], &b3));
        assert!(result.rest.is_empty());
        assert_eq!(result.cache_inserts.len(), 3);
    }

    #[test]
    fn ready_result_stops_at_first_missing_prefetch_key() {
        let k1 = key(1);
        let k2 = key(2);
        let k3 = key(3);
        let b1 = block();
        let b3 = block();

        let result = build_ready_result(
            Vec::new(),
            Some(PrefetchSource::Ssd),
            3,
            vec![k1.clone(), k2.clone(), k3.clone()],
            vec![(k3.clone(), b3), (k1, Arc::clone(&b1))],
            true,
        );

        assert_eq!(result.ready_blocks.len(), 1);
        assert!(Arc::ptr_eq(&result.ready_blocks[0], &b1));
        assert_eq!(result.rest, [k2, k3]);
        assert_eq!(result.cache_inserts.len(), 2);
    }

    #[test]
    fn rdma_registration_uses_only_resident_keys() {
        let k1 = key(1);
        let k3 = key(3);

        let (namespace, hashes) =
            rdma_registration_from_resident_keys(Some(PrefetchSource::Rdma), &[k1, k3])
                .expect("RDMA resident keys should register");

        assert_eq!(namespace, "ns");
        assert_eq!(hashes, vec![vec![1], vec![3]]);
    }

    #[test]
    fn rdma_registration_skips_ssd_and_empty_resident_keys() {
        let k1 = key(1);

        assert!(rdma_registration_from_resident_keys(Some(PrefetchSource::Ssd), &[k1]).is_none());
        assert!(rdma_registration_from_resident_keys(Some(PrefetchSource::Rdma), &[]).is_none());
        assert!(rdma_registration_from_resident_keys(None, &[]).is_none());
    }

    /// Feed a finished prefetch task with the given outcome through
    /// `poll_existing`.
    async fn poll_finished(
        scheduler: &PrefetchScheduler,
        read_cache: &ReadCache,
        result: PrefetchTaskResult,
    ) -> PollResult {
        let handle = tokio::spawn(async move { result });
        while !handle.is_finished() {
            tokio::task::yield_now().await;
        }
        scheduler.state.lock().active.insert(
            "req".to_string(),
            PrefetchEntry {
                handle,
                started_at: Instant::now(),
                planned: Arc::default(),
            },
        );
        scheduler.poll_existing(read_cache, "req").await
    }

    async fn poll_outcome_blacklists_req(
        source: Option<PrefetchSource>,
        found: usize,
        inserts: usize,
    ) -> bool {
        let scheduler = PrefetchScheduler::new(None, None, None, 16);
        let read_cache = ReadCache::new(1 << 20, false, None);
        let result = PrefetchTaskResult {
            source,
            found,
            cache_inserts: (0..inserts).map(|i| (key(i as u8), block())).collect(),
            ready_blocks: Vec::new(),
            hit: 0,
            rest: Vec::new(),
            emit_tier_metrics: false,
        };

        let _ = poll_finished(&scheduler, &read_cache, result).await;

        scheduler.state.lock().failed_remote.contains_key("req")
    }

    #[tokio::test]
    async fn finished_fetch_attaches_the_resident_tail() {
        // A peer served key 0 and nothing else; key 1 is resident here.
        let scheduler = PrefetchScheduler::new(None, None, None, 16);
        let read_cache = ReadCache::new(1 << 20, false, None);
        let tail = block();
        read_cache.batch_insert(vec![(key(1), Arc::clone(&tail))]);
        let result = build_ready_result(
            Vec::new(),
            Some(PrefetchSource::Rdma),
            1,
            vec![key(0), key(1), key(2)],
            vec![(key(0), block())],
            false,
        );

        let PollResult::Ready(PrefetchStatus::Ready { blocks, missing }) =
            poll_finished(&scheduler, &read_cache, result).await
        else {
            panic!("a finished task must be ready");
        };

        assert_eq!(blocks.len(), 2);
        assert!(Arc::ptr_eq(&blocks[1], &tail));
        assert_eq!(missing, 1);
    }

    #[tokio::test]
    async fn planned_prefix_is_the_plan_and_the_resident_run_behind_it() {
        // The scan hit key 0 and the task planned key 1; key 2 is resident here.
        let scheduler = PrefetchScheduler::new(None, None, None, 16);
        let read_cache = ReadCache::new(1 << 20, false, None);
        read_cache.batch_insert(vec![(key(2), block())]);
        let planned = Arc::new(OnceLock::new());
        scheduler.state.lock().active.insert(
            "req".to_string(),
            PrefetchEntry {
                handle: tokio::spawn(std::future::pending()),
                started_at: Instant::now(),
                planned: Arc::clone(&planned),
            },
        );
        let keys = [key(0), key(1), key(2), key(3)];

        // Nothing to report until the task has a plan.
        assert_eq!(scheduler.planned_prefix(&read_cache, "req", &keys), None);
        planned.set(2).unwrap();
        assert_eq!(scheduler.planned_prefix(&read_cache, "req", &keys), Some(3));
    }

    #[tokio::test]
    async fn short_rdma_result_blacklists_request() {
        // Partial prefix and total failure both mean the advertised owner
        // could not serve what the MetaServer promised.
        assert!(poll_outcome_blacklists_req(Some(PrefetchSource::Rdma), 3, 2).await);
        assert!(poll_outcome_blacklists_req(Some(PrefetchSource::Rdma), 3, 0).await);
    }

    #[tokio::test]
    async fn full_or_non_rdma_result_does_not_blacklist() {
        assert!(!poll_outcome_blacklists_req(Some(PrefetchSource::Rdma), 3, 3).await);
        assert!(!poll_outcome_blacklists_req(Some(PrefetchSource::Ssd), 3, 2).await);
        assert!(!poll_outcome_blacklists_req(None, 0, 0).await);
    }

    async fn members_outcome_blacklists_id(planned: usize, returned: usize) -> bool {
        let scheduler = PrefetchScheduler::new(None, None, None, 16);
        let read_cache = ReadCache::new(1 << 20, false, None);
        let result = MembersResult {
            rdma: (0..returned).map(|i| (key(i as u8), block())).collect(),
            rdma_planned: planned,
            ssd: Vec::new(),
        };
        let handle = tokio::spawn(async move { result });
        while !handle.is_finished() {
            tokio::task::yield_now().await;
        }
        scheduler.state.lock().members.insert(
            "q".to_string(),
            MembersEntry {
                handle,
                started_at: Instant::now(),
            },
        );

        assert!(matches!(
            scheduler.poll_members(&read_cache, "q").await,
            MembersPoll::Done(_)
        ));
        scheduler.state.lock().failed_remote.contains_key("q")
    }

    #[tokio::test]
    async fn short_rdma_membership_fetch_blacklists_its_id() {
        // Same rule as the prefix path: fewer blocks than the MetaServer
        // promised, including none, keeps peers out of later fetches.
        assert!(members_outcome_blacklists_id(3, 2).await);
        assert!(members_outcome_blacklists_id(3, 0).await);
        assert!(!members_outcome_blacklists_id(3, 3).await);
        assert!(!members_outcome_blacklists_id(0, 0).await);
    }

    #[test]
    fn gc_sweeps_only_expired_failed_remote_entries() {
        let scheduler = PrefetchScheduler::new(None, None, None, 16);
        scheduler
            .state
            .lock()
            .failed_remote
            .insert("req".to_string(), Instant::now());

        let (_, swept) = scheduler.gc_stale_entries(Duration::ZERO, Duration::from_secs(60));
        assert_eq!(swept, 0);

        let (_, swept) = scheduler.gc_stale_entries(Duration::ZERO, Duration::ZERO);
        assert_eq!(swept, 1);
        assert!(scheduler.state.lock().failed_remote.is_empty());
    }

    #[test]
    fn strict_ssd_reservation_is_all_or_nothing() {
        let state = Arc::new(Mutex::new(PrefetchState {
            active: HashMap::new(),
            members: HashMap::new(),
            reserved_ssd_prefetch_blocks: 0,
            failed_remote: HashMap::new(),
        }));
        let (_n, hold) = reserve_ssd_prefetch_slots(Arc::clone(&state), 10, 6, false)
            .expect("reservation within capacity should succeed");
        // 4 of 10 slots remain.

        // Strict request above availability is denied and reserves nothing.
        assert!(reserve_ssd_prefetch_slots(Arc::clone(&state), 10, 5, true).is_none());
        assert_eq!(state.lock().reserved_ssd_prefetch_blocks, 6);

        // Strict request within availability reserves the full amount.
        let (reserved, hold2) = reserve_ssd_prefetch_slots(Arc::clone(&state), 10, 4, true)
            .expect("exact reservation should succeed");
        assert_eq!(reserved, 4);
        assert_eq!(state.lock().reserved_ssd_prefetch_blocks, 10);
        drop(hold2);

        // Non-strict still reserves partially when the full amount is denied.
        let (reserved, _hold3) = reserve_ssd_prefetch_slots(Arc::clone(&state), 10, 5, false)
            .expect("partial reservation should succeed");
        assert_eq!(reserved, 4);
        drop(hold);
    }
}
