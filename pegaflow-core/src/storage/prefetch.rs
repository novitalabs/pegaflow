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
use super::tier_attribution::{PrefetchSource, TierAttribution};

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

    async fn fetch_from_owner(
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

    async fn fetch_from_owner(&self, _: &str, _: &str, _: String, _: &[Vec<u8>]) -> PrefetchResult {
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

struct PrefetchEntry {
    total: usize,
    handle: JoinHandle<PrefetchTaskResult>,
    started_at: Instant,
    /// Leading requested keys the task should end with: the resident run of
    /// its scan and the run it planned to fetch. Unset until it has a plan.
    planned: Arc<OnceLock<usize>>,
}

#[derive(Default)]
struct PrefetchTaskResult {
    source: Option<PrefetchSource>,
    /// Blocks the backing tier planned to supply.
    found: usize,
    cache_inserts: PrefetchResult,
    ready_blocks: Vec<Arc<SealedBlock>>,
    /// Blocks the backing tier contributed to `ready_blocks`.
    fetched: usize,
    /// Only keep keys that can extend a completed fetch on the next poll.
    tail_keys: Vec<BlockKey>,
}

struct PrefetchTaskDeps {
    rdma_fetch: Option<RdmaFetch>,
    ssd_store: Option<Arc<SsdBackingStore>>,
    prefetch_state: Arc<Mutex<PrefetchState>>,
    max_prefetch_blocks: usize,
}

struct PrefetchTaskInput {
    req_id: String,
    remaining_keys: Vec<BlockKey>,
    prefix_blocks: Vec<Arc<SealedBlock>>,
    wait_for_full_prefix: bool,
    planned: Arc<OnceLock<usize>>,
}

/// An in-flight fetch for one recovery point.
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
        let tail = read_cache.resident_prefix_len(keys.get(fetched..)?);
        Some(fetched + tail)
    }

    async fn poll_existing(&self, read_cache: &ReadCache, req_id: &str) -> Option<PrefetchStatus> {
        let entry = {
            let mut state = self.state.lock();
            let entry = state.active.get(req_id)?;
            if !entry.handle.is_finished() {
                return Some(PrefetchStatus::Loading);
            }
            state.active.remove(req_id)?
        };

        let mut result = entry.handle.await.unwrap_or_else(|err| {
            warn!("Prefetch task failed for req_id={req_id}: {err}");
            PrefetchTaskResult::default()
        });

        // RDMA remote node can return fewer blocks than MetaServer promised
        // (likely evicted). Don't re-trigger RDMA on subsequent scans.
        if result.source == Some(PrefetchSource::Rdma) && result.cache_inserts.len() < result.found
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

        // Resolve the lease before cache admission can reject a fetched block
        // or make it look like a RAM hit.
        result.extend_prefix(read_cache);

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

        let blocks = result.ready_blocks;
        TierAttribution::classify(
            entry.total,
            blocks.len() - result.fetched,
            result.fetched,
            result.source,
        )
        .record();
        Some(PrefetchStatus::Ready {
            missing: entry.total - blocks.len(),
            blocks,
        })
    }

    pub(super) async fn check_and_prefetch(
        &self,
        read_cache: &ReadCache,
        req_id: &str,
        namespace: &str,
        hashes: &[Vec<u8>],
        wait_for_full_prefix: bool,
    ) -> PrefetchStatus {
        if let Some(status) = self.poll_existing(read_cache, req_id).await {
            return status;
        }

        let total_start = Instant::now();
        let key_build_start = Instant::now();
        let keys: Vec<_> = hashes
            .iter()
            .map(|hash| BlockKey::new(namespace.to_string(), hash.clone()))
            .collect();
        let key_build = key_build_start.elapsed();

        let cache_scan_start = Instant::now();
        let (hit, mut prefix_blocks) = read_cache.get_prefix_blocks(&keys);
        let cache_scan = cache_scan_start.elapsed();
        let remaining = &keys[hit..];

        let task_start = Instant::now();
        let task_started =
            self.start_prefetch_task(req_id, remaining, &mut prefix_blocks, wait_for_full_prefix);
        let task_schedule = task_start.elapsed();

        if task_started {
            info!(
                "Prefetch scheduling timing: req_id={} total_keys={} hit={} remaining={} key_build={:?} cache_scan={:?} task_schedule={:?} total={:?}",
                req_id,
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
            TierAttribution::classify(keys.len(), hit, 0, None).record();

            info!(
                "Prefetch local-hit timing: req_id={} total_keys={} hit={} missing={} key_build={:?} cache_scan={:?} task_schedule={:?} total={:?}",
                req_id,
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

    fn start_prefetch_task(
        &self,
        req_id: &str,
        remaining: &[BlockKey],
        prefix_blocks: &mut Vec<Arc<SealedBlock>>,
        wait_for_full_prefix: bool,
    ) -> bool {
        if remaining.is_empty() {
            return false;
        }

        let mut state = self.state.lock();
        if state.active.contains_key(req_id) {
            return true;
        }

        let rdma_fetch = self
            .rdma_fetch
            .as_ref()
            .filter(|_| !state.failed_remote.contains_key(req_id))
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
        let total = prefix_blocks.len() + remaining.len();
        let input = PrefetchTaskInput {
            req_id: req_id.to_string(),
            remaining_keys: remaining.to_vec(),
            prefix_blocks: std::mem::take(prefix_blocks),
            wait_for_full_prefix,
            planned: Arc::clone(&planned),
        };
        let handle = tokio::spawn(run_prefetch_task(deps, input));

        state.active.insert(
            req_id.to_string(),
            PrefetchEntry {
                total,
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

impl PrefetchTaskInput {
    fn finish(
        self,
        source: Option<PrefetchSource>,
        found: usize,
        cache_inserts: PrefetchResult,
    ) -> PrefetchTaskResult {
        let mut ready_blocks = self.prefix_blocks;
        let hit = ready_blocks.len();
        let mut remaining = self.remaining_keys;
        let inserts_by_key: HashMap<_, _> = cache_inserts.iter().map(|(k, b)| (k, b)).collect();
        ready_blocks.extend(
            remaining[..found]
                .iter()
                .map_while(|key| inserts_by_key.get(key).map(|block| Arc::clone(*block))),
        );
        let fetched = ready_blocks.len() - hit;
        let tail_keys =
            if !self.wait_for_full_prefix && !cache_inserts.is_empty() && fetched < remaining.len()
            {
                remaining.split_off(fetched)
            } else {
                Vec::new()
            };
        PrefetchTaskResult {
            source,
            found,
            cache_inserts,
            ready_blocks,
            fetched,
            tail_keys,
        }
    }
}

impl PrefetchTaskResult {
    fn extend_prefix(&mut self, read_cache: &ReadCache) {
        if self.tail_keys.is_empty() {
            return;
        }

        // Compare positions, since one read may serve repeated keys.
        // Only short reads can have fetched blocks beyond a gap filled by RAM.
        let later = (self.fetched < self.found)
            .then(|| self.cache_inserts.iter().map(|(k, b)| (k, b)).collect());
        self.fetched +=
            read_cache.extend_prefix(&self.tail_keys, &mut self.ready_blocks, later.as_ref());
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
    let remaining_keys = &input.remaining_keys;
    let Some(first) = remaining_keys.first() else {
        return input.finish(None, 0, Vec::new());
    };
    let namespace = &first.namespace;
    let wait_for_full_prefix = input.wait_for_full_prefix;
    let remaining_hashes: Vec<_> = if deps.rdma_fetch.is_some() {
        remaining_keys.iter().map(|k| k.hash.clone()).collect()
    } else {
        Vec::new()
    };
    let planned = |found: usize| {
        let _ = input.planned.set(input.prefix_blocks.len() + found);
    };

    if let Some(rdma) = deps.rdma_fetch.as_ref()
        && let Some((found, blocks)) = rdma
            .try_fetch_prefix(
                &input.req_id,
                namespace,
                &remaining_hashes,
                wait_for_full_prefix,
                &planned,
            )
            .await
    {
        return input.finish(Some(PrefetchSource::Rdma), found, blocks);
    }

    if let Some(ssd) = deps.ssd_store.as_ref() {
        let found = ssd.prefix_len(remaining_keys);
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
            // A full wait requires SSD to accept the whole suffix. The
            // actual read may still come back short.
            if found > 0 && (!wait_for_full_prefix || found == remaining_keys.len()) {
                return input.finish(Some(PrefetchSource::Ssd), found, blocks);
            }
        }
    }

    if wait_for_full_prefix && let Some(rdma) = deps.rdma_fetch {
        let started_at = Instant::now();
        while started_at.elapsed() < REMOTE_WAIT_TIMEOUT {
            tokio::time::sleep(REMOTE_WAIT_POLL_INTERVAL).await;
            if let Some((found, blocks)) = rdma
                .try_fetch_prefix(&input.req_id, namespace, &remaining_hashes, true, &planned)
                .await
            {
                return input.finish(Some(PrefetchSource::Rdma), found, blocks);
            }
        }
        warn!(
            "Timed out waiting for remote prefix: req_id={} timeout_secs={}",
            input.req_id,
            REMOTE_WAIT_TIMEOUT.as_secs()
        );
    }

    input.finish(None, 0, Vec::new())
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
        let mut active = 0;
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
        && deeper > 0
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
        if !owners.is_empty() {
            selected = reservation
                .select_column(
                    &costs[..deeper],
                    &missing_counts(&columns[..deeper], &owners),
                    deps.max_prefetch_blocks,
                )
                .or(selected);
        }
    }
    let Some(selected) = selected else {
        return out;
    };
    let ranges = &columns[selected];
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
        let needed = on_ssd.len();
        out.ssd = ssd.prefetch_prefix(on_ssd).await.1;
        if out.ssd.len() != needed {
            return out;
        }
    }
    drop(reservation);
    if let Some(rdma) = &deps.rdma_fetch {
        for ((ns, owner), hashes) in peers {
            out.rdma_planned += hashes.len();
            out.rdma.extend(
                rdma.fetch_from_owner(&id, ns, owner.to_owned(), &hashes)
                    .await,
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(n: u8) -> BlockKey {
        BlockKey::new("ns".to_string(), vec![n])
    }

    #[test]
    fn shared_window_probes_only_keys_for_deeper_points() {
        // Checkpoints 0 and 1 share window page 3. Only the deeper
        // point needs page 4, which is absent.
        let candidates = MemberCandidates {
            missing: vec![Some(key(0)), Some(key(1)), None, Some(key(3)), Some(key(4))],
            columns: vec![vec![1..2, 3..5], vec![0..1, 2..4]],
        };
        let required = |n| candidates.required_keys(n).cloned().collect::<Vec<_>>();
        assert_eq!(required(1), [key(1), key(3), key(4)]);
        assert_eq!(required(2), [key(0), key(1), key(3), key(4)]);
        let absent = candidates
            .missing
            .iter()
            .map(|k| k.as_ref() == Some(&key(4)));
        assert_eq!(column_counts(&candidates.columns, absent), [1, 0]);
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

        let result = PrefetchTaskInput {
            planned: Arc::default(),
            req_id: "req".into(),
            remaining_keys: vec![k1.clone(), k2.clone(), k3.clone()],
            prefix_blocks: vec![Arc::clone(&local)],
            wait_for_full_prefix: false,
        }
        .finish(
            Some(PrefetchSource::Ssd),
            3,
            vec![
                (k2, Arc::clone(&b2)),
                (k1, Arc::clone(&b1)),
                (k3, Arc::clone(&b3)),
            ],
        );

        assert_eq!(result.ready_blocks.len(), 4);
        assert_eq!(result.fetched, 3);
        assert!(Arc::ptr_eq(&result.ready_blocks[0], &local));
        assert!(Arc::ptr_eq(&result.ready_blocks[1], &b1));
        assert!(Arc::ptr_eq(&result.ready_blocks[2], &b2));
        assert!(Arc::ptr_eq(&result.ready_blocks[3], &b3));
        assert!(result.tail_keys.is_empty());
        assert_eq!(result.cache_inserts.len(), 3);
    }

    #[test]
    fn sparse_reads_only_contribute_past_a_gap_when_ram_fills_it() {
        // A repeated key can occupy two positions with only one physical read.
        for (keys, fill_gap, hits, fetched) in [
            (vec![1, 2, 3], false, 1, 1),
            (vec![1, 2, 3], true, 3, 2),
            (vec![1, 1, 2, 3], true, 4, 3),
        ] {
            let read_cache = ReadCache::new(1 << 20, false, None);
            let [a, b, c] = [block(), block(), block()];
            if fill_gap {
                read_cache.batch_insert(vec![(key(2), Arc::clone(&b))]);
            }
            let found = keys.len();
            let mut result = PrefetchTaskInput {
                planned: Arc::default(),
                req_id: "req".into(),
                remaining_keys: keys.into_iter().map(key).collect(),
                prefix_blocks: Vec::new(),
                wait_for_full_prefix: false,
            }
            .finish(
                Some(PrefetchSource::Ssd),
                found,
                vec![(key(3), Arc::clone(&c)), (key(1), Arc::clone(&a))],
            );
            result.extend_prefix(&read_cache);
            assert_eq!(result.cache_inserts.len(), 2);
            assert_eq!(result.ready_blocks.len(), hits);
            assert_eq!(result.fetched, fetched);
            assert!(Arc::ptr_eq(&result.ready_blocks[0], &a));
            if fill_gap {
                assert!(Arc::ptr_eq(&result.ready_blocks[hits - 2], &b));
                assert!(Arc::ptr_eq(&result.ready_blocks[hits - 1], &c));
            }
        }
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

    #[tokio::test]
    async fn prefix_fetch_extends_through_resident_blocks_until_next_gap() {
        for (source, wait_for_full_prefix, expected) in [
            (PrefetchSource::Rdma, false, 3),
            (PrefetchSource::Ssd, false, 3),
            (PrefetchSource::Ssd, true, 2),
        ] {
            let scheduler = PrefetchScheduler::new(None, None, None, 16);
            let read_cache = ReadCache::new(1 << 20, false, None);
            let tail = block();
            read_cache.batch_insert(vec![(key(2), Arc::clone(&tail)), (key(4), block())]);
            let input = PrefetchTaskInput {
                planned: Arc::default(),
                req_id: "req".into(),
                remaining_keys: (1..5).map(key).collect(),
                prefix_blocks: vec![block()],
                wait_for_full_prefix,
            };
            let found = if wait_for_full_prefix { 4 } else { 1 };
            let result = input.finish(Some(source), found, vec![(key(1), block())]);
            let Some(PrefetchStatus::Ready { blocks, missing }) =
                poll_finished(&scheduler, &read_cache, result, 5).await
            else {
                panic!("expected a completed prefix fetch");
            };
            assert_eq!(blocks.len(), expected);
            assert_eq!(missing, 5 - expected);
            if !wait_for_full_prefix {
                assert!(Arc::ptr_eq(&blocks[2], &tail));
            }
        }
    }

    async fn poll_finished(
        scheduler: &PrefetchScheduler,
        read_cache: &ReadCache,
        result: PrefetchTaskResult,
        total: usize,
    ) -> Option<PrefetchStatus> {
        let handle = tokio::spawn(async move { result });
        while !handle.is_finished() {
            tokio::task::yield_now().await;
        }
        scheduler.state.lock().active.insert(
            "req".to_string(),
            PrefetchEntry {
                total,
                handle,
                started_at: Instant::now(),
                planned: Arc::default(),
            },
        );
        scheduler.poll_existing(read_cache, "req").await
    }

    /// Feed a finished prefetch task with the given outcome through
    /// `poll_existing` and report whether the request got blacklisted.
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
            ..Default::default()
        };
        let _ = poll_finished(&scheduler, &read_cache, result, found).await;

        scheduler.state.lock().failed_remote.contains_key("req")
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
                total: 4,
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
