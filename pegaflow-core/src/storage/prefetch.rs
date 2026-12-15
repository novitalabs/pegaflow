// Per-request prefetch state machine. A single Mutex is sufficient because
// prefetch operations are per-query (low frequency, never a bottleneck).

use std::collections::HashMap;
use std::sync::Arc;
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
    ) -> Option<(usize, PrefetchResult)> {
        let plan = self.0.query_plan(namespace, remaining_hashes).await?;
        let found = plan.block_count();
        if require_full_prefix && found != remaining_hashes.len() {
            return None;
        }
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

    /// What peers serve of `hashes`, each on its own: one MetaServer
    /// membership query and one fetch per holder for all of them. Also
    /// returns how many the MetaServer said peers hold.
    async fn fetch_members(
        &self,
        req_id: &str,
        namespace: &str,
        hashes: &[Vec<u8>],
    ) -> (usize, PrefetchResult) {
        let Some((found, plan)) = self.0.query_members(namespace, hashes).await else {
            return (0, Vec::new());
        };
        let held: Vec<Vec<u8>> = found.iter().map(|&i| hashes[i].clone()).collect();
        let blocks = self
            .0
            .fetch_plan(&plan, req_id, namespace, &held, FetchPurpose::Members)
            .await;
        (held.len(), blocks)
    }
}

#[cfg(not(feature = "rdma"))]
impl RdmaFetch {
    async fn fetch_members(
        &self,
        _req_id: &str,
        _namespace: &str,
        _hashes: &[Vec<u8>],
    ) -> (usize, PrefetchResult) {
        (0, Vec::new())
    }

    async fn try_fetch_prefix(
        &self,
        _req_id: &str,
        _namespace: &str,
        _remaining_hashes: &[Vec<u8>],
        _require_full_prefix: bool,
    ) -> Option<(usize, PrefetchResult)> {
        None
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum PrefetchMode {
    /// Both RPC versions can extend a partial fetch with a resident run.
    Prefix,
    /// PD handoff waits for the entire remaining prefix on the backing tier.
    WaitForFullPrefix,
    /// V1 checkpoint membership requires every requested key.
    ExactSet,
}

struct PrefetchEntry {
    total: usize,
    mode: PrefetchMode,
    handle: JoinHandle<PrefetchTaskResult>,
    started_at: Instant,
}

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
    mode: PrefetchMode,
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

    /// Start fetching the `keys` of one namespace for `id`, peers first and
    /// then SSD, each key on its own. False when nothing can serve them
    /// (without a peer to ask, SSD is checked here); true as well when a
    /// fetch of `id` already runs.
    pub(super) fn start_members(&self, id: &str, keys: Vec<BlockKey>) -> bool {
        if keys.is_empty() {
            return false;
        }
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
            let on_ssd = self
                .ssd_store
                .as_ref()
                .is_some_and(|ssd| ssd.contains_keys(keys.iter()).contains(&true));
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
        let handle = tokio::spawn(async move { run_members_task(deps, task_id, keys).await });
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
        if let Some(client) = &self.metaserver_client
            && let Some((namespace, hashes)) =
                rdma_registration_from_resident_keys(Some(PrefetchSource::Rdma), &resident)
        {
            client.try_register_namespace_without_reclaim_hint(namespace, hashes);
        }
        read_cache.batch_insert(result.ssd.clone());
        MembersPoll::Done(MembersFetched {
            rdma: result.rdma,
            ssd: result.ssd,
        })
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

        let mut result = match entry.handle.await {
            Ok(result) => result,
            Err(err) => {
                warn!("Prefetch task failed for req_id={}: {}", req_id, err);
                if entry.mode != PrefetchMode::ExactSet {
                    TierAttribution::classify(entry.total, 0, 0, None).record();
                }
                return Some(PrefetchStatus::Ready {
                    blocks: Vec::new(),
                    missing: entry.total,
                });
            }
        };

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
        if entry.mode != PrefetchMode::ExactSet {
            TierAttribution::classify(
                entry.total,
                blocks.len() - result.fetched,
                result.fetched,
                result.source,
            )
            .record();
        }
        Some(PrefetchStatus::Ready {
            missing: entry.total - blocks.len(),
            blocks,
        })
    }

    /// Build V1 keys only on the first poll. V2 borrows its existing object keys.
    pub(super) async fn check_and_prefetch<K: AsRef<[BlockKey]>>(
        &self,
        read_cache: &ReadCache,
        req_id: &str,
        mode: PrefetchMode,
        build_keys: impl FnOnce() -> K,
    ) -> PrefetchStatus {
        if let Some(status) = self.poll_existing(read_cache, req_id).await {
            return status;
        }
        let total_start = Instant::now();
        let key_build_start = Instant::now();
        let keys = build_keys();
        let keys = keys.as_ref();
        let key_build = key_build_start.elapsed();

        let cache_scan_start = Instant::now();
        let (hit, mut prefix_blocks) = read_cache.get_prefix_blocks(keys);
        let cache_scan = cache_scan_start.elapsed();
        let remaining = &keys[hit..];

        let task_start = Instant::now();
        let task_started = self.start_prefetch_task(req_id, remaining, &mut prefix_blocks, mode);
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
        mode: PrefetchMode,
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
            mode,
        };
        let handle = tokio::spawn(run_prefetch_task(deps, input));

        state.active.insert(
            req_id.to_string(),
            PrefetchEntry {
                total,
                mode,
                handle,
                started_at: Instant::now(),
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
        let total = hit + remaining.len();
        let tail_keys = if self.mode == PrefetchMode::Prefix
            && !cache_inserts.is_empty()
            && fetched < remaining.len()
        {
            remaining.split_off(fetched)
        } else {
            Vec::new()
        };
        if self.mode == PrefetchMode::ExactSet {
            // V1 membership counts the original fetch decision, even if never polled.
            TierAttribution::classify(total, hit, found, source).record();
        }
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
        let later: HashMap<_, _> = if self.fetched < self.found {
            self.cache_inserts.iter().map(|(k, b)| (k, b)).collect()
        } else {
            HashMap::new()
        };
        read_cache.extend_prefix(&self.tail_keys, &mut self.ready_blocks, |key| {
            let block = later.get(key)?;
            self.fetched += 1;
            Some(Arc::clone(*block))
        });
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
    let namespace = &remaining_keys[0].namespace;
    let wait_for_full_prefix = input.mode != PrefetchMode::Prefix;
    let remaining_hashes: Vec<_> = if deps.rdma_fetch.is_some() {
        remaining_keys.iter().map(|k| k.hash.clone()).collect()
    } else {
        Vec::new()
    };

    if let Some(rdma) = deps.rdma_fetch.as_ref()
        && let Some((found, blocks)) = rdma
            .try_fetch_prefix(
                &input.req_id,
                namespace,
                &remaining_hashes,
                wait_for_full_prefix,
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
            let keys = remaining_keys[..reserved].to_vec();
            let (found, blocks) = ssd.prefetch_prefix(keys).await;
            // wait_for_full_prefix is all-or-nothing: a partial SSD result
            // (backpressured reservation or short read) must not let the
            // caller proceed with a partial prefix.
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
                .try_fetch_prefix(&input.req_id, namespace, &remaining_hashes, true)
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

async fn run_members_task(
    deps: PrefetchTaskDeps,
    id: String,
    keys: Vec<BlockKey>,
) -> MembersResult {
    let mut out = MembersResult::default();
    if let Some(rdma) = &deps.rdma_fetch {
        let hashes: Vec<Vec<u8>> = keys.iter().map(|k| k.hash.clone()).collect();
        (out.rdma_planned, out.rdma) = rdma.fetch_members(&id, &keys[0].namespace, &hashes).await;
    }
    let Some(ssd) = &deps.ssd_store else {
        return out;
    };
    let got: std::collections::HashSet<&BlockKey> = out.rdma.iter().map(|(k, _)| k).collect();
    let rest: Vec<&BlockKey> = keys.iter().filter(|k| !got.contains(k)).collect();
    let on_ssd: Vec<BlockKey> = rest
        .iter()
        .zip(ssd.contains_keys(rest.iter().copied()))
        .filter(|(_, held)| *held)
        .map(|(k, _)| (*k).clone())
        .collect();
    if let Some((reserved, _reservation)) = reserve_ssd_prefetch_slots(
        Arc::clone(&deps.prefetch_state),
        deps.max_prefetch_blocks,
        on_ssd.len(),
        false,
    ) {
        let mut reads = on_ssd;
        reads.truncate(reserved);
        out.ssd = ssd.prefetch_prefix(reads).await.1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(n: u8) -> BlockKey {
        BlockKey::new("ns".to_string(), vec![n])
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
            req_id: "req".into(),
            remaining_keys: vec![k1.clone(), k2.clone(), k3.clone()],
            prefix_blocks: vec![Arc::clone(&local)],
            mode: PrefetchMode::Prefix,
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
                req_id: "req".into(),
                remaining_keys: keys.into_iter().map(key).collect(),
                prefix_blocks: Vec::new(),
                mode: PrefetchMode::Prefix,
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

    async fn finish_prefetch(
        scheduler: &PrefetchScheduler,
        input: PrefetchTaskInput,
        source: Option<PrefetchSource>,
        found: usize,
        inserts: PrefetchResult,
    ) {
        let total = input.prefix_blocks.len() + input.remaining_keys.len();
        let mode = input.mode;
        let handle = tokio::spawn(async move { input.finish(source, found, inserts) });
        while !handle.is_finished() {
            tokio::task::yield_now().await;
        }
        scheduler.state.lock().active.insert(
            "req".to_string(),
            PrefetchEntry {
                total,
                mode,
                handle,
                started_at: Instant::now(),
            },
        );
    }

    #[tokio::test]
    async fn prefix_fetch_extends_through_resident_blocks_until_next_gap() {
        for (source, mode, expected) in [
            (PrefetchSource::Rdma, PrefetchMode::Prefix, 3),
            (PrefetchSource::Ssd, PrefetchMode::Prefix, 3),
            (PrefetchSource::Ssd, PrefetchMode::WaitForFullPrefix, 2),
            (PrefetchSource::Ssd, PrefetchMode::ExactSet, 2),
        ] {
            let scheduler = PrefetchScheduler::new(None, None, None, 16);
            let read_cache = ReadCache::new(1 << 20, false, None);
            let tail = block();
            read_cache.batch_insert(vec![(key(2), Arc::clone(&tail)), (key(4), block())]);
            let input = PrefetchTaskInput {
                req_id: "req".into(),
                remaining_keys: (1..5).map(key).collect(),
                prefix_blocks: vec![block()],
                mode,
            };
            let found = if mode == PrefetchMode::Prefix { 1 } else { 4 };
            finish_prefetch(
                &scheduler,
                input,
                Some(source),
                found,
                vec![(key(1), block())],
            )
            .await;
            let PrefetchStatus::Ready { blocks, missing } = scheduler
                .check_and_prefetch(&read_cache, "req", mode, || -> Vec<BlockKey> {
                    panic!("completed polls reuse the original keys")
                })
                .await
            else {
                panic!("expected a completed prefix fetch");
            };
            assert_eq!(blocks.len(), expected, "{source:?} {mode:?}");
            assert_eq!(missing, 5 - expected);
            if mode == PrefetchMode::Prefix {
                assert!(Arc::ptr_eq(&blocks[2], &tail));
            }
        }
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
        let input = PrefetchTaskInput {
            req_id: "req".into(),
            remaining_keys: (0..found).map(|i| key(i as u8)).collect(),
            prefix_blocks: Vec::new(),
            mode: PrefetchMode::Prefix,
        };
        let blocks = (0..inserts).map(|i| (key(i as u8), block())).collect();
        finish_prefetch(&scheduler, input, source, found, blocks).await;
        let _ = scheduler.poll_existing(&read_cache, "req").await;

        scheduler.state.lock().failed_remote.contains_key("req")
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
