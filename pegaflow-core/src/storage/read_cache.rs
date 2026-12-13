use std::{collections::HashMap, sync::Arc, time::Instant};

use hashlink::LruCache;
use parking_lot::Mutex;

use crate::block::{BlockKey, SealedBlock};
use crate::cache::{CacheInsertOutcome, TinyLfuCache};
use crate::metrics::{
    CACHE_CLASS_RECLAIMABLE, CACHE_CLASS_RETAINED, CACHE_RESIDENCE_REASON_CLEANUP,
    CACHE_RESIDENCE_REASON_PRESSURE, DEMOTION_BACKUP_HINT, DEMOTION_PREFIX_EVICTION,
    DEMOTION_RECLAIM_HINT, DEMOTION_TRANSFER, core_metrics,
};

/// Why resident blocks moved from retained to reclaimable.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum DemotionReason {
    /// A peer finished copying the blocks from this node.
    TransferRelease,
    /// The MetaServer reported enough other owners at registration.
    ReclaimHint,
    /// The MetaServer reported a live decode backup for reported candidates.
    BackupHint,
    /// Prefix refresh soft-demoted superseded intermediate checkpoints or SWA blocks.
    PrefixEviction,
}

impl DemotionReason {
    fn attributes(self) -> &'static [opentelemetry::KeyValue] {
        match self {
            Self::TransferRelease => &*DEMOTION_TRANSFER,
            Self::ReclaimHint => &*DEMOTION_RECLAIM_HINT,
            Self::BackupHint => &*DEMOTION_BACKUP_HINT,
            Self::PrefixEviction => &*DEMOTION_PREFIX_EVICTION,
        }
    }
}

/// Ordered keys of one RPC V2 namespace along a request's prefix,
/// leftmost (index 0) to rightmost (index `keys.len() - 1`).
pub(crate) struct PrefixBlockGroup {
    pub(crate) keys: Vec<BlockKey>,
    pub(crate) block_tokens: usize,
    pub(crate) window_tokens: usize,
    pub(crate) window_start_block: Option<usize>,
}

impl PrefixBlockGroup {
    fn window_start(&self, p: usize) -> usize {
        self.window_start_block
            .unwrap_or_else(|| p.saturating_sub(self.window_tokens) / self.block_tokens)
    }
}

/// Maximum number of keys processed per `ReadCache` mutex acquisition during
/// prefix refresh and demotion, capping critical-section tail latency under
/// concurrent RPC traffic.
const REFRESH_LOCK_CHUNK_SIZE: usize = 256;

/// Resident bytes per replacement class.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct ClassBytes {
    reclaimable: u64,
    retained: u64,
}

pub(crate) struct ReadCache {
    inner: Mutex<ReadCacheInner>,
    capacity_bytes: u64,
    /// Reclaimable share of capacity that decode backups keep ready.
    backup_reclaimable_percent: u64,
}

/// Backup reporting starts once resident blocks fill this share of capacity.
const BACKUP_REPORT_USAGE_PERCENT: u64 = 90;
/// Default reclaimable share of capacity kept ready by decode backups.
pub(crate) const DEFAULT_BACKUP_RECLAIMABLE_PERCENT: u64 = 10;
/// Retained entries a candidate scan may look at per candidate wanted.
const BACKUP_SCAN_FACTOR: usize = 4;

struct ReadCacheInner {
    cache: TinyLfuCache<BlockKey, Arc<SealedBlock>>,
    reclaimable: LruCache<BlockKey, ResidentMetadata>,
    retained: LruCache<BlockKey, ResidentMetadata>,
    next_generation: u64,
    class_bytes: ClassBytes,
    /// Pressure eviction has run since the last full cleanup. Allocator
    /// fragmentation starts eviction well below full occupancy, so this, not
    /// resident bytes alone, marks a cache that is effectively full.
    pressured: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ResidentMetadata {
    inserted_at: Instant,
    generation: u64,
    /// Footprint at insertion, used for per-class byte accounting.
    bytes: u64,
    /// Reason this block entered `reclaimable`; `None` while `retained`.
    demotion_reason: Option<DemotionReason>,
}

struct RemovedResident {
    key: BlockKey,
    block: Arc<SealedBlock>,
    /// Insertion time taken from the block's replacement-class metadata.
    inserted_at: Instant,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ResidentClass {
    Reclaimable,
    Retained,
}

impl ReadCache {
    pub(crate) fn new(
        capacity_bytes: usize,
        enable_lfu_admission: bool,
        value_size_hint: Option<usize>,
    ) -> Self {
        let cache =
            TinyLfuCache::new_unbounded(capacity_bytes, enable_lfu_admission, value_size_hint);
        Self {
            inner: Mutex::new(ReadCacheInner {
                cache,
                reclaimable: LruCache::new_unbounded(),
                retained: LruCache::new_unbounded(),
                next_generation: 0,
                class_bytes: ClassBytes::default(),
                pressured: false,
            }),
            capacity_bytes: capacity_bytes as u64,
            backup_reclaimable_percent: DEFAULT_BACKUP_RECLAIMABLE_PERCENT,
        }
    }

    pub(crate) fn with_backup_reclaimable_percent(mut self, percent: u64) -> Self {
        self.backup_reclaimable_percent = percent.min(100);
        self
    }

    pub(super) fn contains_keys(&self, keys: &[BlockKey]) -> Vec<bool> {
        let inner = self.inner.lock();
        keys.iter().map(|k| inner.cache.contains_key(k)).collect()
    }

    /// Position-aligned resident blocks without touching recency. A held
    /// `Arc` keeps the block out of pressure eviction until it is dropped.
    pub(super) fn peek_blocks(&self, keys: &[BlockKey]) -> Vec<Option<Arc<SealedBlock>>> {
        let inner = self.inner.lock();
        keys.iter().map(|k| inner.cache.peek(k)).collect()
    }

    /// Scan cache for a prefix of `keys`, stopping at the first miss.
    pub(super) fn get_prefix_blocks(&self, keys: &[BlockKey]) -> (usize, Vec<Arc<SealedBlock>>) {
        let mut hit = 0usize;
        let mut blocks = Vec::with_capacity(keys.len());
        {
            let mut inner = self.inner.lock();
            for key in keys {
                if let Some(block) = inner.cache.get(key) {
                    refresh_recency(&mut inner, key);
                    hit += 1;
                    blocks.push(block);
                } else {
                    break;
                }
            }
        }
        (hit, blocks)
    }

    pub(super) fn batch_insert(&self, blocks: Vec<(BlockKey, Arc<SealedBlock>)>) {
        let mut inner = self.inner.lock();
        for (key, block) in blocks {
            insert_block(&mut inner, key, block, ResidentClass::Retained);
        }
    }

    #[cfg(test)]
    fn batch_insert_resident_keys(
        &self,
        blocks: Vec<(BlockKey, Arc<SealedBlock>)>,
    ) -> Vec<BlockKey> {
        let mut inner = self.inner.lock();
        let mut resident_keys = Vec::new();
        for (key, block) in blocks {
            match insert_block(&mut inner, key.clone(), block, ResidentClass::Reclaimable) {
                CacheInsertOutcome::InsertedNew | CacheInsertOutcome::AlreadyExists => {
                    resident_keys.push(key);
                }
                CacheInsertOutcome::Rejected => {}
            }
        }
        resident_keys
    }

    pub(super) fn batch_insert_refs(
        &self,
        blocks: &[(BlockKey, Arc<SealedBlock>)],
    ) -> Vec<BlockKey> {
        let mut inner = self.inner.lock();
        let mut resident_keys = Vec::new();
        for (key, block) in blocks {
            let outcome = insert_block(
                &mut inner,
                key.clone(),
                Arc::clone(block),
                ResidentClass::Retained,
            );
            if matches!(
                outcome,
                CacheInsertOutcome::InsertedNew | CacheInsertOutcome::AlreadyExists
            ) {
                resident_keys.push(key.clone());
            }
        }
        resident_keys
    }

    pub(super) fn resident_generations(&self, keys: &[BlockKey]) -> Vec<(BlockKey, u64)> {
        let inner = self.inner.lock();
        keys.iter()
            .filter_map(|key| {
                let metadata = inner
                    .reclaimable
                    .peek(key)
                    .or_else(|| inner.retained.peek(key))?;
                Some((key.clone(), metadata.generation))
            })
            .collect()
    }

    /// Look up specific blocks by key without prefix-scan semantics (does not
    /// stop at first miss). Used by the serving side of cross-node transfer.
    pub(super) fn get_blocks(&self, keys: &[BlockKey]) -> Vec<(BlockKey, Arc<SealedBlock>)> {
        let mut inner = self.inner.lock();
        let mut found = Vec::new();
        for key in keys {
            if let Some(block) = inner.cache.get(key) {
                refresh_recency(&mut inner, key);
                found.push((key.clone(), block));
            }
        }
        found
    }

    /// Position-aligned membership: entry `i` is the block for `keys[i]`, or
    /// `None` on miss. Unlike [`Self::get_prefix_blocks`] this never stops at
    /// the first gap — hybrid-cache checkpoint groups (recurrent state) have
    /// sparse hit patterns by design, where the caller picks the rightmost
    /// hit instead of a prefix.
    pub(super) fn get_blocks_aligned(&self, keys: &[BlockKey]) -> Vec<Option<Arc<SealedBlock>>> {
        let mut inner = self.inner.lock();
        keys.iter()
            .map(|key| {
                inner.cache.get(key).inspect(|_| {
                    refresh_recency(&mut inner, key);
                })
            })
            .collect()
    }

    #[cfg(test)]
    pub(super) fn remove_lru_batch(&self, batch_size: usize) -> Vec<(BlockKey, Arc<SealedBlock>)> {
        self.remove_lru_batch_bounded(batch_size, u64::MAX)
    }

    pub(super) fn remove_lru_batch_bounded(
        &self,
        batch_size: usize,
        max_bytes: u64,
    ) -> Vec<(BlockKey, Arc<SealedBlock>)> {
        let removed = {
            let mut inner = self.inner.lock();
            let mut removed = Vec::with_capacity(batch_size);
            let mut remaining = max_bytes;
            for class in [ResidentClass::Reclaimable, ResidentClass::Retained] {
                if remove_lru_batch_from_class(
                    &mut inner,
                    class,
                    batch_size,
                    &mut remaining,
                    &mut removed,
                ) {
                    break;
                }
            }
            inner.pressured |= !removed.is_empty();
            removed
        };
        record_residence_durations(removed, &*CACHE_RESIDENCE_REASON_PRESSURE)
    }

    /// Count consecutive resident SWA pages ending at each position. This lets
    /// overlapping windows share the same page probes across all candidates.
    fn resident_windows(
        &self,
        groups: &[PrefixBlockGroup],
        bound: usize,
    ) -> impl Fn(usize) -> bool {
        let runs: Vec<_> = groups
            .iter()
            .map(|g| {
                let limit = bound.div_ceil(g.block_tokens).min(g.keys.len());
                let first = g.window_start_block.unwrap_or(0).min(limit);
                let mut ending = Vec::with_capacity(limit - first);
                let mut count = 0;
                for chunk in g.keys[first..limit].chunks(REFRESH_LOCK_CHUNK_SIZE) {
                    let inner = self.inner.lock();
                    for key in chunk {
                        count = if inner.cache.contains_key(key) {
                            count + 1
                        } else {
                            0
                        };
                        ending.push(count);
                    }
                }
                (g, first, ending)
            })
            .collect();
        move |t| {
            runs.iter().all(|(g, first, ending)| {
                let hi = t.div_ceil(g.block_tokens);
                let lo = g.window_start(t);
                hi <= lo || ending.get(hi - 1 - first).is_some_and(|&n| n >= hi - lo)
            })
        }
    }

    /// Refresh a request's prefix in-class from rightmost to leftmost and
    /// soft-demote superseded intermediate checkpoints / sliding-window blocks
    /// into `reclaimable` from leftmost to rightmost.
    ///
    /// Returns the number of blocks moved from `retained` to `reclaimable`.
    pub(crate) fn refresh_prefix(
        &self,
        full_groups: &[PrefixBlockGroup],
        checkpoint_groups: &[PrefixBlockGroup],
        window_groups: &[PrefixBlockGroup],
        keep_step_tokens: usize,
    ) -> usize {
        let step = full_groups
            .iter()
            .chain(checkpoint_groups)
            .chain(window_groups)
            .map(|g| g.block_tokens)
            .fold(1usize, lcm);
        let full_bound = min_token_span(full_groups);
        let bound_with_full = |groups: &[PrefixBlockGroup]| {
            min_token_span(groups).map_or(0, |m| full_bound.map_or(m, |f| m.min(f)))
        };

        let mut keep_anchors_asc = Vec::new();
        let mut drop_ckpt_asc = Vec::new();
        if !checkpoint_groups.is_empty() {
            let bound = bound_with_full(checkpoint_groups);
            (keep_anchors_asc, drop_ckpt_asc) = self.select_checkpoint_anchors(
                checkpoint_groups,
                window_groups,
                step,
                bound,
                keep_step_tokens,
            );
        } else if !window_groups.is_empty() && keep_step_tokens > 0 {
            let bound = bound_with_full(window_groups);
            self.select_window_anchors(
                window_groups,
                step,
                bound,
                keep_step_tokens,
                &mut keep_anchors_asc,
            );
        }

        let mut drop_win_blocks = vec![Vec::new(); window_groups.len()];
        if keep_step_tokens > 0
            && let Some(&tip_t) = keep_anchors_asc.last()
        {
            collect_uncovered_window_blocks(
                window_groups,
                &keep_anchors_asc,
                tip_t,
                &mut drop_win_blocks,
            );
        }

        let refresh_order = build_refresh_order(
            full_groups,
            checkpoint_groups,
            window_groups,
            &keep_anchors_asc,
        );
        for chunk in refresh_order.chunks(REFRESH_LOCK_CHUNK_SIZE) {
            let mut inner = self.inner.lock();
            let mut promoted = Promoted::default();
            for &(key, promote_tip) in chunk {
                if promote_tip {
                    promoted.add(touch_or_promote_prefix_evicted(&mut inner, key));
                } else {
                    refresh_recency(&mut inner, key);
                }
            }
            promoted.record();
        }

        let demote_items = build_demote_items(
            checkpoint_groups,
            &drop_ckpt_asc,
            window_groups,
            &drop_win_blocks,
        );
        let mut total_demoted = 0usize;
        for chunk in demote_items.chunks(REFRESH_LOCK_CHUNK_SIZE) {
            let mut inner = self.inner.lock();
            let mut moved = Demoted::default();
            for &(_, key) in chunk {
                moved.add(mark_reclaimable_with_generation(
                    &mut inner,
                    key,
                    None,
                    DemotionReason::PrefixEviction,
                ));
            }
            total_demoted += moved.record(DemotionReason::PrefixEviction);
        }
        total_demoted
    }

    fn select_checkpoint_anchors(
        &self,
        checkpoint_groups: &[PrefixBlockGroup],
        window_groups: &[PrefixBlockGroup],
        step: usize,
        bound: usize,
        keep_step_tokens: usize,
    ) -> (Vec<usize>, Vec<usize>) {
        let mut keep_anchors_asc = Vec::new();
        let mut drop_ckpt_asc = Vec::new();
        if step == 0 || bound < step {
            return (keep_anchors_asc, drop_ckpt_asc);
        }
        let has_windows = self.resident_windows(window_groups, bound);
        let candidates: Vec<usize> = (step..=bound).step_by(step).collect();
        let mut res_asc = Vec::new();
        for chunk in candidates.chunks(REFRESH_LOCK_CHUNK_SIZE) {
            let inner = self.inner.lock();
            for &t in chunk {
                let all_resident = checkpoint_groups.iter().all(|g| {
                    let idx = t / g.block_tokens - 1;
                    inner.cache.contains_key(&g.keys[idx])
                });
                if all_resident && has_windows(t) {
                    res_asc.push(t);
                }
            }
        }
        let Some((&tip_t, earlier)) = res_asc.split_last() else {
            return (keep_anchors_asc, drop_ckpt_asc);
        };
        if let Some(bin_step) = std::num::NonZeroUsize::new(keep_step_tokens) {
            let mut previous_bin = None;
            for &t in earlier {
                let bin = (t - 1) / bin_step;
                if previous_bin != Some(bin) {
                    previous_bin = Some(bin);
                    keep_anchors_asc.push(t);
                } else {
                    drop_ckpt_asc.push(t);
                }
            }
        } else {
            keep_anchors_asc.extend_from_slice(earlier);
        }
        keep_anchors_asc.push(tip_t);
        (keep_anchors_asc, drop_ckpt_asc)
    }

    fn select_window_anchors(
        &self,
        window_groups: &[PrefixBlockGroup],
        step: usize,
        bound: usize,
        keep_step_tokens: usize,
        keep_anchors_asc: &mut Vec<usize>,
    ) {
        if step == 0 || bound < step {
            return;
        }
        // Determine the actual rightmost resident SWA tip so aborted or
        // partially saved requests never demote the real resident tip window.
        let has_windows = self.resident_windows(window_groups, bound);
        let mut tip_t = 0usize;
        let mut t = (bound / step) * step;
        while t >= step {
            if has_windows(t) {
                tip_t = t;
                break;
            }
            t -= step;
        }
        if tip_t == 0 {
            return;
        }
        let first_win_t = window_groups
            .iter()
            .map(|g| {
                g.window_tokens
                    .div_ceil(g.block_tokens)
                    .saturating_mul(g.block_tokens)
            })
            .max()
            .unwrap_or(0);
        if first_win_t > 0 && first_win_t < tip_t {
            keep_anchors_asc.push(first_win_t);
        }
        let mut anchor = keep_step_tokens;
        while anchor < tip_t {
            if anchor > first_win_t {
                keep_anchors_asc.push(anchor);
            }
            anchor = anchor.saturating_add(keep_step_tokens);
        }
        keep_anchors_asc.push(tip_t);
    }

    pub(super) fn remove_all(&self) -> Vec<(BlockKey, Arc<SealedBlock>)> {
        let removed = {
            let mut inner = self.inner.lock();
            let reclaimable_blocks = inner.reclaimable.len() as i64;
            let retained_blocks = inner.retained.len() as i64;
            let mut metadata = HashMap::with_capacity(
                inner.reclaimable.len().saturating_add(inner.retained.len()),
            );
            metadata.extend(inner.reclaimable.drain());
            metadata.extend(inner.retained.drain());
            let removed = inner
                .cache
                .remove_all()
                .into_iter()
                .map(|(key, block)| {
                    let inserted_at = metadata.remove(&key).map(|entry| entry.inserted_at);
                    debug_assert!(
                        inserted_at.is_some(),
                        "resident block is missing its replacement metadata"
                    );
                    RemovedResident {
                        inserted_at: inserted_at.unwrap_or_else(Instant::now),
                        key,
                        block,
                    }
                })
                .collect::<Vec<_>>();
            debug_assert_eq!(
                removed.len() as i64,
                reclaimable_blocks + retained_blocks,
                "resident cache and replacement classes diverged"
            );
            debug_assert!(
                metadata.is_empty(),
                "replacement metadata outlives its resident block"
            );
            let metrics = core_metrics();
            metrics
                .cache_resident_blocks
                .add(-reclaimable_blocks, &*CACHE_CLASS_RECLAIMABLE);
            metrics
                .cache_resident_blocks
                .add(-retained_blocks, &*CACHE_CLASS_RETAINED);
            let bytes = std::mem::take(&mut inner.class_bytes);
            inner.pressured = false;
            metrics
                .cache_resident_bytes_by_class
                .add(-(bytes.reclaimable as i64), &*CACHE_CLASS_RECLAIMABLE);
            metrics
                .cache_resident_bytes_by_class
                .add(-(bytes.retained as i64), &*CACHE_CLASS_RETAINED);
            removed
        };
        record_residence_durations(removed, &*CACHE_RESIDENCE_REASON_CLEANUP)
    }

    /// Returns the number of blocks moved.
    pub(crate) fn mark_reclaimable_hashes(
        &self,
        namespace: &str,
        hashes: &[Vec<u8>],
        reason: DemotionReason,
    ) -> usize {
        if hashes.is_empty() {
            return 0;
        }

        let keys: Vec<BlockKey> = hashes
            .iter()
            .map(|hash| BlockKey::new(namespace.to_string(), hash.clone()))
            .collect();
        self.mark_reclaimable_keys(&keys, reason)
    }

    pub(crate) fn mark_reclaimable_hashes_if_generation(
        &self,
        namespace: &str,
        hashes: &[Vec<u8>],
        generations: &HashMap<Vec<u8>, u64>,
    ) {
        if hashes.is_empty() {
            return;
        }

        let mut inner = self.inner.lock();
        let mut moved = Demoted::default();
        for hash in hashes {
            let key = BlockKey::new(namespace.to_string(), hash.clone());
            if let Some(&generation) = generations.get(hash) {
                moved.add(mark_reclaimable_with_generation(
                    &mut inner,
                    &key,
                    Some(generation),
                    DemotionReason::ReclaimHint,
                ));
            }
        }
        moved.record(DemotionReason::ReclaimHint);
    }

    /// Move resident blocks to the reclaimable replacement class.
    ///
    /// The caller supplies complete keys so serving-side paths can classify
    /// the exact blocks they exposed without reconstructing namespace/hash
    /// pairs. Missing blocks and blocks already in the reclaimable class are
    /// ignored. Returns the number of blocks moved.
    pub(crate) fn mark_reclaimable_keys(&self, keys: &[BlockKey], reason: DemotionReason) -> usize {
        if keys.is_empty() {
            return 0;
        }

        let mut inner = self.inner.lock();
        let mut moved = Demoted::default();
        for key in keys {
            moved.add(mark_reclaimable_with_generation(
                &mut inner, key, None, reason,
            ));
        }
        moved.record(reason)
    }

    /// Bytes of retained blocks to offer for decode backup right now.
    ///
    /// Zero until the cache is full: pressure eviction has run, or resident
    /// blocks reach 90% of capacity. Then the gap between the reclaimable
    /// class and its watermark, so a node only asks for as much backup as
    /// it needs to keep cheap eviction victims ready.
    pub(crate) fn backup_report_budget(&self) -> u64 {
        let inner = self.inner.lock();
        backup_report_budget(
            self.capacity_bytes,
            self.backup_reclaimable_percent,
            inner.class_bytes,
            inner.pressured,
        )
    }

    /// Oldest retained blocks, up to `max_bytes` / `max_blocks`, that only
    /// the cache holds.
    ///
    /// These are the next retained blocks pressure eviction would take, so a
    /// decode node copying them lets this node drop them first. Blocks pinned
    /// by an in-flight load or transfer are skipped. Does not touch recency.
    /// Looks at no more than `BACKUP_SCAN_FACTOR * max_blocks` entries, so a
    /// tail full of pinned blocks cannot hold the lock for a scan of millions.
    pub(crate) fn backup_candidates(
        &self,
        max_bytes: u64,
        max_blocks: usize,
    ) -> Vec<(BlockKey, u64)> {
        let inner = self.inner.lock();
        let mut candidates = Vec::new();
        let mut total = 0u64;
        let scan = max_blocks.saturating_mul(BACKUP_SCAN_FACTOR);
        for (key, metadata) in inner.retained.iter().take(scan) {
            if total >= max_bytes || candidates.len() >= max_blocks {
                break;
            }
            if !inner.cache.is_cache_owned_only(key) {
                continue;
            }
            total = total.saturating_add(metadata.bytes);
            candidates.push((key.clone(), metadata.bytes));
        }
        candidates
    }

    #[cfg(test)]
    pub(crate) fn insert_retained_for_test(&self, key: BlockKey, block: Arc<SealedBlock>) {
        let mut inner = self.inner.lock();
        insert_block(&mut inner, key, block, ResidentClass::Retained);
    }

    #[cfg(test)]
    pub(crate) fn resident_generation_for_test(&self, key: &BlockKey) -> u64 {
        self.resident_generations(std::slice::from_ref(key))[0].1
    }

    #[cfg(test)]
    pub(crate) fn remove_lru_batch_for_test(&self, batch_size: usize) {
        drop(self.remove_lru_batch(batch_size));
    }

    #[cfg(test)]
    fn class_bytes(&self) -> ClassBytes {
        self.inner.lock().class_bytes
    }

    #[cfg(test)]
    pub(crate) fn is_reclaimable_for_test(&self, key: &BlockKey) -> bool {
        self.inner.lock().reclaimable.contains_key(key)
    }
}

impl ResidentClass {
    fn attributes(self) -> &'static [opentelemetry::KeyValue] {
        match self {
            Self::Reclaimable => &*CACHE_CLASS_RECLAIMABLE,
            Self::Retained => &*CACHE_CLASS_RETAINED,
        }
    }
}

fn insert_block(
    inner: &mut ReadCacheInner,
    key: BlockKey,
    block: Arc<SealedBlock>,
    class: ResidentClass,
) -> CacheInsertOutcome {
    let footprint_bytes = block.memory_footprint();
    let outcome = inner.cache.insert(key.clone(), block);
    match outcome {
        CacheInsertOutcome::InsertedNew => {
            inner.next_generation = inner.next_generation.wrapping_add(1);
            let generation = inner.next_generation;
            class_lru(inner, class).insert(
                key,
                ResidentMetadata {
                    inserted_at: Instant::now(),
                    generation,
                    bytes: footprint_bytes,
                    demotion_reason: None,
                },
            );
            *class_bytes(inner, class) += footprint_bytes;
            let m = core_metrics();
            m.cache_block_insertions.add(1, &[]);
            m.cache_resident_bytes.add(footprint_bytes as i64, &[]);
            m.cache_resident_blocks.add(1, class.attributes());
            m.cache_resident_bytes_by_class
                .add(footprint_bytes as i64, class.attributes());
        }
        CacheInsertOutcome::AlreadyExists => refresh_recency(inner, &key),
        CacheInsertOutcome::Rejected => {
            core_metrics().cache_block_admission_rejections.add(1, &[]);
        }
    }
    outcome
}

fn class_lru(
    inner: &mut ReadCacheInner,
    class: ResidentClass,
) -> &mut LruCache<BlockKey, ResidentMetadata> {
    match class {
        ResidentClass::Reclaimable => &mut inner.reclaimable,
        ResidentClass::Retained => &mut inner.retained,
    }
}

fn backup_report_budget(
    capacity_bytes: u64,
    reclaimable_percent: u64,
    bytes: ClassBytes,
    pressured: bool,
) -> u64 {
    let resident = bytes.reclaimable.saturating_add(bytes.retained);
    if !pressured
        && resident.saturating_mul(100) < capacity_bytes.saturating_mul(BACKUP_REPORT_USAGE_PERCENT)
    {
        return 0;
    }
    (capacity_bytes / 100 * reclaimable_percent).saturating_sub(bytes.reclaimable)
}

fn class_bytes(inner: &mut ReadCacheInner, class: ResidentClass) -> &mut u64 {
    match class {
        ResidentClass::Reclaimable => &mut inner.class_bytes.reclaimable,
        ResidentClass::Retained => &mut inner.class_bytes.retained,
    }
}

fn refresh_recency(inner: &mut ReadCacheInner, key: &BlockKey) {
    let classified = inner.reclaimable.get(key).is_some() || inner.retained.get(key).is_some();
    debug_assert!(
        classified || !inner.cache.contains_key(key),
        "resident block is missing its replacement class"
    );
}

/// Blocks and bytes moved from retained to reclaimable in one batch.
#[derive(Default)]
struct Demoted {
    blocks: i64,
    bytes: i64,
}

impl Demoted {
    fn add(&mut self, bytes: Option<u64>) {
        if let Some(bytes) = bytes {
            self.blocks += 1;
            self.bytes += bytes as i64;
        }
    }

    /// Update the class metrics once per batch; returns the block count.
    fn record(self, reason: DemotionReason) -> usize {
        if self.blocks > 0 {
            let m = core_metrics();
            m.cache_class_demotions
                .add(self.blocks as u64, reason.attributes());
            m.cache_resident_blocks
                .add(-self.blocks, &*CACHE_CLASS_RETAINED);
            m.cache_resident_blocks
                .add(self.blocks, &*CACHE_CLASS_RECLAIMABLE);
            m.cache_resident_bytes_by_class
                .add(-self.bytes, &*CACHE_CLASS_RETAINED);
            m.cache_resident_bytes_by_class
                .add(self.bytes, &*CACHE_CLASS_RECLAIMABLE);
        }
        self.blocks as usize
    }
}

/// Blocks and bytes promoted back from reclaimable to retained in one batch.
#[derive(Default)]
struct Promoted {
    blocks: i64,
    bytes: i64,
}

impl Promoted {
    fn add(&mut self, bytes: Option<u64>) {
        if let Some(bytes) = bytes {
            self.blocks += 1;
            self.bytes += bytes as i64;
        }
    }

    fn record(self) {
        if self.blocks > 0 {
            let m = core_metrics();
            m.cache_resident_blocks
                .add(self.blocks, &*CACHE_CLASS_RETAINED);
            m.cache_resident_blocks
                .add(-self.blocks, &*CACHE_CLASS_RECLAIMABLE);
            m.cache_resident_bytes_by_class
                .add(self.bytes, &*CACHE_CLASS_RETAINED);
            m.cache_resident_bytes_by_class
                .add(-self.bytes, &*CACHE_CLASS_RECLAIMABLE);
        }
    }
}

/// Returns the footprint moved, or `None` if the block stayed where it was.
fn mark_reclaimable_with_generation(
    inner: &mut ReadCacheInner,
    key: &BlockKey,
    expected_generation: Option<u64>,
    reason: DemotionReason,
) -> Option<u64> {
    if !inner.cache.contains_key(key) {
        return None;
    }
    if let Some(metadata) = inner.reclaimable.peek_mut(key) {
        if metadata.demotion_reason == Some(DemotionReason::PrefixEviction)
            && reason != DemotionReason::PrefixEviction
            && expected_generation.is_none_or(|generation| metadata.generation == generation)
        {
            metadata.demotion_reason = Some(reason);
        }
        return None;
    }
    if let Some(expected_generation) = expected_generation {
        match inner.retained.peek(key) {
            Some(metadata) if metadata.generation == expected_generation => {}
            _ => return None,
        }
    }
    if let Some(mut metadata) = inner.retained.remove(key) {
        metadata.demotion_reason = Some(reason);
        inner.class_bytes.retained -= metadata.bytes;
        inner.class_bytes.reclaimable += metadata.bytes;
        inner.reclaimable.insert(key.clone(), metadata);
        Some(metadata.bytes)
    } else {
        debug_assert!(
            inner.reclaimable.contains_key(key),
            "resident block is missing its replacement class"
        );
        None
    }
}

fn remove_lru(inner: &mut ReadCacheInner, class: ResidentClass) -> Option<RemovedResident> {
    while let Some((key, metadata)) = class_lru(inner, class).remove_lru() {
        let block = inner.cache.remove(&key);
        debug_assert!(
            block.is_some(),
            "replacement class contains a non-resident block"
        );
        let Some(block) = block else {
            continue;
        };
        *class_bytes(inner, class) -= metadata.bytes;
        let metrics = core_metrics();
        metrics.cache_resident_blocks.add(-1, class.attributes());
        metrics
            .cache_resident_bytes_by_class
            .add(-(metadata.bytes as i64), class.attributes());
        metrics
            .cache_block_evictions_by_class
            .add(1, class.attributes());
        return Some(RemovedResident {
            key,
            block,
            inserted_at: metadata.inserted_at,
        });
    }
    None
}

/// Touch a tip anchor key, promoting it back to `retained` ONLY if it was
/// previously demoted locally by `DemotionReason::PrefixEviction` (e.g. a
/// concurrent sibling fork treated this request's tip as an intermediate
/// checkpoint/window). Peer-replicated blocks (`TransferRelease`,
/// `ReclaimHint`, `BackupHint`) stay in `reclaimable` to preserve cluster dedup.
fn touch_or_promote_prefix_evicted(inner: &mut ReadCacheInner, key: &BlockKey) -> Option<u64> {
    if inner.retained.get(key).is_some() {
        return None;
    }
    let can_promote = inner
        .reclaimable
        .peek(key)
        .is_some_and(|m| m.demotion_reason == Some(DemotionReason::PrefixEviction));
    if can_promote {
        if let Some(mut metadata) = inner.reclaimable.remove(key) {
            metadata.demotion_reason = None;
            inner.class_bytes.reclaimable -= metadata.bytes;
            inner.class_bytes.retained += metadata.bytes;
            inner.retained.insert(key.clone(), metadata);
            return Some(metadata.bytes);
        }
    } else {
        inner.reclaimable.get(key);
    }
    None
}

fn min_token_span(groups: &[PrefixBlockGroup]) -> Option<usize> {
    groups
        .iter()
        .map(|g| g.keys.len().saturating_mul(g.block_tokens))
        .min()
}

/// Build the refresh sequence; pressure reclaim evicts in this order.
/// Each entry is `(key, promote_if_prefix_evicted)`, where promotion is enabled
/// only for this request's rightmost tip anchor (checkpoint and/or SWA window).
fn build_refresh_order<'a>(
    full_groups: &'a [PrefixBlockGroup],
    checkpoint_groups: &'a [PrefixBlockGroup],
    window_groups: &'a [PrefixBlockGroup],
    keep_anchors_asc: &[usize],
) -> Vec<(&'a BlockKey, bool)> {
    let est: usize = full_groups.iter().map(|g| g.keys.len()).sum::<usize>()
        + keep_anchors_asc.len() * checkpoint_groups.len()
        + window_groups.iter().map(|g| g.keys.len()).sum::<usize>();
    let mut order = Vec::with_capacity(est);

    let Some(&tip_t) = keep_anchors_asc.last() else {
        // Pure full, full+SWA with keep_step_tokens==0, or hybrid with no resident anchor:
        // interleave window & full blocks by descending token end (window before full on tie).
        let mut tagged: Vec<(usize, u8, &'a BlockKey)> = Vec::with_capacity(est);
        for wg in window_groups {
            for (b, key) in wg.keys.iter().enumerate() {
                tagged.push(((b + 1).saturating_mul(wg.block_tokens), 0, key));
            }
        }
        for fg in full_groups {
            for (b, key) in fg.keys.iter().enumerate() {
                tagged.push(((b + 1).saturating_mul(fg.block_tokens), 1, key));
            }
        }
        tagged.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        order.extend(tagged.into_iter().map(|(_, _, k)| (k, false)));
        return order;
    };

    // Trailing full blocks past the rightmost anchor evict first.
    // Note: in triple-hybrid (Full + SWA + Checkpoint) layouts, any trailing SWA
    // blocks past `tip_t` cannot be resumed without a checkpoint past `tip_t`
    // and are intentionally left untouched to age out naturally.
    for fg in full_groups {
        let lo = tip_t.div_ceil(fg.block_tokens).min(fg.keys.len());
        order.extend(fg.keys[lo..].iter().rev().map(|k| (k, false)));
    }

    // Right-to-left by anchor. Within one anchor the SWA window goes first, then
    // the full segment leading to it, then the checkpoint, so a checkpoint is
    // never evicted before the full blocks that make it usable.
    let tip_idx = keep_anchors_asc.len() - 1;
    for idx in (0..keep_anchors_asc.len()).rev() {
        let is_tip = idx == tip_idx;
        let cur_t = keep_anchors_asc[idx];
        let prev_t = if idx > 0 {
            keep_anchors_asc[idx - 1]
        } else {
            0
        };
        for wg in window_groups {
            let (lo, hi) = window_block_range(wg, cur_t);
            order.extend(wg.keys[lo..hi].iter().rev().map(|k| (k, is_tip)));
        }
        for fg in full_groups {
            let hi = cur_t.div_ceil(fg.block_tokens).min(fg.keys.len());
            let lo = if prev_t == 0 {
                0
            } else {
                prev_t.div_ceil(fg.block_tokens).min(hi)
            };
            order.extend(fg.keys[lo..hi].iter().rev().map(|k| (k, false)));
        }
        for cg in checkpoint_groups {
            order.push((&cg.keys[cur_t / cg.block_tokens - 1], is_tip));
        }
    }
    order
}

fn build_demote_items<'a>(
    checkpoint_groups: &'a [PrefixBlockGroup],
    drop_ckpt_asc: &[usize],
    window_groups: &'a [PrefixBlockGroup],
    drop_win_blocks: &[Vec<usize>],
) -> Vec<(usize, &'a BlockKey)> {
    let mut items = Vec::new();
    for &t in drop_ckpt_asc {
        for cg in checkpoint_groups {
            items.push((t, &cg.keys[t / cg.block_tokens - 1]));
        }
    }
    for (wg, blocks) in window_groups.iter().zip(drop_win_blocks) {
        for &b in blocks {
            items.push(((b + 1).saturating_mul(wg.block_tokens), &wg.keys[b]));
        }
    }
    if items.len() > 1 {
        items.sort_by_key(|&(t, _)| t);
    }
    items
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm(a: usize, b: usize) -> usize {
    if a == 0 || b == 0 {
        return 0;
    }
    (a / gcd(a, b)).checked_mul(b).unwrap_or(0)
}

fn window_block_range(wg: &PrefixBlockGroup, anchor_tokens: usize) -> (usize, usize) {
    if wg.block_tokens == 0 || wg.keys.is_empty() || anchor_tokens == 0 {
        return (0, 0);
    }
    let hi = anchor_tokens.div_ceil(wg.block_tokens).min(wg.keys.len());
    let lo = wg.window_start(anchor_tokens).min(hi);
    (lo, hi)
}

fn collect_uncovered_window_blocks(
    window_groups: &[PrefixBlockGroup],
    keep_anchors_asc: &[usize],
    tip_tokens: usize,
    drop_win_blocks: &mut [Vec<usize>],
) {
    for (wg, out) in window_groups.iter().zip(drop_win_blocks.iter_mut()) {
        let limit = tip_tokens.div_ceil(wg.block_tokens).min(wg.keys.len());
        let mut covered = vec![false; limit];
        for &anchor_t in keep_anchors_asc {
            let (lo, hi) = window_block_range(wg, anchor_t);
            let hi = hi.min(limit);
            for slot in &mut covered[lo..hi] {
                *slot = true;
            }
        }
        for (b, &is_covered) in covered.iter().enumerate() {
            if !is_covered {
                out.push(b);
            }
        }
    }
}

fn remove_lru_batch_from_class(
    inner: &mut ReadCacheInner,
    class: ResidentClass,
    batch_size: usize,
    remaining: &mut u64,
    removed: &mut Vec<RemovedResident>,
) -> bool {
    let candidates = class_lru(inner, class).len();
    for _ in 0..candidates {
        if removed.len() == batch_size || *remaining == 0 {
            return true;
        }

        let Some((key, bytes)) = class_lru(inner, class)
            .iter()
            .next()
            .map(|(key, metadata)| (key.clone(), metadata.bytes))
        else {
            break;
        };
        if inner.cache.is_cache_owned_only(&key) {
            if !removed.is_empty() && bytes > *remaining {
                return true;
            }
            *remaining = remaining.saturating_sub(bytes);
            let block = remove_lru(inner, class)
                .expect("cache-owned LRU candidate must remain resident while locked");
            removed.push(block);
        } else {
            class_lru(inner, class).get(&key);
        }
    }
    false
}

fn record_residence_durations(
    removed: Vec<RemovedResident>,
    attributes: &[opentelemetry::KeyValue],
) -> Vec<(BlockKey, Arc<SealedBlock>)> {
    let removed_at = Instant::now();
    let metrics = core_metrics();
    removed
        .into_iter()
        .map(|entry| {
            metrics.cache_residence_duration.record(
                residence_duration_seconds(entry.inserted_at, removed_at),
                attributes,
            );
            (entry.key, entry.block)
        })
        .collect()
}

fn residence_duration_seconds(inserted_at: Instant, removed_at: Instant) -> f64 {
    removed_at
        .saturating_duration_since(inserted_at)
        .as_secs_f64()
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn make_cache() -> ReadCache {
        ReadCache::new(1 << 20, false, None)
    }

    fn make_block() -> Arc<SealedBlock> {
        Arc::new(SealedBlock::from_slots(Vec::new()))
    }

    fn assert_class(cache: &ReadCache, key: &BlockKey, expected: ResidentClass) {
        let inner = cache.inner.lock();
        assert!(inner.cache.contains_key(key));
        assert_eq!(
            inner.reclaimable.contains_key(key),
            expected == ResidentClass::Reclaimable
        );
        assert_eq!(
            inner.retained.contains_key(key),
            expected == ResidentClass::Retained
        );
    }

    fn resident_metadata(cache: &ReadCache, key: &BlockKey) -> Option<ResidentMetadata> {
        let inner = cache.inner.lock();
        inner
            .reclaimable
            .peek(key)
            .or_else(|| inner.retained.peek(key))
            .copied()
    }

    fn backdate_resident(cache: &ReadCache, key: &BlockKey, age: Duration) -> Instant {
        let inserted_at = Instant::now() - age;
        let mut inner = cache.inner.lock();
        let metadata = if let Some(metadata) = inner.reclaimable.peek_mut(key) {
            metadata
        } else {
            inner
                .retained
                .peek_mut(key)
                .expect("test resident must have replacement metadata")
        };
        metadata.inserted_at = inserted_at;
        inserted_at
    }

    #[tokio::test]
    async fn backup_candidates_follow_retained_tail_and_watermark() {
        use crate::block::{RawBlock, Segment};
        use crate::storage::{StorageConfig, StorageEngine};
        use std::num::NonZeroU64;

        const BLOCK: u64 = 100;
        let engine =
            StorageEngine::new_with_config(1 << 20, false, StorageConfig::default(), &[]).unwrap();
        let sized_block = || {
            let alloc = engine
                .allocate(NonZeroU64::new(BLOCK).unwrap(), None)
                .expect("test pool should have space");
            let ptr = alloc.as_non_null();
            Arc::new(SealedBlock::from_slots(vec![(
                RawBlock::new(vec![Segment::new(ptr, BLOCK as usize, alloc)]),
                pegaflow_common::NumaNode::UNKNOWN,
            )]))
        };
        // Ten 100-byte blocks fill a 1000-byte cache.
        let cache = ReadCache::new(1000, false, None);
        let keys: Vec<BlockKey> = (0..10u8)
            .map(|i| BlockKey::new("ns".into(), vec![i]))
            .collect();
        let pinned = sized_block();
        for (i, key) in keys.iter().enumerate() {
            let block = if i == 1 {
                Arc::clone(&pinned)
            } else {
                sized_block()
            };
            cache.insert_retained_for_test(key.clone(), block);
        }
        assert_eq!(
            cache.class_bytes(),
            ClassBytes {
                reclaimable: 0,
                retained: 1000
            }
        );

        // Full and nothing reclaimable: ask for the 10% watermark.
        assert_eq!(cache.backup_report_budget(), 100);
        // Oldest first; the block pinned by a load or transfer is skipped.
        let hashes = |candidates: Vec<(BlockKey, u64)>| -> Vec<Vec<u8>> {
            candidates.into_iter().map(|(key, _)| key.hash).collect()
        };
        assert_eq!(
            hashes(cache.backup_candidates(250, usize::MAX)),
            [vec![0], vec![2], vec![3]]
        );
        assert_eq!(
            hashes(cache.backup_candidates(u64::MAX, 2)),
            [vec![0], vec![2]]
        );

        cache.mark_reclaimable_keys(&keys[..1], DemotionReason::TransferRelease);
        assert_eq!(
            cache.class_bytes(),
            ClassBytes {
                reclaimable: 100,
                retained: 900
            }
        );
        // Watermark met: nothing to report.
        assert_eq!(cache.backup_report_budget(), 0);

        drop(pinned);
        cache.remove_lru_batch_for_test(2);
        assert_eq!(
            cache.class_bytes(),
            ClassBytes {
                reclaimable: 0,
                retained: 900 - BLOCK
            }
        );
        // Pressure eviction ran, so the cache counts as full below 90%.
        assert_eq!(cache.backup_report_budget(), 100);
        drop(cache.remove_all());
        assert_eq!(cache.class_bytes(), ClassBytes::default());
        assert_eq!(cache.backup_report_budget(), 0);
    }

    #[test]
    fn new_blocks_are_classified_by_source() {
        let cache = make_cache();
        let local = BlockKey::new("ns".into(), vec![1]);
        let ssd = BlockKey::new("ns".into(), vec![2]);
        let remote = BlockKey::new("ns".into(), vec![3]);
        let local_block = make_block();

        cache.batch_insert_refs(&[(local.clone(), local_block)]);
        cache.batch_insert(vec![(ssd.clone(), make_block())]);
        cache.batch_insert_refs(&[(remote.clone(), make_block())]);

        assert_class(&cache, &local, ResidentClass::Retained);
        assert_class(&cache, &ssd, ResidentClass::Retained);
        assert_class(&cache, &remote, ResidentClass::Retained);
    }

    #[test]
    fn reclaimable_blocks_are_evicted_before_retained_blocks() {
        let cache = make_cache();
        let retained = BlockKey::new("ns".into(), vec![1]);
        let reclaimable = BlockKey::new("ns".into(), vec![2]);

        cache.batch_insert(vec![(retained.clone(), make_block())]);
        cache.batch_insert_resident_keys(vec![(reclaimable.clone(), make_block())]);

        let evicted = cache.remove_lru_batch(2);
        assert_eq!(
            evicted.into_iter().map(|(key, _)| key).collect::<Vec<_>>(),
            vec![reclaimable, retained]
        );
    }

    #[tokio::test]
    async fn bounded_reclaim_stops_before_the_next_victim_or_takes_one_oversized() {
        use crate::block::{RawBlock, Segment};
        use crate::storage::{StorageConfig, StorageEngine};
        use std::num::NonZeroU64;

        let engine =
            StorageEngine::new_with_config(1 << 20, false, StorageConfig::default(), &[]).unwrap();
        let cache = make_cache();
        for (id, bytes) in [(1, 64), (2, 128), (3, 32)] {
            let alloc = engine
                .allocate(NonZeroU64::new(bytes).unwrap(), None)
                .unwrap();
            let slot =
                RawBlock::single_segment(Segment::new(alloc.as_non_null(), bytes as usize, alloc));
            cache.batch_insert(vec![(
                BlockKey::new("ns".into(), vec![id]),
                Arc::new(SealedBlock::from_slots(vec![(
                    slot,
                    pegaflow_common::NumaNode::UNKNOWN,
                )])),
            )]);
        }
        for (budget, expected) in [(100, 64), (8, 128), (32, 32)] {
            let evicted = cache.remove_lru_batch_bounded(512, budget);
            assert_eq!(evicted.len(), 1);
            assert_eq!(evicted[0].1.memory_footprint(), expected);
        }
    }

    #[test]
    fn peeked_blocks_stay_out_of_pressure_eviction_while_held() {
        // A backup target re-registers blocks it already holds; holding the
        // peeked Arc until that insert is queued keeps eviction from queuing a
        // removal ahead of it.
        let cache = make_cache();
        let held = BlockKey::new("ns".into(), vec![1]);
        let other = BlockKey::new("ns".into(), vec![2]);
        let missing = BlockKey::new("ns".into(), vec![3]);
        cache.batch_insert(vec![
            (held.clone(), make_block()),
            (other.clone(), make_block()),
        ]);

        let peeked = cache.peek_blocks(&[held.clone(), missing]);
        assert!(peeked[0].is_some() && peeked[1].is_none());
        // `held` is the LRU victim, but the reference keeps it resident.
        let evicted = cache.remove_lru_batch(2);
        assert_eq!(
            evicted.into_iter().map(|(key, _)| key).collect::<Vec<_>>(),
            vec![other]
        );
        drop(peeked);
        assert_eq!(cache.remove_lru_batch(1)[0].0, held);

        // Peeking does not refresh recency.
        let first = BlockKey::new("ns".into(), vec![4]);
        let second = BlockKey::new("ns".into(), vec![5]);
        cache.batch_insert(vec![
            (first.clone(), make_block()),
            (second.clone(), make_block()),
        ]);
        drop(cache.peek_blocks(std::slice::from_ref(&first)));
        assert_eq!(cache.remove_lru_batch(1)[0].0, first);
    }

    #[test]
    fn stale_reclaimable_hint_does_not_demote_reinserted_generation() {
        let cache = make_cache();
        let key = BlockKey::new("ns".into(), vec![1]);
        cache.insert_retained_for_test(key.clone(), make_block());
        let old_generation = cache.resident_generations(std::slice::from_ref(&key))[0].1;

        drop(cache.remove_lru_batch(1));
        cache.insert_retained_for_test(key.clone(), make_block());
        let new_generation = cache.resident_generations(std::slice::from_ref(&key))[0].1;
        assert_ne!(old_generation, new_generation);

        let generations = HashMap::from([(key.hash.clone(), old_generation)]);
        cache.mark_reclaimable_hashes_if_generation(
            "ns",
            std::slice::from_ref(&key.hash),
            &generations,
        );

        assert_class(&cache, &key, ResidentClass::Retained);
    }

    #[test]
    fn pressure_reclaim_ignores_weak_references() {
        let cache = make_cache();
        let key = BlockKey::new("ns".into(), vec![1]);
        let block = make_block();
        let weak = Arc::downgrade(&block);
        cache.batch_insert(vec![(key.clone(), block)]);

        assert_eq!(cache.remove_lru_batch(1)[0].0, key);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn pressure_reclaim_waits_for_external_strong_reference() {
        let cache = make_cache();
        let key = BlockKey::new("ns".into(), vec![1]);
        let block = make_block();
        let external = Arc::clone(&block);
        let weak = Arc::downgrade(&block);
        cache.batch_insert(vec![(key.clone(), block)]);

        assert!(cache.remove_lru_batch(1).is_empty());
        assert_class(&cache, &key, ResidentClass::Retained);

        drop(external);
        assert_eq!(cache.remove_lru_batch(1)[0].0, key);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn local_hit_refreshes_recency_without_changing_class() {
        let cache = make_cache();
        let hit = BlockKey::new("ns".into(), vec![1]);
        let oldest = BlockKey::new("ns".into(), vec![2]);

        cache.batch_insert_resident_keys(vec![
            (hit.clone(), make_block()),
            (oldest.clone(), make_block()),
        ]);
        let inserted_at = backdate_resident(&cache, &hit, Duration::from_secs(60));
        let (count, _) = cache.get_prefix_blocks(std::slice::from_ref(&hit));

        assert_eq!(count, 1);
        assert_eq!(
            resident_metadata(&cache, &hit).unwrap().inserted_at,
            inserted_at
        );
        assert_eq!(cache.remove_lru_batch(1)[0].0, oldest);
        assert_class(&cache, &hit, ResidentClass::Reclaimable);
    }

    #[test]
    fn serving_hit_refreshes_recency_without_changing_class() {
        let cache = make_cache();
        let hit = BlockKey::new("ns".into(), vec![1]);
        let oldest = BlockKey::new("ns".into(), vec![2]);

        cache.batch_insert(vec![
            (hit.clone(), make_block()),
            (oldest.clone(), make_block()),
        ]);
        let inserted_at = backdate_resident(&cache, &hit, Duration::from_secs(60));
        assert_eq!(cache.get_blocks(std::slice::from_ref(&hit)).len(), 1);

        assert_eq!(
            resident_metadata(&cache, &hit).unwrap().inserted_at,
            inserted_at
        );
        assert_eq!(cache.remove_lru_batch(1)[0].0, oldest);
        assert_class(&cache, &hit, ResidentClass::Retained);
    }

    #[test]
    fn already_existing_insert_keeps_original_class() {
        let cache = make_cache();
        let remote_first = BlockKey::new("ns".into(), vec![1]);
        let remote_other = BlockKey::new("ns".into(), vec![2]);
        let local_first = BlockKey::new("ns".into(), vec![3]);
        let local_other = BlockKey::new("ns".into(), vec![4]);

        cache.batch_insert_resident_keys(vec![(remote_first.clone(), make_block())]);
        cache.batch_insert_resident_keys(vec![(remote_other.clone(), make_block())]);
        cache.batch_insert(vec![(remote_first.clone(), make_block())]);
        cache.batch_insert(vec![(local_first.clone(), make_block())]);
        cache.batch_insert(vec![(local_other.clone(), make_block())]);
        cache.batch_insert_resident_keys(vec![(local_first.clone(), make_block())]);

        assert_class(&cache, &remote_first, ResidentClass::Reclaimable);
        assert_class(&cache, &local_first, ResidentClass::Retained);
        assert_eq!(cache.remove_lru_batch(1)[0].0, remote_other);
        assert_eq!(cache.remove_lru_batch(1)[0].0, remote_first);
        assert_eq!(cache.remove_lru_batch(1)[0].0, local_other);
        assert_class(&cache, &local_first, ResidentClass::Retained);
    }

    #[test]
    fn already_existing_insert_preserves_residence_start() {
        let cache = make_cache();
        let key = BlockKey::new("ns".into(), vec![1]);
        cache.batch_insert(vec![(key.clone(), make_block())]);
        let inserted_at = backdate_resident(&cache, &key, Duration::from_secs(60));

        cache.batch_insert_resident_keys(vec![(key.clone(), make_block())]);

        assert_eq!(
            resident_metadata(&cache, &key).unwrap().inserted_at,
            inserted_at
        );
        assert_class(&cache, &key, ResidentClass::Retained);
    }

    #[test]
    fn class_migration_preserves_residence_start() {
        let cache = make_cache();
        let key = BlockKey::new("ns".into(), vec![1]);
        cache.batch_insert(vec![(key.clone(), make_block())]);
        let inserted_at = backdate_resident(&cache, &key, Duration::from_secs(60));

        cache.mark_reclaimable_hashes(
            "ns",
            std::slice::from_ref(&key.hash),
            DemotionReason::ReclaimHint,
        );

        assert_eq!(
            resident_metadata(&cache, &key).unwrap().inserted_at,
            inserted_at
        );
        assert_class(&cache, &key, ResidentClass::Reclaimable);
    }

    #[test]
    fn reinsert_after_eviction_starts_new_residence_episode() {
        let cache = make_cache();
        let key = BlockKey::new("ns".into(), vec![1]);
        cache.batch_insert(vec![(key.clone(), make_block())]);
        let first_inserted_at = backdate_resident(&cache, &key, Duration::from_secs(60));

        cache.remove_lru_batch(1);
        cache.batch_insert(vec![(key.clone(), make_block())]);

        let second_inserted_at = resident_metadata(&cache, &key).unwrap().inserted_at;
        assert!(second_inserted_at > first_inserted_at);
    }

    #[test]
    fn residence_duration_is_non_negative_and_finite() {
        let removed_at = Instant::now();
        let inserted_at = removed_at - Duration::from_secs(60);

        assert_eq!(residence_duration_seconds(inserted_at, removed_at), 60.0);
        assert_eq!(residence_duration_seconds(removed_at, inserted_at), 0.0);
        assert!(residence_duration_seconds(inserted_at, removed_at).is_finite());
    }

    #[test]
    fn local_save_reports_resident_keys() {
        let cache = make_cache();
        let key = BlockKey::new("ns".into(), vec![1]);

        assert_eq!(
            cache.batch_insert_refs(&[(key.clone(), make_block())]),
            vec![key.clone()]
        );
        assert_eq!(
            cache.batch_insert_refs(&[(key.clone(), make_block())]),
            vec![key]
        );
    }

    #[test]
    fn reclaimable_hashes_move_only_matching_residents() {
        let cache = make_cache();
        let retained = BlockKey::new("ns".into(), vec![1]);
        let reclaimable = BlockKey::new("ns".into(), vec![2]);
        let other_namespace = BlockKey::new("other".into(), vec![1]);

        cache.batch_insert(vec![
            (retained.clone(), make_block()),
            (other_namespace.clone(), make_block()),
        ]);
        cache.batch_insert_resident_keys(vec![(reclaimable.clone(), make_block())]);
        cache.mark_reclaimable_hashes(
            "ns",
            &[vec![1], vec![2], vec![3]],
            DemotionReason::ReclaimHint,
        );

        assert_class(&cache, &retained, ResidentClass::Reclaimable);
        assert_class(&cache, &reclaimable, ResidentClass::Reclaimable);
        assert_class(&cache, &other_namespace, ResidentClass::Retained);
    }

    #[test]
    fn reclaimable_hash_for_evicted_block_is_noop() {
        let cache = make_cache();
        let key = BlockKey::new("ns".into(), vec![1]);
        cache.batch_insert(vec![(key.clone(), make_block())]);
        cache.remove_lru_batch(1);

        cache.mark_reclaimable_hashes("ns", &[key.hash], DemotionReason::ReclaimHint);

        assert!(cache.remove_lru_batch(1).is_empty());
    }

    #[test]
    fn get_blocks_returns_existing_skips_missing() {
        let cache = make_cache();
        let key1 = BlockKey::new("ns".into(), vec![1]);
        let key2 = BlockKey::new("ns".into(), vec![2]);
        let key3 = BlockKey::new("ns".into(), vec![3]);

        cache.batch_insert(vec![
            (key1.clone(), make_block()),
            (key3.clone(), make_block()),
        ]);

        // key2 is missing — get_blocks should skip it (unlike prefix scan, no break)
        let result = cache.get_blocks(&[key1.clone(), key2.clone(), key3.clone()]);
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].0, key1);
        assert_eq!(result[1].0, key3);
    }

    #[test]
    fn get_blocks_empty_input_returns_empty() {
        let cache = make_cache();
        let result = cache.get_blocks(&[]);
        assert!(result.is_empty());
    }

    #[test]
    fn get_blocks_all_missing_returns_empty() {
        let cache = make_cache();
        let key1 = BlockKey::new("ns".into(), vec![10]);
        let key2 = BlockKey::new("ns".into(), vec![20]);

        let result = cache.get_blocks(&[key1, key2]);
        assert!(result.is_empty());
    }

    #[test]
    fn get_blocks_is_idempotent() {
        let cache = make_cache();
        let key = BlockKey::new("ns".into(), vec![1]);
        cache.batch_insert(vec![(key.clone(), make_block())]);

        // Call get_blocks twice; both should return the same result
        let result1 = cache.get_blocks(std::slice::from_ref(&key));
        let result2 = cache.get_blocks(std::slice::from_ref(&key));
        assert_eq!(result1.len(), 1);
        assert_eq!(result2.len(), 1);
        assert_eq!(result1[0].0, result2[0].0);
    }

    #[test]
    fn get_blocks_does_not_break_at_first_miss() {
        // Contrast with get_prefix_blocks which stops at first miss
        let cache = make_cache();
        let keys: Vec<BlockKey> = (0u8..5)
            .map(|i| BlockKey::new("ns".into(), vec![i]))
            .collect();

        // Insert only even-indexed keys: 0, 2, 4
        for key in keys.iter().step_by(2) {
            cache.batch_insert(vec![(key.clone(), make_block())]);
        }

        // get_blocks: returns keys 0, 2, 4 (skips 1, 3)
        let result = cache.get_blocks(&keys);
        assert_eq!(result.len(), 3);

        // get_prefix_blocks: stops at key 1 (first miss), returns only key 0
        let (prefix_hit, _) = cache.get_prefix_blocks(&keys);
        assert_eq!(prefix_hit, 1);
    }

    #[test]
    fn remove_all_evicts_resident_blocks() {
        let cache = make_cache();
        let key1 = BlockKey::new("ns".into(), vec![1]);
        let key2 = BlockKey::new("ns".into(), vec![2]);

        cache.batch_insert(vec![
            (key1.clone(), make_block()),
            (key2.clone(), make_block()),
        ]);

        let removed = cache.remove_all();
        assert_eq!(removed.len(), 2);
        assert_eq!(cache.get_blocks(&[key1, key2]).len(), 0);
        let inner = cache.inner.lock();
        assert!(inner.reclaimable.is_empty());
        assert!(inner.retained.is_empty());
        drop(inner);
        assert!(cache.remove_all().is_empty());
    }

    #[test]
    fn batch_insert_resident_keys_excludes_lfu_rejected_blocks() {
        let cache = ReadCache::new(1, true, Some(1));
        let hot_key = BlockKey::new("ns".into(), vec![1]);
        let cold_key = BlockKey::new("ns".into(), vec![2]);

        assert_eq!(
            cache.batch_insert_resident_keys(vec![(hot_key.clone(), make_block())]),
            vec![hot_key.clone()]
        );

        for _ in 0..2 {
            assert_eq!(cache.get_blocks(std::slice::from_ref(&hot_key)).len(), 1);
        }

        assert!(
            cache
                .batch_insert_resident_keys(vec![(cold_key.clone(), make_block())])
                .is_empty()
        );
        assert!(!cache.inner.lock().reclaimable.contains_key(&cold_key));
        assert_eq!(cache.get_blocks(&[hot_key]).len(), 1);
        assert_eq!(cache.get_blocks(&[cold_key]).len(), 0);
    }

    #[test]
    fn batch_insert_resident_keys_includes_already_existing_blocks() {
        let cache = make_cache();
        let key = BlockKey::new("ns".into(), vec![1]);
        cache.batch_insert(vec![(key.clone(), make_block())]);

        assert_eq!(
            cache.batch_insert_resident_keys(vec![(key.clone(), make_block())]),
            vec![key]
        );
    }

    #[test]
    fn refresh_prefix_pure_full_reverses_order_in_class() {
        let cache = make_cache();
        let full: Vec<BlockKey> = (0..4u8)
            .map(|b| BlockKey::new("f".into(), vec![b]))
            .collect();
        for k in &full {
            cache.batch_insert(vec![(k.clone(), make_block())]);
        }
        // Put full[0] in reclaimable to verify no cross-queue promotion.
        cache.mark_reclaimable_keys(&[full[0].clone()], DemotionReason::TransferRelease);

        let fg = PrefixBlockGroup {
            keys: full.clone(),
            block_tokens: 128,
            window_tokens: 0,
            window_start_block: None,
        };
        assert_eq!(cache.refresh_prefix(&[fg], &[], &[], 0), 0);
        assert_class(&cache, &full[0], ResidentClass::Reclaimable);

        // Reclaimable full[0] evicts first, then retained full[3], full[2], full[1] (right -> left).
        let evicted: Vec<BlockKey> = cache
            .remove_lru_batch(4)
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        assert_eq!(
            evicted,
            vec![
                full[0].clone(),
                full[3].clone(),
                full[2].clone(),
                full[1].clone()
            ]
        );
    }

    #[test]
    fn refresh_prefix_checkpoint_fixed_step_interleaved_and_in_class() {
        let cache = make_cache();
        // Heterogeneous cadence: full=128 tok (12 blocks = 1536 tok), ckpt=256 tok (6 slots = 1536 tok).
        let full: Vec<BlockKey> = (0..12u8)
            .map(|b| BlockKey::new("f".into(), vec![b]))
            .collect();
        let ckpt: Vec<BlockKey> = (0..6u8)
            .map(|b| BlockKey::new("c".into(), vec![b]))
            .collect();
        for k in &full {
            cache.batch_insert(vec![(k.clone(), make_block())]);
        }
        // Resident checkpoints at token boundaries 256(c0), 512(c1), 768(c2), 1024(c3), 1280(c4).
        // Leave c5 (1536) absent so full[10..12] are trailing full blocks past rightmost ckpt c4.
        for &b in &[0usize, 1, 2, 3, 4] {
            cache.batch_insert(vec![(ckpt[b].clone(), make_block())]);
        }
        // Mark full[0] reclaimable beforehand to prove no cross-queue promotion.
        cache.mark_reclaimable_keys(&[full[0].clone()], DemotionReason::TransferRelease);

        let fg = PrefixBlockGroup {
            keys: full.clone(),
            block_tokens: 128,
            window_tokens: 0,
            window_start_block: None,
        };
        let cg = PrefixBlockGroup {
            keys: ckpt.clone(),
            block_tokens: 256,
            window_tokens: 0,
            window_start_block: None,
        };
        // keep_step_tokens = 512:
        //   bin 0 = [1..=512]: c0(256) kept, c1(512) dropped
        //   bin 1 = [513..=1024]: c2(768) kept, c3(1024) dropped
        //   tip = c4(1280) always kept.
        assert_eq!(cache.refresh_prefix(&[fg], &[cg], &[], 512), 2);
        assert_class(&cache, &full[0], ResidentClass::Reclaimable);
        assert_class(&cache, &ckpt[1], ResidentClass::Reclaimable);
        assert_class(&cache, &ckpt[3], ResidentClass::Reclaimable);
        for &b in &[0usize, 2, 4] {
            assert_class(&cache, &ckpt[b], ResidentClass::Retained);
        }

        // Reclaimable order: full[0] (in-class refreshed before demote) then dropped ckpts L->R: c1, c3.
        let rec: Vec<BlockKey> = cache
            .remove_lru_batch(3)
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        assert_eq!(rec, vec![full[0].clone(), ckpt[1].clone(), ckpt[3].clone()]);

        // Retained order: trailing full[11], full[10], then per anchor right->left, each
        // full segment before its checkpoint:
        // f9..f6 -> c4(1280) -> f5..f2 -> c2(768) -> f1 -> c0(256) (f0 already evicted from reclaimable).
        let ret: Vec<BlockKey> = cache
            .remove_lru_batch(20)
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        assert_eq!(
            ret,
            vec![
                full[11].clone(),
                full[10].clone(),
                full[9].clone(),
                full[8].clone(),
                full[7].clone(),
                full[6].clone(),
                ckpt[4].clone(),
                full[5].clone(),
                full[4].clone(),
                full[3].clone(),
                full[2].clone(),
                ckpt[2].clone(),
                full[1].clone(),
                ckpt[0].clone(),
            ]
        );
    }

    #[test]
    fn refresh_prefix_swa_fixed_step_retains_windows_and_demotes_middle_left_to_right() {
        let cache = make_cache();
        // Gemma-like Full + SWA: bt=128, window_tokens=255 (2 blocks per anchor), 10 blocks = 1280 tok.
        let full: Vec<BlockKey> = (0..10u8)
            .map(|b| BlockKey::new("f".into(), vec![b]))
            .collect();
        let win: Vec<BlockKey> = (0..10u8)
            .map(|b| BlockKey::new("w".into(), vec![b]))
            .collect();
        for k in full.iter().chain(&win) {
            cache.batch_insert(vec![(k.clone(), make_block())]);
        }

        let fg = PrefixBlockGroup {
            keys: full.clone(),
            block_tokens: 128,
            window_tokens: 0,
            window_start_block: None,
        };
        let wg = PrefixBlockGroup {
            keys: win.clone(),
            block_tokens: 128,
            window_tokens: 255,
            window_start_block: None,
        };
        // keep_step_tokens = 640 (5 blocks):
        //   first_win_t = 256 -> blocks [0, 2)
        //   step 640          -> blocks [3, 5)
        //   tip 1280          -> blocks [8, 10)
        // Dropped middle SWA blocks (L->R): w2, w5, w6, w7.
        assert_eq!(cache.refresh_prefix(&[fg], &[], &[wg], 640), 4);
        for &b in &[2usize, 5, 6, 7] {
            assert_class(&cache, &win[b], ResidentClass::Reclaimable);
        }
        for &b in &[0usize, 1, 3, 4, 8, 9] {
            assert_class(&cache, &win[b], ResidentClass::Retained);
        }

        let rec: Vec<BlockKey> = cache
            .remove_lru_batch(4)
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        assert_eq!(
            rec,
            vec![
                win[2].clone(),
                win[5].clone(),
                win[6].clone(),
                win[7].clone()
            ]
        );
    }

    #[test]
    fn refresh_prefix_triple_hybrid_aligns_swa_to_kept_checkpoints() {
        let cache = make_cache();
        // Full + SWA + Checkpoint: bt=128, window_tokens=127 (1 block), 8 blocks = 1024 tok.
        let full: Vec<BlockKey> = (0..8u8)
            .map(|b| BlockKey::new("f".into(), vec![b]))
            .collect();
        let ckpt: Vec<BlockKey> = (0..8u8)
            .map(|b| BlockKey::new("c".into(), vec![b]))
            .collect();
        let win: Vec<BlockKey> = (0..8u8)
            .map(|b| BlockKey::new("w".into(), vec![b]))
            .collect();
        for k in full.iter().chain(&win) {
            cache.batch_insert(vec![(k.clone(), make_block())]);
        }
        // Resident checkpoints at blocks 0(128), 2(384), 4(640), 5(768), 7(1024).
        for &b in &[0usize, 2, 4, 5, 7] {
            cache.batch_insert(vec![(ckpt[b].clone(), make_block())]);
        }
        let fg = PrefixBlockGroup {
            keys: full.clone(),
            block_tokens: 128,
            window_tokens: 0,
            window_start_block: None,
        };
        let cg = PrefixBlockGroup {
            keys: ckpt.clone(),
            block_tokens: 128,
            window_tokens: 0,
            window_start_block: None,
        };
        let wg = PrefixBlockGroup {
            keys: win.clone(),
            block_tokens: 128,
            window_tokens: 127,
            window_start_block: None,
        };
        // keep_step_tokens = 512:
        //   bin 0 [1..=512]: keep c0(128), drop c2(384)
        //   bin 1 [513..=1024]: keep c4(640), drop c5(768)
        //   tip: keep c7(1024)
        // Kept SWA blocks match kept checkpoints: w0, w4, w7; dropped SWA: w1, w2, w3, w5, w6.
        // Total demoted = 2 ckpt (c2, c5) + 5 win (w1, w2, w3, w5, w6) = 7.
        assert_eq!(cache.refresh_prefix(&[fg], &[cg], &[wg], 512), 7);
        for &b in &[0usize, 4, 7] {
            assert_class(&cache, &ckpt[b], ResidentClass::Retained);
            assert_class(&cache, &win[b], ResidentClass::Retained);
        }
        for &b in &[2usize, 5] {
            assert_class(&cache, &ckpt[b], ResidentClass::Reclaimable);
        }
        for &b in &[1usize, 2, 3, 5, 6] {
            assert_class(&cache, &win[b], ResidentClass::Reclaimable);
        }

        // Retained order per anchor, right->left: SWA window, full segment, checkpoint.
        drop(cache.remove_lru_batch(7));
        let ret: Vec<BlockKey> = cache
            .remove_lru_batch(14)
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        let expected = [
            (&win, 7),
            (&full, 7),
            (&full, 6),
            (&full, 5),
            (&ckpt, 7),
            (&win, 4),
            (&full, 4),
            (&full, 3),
            (&full, 2),
            (&full, 1),
            (&ckpt, 4),
            (&win, 0),
            (&full, 0),
            (&ckpt, 0),
        ];
        assert_eq!(
            ret,
            expected.map(|(group, b): (&Vec<BlockKey>, usize)| group[b].clone())
        );
    }

    #[test]
    fn refresh_keeps_the_last_checkpoint_with_a_complete_swa_window() {
        let page = 1408;
        let group = |ns: &str, window_tokens, window_start_block| PrefixBlockGroup {
            keys: (0..4u8)
                .map(|b| BlockKey::new(ns.into(), vec![b]))
                .collect(),
            block_tokens: page,
            window_tokens,
            window_start_block,
        };
        let full = group("f", 0, None);
        let checkpoints = ["k0", "k1", "k2"].map(|ns| group(ns, 0, None));
        for (start, resident, remaining) in [
            (None, &[0, 1, 2][..], [true, true, true, false]),
            (Some(2), &[0, 2][..], [false, false, true, false]),
        ] {
            let cache = make_cache();
            let window = group("w", 2047, start);
            // Ordinary SWA needs pages 1 and 2 at the third checkpoint.
            // The drafter reads from page 2 onward, so sparse page 1 is immaterial.
            for k in full
                .keys
                .iter()
                .chain(checkpoints.iter().flat_map(|g| &g.keys))
                .chain(resident.iter().map(|&b| &window.keys[b]))
            {
                cache.batch_insert(vec![(k.clone(), make_block())]);
            }
            let demoted = cache.refresh_prefix(
                std::slice::from_ref(&full),
                &checkpoints,
                std::slice::from_ref(&window),
                86 * page,
            );
            drop(cache.remove_lru_batch(demoted));
            // The shallowest checkpoint and the deepest complete tip at 4224 survive.
            for g in &checkpoints {
                assert_eq!(cache.contains_keys(&g.keys[..3]), [true, false, true]);
            }
            assert_eq!(cache.contains_keys(&window.keys), remaining);
        }
    }

    #[test]
    fn refresh_prefix_swa_aborted_suffix_does_not_demote_resident_tip_window() {
        let cache = make_cache();
        // Turn 1 cached 6 blocks (768 tok); Turn 2 aborted with 12-block prompt (blocks 6..12 absent).
        let full: Vec<BlockKey> = (0..12u8)
            .map(|b| BlockKey::new("f".into(), vec![b]))
            .collect();
        let win: Vec<BlockKey> = (0..12u8)
            .map(|b| BlockKey::new("w".into(), vec![b]))
            .collect();
        for b in 0..6 {
            cache.batch_insert(vec![(full[b].clone(), make_block())]);
            cache.batch_insert(vec![(win[b].clone(), make_block())]);
        }

        let fg = PrefixBlockGroup {
            keys: full,
            block_tokens: 128,
            window_tokens: 0,
            window_start_block: None,
        };
        let wg = PrefixBlockGroup {
            keys: win.clone(),
            block_tokens: 128,
            window_tokens: 255, // 2 blocks per window
            window_start_block: None,
        };
        // Rightmost resident tip is 768 (blocks 4..6), first_win_t is 256 (blocks 0..2).
        // Only middle blocks 2, 3 may be demoted; Turn 1's tip window (4, 5) MUST stay retained.
        assert_eq!(cache.refresh_prefix(&[fg], &[], &[wg], 1024), 2);
        for &b in &[0usize, 1, 4, 5] {
            assert_class(&cache, &win[b], ResidentClass::Retained);
        }
        for &b in &[2usize, 3] {
            assert_class(&cache, &win[b], ResidentClass::Reclaimable);
        }
    }

    #[test]
    fn refresh_prefix_swa_zero_step_interleaves_window_and_full_right_to_left() {
        let cache = make_cache();
        let full: Vec<BlockKey> = (0..4u8)
            .map(|b| BlockKey::new("f".into(), vec![b]))
            .collect();
        let win: Vec<BlockKey> = (0..4u8)
            .map(|b| BlockKey::new("w".into(), vec![b]))
            .collect();
        for k in full.iter().chain(&win) {
            cache.batch_insert(vec![(k.clone(), make_block())]);
        }
        let fg = PrefixBlockGroup {
            keys: full.clone(),
            block_tokens: 128,
            window_tokens: 0,
            window_start_block: None,
        };
        let wg = PrefixBlockGroup {
            keys: win.clone(),
            block_tokens: 128,
            window_tokens: 255,
            window_start_block: None,
        };
        assert_eq!(cache.refresh_prefix(&[fg], &[], &[wg], 0), 0);
        // Must interleave w3, f3, w2, f2, w1, f1, w0, f0 (never wipe all windows before full).
        let evicted: Vec<BlockKey> = cache
            .remove_lru_batch(8)
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        assert_eq!(
            evicted,
            vec![
                win[3].clone(),
                full[3].clone(),
                win[2].clone(),
                full[2].clone(),
                win[1].clone(),
                full[1].clone(),
                win[0].clone(),
                full[0].clone(),
            ]
        );
    }

    #[test]
    fn refresh_prefix_promotes_only_prefix_evicted_tip_not_transfer_demoted() {
        let cache = make_cache();
        // Shared prefix of 6 blocks (bt=128): R2 spans 0..6 and demotes c1 (256),
        // which is the tip of concurrent sibling request R1 (0..2).
        let full: Vec<BlockKey> = (0..6u8)
            .map(|b| BlockKey::new("f".into(), vec![b]))
            .collect();
        let ckpt: Vec<BlockKey> = (0..6u8)
            .map(|b| BlockKey::new("c".into(), vec![b]))
            .collect();
        for k in full.iter().chain(&ckpt) {
            cache.batch_insert(vec![(k.clone(), make_block())]);
        }

        let fg_r2 = PrefixBlockGroup {
            keys: full.clone(),
            block_tokens: 128,
            window_tokens: 0,
            window_start_block: None,
        };
        let cg_r2 = PrefixBlockGroup {
            keys: ckpt.clone(),
            block_tokens: 128,
            window_tokens: 0,
            window_start_block: None,
        };
        // R2 keeps c0 (bin 0) and tip c5; demotes c1..c4 via PrefixEviction.
        assert_eq!(cache.refresh_prefix(&[fg_r2], &[cg_r2], &[], 768), 4);
        assert_class(&cache, &ckpt[1], ResidentClass::Reclaimable);

        // Now sibling R1 finishes with prefix 0..2: c1 is R1's own tip and was
        // demoted locally by PrefixEviction, so it promotes back to Retained.
        let fg_r1 = PrefixBlockGroup {
            keys: full[..2].to_vec(),
            block_tokens: 128,
            window_tokens: 0,
            window_start_block: None,
        };
        let cg_r1 = PrefixBlockGroup {
            keys: ckpt[..2].to_vec(),
            block_tokens: 128,
            window_tokens: 0,
            window_start_block: None,
        };
        assert_eq!(cache.refresh_prefix(&[fg_r1], &[cg_r1], &[], 768), 0);
        assert_class(&cache, &ckpt[1], ResidentClass::Retained);

        // Contrast: if c1 is demoted by TransferRelease (copied by a peer),
        // R1 refreshing c1 as tip MUST NOT promote it back to Retained.
        cache.mark_reclaimable_keys(
            std::slice::from_ref(&ckpt[1]),
            DemotionReason::TransferRelease,
        );
        assert_class(&cache, &ckpt[1], ResidentClass::Reclaimable);

        // A peer can fetch c2 after it was already soft-demoted by R2.
        assert_eq!(
            cache.mark_reclaimable_keys(&ckpt[2..3], DemotionReason::TransferRelease),
            0
        );
        let sibling = |keys: &[BlockKey]| PrefixBlockGroup {
            keys: keys[..3].to_vec(),
            block_tokens: 128,
            window_tokens: 0,
            window_start_block: None,
        };
        cache.refresh_prefix(&[sibling(&full)], &[sibling(&ckpt)], &[], 768);
        assert_class(&cache, &ckpt[2], ResidentClass::Reclaimable);
        let fg_r1b = PrefixBlockGroup {
            keys: full[..2].to_vec(),
            block_tokens: 128,
            window_tokens: 0,
            window_start_block: None,
        };
        let cg_r1b = PrefixBlockGroup {
            keys: ckpt[..2].to_vec(),
            block_tokens: 128,
            window_tokens: 0,
            window_start_block: None,
        };
        assert_eq!(cache.refresh_prefix(&[fg_r1b], &[cg_r1b], &[], 768), 0);
        assert_class(&cache, &ckpt[1], ResidentClass::Reclaimable);
    }
}
