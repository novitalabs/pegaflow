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

mod refresh;
pub(crate) use refresh::PrefixBlockGroup;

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

    /// Count a possible resident tail without touching recency or pinning it.
    pub(super) fn resident_prefix_len(&self, keys: &[BlockKey]) -> usize {
        let inner = self.inner.lock();
        keys.iter()
            .take_while(|key| inner.cache.contains_key(key))
            .count()
    }

    /// Position-aligned resident blocks without touching recency. A held
    /// `Arc` keeps the block out of pressure eviction until it is dropped.
    pub(super) fn peek_blocks(&self, keys: &[BlockKey]) -> Vec<Option<Arc<SealedBlock>>> {
        let inner = self.inner.lock();
        keys.iter().map(|k| inner.cache.peek(k)).collect()
    }

    /// Scan cache for a prefix of `keys`, stopping at the first miss.
    pub(super) fn get_prefix_blocks(&self, keys: &[BlockKey]) -> (usize, Vec<Arc<SealedBlock>>) {
        let mut blocks = Vec::with_capacity(keys.len());
        self.extend_prefix(keys, &mut blocks, None);
        (blocks.len(), blocks)
    }

    /// Extend the prefix and return the number of blocks supplied by the fetch.
    pub(super) fn extend_prefix(
        &self,
        keys: &[BlockKey],
        blocks: &mut Vec<Arc<SealedBlock>>,
        fetched: Option<&HashMap<&BlockKey, &Arc<SealedBlock>>>,
    ) -> usize {
        let mut fetched_count = 0;
        let mut inner = self.inner.lock();
        for key in keys {
            if let Some(block) = inner.cache.get(key) {
                refresh_recency(&mut inner, key);
                blocks.push(block);
            } else if let Some(block) = fetched.and_then(|by_key| by_key.get(key)) {
                blocks.push(Arc::clone(block));
                fetched_count += 1;
            } else {
                break;
            }
        }
        fetched_count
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

    pub(super) fn remove_lru_batch(&self, batch_size: usize) -> Vec<(BlockKey, Arc<SealedBlock>)> {
        let removed = {
            let mut inner = self.inner.lock();
            let removed =
                remove_pressure_victims(&mut inner, batch_size, super::RECLAIM_BATCH_BYTES);
            inner.pressured |= !removed.is_empty();
            removed
        };
        record_residence_durations(removed, &*CACHE_RESIDENCE_REASON_PRESSURE)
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
        let mut moved = ClassMovement::default();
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
        moved.record_demotion(DemotionReason::ReclaimHint);
    }

    /// Move resident blocks to the reclaimable replacement class.
    ///
    /// The caller supplies complete keys so serving-side paths can classify
    /// the exact blocks they exposed without reconstructing namespace/hash
    /// pairs. A peer hint supersedes a local prefix demotion even if the
    /// block is already reclaimable. Returns the number of blocks moved.
    pub(crate) fn mark_reclaimable_keys(&self, keys: &[BlockKey], reason: DemotionReason) -> usize {
        if keys.is_empty() {
            return 0;
        }

        let mut inner = self.inner.lock();
        let mut moved = ClassMovement::default();
        for key in keys {
            moved.add(mark_reclaimable_with_generation(
                &mut inner, key, None, reason,
            ));
        }
        moved.record_demotion(reason)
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

/// Blocks and bytes moved between replacement classes in one batch.
#[derive(Default)]
struct ClassMovement {
    blocks: i64,
    bytes: i64,
}

impl ClassMovement {
    fn add(&mut self, bytes: Option<u64>) {
        if let Some(bytes) = bytes {
            self.blocks += 1;
            self.bytes += bytes as i64;
        }
    }

    fn record_demotion(self, reason: DemotionReason) -> usize {
        if self.blocks > 0 {
            core_metrics()
                .cache_class_demotions
                .add(self.blocks as u64, reason.attributes());
            self.record(ResidentClass::Retained, ResidentClass::Reclaimable);
        }
        self.blocks as usize
    }

    fn record(&self, from: ResidentClass, to: ResidentClass) {
        if self.blocks == 0 {
            return;
        }
        let m = core_metrics();
        m.cache_resident_blocks.add(-self.blocks, from.attributes());
        m.cache_resident_blocks.add(self.blocks, to.attributes());
        m.cache_resident_bytes_by_class
            .add(-self.bytes, from.attributes());
        m.cache_resident_bytes_by_class
            .add(self.bytes, to.attributes());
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

fn remove_pressure_victims(
    inner: &mut ReadCacheInner,
    batch_size: usize,
    mut remaining_bytes: u64,
) -> Vec<RemovedResident> {
    let mut removed = Vec::with_capacity(batch_size);
    for class in [ResidentClass::Reclaimable, ResidentClass::Retained] {
        // Visit each candidate at most once, rotating pinned blocks to the back.
        for _ in 0..class_lru(inner, class).len() {
            if removed.len() == batch_size || remaining_bytes == 0 {
                return removed;
            }
            let Some((key, bytes)) = class_lru(inner, class)
                .iter()
                .next()
                .map(|(key, metadata)| (key.clone(), metadata.bytes))
            else {
                break;
            };
            if !inner.cache.is_cache_owned_only(&key) {
                class_lru(inner, class).get(&key);
                continue;
            }
            // Never skip the next victim to fit a smaller block. Allow one
            // oversized block so that every pass can make progress.
            if !removed.is_empty() && bytes > remaining_bytes {
                return removed;
            }
            remaining_bytes = remaining_bytes.saturating_sub(bytes);
            let block = remove_lru(inner, class)
                .expect("cache-owned LRU candidate must remain resident while locked");
            removed.push(block);
        }
    }
    removed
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
    use std::num::NonZeroU64;
    use std::time::Duration;

    use super::*;
    use crate::block::{RawBlock, Segment};
    use crate::storage::{RECLAIM_BATCH_SIZE, StorageConfig, StorageEngine};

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

    fn sized_block(engine: &StorageEngine, bytes: u64) -> Arc<SealedBlock> {
        let alloc = engine
            .allocate(NonZeroU64::new(bytes).unwrap(), None)
            .unwrap();
        let segment = Segment::new(alloc.as_non_null(), bytes as usize, alloc);
        Arc::new(SealedBlock::from_slots(vec![(
            RawBlock::single_segment(segment),
            pegaflow_common::NumaNode::UNKNOWN,
        )]))
    }

    #[tokio::test]
    async fn pressure_reclaim_shares_one_byte_budget_across_lru_classes() {
        let engine =
            StorageEngine::new_with_config(1 << 20, false, StorageConfig::default(), &[]).unwrap();
        let cache = &engine.read_cache;
        let key = |i| BlockKey::new("ns".into(), vec![i]);
        let pinned = sized_block(&engine, 100);
        cache.insert_retained_for_test(key(0), Arc::clone(&pinned));
        for (id, bytes) in [(1, 40), (2, 60), (3, 60), (4, 10), (5, 120), (6, 10)] {
            cache.insert_retained_for_test(key(id), sized_block(&engine, bytes));
        }
        cache.mark_reclaimable_keys(&[key(0), key(2), key(3)], DemotionReason::TransferRelease);

        let evict = || {
            let removed = remove_pressure_victims(&mut cache.inner.lock(), RECLAIM_BATCH_SIZE, 100);
            removed
                .into_iter()
                .map(|victim| victim.key)
                .collect::<Vec<_>>()
        };
        // The retained block fits, but cannot jump ahead of the next reclaimable block.
        assert_eq!(evict(), [key(2)]);
        assert_eq!(evict(), [key(3), key(1)]); // Exact fit across classes.
        drop(pinned);
        assert_eq!(evict(), [key(0)]); // Eligible again after release.
        assert_eq!(evict(), [key(4)]);
        assert_eq!(evict(), [key(5)]); // Oversized first victim.
        assert_eq!(evict(), [key(6)]);
    }

    #[tokio::test]
    async fn backup_candidates_follow_retained_tail_and_watermark() {
        const BLOCK: u64 = 100;
        let engine =
            StorageEngine::new_with_config(1 << 20, false, StorageConfig::default(), &[]).unwrap();
        // Ten 100-byte blocks fill a 1000-byte cache.
        let cache = ReadCache::new(1000, false, None);
        let keys: Vec<BlockKey> = (0..10u8)
            .map(|i| BlockKey::new("ns".into(), vec![i]))
            .collect();
        let pinned = sized_block(&engine, BLOCK);
        for (i, key) in keys.iter().enumerate() {
            let block = if i == 1 {
                Arc::clone(&pinned)
            } else {
                sized_block(&engine, BLOCK)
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

    fn prefix_group(
        ns: &str,
        pages: u8,
        block_tokens: usize,
        window_tokens: usize,
    ) -> PrefixBlockGroup {
        PrefixBlockGroup {
            keys: (0..pages)
                .map(|i| BlockKey::new(ns.into(), vec![i]))
                .collect(),
            block_tokens,
            window_tokens,
            window_start_block: None,
        }
    }

    fn insert_pages(cache: &ReadCache, keys: &[BlockKey]) {
        cache.batch_insert(keys.iter().map(|k| (k.clone(), make_block())).collect());
    }

    fn evict(cache: &ReadCache, count: usize) -> Vec<BlockKey> {
        cache
            .remove_lru_batch(count)
            .into_iter()
            .map(|(k, _)| k)
            .collect()
    }

    #[test]
    fn refresh_full_and_window_without_demotion_interleaves_by_token_end() {
        let full = prefix_group("f", 4, 128, 0);
        let window = prefix_group("w", 4, 128, 255);
        for windows in [&[][..], std::slice::from_ref(&window)] {
            let cache = make_cache();
            insert_pages(&cache, &full.keys);
            for w in windows {
                insert_pages(&cache, &w.keys);
            }
            cache.mark_reclaimable_keys(&full.keys[..1], DemotionReason::TransferRelease);
            assert_eq!(
                cache.refresh_prefix(std::slice::from_ref(&full), &[], windows, 0),
                0
            );
            assert_class(&cache, &full.keys[0], ResidentClass::Reclaimable);
            assert_eq!(evict(&cache, 1), full.keys[..1]);
            let mut expected = Vec::new();
            for i in (0..4).rev() {
                expected.extend(windows.iter().map(|w| w.keys[i].clone()));
                if i > 0 {
                    expected.push(full.keys[i].clone());
                }
            }
            assert_eq!(evict(&cache, 8), expected);
        }
    }

    #[test]
    fn refresh_keeps_first_checkpoint_per_interval_and_last_resident_tip() {
        let cache = make_cache();
        let full = prefix_group("f", 12, 128, 0);
        let ckpt = prefix_group("c", 6, 256, 0);
        insert_pages(&cache, &full.keys);
        insert_pages(&cache, &ckpt.keys[..5]);
        let f = full.keys.clone();
        let c = ckpt.keys.clone();
        // 256 and 768 are the first checkpoints in their bins. 1280 is the tip.
        assert_eq!(cache.refresh_prefix(&[full], &[ckpt], &[], 512), 2);
        assert_eq!(evict(&cache, 2), [c[1].clone(), c[3].clone()]);
        let expected = [
            &f[11], &f[10], &f[9], &f[8], &f[7], &f[6], &c[4], &f[5], &f[4], &f[3], &f[2], &c[2],
            &f[1], &f[0], &c[0],
        ];
        assert_eq!(evict(&cache, 15), expected.map(Clone::clone));
    }

    #[test]
    fn refresh_swa_preserves_windows_including_the_tip_of_an_aborted_save() {
        for (resident, interval, dropped) in [(10, 640, vec![2, 5, 6, 7]), (6, 1024, vec![2, 3])] {
            let cache = make_cache();
            let full = prefix_group("f", 10, 128, 0);
            let window = prefix_group("w", 10, 128, 255);
            insert_pages(&cache, &full.keys[..resident]);
            insert_pages(&cache, &window.keys[..resident]);
            let expected: Vec<_> = dropped
                .into_iter()
                .map(|i| window.keys[i].clone())
                .collect();
            assert_eq!(
                cache.refresh_prefix(&[full], &[], &[window], interval),
                expected.len()
            );
            assert_eq!(evict(&cache, expected.len()), expected);
        }
    }

    #[test]
    fn refresh_interleaves_retained_points_and_demotes_uncovered_windows() {
        let cache = make_cache();
        let full = prefix_group("f", 8, 128, 0);
        let ckpt = prefix_group("c", 8, 128, 0);
        let win = prefix_group("w", 8, 128, 127);
        insert_pages(&cache, &full.keys);
        insert_pages(&cache, &win.keys);
        for i in [0, 2, 4, 5, 7] {
            insert_pages(&cache, &ckpt.keys[i..=i]);
        }
        let (f, c, w) = (full.keys.clone(), ckpt.keys.clone(), win.keys.clone());
        assert_eq!(cache.refresh_prefix(&[full], &[ckpt], &[win], 512), 7);
        let demoted = [&w[1], &c[2], &w[2], &w[3], &c[5], &w[5], &w[6]];
        assert_eq!(evict(&cache, 7), demoted.map(Clone::clone));
        let retained = [
            &w[7], &f[7], &f[6], &f[5], &c[7], &w[4], &f[4], &f[3], &f[2], &f[1], &c[4], &w[0],
            &f[0], &c[0],
        ];
        assert_eq!(evict(&cache, 14), retained.map(Clone::clone));
    }

    #[test]
    fn refresh_promotes_a_shared_tip_unless_a_peer_has_copied_it() {
        let cache = make_cache();
        let full = prefix_group("f", 6, 128, 0);
        let ckpt = prefix_group("c", 6, 128, 0);
        insert_pages(&cache, &full.keys);
        insert_pages(&cache, &ckpt.keys);
        let refresh = |pages| {
            cache.refresh_prefix(
                &[prefix_group("f", pages, 128, 0)],
                &[prefix_group("c", pages, 128, 0)],
                &[],
                768,
            )
        };
        assert_eq!(refresh(6), 4);
        assert_class(&cache, &ckpt.keys[1], ResidentClass::Reclaimable);
        assert_eq!(refresh(2), 0);
        assert_class(&cache, &ckpt.keys[1], ResidentClass::Retained);
        // A peer copied one retained page and one previously demoted page.
        assert_eq!(
            cache.mark_reclaimable_keys(&ckpt.keys[1..3], DemotionReason::TransferRelease),
            1
        );
        for pages in [2, 3] {
            refresh(pages);
            assert_class(
                &cache,
                &ckpt.keys[pages as usize - 1],
                ResidentClass::Reclaimable,
            );
        }
    }

    #[test]
    fn refresh_keeps_the_last_checkpoint_with_a_complete_swa_window() {
        let page = 1408;
        let full = prefix_group("f", 4, page, 0);
        let checkpoints = ["k0", "k1", "k2"].map(|ns| prefix_group(ns, 4, page, 0));
        for (start, resident, remaining) in [
            (None, &[0, 1, 2][..], [true, true, true, false]),
            (Some(2), &[0, 2][..], [false, false, true, false]),
        ] {
            let cache = make_cache();
            let mut window = prefix_group("w", 4, page, 2047);
            window.window_start_block = start;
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
}
