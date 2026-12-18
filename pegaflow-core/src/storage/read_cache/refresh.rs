//! The connector supplies ordered page dependencies. The cache decides which
//! points are complete using local residency, without pinning or fetching pages.

use super::{
    BlockKey, ClassMovement, DemotionReason, ReadCache, ReadCacheInner, ResidentClass,
    mark_reclaimable_with_generation, refresh_recency,
};
use crate::storage::column_counts;
use crate::{EngineError, RefreshCandidate, RefreshKeyGroup, RefreshPlan};

// Bound the work done under one cache lock.
const CHUNK: usize = 256;

impl RefreshPlan {
    pub(crate) fn validate(&self) -> Result<(), EngineError> {
        let invalid =
            || EngineError::InvalidArgument("invalid refresh candidate boundaries".into());
        let prefix_len = self
            .prefix_groups
            .iter()
            .map(|g| g.keys.len())
            .sum::<usize>();
        if self.prefix_position > self.member_groups.len()
            || (self.candidates.is_empty() && self.prefix_position != self.member_groups.len())
        {
            return Err(invalid());
        }
        if self.demote
            && !self
                .candidates
                .iter()
                .filter_map(|c| c.keep_group)
                .is_sorted()
        {
            return Err(invalid());
        }
        let mut prev = None;
        for c in &self.candidates {
            if c.ranges.len() != self.member_groups.len()
                || c.prefix_end > prefix_len
                || prev.is_some_and(|p: &RefreshCandidate| p.prefix_end > c.prefix_end)
            {
                return Err(invalid());
            }
            let mut base = 0;
            for (j, r) in c.ranges.iter().enumerate() {
                let end = base + self.member_groups[j].keys.len();
                if r.start < base || r.start > r.end || r.end > end {
                    return Err(invalid());
                }
                if let Some(p) = prev {
                    let before = &p.ranges[j];
                    if before.start > r.start
                        || before.end > r.end
                        || (j >= self.prefix_position && before.end > r.start)
                    {
                        return Err(invalid());
                    }
                }
                base = end;
            }
            prev = Some(c);
        }
        Ok(())
    }
}

impl RefreshKeyGroup {
    fn pages(&self) -> impl Iterator<Item = (&BlockKey, u64)> {
        self.keys
            .iter()
            .enumerate()
            .map(|(i, key)| (key, (i as u64 + 1) * u64::from(self.block_tokens)))
    }
}

impl ReadCache {
    pub(crate) fn refresh_prefix(&self, plan: &RefreshPlan) -> usize {
        let split = plan.prefix_position;
        if plan.candidates.is_empty() {
            self.refresh_fallback(plan);
            return 0;
        }
        let missing = column_counts(
            plan.candidates.iter().map(|c| &c.ranges),
            plan.member_groups
                .iter()
                .flat_map(|g| g.keys.chunks(CHUNK))
                .flat_map(|keys| self.contains_keys(keys))
                .map(|hit| !hit),
        );
        let Some(tip) = missing.iter().rposition(|&n| n == 0) else {
            self.refresh_fallback(plan);
            return 0;
        };

        let mut members = Vec::new();
        let mut cursor = Vec::new();
        for g in &plan.member_groups {
            cursor.push(members.len());
            members.extend(g.pages());
        }
        let leading = cursor.get(split).copied().unwrap_or(members.len());
        // prefix_end counts pages by start, including partially covered pages.
        let mut prefix: Vec<_> = plan
            .prefix_groups
            .iter()
            .enumerate()
            .flat_map(|(j, g)| {
                g.keys
                    .iter()
                    .enumerate()
                    .map(move |(i, key)| (i as u64 * u64::from(g.block_tokens), j, key))
            })
            .collect();
        if plan.prefix_groups.len() > 1 {
            prefix.sort_by_key(|&(start, _, _)| start);
        }
        let mut order = Vec::with_capacity(prefix.len() + members.len());
        let prefix_len = prefix.len();
        let mut prefix_start = 0;
        let mut add_prefix = |order: &mut Vec<_>, end| {
            let segment = &mut prefix[prefix_start..end];
            if plan.prefix_groups.len() > 1 {
                // Reverse traversal touches each group in layout order, deepest page first.
                segment.sort_by_key(|&(_, group, _)| std::cmp::Reverse(group));
            }
            order.extend(segment.iter().map(|&(_, _, key)| (key, false)));
            prefix_start = end;
        };

        // Build most recent first. A shared page belongs at its shallowest
        // retained point, but the deepest point can still promote it.
        let mut demote = Vec::new();
        let mut keep_group = None;
        for (i, c) in plan.candidates[..=tip].iter().enumerate() {
            if missing[i] != 0 {
                continue;
            }
            if plan.demote && i != tip && (c.keep_group.is_none() || c.keep_group == keep_group) {
                demote.extend(c.ranges[split..].iter().cloned().flatten());
                continue;
            }
            keep_group = c.keep_group;
            for r in c.ranges[split..].iter().rev() {
                order.extend(
                    members[r.clone()]
                        .iter()
                        .rev()
                        .map(|&(key, _)| (key, i == tip)),
                );
            }
            add_prefix(&mut order, c.prefix_end);
            for j in (0..split).rev() {
                let r = &c.ranges[j];
                if plan.demote {
                    demote.extend(cursor[j]..r.start);
                }
                let tip_start = plan.candidates[tip].ranges[j].start;
                order.extend(
                    (cursor[j].max(r.start)..r.end).map(|k| (members[k].0, k >= tip_start)),
                );
                cursor[j] = r.end;
            }
        }
        add_prefix(&mut order, prefix_len);
        self.touch_in_reverse(&order);
        // For equal end positions, demote trailing groups first.
        demote.sort_unstable_by_key(|&i| (members[i].1, i < leading, i));
        let mut total = 0;
        for chunk in demote.chunks(CHUNK) {
            let mut inner = self.inner.lock();
            let mut moved = ClassMovement::default();
            for &index in chunk {
                moved.add(mark_reclaimable_with_generation(
                    &mut inner,
                    members[index].0,
                    None,
                    DemotionReason::PrefixEviction,
                ));
            }
            total += moved.record_demotion(DemotionReason::PrefixEviction);
        }
        total
    }

    fn refresh_fallback(&self, plan: &RefreshPlan) {
        // Include tails past the last candidate. Touch leading members before
        // the prefix at equal page ends, preserving layout order within each.
        let mut pages: Vec<_> = plan.member_groups[..plan.prefix_position]
            .iter()
            .chain(&plan.prefix_groups)
            .rev()
            .flat_map(|g| g.pages())
            .collect();
        pages.sort_by_key(|&(_, end)| end);
        let order: Vec<_> = pages.into_iter().map(|(key, _)| (key, false)).collect();
        self.touch_in_reverse(&order);
    }

    fn touch_in_reverse(&self, order: &[(&BlockKey, bool)]) {
        for chunk in order.rchunks(CHUNK) {
            let mut inner = self.inner.lock();
            let mut promoted = ClassMovement::default();
            for &(key, promote) in chunk.iter().rev() {
                if promote {
                    promoted.add(touch_or_promote_prefix_evicted(&mut inner, key));
                } else {
                    refresh_recency(&mut inner, key);
                }
            }
            promoted.record(ResidentClass::Reclaimable, ResidentClass::Retained);
        }
    }
}

fn touch_or_promote_prefix_evicted(inner: &mut ReadCacheInner, key: &BlockKey) -> Option<u64> {
    if inner.retained.get(key).is_some() {
        return None;
    }
    let can_promote = inner
        .reclaimable
        .peek(key)
        .is_some_and(|m| m.demotion_reason == Some(DemotionReason::PrefixEviction));
    if !can_promote {
        inner.reclaimable.get(key);
        return None;
    }
    let mut metadata = inner.reclaimable.remove(key)?;
    metadata.demotion_reason = None;
    inner.class_bytes.reclaimable -= metadata.bytes;
    inner.class_bytes.retained += metadata.bytes;
    inner.retained.insert(key.clone(), metadata);
    Some(metadata.bytes)
}
