//! The connector supplies ordered page dependencies. The cache decides which
//! points are complete using local residency, without pinning or fetching pages.

use super::{
    BlockKey, ClassMovement, DemotionReason, ReadCache, ReadCacheInner, ResidentClass,
    mark_reclaimable_with_generation, refresh_recency,
};
use crate::storage::column_counts;
use crate::{EngineError, RefreshPlan};

// Bound the work done under one cache lock.
const CHUNK: usize = 256;

impl RefreshPlan {
    pub(crate) fn validate(&self, prefix_len: usize, member_len: usize) -> Result<(), EngineError> {
        let invalid =
            || EngineError::InvalidArgument("invalid refresh candidate boundaries".into());
        if !self.page_order.is_empty() && self.page_order.len() != prefix_len + member_len {
            return Err(invalid());
        }
        let Some(last) = self.candidates.last() else {
            return if member_len == 0 && self.prefix_position == 0 {
                Ok(())
            } else {
                Err(invalid())
            };
        };
        if self.prefix_position > last.ranges.len()
            || last.ranges.last().map_or(0, |r| r.end) > member_len
        {
            return Err(invalid());
        }
        let mut prev = None;
        let mut interval = None;
        for c in &self.candidates {
            if c.ranges.len() != last.ranges.len()
                || c.prefix_end > prefix_len
                || prev.is_some_and(|p: &crate::RefreshCandidate| p.prefix_end > c.prefix_end)
                || c.interval.zip(interval).is_some_and(|(new, old)| new < old)
            {
                return Err(invalid());
            }
            let mut base = 0;
            for (j, r) in c.ranges.iter().enumerate() {
                let end = last.ranges[j].end;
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
            interval = c.interval.or(interval);
        }
        Ok(())
    }
}

impl ReadCache {
    pub(crate) fn refresh_prefix(
        &self,
        prefix: &[BlockKey],
        members: &[BlockKey],
        plan: &RefreshPlan,
    ) -> usize {
        let mut order = Vec::with_capacity(prefix.len() + members.len());
        let Some(last) = plan.candidates.last() else {
            order.extend(prefix.iter().map(|key| (key, false)));
            self.touch_in_reverse(&order);
            return 0;
        };
        let missing = column_counts(
            plan.candidates.iter().map(|c| &c.ranges),
            members
                .chunks(CHUNK)
                .flat_map(|keys| self.contains_keys(keys))
                .map(|hit| !hit),
        );
        let tip = plan
            .candidates
            .iter()
            .enumerate()
            .rposition(|(i, c)| !c.intermediate_only && missing[i] == 0);
        let split = plan.prefix_position;
        // The final end of one sequence is the base of the next.
        let mut cursor = vec![0];
        cursor.extend(last.ranges.iter().map(|r| r.end));
        let leading = cursor[split];

        // Within a retained segment keep each prefix sequence contiguous.
        let mut ranks = std::collections::HashMap::new();
        if prefix.windows(2).any(|w| w[0].namespace != w[1].namespace) {
            for key in prefix {
                let next = ranks.len();
                ranks.entry(&key.namespace).or_insert(next);
            }
        }

        let Some(tip) = tip else {
            // With no complete point, interleave the prefix and all leading
            // sequences, including their tails past the last candidate.
            let end = cursor[last.ranges.len()];
            let mut indices: Vec<_> = (0..prefix.len())
                .chain(
                    (0..leading)
                        .chain(end..members.len())
                        .rev()
                        .map(|i| prefix.len() + i),
                )
                .collect();
            if !plan.page_order.is_empty() {
                indices.sort_by_key(|&i| {
                    let rank = if i < prefix.len() && !ranks.is_empty() {
                        ranks[&prefix[i].namespace]
                    } else {
                        ranks.len()
                    };
                    (plan.page_order[i], rank)
                });
            }
            for i in indices {
                let key = if i < prefix.len() {
                    &prefix[i]
                } else {
                    &members[i - prefix.len()]
                };
                order.push((key, false));
            }
            self.touch_in_reverse(&order);
            return 0;
        };

        let mut demote = Vec::new();
        let mut prefix_start = 0;
        let mut add_prefix = |order: &mut Vec<_>, end| {
            let start = order.len();
            order.extend(prefix[prefix_start..end].iter().map(|key| (key, false)));
            if !ranks.is_empty() {
                order[start..].sort_by_key(|(key, _)| ranks[&key.namespace]);
            }
            prefix_start = end;
        };

        // Build most recent first. A shared page belongs at its shallowest
        // retained point, but the deepest point can still promote it.
        let mut interval = None;
        for (i, c) in plan.candidates[..=tip].iter().enumerate() {
            if missing[i] != 0 {
                continue;
            }
            if plan.demote && i != tip && (c.interval.is_none() || c.interval == interval) {
                demote.extend(c.ranges[split..].iter().cloned().flatten());
                continue;
            }
            interval = c.interval;
            for r in c.ranges[split..].iter().rev() {
                order.extend(members[r.clone()].iter().rev().map(|key| (key, i == tip)));
            }
            add_prefix(&mut order, c.prefix_end);
            for j in (0..split).rev() {
                let r = &c.ranges[j];
                if plan.demote {
                    demote.extend(cursor[j]..r.start);
                }
                let tip_start = plan.candidates[tip].ranges[j].start;
                order
                    .extend((cursor[j].max(r.start)..r.end).map(|k| (&members[k], k >= tip_start)));
                cursor[j] = r.end;
            }
        }
        add_prefix(&mut order, prefix.len());
        self.touch_in_reverse(&order);
        if !plan.page_order.is_empty() {
            // For equal end positions, demote trailing sequences first.
            demote.sort_by_key(|&i| (plan.page_order[prefix.len() + i], i < leading, i));
        }
        let mut total = 0;
        for chunk in demote.chunks(CHUNK) {
            let mut inner = self.inner.lock();
            let mut moved = ClassMovement::default();
            for &index in chunk {
                moved.add(mark_reclaimable_with_generation(
                    &mut inner,
                    &members[index],
                    None,
                    DemotionReason::PrefixEviction,
                ));
            }
            total += moved.record_demotion(DemotionReason::PrefixEviction);
        }
        total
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
