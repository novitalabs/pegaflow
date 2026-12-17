//! RPC V2 refreshes replacement order after the request's final save.
//! Only local prefix demotions can be reversed by a later tip refresh.

use super::{
    BlockKey, ClassMovement, DemotionReason, ReadCache, ReadCacheInner, ResidentClass,
    mark_reclaimable_with_generation, refresh_recency,
};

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

impl ReadCache {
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

        let mut demote = Vec::new();
        for t in drop_ckpt_asc {
            for group in checkpoint_groups {
                demote.push((t, &group.keys[t / group.block_tokens - 1]));
            }
        }
        let refresh_order = build_refresh_order(
            full_groups,
            checkpoint_groups,
            window_groups,
            &keep_anchors_asc,
            &mut demote,
            keep_step_tokens > 0,
        );
        for chunk in refresh_order.chunks(REFRESH_LOCK_CHUNK_SIZE) {
            let mut inner = self.inner.lock();
            let mut promoted = ClassMovement::default();
            for &(key, promote_tip) in chunk {
                if promote_tip {
                    promoted.add(touch_or_promote_prefix_evicted(&mut inner, key));
                } else {
                    refresh_recency(&mut inner, key);
                }
            }
            promoted.record(ResidentClass::Reclaimable, ResidentClass::Retained);
        }

        demote.sort_by_key(|&(t, _)| t);
        let mut total_demoted = 0usize;
        for chunk in demote.chunks(REFRESH_LOCK_CHUNK_SIZE) {
            let mut inner = self.inner.lock();
            let mut moved = ClassMovement::default();
            for &(_, key) in chunk {
                moved.add(mark_reclaimable_with_generation(
                    &mut inner,
                    key,
                    None,
                    DemotionReason::PrefixEviction,
                ));
            }
            total_demoted += moved.record_demotion(DemotionReason::PrefixEviction);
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
        let mut res_asc = Vec::new();
        let count = bound / step;
        let chunk = (REFRESH_LOCK_CHUNK_SIZE / checkpoint_groups.len()).max(1);
        for first in (0..count).step_by(chunk) {
            let inner = self.inner.lock();
            for i in first..(first + chunk).min(count) {
                let t = (i + 1) * step;
                if has_windows(t)
                    && checkpoint_groups
                        .iter()
                        .all(|g| inner.cache.contains_key(&g.keys[t / g.block_tokens - 1]))
                {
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
        let Some(tip_t) = (1..=bound / step)
            .rev()
            .map(|n| n * step)
            .find(|&t| has_windows(t))
        else {
            return;
        };
        let first_win_t = window_groups
            .iter()
            .map(|g| {
                g.window_tokens
                    .div_ceil(g.block_tokens)
                    .saturating_mul(g.block_tokens)
            })
            .max()
            .unwrap_or(0);
        if first_win_t > 0 && first_win_t < tip_t && has_windows(first_win_t) {
            keep_anchors_asc.push(first_win_t);
        }
        // A refresh hint cannot select more boundaries than there are pages.
        let interval = keep_step_tokens.max(step);
        keep_anchors_asc.extend(
            (interval..tip_t)
                .step_by(interval)
                .filter(|&t| t > first_win_t && has_windows(t)),
        );
        keep_anchors_asc.push(tip_t);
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

fn min_token_span(groups: &[PrefixBlockGroup]) -> Option<usize> {
    groups
        .iter()
        .map(|g| g.keys.len().saturating_mul(g.block_tokens))
        .min()
}

/// Build the refresh sequence in eviction order within each replacement class.
/// Each entry is `(key, promote_if_prefix_evicted)`, where promotion is enabled
/// only for this request's rightmost tip anchor (checkpoint and/or SWA window).
fn build_refresh_order<'a>(
    full_groups: &'a [PrefixBlockGroup],
    checkpoint_groups: &'a [PrefixBlockGroup],
    window_groups: &'a [PrefixBlockGroup],
    keep_anchors_asc: &[usize],
    demote: &mut Vec<(usize, &'a BlockKey)>,
    demote_windows: bool,
) -> Vec<(&'a BlockKey, bool)> {
    let est: usize = full_groups.iter().map(|g| g.keys.len()).sum::<usize>()
        + keep_anchors_asc.len() * checkpoint_groups.len()
        + window_groups.iter().map(|g| g.keys.len()).sum::<usize>();
    let mut order = Vec::with_capacity(est);

    let Some(&tip_t) = keep_anchors_asc.last() else {
        // Interleave by descending token end. Stable ties put windows before FULL.
        let mut tagged = Vec::with_capacity(est);
        for group in window_groups.iter().chain(full_groups) {
            for (i, key) in group.keys.iter().enumerate().rev() {
                tagged.push(((i + 1).saturating_mul(group.block_tokens), key));
            }
        }
        tagged.sort_by_key(|&(end, _)| std::cmp::Reverse(end));
        order.extend(tagged.into_iter().map(|(_, key)| (key, false)));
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

    // Visit anchors from right to left. Touch the window, then the preceding
    // FULL segment, then the checkpoint to keep it most recent within its class.
    let tip_idx = keep_anchors_asc.len() - 1;
    for idx in (0..keep_anchors_asc.len()).rev() {
        let is_tip = idx == tip_idx;
        let cur_t = keep_anchors_asc[idx];
        let prev_t = keep_anchors_asc[..idx].last().copied().unwrap_or(0);
        for wg in window_groups {
            // Windows overlap. Visit each page only at its last touch in the
            // right-to-left walk, preserving promotion for pages shared with the tip.
            let prev_end = prev_t.div_ceil(wg.block_tokens).min(wg.keys.len());
            let end = cur_t.div_ceil(wg.block_tokens).min(wg.keys.len());
            let start = wg.window_start(cur_t).min(end);
            let tip_start = wg.window_start(tip_t);
            order.extend(
                (prev_end.max(start)..end)
                    .rev()
                    .map(|i| (&wg.keys[i], i >= tip_start)),
            );
            if demote_windows {
                demote.extend((prev_end..start).map(|i| ((i + 1) * wg.block_tokens, &wg.keys[i])));
            }
        }
        for fg in full_groups {
            let hi = cur_t.div_ceil(fg.block_tokens);
            let lo = prev_t.div_ceil(fg.block_tokens);
            order.extend(fg.keys[lo..hi].iter().rev().map(|k| (k, false)));
        }
        for cg in checkpoint_groups {
            order.push((&cg.keys[cur_t / cg.block_tokens - 1], is_tip));
        }
    }
    order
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::block::SealedBlock;

    #[test]
    fn overlapping_windows_touch_each_page_once_and_promote_the_entire_tip() {
        let cache = ReadCache::new(1 << 20, false, None);
        let windows = [PrefixBlockGroup {
            keys: (0..8).map(|i| BlockKey::new("w".into(), vec![i])).collect(),
            block_tokens: 128,
            window_tokens: 511,
            window_start_block: None,
        }];
        let keys = &windows[0].keys;
        cache.batch_insert(
            keys.iter()
                .map(|key| (key.clone(), Arc::new(SealedBlock::from_slots(Vec::new()))))
                .collect(),
        );
        let mut anchors = Vec::new();
        cache.select_window_anchors(&windows, 128, 1024, 1, &mut anchors);
        assert_eq!(anchors, [512, 640, 768, 896, 1024]);
        let mut demote = Vec::new();
        let order = build_refresh_order(&[], &[], &windows, &anchors, &mut demote, true);
        assert!(demote.is_empty());
        assert_eq!(order.len(), keys.len());
        for (i, &(key, promote)) in order.iter().rev().enumerate() {
            assert_eq!(key, &keys[i]);
            assert_eq!(promote, i >= 4);
        }
    }
}
