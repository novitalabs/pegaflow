/// A prefix fetch uses at most one backing tier.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum PrefetchSource {
    Rdma,
    Ssd,
}

/// Each requested block contributes to exactly one tier.
#[derive(Copy, Clone, Debug)]
pub(super) struct TierAttribution {
    ram: usize,
    rdma: usize,
    ssd: usize,
    miss: usize,
}

impl TierAttribution {
    pub(super) fn record(self) {
        crate::metrics::record_cache_tier_block_requests(self.ram, self.rdma, self.ssd, self.miss);
    }

    pub(super) fn classify(
        total: usize,
        hit: usize,
        backing: usize,
        source: Option<PrefetchSource>,
    ) -> Self {
        let miss = total
            .checked_sub(hit + backing)
            .expect("hit + backing must not exceed total");
        let (rdma, ssd) = match source {
            Some(PrefetchSource::Rdma) => (backing, 0),
            Some(PrefetchSource::Ssd) => (0, backing),
            // `backing == 0` is the only valid shape when no backing tier was
            // selected; if a caller hands us `backing > 0` without a source it
            // is a programmer error, surfaced under debug builds.
            None => {
                debug_assert_eq!(backing, 0, "backing > 0 without a backing source");
                (0, 0)
            }
        };
        let attribution = Self {
            ram: hit,
            rdma,
            ssd,
            miss,
        };
        debug_assert_eq!(
            attribution.sum(),
            total,
            "tier attribution must sum to total"
        );
        attribution
    }

    fn sum(&self) -> usize {
        self.ram + self.rdma + self.ssd + self.miss
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_counts_include_ram_backing_and_residual_misses() {
        let cases = [
            (TierAttribution::classify(7, 3, 0, None), (3, 0, 0, 4, 7)),
            (
                TierAttribution::classify(5, 1, 3, Some(PrefetchSource::Rdma)),
                (1, 3, 0, 1, 5),
            ),
            (
                TierAttribution::classify(6, 1, 2, Some(PrefetchSource::Ssd)),
                (1, 0, 2, 3, 6),
            ),
        ];

        for (attribution, expected) in cases {
            assert_eq!(
                (
                    attribution.ram,
                    attribution.rdma,
                    attribution.ssd,
                    attribution.miss,
                    attribution.sum()
                ),
                expected
            );
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "backing > 0 without a backing source")]
    fn backing_without_source_panics_in_debug() {
        let _ = TierAttribution::classify(4, 1, 1, None);
    }

    #[test]
    #[should_panic(expected = "hit + backing must not exceed total")]
    fn overcounting_panics() {
        let _ = TierAttribution::classify(3, 2, 2, Some(PrefetchSource::Ssd));
    }
}
