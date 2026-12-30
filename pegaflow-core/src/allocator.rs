use offset_allocator::{Allocation as RawAllocation, Allocator as RawAllocator};
use std::{
    fmt::{Display, Formatter, Result as FmtResult},
    num::NonZeroU64,
};

/// Error variants returned by the scaled allocator wrapper.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum AllocatorError {
    /// The configured unit size must be greater than zero.
    InvalidUnitSize,
    /// The requested capacity cannot be represented with the underlying u32 allocator.
    CapacityTooLarge { total_bytes: u64, unit_size: u64 },
    /// The requested allocation is too large for the underlying allocator.
    RequestTooLarge {
        requested_bytes: u64,
        unit_size: u64,
    },
}

impl Display for AllocatorError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            AllocatorError::InvalidUnitSize => write!(f, "unit size must be greater than zero"),
            AllocatorError::CapacityTooLarge {
                total_bytes,
                unit_size,
            } => write!(
                f,
                "capacity {} bytes with unit {} overflows u32 backing allocator",
                total_bytes, unit_size
            ),
            AllocatorError::RequestTooLarge {
                requested_bytes,
                unit_size,
            } => write!(
                f,
                "request {} bytes with unit {} overflows u32 backing allocator",
                requested_bytes, unit_size
            ),
        }
    }
}

/// Represents an allocated region in bytes.
pub(crate) struct Allocation {
    /// Offset from the start of the managed region, in bytes.
    pub offset_bytes: u64,
    /// Actual size of the allocation in bytes (rounded up to `unit_size`, then
    /// to the allocator's size class).
    pub size_bytes: NonZeroU64,
    raw: RawAllocation,
}

impl std::fmt::Debug for Allocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Allocation")
            .field("offset_bytes", &self.offset_bytes)
            .field("size_bytes", &self.size_bytes)
            .finish()
    }
}

/// A thin scaling wrapper around `offset-allocator` that allows byte-level APIs
/// while the underlying allocator works with u32-sized units.
#[derive(Debug)]
pub(crate) struct ScaledOffsetAllocator {
    unit_size: NonZeroU64,
    total_units: u32,
    inner: RawAllocator,
}

impl ScaledOffsetAllocator {
    /// Create a new allocator with explicit `unit_size` and `max_allocs`.
    pub(crate) fn new_with_unit_size_and_max_allocs(
        total_bytes: u64,
        unit_size: u64,
        max_allocs: u32,
    ) -> Result<Self, AllocatorError> {
        let unit_size = NonZeroU64::new(unit_size).ok_or(AllocatorError::InvalidUnitSize)?;

        let total_units = total_bytes / unit_size.get();
        let total_units_u32 =
            u32::try_from(total_units).map_err(|_| AllocatorError::CapacityTooLarge {
                total_bytes,
                unit_size: unit_size.get(),
            })?;

        Ok(Self {
            unit_size,
            total_units: total_units_u32,
            inner: RawAllocator::with_max_allocs(total_units_u32, max_allocs),
        })
    }

    /// Allocate `size_bytes`, rounded up to the allocator's unit size and then
    /// to its size-class boundary.
    ///
    /// `offset-allocator` files a freed region under the size class it rounds
    /// *down* to, but searches for a request from the class it rounds *up* to.
    /// For a size between two class boundaries those differ, so a hole left by
    /// an identical allocation is never reused until it merges with a
    /// neighbour. Requesting the boundary size makes both roundings agree:
    /// equal-size allocations recycle each other's holes, at the cost of at
    /// most 1/8 internal waste.
    pub(crate) fn allocate(
        &mut self,
        size_bytes: u64,
    ) -> Result<Option<Allocation>, AllocatorError> {
        if size_bytes == 0 {
            return Ok(None);
        }

        let too_large = || AllocatorError::RequestTooLarge {
            requested_bytes: size_bytes,
            unit_size: self.unit_size.get(),
        };
        let units = size_bytes.div_ceil(self.unit_size.get());
        let units_u32 = u32::try_from(units).map_err(|_| too_large())?;
        let class_units = size_class_units(units_u32).ok_or_else(too_large)?;

        let Some(raw) = self.inner.allocate(class_units) else {
            return Ok(None);
        };

        let allocated_units = self.inner.allocation_size(raw) as u64;
        let size_bytes = NonZeroU64::new(allocated_units * self.unit_size.get())
            .expect("allocation_size should always be non-zero");
        Ok(Some(Allocation {
            offset_bytes: raw.offset as u64 * self.unit_size.get(),
            size_bytes,
            raw,
        }))
    }

    /// Free a previously allocated region.
    pub(crate) fn free(&mut self, allocation: &Allocation) {
        self.inner.free(allocation.raw);
    }

    /// Return the total managed capacity in bytes (rounded down to `unit_size`).
    pub(crate) fn total_bytes(&self) -> u64 {
        self.unit_size.get() * self.total_units as u64
    }

    /// Largest single request (in bytes) that can ever succeed in this allocator,
    /// accounting for `offset-allocator`'s size-class rounding.
    pub(crate) fn max_allocatable_bytes(&self) -> u64 {
        u64::from(max_size_class_units_at_most(self.total_units)) * self.unit_size.get()
    }

    /// Return a storage report converted to bytes.
    pub(crate) fn storage_report(&self) -> StorageReportBytes {
        let report = self.inner.storage_report();
        StorageReportBytes {
            total_free_bytes: report.total_free_space as u64 * self.unit_size.get(),
            largest_free_allocation_bytes: report.largest_free_region as u64 * self.unit_size.get(),
        }
    }
}

/// Mantissa bits of `offset-allocator`'s size classes (8 classes per power of two).
const SIZE_CLASS_MANTISSA_BITS: u32 = 3;

/// Smallest `offset-allocator` size-class boundary `>= units`, or `None` if it
/// does not fit in `u32`. Sizes below `2^MANTISSA_BITS` are exact classes.
fn size_class_units(units: u32) -> Option<u32> {
    let shift = (u32::BITS - units.leading_zeros()).saturating_sub(SIZE_CLASS_MANTISSA_BITS + 1);
    let rounded = u64::from(units).div_ceil(1 << shift) << shift;
    u32::try_from(rounded).ok()
}

/// Largest `offset-allocator` size-class boundary `<= units`.
fn max_size_class_units_at_most(units: u32) -> u32 {
    if units == 0 {
        return 0;
    }
    let shift = (u32::BITS - units.leading_zeros()).saturating_sub(SIZE_CLASS_MANTISSA_BITS + 1);
    (units >> shift) << shift
}

/// Storage report expressed in bytes.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct StorageReportBytes {
    pub total_free_bytes: u64,
    pub largest_free_allocation_bytes: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_allocator_with_scaled_capacity() {
        let allocator = ScaledOffsetAllocator::new_with_unit_size_and_max_allocs(
            10 * 1024 * 1024 * 1024,
            64,
            128 * 1024,
        )
        .unwrap();
        assert_eq!(allocator.unit_size.get(), 64);
        assert_eq!(
            allocator.total_units,
            (10 * 1024 * 1024 * 1024u64 / 64) as u32
        );
    }

    #[test]
    fn allocate_rounds_up_to_unit_size() {
        let mut allocator =
            ScaledOffsetAllocator::new_with_unit_size_and_max_allocs(1024, 64, 128 * 1024).unwrap();
        let allocation = allocator.allocate(1).unwrap().unwrap();
        assert_eq!(allocation.offset_bytes, 0);
        assert_eq!(allocation.size_bytes.get(), 64);

        let storage = allocator.storage_report();
        assert_eq!(storage.total_free_bytes, 960);
        assert_eq!(storage.largest_free_allocation_bytes, 960);
    }

    #[test]
    fn capacity_is_rounded_down_to_unit_size() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        const UNIT_SIZE: u64 = 256 * MIB;
        let total_bytes = GIB + 123 * MIB;

        let allocator = ScaledOffsetAllocator::new_with_unit_size_and_max_allocs(
            total_bytes,
            UNIT_SIZE,
            128 * 1024,
        )
        .unwrap();
        assert_eq!(allocator.total_units, 4);
        assert_eq!(allocator.total_bytes(), GIB);

        let storage = allocator.storage_report();
        assert_eq!(storage.total_free_bytes, GIB);
        assert_eq!(storage.largest_free_allocation_bytes, GIB);
    }

    #[test]
    fn does_not_allocate_past_unaligned_capacity() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        const UNIT_SIZE: u64 = 256 * MIB;
        let total_bytes = GIB + 123 * MIB;

        let mut allocator = ScaledOffsetAllocator::new_with_unit_size_and_max_allocs(
            total_bytes,
            UNIT_SIZE,
            128 * 1024,
        )
        .unwrap();

        for idx in 0..4 {
            let allocation = allocator.allocate(UNIT_SIZE).unwrap().unwrap();
            assert_eq!(allocation.offset_bytes, idx * UNIT_SIZE);
            assert_eq!(allocation.size_bytes.get(), UNIT_SIZE);
        }
        assert!(allocator.allocate(1).unwrap().is_none());
    }

    #[test]
    fn reuse_after_free_merges_neighboring_regions() {
        let mut allocator =
            ScaledOffsetAllocator::new_with_unit_size_and_max_allocs(256, 64, 128 * 1024).unwrap();
        let a = allocator.allocate(64).unwrap().unwrap();
        let b = allocator.allocate(64).unwrap().unwrap();

        allocator.free(&a);
        allocator.free(&b);

        let merged = allocator.allocate(128).unwrap().unwrap();
        assert_eq!(merged.offset_bytes, 0);
        assert_eq!(merged.size_bytes.get(), 128);
    }

    #[test]
    fn size_class_units_matches_offset_allocator_bins() {
        for units in (1..=70_000u32).chain([425_984, 437_248, 1 << 28, (1 << 28) + 1]) {
            assert_eq!(
                size_class_units(units),
                Some(offset_allocator::ext::min_allocator_size(units)),
                "units={units}"
            );
        }
        assert_eq!(size_class_units(u32::MAX), None);
    }

    #[test]
    fn off_class_size_reuses_hole_of_identical_allocation() {
        // 854 units (~427 KiB pages at 512 B units) sits between the 832 and
        // 896 size classes. Without class rounding the freed 854-unit hole is
        // filed under 832 while the request searches from 896, so the second
        // allocation would fail even though the hole fits exactly.
        const PAGE: u64 = 854;
        const CLASS: u64 = 896;
        let mut allocator =
            ScaledOffsetAllocator::new_with_unit_size_and_max_allocs(4 * CLASS, 1, 1024).unwrap();
        let mut pages: Vec<Allocation> = (0..4)
            .map(|_| allocator.allocate(PAGE).unwrap().unwrap())
            .collect();
        assert!(pages.iter().all(|a| a.size_bytes.get() == CLASS));
        assert!(allocator.allocate(PAGE).unwrap().is_none(), "pool is full");

        let freed = pages.remove(1);
        let freed_offset = freed.offset_bytes;
        allocator.free(&freed);
        let reused = allocator.allocate(PAGE).unwrap().expect("hole is reused");
        assert_eq!(reused.offset_bytes, freed_offset);
    }

    #[test]
    fn rejects_unreasonably_large_requests() {
        let mut allocator =
            ScaledOffsetAllocator::new_with_unit_size_and_max_allocs(1024 * 1024, 1, 128 * 1024)
                .unwrap();
        let too_large = u64::from(u32::MAX) * 2;
        let err = allocator.allocate(too_large).unwrap_err();
        assert_eq!(
            err,
            AllocatorError::RequestTooLarge {
                requested_bytes: too_large,
                unit_size: 1
            }
        );
    }

    #[test]
    fn rejects_invalid_unit_size() {
        let err = ScaledOffsetAllocator::new_with_unit_size_and_max_allocs(1024, 0, 128 * 1024)
            .unwrap_err();
        assert_eq!(err, AllocatorError::InvalidUnitSize);
    }

    #[test]
    fn max_allocatable_bytes_matches_largest_fulfillable_size_class() {
        for total_units in [15u64, 16, 17, 18, 300 * 1024, 512 * 1024] {
            let unit = 512u64;
            let mut allocator = ScaledOffsetAllocator::new_with_unit_size_and_max_allocs(
                total_units * unit,
                unit,
                1024,
            )
            .unwrap();
            let max_bytes = allocator.max_allocatable_bytes();
            assert!(max_bytes > 0 && max_bytes <= total_units * unit);
            let alloc = allocator
                .allocate(max_bytes)
                .unwrap()
                .expect("max_allocatable_bytes must succeed on an empty allocator");
            allocator.free(&alloc);
            assert!(
                allocator.allocate(max_bytes + 1).unwrap().is_none(),
                "exceeding max_allocatable_bytes ({max_bytes}) for {total_units} units must not fit"
            );
        }
    }
}
