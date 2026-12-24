//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//! Whether an empty Jenga pool can carve a set of per-cache demands.

/// Returns whether an empty pool can carve `demand[cache]` blocks per cache.
///
/// A huge block is carved for exactly one cache, so every cache's demand,
/// converted at its own ratio, is charged against the same huge blocks.
/// Depends on the geometry alone, not on a pool instance.
///
/// # Panics
/// If `cache_ratios` and `demand` differ in length, or a cache with demand
/// has a ratio of zero.
#[must_use]
pub fn pristine_pool_can_satisfy(
    allocatable_huge_blocks: usize,
    cache_ratios: &[usize],
    demand: &[usize],
) -> bool {
    assert_eq!(
        cache_ratios.len(),
        demand.len(),
        "demand must name every cache of the geometry, and only those",
    );
    // Subtract rather than total the claims: a total past `usize::MAX` would
    // have to saturate, and a saturated total fits a pool of `usize::MAX`.
    demand
        .iter()
        .zip(cache_ratios)
        .filter(|&(&num_blocks, _)| num_blocks > 0)
        .try_fold(
            allocatable_huge_blocks,
            |remaining, (&num_blocks, &ratio)| remaining.checked_sub(num_blocks.div_ceil(ratio)),
        )
        .is_some()
}

#[cfg(test)]
mod tests {
    use super::pristine_pool_can_satisfy;

    #[test]
    fn pristine_pool_charges_every_cache_against_the_same_huge_blocks() {
        // Three blocks of a ratio-4 cache claim one huge block, five of a ratio-2
        // cache claim three.
        assert!(pristine_pool_can_satisfy(4, &[4, 2], &[3, 5]));
        assert!(!pristine_pool_can_satisfy(3, &[4, 2], &[3, 5]));
        assert!(pristine_pool_can_satisfy(0, &[4, 2], &[0, 0]));
    }

    #[test]
    fn pristine_pool_does_not_wrap_an_overcommitted_charge_into_a_fit() {
        // The charges total `usize::MAX + 1` huge blocks, one more than the pool
        // holds, so a sum that saturated at `usize::MAX` would call this a fit.
        assert!(!pristine_pool_can_satisfy(
            usize::MAX,
            &[1, 1],
            &[usize::MAX, 1]
        ));
        assert!(pristine_pool_can_satisfy(
            usize::MAX,
            &[1, 1],
            &[usize::MAX, 0]
        ));
    }
}
