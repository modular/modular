//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the MAX License:
// https://modular.com/legal/max-license
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//! Spends a verify-token budget by calibrated survival.
//!
//! The batch verifies a fixed total `T = B * w` tokens (the captured
//! graph's shape stays fixed); the survival matrix says which rows
//! deserve them. The split is greedy by `(value desc, position asc,
//! row asc)` with each row taking a prefix of its positions — the
//! host reference of the graph's in-graph selection within one
//! replica; across replicas its expected sum is an upper bound on the
//! graph's. The slot order ranks the raw coefficients, as the graph
//! does; the value summed over those slots imputes confidence at
//! never-labeled positions. The width `w` itself is the controller's
//! choice (`adaptive_width`), which reads the expected accepted drafts
//! these helpers compute.
//!
//! Where the graph lacks per-row verify the budget degenerates to the
//! uniform `B * w` split, which is what equal scores produce here.

use crate::spec_calibrator::{raw_survival_from_coeffs, survival_from_coeffs};

/// The survival matrix `[rows][positions]` from the synced scores and
/// coefficients, row by row through the calibrator's helper.
#[must_use]
pub fn survival_matrix(
    scores: &[f32],
    coeffs: &[f32],
    prior_beta: f32,
    rows: usize,
    positions: usize,
) -> Vec<f32> {
    debug_assert_eq!(scores.len(), rows * positions);
    debug_assert!(coeffs.len() > positions);
    let mut survival = vec![0.0f32; rows * positions];
    for row in 0..rows {
        let row_scores = &scores[row * positions..(row + 1) * positions];
        let row_out = &mut survival[row * positions..(row + 1) * positions];
        survival_from_coeffs(row_scores, coeffs, prior_beta, row_out);
    }
    survival
}

/// The survival matrix on the raw coefficients, the ranking the graph
/// spends its budget on.
#[must_use]
pub fn raw_survival_matrix(
    scores: &[f32],
    coeffs: &[f32],
    rows: usize,
    positions: usize,
) -> Vec<f32> {
    debug_assert_eq!(scores.len(), rows * positions);
    debug_assert!(coeffs.len() > positions);
    let mut survival = vec![0.0f32; rows * positions];
    for row in 0..rows {
        let range = row * positions..(row + 1) * positions;
        raw_survival_from_coeffs(&scores[range.clone()], coeffs, &mut survival[range]);
    }
    survival
}

/// Non-increasing survival with earlier-position ties keeps every
/// budget prefix a prefix of each row.
#[cfg(test)]
pub(crate) fn greedy_order(
    survival: &[f32],
    rows: usize,
    positions: usize,
) -> Vec<(f32, usize, usize)> {
    greedy_order_valued(survival, survival, rows, positions)
}

/// The slots ordered by `rank`, each carrying its `value`; the order is
/// the graph's, the values may be a different estimate over those slots.
pub(crate) fn greedy_order_valued(
    rank: &[f32],
    value: &[f32],
    rows: usize,
    positions: usize,
) -> Vec<(f32, usize, usize)> {
    debug_assert_eq!(rank.len(), rows * positions);
    debug_assert_eq!(value.len(), rows * positions);
    debug_assert!(
        (0..rows).all(|row| (1..positions).all(|position| {
            rank[row * positions + position] <= rank[row * positions + position - 1]
        })),
        "each row must be non-increasing, as calibrated survival is"
    );
    let mut order = Vec::with_capacity(rows * positions);
    if rows == 0 || positions == 0 {
        return Vec::new();
    }
    for row in 0..rows {
        for position in 0..positions {
            let at = row * positions + position;
            order.push((rank[at], value[at], position, row));
        }
    }
    order.sort_unstable_by(|&a, &b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    order.into_iter().map(|(_, v, p, r)| (v, p, r)).collect()
}

/// The sum of the first `count` takes, capped at the order.
pub(crate) fn order_prefix_sum(order: &[(f32, usize, usize)], count: usize) -> f64 {
    order[..count.min(order.len())]
        .iter()
        .map(|&(value, _, _)| f64::from(value))
        .sum()
}

/// The sum of the top `rows * width` survival values, capped at the
/// matrix; rows must be non-increasing.
#[cfg(test)]
pub(crate) fn expected_accepted(
    survival: &[f32],
    rows: usize,
    positions: usize,
    width: usize,
) -> f64 {
    let order = greedy_order(survival, rows, positions);
    order_prefix_sum(&order, rows * width)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The host reference of the graph's per-replica split: greedy by
    /// value, then position, then row, so a row's takes are a prefix.
    fn top_t_lengths(survival: &[f32], rows: usize, positions: usize, budget: usize) -> Vec<u32> {
        let order = super::greedy_order(survival, rows, positions);
        let mut lengths = vec![0u32; rows];
        let take = budget.min(rows * positions);
        for &(_, _, row) in &order[..take] {
            lengths[row] += 1;
        }
        lengths
    }

    #[test]
    fn survival_matrix_matches_the_row_helper() {
        let coeffs = [0.1f32, -0.2, 0.3, 0.0];
        let scores = [0.5f32, -0.5, 1.0, 0.25, -0.25, 0.75];
        // The prior matches position 0's intercept, so the helper lifts
        // and the matrix must thread the same prior to agree.
        let matrix = survival_matrix(&scores, &coeffs, -0.2, 2, 3);
        for row in 0..2 {
            let mut expected = [0.0f32; 3];
            survival_from_coeffs(&scores[row * 3..row * 3 + 3], &coeffs, -0.2, &mut expected);
            assert_eq!(matrix[row * 3..row * 3 + 3], expected);
        }
    }

    #[test]
    fn the_budget_is_spent_exactly() {
        let rows = 5;
        let positions = 4;
        // A fixed matrix with ties, each row non-increasing.
        #[allow(clippy::cast_precision_loss)] // A fixed irregular matrix.
        let survival: Vec<f32> = (0..rows * positions)
            .map(|index| {
                let row = index / positions;
                let position = index % positions;
                (13 - position * 2 - row) as f32 / 13.0
            })
            .collect();
        #[allow(clippy::cast_possible_truncation)] // The positions fit u32 here.
        let max_length = positions as u32;
        for budget in [0, 1, 3, 10, rows * positions, rows * positions + 5] {
            let lengths = top_t_lengths(&survival, rows, positions, budget);
            let spent: u32 = lengths.iter().sum();
            #[allow(clippy::cast_possible_truncation)] // The budget fits u32 here.
            let exact = budget.min(rows * positions) as u32;
            assert_eq!(spent, exact, "budget {budget}");
            assert!(lengths.iter().all(|&length| length <= max_length));
        }
    }

    #[test]
    fn a_larger_budget_extends_every_row() {
        let rows = 4;
        let positions = 4;
        #[allow(clippy::cast_precision_loss)] // A fixed irregular matrix.
        let survival: Vec<f32> = (0..rows * positions)
            .map(|index| {
                let row = index / positions;
                let position = index % positions;
                (13 - position * 2 - row) as f32 / 13.0
            })
            .collect();
        let small = top_t_lengths(&survival, rows, positions, 5);
        let large = top_t_lengths(&survival, rows, positions, 12);
        for row in 0..rows {
            assert!(small[row] <= large[row], "row {row} shrank");
        }
    }

    #[test]
    fn equal_scores_split_the_budget_uniformly() {
        let rows = 4;
        let positions = 4;
        let survival = vec![0.5f32; rows * positions];
        let lengths = top_t_lengths(&survival, rows, positions, rows * 2);
        assert!(
            lengths.iter().all(|&length| length == 2),
            "lengths {lengths:?}"
        );
        // Repeat runs agree: the tiebreak is part of the contract.
        assert_eq!(lengths, top_t_lengths(&survival, rows, positions, rows * 2));
    }

    #[test]
    fn hopeless_rows_get_nothing() {
        let survival = [1e-6f32, 1e-6, 1e-6, 1e-6, 0.9, 0.9, 0.8, 0.8];
        let lengths = top_t_lengths(&survival, 2, 4, 2);
        assert_eq!(lengths, vec![0, 2]);
    }

    #[test]
    fn ties_take_the_earlier_row_first() {
        // Rows 0 and 1 tie at both positions; the earlier row spends
        // first, so its length reaches further.
        let survival = [0.9f32, 0.5, 0.9, 0.5, 0.2, 0.2];
        let lengths = top_t_lengths(&survival, 3, 2, 3);
        assert_eq!(lengths, vec![2, 1, 0]);
    }

    #[test]
    fn equal_positions_take_the_earlier_one_first() {
        let survival = [0.5f32, 0.5];
        let order = super::greedy_order(&survival, 1, 2);
        assert_eq!(order, vec![(0.5, 0, 0), (0.5, 1, 0)]);
    }

    #[test]
    fn expected_accepted_matches_the_take_order() {
        // The order interleaves positions; a row's takes are a prefix.
        let survival = [0.9f32, 0.8, 0.2, 0.1, 0.7, 0.6, 0.4, 0.3];
        let cases = [(1usize, 1.7f64), (2, 3.0), (3, 3.7), (4, 4.0)];
        for &(width, expected) in &cases {
            let accepted = expected_accepted(&survival, 2, 4, width);
            assert!(
                (accepted - expected).abs() < 1e-5,
                "width {width}: {accepted} vs {expected}"
            );
        }
    }
}
