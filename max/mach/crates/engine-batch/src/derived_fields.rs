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
//! The values of the batch-context fields that derive from request and
//! scheduler state alone: window extents, token lookback, image-span masks
//! and the context replay plan.
//!
//! Every function here is pure. The executor collects one [`StepRow`] per
//! row of a step (replicas concatenated in order, pad rows included), calls
//! the function a planned slot's [`Field`](crate::Field) names, and stages the
//! result in the slot's dtype. Nothing here knows a model: the window comes
//! from the artifact's windowed cache leaf and the lookback width from the
//! slot's shape.

/// One row of a step, as the scheduler holds it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepRow {
    /// Tokens the host knows are cached ahead of this step's active tokens.
    pub cached: usize,
    /// The step's active tokens for the row: a prompt chunk, or a decode
    /// row's anchor token.
    pub active: usize,
    /// Whether the row carries a prompt chunk rather than a decode token.
    pub prefill: bool,
    /// Whether the row only pads a replica to the step's row count.
    pub padding: bool,
    /// The row the request sat at in the step still in flight, when the
    /// row's device state runs ahead of `cached` by tokens only the device
    /// knows yet: that step's accepted drafts. The step recorded the
    /// request's token history at that row.
    pub in_flight_row: Option<usize>,
}

/// The extent of [`Field::WindowRows`](crate::Field::WindowRows): each row's
/// active tokens capped at the cache `window`, summed.
#[must_use]
pub fn window_rows(rows: &[StepRow], window: usize) -> usize {
    rows.iter().map(|row| row.active.min(window)).sum()
}

/// [`Field::LookbackTokens`](crate::Field::LookbackTokens) and
/// [`Field::LookbackMask`](crate::Field::LookbackMask), each `[rows, width]`
/// row-major. Slot `j` of a row is the token at `cached - 1 - j`, or `-1`
/// (mask 0) before the sequence start. `token_at(row, position)` reads the
/// request's tokens, prompt then generated; `masked(row, position)` says
/// whether that position must not feed token-history features.
#[must_use]
pub fn lookback(
    rows: &[StepRow],
    width: usize,
    token_at: impl Fn(usize, usize) -> Option<i64>,
    masked: impl Fn(usize, usize) -> bool,
) -> (Vec<i64>, Vec<u8>) {
    let mut tokens = vec![-1; rows.len() * width];
    let mut mask = vec![0; rows.len() * width];
    for (i, row) in rows.iter().enumerate() {
        if row.padding {
            continue;
        }
        for j in 0..width {
            let Some(position) = row.cached.checked_sub(j + 1) else {
                break;
            };
            if let Some(token) = token_at(i, position) {
                tokens[i * width + j] = token;
                mask[i * width + j] = u8::from(masked(i, position));
            }
        }
    }
    (tokens, mask)
}

/// The [`Field::LookbackSource`](crate::Field::LookbackSource) of each row:
/// for a decode row in flight, whose history only the device has, the row the
/// step in flight recorded that history at; -1 for every other row, which
/// reads the host lookback. A prompt row restarts from host-known tokens even
/// when its request was in flight. MAX Serve's `EngramLookbackBatchState`
/// stages the same map.
#[must_use]
pub fn lookback_source(rows: &[StepRow]) -> Vec<i64> {
    rows.iter()
        .map(|row| match row.in_flight_row {
            Some(at) if !row.prefill && !row.padding => {
                i64::try_from(at).expect("a row index fits i64")
            }
            _ => -1,
        })
        .collect()
}

/// The [`Field::ImageTokenMask`](crate::Field::ImageTokenMask): one byte per
/// merged row, each row's active tokens then its `verify_width` drafts.
/// `is_image(row, position)` says whether the request's token at an absolute
/// position sits in an image span; drafts are text.
#[must_use]
pub fn image_token_mask(
    rows: &[StepRow],
    verify_width: usize,
    is_image: impl Fn(usize, usize) -> bool,
) -> Vec<u8> {
    let mut mask = Vec::with_capacity(
        rows.iter()
            .map(|row| row.active + verify_width)
            .sum::<usize>(),
    );
    for (i, row) in rows.iter().enumerate() {
        mask.extend((row.cached..row.cached + row.active).map(|p| u8::from(is_image(i, p))));
        mask.resize(mask.len() + verify_width, 0);
    }
    mask
}

/// A step's context replay plan: the
/// [`Field::ReplaySkip`](crate::Field::ReplaySkip) values, and per replica
/// the [`Field::ReplayRowIndices`](crate::Field::ReplayRowIndices),
/// [`Field::ReplayOffsets`](crate::Field::ReplayOffsets) and
/// [`Field::ReplayLongest`](crate::Field::ReplayLongest) values.
///
/// Rows are merged: each row's active tokens then its verify drafts. The
/// plan that keeps every merged row ([`Self::keep_all`]) runs a graph exactly
/// as one without a plan; the trim ([`Self::trim`]) drops the front of long
/// prompt chunks, which the decoder layers past the last KV source never need.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayPlan {
    /// `[rows]` merged rows dropped from each row's front: none.
    pub skip: Vec<i32>,
    /// Each replica's kept rows, in replica order.
    pub replicas: Vec<ReplicaReplay>,
}

/// One replica's kept rows, staged on that replica's device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplicaReplay {
    /// `[kept]` each kept row's merged row, counted from the replica's first
    /// merged row.
    pub row_indices: Vec<i32>,
    /// `[replica rows + 1]` cumulative kept rows over the replica's rows,
    /// from 0.
    pub offsets: Vec<u32>,
    /// The replica's longest kept span, 0 for an empty replica: the extent
    /// of its [`Field::ReplayLongest`](crate::Field::ReplayLongest) input.
    pub longest: usize,
}

impl ReplayPlan {
    /// The longest active row a step needs before it trims: MAX's
    /// `build_replay_plan` `min_tokens`. It is a constant because the
    /// export's contract, not the environment, decides whether replay runs
    /// at all.
    pub const MIN_TOKENS: usize = 256;

    /// The plan that keeps every merged row of the step. `replica_splits`
    /// are the replicas' row boundaries, one more than the replica count
    /// (`[0, rows]` for one replica).
    #[must_use]
    pub fn keep_all(rows: &[StepRow], verify_width: usize, replica_splits: &[usize]) -> Self {
        Self::from_skips(rows, &vec![0; rows.len()], verify_width, replica_splits)
    }

    /// The step's plan: the trim when it fires, every row otherwise.
    #[must_use]
    pub fn for_step(
        rows: &[StepRow],
        verify_width: usize,
        replica_splits: &[usize],
        window: usize,
        min_tokens: usize,
    ) -> Self {
        Self::trim(rows, verify_width, replica_splits, window, min_tokens)
            .unwrap_or_else(|| Self::keep_all(rows, verify_width, replica_splits))
    }

    /// The trim plan, or `None` where it drops nothing: no prompt row, no
    /// row with `min_tokens` active tokens, or no row long enough to trim.
    ///
    /// The arithmetic is MAX's trim plan (`deepseekV41/replay.py`
    /// `build_replay_plan`):
    /// every row keeps its final `window` plus the alignment remainder of its
    /// end, so the window pages it writes stay whole; a row in flight stays
    /// whole (its device position runs ahead of `cached`); the verify drafts
    /// behind each row always stay. A prompt chunk's dropped rows write no
    /// decoder window KV, so the executor declares them to the KV pool.
    #[must_use]
    pub fn trim(
        rows: &[StepRow],
        verify_width: usize,
        replica_splits: &[usize],
        window: usize,
        min_tokens: usize,
    ) -> Option<Self> {
        if window == 0
            || min_tokens == 0
            || !rows.iter().any(|row| row.prefill)
            || rows.iter().map(|row| row.active).max()? < min_tokens
        {
            return None;
        }
        let skips: Vec<usize> = (rows.iter())
            .map(|row| {
                if row.in_flight_row.is_some() || row.padding {
                    0
                } else {
                    ((row.cached + row.active) / window * window)
                        .saturating_sub(window + row.cached)
                }
            })
            .collect();
        skips
            .iter()
            .any(|&skip| skip > 0)
            .then(|| Self::from_skips(rows, &skips, verify_width, replica_splits))
    }

    /// Whether the plan drops any row.
    #[must_use]
    pub fn trimmed(&self) -> bool {
        self.skip.iter().any(|&skip| skip > 0)
    }

    fn from_skips(
        rows: &[StepRow],
        skips: &[usize],
        verify_width: usize,
        replica_splits: &[usize],
    ) -> Self {
        assert_eq!(
            replica_splits.last().copied(),
            Some(rows.len()),
            "the replica splits cover the step's rows"
        );
        let mut merged_starts = Vec::with_capacity(rows.len() + 1);
        merged_starts.push(0);
        for row in rows {
            merged_starts.push(merged_starts.last().unwrap() + row.active + verify_width);
        }
        let replicas = replica_splits
            .windows(2)
            .map(|pair| {
                let base = merged_starts[pair[0]];
                let mut row_indices = Vec::new();
                let mut offsets = Vec::with_capacity(pair[1] - pair[0] + 1);
                offsets.push(0);
                let mut longest = 0;
                for i in pair[0]..pair[1] {
                    let kept = merged_starts[i] + skips[i] - base..merged_starts[i + 1] - base;
                    longest = longest.max(kept.len());
                    row_indices.extend(kept.map(to_i32));
                    offsets.push(u32::try_from(row_indices.len()).expect("kept rows fit u32"));
                }
                ReplicaReplay {
                    row_indices,
                    offsets,
                    longest,
                }
            })
            .collect();
        Self {
            skip: skips.iter().map(|&skip| to_i32(skip)).collect(),
            replicas,
        }
    }
}

fn to_i32(value: usize) -> i32 {
    i32::try_from(value).expect("a row index fits i32")
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 128;

    fn prompt(cached: usize, active: usize) -> StepRow {
        StepRow {
            cached,
            active,
            prefill: true,
            ..StepRow::default()
        }
    }

    fn decode(cached: usize) -> StepRow {
        StepRow {
            cached,
            active: 1,
            ..StepRow::default()
        }
    }

    #[test]
    fn window_rows_cap_each_row_at_the_window() {
        assert_eq!(
            window_rows(&[prompt(0, 300), decode(9), prompt(0, 5)], W),
            134
        );
        assert_eq!(window_rows(&[], W), 0);
    }

    #[test]
    fn lookback_reads_the_newest_predecessors_first() {
        let history = [7_i64, 11, 13, 17, 19];
        let image = [1_usize, 2];
        let rows = [prompt(0, 1), prompt(1, 1), prompt(3, 1), prompt(5, 1)];
        let (tokens, mask) = lookback(
            &rows,
            3,
            |_, position| history.get(position).copied(),
            |_, position| image.contains(&position),
        );
        assert_eq!(tokens, [-1, -1, -1, 7, -1, -1, 13, 11, 7, 19, 17, 13]);
        assert_eq!(mask, [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1]);
    }

    #[test]
    fn lookback_leaves_pad_rows_empty() {
        let pad = StepRow {
            padding: true,
            ..decode(4)
        };
        let (tokens, mask) = lookback(&[pad], 2, |_, _| Some(5), |_, _| true);
        assert_eq!(tokens, [-1, -1]);
        assert_eq!(mask, [0, 0]);
    }

    #[test]
    fn only_in_flight_decode_rows_read_device_history() {
        let in_flight = |at: usize, cached: usize| StepRow {
            in_flight_row: Some(at),
            ..decode(cached)
        };
        let resumed = StepRow {
            in_flight_row: Some(1),
            ..prompt(10, 4)
        };
        let pad = StepRow {
            padding: true,
            in_flight_row: Some(4),
            ..decode(0)
        };
        // Two rows in flight, reordered since the step that recorded them:
        // each reads its own history row, not the other's.
        assert_eq!(
            lookback_source(&[in_flight(3, 10), decode(10), in_flight(0, 7), resumed, pad]),
            [3, -1, 0, -1, -1]
        );
    }

    #[test]
    fn image_mask_covers_active_rows_then_text_drafts() {
        let rows = [prompt(2, 3), decode(8)];
        let mask = image_token_mask(&rows, 2, |row, position| {
            (row == 0 && position == 3) || (row == 1 && position == 8)
        });
        assert_eq!(mask, [0, 1, 0, 0, 0, 1, 0, 0]);
        assert!(image_token_mask(&[], 2, |_, _| true).is_empty());
    }

    #[test]
    fn every_row_is_kept_whole() {
        let in_flight = StepRow {
            in_flight_row: Some(0),
            ..prompt(0, 1000)
        };
        let rows = [prompt(1024, 4096), in_flight, decode(40)];
        let plan = ReplayPlan::keep_all(&rows, 5, &[0, 3]);
        assert_eq!(plan.skip, [0, 0, 0]);
        assert_eq!(plan.replicas[0].offsets, [0, 4101, 5106, 5112]);
        assert_eq!(plan.replicas[0].row_indices, (0..5112).collect::<Vec<_>>());
        assert_eq!(plan.replicas[0].longest, 4101);
    }

    #[test]
    fn a_long_prompt_keeps_its_final_window_and_alignment_remainder() {
        // 1024 cached + 4096 active ends at 5120: keep [4992, 5120) plus the
        // drafts, skip 5120 - 128 - 1024 = 3968 rows.
        let rows = [prompt(1024, 4096), decode(40)];
        let plan = ReplayPlan::for_step(&rows, 5, &[0, 2], W, 256);
        assert!(plan.trimmed());
        assert_eq!(plan.skip, [3968, 0]);
        let replica = &plan.replicas[0];
        assert_eq!(replica.offsets, [0, 4101 - 3968, 4101 - 3968 + 6]);
        let mut want: Vec<i32> = (3968..4101).collect();
        want.extend(4101..4107);
        assert_eq!(replica.row_indices, want);
        assert_eq!(replica.longest, 133);
        // An unaligned end keeps its remainder too: 0 + 300 keeps [128, 300).
        let plan = ReplayPlan::for_step(&[prompt(0, 300)], 0, &[0, 1], W, 256);
        assert_eq!(plan.skip, [128]);
        assert_eq!(plan.replicas[0].row_indices, (128..300).collect::<Vec<_>>());
    }

    #[test]
    fn the_trim_leaves_short_steps_in_flight_rows_and_decode_steps_whole() {
        let keep = |rows: &[StepRow]| {
            let splits = [0, rows.len()];
            ReplayPlan::for_step(rows, 5, &splits, W, 256) == ReplayPlan::keep_all(rows, 5, &splits)
        };
        // No row reaches min_tokens.
        assert!(keep(&[prompt(0, 255), decode(9)]));
        // No prompt row.
        assert!(keep(&[decode(1000), decode(9)]));
        // A long row in flight stays whole, and so the step.
        let in_flight = StepRow {
            in_flight_row: Some(0),
            ..prompt(0, 1000)
        };
        assert!(keep(&[in_flight]));
    }

    #[test]
    fn trimmed_replicas_count_from_their_first_merged_row() {
        let rows = [decode(9), prompt(0, 512), prompt(0, 4)];
        let plan = ReplayPlan::for_step(&rows, 1, &[0, 1, 3], W, 256);
        assert_eq!(plan.skip, [0, 384, 0]);
        let [replica0, replica1] = &plan.replicas[..] else {
            panic!("one plan per replica");
        };
        assert_eq!(replica0.row_indices, [0, 1]);
        assert_eq!(replica1.offsets, [0, 129, 134]);
        let mut want: Vec<i32> = (384..513).collect();
        want.extend(513..518);
        assert_eq!(replica1.row_indices, want);
        assert_eq!(replica1.longest, 129);
    }

    #[test]
    fn replica_rows_count_from_the_replicas_first_merged_row() {
        let rows = [prompt(0, 300), decode(9), prompt(0, 4)];
        // Replica 0 holds row 0; replica 1 rows 1 and 2; replica 2 is empty.
        let plan = ReplayPlan::keep_all(&rows, 2, &[0, 1, 3, 3]);
        assert_eq!(plan.skip, [0, 0, 0]);
        let [replica0, replica1, replica2] = &plan.replicas[..] else {
            panic!("one plan per replica");
        };
        assert_eq!(replica0.offsets, [0, 302]);
        assert_eq!(replica0.row_indices, (0..302).collect::<Vec<_>>());
        assert_eq!(replica1.offsets, [0, 3, 9]);
        assert_eq!(replica1.row_indices, (0..9).collect::<Vec<_>>());
        assert_eq!(replica2.offsets, [0]);
        assert!(replica2.row_indices.is_empty());
        let longest: Vec<_> = plan.replicas.iter().map(|r| r.longest).collect();
        assert_eq!(longest, [302, 6, 0]);
    }
}
