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
//! Mixed-step split record of a paged KV leaf.
//!
//! In a step that batches decode rows with prefill rows, an attention op that
//! picks one route per batch (ragged MHA, the MSA indexer and attention)
//! takes it from the batch's longest row, so the decode rows run the prefill
//! kernels. The record cuts the replica batch into a head and a tail view;
//! the ops run the decode view on the decode kernels and the other on the
//! prefill kernels. Its layout is `kv_cache.mixed_step_split` in
//! `max/kernels/src/kv_cache`, and
//! `max/python/max/pipelines/kv_cache/paged_kv_cache/_mixed_step_split.py` is
//! the same rule for MAX. Every paged leaf of a new export declares the
//! record last.

/// `uint32` slots per record.
pub const MIXED_STEP_SPLIT_SIZE: usize = 7;
/// Widest query the ops' speculative-decode routes take; the ops re-check
/// it, so a mismatch only turns the split off.
const MIXED_STEP_SPLIT_DECODE_CAP: usize = 8;

/// One replica's record.
pub type MixedStepSplitRecord = [u32; MIXED_STEP_SPLIT_SIZE];

/// On unless `MODULAR_MIXED_STEP_SPLIT=0`, which stages zeros on the same MEF
/// for A/B runs.
#[must_use]
pub fn enabled_by_env() -> bool {
    enabled_by(std::env::var("MODULAR_MIXED_STEP_SPLIT").ok().as_deref())
}

/// [`enabled_by_env`] for the switch's value, `None` when unset.
#[must_use]
pub fn enabled_by(switch: Option<&str>) -> bool {
    switch.is_none_or(|v| v.trim() != "0")
}

/// [`enabled_by_env`], read once per process: the KV manager asks every step.
#[must_use]
pub fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(enabled_by_env)
}

/// The widest row the split puts in the decode view: a verify row's
/// `1 + k`. A wider bound would also take short prefill rows, which the
/// persistent indexer scratch (`max_batch * (1 + k)` rows) does not cover.
#[must_use]
pub fn mixed_step_decode_width(k: usize) -> usize {
    (1 + k).min(MIXED_STEP_SPLIT_DECODE_CAP)
}

/// Builds one replica's record, in the replica's row order.
///
/// `widths[i]` is row `i`'s query tokens this step (drafts included), the
/// widths behind `row_offsets`; `reaches[i]` is the cache extent the
/// replica's summed context length adds for the row. Each view's cache
/// bound is its own rows' largest reach; a value below any row's
/// `cache + width` is an under-bound the op cannot detect.
///
/// The decode view is the longer run of rows at most `decode_width` wide at
/// either end. A decode row past the first prefill row stays in the prefill
/// view: correct, only slower. Zeros when no split applies.
///
/// # Panics
/// If `widths` and `reaches` name different rows, or a value overflows the
/// record's `uint32`.
#[must_use]
pub fn mixed_step_split_record(
    widths: &[usize],
    reaches: &[usize],
    decode_width: usize,
) -> MixedStepSplitRecord {
    assert_eq!(
        widths.len(),
        reaches.len(),
        "widths and reaches must name the same rows"
    );
    let mut record = [0; MIXED_STEP_SPLIT_SIZE];
    if widths.iter().all(|&w| w <= MIXED_STEP_SPLIT_DECODE_CAP) {
        return record;
    }
    let leading = widths.iter().take_while(|&&w| w <= decode_width).count();
    let trailing = widths
        .iter()
        .rev()
        .take_while(|&&w| w <= decode_width)
        .count();
    if leading == 0 && trailing == 0 {
        return record;
    }
    let decode_leads = leading >= trailing;
    let head_rows = if decode_leads {
        leading
    } else {
        widths.len() - trailing
    };
    let (head, tail) = widths.split_at(head_rows);
    let (head_reaches, tail_reaches) = reaches.split_at(head_rows);
    let prefill = if decode_leads {
        tail_reaches
    } else {
        head_reaches
    };
    let fit = |v: usize| u32::try_from(v).expect("split record value fits u32");
    record = [
        fit(head_rows),
        fit(head.iter().sum()),
        fit(head.iter().copied().max().unwrap_or(0)),
        fit(head_reaches.iter().copied().max().unwrap_or(0)),
        fit(tail.iter().copied().max().unwrap_or(0)),
        fit(tail_reaches.iter().copied().max().unwrap_or(0)),
        fit(prefill.iter().sum()),
    ];
    record
}

/// Zeros when every row fits the decode cap, else the record; the cap check
/// runs first so a decode step computes no reaches.
fn split_record_or_zeros(
    widths: &[usize],
    reach: impl Fn(usize) -> usize,
    decode_width: usize,
) -> MixedStepSplitRecord {
    if widths.iter().all(|&w| w <= MIXED_STEP_SPLIT_DECODE_CAP) {
        return [0; MIXED_STEP_SPLIT_SIZE];
    }
    let reaches: Vec<_> = (0..widths.len()).map(&reach).collect();
    mixed_step_split_record(widths, &reaches, decode_width)
}

/// One replica's record from its rows' query widths and cache lengths
/// before the step, as a KV manager sees them; each view's cache bound is
/// its own rows' largest reach.
#[must_use]
pub fn rows_split_record(
    rows: impl Iterator<Item = (usize, usize)> + Clone,
    decode_width: usize,
) -> MixedStepSplitRecord {
    // The cap check runs on the iterator, so a decode-only step allocates
    // nothing.
    if rows
        .clone()
        .all(|(width, _)| width <= MIXED_STEP_SPLIT_DECODE_CAP)
    {
        return [0; MIXED_STEP_SPLIT_SIZE];
    }
    let (widths, cache): (Vec<_>, Vec<_>) = rows.unzip();
    split_record_or_zeros(&widths, |row| cache[row] + widths[row], decode_width)
}

/// Slots of the two views' cache bounds.
const SPLIT_HEAD_CACHE_SLOT: usize = 3;
const SPLIT_TAIL_CACHE_SLOT: usize = 5;

/// `record` with each view's cache bound widened by `margin`: a bound is a
/// row's `cache + width`, and a fed step's host cache lengths trail the device
/// by the acceptance of the step in flight. A zero record still stays zero.
#[must_use]
pub fn widened_split_record(record: MixedStepSplitRecord, margin: u32) -> MixedStepSplitRecord {
    let mut widened = record;
    if record[0] == 0 || margin == 0 {
        return widened;
    }
    for slot in [SPLIT_HEAD_CACHE_SLOT, SPLIT_TAIL_CACHE_SLOT] {
        widened[slot] = widened[slot]
            .checked_add(margin)
            .expect("split record value plus margin fits u32");
    }
    widened
}

/// The decode view's row range in a batch of `batch` rows, or `None` when
/// the record does not split or the head view covers the whole batch.
/// Mirrors `MixedSplit.decode_view` in
/// `max/kernels/src/kv_cache/mixed_step_split.mojo`.
#[must_use]
pub fn decode_view_rows(
    record: &MixedStepSplitRecord,
    batch: usize,
) -> Option<std::ops::Range<usize>> {
    let head_rows = record[0] as usize;
    if head_rows == 0 || head_rows >= batch {
        return None;
    }
    let head_is_decode = record[2] as usize <= MIXED_STEP_SPLIT_DECODE_CAP;
    Some(if head_is_decode {
        0..head_rows
    } else {
        head_rows..batch
    })
}

/// The decode view's `(row count, max query width, max reach)` over the
/// view's rows, `None` when the record does not split: the same quantities
/// the whole-batch rule `step_inputs` uses (query width and cache + query),
/// with each row's pair read through `dims` so a caller with its own row
/// types can follow the one rule.
#[must_use]
pub fn decode_view_triple(
    record: &MixedStepSplitRecord,
    batch: usize,
    dims: impl Fn(usize) -> (usize, usize),
) -> Option<(usize, usize, usize)> {
    let range = decode_view_rows(record, batch)?;
    let (rows, mut width, mut reach) = (range.len(), 0, 0);
    for row in range {
        let (query, cache) = dims(row);
        width = width.max(query);
        reach = reach.max(cache + query);
    }
    Some((rows, width, reach))
}

/// The `(max query_len, max (cache_len + query_len))` of `rows`, the rule
/// `step_inputs` computes for the whole batch.
#[must_use]
pub fn max_lengths(mut rows: impl Iterator<Item = (u32, u32)>) -> (u32, u32) {
    let mut q_max = 0u32;
    let mut valid_max = 0u32;
    for (query_len, cache_len) in &mut rows {
        q_max = q_max.max(query_len);
        valid_max = valid_max.max(cache_len + query_len);
    }
    (q_max, valid_max)
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 4;

    #[test]
    fn decode_rows_first_make_the_head_view() {
        // Same case as the Python fill's test.
        assert_eq!(
            mixed_step_split_record(&[4, 4, 604], &[100, 200, 1_700], W),
            [2, 8, 4, 200, 604, 1_700, 1_700]
        );
    }

    #[test]
    fn decode_rows_last_make_the_tail_view() {
        // Same case as the Python fill's test; Mach batches prefill rows
        // before decode rows.
        assert_eq!(
            mixed_step_split_record(&[604, 9, 4, 4], &[1_700, 50, 100, 200], W),
            [2, 613, 604, 1_700, 4, 200, 1_750]
        );
    }

    #[test]
    fn the_longer_end_run_takes_the_decode_view() {
        let record = mixed_step_split_record(&[4, 604, 4, 4], &[10, 20, 30, 40], W);
        assert_eq!(record[0], 2);
        assert_eq!(record[4], 4);
        assert_eq!(record[6], 30);
    }

    #[test]
    fn a_decode_row_after_a_prompt_row_stays_in_the_prefill_view() {
        let record = mixed_step_split_record(&[4, 604, 4, 700], &[10, 20, 30, 40], W);
        assert_eq!(record[..2], [1, 4]);
        assert_eq!(record[6], 90);
    }

    #[test]
    fn a_one_token_chunk_rides_the_decode_view() {
        assert_eq!(mixed_step_split_record(&[4, 4, 300], &[1, 2, 3], W)[0], 2);
    }

    #[test]
    fn short_prompt_rows_wider_than_verify_stay_in_the_prefill_view() {
        assert_eq!(mixed_step_split_record(&[4, 6, 300], &[1, 2, 3], W)[0], 1);
    }

    #[test]
    fn no_split_gives_zeros() {
        for widths in [&[4, 4, 4][..], &[600, 700], &[4, 8], &[600, 4, 700], &[]] {
            let reaches = vec![1; widths.len()];
            assert_eq!(
                mixed_step_split_record(widths, &reaches, W),
                [0; MIXED_STEP_SPLIT_SIZE],
                "{widths:?}"
            );
        }
    }

    #[test]
    fn single_token_rows_split_without_drafts() {
        let record = mixed_step_split_record(&[1, 1, 500], &[5, 6, 7], mixed_step_decode_width(0));
        assert_eq!(record[..3], [2, 2, 1]);
    }

    #[test]
    fn decode_width_stops_at_the_spec_route() {
        assert_eq!(mixed_step_decode_width(3), 4);
        assert_eq!(mixed_step_decode_width(7), 8);
        assert_eq!(mixed_step_decode_width(15), 8);
    }

    #[test]
    fn seven_drafts_put_eight_token_rows_in_the_decode_view() {
        let width = mixed_step_decode_width(7);
        // Same case as the Python fill's test; Mach order: the chunk with
        // its MAGIC drafts leads, the verify rows trail.
        assert_eq!(
            mixed_step_split_record(&[607, 8, 8], &[700, 40, 50], width),
            [1, 607, 607, 700, 8, 50, 700]
        );
        // A two-token chunk is one token too wide for the decode view.
        assert_eq!(
            mixed_step_split_record(&[8, 8, 9], &[1, 2, 3], width)[..2],
            [2, 16]
        );
        assert_eq!(
            mixed_step_split_record(&[8, 8, 8], &[1, 2, 3], width),
            [0; MIXED_STEP_SPLIT_SIZE]
        );
    }

    #[test]
    fn decode_view_rows_pick_the_head_or_the_tail() {
        // Head decode: the record of `decode_rows_first_make_the_head_view`.
        let head = &mixed_step_split_record(&[4, 4, 604], &[100, 200, 1_700], W);
        assert_eq!(decode_view_rows(head, 3), Some(0..2));
        // Tail decode: the record of `decode_rows_last_make_the_tail_view`.
        let tail = &mixed_step_split_record(&[604, 9, 4, 4], &[1_700, 50, 100, 200], W);
        assert_eq!(decode_view_rows(tail, 4), Some(2..4));
    }

    #[test]
    fn decode_view_rows_reject_zeros_and_a_full_batch() {
        let zeros = &[0; MIXED_STEP_SPLIT_SIZE];
        assert_eq!(decode_view_rows(zeros, 3), None);
        // A record that names the whole batch describes no split.
        let full = &[3, 6, 1, 9, 1, 9, 9];
        assert_eq!(decode_view_rows(full, 3), None);
    }

    #[test]
    fn decode_view_triple_takes_the_views_max_lengths() {
        // Head decode: rows 0..2 hold the (4, 100) and (4, 200) rows.
        let head = &mixed_step_split_record(&[4, 4, 604], &[100, 200, 1_700], W);
        let rows: [(u32, u32); 3] = [(4, 100), (4, 200), (604, 1_096)];
        assert_eq!(
            decode_view_triple(head, rows.len(), |row| {
                (rows[row].0 as usize, rows[row].1 as usize)
            }),
            Some((2, 4, 204))
        );
        // Tail decode: rows 2..4 hold the (4, 100) and (4, 200) rows.
        let tail = &mixed_step_split_record(&[604, 9, 4, 4], &[1_700, 50, 100, 200], W);
        let rows: [(u32, u32); 4] = [(604, 1_096), (9, 41), (4, 100), (4, 200)];
        assert_eq!(
            decode_view_triple(tail, rows.len(), |row| {
                (rows[row].0 as usize, rows[row].1 as usize)
            }),
            Some((2, 4, 204))
        );
        // A zeros record names no view.
        assert_eq!(
            decode_view_triple(&[0; MIXED_STEP_SPLIT_SIZE], rows.len(), |row| {
                (rows[row].0 as usize, rows[row].1 as usize)
            }),
            None
        );
    }

    #[test]
    fn only_a_zero_switch_turns_the_split_off() {
        assert!(enabled_by(None));
        assert!(enabled_by(Some("1")));
        assert!(!enabled_by(Some("0")));
        assert!(!enabled_by(Some(" 0 ")));
    }

    #[test]
    fn rows_give_the_record_of_their_widths_and_reaches() {
        // Mach order: the prefill chunk leads, the verify rows trail.
        let rows = [(300, 0), (4, 100), (4, 200)];
        assert_eq!(
            rows_split_record(rows.iter().copied(), 4),
            [1, 300, 300, 300, 4, 204, 300]
        );
        let decode_only = [(4, 100), (4, 200)];
        assert_eq!(
            rows_split_record(decode_only.iter().copied(), 4),
            [0; MIXED_STEP_SPLIT_SIZE]
        );
    }

    #[test]
    fn a_widened_record_grows_only_the_view_bounds() {
        let record = mixed_step_split_record(&[4, 4, 604], &[100, 200, 1_700], W);
        let widened = widened_split_record(record, 6);
        assert_eq!(widened[3], record[3] + 6);
        assert_eq!(widened[5], record[5] + 6);
        assert_eq!(widened[..3], record[..3]);
        assert_eq!(widened[6], record[6]);
        assert_eq!(
            widened_split_record([0; MIXED_STEP_SPLIT_SIZE], 6),
            [0; MIXED_STEP_SPLIT_SIZE]
        );
    }

    #[test]
    #[should_panic(expected = "same rows")]
    fn mismatched_rows_panic() {
        let _ = mixed_step_split_record(&[4, 500], &[1], W);
    }
}
