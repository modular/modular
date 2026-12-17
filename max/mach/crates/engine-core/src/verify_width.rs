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
//! How many of a step's K carried drafts the target verifies, by decode batch
//! size (`--num-speculative-tokens-per-batch-size`).
//!
//! A step always drafts K proposals; the schedule narrows only how many of
//! them the target checks. The JSON form and the range rules match Python MAX
//! Serve's `num_speculative_tokens_per_batch_size`
//! (`max/pipelines/speculative/depth_schedule.py`). A width of 0 verifies no
//! drafts, which an artifact's export records among its `verify_widths` and
//! captures; the registry boot refuses it because no registry drafter skips
//! its forward. A width above K is capped to K on the artifact boot
//! ([`VerifyWidthSchedule::capped`]), as MAX Serve caps it, and refused on
//! the registry boot (`Config::validate_verify_width_schedule`).

use std::{fmt, str::FromStr};

use serde::Deserialize;

/// One inclusive decode-batch-size range and the drafts verified across it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifyWidthRange {
    pub batch_start: usize,
    pub batch_end: usize,
    pub num_tokens: usize,
}

/// A validated schedule: ranges sorted, disjoint, and starting at batch size
/// 1. Gaps and the tail past the last range carry the previous width forward.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyWidthSchedule {
    ranges: Vec<VerifyWidthRange>,
}

impl VerifyWidthSchedule {
    /// Validates `ranges` and sorts them by `batch_start`.
    ///
    /// # Errors
    /// An empty schedule, a non-positive or descending range, overlapping
    /// ranges, or a first range not starting at batch size 1.
    pub fn new(mut ranges: Vec<VerifyWidthRange>) -> Result<Self, String> {
        if ranges.is_empty() {
            return Err(
                "the verify-width schedule must name at least one batch-size range, \
                 e.g. [{\"batch_start\": 1, \"batch_end\": 16, \"num_tokens\": 4}]"
                    .to_owned(),
            );
        }
        for r in &ranges {
            if r.batch_start == 0 || r.batch_start > r.batch_end {
                return Err(format!(
                    "batch-size range {}-{} must be positive with start <= end",
                    r.batch_start, r.batch_end,
                ));
            }
        }
        ranges.sort_by_key(|r| r.batch_start);
        for pair in ranges.windows(2) {
            if pair[1].batch_start <= pair[0].batch_end {
                return Err(format!(
                    "batch-size ranges must not overlap; {}-{} starts at or before {}",
                    pair[1].batch_start, pair[1].batch_end, pair[0].batch_end,
                ));
            }
        }
        if ranges[0].batch_start != 1 {
            return Err(format!(
                "the first range must start at batch size 1 so every batch size has a \
                 width; it starts at {}",
                ranges[0].batch_start,
            ));
        }
        Ok(Self { ranges })
    }

    /// The width at a per-replica decode batch size; 0 takes the width of 1.
    #[must_use]
    pub fn width_for(&self, batch_size: usize) -> usize {
        let batch_size = batch_size.max(1);
        self.ranges
            .iter()
            .take_while(|r| r.batch_start <= batch_size)
            .last()
            .expect("the first range starts at batch size 1")
            .num_tokens
    }

    /// The widest width any batch size resolves to.
    #[must_use]
    pub fn max_width(&self) -> usize {
        self.ranges.iter().map(|r| r.num_tokens).max().unwrap_or(0)
    }

    /// Every width any batch size resolves to, the set the capture plan
    /// records from the schedule beside the ladder's rungs. The return
    /// type carries the `must_use` (an iterator is one), so the method
    /// needs no attribute of its own.
    pub fn widths(&self) -> impl Iterator<Item = usize> + '_ {
        self.ranges.iter().map(|r| r.num_tokens)
    }

    /// The narrowest width any batch size resolves to.
    #[must_use]
    pub fn min_width(&self) -> usize {
        self.ranges.iter().map(|r| r.num_tokens).min().unwrap_or(0)
    }

    /// This schedule with every width capped at `max`, the drafts a step
    /// carries, as MAX Serve's `build_depth_lookup` caps them.
    #[must_use]
    pub fn capped(&self, max: usize) -> Self {
        let mut ranges = self.ranges.clone();
        for range in &mut ranges {
            range.num_tokens = range.num_tokens.min(max);
        }
        Self { ranges }
    }
}

impl FromStr for VerifyWidthSchedule {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let ranges: Vec<VerifyWidthRange> = serde_json::from_str(raw).map_err(|e| {
            format!(
                "expected a JSON list of {{\"batch_start\", \"batch_end\", \"num_tokens\"}} \
                 ranges: {e}"
            )
        })?;
        Self::new(ranges)
    }
}

impl fmt::Display for VerifyWidthSchedule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut sep = "";
        for r in &self.ranges {
            write!(f, "{sep}{}-{}:{}", r.batch_start, r.batch_end, r.num_tokens)?;
            sep = ",";
        }
        Ok(())
    }
}

/// The widths `--num-speculative-tokens` names: one value, or a comma-
/// separated list of values and inclusive `a-b` ranges.
///
/// Ascending and distinct. More than one width turns adaptive width on and
/// makes the largest value K.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyWidthList {
    widths: Vec<usize>,
}

/// A range may not expand past this many widths: a wider span is a
/// typo, caught here before the boot's K check refuses the list.
const MAX_RANGE_SPAN: usize = 64;

impl VerifyWidthList {
    /// The drafts a step carries: the largest width.
    #[must_use]
    pub fn k(&self) -> usize {
        self.widths[self.widths.len() - 1]
    }

    /// The candidate widths when the flag names more than one.
    #[must_use]
    pub fn adaptive(&self) -> Option<&[usize]> {
        (self.widths.len() > 1).then_some(self.widths.as_slice())
    }

    /// [`Self::adaptive`] gated on spec being on: a width list without
    /// `--spec` names K alone, so it must not turn adaptive width on.
    #[must_use]
    pub fn adaptive_for(&self, spec_enabled: bool) -> Option<&[usize]> {
        spec_enabled.then(|| self.adaptive()).flatten()
    }
}

impl FromStr for VerifyWidthList {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let mut widths = Vec::new();
        for field in raw.split(',') {
            let field = field.trim();
            let (start, end) = match field.split_once('-') {
                Some((start, end)) => (start, end),
                None => (field, field),
            };
            let start = parse_width(field, start)?;
            let end = parse_width(field, end)?;
            if start == 0 || end == 0 {
                return Err(format!(
                    "'{field}' verifies 0 drafts; a step verifies at least one"
                ));
            }
            if start > end {
                return Err(format!(
                    "verify-width range '{field}' starts above its end; write it low to \
                     high, such as \"2-5\""
                ));
            }
            if end - start >= MAX_RANGE_SPAN {
                return Err(format!(
                    "verify-width range '{field}' names {} widths; the export's K bounds \
                     the list, so write the widths you mean",
                    end - start + 1
                ));
            }
            widths.extend(start..=end);
        }
        widths.sort_unstable();
        widths.dedup();
        Ok(Self { widths })
    }
}

fn parse_width(field: &str, text: &str) -> Result<usize, String> {
    text.trim().parse::<usize>().map_err(|_| {
        format!(
            "could not read '{text}' in '{field}' as a verify width; use a value of at \
             least 1, a list such as \"2,3,4,5\", or a range such as \"1-5\""
        )
    })
}

impl fmt::Display for VerifyWidthList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let items: Vec<String> = self.widths.iter().map(usize::to_string).collect();
        write!(f, "{}", items.join(","))
    }
}

/// Whether a schedule or a width list ever verifies fewer drafts than `k`;
/// the boot and the scheduler gate on the same answer.
#[must_use]
pub fn narrows_below_k(
    schedule: Option<&VerifyWidthSchedule>,
    widths: Option<&[usize]>,
    k: usize,
) -> bool {
    schedule.is_some_and(|schedule| schedule.min_width() < k)
        || widths.is_some_and(|widths| widths.first().is_some_and(|first| *first < k))
}

/// Why an adaptive width ladder or its floor is invalid: the shared
/// shape both the registry's flags and the sidecar's keys must hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LadderError {
    /// A floor without a ladder to narrow.
    FloorWithoutWidths,
    /// A floor of 0, which leaves the flag unset already means.
    FloorZero,
    /// A ladder that is not strictly ascending from at least 1 to K.
    NotAscendingToK,
}

/// The adaptive width rules the registry's `--num-speculative-tokens`
/// list and the sidecar's `adaptive_verify_widths` ladder share: a
/// floor only rides a ladder and floors nothing at 0, and a ladder
/// ascends strictly from at least 1 to `k`. Each caller maps
/// [`LadderError`] to its own message.
pub fn validate_ladder(
    widths: Option<&[usize]>,
    floor: Option<usize>,
    k: usize,
) -> Result<(), LadderError> {
    let Some(widths) = widths else {
        return floor.map_or(Ok(()), |_| Err(LadderError::FloorWithoutWidths));
    };
    if floor == Some(0) {
        return Err(LadderError::FloorZero);
    }
    if widths.last().is_none_or(|&last| last != k)
        || widths[0] == 0
        || widths.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(LadderError::NotAscendingToK);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn range(batch_start: usize, batch_end: usize, num_tokens: usize) -> VerifyWidthRange {
        VerifyWidthRange {
            batch_start,
            batch_end,
            num_tokens,
        }
    }

    /// A width list without spec names K alone: the rule has one home, so
    /// every binary resolves it the same way.
    #[test]
    fn a_width_list_without_spec_keeps_adaptive_width_off() {
        let list: VerifyWidthList = "2-4".parse().expect("valid");
        assert_eq!(list.adaptive_for(true), Some(&[2, 3, 4][..]));
        assert_eq!(list.adaptive_for(false), None);
        let single: VerifyWidthList = "4".parse().expect("valid");
        assert_eq!(single.adaptive_for(true), None);
    }

    #[test]
    fn capping_lowers_only_the_widths_above_the_cap() {
        let schedule = VerifyWidthSchedule::new(vec![range(1, 8, 9), range(9, 64, 3)])
            .expect("valid")
            .capped(7);
        assert_eq!(schedule.width_for(1), 7);
        assert_eq!(schedule.width_for(32), 3);
        assert_eq!(schedule.max_width(), 7);
    }

    #[test]
    fn parses_the_python_json_form() {
        let schedule: VerifyWidthSchedule = r#"[
            {"batch_start": 17, "batch_end": 64, "num_tokens": 2},
            {"batch_start": 1, "batch_end": 16, "num_tokens": 5}
        ]"#
        .parse()
        .unwrap();
        assert_eq!(schedule.to_string(), "1-16:5,17-64:2");
        assert_eq!((schedule.min_width(), schedule.max_width()), (2, 5));
    }

    /// A width of 0, which MAX's schedule names to skip the drafter and an
    /// export records among its `verify_widths`, parses.
    #[test]
    fn accepts_a_width_of_zero() {
        let schedule: VerifyWidthSchedule =
            r#"[{"batch_start": 1, "batch_end": 8, "num_tokens": 3}, {"batch_start": 9, "batch_end": 64, "num_tokens": 0}]"#
                .parse()
                .expect("a width of 0 is a schedule");
        assert_eq!((schedule.width_for(8), schedule.width_for(9)), (3, 0));
        assert_eq!((schedule.min_width(), schedule.max_width()), (0, 3));
    }

    #[test]
    fn gaps_and_the_tail_carry_the_previous_width() {
        let schedule = VerifyWidthSchedule::new(vec![range(1, 4, 6), range(9, 16, 3)]).unwrap();
        let widths: Vec<_> = [0, 1, 4, 5, 8, 9, 16, 17, 512]
            .into_iter()
            .map(|b| schedule.width_for(b))
            .collect();
        assert_eq!(widths, [6, 6, 6, 6, 6, 3, 3, 3, 3]);
    }

    #[test]
    fn refuses_malformed_schedules() {
        for (ranges, needle) in [
            (vec![], "at least one"),
            (vec![range(0, 4, 2)], "positive"),
            (vec![range(5, 4, 2)], "start <= end"),
            (vec![range(1, 8, 2), range(8, 9, 1)], "overlap"),
            (vec![range(2, 8, 2)], "start at batch size 1"),
        ] {
            let err = VerifyWidthSchedule::new(ranges).unwrap_err();
            assert!(err.contains(needle), "{err}");
        }
        let err = "[{\"batch_start\": 1}]"
            .parse::<VerifyWidthSchedule>()
            .unwrap_err();
        assert!(err.contains("JSON list"), "{err}");
        let err = r#"[{"batch_start": 1, "batch_end": 2, "num_tokens": 1, "depth": 3}]"#
            .parse::<VerifyWidthSchedule>()
            .unwrap_err();
        assert!(err.contains("unknown field"), "{err}");
    }

    #[test]
    fn parses_one_value_a_list_or_ranges() {
        for (raw, widths) in [
            ("5", &[5][..]),
            ("2,3,4,5", &[2, 3, 4, 5]),
            ("1-5", &[1, 2, 3, 4, 5]),
            ("2-5", &[2, 3, 4, 5]),
            ("2 - 5", &[2, 3, 4, 5]),
            ("\u{85}2\u{a0}-\u{202f}3,5\u{3000}", &[2, 3, 5]),
            ("1-3,5", &[1, 2, 3, 5]),
            ("3-3", &[3]),
            ("5,2,5", &[2, 5]),
        ] {
            let parsed: Result<VerifyWidthList, String> = raw.parse();
            assert!(parsed.is_ok(), "'{raw}': {parsed:?}");
            let list = parsed.unwrap();
            assert_eq!(
                list.adaptive(),
                (widths.len() > 1).then_some(widths),
                "'{raw}'"
            );
            assert_eq!(list.k(), widths[widths.len() - 1], "'{raw}'");
            let joined: Vec<String> = widths.iter().map(usize::to_string).collect();
            assert_eq!(list.to_string(), joined.join(","), "'{raw}'");
        }
    }

    #[test]
    fn refuses_a_zero_width() {
        for raw in ["0", "0,2"] {
            let err = raw.parse::<VerifyWidthList>().unwrap_err();
            assert!(err.contains("verifies 0 drafts"), "{raw}: {err}");
        }
    }

    #[test]
    fn refuses_a_range_that_starts_above_its_end() {
        let err = "5-2".parse::<VerifyWidthList>().unwrap_err();
        assert!(err.contains("starts above its end"), "{err}");
    }

    #[test]
    fn refuses_a_range_past_the_span_bound() {
        let err = "1-100".parse::<VerifyWidthList>().unwrap_err();
        assert!(err.contains("names 100 widths"), "{err}");
    }

    #[test]
    fn refuses_a_non_integer_width() {
        for raw in ["x", "1,,3", "1-3-5", "", "-1", "\u{1c}5", "2-\u{1f}3"] {
            let err = raw.parse::<VerifyWidthList>().unwrap_err();
            assert!(err.contains("could not read"), "{raw}: {err}");
        }
    }
}
