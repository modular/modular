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
//! The checkpoint regex, both a shipping segmenter and the reference the scanners
//! are checked against, with look-ahead emulated over a plain alternation.

use regex_automata::{Anchored, Input, util::captures::Captures};

use super::{
    PatternSplit, Pretokenizer,
    scheme::{LOOKAHEAD_ARM, TRAILING_ARM},
};

/// The alternatives of `pattern`, cut at its top-level `|`.
///
/// Depth-aware because two of these patterns put a `|` where a naive split would
/// find one: inside the contraction group `(?i:'s|'t|...)`, and inside DeepSeek's
/// ASCII punctuation class, which lists the pipe itself.
#[must_use]
pub(crate) fn split_arms(pattern: &str) -> Vec<&str> {
    let bytes = pattern.as_bytes();
    let (mut depth, mut in_class, mut escaped, mut start) = (0usize, false, false, 0usize);
    let mut arms = Vec::new();
    for (i, &b) in bytes.iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        match b {
            b'\\' => escaped = true,
            b'[' if !in_class => in_class = true,
            b']' if in_class => in_class = false,
            b'(' if !in_class => depth += 1,
            b')' if !in_class => depth = depth.saturating_sub(1),
            b'|' if !in_class && depth == 0 => {
                arms.push(&pattern[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    arms.push(&pattern[start..]);
    arms
}

/// The patterns `regex-automata` runs for a checkpoint pattern, and which of
/// them are look-ahead rewrites.
///
/// `regex-automata` has no look-around, so the closing `\s+(?!\S)|\s+` pair is
/// rewritten: `\s+\s` matches one character too many and [`Splits`] gives it
/// back, and a trailing `\s+$` arm covers the end-of-text case the rewrite
/// cannot see. A [`Digits::Grouped`](crate::scheme::Digits) scheme's digit
/// arms carry a look-ahead too, so they are rewritten the same way: the whole
/// digit run matches as one piece and [`Splits`] cuts the head group off it,
/// re-anchoring on the rest of the run for the next piece. Doing the rewrites
/// here rather than in each family is what lets a spec carry the checkpoint's
/// pattern verbatim.
///
/// # Panics
///
/// When `pattern` does not close with the look-ahead pair every checkpoint
/// pattern here does, which is the shape this rewrite is defined for, or when
/// a grouped-digit scheme's pattern does not carry exactly the two digit arms
/// [`Scheme::to_regex`](crate::scheme::Scheme::to_regex) emits for it.
#[must_use]
pub(crate) fn lookahead_patterns(
    pattern: &str,
    digits: crate::scheme::Digits,
) -> Vec<(String, bool)> {
    let arms = split_arms(pattern);
    let split = arms.len().saturating_sub(2);
    assert_eq!(
        &arms[split..],
        [LOOKAHEAD_ARM, TRAILING_ARM],
        "a checkpoint pattern must close with the look-ahead pair this rewrite stands in for"
    );
    let digit_arms = matches!(digits, crate::scheme::Digits::Grouped { .. });
    let kept: Vec<&str> = arms[..split]
        .iter()
        .copied()
        .filter(|arm| {
            if digit_arms && arm.starts_with("\\p{N}") {
                return false;
            }
            true
        })
        .collect();
    let mut out = vec![
        (format!("{}|\\s+$", kept.join("|")), false),
        ("\\s+\\s".to_string(), true),
        (TRAILING_ARM.to_string(), false),
    ];
    if digit_arms {
        let dropped = arms[..split].len() - kept.len();
        assert_eq!(
            dropped, 2,
            "a grouped-digit scheme must carry the two digit arms to rewrite"
        );
        out.push((DIGIT_RUN.to_string(), false));
    }
    out
}

/// The whole-run stand-in for a grouped scheme's digit arms, which [`Splits`]
/// cuts per the grouping rule.
pub(crate) const DIGIT_RUN: &str = "\\p{N}+";

/// The catch-all appended after a pattern whose arms leave characters unclaimed.
/// HF keeps a run of them as one piece; see [`PatternSplit::gap_pattern`].
pub(crate) const GAP_PATTERN: &str = "[^\\s]";

impl Pretokenizer {
    /// Calls `f` with each piece. An `isolate` match is its own piece and `pat` runs
    /// on each gap as its own string, so end-of-gap whitespace is kept whole.
    pub(crate) fn for_each_regex_piece<'a, F>(&'a self, text: &'a str, mut f: F)
    where
        F: FnMut(&'a str),
    {
        let pattern = self
            .pattern()
            .expect("for_each_piece is the regex path; only a Pattern segmenter has one");
        let Some(iso) = &pattern.isolate else {
            for piece in Splits::new(pattern, text) {
                f(piece);
            }
            return;
        };
        let mut caps = Captures::matches(iso.group_info().clone());
        let mut last = 0;
        while last < text.len() {
            caps.clear();
            iso.captures(Input::new(&text[last..]), &mut caps);
            let Some(m) = caps.get_match() else {
                break;
            };
            let start = last + m.range().start;
            let end = last + m.range().end;
            if start > last {
                for piece in Splits::new(pattern, &text[last..start]) {
                    f(piece);
                }
            }
            f(&text[start..end]);
            last = end;
        }
        if last < text.len() {
            for piece in Splits::new(pattern, &text[last..]) {
                f(piece);
            }
        }
    }
}

/// Emulates look-ahead by dropping the final character of a look-ahead pattern's
/// match: >3x faster than real look-ahead, ~30% faster than capture groups.
pub(super) struct Splits<'a> {
    pat: &'a PatternSplit,
    text: &'a str,
    last: usize,
    caps: Captures,
    /// The piece before was cut from inside a grouped digit run, so the match
    /// that follows continues it and takes one full group.
    mid_digit_run: bool,
}

impl<'a> Splits<'a> {
    pub(super) fn new(pat: &'a PatternSplit, text: &'a str) -> Self {
        Self {
            pat,
            text,
            last: 0,
            caps: Captures::matches(pat.pat.group_info().clone()),
            mid_digit_run: false,
        }
    }
}

impl<'a> Iterator for Splits<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        let input = Input::new(&self.text[self.last..]).anchored(Anchored::Yes);
        self.caps.clear();
        self.pat.pat.captures(input, &mut self.caps);
        let m = self.caps.get_match()?;
        let start = self.last;
        let mut end = self.last + m.range().end;
        // A grouped digit arm emits the whole run and cuts the head piece off
        // it. The head's length depends on how much of the run is left, so the
        // run's start is walked once; every piece after the head is exactly
        // `group` codepoints, because what the head leaves divides by `group`,
        // and no rescan of the rest is needed to say so.
        let mut cut_short = false;
        if let Some((index, group)) = self.pat.digit_groups
            && m.pattern().as_usize() == index
        {
            let head = if self.mid_digit_run {
                group
            } else {
                let codepoints = self.text[start..end].chars().count();
                crate::scheme::Digits::Grouped { group }.head_len(codepoints)
            };
            let mut cut = start;
            for _ in 0..head {
                match self.text[cut..end].chars().next() {
                    Some(c) => cut += c.len_utf8(),
                    None => break,
                }
            }
            if cut < end {
                end = cut;
                cut_short = true;
            }
        }
        self.mid_digit_run = cut_short;
        if self.pat.lookahead[m.pattern().as_usize()] {
            // At end-of-string `(?!\S)` consumes nothing, so keep the match whole.
            if end < self.text.len() {
                let last = self.text[start..end]
                    .chars()
                    .next_back()
                    .expect("Expected at least a look-ahead character!");
                end -= last.len_utf8();
                assert_ne!(
                    end, start,
                    "a look-ahead pattern must ALWAYS consume at least one character excluding the look-ahead character!"
                );
            }
        }
        if self.pat.gap_pattern == Some(m.pattern().as_usize()) {
            // Extend one character at a time: the run ends where an earlier arm matches.
            while end < self.text.len() {
                self.caps.clear();
                let probe = Input::new(&self.text[end..]).anchored(Anchored::Yes);
                self.pat.pat.captures(probe, &mut self.caps);
                let Some(next) = self.caps.get_match() else {
                    break;
                };
                if self.pat.gap_pattern != Some(next.pattern().as_usize()) {
                    break;
                }
                end += next.range().end;
            }
        }
        self.last = end;
        Some(&self.text[start..end])
    }
}
