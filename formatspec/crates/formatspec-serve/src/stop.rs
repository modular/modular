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
//! OpenAI `stop` sequences, applied to the decoded `content` channel only.
//!
//! The engine has no stop-string field, so a match ends the generation here:
//! content is cut right before the earliest match and the caller drops the
//! engine stream. Content that could still begin a match is held back, except
//! that a completed match releases what precedes it even if that text began
//! another, still-open match. Matching is per byte (KMP), and UTF-8 patterns
//! only match on character boundaries.

/// One request's stop sequences, and the content held back while it might
/// begin one.
#[derive(Debug, Default)]
pub struct StopMatcher {
    stops: Vec<Stop>,
    /// The longest suffix of the content so far that is a prefix of some
    /// stop sequence.
    held: String,
}

impl StopMatcher {
    /// A matcher for `stops`. Empty sequences are ignored, so a request with
    /// none left matches nothing and holds nothing back.
    pub fn new(stops: &[String]) -> Self {
        StopMatcher {
            stops: stops
                .iter()
                .filter(|stop| !stop.is_empty())
                .map(|stop| Stop::new(stop.as_bytes()))
                .collect(),
            held: String::new(),
        }
    }

    /// Whether any stop sequence is armed.
    pub fn is_active(&self) -> bool {
        !self.stops.is_empty()
    }

    /// Leaves in `content` what may be sent now. `true` means a stop sequence
    /// matched: `content` then ends right before the earliest match.
    pub fn filter(&mut self, content: &mut String) -> bool {
        if self.stops.is_empty() {
            return false;
        }
        let base = self.held.len();
        let mut pending = std::mem::take(&mut self.held);
        pending.push_str(content);
        let fresh = pending.as_bytes().get(base..).unwrap_or_default();

        let earliest = self
            .stops
            .iter_mut()
            .filter_map(|stop| {
                let end = base.saturating_add(stop.feed(fresh)?);
                Some(end.saturating_sub(stop.pattern.len()))
            })
            .min();
        if let Some(start) = earliest {
            content.clear();
            content.push_str(pending.get(..start).unwrap_or_default());
            return true;
        }

        let hold = self
            .stops
            .iter()
            .map(|stop| stop.matched)
            .max()
            .unwrap_or_default();
        let release = pending.len().saturating_sub(hold);
        let Some((sent, held)) = pending.split_at_checked(release) else {
            // Unreachable for UTF-8 on both sides; holding everything is the
            // answer that cannot leak part of a match.
            content.clear();
            self.held = pending;
            return false;
        };
        self.held = held.to_owned();
        content.clear();
        content.push_str(sent);
        false
    }

    /// [`filter`](Self::filter) for the response's last content, which also
    /// releases whatever is still held: nothing can complete a match after it.
    pub fn finish(&mut self, content: &mut String) -> bool {
        if self.filter(content) {
            return true;
        }
        content.push_str(&std::mem::take(&mut self.held));
        false
    }
}

/// One stop sequence, with how much of it the content so far ends with.
#[derive(Debug)]
struct Stop {
    pattern: Vec<u8>,
    /// `fail[i]` is the length of the longest proper prefix of
    /// `pattern[..=i]` that is also a suffix of it.
    fail: Vec<usize>,
    matched: usize,
}

impl Stop {
    fn new(pattern: &[u8]) -> Self {
        let mut fail = vec![0; pattern.len()];
        let mut matched = 0;
        for (at, &byte) in pattern.iter().enumerate().skip(1) {
            matched = Self::advance(pattern, &fail, matched, byte);
            if let Some(slot) = fail.get_mut(at) {
                *slot = matched;
            }
        }
        Stop {
            pattern: pattern.to_vec(),
            fail,
            matched: 0,
        }
    }

    /// Feeds `bytes`, and reports the offset just past the first match they
    /// complete.
    fn feed(&mut self, bytes: &[u8]) -> Option<usize> {
        for (at, &byte) in bytes.iter().enumerate() {
            self.matched = Self::advance(&self.pattern, &self.fail, self.matched, byte);
            if self.matched == self.pattern.len() {
                return Some(at.saturating_add(1));
            }
        }
        None
    }

    fn advance(pattern: &[u8], fail: &[usize], mut matched: usize, byte: u8) -> usize {
        while matched > 0 && pattern.get(matched) != Some(&byte) {
            matched = fail
                .get(matched.saturating_sub(1))
                .copied()
                .unwrap_or_default();
        }
        if pattern.get(matched) == Some(&byte) {
            matched.saturating_add(1)
        } else {
            matched
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matcher(stops: &[&str]) -> StopMatcher {
        StopMatcher::new(
            &stops
                .iter()
                .map(|&stop| stop.to_owned())
                .collect::<Vec<_>>(),
        )
    }

    /// Feeds `chunks` in order, then finishes, and reports what was sent per
    /// chunk and whether a stop matched.
    fn drive(stops: &[&str], chunks: &[&str]) -> (Vec<String>, bool) {
        let mut matcher = matcher(stops);
        let mut sent = Vec::new();
        for (at, chunk) in chunks.iter().enumerate() {
            let mut content = (*chunk).to_owned();
            let last = at + 1 == chunks.len();
            let stopped = if last {
                matcher.finish(&mut content)
            } else {
                matcher.filter(&mut content)
            };
            sent.push(content);
            if stopped {
                return (sent, true);
            }
        }
        (sent, false)
    }

    #[test]
    fn a_stop_split_across_chunks_is_held_back_then_cut() {
        let (sent, stopped) = drive(&["lo wor"], &["Hel", "lo", " wo", "rld", "!"]);
        assert!(stopped);
        assert_eq!(
            sent,
            ["He", "l", "", ""],
            "nothing that began the match was sent"
        );
    }

    #[test]
    fn content_that_cannot_begin_a_match_is_released_at_once() {
        let (sent, stopped) = drive(&["END"], &["the e", "nd is near", " now"]);
        assert!(!stopped);
        assert_eq!(sent, ["the e", "nd is near", " now"]);
    }

    #[test]
    fn a_held_prefix_is_flushed_when_the_stream_ends_without_a_match() {
        let (sent, stopped) = drive(&["STOP"], &["al", "l ST", "O"]);
        assert!(!stopped);
        assert_eq!(sent, ["al", "l ", "STO"], "held back, then flushed whole");
    }

    #[test]
    fn the_earliest_match_wins_across_stop_sequences() {
        let (sent, stopped) = drive(&["world", "lo"], &["hello world"]);
        assert!(stopped);
        assert_eq!(sent, ["hel"]);

        let (sent, stopped) = drive(&["bc", "abcd"], &["xabcd"]);
        assert!(stopped);
        assert_eq!(sent, ["x"], "the longer one starts first");
    }

    #[test]
    fn a_match_at_the_very_start_sends_nothing() {
        let (sent, stopped) = drive(&["\n\n"], &["\n", "\nmore"]);
        assert!(stopped);
        assert_eq!(sent, ["", ""]);
    }

    #[test]
    fn multi_byte_characters_are_never_split() {
        let (sent, stopped) = drive(&["日本語"], &["x日", "本", "語y"]);
        assert!(stopped);
        assert_eq!(sent, ["x", "", ""]);

        let (sent, stopped) = drive(&["日本語"], &["x日", "本", "人"]);
        assert!(!stopped);
        assert_eq!(sent, ["x", "", "日本人"]);

        // A shared leading byte is not a shared prefix.
        let (sent, stopped) = drive(&["é"], &["aê", "b"]);
        assert!(!stopped);
        assert_eq!(sent, ["aê", "b"]);
    }

    #[test]
    fn a_failed_partial_match_falls_back_to_the_longest_one_still_open() {
        let (sent, stopped) = drive(&["aab"], &["a", "a", "a", "b"]);
        assert!(stopped);
        assert_eq!(sent, ["", "", "a", ""]);
    }

    #[test]
    fn a_match_can_begin_in_text_held_for_another_sequence() {
        let (sent, stopped) = drive(&["xyz", "yq"], &["xy", "q"]);
        assert!(stopped);
        assert_eq!(sent, ["", "x"]);
    }

    #[test]
    fn empty_sequences_are_ignored() {
        let mut none = matcher(&["", ""]);
        assert!(!none.is_active());
        let mut content = "anything".to_owned();
        assert!(!none.filter(&mut content));
        assert_eq!(content, "anything");

        let (sent, stopped) = drive(&["", "y"], &["xyz"]);
        assert!(stopped);
        assert_eq!(sent, ["x"]);
    }
}
