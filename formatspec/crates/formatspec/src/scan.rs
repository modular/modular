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

//! Chunk-boundary-safe string scanners shared across the parser and the arg
//! streamer: common-prefix length (reasoning-header stripping, never-retract
//! streaming) and marker partial-suffix holdback.

/// Byte length of the longest common prefix of `a` and `b`, always at a UTF-8
/// char boundary (it advances by whole chars).
pub(crate) fn common_prefix_len(a: &str, b: &str) -> usize {
    a.chars()
        .zip(b.chars())
        .take_while(|(x, y)| x == y)
        .map(|(x, _)| x.len_utf8())
        .sum()
}

/// Longest suffix of `buf` that is a prefix of any marker, the whole marker
/// included. A caller holds this many trailing bytes back from emission until
/// the next chunk resolves whether they begin a marker.
pub(crate) fn max_partial_suffix(buf: &str, markers: &[impl AsRef<str>]) -> usize {
    let b = buf.as_bytes();
    let mut best = 0usize;
    for m in markers {
        let mb = m.as_ref().as_bytes();
        let cap = b.len().min(mb.len());
        for k in (1..=cap).rev() {
            if b[b.len() - k..] == mb[..k] {
                if buf.is_char_boundary(buf.len() - k) {
                    best = best.max(k);
                }
                break;
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_prefix_len_stops_at_char_boundary() {
        assert_eq!(
            common_prefix_len("<think>foo", "<think>bar"),
            "<think>".len()
        );
        // A shared byte that would split a multi-byte char is not counted.
        assert_eq!(common_prefix_len("café", "caf\u{e9}x"), "café".len());
        assert_eq!(common_prefix_len("abc", "xyz"), 0);
    }

    #[test]
    fn max_partial_suffix_holds_a_marker_prefix() {
        let markers = ["</tool_call>"];
        assert_eq!(max_partial_suffix("hello</to", &markers), 4);
        assert_eq!(max_partial_suffix("hello</tool_call>", &markers), 12);
        assert_eq!(max_partial_suffix("hello", &markers), 0);
        assert_eq!(max_partial_suffix("hello", &[""]), 0);
    }
}
