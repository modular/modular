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

//! Shared rendering settings for the grammar wire.
//!
//! The bare-key constants live here rather than in either half so the fold that
//! emits them and the backend goldens that pin them read one definition; a second
//! copy would let the two drift while both stayed green.

/// Inter-token whitespace for JSON emitted under a structural grammar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum JsonWhitespace {
    #[default]
    Compact,
    Spaced,
}

impl JsonWhitespace {
    #[must_use]
    pub const fn separators(self) -> (&'static str, &'static str) {
        match self {
            Self::Compact => (",", ":"),
            Self::Spaced => (", ", ": "),
        }
    }
}

/// The EBNF terminal for a bare (unquoted) key, and the char-class bodies a bare
/// literal and a bare pattern-derived key must avoid.
///
/// These describe the key-value convention itself, not one model. Its template
/// writes a key verbatim before its colon, so a key may be any name its readers
/// take back unchanged: `備考`, `Offset (°C)`, `Lead time, days`. The readers
/// cut a key at its colon, count braces and brackets to find where a nested
/// value ends, and trim a key, after skipping the commas and whitespace before
/// it. So no key holds a colon, a brace, a bracket or a control character (C0,
/// DEL, C1), and none starts with a comma or Unicode whitespace. The terminal is
/// negated, `[^first][^rest]*`, which the vendored grammar engine reads as a
/// Unicode key alphabet: it excludes declared names over that alphabet, and
/// refuses a key that ends in whitespace where trimming it would read as a
/// declared name. A literal key is checked against the same alphabet; a
/// pattern-derived key keeps the narrower set below, with no comma and no
/// Unicode whitespace anywhere, since a pattern cannot be held to the edge
/// rules and the readers trim a key's edges.
pub const BARE_KEY_TERMINAL: &str = r"[^:{}[\],\u0000-\u0020\u007f-\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000][^:{}[\]\u0000-\u001f\u007f-\u009f]*";
/// See [`BARE_KEY_TERMINAL`].
pub const BARE_KEY_LITERAL_FORBIDDEN: &str = r":{}[\]\u0000-\u001f\u007f-\u009f";
/// See [`BARE_KEY_TERMINAL`].
pub const BARE_KEY_PATTERN_FORBIDDEN: &str = r#" \t\n\r\f:{}[\],\"\\\u0000-\u001f\u007f-\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"#;
