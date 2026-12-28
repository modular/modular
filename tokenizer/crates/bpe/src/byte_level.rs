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
//! GPT-2's byte-level alphabet: the 256 characters a byte-level
//! `tokenizer.json` spells raw bytes as.
//!
//! A byte-level vocabulary's keys are not their own bytes. Byte 0 is written
//! `Ā`, the space `Ġ`; 944 of Qwen 3.5+'s rows are not valid UTF-8 at all once
//! decoded, and one side of 10,312 of its merges is not either. A loader that
//! keyed such a vocabulary on `str::as_bytes` would build a plausible, silently
//! wrong table -- it finds 94 of Qwen's 256 single-byte rows that way, which
//! costs the engine `is_byte_level` and makes the byte path dead code.
//!
//! One decoder, here, so the artifact reader that compiles a blob and the
//! runtime reader that builds a vocabulary from a checkpoint on disk cannot
//! drift apart.

/// Whether a byte spells itself.
const fn is_literal(b: u8) -> bool {
    matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF)
}

/// The 68 bytes that do not spell themselves, in ascending order: the *n*th
/// is written `U+0100 + n`.
const ESCAPED: [u8; 68] = {
    let mut table = [0u8; 68];
    let (mut b, mut n) = (0u16, 0usize);
    while b < 256 {
        if !is_literal(b as u8) {
            table[n] = b as u8;
            n += 1;
        }
        b += 1;
    }
    assert!(n == 68, "GPT-2's alphabet escapes exactly 68 bytes");
    table
};

/// Each byte's character, indexed by the byte.
const SPELLING: [char; 256] = {
    let mut table = ['\0'; 256];
    let (mut b, mut n) = (0u16, 0u32);
    while b < 256 {
        table[b as usize] = if is_literal(b as u8) {
            b as u8 as char
        } else {
            let c = match char::from_u32(0x100 + n) {
                Some(c) => c,
                None => unreachable!(),
            };
            n += 1;
            c
        };
        b += 1;
    }
    table
};

/// The character a byte is spelled as.
///
/// Printable non-whitespace bytes spell themselves; the remaining 68 map, in
/// ascending byte order, to `U+0100 + n`.
#[must_use]
#[inline]
pub const fn byte_to_char(b: u8) -> char {
    SPELLING[b as usize]
}

/// The byte a character of the alphabet stands for, or `None` when it is not
/// one of the 256.
#[must_use]
#[inline]
pub const fn char_to_byte(c: char) -> Option<u8> {
    match c as u32 {
        code @ (0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF) => Some(code as u8),
        code @ 0x100..=0x143 => Some(ESCAPED[(code - 0x100) as usize]),
        _ => None,
    }
}

/// The bytes a byte-level vocabulary string spells, or `None` when one of its
/// characters is outside the alphabet.
#[must_use]
pub fn decode(spelling: &str) -> Option<Vec<u8>> {
    let mut bytes = Vec::with_capacity(spelling.len());
    for ch in spelling.chars() {
        bytes.push(char_to_byte(ch)?);
    }
    Some(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_alphabet_is_a_bijection() {
        let mut seen = std::collections::HashSet::new();
        for b in 0..=255u8 {
            let c = byte_to_char(b);
            assert!(seen.insert(c), "byte {b} reuses {c:?}");
            assert_eq!(char_to_byte(c), Some(b), "byte {b} round trip");
        }
        assert_eq!(seen.len(), 256);
    }

    /// The two spellings every reader of a byte-level checkpoint is checked
    /// against: Qwen's byte 0 is id 188 and its space id 220, which only holds
    /// if these two characters decode this way.
    #[test]
    fn the_named_escapes_are_where_gpt2_puts_them() {
        assert_eq!(byte_to_char(0), 'Ā');
        assert_eq!(byte_to_char(b' '), 'Ġ');
        assert_eq!(byte_to_char(b'\n'), 'Ċ');
        assert_eq!(decode("Ġhello"), Some(b" hello".to_vec()));
        assert_eq!(decode("\u{2581}"), None);
    }
}
