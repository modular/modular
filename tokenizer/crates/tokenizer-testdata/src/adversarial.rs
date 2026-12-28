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
//! Generated adversarial inputs for the tokenizer differential tests: strings that put
//! each character class the o200k-family pretokenizer distinguishes next to every other.

/// One member of every class the pattern distinguishes, plus what the scanner special-cases.
/// Small because [`for_each_short_string`] is cubic in this length.
pub const ALPHABET: &[char] = &[
    // ASCII, one per scanner class plus the contraction and punct-tail members.
    'a',
    'q',
    'A',
    'Z',
    '0',
    '9',
    '\'',
    '!',
    '/',
    '.',
    '_',
    '"',
    ' ',
    '\t',
    '\n',
    '\r',
    '\u{0}',
    '\u{b}',
    'é',
    'É',
    // Ll folding to `s`, which `(?i:'s)` takes; Lu folding to `k`, which has no arm.
    'ſ',
    'K',
    // Lt and Lm: both letter brackets contain Lm, only the first contains Lt.
    'ǅ',
    'ʰ',
    // Lo: Han (isolated for Kimi, not for o200k) and non-Han.
    '你',
    'ㄱ',
    // Marks: Mn, Mn-that-is-also-Alphabetic, Mc, Me.
    '\u{301}',
    '\u{345}',
    '\u{903}',
    '\u{20dd}',
    // Nd, Nl, No, and the codepoint where std and `regex-syntax` disagree on `\p{N}`.
    '٣',
    'Ⅸ',
    '½',
    '\u{11de0}',
    // Whitespace: Zs, Zl, Zp, ogham, NEL, ideographic, plus a Cf that is NOT `\s`.
    '\u{a0}',
    '\u{2028}',
    '\u{2029}',
    '\u{1680}',
    '\u{85}',
    '\u{3000}',
    '\u{200b}',
    '！',
    '￠',
    '\u{1f600}',
];

/// Deterministic xorshift64*, so a failing case reproduces from its seed without this
/// crate taking on a dependency.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        // Guard against the all-zero state, which xorshift cannot leave.
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    pub fn char(&mut self) -> char {
        loop {
            if let Some(c) = char::from_u32((self.next_u64() % 0x11_0000) as u32) {
                return c;
            }
        }
    }

    /// One case in four draws from the whole codepoint range, to reach an omitted class.
    pub fn adversarial_string(&mut self, max_len: usize, out: &mut String) {
        out.clear();
        let len = 1 + self.below(max_len);
        let from_alphabet = self.below(4) != 0;
        for _ in 0..len {
            let c = if from_alphabet {
                ALPHABET[self.below(ALPHABET.len())]
            } else {
                self.char()
            };
            out.push(c);
        }
    }
}

/// Every string of 1, 2, and 3 characters over [`ALPHABET`]. Three reaches class *triples*:
/// the optional prefix, the case backtrack, and the whitespace look-ahead each need a
/// character on both sides.
pub fn for_each_short_string(mut f: impl FnMut(&str)) {
    let mut buf = String::with_capacity(16);
    for a in ALPHABET {
        buf.clear();
        buf.push(*a);
        f(&buf);
        for b in ALPHABET {
            buf.clear();
            buf.push(*a);
            buf.push(*b);
            f(&buf);
            for c in ALPHABET {
                buf.clear();
                buf.push(*a);
                buf.push(*b);
                buf.push(*c);
                f(&buf);
            }
        }
    }
}

pub fn short_string_count() -> usize {
    let n = ALPHABET.len();
    n + n * n + n * n * n
}

/// Templates that surround a codepoint with each class it might merge with.
pub const CODEPOINT_TEMPLATES: &[(&str, &str)] = &[
    ("", ""),
    ("a", "b"),
    ("A", "B"),
    ("1", "2"),
    ("!", "!"),
    (" ", " "),
    ("'", "s"),
];

/// Every scalar value (stepping by `step`) in each [`CODEPOINT_TEMPLATES`] entry, once
/// alone and once doubled.
pub fn for_each_codepoint_case(step: usize, mut f: impl FnMut(&str)) {
    let mut buf = String::with_capacity(32);
    for cp in (0..0x11_0000u32).step_by(step.max(1)) {
        let Some(c) = char::from_u32(cp) else {
            continue;
        };
        for (pre, post) in CODEPOINT_TEMPLATES {
            for doubled in [false, true] {
                buf.clear();
                buf.push_str(pre);
                buf.push(c);
                if doubled {
                    buf.push(c);
                }
                buf.push_str(post);
                f(&buf);
            }
        }
    }
}

pub fn codepoint_case_count(step: usize) -> usize {
    let visited = (0..0x11_0000u32)
        .step_by(step.max(1))
        .filter(|cp| char::from_u32(*cp).is_some())
        .count();
    visited * CODEPOINT_TEMPLATES.len() * 2
}

/// Sampled on a stride coprime with the template count, exhaustive once [`scale`] rises.
/// Shared by every sweep: the verification doc quotes this sampling as "about 1% of the
/// codepoint space", which holds only while they all use the same stride.
pub fn codepoint_step() -> usize {
    if scale() > 1 { 1 } else { 97 }
}

/// How much work the scalable differentials do, from `TOKENIZER_DIFF_SCALE` (default 1,
/// which is what CI runs).
pub fn scale() -> usize {
    std::env::var("TOKENIZER_DIFF_SCALE")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or(1)
}
