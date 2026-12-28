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
//! A pretokenizer scheme: one piece boundary at a time, over any codepoint.
//!
//! [`next_piece`] tries the arms leftmost-first, in pattern order, reproducing the
//! checkpoint alternation so the fast path needs no non-ASCII fallback.
//! [`Scheme::to_regex`] emits it back from those same fields for a spec test.
//!
//! Qwen 3.5+ and Llama 3 differ structurally: the contraction is the FIRST
//! alternative, not a `SUF?` on both letter arms, so `don't` is `don` + `'t`; and
//! their letter arm is one bracket, so `HelloWorld` is one piece.

use crate::unicode_class::{Classes, classes};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Contraction {
    /// `(?i:'s|'t|...)` as the FIRST alternative, pre-empting the letter arm.
    Leading,
    /// `SUF?` welded onto the tail of both letter arms.
    Suffix,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LetterPrefix {
    /// `[^\r\n\p{L}\p{N}]`, which lets punctuation lead a letter run.
    NotLetterOrNumber,
    /// `[^\r\n\p{L}\p{P}\p{S}]`, which does not.
    NotLetterPunctOrSymbol,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PunctClass {
    /// `[^\s\p{L}\p{N}]`, a complement, so a control character is punctuation.
    NotSpaceLetterOrNumber,
    /// `[^\s\p{L}\p{M}\p{N}]`, for a scheme whose letter arm claims marks.
    NotSpaceLetterMarkOrNumber,
    /// `[\p{P}\p{S}]`, positive, so a control character falls to the catch-all.
    PunctOrSymbol,
}

/// A pre-pass hoisted ahead of everything else, matching HF's multi-stage
/// `Sequence` pretokenizer: DeepSeek runs `\p{N}{1,3}|[CJK]+` over the whole
/// text and hands the gaps to the rest **as separate strings**, so an arm
/// anchored to end-of-input fires at the end of each gap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isolate {
    None,
    /// Digit runs (to the scheme's cap) and CJK/kana runs.
    DigitsAndCjk,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Letters {
    /// `[UPPER]*[LOWER]+` / `[UPPER]+[LOWER]*`, which split `camelCase`.
    CaseSplit,
    /// One bracket, no case split. `marks` is whether it is `[\p{L}\p{M}]`
    /// (Qwen) or `\p{L}` (Llama 3).
    Unified { marks: bool },
}

/// How the pattern's digit arms cut a digit run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Digits {
    /// `\p{N}{1,n}`: a greedy run capped at `max`. Qwen caps at 1, so every
    /// digit is its own pre-token; o200k-style patterns cap at 3.
    Run { max: usize },
    /// o200k's grouping, which Mistral's tekken keeps: `\p{N}{1,group}` with
    /// a look-ahead that the rest of the run is a multiple of `group`, plus a
    /// `\p{N}{1,group-1}` fallback arm. A run is cut from the left into groups
    /// of `group` with the head taking the remainder, so `1234` is `1` + `234`
    /// where a plain cap of 3 gives `123` + `4`.
    Grouped { group: usize },
}

impl Digits {
    /// The length in codepoints of the piece a digit run starts with, given
    /// `remaining` codepoints of it.
    #[inline]
    pub(crate) fn head_len(self, remaining: usize) -> usize {
        match self {
            Self::Run { max } => remaining.min(max),
            Self::Grouped { group } => {
                let remainder = remaining % group;
                if remainder == 0 { group } else { remainder }
            }
        }
    }
}

/// The pre-tokenizer pattern a family ships, as the choices that differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scheme {
    pub contraction: Contraction,
    pub letters: Letters,
    pub digits: Digits,
    /// Punct runs absorb `[\r\n/]*` rather than `[\r\n]*`.
    pub punct_tail_slash: bool,
    /// Han gets its own arm and leaves both letter brackets, so a Han run never
    /// joins an adjacent letter run.
    pub han_isolated: bool,
    pub letter_prefix: LetterPrefix,
    pub punct_class: PunctClass,
    pub isolate: Isolate,
    /// Whether `[punct][A-Za-z]+` is an arm of its own, ahead of the letter arm.
    pub punct_ascii_letters: bool,
    /// When false, a character no arm matches belongs to the `[^\s]` catch-all
    /// the pretokenizer appends (see `Pretokenizer::gap_pattern`).
    pub arms_are_total: bool,
}

impl Scheme {
    /// `o200k_base` as written, which GPT-4o and Muse Spark use byte for byte.
    pub const O200K: Self = Self {
        contraction: Contraction::Suffix,
        letters: Letters::CaseSplit,
        digits: Digits::Run { max: 3 },
        punct_tail_slash: true,
        han_isolated: false,
        letter_prefix: LetterPrefix::NotLetterOrNumber,
        punct_class: PunctClass::NotSpaceLetterOrNumber,
        isolate: Isolate::None,
        punct_ascii_letters: false,
        arms_are_total: true,
    };

    /// Mistral's tekken (Large 4, and the Small/Large 3 lineage): `o200k_base`
    /// minus the contractions, keeping o200k's grouped digit arms --
    /// `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}` -- which a plain
    /// cap cannot spell: `1234` is `1` + `234` here against `123` + `4` there.
    /// The letter arms keep the contraction-free shape, so `don't` is `don` +
    /// `'t` exactly as Lightning cuts it.
    pub const TEKKEN: Self = Self {
        contraction: Contraction::None,
        letters: Letters::CaseSplit,
        digits: Digits::Grouped { group: 3 },
        punct_tail_slash: true,
        han_isolated: false,
        letter_prefix: LetterPrefix::NotLetterOrNumber,
        punct_class: PunctClass::NotSpaceLetterOrNumber,
        isolate: Isolate::None,
        punct_ascii_letters: false,
        arms_are_total: true,
    };

    /// Nemotron-3.5-Lightning and Nemotron-3-Nano: `o200k_base` minus the
    /// contractions, plus a single-digit cap. The checkpoint's
    /// `pre_tokenizer.pattern.Regex` is built from these fields directly, so a
    /// scheme that agrees on every arm reproduces the byte split exactly.
    pub const LIGHTNING: Self = Self {
        contraction: Contraction::None,
        letters: Letters::CaseSplit,
        digits: Digits::Run { max: 1 },
        punct_tail_slash: true,
        han_isolated: false,
        letter_prefix: LetterPrefix::NotLetterOrNumber,
        punct_class: PunctClass::NotSpaceLetterOrNumber,
        isolate: Isolate::None,
        punct_ascii_letters: false,
        arms_are_total: true,
    };

    /// Kimi: o200k with a `[\p{Han}]+` arm and no `/` in the punct tail.
    pub const KIMI: Self = Self {
        contraction: Contraction::Suffix,
        letters: Letters::CaseSplit,
        digits: Digits::Run { max: 3 },
        punct_tail_slash: false,
        han_isolated: true,
        letter_prefix: LetterPrefix::NotLetterOrNumber,
        punct_class: PunctClass::NotSpaceLetterOrNumber,
        isolate: Isolate::None,
        punct_ascii_letters: false,
        arms_are_total: true,
    };

    /// Qwen 3.5+: leading contraction, one letter bracket with marks, `\p{N}`.
    pub const QWEN35: Self = Self {
        contraction: Contraction::Leading,
        letters: Letters::Unified { marks: true },
        digits: Digits::Run { max: 1 },
        punct_tail_slash: false,
        han_isolated: false,
        letter_prefix: LetterPrefix::NotLetterOrNumber,
        punct_class: PunctClass::NotSpaceLetterMarkOrNumber,
        isolate: Isolate::None,
        punct_ascii_letters: false,
        arms_are_total: true,
    };

    /// Llama 3: Qwen's shape, no marks in the letter arm, three-digit cap.
    pub const LLAMA3: Self = Self {
        contraction: Contraction::Leading,
        letters: Letters::Unified { marks: false },
        digits: Digits::Run { max: 3 },
        punct_tail_slash: false,
        han_isolated: false,
        letter_prefix: LetterPrefix::NotLetterOrNumber,
        punct_class: PunctClass::NotSpaceLetterOrNumber,
        isolate: Isolate::None,
        punct_ascii_letters: false,
        arms_are_total: true,
    };

    /// Qwen 2 through 3 and MiMo-V2.6: Llama 3's shape with Qwen's bare `\p{N}`.
    pub const QWEN2: Self = Self {
        contraction: Contraction::Leading,
        letters: Letters::Unified { marks: false },
        digits: Digits::Run { max: 1 },
        punct_tail_slash: false,
        han_isolated: false,
        letter_prefix: LetterPrefix::NotLetterOrNumber,
        punct_class: PunctClass::NotSpaceLetterOrNumber,
        isolate: Isolate::None,
        punct_ascii_letters: false,
        arms_are_total: true,
    };

    /// DeepSeek V3: two-stage, positive punct class, catch-all does real work.
    pub const DEEPSEEK_V3: Self = Self {
        contraction: Contraction::None,
        letters: Letters::Unified { marks: true },
        digits: Digits::Run { max: 3 },
        punct_tail_slash: false,
        han_isolated: false,
        letter_prefix: LetterPrefix::NotLetterPunctOrSymbol,
        punct_class: PunctClass::PunctOrSymbol,
        isolate: Isolate::DigitsAndCjk,
        punct_ascii_letters: true,
        arms_are_total: false,
    };

    #[inline(always)]
    pub const fn leading_contraction(self) -> bool {
        matches!(self.contraction, Contraction::Leading)
    }

    /// The pre-pass pattern, spelled as HuggingFace's `Sequence` runs it.
    #[must_use]
    pub fn isolate_regex(self) -> Option<String> {
        match self.isolate {
            Isolate::None => None,
            Isolate::DigitsAndCjk => Some(format!("{}|{CJK_RUN}", self.digit_arm())),
        }
    }

    fn digit_arm(self) -> String {
        match self.digits {
            Digits::Run { max: 1 } => "\\p{N}".to_string(),
            Digits::Run { max } => format!("\\p{{N}}{{1,{max}}}"),
            // The look-ahead arm plus its fallback: the look-ahead has no HIR
            // (see [`LOOKAHEAD_ARM`]), so the spec comparison is textual and
            // this must be the checkpoint's own spelling of both arms.
            Digits::Grouped { group } => format!(
                "\\p{{N}}{{1,{group}}}(?=(?:\\p{{N}}{{{group}}})*(?!\\p{{N}}))|\\p{{N}}{{1,{}}}",
                group - 1
            ),
        }
    }

    /// The checkpoint pattern this scheme claims to implement, from the fields
    /// the scanner reads, in the order [`next_piece`] tries the arms.
    #[must_use]
    pub fn to_regex(self) -> String {
        let mut arms: Vec<String> = Vec::with_capacity(10);
        // Hoisted here, the digits arm is not repeated below.
        if let Isolate::DigitsAndCjk = self.isolate {
            arms.push(self.digit_arm());
            arms.push(CJK_RUN.to_string());
        }
        if self.han_isolated {
            arms.push("[\\p{Han}]+".to_string());
        }
        if self.leading_contraction() {
            arms.push(CONTRACTION.to_string());
        }
        if self.punct_ascii_letters {
            arms.push(format!("{ASCII_PUNCT}[A-Za-z]+"));
        }

        let prefix = match self.letter_prefix {
            LetterPrefix::NotLetterOrNumber => "[^\\r\\n\\p{L}\\p{N}]",
            LetterPrefix::NotLetterPunctOrSymbol => "[^\\r\\n\\p{L}\\p{P}\\p{S}]",
        };
        let suffix = match self.contraction {
            Contraction::Suffix => format!("{CONTRACTION}?"),
            Contraction::Leading | Contraction::None => String::new(),
        };
        match self.letters {
            Letters::CaseSplit => {
                // Han leaves both brackets exactly when it has an arm of its own.
                let carve = if self.han_isolated { "--\\p{Han}" } else { "" };
                let upper = format!("[\\p{{Lu}}\\p{{Lt}}\\p{{Lm}}\\p{{Lo}}\\p{{M}}{carve}]");
                let lower = format!("[\\p{{Ll}}\\p{{Lm}}\\p{{Lo}}\\p{{M}}{carve}]");
                arms.push(format!("{prefix}?{upper}*{lower}+{suffix}"));
                arms.push(format!("{prefix}?{upper}+{lower}*{suffix}"));
            }
            Letters::Unified { marks } => {
                let letters = if marks { "[\\p{L}\\p{M}]" } else { "\\p{L}" };
                arms.push(format!("{prefix}?{letters}+{suffix}"));
            }
        }
        if let Isolate::None = self.isolate {
            arms.push(self.digit_arm());
        }

        let punct = match self.punct_class {
            PunctClass::NotSpaceLetterOrNumber => "[^\\s\\p{L}\\p{N}]",
            PunctClass::NotSpaceLetterMarkOrNumber => "[^\\s\\p{L}\\p{M}\\p{N}]",
            PunctClass::PunctOrSymbol => "[\\p{P}\\p{S}]",
        };
        let tail = if self.punct_tail_slash {
            "[\\r\\n/]*"
        } else {
            "[\\r\\n]*"
        };
        arms.push(format!(" ?{punct}+{tail}"));
        arms.push("\\s*[\\r\\n]+".to_string());
        arms.push(LOOKAHEAD_ARM.to_string());
        arms.push(TRAILING_ARM.to_string());
        arms.join("|")
    }
}

const CONTRACTION: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)";

/// DeepSeek's CJK alternative; [`is_cjk_range`] is this class scanned.
const CJK_RUN: &str = "[一-龥぀-ゟ゠-ヿ]+";

/// The ASCII punctuation class DeepSeek's `[punct][A-Za-z]+` arm leads with.
const ASCII_PUNCT: &str = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~]";

/// The one arm `regex-syntax` cannot parse; `segment::regex` rewrites it.
pub const LOOKAHEAD_ARM: &str = "\\s+(?!\\S)";

pub const TRAILING_ARM: &str = "\\s+";

/// `bytes` must be valid UTF-8. Hand-decoded: `from_utf8` would re-validate it.
#[inline(always)]
fn char_at(bytes: &[u8], pos: usize) -> (char, usize) {
    let b = bytes[pos];
    if b < 0x80 {
        return (b as char, 1);
    }
    let (width, mut cp) = if b < 0xE0 {
        (2, u32::from(b & 0x1F))
    } else if b < 0xF0 {
        (3, u32::from(b & 0x0F))
    } else {
        (4, u32::from(b & 0x07))
    };
    if pos + width > bytes.len() {
        // Unreachable for valid UTF-8; advancing one byte keeps this total.
        return (char::REPLACEMENT_CHARACTER, 1);
    }
    for &cont in &bytes[pos + 1..pos + width] {
        cp = (cp << 6) | u32::from(cont & 0x3F);
    }
    match char::from_u32(cp) {
        Some(c) => (c, width),
        None => (char::REPLACEMENT_CHARACTER, 1),
    }
}

#[inline]
fn run_end(bytes: &[u8], mut pos: usize, pred: impl Fn(char) -> bool) -> usize {
    while pos < bytes.len() {
        let (c, w) = char_at(bytes, pos);
        if !pred(c) {
            break;
        }
        pos += w;
    }
    pos
}

/// The two overlapping letter arms share their caseless members, so leftmost-first
/// backtracking is a two-phase walk: a strict upper closes a run that reached the
/// lower phase (the camelCase split), and a run still in the upper phase backtracks
/// to its last caseless character, `[LOWER]+` needing a member. So `AxxB` (x
/// caseless) is `Axx` + `B`.
fn letter_run_end(bytes: &[u8], start: usize, cls: &Classes, scheme: Scheme) -> Option<usize> {
    if let Letters::Unified { marks } = scheme.letters {
        // CJK is `\p{L}`: without this the arm swallows what the pre-pass took.
        let end = run_end(bytes, start, |c| {
            cls.in_letter_run(c, marks) && !isolate_claims(c, cls, scheme)
        });
        return (end > start).then_some(end);
    }
    let han = scheme.han_isolated;
    let mut pos = start;
    let mut in_llc = false;
    let mut last_caseless: Option<usize> = None;
    while pos < bytes.len() {
        let (c, w) = char_at(bytes, pos);
        let upper = cls.in_upper_group(c, han);
        let lower = cls.in_lower_group(c, han);
        if !upper && !lower {
            break;
        }
        if upper && !lower {
            if in_llc {
                break; // strict upper closes an LLC run
            }
        } else if lower && !upper {
            in_llc = true;
        } else if !in_llc {
            last_caseless = Some(pos + w);
        }
        pos += w;
    }
    if pos == start {
        return None;
    }
    if in_llc {
        Some(pos)
    } else {
        Some(last_caseless.unwrap_or(pos))
    }
}

/// A run's end plus the welded-on `SUF?`. A leading contraction has already lost
/// by here, and appending it would take `don't` whole.
#[inline]
fn letter_piece_end(bytes: &[u8], end: usize, scheme: Scheme) -> usize {
    match scheme.contraction {
        Contraction::Suffix => super::ascii::scan_contraction(bytes, end),
        Contraction::Leading | Contraction::None => end,
    }
}

#[inline(always)]
fn is_cjk_range(c: char) -> bool {
    matches!(c, '\u{4e00}'..='\u{9fa5}' | '\u{3040}'..='\u{309f}' | '\u{30a0}'..='\u{30ff}')
}

#[inline(always)]
fn isolate_claims(c: char, cls: &Classes, scheme: Scheme) -> bool {
    match scheme.isolate {
        Isolate::None => false,
        Isolate::DigitsAndCjk => cls.is_number(c) || is_cjk_range(c),
    }
}

#[inline(always)]
fn is_letter_prefix(c: char, cls: &Classes, scheme: Scheme) -> bool {
    match scheme.letter_prefix {
        LetterPrefix::NotLetterOrNumber => cls.is_letter_run_prefix(c),
        LetterPrefix::NotLetterPunctOrSymbol => cls.is_letter_run_prefix_no_punct(c),
    }
}

#[inline(always)]
fn in_punct_class(c: char, cls: &Classes, scheme: Scheme) -> bool {
    match scheme.punct_class {
        PunctClass::NotSpaceLetterOrNumber => cls.is_punct_with(c, false),
        PunctClass::NotSpaceLetterMarkOrNumber => cls.is_punct_with(c, true),
        PunctClass::PunctOrSymbol => cls.is_punct_or_symbol(c),
    }
}

/// The end of the first arm matching at `pos`; `None` only where arms are not total,
/// which is how [`next_piece`] defines its catch-all without a class of its own.
fn arm_end(bytes: &[u8], pos: usize, cls: &Classes, scheme: Scheme) -> Option<usize> {
    let (first, first_w) = char_at(bytes, pos);

    // Leftmost-first, not longest, so this beats the letter arm: `'store` is
    // `'s` + `tore`.
    if scheme.leading_contraction() {
        let end = super::ascii::scan_contraction(bytes, pos);
        if end > pos {
            return Some(end);
        }
    }

    if scheme.isolate != Isolate::None {
        if cls.is_number(first) {
            return Some(digit_run_end(bytes, pos, cls, scheme));
        }
        if is_cjk_range(first) {
            return Some(run_end(bytes, pos, is_cjk_range));
        }
    }

    if scheme.han_isolated && cls.is_han(first) {
        return Some(run_end(bytes, pos, |c| cls.is_han(c)));
    }

    // `[ASCII punct][A-Za-z]+` recovers the prefix DeepSeek's narrower prefix
    // class gives up, ASCII only: `!你` is two pieces where `!a` is one.
    if scheme.punct_ascii_letters
        && first.is_ascii()
        && cls.is_punct_or_symbol(first)
        && pos + 1 < bytes.len()
        && bytes[pos + 1].is_ascii_alphabetic()
    {
        return Some(run_end(bytes, pos + 1, |c| c.is_ascii_alphabetic()));
    }

    if let Some(end) = letter_run_end(bytes, pos, cls, scheme) {
        return Some(letter_piece_end(bytes, end, scheme));
    }
    if is_letter_prefix(first, cls, scheme)
        && let Some(end) = letter_run_end(bytes, pos + first_w, cls, scheme)
    {
        return Some(letter_piece_end(bytes, end, scheme));
    }

    if cls.is_number(first) {
        return Some(digit_run_end(bytes, pos, cls, scheme));
    }

    // ` ?PUNCT+[\r\n/]*`, with `/` in the tail for o200k only.
    {
        let body = if first == ' ' { pos + 1 } else { pos };
        if body < bytes.len() {
            let (c, _) = char_at(bytes, body);
            if in_punct_class(c, cls, scheme) {
                let mut end = run_end(bytes, body, |c| in_punct_class(c, cls, scheme));
                while end < bytes.len() {
                    let b = bytes[end];
                    if b == b'\n' || b == b'\r' || (scheme.punct_tail_slash && b == b'/') {
                        end += 1;
                    } else {
                        break;
                    }
                }
                return Some(end);
            }
        }
    }

    if cls.is_whitespace(first) {
        let mut run = pos;
        let mut last_newline_end = None;
        while run < bytes.len() {
            let (c, w) = char_at(bytes, run);
            if !cls.is_whitespace(c) {
                break;
            }
            if c == '\n' || c == '\r' {
                last_newline_end = Some(run + w);
            }
            run += w;
        }
        // `\s*[\r\n]+`: the longest prefix of the run ending in a newline.
        if let Some(end) = last_newline_end {
            return Some(end);
        }
        // `\s+(?!\S)` then `\s+`: the run is maximal, so the look-ahead succeeds
        // only at end of input (a pre-pass gap is its own string, so its own end
        // of input) or by giving back the last character without emptying it.
        if run == bytes.len() || isolate_claims(char_at(bytes, run).0, cls, scheme) {
            return Some(run);
        }
        let last_w = super::ascii::last_char(&bytes[..run]).map_or(1, char::len_utf8);
        return Some(if run - last_w > pos {
            run - last_w
        } else {
            run
        });
    }

    None
}

/// The end of the digit arm matching at `pos`: the whole run, then the head
/// piece the arm's cap or grouping takes off it. `{1,n}` counts codepoints,
/// and so does the grouping's remainder, so the walk is per character. A
/// capped arm stops at its cap: its head is the run itself or the first
/// `max` codepoints of it, both reached without counting the rest, so a run
/// of any length is linear here.
///
/// A *grouped* arm's first piece depends on the whole run's length, so a run's
/// start walks it once. Every piece after that is exactly `group` codepoints —
/// the head piece took the remainder, so what is left divides by `group` — and
/// a piece can only start inside a run when the codepoint before it is a
/// number. That keeps a run of any length linear here too.
#[inline]
fn digit_run_end(bytes: &[u8], pos: usize, cls: &Classes, scheme: Scheme) -> usize {
    if let Digits::Grouped { group } = scheme.digits
        && pos > 0
        && super::ascii::last_char(&bytes[..pos]).is_some_and(|c| cls.is_number(c))
    {
        return take_digits(bytes, pos, group, cls);
    }
    let cap = match scheme.digits {
        Digits::Run { max } => max,
        Digits::Grouped { .. } => usize::MAX,
    };
    let mut end = pos;
    let mut codepoints = 0usize;
    while end < bytes.len() && codepoints < cap {
        let (c, w) = char_at(bytes, end);
        if !cls.is_number(c) {
            break;
        }
        end += w;
        codepoints += 1;
    }
    let head = scheme.digits.head_len(codepoints);
    if head == codepoints {
        return end;
    }
    let mut cut = pos;
    for _ in 0..head {
        cut += char_at(bytes, cut).1;
    }
    cut
}

/// The offset `count` number codepoints after `pos`, stopping early at the end
/// of the input or at the first codepoint that is not one. A run's interior
/// always reaches `count`; the check is what keeps an arbitrary `pos` (a caller's
/// own start, not a piece boundary this scanner produced) inside the run.
#[inline]
fn take_digits(bytes: &[u8], pos: usize, count: usize, cls: &Classes) -> usize {
    let mut end = pos;
    for _ in 0..count {
        if end >= bytes.len() {
            break;
        }
        let (c, w) = char_at(bytes, end);
        if !cls.is_number(c) {
            break;
        }
        end += w;
    }
    end
}

/// Always advances (`> pos`) for a non-empty input, so a caller loop terminates.
pub fn next_piece(bytes: &[u8], pos: usize, scheme: Scheme) -> usize {
    debug_assert!(pos < bytes.len());
    let cls = classes();
    if let Some(end) = arm_end(bytes, pos, cls, scheme) {
        return end;
    }

    let (_, first_w) = char_at(bytes, pos);
    if scheme.arms_are_total {
        // Unreachable: every codepoint is letter, number, space or punct.
        return pos + first_w;
    }

    // The appended `[^\s]` catch-all, run on to wherever an earlier arm matches.
    // Asked per position: an unclaimed character may still prefix a letter run.
    let mut end = pos + first_w;
    while end < bytes.len() && arm_end(bytes, end, cls, scheme).is_none() {
        end += char_at(bytes, end).1;
    }
    end
}

#[cfg(test)]
mod tests {
    //! Differential tests: the scanner against the regex it implements, over
    //! [`tokenizer_testdata::adversarial`], scaling with `TOKENIZER_DIFF_SCALE`.
    //! Vocab tokens alone never exercise adjacency between classes, where the
    //! pattern's interesting rules live.

    use tokenizer_testdata::{
        adversarial::{
            Rng, codepoint_case_count, for_each_codepoint_case, for_each_short_string, scale,
            short_string_count,
        },
        differential::Divergences,
    };

    use crate::{Tokenizer, kimi_k2, muse_spark};

    /// A long non-ASCII digit run cuts without walking past the cap: a
    /// capped arm's head needs at most `max` codepoints of the run, never
    /// its whole length, so this stays linear however long the run is.
    #[test]
    fn a_long_digit_run_cuts_at_the_cap_without_walking_it() {
        let run: String = "\u{0663}".repeat(16_000);
        let bytes = run.as_bytes();
        let mut pos = 0;
        let mut pieces = 0;
        while pos < bytes.len() {
            let end = super::next_piece(bytes, pos, super::Scheme::QWEN35);
            assert_eq!(end - pos, 2, "one two-byte digit per piece");
            pos = end;
            pieces += 1;
        }
        assert_eq!(pieces, 16_000);
    }

    /// Mistral's tekken groups digits rather than capping them, so a piece's
    /// length depends on what the run has left: the head piece takes the
    /// remainder and every piece after it is exactly one group. Only the run's
    /// start walks the run, so this stays linear however long it is.
    #[test]
    fn a_grouped_digit_run_takes_one_group_per_piece_without_walking_the_rest() {
        // A multiple of the group, so the head is one group too and every piece
        // is the same width; 120_000 codepoints put a quadratic rescan far out
        // of reach of the suite's budget.
        let run: String = "\u{0663}".repeat(120_000);
        let bytes = run.as_bytes();
        let mut pos = 0;
        let mut pieces = 0;
        while pos < bytes.len() {
            let end = super::next_piece(bytes, pos, super::Scheme::TEKKEN);
            assert_eq!(end - pos, 6, "three two-byte digits per piece");
            pos = end;
            pieces += 1;
        }
        assert_eq!(pieces, 40_000);
    }

    /// The same grouping over a run that starts in ASCII and ends on a
    /// non-ASCII digit: the head takes the remainder of the whole run, and the
    /// pieces after it are one group each, mixed widths included.
    #[test]
    fn a_grouped_digit_run_that_ends_non_ascii_keeps_its_grouping() {
        let run = concat!("1234567", "\u{0663}");
        let bytes = run.as_bytes();
        let mut pos = 0;
        let mut widths = Vec::new();
        while pos < bytes.len() {
            let end = super::next_piece(bytes, pos, super::Scheme::TEKKEN);
            widths.push(run[pos..end].chars().count());
            pos = end;
        }
        // Eight codepoints: the head takes the remainder and the rest are one
        // group each.
        assert_eq!(widths, [2, 3, 3]);
    }

    /// [`crate::scan_contraction`] hard-codes the contraction letters' case-fold
    /// members; re-derived here so a future Unicode addition fails.
    #[test]
    fn contraction_folds_are_ascii_plus_long_s() {
        for letter in ['s', 't', 'r', 'e', 'v', 'm', 'l', 'd'] {
            let hir = regex_syntax::parse(&format!("(?i:{letter})")).expect("valid pattern");
            let regex_syntax::hir::HirKind::Class(regex_syntax::hir::Class::Unicode(cls)) =
                hir.kind()
            else {
                panic!("(?i:{letter}) is not a unicode class");
            };
            let mut got: Vec<char> = cls
                .iter()
                .flat_map(|r| (r.start() as u32)..=(r.end() as u32))
                .filter_map(char::from_u32)
                .collect();
            let mut want = vec![letter.to_ascii_uppercase(), letter];
            if letter == 's' {
                want.push('\u{17f}');
            }
            got.sort_unstable();
            want.sort_unstable();
            assert_eq!(
                got, want,
                "(?i:{letter}) folds to {got:?}; `scan_contraction` handles {want:?}"
            );
        }
    }

    fn fast_pieces(tok: &Tokenizer, text: &str) -> Vec<String> {
        let pre = tok
            .pre
            .as_ref()
            .expect("fast-path family has a pretokenizer");
        let mut out = Vec::new();
        pre.for_each_scheme_piece(text, |p| out.push(p.to_string()));
        out
    }

    fn regex_pieces(tok: &Tokenizer, text: &str) -> Vec<String> {
        let pre = tok
            .pre
            .as_ref()
            .expect("fast-path family has a pretokenizer");
        let mut out = Vec::new();
        pre.for_each_piece(text, |p| out.push(p.to_string()));
        out
    }

    fn check(div: &mut Divergences, family: &str, tok: &Tokenizer, text: &str) {
        div.compare(
            family,
            text,
            &regex_pieces(tok, text),
            &fast_pieces(tok, text),
        );
    }

    /// One family per distinct scheme, off the registry, so a family registered
    /// with a scheme no scanner reproduces fails the differentials below.
    fn families() -> Vec<(&'static str, &'static Tokenizer)> {
        let mut seen: Vec<crate::scheme::Scheme> = Vec::new();
        crate::FAMILIES
            .iter()
            .filter_map(|family| {
                let scheme = family.scheme()?;
                (!seen.contains(&scheme)).then(|| {
                    seen.push(scheme);
                    (family.name, family.load())
                })
            })
            .collect()
    }

    /// The structural differences as cases; a corpus that never puts an
    /// apostrophe at a boundary or a capital mid-word misses both.
    #[test]
    fn the_leading_contraction_and_unified_letters_split_where_the_regex_does() {
        for (family, tok) in [
            ("qwen35", crate::qwen35::qwen35()),
            ("llama3", crate::llama3()),
        ] {
            for (input, want) in [
                ("'store", vec!["'s", "tore"]),
                ("don't", vec!["don", "'t"]),
                ("don'tx", vec!["don", "'t", "x"]),
                ("'S", vec!["'S"]),
                ("1's", vec!["1", "'s"]),
                // The punct run reaches the apostrophe first: arms are tried at
                // each position in turn, never one character into a match.
                ("!'s", vec!["!'", "s"]),
                ("''s", vec!["''", "s"]),
                // No contraction: the apostrophe is an ordinary letter prefix.
                ("'q", vec!["'q"]),
                // Case-folded through the long s, which is not ASCII.
                ("'\u{17f}a", vec!["'\u{17f}", "a"]),
                // One bracket: no camelCase split, in either direction.
                ("HelloWorld", vec!["HelloWorld"]),
                ("HELLOworld", vec!["HELLOworld"]),
            ] {
                assert_eq!(fast_pieces(tok, input), want, "{family} fast {input:?}");
                assert_eq!(regex_pieces(tok, input), want, "{family} regex {input:?}");
            }
        }

        // Qwen's digit arm is a bare `\p{N}`; Llama 3 keeps the usual cap of 3.
        assert_eq!(
            fast_pieces(crate::qwen35::qwen35(), "2024"),
            vec!["2", "0", "2", "4"]
        );
        assert_eq!(fast_pieces(crate::llama3(), "2024"), vec!["202", "4"]);

        for (family, tok) in [("muse_spark", muse_spark()), ("kimi_k2", kimi_k2())] {
            for (input, want) in [
                ("don't", vec!["don't"]),
                ("HelloWorld", vec!["Hello", "World"]),
            ] {
                assert_eq!(fast_pieces(tok, input), want, "{family} fast {input:?}");
                assert_eq!(regex_pieces(tok, input), want, "{family} regex {input:?}");
            }
        }
    }

    #[test]
    fn scheme_matches_regex_over_short_strings() {
        let mut div = Divergences::new("regex", "fast");
        for (family, tok) in families() {
            for_each_short_string(|s| check(&mut div, family, tok, s));
        }
        div.assert_none("short strings", families().len() * short_string_count());
    }

    #[test]
    fn scheme_matches_regex_over_random_strings() {
        let cases = 20_000 * scale();
        let subjects = families();
        let mut rng = Rng::new(0x5DEE_CE66_D3A5_1B0F);
        let mut buf = String::with_capacity(512);
        let mut div = Divergences::new("regex", "fast");
        let mut id_div = 0usize;
        for case in 0..cases {
            rng.adversarial_string(40, &mut buf);
            for &(family, tok) in &subjects {
                check(&mut div, family, tok, &buf);
                // The reference normalizes too, else NFC families report every mark.
                let via_fast = tok.encode_text_only(buf.as_str());
                let normalized = tok.normalize(buf.as_str());
                let mut via_regex = Vec::new();
                for p in regex_pieces(tok, normalized.as_str()) {
                    tok.encode_piece_cached(p.as_str(), &mut via_regex);
                }
                if via_fast != via_regex {
                    id_div += 1;
                    if id_div == 1 {
                        eprintln!("{family}: ids diverge for case {case} {buf:?}");
                    }
                }
            }
        }
        div.assert_none("random strings", subjects.len() * cases);
        assert_eq!(id_div, 0, "{id_div} id divergence(s) over {cases} cases");
    }

    #[test]
    fn scheme_matches_regex_for_every_codepoint() {
        // ~31M comparisons in full: sampled unless TOKENIZER_DIFF_SCALE raises it.
        let step = if scale() > 1 { 1 } else { 7 };
        let subjects = families();
        let mut div = Divergences::new("regex", "fast");
        for &(family, tok) in &subjects {
            for_each_codepoint_case(step, |s| check(&mut div, family, tok, s));
        }
        div.assert_none(
            "per-codepoint templates",
            subjects.len() * codepoint_case_count(step),
        );
    }
}
