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
//! Segmenting ASCII text 64 bytes at a time, through a bitmap of piece starts.
//!
//! Whether a piece starts at byte `i` depends on bytes `i-1` and `i` alone, bar
//! four rules that need the whole piece. A block classifier answers the pair
//! question for 64 bytes at once and leaves a `u64` of piece starts; the loop
//! walks those bits and applies the four fixups. [`classify`] plus
//! [`boundaries`] is the portable SWAR floor, replaced by SSE2/AVX2 on x86_64
//! and, on aarch64, by a fused [`block_boundaries`] that NEON's missing
//! `movemask` makes worthwhile. A piece reaching `>= 0x80` goes to
//! `scheme::next_piece`, and the tests hold every path to one answer.

use super::{
    Pretokenizer,
    ascii::{
        AsciiRules, CONTROL, DIGIT, LETTERS, NEWLINE, SPACE, WS, WSPACE, ascii_rules, class_bit,
        last_char, scan_contraction,
    },
    scheme::{Contraction, Scheme},
};

/// Bytes per block: one `u64` of bits per class, four NEON or two AVX2 vectors.
pub const BLOCK: usize = 64;

/// One bit per byte of a block per ASCII class, indexed by class number.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClassBits {
    pub words: [u64; 8],
}

/// The class bitmaps of a block, one byte at a time: the vectorized reference.
pub fn classify_scalar(block: &[u8; BLOCK]) -> ClassBits {
    let mut words = [0u64; 8];
    for (i, &b) in block.iter().enumerate() {
        let c = class_bit(b);
        if c != 0 {
            words[c.trailing_zeros() as usize] |= 1 << i;
        }
    }
    ClassBits { words }
}

const SWAR_HI: u64 = 0x8080_8080_8080_8080;

const fn splat(b: u8) -> u64 {
    0x0101_0101_0101_0101u64.wrapping_mul(b as u64)
}

/// Each lane's high bit set iff `lo <= byte <= hi`; every lane must be `< 0x80`.
/// The `| HI` guard keeps a borrow out of the next lane; `hasZero` does not.
#[inline(always)]
fn in_range(word: u64, lo: u8, hi: u8) -> u64 {
    debug_assert!(lo <= hi && hi < 0x80 && word & SWAR_HI == 0);
    let ge_lo = (word | SWAR_HI).wrapping_sub(splat(lo));
    let le_hi = splat(hi | 0x80).wrapping_sub(word);
    ge_lo & le_hi & SWAR_HI
}

/// Gather the high bit of eight lanes into the low eight bits. Carry free: set
/// bits are 8 apart and the multiplier's terms 7, so no two products collide.
#[inline(always)]
fn compress_high_bits(mask: u64) -> u64 {
    debug_assert!(mask & !SWAR_HI == 0);
    (mask >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56
}

/// The eight class masks of one 8-byte word, as a high bit per lane.
#[inline(always)]
fn classify_word(word: u64) -> [u64; 8] {
    // `>= 0x80` would borrow across lanes: strip, test, then drop those lanes.
    let ascii = !word & SWAR_HI;
    let w = word & !SWAR_HI;

    let lower = in_range(w, b'a', b'z');
    // `| 0x20` folds A-Z onto a-z and maps no non-letter into that range.
    let alpha = in_range(w | splat(0x20), b'a', b'z');
    let digit = in_range(w, b'0', b'9');
    let space = in_range(w, b' ', b' ');
    let newline = in_range(w, b'\n', b'\n') | in_range(w, b'\r', b'\r');
    let wspace = in_range(w, b'\t', b'\t') | in_range(w, 0x0B, 0x0C);
    let punct = in_range(w, 0x21, 0x7E) & !(alpha | digit);
    // Everything ASCII left over: 0x00-0x08, 0x0E-0x1F, DEL.
    let control = SWAR_HI & !(alpha | digit | space | newline | wspace | punct);

    [
        lower & ascii,
        alpha & !lower & ascii,
        digit & ascii,
        space & ascii,
        newline & ascii,
        wspace & ascii,
        punct & ascii,
        control & ascii,
    ]
}

/// The class bitmaps of a 64-byte block, eight bytes at a time.
pub fn classify(block: &[u8; BLOCK]) -> ClassBits {
    let mut words = [0u64; 8];
    for (i, chunk) in block.as_chunks::<8>().0.iter().enumerate() {
        let masks = classify_word(u64::from_le_bytes(*chunk));
        for (out, m) in words.iter_mut().zip(masks) {
            *out |= compress_high_bits(m) << (8 * i);
        }
    }
    ClassBits { words }
}

/// Piece starts for a block; `carry` is `rules.follow_of[previous byte]`, `0` at
/// the start of the text. A piece continues at `i` when the byte before allows
/// `i`'s class: merge `shl1(class a) & (a allows)` over the classes, complement.
pub fn boundaries(bits: &ClassBits, rules: &AsciiRules, carry: u8) -> u64 {
    let w = &bits.words;
    let union = |mask: u8| {
        let mut u = 0u64;
        let mut m = mask;
        while m != 0 {
            u |= w[m.trailing_zeros() as usize];
            m &= m - 1;
        }
        u
    };
    let mut merge = 0u64;
    for (cls, &follow) in rules.follow.iter().enumerate() {
        if follow != 0 {
            merge |= (w[cls] << 1) & union(follow);
        }
    }
    // Bit 0's predecessor is outside the block, so it carries its rule in.
    merge |= union(carry) & 1;
    !merge
}

/// Piece starts for the 64 bytes at `block`, `carry` as in [`boundaries`]. Two
/// lookups per byte and one reduction per block, against eight reductions.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn block_boundaries(block: &[u8; BLOCK], rules: &AsciiRules, carry: u8) -> u64 {
    // SAFETY: NEON is mandatory on aarch64 and on in the default features.
    unsafe { block_boundaries_neon(block, rules, carry) }
}

/// Piece starts for the 64 bytes at `block`, `carry` as in [`boundaries`].
/// `movemask` is one instruction here, so fusing the halves gains nothing.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn block_boundaries(block: &[u8; BLOCK], rules: &AsciiRules, carry: u8) -> u64 {
    if avx2_available() {
        // SAFETY: guarded by the runtime check above.
        return boundaries(&unsafe { classify_avx2(block) }, rules, carry);
    }
    // SAFETY: SSE2 is in the x86_64 baseline, so always present here.
    boundaries(&unsafe { classify_sse2(block) }, rules, carry)
}

/// Piece starts for the 64 bytes at `block`, through the SWAR classifier.
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
pub fn block_boundaries(block: &[u8; BLOCK], rules: &AsciiRules, carry: u8) -> u64 {
    boundaries(&classify(block), rules, carry)
}

/// Whether this CPU has AVX2, cached. The staticlib ships without
/// `target-cpu=native`, so the choice is made at run time.
#[cfg(target_arch = "x86_64")]
fn avx2_available() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHED: AtomicU8 = AtomicU8::new(u8::MAX);
    let cached = CACHED.load(Ordering::Relaxed);
    if cached != u8::MAX {
        return cached != 0;
    }
    let has = std::arch::is_x86_feature_detected!("avx2");
    CACHED.store(has as u8, Ordering::Relaxed);
    has
}

/// The eight class masks of a 16-byte vector, `0xFF`/`0x00` per lane. Signed
/// compares make non-ASCII free: `0x80` up is negative and joins no class.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
fn class_masks_sse2(v: std::arch::x86_64::__m128i) -> [std::arch::x86_64::__m128i; 8] {
    use std::arch::x86_64::*;
    {
        let gt = |a, b| _mm_cmpgt_epi8(a, b);
        let eq = |a, b| _mm_cmpeq_epi8(a, b);
        let splat = |b: i8| _mm_set1_epi8(b);

        let lower = _mm_and_si128(gt(v, splat(0x60)), gt(splat(0x7B), v));
        let folded = _mm_or_si128(v, splat(0x20));
        let alpha = _mm_and_si128(gt(folded, splat(0x60)), gt(splat(0x7B), folded));
        let digit = _mm_and_si128(gt(v, splat(0x2F)), gt(splat(0x3A), v));
        let space = eq(v, splat(0x20));
        let newline = _mm_or_si128(eq(v, splat(0x0A)), eq(v, splat(0x0D)));
        let wspace = _mm_or_si128(
            eq(v, splat(0x09)),
            _mm_and_si128(gt(v, splat(0x0A)), gt(splat(0x0D), v)),
        );
        let alnum = _mm_or_si128(alpha, digit);
        let punct = _mm_andnot_si128(alnum, _mm_and_si128(gt(v, splat(0x20)), gt(splat(0x7F), v)));
        let claimed = _mm_or_si128(
            _mm_or_si128(alnum, punct),
            _mm_or_si128(space, _mm_or_si128(newline, wspace)),
        );
        let control = _mm_andnot_si128(claimed, gt(v, splat(-1)));

        [
            lower,
            _mm_andnot_si128(lower, alpha),
            digit,
            space,
            newline,
            wspace,
            punct,
            control,
        ]
    }
}

/// [`classify`] in SSE2, four vectors to the block, with no runtime check.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
fn classify_sse2(block: &[u8; BLOCK]) -> ClassBits {
    use std::arch::x86_64::*;
    let mut words = [0u64; 8];
    // SAFETY: `block` is 64 bytes, so the four unaligned loads are in bounds.
    unsafe {
        for i in 0..4 {
            let v = _mm_loadu_si128(block.as_ptr().add(i * 16).cast());
            for (out, m) in words.iter_mut().zip(class_masks_sse2(v)) {
                *out |= (_mm_movemask_epi8(m) as u32 as u64) << (16 * i);
            }
        }
    }
    ClassBits { words }
}

/// [`classify`] in AVX2, two vectors to the block.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn classify_avx2(block: &[u8; BLOCK]) -> ClassBits {
    use std::arch::x86_64::*;
    let mut words = [0u64; 8];
    // SAFETY: 64 bytes, so both loads are in bounds; AVX2 is checked already.
    unsafe {
        for i in 0..2 {
            let v = _mm256_loadu_si256(block.as_ptr().add(i * 32).cast());
            let gt = |a, b| _mm256_cmpgt_epi8(a, b);
            let eq = |a, b| _mm256_cmpeq_epi8(a, b);
            let splat = |b: i8| _mm256_set1_epi8(b);

            let lower = _mm256_and_si256(gt(v, splat(0x60)), gt(splat(0x7B), v));
            let folded = _mm256_or_si256(v, splat(0x20));
            let alpha = _mm256_and_si256(gt(folded, splat(0x60)), gt(splat(0x7B), folded));
            let digit = _mm256_and_si256(gt(v, splat(0x2F)), gt(splat(0x3A), v));
            let space = eq(v, splat(0x20));
            let newline = _mm256_or_si256(eq(v, splat(0x0A)), eq(v, splat(0x0D)));
            let wspace = _mm256_or_si256(
                eq(v, splat(0x09)),
                _mm256_and_si256(gt(v, splat(0x0A)), gt(splat(0x0D), v)),
            );
            let alnum = _mm256_or_si256(alpha, digit);
            let punct = _mm256_andnot_si256(
                alnum,
                _mm256_and_si256(gt(v, splat(0x20)), gt(splat(0x7F), v)),
            );
            let claimed = _mm256_or_si256(
                _mm256_or_si256(alnum, punct),
                _mm256_or_si256(space, _mm256_or_si256(newline, wspace)),
            );
            let control = _mm256_andnot_si256(claimed, gt(v, splat(-1)));

            let masks = [
                lower,
                _mm256_andnot_si256(lower, alpha),
                digit,
                space,
                newline,
                wspace,
                punct,
                control,
            ];
            for (out, m) in words.iter_mut().zip(masks) {
                *out |= (_mm256_movemask_epi8(m) as u32 as u64) << (32 * i);
            }
        }
    }
    ClassBits { words }
}

/// The kernel of the aarch64 [`block_boundaries`]. Two `vqtbl4q` lookups cover
/// each 128-byte table, and out-of-range `0` is the none-class `>= 0x80` wants.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn block_boundaries_neon(block: &[u8; BLOCK], rules: &AsciiRules, carry: u8) -> u64 {
    use std::arch::aarch64::*;

    use super::ascii::CLASS_BIT;

    // SAFETY: the tables are 256 bytes and `block` 64, so every load fits.
    unsafe {
        let cls_lo = vld1q_u8_x4(CLASS_BIT.as_ptr());
        let cls_hi = vld1q_u8_x4(CLASS_BIT.as_ptr().add(64));
        let fol_lo = vld1q_u8_x4(rules.follow_of.as_ptr());
        let fol_hi = vld1q_u8_x4(rules.follow_of.as_ptr().add(64));
        let bias = vdupq_n_u8(64);

        let mut prev = vdupq_n_u8(carry);
        let mut merged = [vdupq_n_u8(0); 4];
        for (i, slot) in merged.iter_mut().enumerate() {
            let v = vld1q_u8(block.as_ptr().add(i * 16));
            let hi = vsubq_u8(v, bias);
            let cls = vorrq_u8(vqtbl4q_u8(cls_lo, v), vqtbl4q_u8(cls_hi, hi));
            let fol = vorrq_u8(vqtbl4q_u8(fol_lo, v), vqtbl4q_u8(fol_hi, hi));
            // Lane j gets the rule of byte j-1, with the carry in lane 0.
            *slot = vtstq_u8(vextq_u8(prev, fol, 15), cls);
            prev = fol;
        }
        !movemask(merged)
    }
}

/// One bit per byte of four NEON vectors, in byte order.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn movemask(v: [std::arch::aarch64::uint8x16_t; 4]) -> u64 {
    use std::arch::aarch64::*;

    const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: `BITS` is 16 bytes, so the load is in bounds.
    unsafe {
        let bits = vld1q_u8(BITS.as_ptr());
        let t0 = vandq_u8(v[0], bits);
        let t1 = vandq_u8(v[1], bits);
        let t2 = vandq_u8(v[2], bits);
        let t3 = vandq_u8(v[3], bits);
        let s0 = vpaddq_u8(t0, t1);
        let s1 = vpaddq_u8(t2, t3);
        let s2 = vpaddq_u8(s0, s1);
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(s2, s2)))
    }
}

/// A block of piece starts, anchored to multiples of [`BLOCK`] so each is
/// classified once however many pieces it holds and a fixup can re-enter free.
struct BlockScan<'a> {
    bytes: &'a [u8],
    rules: &'static AsciiRules,
    /// A multiple of [`BLOCK`], or `usize::MAX` before the first fill.
    base: usize,
    /// Piece starts in that block, with the bits past the end of the text clear.
    word: u64,
}

impl<'a> BlockScan<'a> {
    fn new(bytes: &'a [u8], rules: &'static AsciiRules) -> Self {
        Self {
            bytes,
            rules,
            base: usize::MAX,
            word: 0,
        }
    }

    fn fill(&mut self, base: usize) {
        let n = (self.bytes.len() - base).min(BLOCK);
        // The pair rule for the first byte needs the byte before the block.
        let carry = if base == 0 {
            0
        } else {
            self.rules.follow_of[self.bytes[base - 1] as usize]
        };
        self.word = if n == BLOCK {
            let block: &[u8; BLOCK] = self.bytes[base..base + BLOCK]
                .try_into()
                .expect("a full block");
            block_boundaries(block, self.rules, carry)
        } else {
            // A zero-padded tail copy: a boundary sees only a byte and its
            // predecessor, so the last real byte is safe and padding is masked.
            let mut block = [0u8; BLOCK];
            block[..n].copy_from_slice(&self.bytes[base..base + n]);
            block_boundaries(&block, self.rules, carry) & ((1u64 << n) - 1)
        };
        self.base = base;
    }

    /// The next piece start strictly after `pos`, or the length of the text.
    #[inline]
    fn next_boundary_after(&mut self, pos: usize) -> usize {
        let len = self.bytes.len();
        let at = pos + 1;
        if at >= len {
            return len;
        }
        let mut base = at & !(BLOCK - 1);
        if base != self.base {
            self.fill(base);
        }
        let rest = self.word >> (at - base);
        if rest != 0 {
            return at + rest.trailing_zeros() as usize;
        }
        loop {
            base += BLOCK;
            if base >= len {
                return len;
            }
            self.fill(base);
            if self.word != 0 {
                return base + self.word.trailing_zeros() as usize;
            }
        }
    }
}

/// `[\r\n]*`, or `[\r\n/]*` where the scheme includes `/`. A fixup, not a table
/// entry: merge PUNCT into NEWLINE and a run that merely follows one passes.
#[inline]
fn punct_tail(bytes: &[u8], end: usize, rules: &AsciiRules) -> usize {
    let tail = bytes[end..]
        .iter()
        .take_while(|&&b| b == b'\n' || b == b'\r' || (rules.punct_tail_slash && b == b'/'))
        .count();
    end + tail
}

/// Which of `\s*[\r\n]+`, `\s+(?!\S)` and `\s+` claims the run `[start, end)`.
#[inline]
fn whitespace_end(bytes: &[u8], start: usize, end: usize, rules: &AsciiRules) -> usize {
    // `\s*[\r\n]+`: the longest prefix of the run that ends in a newline.
    if let Some(i) = bytes[start..end]
        .iter()
        .rposition(|&b| class_bit(b) == NEWLINE)
    {
        return start + i + 1;
    }
    // Maximal, so `\s+(?!\S)` succeeds only at end of text, at a pre-pass gap's
    // end (its own string), or by giving back a last character it can spare.
    if end == bytes.len() || end - start < 2 || class_bit(bytes[end]) & rules.gap_end_mask != 0 {
        return end;
    }
    end - 1
}

/// Calls `f` with each piece of `text` under `scheme`, applying per piece the
/// four rules a pair cannot decide. `>= 0x80` goes whole to `next_piece`.
pub(crate) fn for_each_piece<'a, F>(text: &'a str, scheme: Scheme, f: &mut F)
where
    F: FnMut(&'a str),
{
    let rules = ascii_rules(scheme);
    let bytes = text.as_bytes();
    let len = bytes.len();
    let leading = matches!(rules.contraction, Contraction::Leading);
    let suffix = matches!(rules.contraction, Contraction::Suffix);
    let mut scan = BlockScan::new(bytes, rules);
    let mut pos = 0;

    while pos < len {
        if bytes[pos] >= 0x80 {
            let end = super::scheme::next_piece(bytes, pos, scheme);
            f(&text[pos..end]);
            pos = end;
            continue;
        }

        // `(?i:'s|'t|...)` as the FIRST alternative pre-empts every arm starting
        // here, letter runs whose prefix would eat the apostrophe included.
        if leading {
            let end = scan_contraction(bytes, pos);
            if end > pos {
                f(&text[pos..end]);
                pos = end;
                continue;
            }
        }

        let mut cls = class_bit(bytes[pos]);
        // A grouped digit piece that starts inside a run is exactly `group`
        // ASCII digits: the run's head piece took the remainder, so the pieces
        // after it divide by `group` and the run's end is never walked. A run
        // that turns non-ASCII or ends inside the group is the generic
        // scanner's, below, which walks it.
        if cls == DIGIT
            && let crate::scheme::Digits::Grouped { group } = rules.digits
            && inside_digit_run(bytes, pos)
        {
            let mut end = pos;
            while end < len && end - pos < group && bytes[end].is_ascii_digit() {
                end += 1;
            }
            if end - pos == group {
                f(&text[pos..end]);
                pos = end;
                continue;
            }
        }
        let mut end = scan.next_boundary_after(pos);

        // `[prefix]?[letters]+` and ` ?[punct]+` join the run after them only
        // when the prefix is its own piece, which `end == pos + 1` says exactly.
        if end == pos + 1 && end < len {
            let next = class_bit(bytes[end]);
            let takes = if next & LETTERS != 0 {
                cls & rules.prefix_mask != 0
            } else {
                cls == SPACE && next & rules.punct_mask != 0
            };
            if takes {
                cls = next;
                end = scan.next_boundary_after(end);
            }
        }

        // A run class can continue past `0x80`; the generic scanner finishes it.
        if end < len && bytes[end] >= 0x80 {
            let end = super::scheme::next_piece(bytes, pos, scheme);
            f(&text[pos..end]);
            pos = end;
            continue;
        }

        if cls & LETTERS != 0 {
            // `SUF?` welded on; leading the alternation it would join `don`+`'t`.
            if suffix {
                end = scan_contraction(bytes, end);
            }
        } else if cls & WS != 0 {
            end = whitespace_end(bytes, pos, end, rules);
        } else if cls == DIGIT {
            // A grouped scheme cuts the head off the run by the remainder its
            // grouping leaves, where a capped one only shortens it.
            end = match rules.digits {
                crate::scheme::Digits::Run { max } => end.min(pos + max),
                crate::scheme::Digits::Grouped { .. } => {
                    let head = rules.digits.head_len(end - pos);
                    if head < end - pos { pos + head } else { end }
                }
            };
        } else if cls == CONTROL && rules.control_catchall {
            // "No arm matches here" stops a byte early before a letter run.
            if end < len && class_bit(bytes[end]) & LETTERS != 0 {
                debug_assert!(end > pos + 1);
                end -= 1;
            }
        } else {
            end = punct_tail(bytes, end, rules);
        }

        f(&text[pos..end]);
        pos = end;
    }
}

impl Pretokenizer {
    /// Calls `f` with each piece, using the family's scheme, not the regex.
    pub(crate) fn for_each_scheme_piece<'a, F>(&'a self, text: &'a str, mut f: F)
    where
        F: FnMut(&'a str),
    {
        for_each_piece(text, self.scheme().expect("scheme set"), &mut f);
    }
}

/// Whether the codepoint ending at `pos` is a number, so `pos` is inside a digit
/// run a piece boundary cut.
fn inside_digit_run(bytes: &[u8], pos: usize) -> bool {
    if pos == 0 {
        return false;
    }
    match bytes[pos - 1] {
        b if b < 0x80 => b.is_ascii_digit(),
        _ => last_char(&bytes[..pos]).is_some_and(|c| crate::unicode_class::classes().is_number(c)),
    }
}

/// A cut at the returned offset leaves every piece on both sides as the whole
/// text would have them, or `None` when none is in reach of `target`. Asks
/// [`AsciiRules::cut_is_safe`]: the table minus every fixup that crosses it.
pub(crate) fn find_safe_split_point(bytes: &[u8], target: usize, scheme: Scheme) -> Option<usize> {
    let rules = ascii_rules(scheme);
    // The scheme's tables, not `char`'s: another Unicode version would disagree.
    let uni = crate::unicode_class::classes();
    let limit = (target + 128).min(bytes.len());

    for p in target..limit {
        let b = bytes[p];
        if b >= 0x80 {
            continue;
        }
        if p == 0 {
            return Some(0);
        }
        let prev = if bytes[p - 1] < 0x80 {
            Some(bytes[p - 1] as char)
        } else {
            last_char(&bytes[..p])
        };

        // A chunk must never END in whitespace: `\s+$` and the `\s+\s` look-ahead
        // depend on end-of-string, so a cut there merges what the text splits.
        if prev.is_some_and(|c| uni.is_whitespace(c)) {
            continue;
        }

        if bytes[p - 1] >= 0x80 {
            // After a non-ASCII character: whitespace starts a fresh piece, a
            // digit only after a non-number, nothing else (a run may be open).
            let safe = match class_bit(b) {
                SPACE | WSPACE => true,
                DIGIT => !prev.is_some_and(|c| uni.is_number(c)),
                _ => false,
            };
            if safe {
                return Some(p);
            }
            continue;
        }

        if rules.cut_is_safe(bytes[p - 1], b) {
            return Some(p);
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Tokenizer, kimi_k2, llama3, muse_spark, segment::ascii::ascii_rules};

    fn schemes() -> [Scheme; 6] {
        [
            Scheme::O200K,
            Scheme::KIMI,
            Scheme::QWEN35,
            Scheme::LLAMA3,
            Scheme::QWEN2,
            Scheme::DEEPSEEK_V3,
        ]
    }

    struct Xorshift64(u64);

    impl Xorshift64 {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn range(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// The definition: a piece continues where the previous byte's rule admits.
    fn boundaries_scalar(block: &[u8; BLOCK], rules: &AsciiRules, carry: u8) -> u64 {
        let mut bits = 0u64;
        let mut prev = carry;
        for (i, &b) in block.iter().enumerate() {
            if prev & class_bit(b) == 0 {
                bits |= 1 << i;
            }
            prev = rules.follow_of[b as usize];
        }
        bits
    }

    /// The four block shapes the classifiers treat differently.
    fn sample_blocks(count: usize) -> Vec<[u8; BLOCK]> {
        let mut rng = Xorshift64(0x9E37_79B9_7F4A_7C15);
        let mut out = Vec::with_capacity(count + 4);
        for base in [0u8, 64, 128, 192] {
            let mut b = [0u8; BLOCK];
            for (i, slot) in b.iter_mut().enumerate() {
                *slot = base.wrapping_add(i as u8);
            }
            out.push(b);
        }
        while out.len() < count {
            let mut b = [0u8; BLOCK];
            match out.len() % 4 {
                0 => {
                    for slot in b.iter_mut() {
                        *slot = rng.range(256) as u8;
                    }
                }
                1 => {
                    for slot in b.iter_mut() {
                        *slot = rng.range(128) as u8;
                    }
                }
                2 => {
                    let mut i = 0;
                    while i < BLOCK {
                        let v = rng.range(256) as u8;
                        let run = 1 + rng.range(12);
                        for _ in 0..run.min(BLOCK - i) {
                            b[i] = v;
                            i += 1;
                        }
                    }
                }
                _ => {
                    for slot in b.iter_mut() {
                        *slot = match rng.range(10) {
                            0..=5 => b'a' + rng.range(26) as u8,
                            6 => b'A' + rng.range(26) as u8,
                            7 => b'0' + rng.range(10) as u8,
                            8 => b' ',
                            _ => b"!\"#',.:;/\\\n\r\t\x0B\x0C\x00\x1B\x7F"[rng.range(18)],
                        };
                    }
                }
            }
            out.push(b);
        }
        out
    }

    #[test]
    fn classifiers_agree_with_the_scalar_reference() {
        let blocks = sample_blocks(12_000);
        let mut seen = [false; 256];
        for block in &blocks {
            for &b in block {
                seen[b as usize] = true;
            }
        }
        assert!(seen.iter().all(|&s| s), "the sample misses a byte value");
        assert!(
            blocks.iter().any(|b| b.iter().all(|&x| x < 0x80)),
            "the sample has no all-ASCII block"
        );

        for scheme in schemes() {
            let rules = ascii_rules(scheme);
            for (n, block) in blocks.iter().enumerate() {
                for carry in [
                    0,
                    rules.follow_of[b'a' as usize],
                    rules.follow_of[b' ' as usize],
                ] {
                    let want = boundaries_scalar(block, rules, carry);
                    assert_eq!(
                        boundaries(&classify(block), rules, carry),
                        want,
                        "swar: scheme {scheme:?} block {n} carry {carry:#04b}"
                    );
                    assert_eq!(
                        boundaries(&classify_scalar(block), rules, carry),
                        want,
                        "boundaries: scheme {scheme:?} block {n} carry {carry:#04b}"
                    );
                    assert_eq!(
                        block_boundaries(block, rules, carry),
                        want,
                        "dispatch: scheme {scheme:?} block {n} carry {carry:#04b}"
                    );
                }
            }
        }
    }

    #[test]
    fn swar_classification_matches_the_scalar_reference() {
        for (n, block) in sample_blocks(12_000).iter().enumerate() {
            let want = classify_scalar(block);
            assert_eq!(classify(block), want, "swar block {n}");
            #[cfg(target_arch = "x86_64")]
            {
                // SAFETY: SSE2 is in the x86_64 baseline.
                assert_eq!(unsafe { classify_sse2(block) }, want, "sse2 block {n}");
                if avx2_available() {
                    // SAFETY: guarded by the runtime check.
                    assert_eq!(unsafe { classify_avx2(block) }, want, "avx2 block {n}");
                }
            }
        }
    }

    /// The regex as the shipping path runs it: scheme off, pre-pass kept.
    fn reference(tok: &Tokenizer) -> Pretokenizer {
        let mut pre = tok.pre.clone().expect("a pretokenizer");
        pre.disable_ascii_fast_path();
        pre
    }

    fn families() -> [(&'static str, &'static Tokenizer); 7] {
        [
            ("muse_spark", muse_spark()),
            ("kimi_k2", kimi_k2()),
            ("qwen35", crate::qwen35::qwen35()),
            ("llama3", llama3()),
            ("mimo_v2", crate::mimo_v2::mimo_v2()),
            ("glm5", crate::glm5::glm5()),
            ("deepseek_v3", crate::deepseek_base()),
        ]
    }

    #[track_caller]
    fn assert_fast_path_parity(pre: &Pretokenizer, reference: &Pretokenizer, text: &str) {
        let mut want = Vec::new();
        reference.for_each_piece(text, |piece| want.push(piece));
        let mut got = Vec::new();
        pre.for_each_scheme_piece(text, |piece| got.push(piece));
        let display: String = text.chars().take(200).collect();
        assert_eq!(
            want,
            got,
            "Parity mismatch for {:?} (len={}):\n  regex: {:?}\n  fast:  {:?}",
            display,
            text.len(),
            want,
            got
        );
    }

    #[test]
    fn fast_path_letter_runs() {
        let tok = kimi_k2();
        let pre = tok.pre.as_ref().unwrap();
        let reference = &reference(tok);
        for text in [
            "hello",
            "HELLO",
            "HelloWorld",
            "abcDEFghiJKL",
            "a",
            "Z",
            "it's",
            "don't",
            "they're",
            "I've",
            "I'm",
            "you'll",
            "she'd",
            "IT'S",
            "They'RE",
            "it'x",
            "test'",
            "it'r",
            "it've",
            "it'll've",
        ] {
            assert_fast_path_parity(pre, reference, text);
        }
    }

    #[test]
    fn fast_path_digits() {
        let tok = kimi_k2();
        let pre = tok.pre.as_ref().unwrap();
        let reference = &reference(tok);
        for text in [
            "0",
            "42",
            "999",
            "1234",
            "123456789",
            "1234567890",
            "1a2b3c",
            "abc123def",
        ] {
            assert_fast_path_parity(pre, reference, text);
        }
    }

    #[test]
    fn fast_path_punct() {
        let tok = kimi_k2();
        let pre = tok.pre.as_ref().unwrap();
        let reference = &reference(tok);
        for text in [
            "!", "!!!", "!!!\n", "!!!\r\n", "!!!\n\n", " !", " !!!", " !!!\n", "abc!def",
            "a.b,c;d", "---", ">>>", "()[]{}",
        ] {
            assert_fast_path_parity(pre, reference, text);
        }
    }

    #[test]
    fn fast_path_whitespace() {
        let tok = kimi_k2();
        let pre = tok.pre.as_ref().unwrap();
        let reference = &reference(tok);
        for text in [
            " ",
            "  ",
            "   ",
            "    ",
            "\t",
            "\t\t",
            " \t",
            "\t ",
            "\n",
            "\r\n",
            "\n\n",
            "\n\n\n",
            " \n",
            "\n ",
            "  \n",
            "\n  ",
            "  \n  ",
            "\n\n  ",
            "  \n\n",
            "a b",
            "a  b",
            "a   b",
            "a\nb",
            "a\n\nb",
            "a \n b",
            "trailing   ",
            "trailing\n",
            "trailing \n ",
            "\x0B",
            "\x0C",
            "\x0B\x0C\t ",
            " \x0B\n",
            // A whitespace run before punctuation gives back exactly one char.
            "\n  - x",
            "        \x1b[0m",
        ] {
            assert_fast_path_parity(pre, reference, text);
        }
    }

    #[test]
    fn fast_path_prefix_merging() {
        let tok = kimi_k2();
        let pre = tok.pre.as_ref().unwrap();
        let reference = &reference(tok);
        for text in [
            " hello",
            " Hello",
            "\tworld",
            "!hello",
            "(Hello",
            ".test",
            " hello world",
            "!Hello'sWorld",
            " a",
            "!a",
            " hello's",
            "\there'll",
        ] {
            assert_fast_path_parity(pre, reference, text);
        }
    }

    #[test]
    fn fast_path_non_ascii_delegation() {
        let tok = kimi_k2();
        let pre = tok.pre.as_ref().unwrap();
        let reference = &reference(tok);
        for text in [
            "\u{4f60}\u{597d}",
            "hello\u{4f60}\u{597d}world",
            "\u{00e9}",
            "caf\u{00e9}",
            "f\u{00fc}r",
            " \u{4f60}\u{597d}",
            "!\u{4f60}\u{597d}",
            "\u{4f60}123",
            "\u{4f60}\u{597d}\n",
            "abc\u{201c}def",
            "...\u{201c}Hello",
            "\u{1f600}",
            "hello\u{1f600}world",
            "\u{ff1a}",
            "\u{201c}I said",
            "\u{201d}I said",
            "hello\u{201c},world",
            " f\u{00fc}r alles",
            "\u{201d}, he said",
            "test.\u{201d}next",
            "-Stest",
            "(P\u{00fc}nktlich)",
            "_test_\u{00fc}bung",
            "**\u{ff1a}bold",
            "?!\u{201c}what",
            " (\u{201c}quoted\u{201d})",
            "abcdefg\u{00fc}hijklmnop",
            "PUNCT========\u{201c}quote",
            "spaces        \u{00e9}accent",
        ] {
            assert_fast_path_parity(pre, reference, text);
        }
    }

    #[test]
    fn fast_path_edge_cases() {
        let tok = kimi_k2();
        let pre = tok.pre.as_ref().unwrap();
        let reference = &reference(tok);
        assert_fast_path_parity(pre, reference, "");
        for text in ["a", "1", "!", " ", "\n", "\t"] {
            assert_fast_path_parity(pre, reference, text);
        }
        // Longer than one block: the scan refills with a run in flight.
        assert_fast_path_parity(pre, reference, &"a".repeat(10000));
        assert_fast_path_parity(pre, reference, &"0".repeat(10000));
        assert_fast_path_parity(pre, reference, &" ".repeat(100));
        assert_fast_path_parity(pre, reference, &"!".repeat(100));
        assert_fast_path_parity(pre, reference, &"\n".repeat(100));
        assert_fast_path_parity(pre, reference, &"ab ".repeat(1000));
        let all_printable: String = (0x20u8..=0x7E).map(|b| b as char).collect();
        assert_fast_path_parity(pre, reference, &all_printable);
        // ESC is a control byte, which a complement punct class takes in.
        for text in [
            "\x1b[32mgreen\x1b[0m",
            "\x1b[A\x1b[B",
            "\x00\x01\x1f\x7f",
            "text\x07bell\x08bs",
        ] {
            assert_fast_path_parity(pre, reference, text);
        }
    }

    #[test]
    fn fast_path_complex_sequences() {
        let tok = kimi_k2();
        let pre = tok.pre.as_ref().unwrap();
        let reference = &reference(tok);
        for text in [
            "Hello, world! 123\n",
            "fn main() {\n    println!(\"Hello\");\n}\n",
            "   Hello   World   ",
            "a!b@c#d$e%f",
            "123abc456def",
            "  \t\n  \r\n  ",
            "don't won't can't",
            "A  B\nC\r\nD\tE",
            "!!!\n\nabc   \ndef!!!",
            "(Hello) [World] {Test}",
            " -(test)",
            "abc\n\n\n   def",
            "abcdefghijklmnopqrstuvwxyz",
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
            "HELLOWORLDthenlowercasetail",
            "camelCaseIdentifierNameHere",
            "!!!!!!!!!!!!!!!!!!!!!!!!####",
            "                          x",
            "\t\t\t\t\t\t\t\t\t\ttabs",
            "line\n\n\n\n\n\n\n\n\n\nbreaks",
            "verylongwordthenanumber1234end",
        ] {
            assert_fast_path_parity(pre, reference, text);
        }
    }

    #[test]
    fn fast_path_deepseek_control_runs() {
        let tok = crate::deepseek_base();
        let pre = tok.pre.as_ref().unwrap();
        let reference = &reference(tok);
        for text in [
            "\x01abc",
            "\x01\x01abc",
            "\x01\x01\x01abc",
            "\x01\x01 ",
            "\x01\x01!",
            "\x01 abc",
            "\x01!abc",
            "\x011",
            "\x01\n",
            "a\x01b",
            " \x01",
            "\x7f\x7fz",
            // A whitespace run before digits ends a gap: kept whole.
            "  12",
            "  ab",
            "\n  12",
            "12345",
            "a  12",
        ] {
            assert_fast_path_parity(pre, reference, text);
        }
    }

    /// The only input we did not make up; the 38-space indent is 5 KB in.
    #[test]
    fn corpus_pieces_match_the_regex() {
        let text =
            std::fs::read_to_string(tokenizer_testdata::agentic_dir().join("agentic_175k.txt"))
                .expect("the agentic corpus is checked in");
        for (family, tok) in families() {
            let regex = reference(tok);
            let mut want = Vec::new();
            regex.for_each_piece(&text, |p| want.push(p));
            let mut got = Vec::new();
            tok.pre
                .as_ref()
                .unwrap()
                .for_each_scheme_piece(&text, |p| got.push(p));
            if want != got {
                let i = want
                    .iter()
                    .zip(&got)
                    .position(|(a, b)| a != b)
                    .unwrap_or(want.len().min(got.len()));
                let at: usize = want[..i].iter().map(|p| p.len()).sum();
                panic!(
                    "{family}: piece {i} at byte {at}\n  around {:?}\n  regex  {:?}\n  fast   {:?}",
                    &text[at.saturating_sub(40)..(at + 40).min(text.len())],
                    &want[i..(i + 4).min(want.len())],
                    &got[i..(i + 4).min(got.len())],
                );
            }
        }
    }

    #[test]
    fn fast_path_randomized_parity() {
        let families = families();
        let references: Vec<Pretokenizer> = families.iter().map(|(_, t)| reference(t)).collect();
        let mut rng = Xorshift64(0xDEAD_BEEF_CAFE_1234);

        let palette: Vec<char> = {
            let mut p: Vec<char> = ('a'..='z').chain('A'..='Z').chain('0'..='9').collect();
            p.extend(std::iter::repeat_n(' ', 12));
            p.extend(std::iter::repeat_n('\n', 4));
            p.extend(std::iter::repeat_n('\r', 4));
            p.push('\t');
            p.push('\x0B');
            p.push('\x0C');
            p.extend("!@#$%^&*()-_=+[]{}|;:',.<>?/~`".chars());
            // Apostrophes drive the contraction, at both of its positions.
            p.extend(std::iter::repeat_n('\'', 5));
            p.extend(['\x1b', '\x00', '\x07', '\x08', '\x7f', '\x1f']);
            p.extend(['\u{00e9}', '\u{00fc}', '\u{00f1}', '\u{00e8}', '\u{00e0}']);
            p.extend(['\u{4f60}', '\u{597d}', '\u{4e16}', '\u{754c}', '\u{5927}']);
            p.extend(['\u{1f600}', '\u{1f44d}', '\u{ff1a}', '\u{ff01}']);
            // Non-ASCII whitespace: absent once, which hid an NBSP mis-split.
            p.extend([
                '\u{00a0}', '\u{2003}', '\u{2009}', '\u{202f}', '\u{3000}', '\u{2028}', '\u{2029}',
            ]);
            // Non-ASCII numbers, for `\p{N}{1,3}` across the ASCII boundary.
            p.extend(['\u{00bd}', '\u{2160}', '\u{00b2}', '\u{0663}', '\u{2461}']);
            p
        };

        // Long single-class runs, which the mixed palette almost never makes.
        let letters: Vec<char> = ('a'..='z').chain('A'..='Z').collect();
        let lowers: Vec<char> = ('a'..='z').collect();
        let uppers: Vec<char> = ('A'..='Z').collect();
        let digits_pool: Vec<char> = ('0'..='9').collect();
        let punct_pool: Vec<char> = "!@#$%^&*()-_=+[]{}|;:',.<>?/~`".chars().collect();
        let ws_pool: Vec<char> = vec![' ', '\t', '\n', '\r', '\x0B', '\x0C'];
        let control_pool: Vec<char> = vec!['\x1b', '\x00', '\x07', '\x08', '\x7f', '\x1f'];
        let non_ascii_pool: Vec<char> =
            vec!['\u{00e9}', '\u{00fc}', '\u{4f60}', '\u{1f600}', '\u{ff1a}'];
        let run_pools: [&[char]; 8] = [
            &letters,
            &lowers,
            &uppers,
            &digits_pool,
            &punct_pool,
            &ws_pool,
            &control_pool,
            &non_ascii_pool,
        ];

        for iter in 0..8000 {
            let mut text = String::new();
            if iter < 2000 {
                let target_len = if iter < 500 {
                    1 + rng.range(10)
                } else if iter < 1900 {
                    1 + rng.range(500)
                } else {
                    1000 + rng.range(4000)
                };
                text.reserve(target_len);
                while text.len() < target_len {
                    text.push(palette[rng.range(palette.len())]);
                }
            } else {
                let target_len = 8 + rng.range(600);
                while text.len() < target_len {
                    let pool = run_pools[rng.range(run_pools.len())];
                    let run = 1 + rng.range(40);
                    for _ in 0..run {
                        text.push(pool[rng.range(pool.len())]);
                    }
                }
            }

            for ((family, tok), reference) in families.iter().zip(&references) {
                let mut want = Vec::new();
                reference.for_each_piece(&text, |p| want.push(p));
                let mut got = Vec::new();
                tok.pre
                    .as_ref()
                    .unwrap()
                    .for_each_scheme_piece(&text, |p| got.push(p));
                assert_eq!(
                    want,
                    got,
                    "{family} iter={iter} len={}: {:?}",
                    text.len(),
                    text.chars().take(200).collect::<String>()
                );
            }
        }
    }
}
