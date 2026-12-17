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
//! Per-tensor weight adaptation beyond the loader's rename closure: a rule that
//! can rename, drop, or reinterpret a tensor's dtype. A model selects one via
//! `engine_core::WeightAdaptation` (in `engine-core` so it imports without this
//! crate's mmap/serde deps); the rule logic lives here. Output names must equal
//! the MEF's `constant_external` names.

use std::borrow::Cow;

use smallvec::SmallVec;

/// A source tensor handed to an adaptation (raw checkpoint `name`, safetensors
/// `dtype`). Crate-internal; the integration point is [`crate::WeightLoader::adapt`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct RawWeight<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: &'a [usize],
    pub bytes: &'a [u8],
}

/// One logical weight from an adaptation. `name`/`dtype`/`shape` match the MEF's
/// `constant_external`; `bytes` are uploaded verbatim (borrowed from the mmap).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdaptedWeight<'a> {
    pub name: String,
    pub dtype: String,
    pub shape: SmallVec<[usize; 6]>,
    pub bytes: Cow<'a, [u8]>,
}

/// Narrows one f32 to bf16 bit for bit as MAX's
/// `float32_to_bfloat16_as_uint16` does: round to nearest, ties to even, and
/// every NaN to the quiet NaN `0x7FC0` with its sign kept. Finite values that
/// round past bf16's largest finite become infinity.
#[must_use]
pub fn f32_bits_to_bf16_bits(bits: u32) -> u16 {
    let sign = (bits >> 16) & 0x8000;
    let narrowed = if bits & 0x7FFF_FFFF > 0x7F80_0000 {
        // Rounding would carry out of a NaN's mantissa into a finite value.
        sign | 0x7FC0
    } else {
        // No overflow: the largest non-NaN pattern is -inf, 0xFF80_0000.
        (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    };
    u16::try_from(narrowed).expect("a bf16 pattern fits 16 bits")
}

/// Narrows little-endian f32 bytes to little-endian bf16 bytes, element by
/// element in storage order (see [`f32_bits_to_bf16_bits`]).
#[must_use]
pub fn narrow_f32_to_bf16(f32_le: &[u8]) -> Vec<u8> {
    assert!(
        f32_le.len().is_multiple_of(4),
        "f32 tensor has {} bytes, not a whole number of elements",
        f32_le.len()
    );
    f32_le
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|e| {
            f32_bits_to_bf16_bits(u32::from_le_bytes([e[0], e[1], e[2], e[3]])).to_le_bytes()
        })
        .collect()
}
