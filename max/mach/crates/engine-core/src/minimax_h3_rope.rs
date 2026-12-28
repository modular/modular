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
//! MiniMax-H3 3D MM-RoPE host plan: packed-sequence positions and the
//! cos/sin table that `denoise_compute` takes as inputs.
//!
//! Mirrors `SGLang`'s `minimax_h3_packed_sequence` (T2VA and FL2VA layouts,
//! `minimax_h3/packed_sequence.py`) and `MiniMaxH3Rope` +
//! `_rope_cos_sin_cache` (`dits/minimax_h3.py`).
//!
//! Packed order: `[text | keyframe cond | audio (channel-major) | video |
//! pad]`, padded to a multiple of [`PACKED_ALIGNMENT`]. Positions are fp64
//! `(t, h, w)` per row; the rope casts them to fp32 before multiplying by the
//! fp32 `inv_freq`, so the fp64 values here must match the reference to the
//! last ulp. The summation orders of the time axis are deliberate.

use std::ops::Range;

/// Packed rows are padded up to a multiple of this.
pub const PACKED_ALIGNMENT: usize = 64;
/// Frequencies per axis (`rope.inv_freq` length).
pub const INV_FREQ_LEN: usize = 16;
/// Cos/sin table width: `(t, h, w)` × [`INV_FREQ_LEN`].
pub const ROPE_HALF_DIM: usize = 3 * INV_FREQ_LEN;
pub const AUDIO_CHANNELS: usize = 2;

const INTERP: f64 = 32.0;
const T_GROUP: usize = 5;
const FRAME_PER_TOKEN: [f64; T_GROUP] = [1.0, 4.0, 4.0, 4.0, 4.0];
const FRAME_RESCALE: f64 = 5.0 / 3.0;
pub const PATCH_H: usize = 2;
pub const PATCH_W: usize = 2;

/// Per-row modality tag (`token_tags`). The value doubles as the `AdaLN`
/// modality slot, with padding reading the video slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i8)]
pub enum ModalityTag {
    Padding = -1,
    /// Target video, keyframe condition rows, and prompt rows inside a
    /// vision block.
    Video = 0,
    Text = 1,
    Audio = 2,
}

/// FL2VA keyframe anchor. The reference accepts only `(0,)`, `(-1,)` and
/// `(0, -1)`, that is `[First]`, `[Last]` and `[First, Last]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyframeAnchor {
    First,
    Last,
}

/// One request's geometry. `latent_h`/`latent_w` are VAE latent dims before
/// the 2×2 patchify, as the reference takes them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedSpec {
    pub text_len: usize,
    pub latent_t: usize,
    pub latent_h: usize,
    pub latent_w: usize,
    /// Audio latent frames per channel.
    pub audio_t: usize,
    /// One condition frame per anchor; empty for T2VA.
    pub keyframes: Vec<KeyframeAnchor>,
    /// Prompt rows tagged [`ModalityTag::Video`]: the vision blocks of the
    /// keyframe images (see [`vision_block_rows`]).
    pub visual_text: Vec<Range<usize>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PackedError {
    /// Keyframes are not one of the reference's accepted signatures.
    KeyframeSignature(Vec<KeyframeAnchor>),
    /// A patchified spatial axis is empty, so audio has no w anchor.
    EmptySpatialGrid { latent_h: usize, latent_w: usize },
    /// A visual prompt range is reversed or runs past the prompt.
    VisualTextOutOfRange {
        range: Range<usize>,
        text_len: usize,
    },
    /// A vision block opens at this prompt row and never closes.
    UnclosedVisionBlock { start: usize },
}

impl std::fmt::Display for PackedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::KeyframeSignature(k) => write!(
                f,
                "keyframes {k:?} are not [First], [Last] or [First, Last]"
            ),
            Self::EmptySpatialGrid { latent_h, latent_w } => write!(
                f,
                "latent {latent_h}x{latent_w} has an empty {PATCH_H}x{PATCH_W} patch grid"
            ),
            Self::VisualTextOutOfRange { range, text_len } => write!(
                f,
                "visual prompt rows {range:?} are invalid for the {text_len}-token prompt"
            ),
            Self::UnclosedVisionBlock { start } => {
                write!(
                    f,
                    "the vision block opened at prompt row {start} never closes"
                )
            }
        }
    }
}

impl std::error::Error for PackedError {}

/// Contiguous row ranges, in packed order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segments {
    pub text: Range<usize>,
    /// Keyframe condition rows, one frame per anchor.
    pub cond: Range<usize>,
    /// Channel 0 rows then channel 1 rows, `audio_t` each.
    pub audio: Range<usize>,
    pub video: Range<usize>,
    pub pad: Range<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PackedPositions {
    /// `[seq_len]` of `(t, h, w)`.
    pub positions: Vec<[f64; 3]>,
    pub tags: Vec<ModalityTag>,
    pub segments: Segments,
    /// Patchified frame grid `(ph, pw)`.
    pub frame_grid: (usize, usize),
}

impl PackedPositions {
    #[must_use]
    pub fn seq_len(&self) -> usize {
        self.positions.len()
    }
}

/// The prompt rows from each `start` token through the next `end` token,
/// both included, as the reference tags a vision block.
///
/// # Errors
/// On a block with no closing token.
pub fn vision_block_rows(
    tokens: &[i64],
    start: i64,
    end: i64,
) -> Result<Vec<Range<usize>>, PackedError> {
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i] == start {
            let close = tokens[i..]
                .iter()
                .position(|&t| t == end)
                .ok_or(PackedError::UnclosedVisionBlock { start: i })?;
            blocks.push(i..i + close + 1);
            i += close + 1;
        } else {
            i += 1;
        }
    }
    Ok(blocks)
}

/// Builds the packed positions, tags, and segment ranges of one request.
///
/// # Errors
/// On a keyframe list outside the reference's signatures, a visual prompt
/// range past the prompt, or an empty patchified spatial axis.
pub fn build_packed_positions(spec: &PackedSpec) -> Result<PackedPositions, PackedError> {
    use KeyframeAnchor::{First, Last};
    if !matches!(
        spec.keyframes.as_slice(),
        [] | [First | Last] | [First, Last]
    ) {
        return Err(PackedError::KeyframeSignature(spec.keyframes.clone()));
    }
    if let Some(range) = spec
        .visual_text
        .iter()
        .find(|r| r.start > r.end || r.end > spec.text_len)
    {
        return Err(PackedError::VisualTextOutOfRange {
            range: range.clone(),
            text_len: spec.text_len,
        });
    }
    let (ph, pw) = (spec.latent_h / PATCH_H, spec.latent_w / PATCH_W);
    if ph == 0 || pw == 0 {
        return Err(PackedError::EmptySpatialGrid {
            latent_h: spec.latent_h,
            latent_w: spec.latent_w,
        });
    }
    let frame_rows = ph * pw;
    let text = 0..spec.text_len;
    let cond = text.end..text.end + spec.keyframes.len() * frame_rows;
    let audio = cond.end..cond.end + spec.audio_t * AUDIO_CHANNELS;
    let video = audio.end..audio.end + spec.latent_t * frame_rows;
    let seq_len = video.end.next_multiple_of(PACKED_ALIGNMENT);
    let pad = video.end..seq_len;

    let mut positions = vec![[0.0; 3]; seq_len];
    let mut tags = vec![ModalityTag::Padding; seq_len];
    let text_origin = to_f64(spec.text_len);

    for i in text.clone() {
        positions[i] = [to_f64(i), 0.0, 0.0];
        tags[i] = ModalityTag::Text;
    }
    for range in &spec.visual_text {
        tags[range.clone()].fill(ModalityTag::Video);
    }

    let sqrt_area = to_f64(spec.latent_h * spec.latent_w).sqrt();
    let h_grid = axis_from_sqrt_area(spec.latent_h, PATCH_H, sqrt_area);
    let w_grid = axis_from_sqrt_area(spec.latent_w, PATCH_W, sqrt_area);
    let frame: Vec<[f64; 2]> = h_grid
        .iter()
        .flat_map(|&h| w_grid.iter().map(move |&w| [h, w]))
        .collect();

    let mut cumsum = 0.0;
    for k in 0..spec.latent_t {
        // Span start: origin + exclusive sequential cumsum, added last.
        let t = text_origin + cumsum;
        cumsum += span(k);
        let base = video.start + k * frame_rows;
        for (r, &[h, w]) in frame.iter().enumerate() {
            positions[base + r] = [t, h, w];
            tags[base + r] = ModalityTag::Video;
        }
    }

    for (block, anchor) in spec.keyframes.iter().enumerate() {
        let t = match anchor {
            First => text_origin,
            // The last frame's time, summed pairwise as numpy's `sum`.
            Last => text_origin + temporal_position_span(spec.latent_t) - FRAME_RESCALE,
        };
        let base = cond.start + block * frame_rows;
        for (r, &[h, w]) in frame.iter().enumerate() {
            positions[base + r] = [t, h, w];
            tags[base + r] = ModalityTag::Video;
        }
    }

    let w_anchor = [w_grid[0], w_grid[w_grid.len() - 1]];
    for (ch, &w) in w_anchor.iter().enumerate() {
        for i in 0..spec.audio_t {
            let row = audio.start + ch * spec.audio_t + i;
            positions[row] = [text_origin + to_f64(i), 0.0, w];
            tags[row] = ModalityTag::Audio;
        }
    }

    Ok(PackedPositions {
        positions,
        tags,
        segments: Segments {
            text,
            cond,
            audio,
            video,
            pad,
        },
        frame_grid: (ph, pw),
    })
}

/// `[S, ROPE_HALF_DIM]` row-major cos and sin, fp32.
#[derive(Clone, Debug, PartialEq)]
pub struct RopeTable {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

/// fp32 `theta^-(arange(0, 2n, 2) / 2n)`, as `rope_inv_freq` in the H3
/// exporter's `host_plan.py`.
#[must_use]
pub fn rope_inv_freq(theta: f32) -> [f32; INV_FREQ_LEN] {
    #[allow(clippy::cast_precision_loss, reason = "indices below 32")]
    std::array::from_fn(|k| {
        let exponent = (2 * k) as f32 / (2 * INV_FREQ_LEN) as f32;
        1.0 / theta.powf(exponent)
    })
}

/// Builds the cos/sin table from packed positions and the fp32 `inv_freq`.
/// The reference casts it to the activation dtype (bf16) before use; that
/// cast is the graph's.
#[must_use]
pub fn build_rope_table(positions: &[[f64; 3]], inv_freq: &[f32; INV_FREQ_LEN]) -> RopeTable {
    let mut cos = Vec::with_capacity(positions.len() * ROPE_HALF_DIM);
    let mut sin = Vec::with_capacity(positions.len() * ROPE_HALF_DIM);
    for pos in positions {
        for &p in pos {
            #[allow(
                clippy::cast_possible_truncation,
                reason = "the reference casts positions to fp32 before the product"
            )]
            let p = p as f32;
            for &f in inv_freq {
                // fp32 product as the reference; cos/sin evaluated in f64 and
                // rounded so the table is platform-independent.
                let theta = f64::from(p * f);
                #[allow(clippy::cast_possible_truncation, reason = "fp32 table")]
                {
                    cos.push(theta.cos() as f32);
                    sin.push(theta.sin() as f32);
                }
            }
        }
    }
    RopeTable { cos, sin }
}

fn span(k: usize) -> f64 {
    FRAME_RESCALE * FRAME_PER_TOKEN[k % T_GROUP]
}

#[allow(clippy::cast_precision_loss, reason = "row counts are far below 2^52")]
fn to_f64(n: usize) -> f64 {
    n as f64
}

/// `np.sum` of the latent spans. The last keyframe's anchor uses numpy's
/// pairwise sum, which differs from a sequential sum in the last ulp from 16
/// latents on.
fn temporal_position_span(latent_t: usize) -> f64 {
    let spans: Vec<f64> = (0..latent_t).map(span).collect();
    numpy_pairwise_sum(&spans)
}

/// numpy's `pairwise_sum` for contiguous f64 (8-way unrolled, block 128).
fn numpy_pairwise_sum(a: &[f64]) -> f64 {
    const BLOCK: usize = 128;
    let n = a.len();
    if n < 8 {
        a.iter().fold(0.0, |acc, &v| acc + v)
    } else if n <= BLOCK {
        let mut r = [0.0; 8];
        r.copy_from_slice(&a[..8]);
        let unrolled = n - n % 8;
        for chunk in a[8..unrolled].as_chunks::<8>().0 {
            for (acc, &v) in r.iter_mut().zip(chunk) {
                *acc += v;
            }
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &v in &a[unrolled..] {
            res += v;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        numpy_pairwise_sum(&a[..n2]) + numpy_pairwise_sum(&a[n2..])
    }
}

/// `np.linspace(left, right, dim // patch, endpoint=False) * INTERP` with
/// the axis normalized by `sqrt(latent_h * latent_w)`.
fn axis_from_sqrt_area(dim: usize, patch: usize, sqrt_area: f64) -> Vec<f64> {
    let ratio = to_f64(dim) / sqrt_area;
    let left = (1.0 - ratio) * 1.0 / 2.0;
    let right = left + ratio * 1.0;
    let n = dim / patch;
    let step = (right - left) / to_f64(n);
    (0..n).map(|k| (to_f64(k) * step + left) * INTERP).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairwise_sum_diverges_from_sequential_where_numpy_does() {
        let spans: Vec<f64> = (0..16).map(span).collect();
        let sequential: f64 = spans.iter().sum();
        assert_ne!(numpy_pairwise_sum(&spans).to_bits(), sequential.to_bits());
        let short: Vec<f64> = (0..7).map(span).collect();
        assert_eq!(
            numpy_pairwise_sum(&short).to_bits(),
            short.iter().sum::<f64>().to_bits()
        );
    }

    #[test]
    fn rejects_unsupported_keyframe_signatures() {
        let spec = PackedSpec {
            text_len: 1,
            latent_t: 2,
            latent_h: 2,
            latent_w: 2,
            audio_t: 1,
            keyframes: vec![KeyframeAnchor::Last, KeyframeAnchor::First],
            visual_text: Vec::new(),
        };
        assert!(matches!(
            build_packed_positions(&spec),
            Err(PackedError::KeyframeSignature(_))
        ));
    }
}
