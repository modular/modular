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
//! MiniMax-H3 visual VAE decode: what the serving host computes around the
//! per-window `vae_decode` graph.
//!
//! One graph call decodes one temporal window of normalized latents: it
//! tiles the window, blends the tiles and the previous window's held frames,
//! and returns `[0, 1]` RGB. The host only plans: it splits the video into
//! windows ([`TemporalPlan`], [`WindowLayout`]) and builds the per-resolution
//! gather indices, blend ramps and rotary tables ([`TileStitch`]); it does
//! no per-pixel arithmetic. Every constant comes from the manifest's
//! [`VaeHostPlan`].

use std::ops::Range;

use crate::diffusion::VaeHostPlan;

/// Rotary position axes `(t, h, w)`.
pub const ROPE_AXES: usize = 3;

fn suffix_tokens(vae: &VaeHostPlan) -> usize {
    vae.suffix_tokens as usize
}

/// Tokens one decoder window attends over.
#[must_use]
fn sequence_len(vae: &VaeHostPlan, latent_t: usize, latent_h: usize, latent_w: usize) -> usize {
    latent_t * latent_h * latent_w + suffix_tokens(vae)
}

/// `(t, h, w)` position of every token in a window, latent tokens first,
/// then the suffix tokens at the origin. Each axis is length-normalized to
/// the cell centres of `[-1, 1]`: `2 * (i + 0.5) / n - 1`.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    reason = "small latent coordinates and rotary exponents"
)]
fn token_positions(
    vae: &VaeHostPlan,
    latent_t: usize,
    latent_h: usize,
    latent_w: usize,
) -> Vec<[f32; 3]> {
    let axis = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|i| 2.0 * ((i as f32 + 0.5) / n as f32) - 1.0)
            .collect()
    };
    let (ts, hs, ws) = (axis(latent_t), axis(latent_h), axis(latent_w));
    let mut out = Vec::with_capacity(sequence_len(vae, latent_t, latent_h, latent_w));
    for &t in &ts {
        for &h in &hs {
            for &w in &ws {
                out.push([t, h, w]);
            }
        }
    }
    out.extend(std::iter::repeat_n([0.0; 3], suffix_tokens(vae)));
    out
}

/// Per-axis rotary frequencies, `1 / rope_theta^(k / freqs_per_axis)` in
/// f32, the exporter's operation order.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    reason = "small latent coordinates and rotary exponents"
)]
fn rope_inv_freq(vae: &VaeHostPlan) -> Vec<f32> {
    let n = vae.rope_dim as usize / (2 * ROPE_AXES);
    (0..n)
        .map(|k| 1.0 / vae.rope_theta.powf(k as f32 / n as f32))
        .collect()
}

/// Rotary `cos`/`sin` tables, each `[positions.len(), rope_dim]` row-major.
///
/// Column `i` of the first half belongs to axis `i / freqs_per_axis` and
/// frequency `i % freqs_per_axis`; the second half repeats the first, so
/// head dim `i` rotates with `i + rope_dim / 2`. Angles carry a `2 * pi`
/// factor because positions are normalized to `[-1, 1]`.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    reason = "rotary tables store bounded sine and cosine values as f32"
)]
fn rope_tables(vae: &VaeHostPlan, positions: &[[f32; 3]]) -> (Vec<f32>, Vec<f32>) {
    let inv_freq = rope_inv_freq(vae);
    let half = ROPE_AXES * inv_freq.len();
    let mut cos = Vec::with_capacity(positions.len() * 2 * half);
    let mut sin = Vec::with_capacity(cos.capacity());
    for pos in positions {
        let row: Vec<f32> = (0..half)
            .map(|i| std::f32::consts::TAU * pos[i / inv_freq.len()] * inv_freq[i % inv_freq.len()])
            .collect();
        for _ in 0..2 {
            cos.extend(row.iter().map(|a| f64::from(*a).cos() as f32));
            sin.extend(row.iter().map(|a| f64::from(*a).sin() as f32));
        }
    }
    (cos, sin)
}

/// A run of one window's decoded frames placed next in the video.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FramePiece {
    pub clip: usize,
    pub frames: Range<usize>,
    /// Frames of an earlier window cross-faded into the first `blend` frames
    /// of `frames`: output `k < blend` is
    /// `prev[prev.len() - blend + k] * (1 - k / blend) + cur[k] * (k / blend)`.
    pub blend_with: Option<(usize, Range<usize>)>,
    pub blend: usize,
}

/// How a latent video of `latent_t` tokens decodes as overlapping windows
/// and stitches back (the reference `decode_temporal` without isolated
/// first or last frames, which the released config does not enable).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemporalPlan {
    /// Latent length after repeating the last token to fill the final window.
    pub padded_len: usize,
    /// Latent token range each window decodes; window `i` emits
    /// `len * temporal_stride` frames.
    pub clips: Vec<Range<usize>>,
    /// Concatenated in order, then cut to `output_frames`.
    pub pieces: Vec<FramePiece>,
    pub output_frames: usize,
}

impl TemporalPlan {
    /// # Errors
    /// A latent too short to fill one window.
    pub fn new(vae: &VaeHostPlan, latent_t: usize) -> Result<Self, String> {
        let clip_length = vae.clip_frames as usize;
        let token_drop = vae.token_drop as usize;
        let rt = vae.temporal_stride as usize;
        let chunk = clip_length.div_ceil(rt);
        let pre_pad = (rt - clip_length % rt) % rt;
        let token_overlap = (chunk - token_drop % chunk) % chunk;
        let frame_overlap = (token_overlap * rt).saturating_sub(pre_pad);
        let chunk_dec = chunk * rt;
        let split = 1 + usize::from(token_drop > 0);

        let pseudo = latent_t + token_drop;
        let pad_tokens = (chunk - pseudo % chunk) % chunk;
        let num_chunks =
            ((pseudo + pad_tokens) / chunk).saturating_sub(usize::from(token_drop > 0));
        if num_chunks == 0 {
            return Err(format!(
                "{latent_t} latent frames do not fill one {clip_length}-frame decode window"
            ));
        }
        let padded_len = latent_t + pad_tokens;

        let mut clips = Vec::with_capacity(num_chunks);
        let mut pieces = Vec::new();
        let mut held: Option<(usize, Range<usize>)> = None;
        for i in 0..num_chunks {
            let start = i * chunk;
            let tokens = start..(start + chunk + token_overlap).min(padded_len);
            let frames = tokens.len() * rt;
            clips.push(tokens);
            for j in 0..split {
                let begin = j * chunk_dec;
                let end = (begin + chunk_dec).min(frames);
                let range = (begin + pre_pad).min(end)..end;
                if j == 0 {
                    let blend_with = held.take();
                    let blend = blend_with.as_ref().map_or(0, |(_, prev)| {
                        frame_overlap.min(prev.len()).min(range.len())
                    });
                    pieces.push(FramePiece {
                        clip: i,
                        frames: range,
                        blend_with,
                        blend,
                    });
                } else {
                    held = Some((i, range));
                }
            }
        }
        if let Some((clip, frames)) = held {
            pieces.push(FramePiece {
                clip,
                frames,
                blend_with: None,
                blend: 0,
            });
        }

        let total: usize = pieces.iter().map(|p| p.frames.len()).sum();
        let intra_tail = clip_length % rt;
        let pad_frames: usize = (0..pad_tokens)
            .map(|k| {
                if intra_tail != 0 && (latent_t + k).is_multiple_of(chunk) {
                    intra_tail
                } else {
                    rt
                }
            })
            .sum();
        Ok(Self {
            padded_len,
            clips,
            pieces,
            output_frames: total - pad_frames,
        })
    }
}

/// Spatial tiles over one axis of `pixels` (height or width): tile starts
/// and the overlap after each tile but the last, all in pixels and
/// multiples of `spatial_stride`. A tile is decoded alone; tile `i + 1`
/// cross-fades linearly over `overlaps[i]` pixels into tile `i`, whose
/// trailing `overlaps[i]` pixels are then cut.
#[derive(Clone, Debug, PartialEq, Eq)]
struct TileAxis {
    starts: Vec<usize>,
    len: usize,
    overlaps: Vec<usize>,
}

impl TileAxis {
    #[must_use]
    fn new(vae: &VaeHostPlan, pixels: usize) -> Self {
        let tile = vae.tile_px as usize;
        let overlap_min = vae.tile_overlap_min_px as usize;
        let stride = vae.spatial_stride as usize;
        if tile >= pixels {
            return Self {
                starts: vec![0],
                len: pixels,
                overlaps: Vec::new(),
            };
        }
        let mut n = pixels.div_ceil(tile);
        let remaining = loop {
            let covered = tile * n;
            let needed = overlap_min * (n - 1) + pixels;
            if covered >= needed {
                break covered - needed;
            }
            n += 1;
        };
        let mut overlaps = vec![overlap_min; n - 1];
        for i in 0..remaining / stride {
            overlaps[i % (n - 1)] += stride;
        }
        let mut starts = vec![0];
        for o in &overlaps {
            starts.push(starts[starts.len() - 1] + tile - o);
        }
        Self {
            starts,
            len: tile,
            overlaps,
        }
    }
}

/// Where one window's decoded frames go: every window decodes `latents`
/// latent frames, emits frames `piece` (whose first `tail.len()` frames
/// cross-fade with the previous window's `tail`), and holds back `tail` for
/// the next window; the last window's `tail` closes the video.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowLayout {
    pub latents: usize,
    pub piece: Range<usize>,
    pub tail: Range<usize>,
}

impl WindowLayout {
    /// The layout every window of `plan` shares.
    ///
    /// # Errors
    /// The windows of `plan` differ in length or in how they stitch.
    pub fn from_plan(plan: &TemporalPlan) -> Result<Self, String> {
        let first = plan.pieces.first().ok_or("plan has no pieces")?;
        let last = plan.pieces.last().ok_or("plan has no pieces")?;
        let (piece, tail) = (first.frames.clone(), last.frames.clone());
        let latents = plan.clips[0].len();
        let n = plan.clips.len();
        let shared = plan.clips.iter().all(|c| c.len() == latents)
            && plan.pieces.len() == n + 1
            && plan.pieces[..n].iter().enumerate().all(|(i, p)| {
                let blend_with = (i > 0).then(|| (i - 1, tail.clone()));
                p.clip == i
                    && p.frames == piece
                    && p.blend_with == blend_with
                    && p.blend == if i > 0 { tail.len() } else { 0 }
            })
            && last.clip == n - 1
            && last.blend_with.is_none()
            && piece.end <= tail.start;
        if shared {
            Ok(Self {
                latents,
                piece,
                tail,
            })
        } else {
            Err(format!("windows do not share one layout: {plan:?}"))
        }
    }

    /// The layout of a `clip_frames`-latent video, the one the `vae_decode`
    /// graph is compiled for.
    ///
    /// # Errors
    /// `vae` does not plan one shared layout.
    pub fn new(vae: &VaeHostPlan) -> Result<Self, String> {
        Self::from_plan(&TemporalPlan::new(vae, vae.clip_frames as usize)?)
    }
}

/// Gather indices and blend weights of one spatial axis: tile `i`'s latent
/// cells, then per output pixel its own row on the undecimated canvas (tile
/// `i` at `i * tile_len`), its blend partner's row in the previous tile, and
/// the partner's weight complement.
struct AxisStitch {
    tiles: Vec<i64>,
    tile_cells: usize,
    own: Vec<i64>,
    partner: Vec<i64>,
    weight: Vec<f32>,
}

#[allow(
    clippy::cast_precision_loss,
    reason = "overlaps are a few hundred pixels"
)]
fn axis_stitch(vae: &VaeHostPlan, latents: usize) -> Result<AxisStitch, String> {
    let p = vae.spatial_stride as usize;
    let axis = TileAxis::new(vae, latents * p);
    let tile_cells = axis.len / p;
    let tiles = axis
        .starts
        .iter()
        .flat_map(|s| (0..tile_cells).map(move |k| to_i64(s / p + k)))
        .collect();
    let (mut own, mut partner, mut weight) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..axis.starts.len() {
        let head = if i == 0 { 0 } else { axis.overlaps[i - 1] };
        let kept = axis.len - axis.overlaps.get(i).copied().unwrap_or(0);
        for k in 0..kept {
            let row = i * axis.len + k;
            own.push(to_i64(row));
            if k < head {
                partner.push(to_i64(row - head));
                // A middle tile can keep fewer rows than its head overlap:
                // the ramp still spans the whole overlap, truncated.
                weight.push(k as f32 / head as f32);
            } else {
                partner.push(to_i64(row));
                weight.push(1.0);
            }
        }
    }
    if own.len() != latents * p {
        return Err(format!(
            "tiles of {latents} latents cover {} of {} pixels",
            own.len(),
            latents * p
        ));
    }
    Ok(AxisStitch {
        tiles,
        tile_cells,
        own,
        partner,
        weight,
    })
}

fn to_i64(n: usize) -> i64 {
    i64::try_from(n).expect("pixel index fits i64")
}

/// The per-resolution `vae_decode` inputs: each tile's latent rows/cols,
/// the window's rotary tables, and the spatial stitch gathers and ramps.
/// The Rust mirror of the exporter's `TileStitch`.
#[derive(Clone, Debug, PartialEq)]
pub struct TileStitch {
    /// `[tiles_y, tile_h]` row-major.
    pub tile_rows: Vec<i64>,
    pub tiles_y: usize,
    pub tile_h: usize,
    /// `[tiles_x, tile_w]` row-major.
    pub tile_cols: Vec<i64>,
    pub tiles_x: usize,
    pub tile_w: usize,
    /// `[sequence_len(window, tile_h, tile_w), rope_dim]` row-major.
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
    /// `[height]`: own row, the tile above's row, and the blend weight.
    pub row_c: Vec<i64>,
    pub row_u: Vec<i64>,
    pub wy: Vec<f32>,
    /// `[width]`: own column, the left tile's column, and the blend weight.
    pub col_c: Vec<i64>,
    pub col_l: Vec<i64>,
    pub wx: Vec<f32>,
}

impl TileStitch {
    /// Builds the inputs for `latent_h` x `latent_w` latent frames.
    ///
    /// # Errors
    /// The tiles do not cover an axis, or the windows share no layout.
    pub fn new(vae: &VaeHostPlan, latent_h: usize, latent_w: usize) -> Result<Self, String> {
        let rows = axis_stitch(vae, latent_h)?;
        let cols = axis_stitch(vae, latent_w)?;
        let window_latents = WindowLayout::new(vae)?.latents;
        let positions = token_positions(vae, window_latents, rows.tile_cells, cols.tile_cells);
        let (rope_cos, rope_sin) = rope_tables(vae, &positions);
        Ok(Self {
            tiles_y: rows.tiles.len() / rows.tile_cells,
            tile_h: rows.tile_cells,
            tile_rows: rows.tiles,
            tiles_x: cols.tiles.len() / cols.tile_cells,
            tile_w: cols.tile_cells,
            tile_cols: cols.tiles,
            rope_cos,
            rope_sin,
            row_c: rows.own,
            row_u: rows.partner,
            wy: rows.weight,
            col_c: cols.own,
            col_l: cols.partner,
            wx: cols.weight,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::minimax_h3_video_vae_config::{MiniMaxH3VideoVaeConfig, NUM_SUFFIX_TOKENS};

    const WRAPPER: &str = include_str!("../tests/testdata/minimax_h3_video_vae_config.json");
    const SOURCE: &str = include_str!("../tests/testdata/minimax_h3_video_vae_source_config.json");

    #[allow(
        clippy::cast_possible_truncation,
        reason = "released checkpoint theta fits f32"
    )]
    fn cfg() -> VaeHostPlan {
        let c = MiniMaxH3VideoVaeConfig::from_json_strs(WRAPPER, SOURCE).unwrap();
        VaeHostPlan {
            clip_frames: c.wrapper.vae_clip_length.try_into().unwrap(),
            token_drop: c.wrapper.vae_token_drop.try_into().unwrap(),
            temporal_stride: c.patch_size_t().try_into().unwrap(),
            spatial_stride: c.patch_size().try_into().unwrap(),
            tile_px: c.wrapper.vae_tile_size.try_into().unwrap(),
            tile_overlap_min_px: c.wrapper.vae_tile_overlap_min.try_into().unwrap(),
            rope_dim: c.rope_dim().try_into().unwrap(),
            rope_theta: c.source.vit_decoder_kwargs.rope_theta as f32,
            suffix_tokens: NUM_SUFFIX_TOKENS.try_into().unwrap(),
        }
    }

    #[test]
    #[allow(clippy::float_cmp)] // Positions are exact binary fractions.
    fn a_window_is_its_voxels_plus_five_suffix_tokens() {
        // One 17-frame clip window (7 latents with overlap) of a 256 px tile.
        assert_eq!(sequence_len(&cfg(), 7, 16, 16), 1797);
        let pos = token_positions(&cfg(), 2, 1, 4);
        assert_eq!(pos.len(), 8 + 5);
        assert_eq!(pos[0], [-0.5, 0.0, -0.75]);
        assert_eq!(pos[3], [-0.5, 0.0, 0.75]);
        assert_eq!(pos[4], [0.5, 0.0, -0.75]);
        assert!(pos[8..].iter().all(|p| *p == [0.0; 3]));
    }

    #[test]
    #[allow(clippy::float_cmp)] // The origin rotates by exactly zero.
    fn rope_is_three_axes_of_eight_frequencies_rotate_half() {
        let c = cfg();
        let inv = rope_inv_freq(&c);
        assert_eq!(inv.len(), 8);
        assert_eq!(inv[0], 1.0);
        assert!((inv[4] - 0.1).abs() < 1e-7, "100^(-1/2) = {}", inv[4]);
        let (cos, sin) = rope_tables(&c, &[[0.25, -0.5, 1.0], [0.0; 3]]);
        assert_eq!((cos.len(), sin.len()), (96, 96));
        let angle = |axis_pos: f32, k: usize| std::f32::consts::TAU * axis_pos * inv[k];
        for (i, (pos, k)) in [(0, (0.25, 0)), (9, (-0.5, 1)), (23, (1.0, 7))] {
            assert!((cos[i] - angle(pos, k).cos()).abs() < 1e-6, "cos {i}");
            assert!((sin[i] - angle(pos, k).sin()).abs() < 1e-6, "sin {i}");
            assert_eq!(cos[i], cos[i + 24]);
            assert_eq!(sin[i], sin[i + 24]);
        }
        // Suffix tokens sit at the origin: identity rotation.
        assert!(cos[48..].iter().all(|v| *v == 1.0));
        assert!(sin[48..].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn one_clip_of_seven_latents_is_twenty_two_frames() {
        let p = TemporalPlan::new(&cfg(), 7).unwrap();
        assert_eq!(p.padded_len, 7);
        assert_eq!(p.clips, vec![0..7usize; 1]);
        assert_eq!(
            p.pieces,
            [
                FramePiece {
                    clip: 0,
                    frames: 3..20,
                    blend_with: None,
                    blend: 0
                },
                FramePiece {
                    clip: 0,
                    frames: 23..28,
                    blend_with: None,
                    blend: 0
                },
            ]
        );
        assert_eq!(p.output_frames, 22);
    }

    #[test]
    fn fifteen_seconds_is_twenty_one_overlapping_clips() {
        // 362 frames = 17 * 21 + 5 at 24 fps, encoded to 5 * 21 + 2 latents.
        let p = TemporalPlan::new(&cfg(), 107).unwrap();
        assert_eq!(p.padded_len, 107);
        assert_eq!(p.clips.len(), 21);
        assert_eq!(p.clips[1], 5..12);
        assert_eq!(p.clips[20], 100..107);
        assert_eq!(
            p.pieces[1],
            FramePiece {
                clip: 1,
                frames: 3..20,
                blend_with: Some((0, 23..28)),
                blend: 5
            }
        );
        assert_eq!(p.output_frames, 362);
    }

    #[test]
    fn a_ragged_latent_pads_then_trims() {
        let p = TemporalPlan::new(&cfg(), 8).unwrap();
        assert_eq!(p.padded_len, 12);
        assert_eq!(p.clips, [0..7, 5..12]);
        // 39 stitched frames, less 4 + 4 + 1 + 4 for the four pad tokens.
        assert_eq!(p.output_frames, 26);
        assert!(TemporalPlan::new(&cfg(), 2).is_err());
    }

    #[test]
    fn tiles_follow_the_reference_split() {
        let c = cfg();
        assert_eq!(
            TileAxis::new(&c, 256),
            TileAxis {
                starts: vec![0],
                len: 256,
                overlaps: vec![]
            }
        );
        let t = TileAxis::new(&c, 768);
        assert_eq!(t.starts, [0, 160, 336, 512]);
        assert_eq!(t.overlaps, [96, 80, 80]);
        let t = TileAxis::new(&c, 1344);
        assert_eq!(t.starts, [0, 176, 352, 528, 704, 896, 1088]);
        assert_eq!(t.starts.last().unwrap() + t.len, 1344);
    }
}
