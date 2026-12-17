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
//! Multi-axis rotary position embedding (M-RoPE) positions for Qwen3.5-class
//! models.
//!
//! When an image is spliced into the token stream, tokens after it must
//! advance by the image's own extent, not by its soft-token count. This
//! module computes the whole-prompt `[3, prompt_len]` position array (rows:
//! temporal, height, width) and the `rope_delta` every later token continues
//! from, as one forward scan that knows no model: text tokens take the running
//! position on every axis, each placeholder run takes the running position plus
//! its own [`RunPositions`], and the run then moves the running position by its
//! `advance`. A run's positions come from its item's preprocessing graph when
//! the graph returns them, and otherwise from its merged grid, laid out as
//! MAX's `get_rope_index` (`qwen3vl_moe/data_processing.py`) lays out a
//! `(1, h, w)` grid. The goldens cross-check the grid layout against that
//! reference on randomized prompts.
//!
//! Pure and engine-free: the input is the prompt length plus each item's
//! placeholder indices, which mach already located
//! (`media_ingest::scan_media_runs`). Two deliberate divergences from the
//! reference's per-step behavior:
//!
//! * The reference counts images by scanning for `vision_start_token_id` and
//!   inspecting the token after it; a placeholder run with no preceding
//!   `<|vision_start|>` is invisible to it and the whole sequence falls back
//!   to flat positions. Mach locates runs by soft-token id, so the two agree
//!   only when every run follows a `<|vision_start|>` marker — which Qwen's
//!   chat template always emits (`<|vision_start|><|image_pad|>…<|vision_end|>`).
//! * [`MRopePositions::position`] answers indices past the prompt with the
//!   flat continuation `idx + rope_delta` on all three axes, and prompt
//!   indices from the precomputed array — even on a preemption resume, where
//!   the reference's per-step fallback would hand flat positions to replayed
//!   prompt tokens behind an image. Positions must match what the tokens got
//!   originally, so the precomputed value is authoritative for every prompt
//!   index.
//!
//! A clip is one item with a placeholder run per temporal patch, a timestamp
//! label between them. The reference expands `video_grid_thw` into one
//! `(1, h, w)` row per temporal patch, so each run is laid out exactly like a
//! still and the temporal progression is carried by the timestamp text, not
//! by the position array.
//!
//! A gemma4-style per-FRAME video item is still a typed
//! [`MRopeError::VideoUnsupported`]: that family has no M-RoPE at all, so
//! nothing here knows how to lay one out, and rejecting beats a silently
//! mis-positioned frame.

use std::sync::Arc;

use crate::request::{MediaGrid, RequestImage};

/// The three M-RoPE axes: temporal, height, width.
pub const MROPE_AXES: usize = 3;

/// One placeholder run's positions, relative to the running text position
/// the run starts at, and how far the run moves that position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunPositions {
    /// Row-major `[MROPE_AXES, run_len]`.
    offsets: Vec<i64>,
    advance: i64,
}

impl RunPositions {
    /// Wraps a run's row-major `[MROPE_AXES, run_len]` offsets.
    ///
    /// # Panics
    /// When `offsets` does not hold a whole number of columns.
    #[must_use]
    pub fn new(offsets: Vec<i64>, advance: i64) -> Self {
        assert!(
            offsets.len().is_multiple_of(MROPE_AXES),
            "{} offsets are not {MROPE_AXES} axes of columns",
            offsets.len()
        );
        Self { offsets, advance }
    }

    /// The layout of a `(1, h, w)` grid in MERGED units: the temporal axis
    /// constant, row-major height and width offsets, and an advance of the
    /// grid's largest extent, which is what compresses the image to its grid
    /// footprint. Raw patch units here would silently double every spatial
    /// position.
    #[must_use]
    #[allow(
        clippy::cast_possible_wrap,
        reason = "merged grids are bounded by the patch budget"
    )]
    pub fn grid(merged_h: u32, merged_w: u32) -> Self {
        let (h, w) = (merged_h as usize, merged_w as usize);
        let mut offsets = vec![0; MROPE_AXES * h * w];
        for (slot, (i, j)) in (0..h).flat_map(|i| (0..w).map(move |j| (i, j))).enumerate() {
            offsets[h * w + slot] = i as i64;
            offsets[2 * h * w + slot] = j as i64;
        }
        Self {
            offsets,
            advance: i64::from(merged_h.max(merged_w)),
        }
    }

    /// Placeholder tokens the run covers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.offsets.len() / MROPE_AXES
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    fn offset(&self, axis: usize, column: usize) -> i64 {
        self.offsets[axis * self.len() + column]
    }
}

/// One placeholder run, in prompt order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlacedRun {
    /// Prompt index of the run's first placeholder token.
    pub start: usize,
    pub positions: RunPositions,
}

/// Why positions could not be computed. Every variant fails the request; a
/// wrong position array is silent output corruption, a rejection is not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MRopeError {
    /// An item's placeholders are not as many as its runs' positions, so
    /// the positions cannot be laid over them.
    RunLengthMismatch {
        index: usize,
        placeholders: usize,
        positions: usize,
    },
    /// A run starts before the previous run ended (runs must arrive in
    /// prompt order, disjoint) or extends past the prompt.
    RunOutOfBounds {
        index: usize,
        run_start: usize,
        run_len: usize,
        prompt_len: usize,
    },
    /// An item has a run with no placeholders, such as a grid with a zero
    /// dimension.
    EmptyRun { index: usize },
    /// The image carries neither positions nor a pixel grid (external
    /// embedding rows — `HostBytes` / `Pull` sources declare none).
    MissingGrid { index: usize },
    /// The media item is a sampled video frame; M-RoPE's per-frame temporal
    /// layout is unimplemented.
    VideoUnsupported { index: usize },
    /// An item's run is not contiguous in the prompt, so its start plus its
    /// length does not describe it.
    RunNotContiguous { index: usize, run: usize },
}

impl std::fmt::Display for MRopeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RunLengthMismatch {
                index,
                placeholders,
                positions,
            } => write!(
                f,
                "image {index}: {placeholders} placeholder token(s) but positions \
                 for {positions} — the prompt was spliced for different image \
                 dimensions",
            ),
            Self::RunOutOfBounds {
                index,
                run_start,
                run_len,
                prompt_len,
            } => write!(
                f,
                "run {index}: [{run_start}, {}) is out of order or past the \
                 {prompt_len}-token prompt",
                run_start + run_len,
            ),
            Self::EmptyRun { index } => {
                write!(f, "image {index}: a placeholder run is empty")
            }
            Self::MissingGrid { index } => write!(
                f,
                "image {index}: no pixel grid (external embedding source), so \
                 M-RoPE positions cannot be computed"
            ),
            Self::VideoUnsupported { index } => write!(
                f,
                "media item {index}: M-RoPE positions for video frames are not \
                 implemented"
            ),
            Self::RunNotContiguous { index, run } => {
                write!(
                    f,
                    "image {index}: run {run} is not contiguous in the prompt"
                )
            }
        }
    }
}

impl std::error::Error for MRopeError {}

/// Whole-prompt M-RoPE positions plus the flat-continuation delta. Computed
/// once per request at prefill admission (mirroring MAX's tokenizer-time
/// precompute) and sliced per step; wrapped in an [`Arc`] by the scheduler so
/// per-step copies are refcount bumps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MRopePositions {
    /// Row-major `[3, prompt_len]`: temporal, height, width.
    positions: Vec<i64>,
    prompt_len: usize,
    /// The running position after the prompt, less `prompt_len`: how far the
    /// runs advanced the position counter relative to a flat sequence. Every
    /// token past the prompt sits at `idx + rope_delta` on all three axes.
    rope_delta: i64,
}

impl MRopePositions {
    #[must_use]
    pub fn prompt_len(&self) -> usize {
        self.prompt_len
    }

    #[must_use]
    pub fn rope_delta(&self) -> i64 {
        self.rope_delta
    }

    /// Position of `axis` at logical token index `idx`. Prompt indices read
    /// the precomputed array; later indices continue flat at
    /// `idx + rope_delta` (all axes equal), which is what lets a decode step
    /// extend the corrected positions without recomputing them.
    ///
    /// # Panics
    /// If `axis >= MROPE_AXES`.
    #[must_use]
    #[allow(
        clippy::cast_possible_wrap,
        reason = "token indices are bounded by max_seq_len"
    )]
    pub fn position(&self, axis: usize, idx: usize) -> i64 {
        assert!(axis < MROPE_AXES, "M-RoPE has exactly {MROPE_AXES} axes");
        if idx < self.prompt_len {
            self.positions[axis * self.prompt_len + idx]
        } else {
            idx as i64 + self.rope_delta
        }
    }
}

/// The placeholder runs of `images`, in prompt order: each run's positions
/// from its item's preprocessing graph, or laid out from the item's merged
/// grid when the graph returned none. A clip's grid covers one temporal
/// patch, so it lays out each of its `t` runs.
///
/// # Errors
/// [`MRopeError::VideoUnsupported`] for a per-frame video item,
/// [`MRopeError::MissingGrid`] for one with neither positions nor a grid,
/// and the run checks of [`place_runs`].
pub fn image_runs(images: &[RequestImage]) -> Result<Vec<PlacedRun>, MRopeError> {
    let mut placed = Vec::with_capacity(images.len());
    for (index, img) in images.iter().enumerate() {
        let runs: Vec<RunPositions> = match (&img.positions, img.grid) {
            (_, MediaGrid::VideoFrame) => return Err(MRopeError::VideoUnsupported { index }),
            (Some(runs), _) => runs.to_vec(),
            (None, MediaGrid::Image { h, w }) => vec![RunPositions::grid(h, w)],
            (None, MediaGrid::VideoClip { t, h, w }) => {
                vec![RunPositions::grid(h, w); t as usize]
            }
            (None, MediaGrid::Unknown) => return Err(MRopeError::MissingGrid { index }),
        };
        placed.extend(place_runs(index, runs, &img.image_token_indices)?);
    }
    Ok(placed)
}

/// Lays item `index`'s `runs` over its placeholder `indices`, in order.
///
/// # Errors
/// [`MRopeError::EmptyRun`] for an item with no runs or an empty one,
/// [`MRopeError::RunLengthMismatch`] when the runs cover other than
/// `indices.len()` placeholders, and [`MRopeError::RunNotContiguous`] when a
/// run's indices are not consecutive: the timestamp label of a clip sits
/// BETWEEN runs, so a gap inside one means the indices were grouped wrongly.
pub fn place_runs(
    index: usize,
    runs: Vec<RunPositions>,
    indices: &[i32],
) -> Result<Vec<PlacedRun>, MRopeError> {
    let positions: usize = runs.iter().map(RunPositions::len).sum();
    if positions != indices.len() {
        return Err(MRopeError::RunLengthMismatch {
            index,
            placeholders: indices.len(),
            positions,
        });
    }
    let mut rest = indices;
    let mut placed = Vec::with_capacity(runs.len());
    for (run, positions) in runs.into_iter().enumerate() {
        let (chunk, tail) = rest.split_at(positions.len());
        rest = tail;
        let Some(&first) = chunk.first() else {
            return Err(MRopeError::EmptyRun { index });
        };
        // A negative index is not a prompt position; treat it the same as a
        // broken grouping rather than wrapping it into a huge `usize`.
        let start = usize::try_from(first)
            .ok()
            .filter(|_| chunk.windows(2).all(|pair| pair[1] == pair[0] + 1))
            .ok_or(MRopeError::RunNotContiguous { index, run })?;
        placed.push(PlacedRun { start, positions });
    }
    if placed.is_empty() {
        return Err(MRopeError::EmptyRun { index });
    }
    Ok(placed)
}

/// Computes the whole-prompt positions for `prompt_len` tokens with `runs`
/// spliced in, in prompt order.
///
/// # Errors
/// [`MRopeError::RunOutOfBounds`] for a run that overlaps the one before it
/// or extends past the prompt.
#[allow(
    clippy::cast_possible_wrap,
    reason = "positions are bounded by prompt length"
)]
pub fn compute_mrope_positions(
    prompt_len: usize,
    runs: &[PlacedRun],
) -> Result<MRopePositions, MRopeError> {
    let mut positions = vec![0i64; MROPE_AXES * prompt_len];
    let text = |positions: &mut [i64], from: usize, to: usize, running: i64| {
        for i in from..to {
            for axis in 0..MROPE_AXES {
                positions[axis * prompt_len + i] = running + (i - from) as i64;
            }
        }
        running + (to - from) as i64
    };
    let mut cursor = 0usize;
    let mut running = 0i64;
    for (index, run) in runs.iter().enumerate() {
        let run_len = run.positions.len();
        if run.start < cursor || run.start + run_len > prompt_len {
            return Err(MRopeError::RunOutOfBounds {
                index,
                run_start: run.start,
                run_len,
                prompt_len,
            });
        }
        running = text(&mut positions, cursor, run.start, running);
        for column in 0..run_len {
            for axis in 0..MROPE_AXES {
                positions[axis * prompt_len + run.start + column] =
                    running + run.positions.offset(axis, column);
            }
        }
        running += run.positions.advance;
        cursor = run.start + run_len;
    }
    running = text(&mut positions, cursor, prompt_len, running);
    Ok(MRopePositions {
        positions,
        prompt_len,
        rope_delta: running - prompt_len as i64,
    })
}

/// A per-row view of positions for batch assembly: `mrope` for a request with
/// images, `None` for text-only (flat positions, delta 0). Free function so
/// [`crate::ReadyBatch::fill_decoder_position_ids`] and tests share one
/// definition of the flat fallback.
#[must_use]
#[allow(
    clippy::cast_possible_wrap,
    reason = "token indices are bounded by max_seq_len"
)]
pub fn position_at(mrope: Option<&Arc<MRopePositions>>, axis: usize, idx: usize) -> i64 {
    match mrope {
        Some(m) => m.position(axis, idx),
        None => idx as i64,
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::cast_possible_wrap, reason = "test indices are tiny")]

    use smallvec::SmallVec;

    use super::*;
    use crate::request::EmbeddingSource;

    fn item(indices: impl IntoIterator<Item = i32>, grid: MediaGrid) -> RequestImage {
        let image_token_indices: SmallVec<[i32; 32]> = indices.into_iter().collect();
        RequestImage {
            content_key: 0,
            num_tokens: u32::try_from(image_token_indices.len()).expect("tiny"),
            image_token_indices,
            source: EmbeddingSource::HostBytes(Arc::from([])),
            grid,
            positions: None,
        }
    }

    fn image(run: std::ops::Range<i32>, h: u32, w: u32) -> RequestImage {
        item(run, MediaGrid::Image { h, w })
    }

    fn positions(prompt_len: usize, images: &[RequestImage]) -> Result<MRopePositions, MRopeError> {
        compute_mrope_positions(prompt_len, &image_runs(images)?)
    }

    fn axis(m: &MRopePositions, axis: usize, range: std::ops::Range<usize>) -> Vec<i64> {
        range.map(|i| m.position(axis, i)).collect()
    }

    /// Text-only: flat positions on all axes, delta 0.
    #[test]
    fn no_images_is_flat_with_zero_delta() {
        let m = positions(5, &[]).unwrap();
        for a in 0..MROPE_AXES {
            assert_eq!(axis(&m, a, 0..5), [0, 1, 2, 3, 4]);
        }
        assert_eq!(m.rope_delta(), 0);
        // Past-prompt continuation stays flat.
        assert_eq!(m.position(0, 7), 7);
    }

    /// The worked non-square example from the reference: text [5, vs], a
    /// 1x3 merged grid, then tail text resuming past max(h, w).
    #[test]
    fn non_square_grid_advances_axes_independently() {
        // Prompt: 2 text, 3 placeholders at [2, 5), 2 text.
        let m = positions(7, &[image(2..5, 1, 3)]).unwrap();
        // Grid: temporal and height constant 2, width 2..5; the tail resumes
        // at 2 + max(1, 3) = 5.
        assert_eq!(axis(&m, 0, 0..7), [0, 1, 2, 2, 2, 5, 6]);
        assert_eq!(axis(&m, 1, 0..7), [0, 1, 2, 2, 2, 5, 6]);
        assert_eq!(axis(&m, 2, 0..7), [0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(m.rope_delta(), 0);
    }

    /// A square image compresses the sequence: 4 placeholders cost only 2
    /// positions, so the delta goes negative and decode continues from it.
    #[test]
    fn square_grid_compresses_and_sets_negative_delta() {
        // Prompt: 1 text, 4 placeholders (2x2 merged), 1 text.
        let m = positions(6, &[image(1..5, 2, 2)]).unwrap();
        assert_eq!(axis(&m, 0, 1..6), [1, 1, 1, 1, 3]);
        assert_eq!(axis(&m, 1, 1..5), [1, 1, 2, 2]);
        assert_eq!(axis(&m, 2, 1..5), [1, 2, 1, 2]);
        assert_eq!(m.rope_delta(), -2);
        // Decode continuation: first generated token (idx 6) sits at 4.
        assert_eq!(m.position(0, 6), 4);
        assert_eq!(m.position(1, 6), 4);
    }

    /// A graph's positions need not be a grid's: each run takes the running
    /// position plus its own offsets, and moves it by its own advance.
    #[test]
    fn graph_positions_are_stitched_as_given() {
        let mut first = image(1..3, 1, 2);
        first.positions = Some(Arc::from([RunPositions::new(vec![0, 5, 1, 1, 2, 0], 9)]));
        let mut second = image(4..5, 1, 1);
        second.positions = Some(Arc::from([RunPositions::new(vec![3, 0, 0], -1)]));
        let m = positions(7, &[first, second]).unwrap();
        // Text 0; run at 1 + offsets; running 1 + 9 = 10 for the text at 3;
        // run at 11 + offsets; running 11 - 1 = 10 for the tail at 5 and 6.
        assert_eq!(axis(&m, 0, 0..7), [0, 1, 6, 10, 14, 10, 11]);
        assert_eq!(axis(&m, 1, 0..7), [0, 2, 2, 10, 11, 10, 11]);
        assert_eq!(axis(&m, 2, 0..7), [0, 3, 1, 10, 11, 10, 11]);
        assert_eq!(m.rope_delta(), 12 - 7);
    }

    #[test]
    fn a_run_whose_positions_do_not_cover_its_placeholders_is_refused() {
        assert_eq!(
            positions(10, &[image(0..5, 2, 2)]).unwrap_err(),
            MRopeError::RunLengthMismatch {
                index: 0,
                placeholders: 5,
                positions: 4,
            }
        );
        let mut img = image(0..4, 2, 2);
        img.positions = Some(Arc::from([RunPositions::grid(1, 3)]));
        assert_eq!(
            positions(10, &[img]).unwrap_err(),
            MRopeError::RunLengthMismatch {
                index: 0,
                placeholders: 4,
                positions: 3,
            }
        );
    }

    #[test]
    fn overlapping_or_out_of_prompt_runs_are_rejected() {
        // Second run starts inside the first.
        let err = positions(12, &[image(0..4, 2, 2), image(2..6, 2, 2)]).unwrap_err();
        assert!(matches!(err, MRopeError::RunOutOfBounds { index: 1, .. }));
        // Run extends past the prompt.
        let err = positions(3, &[image(0..4, 2, 2)]).unwrap_err();
        assert!(matches!(err, MRopeError::RunOutOfBounds { index: 0, .. }));
    }

    #[test]
    fn an_empty_run_is_rejected() {
        assert_eq!(
            positions(4, &[image(0..0, 0, 2)]).unwrap_err(),
            MRopeError::EmptyRun { index: 0 }
        );
        let clip = item([], MediaGrid::VideoClip { t: 0, h: 2, w: 2 });
        assert_eq!(
            positions(4, &[clip]).unwrap_err(),
            MRopeError::EmptyRun { index: 0 }
        );
    }

    #[test]
    fn items_without_a_layout_are_rejected() {
        let frame = item(0..4, MediaGrid::VideoFrame);
        assert_eq!(
            positions(4, &[frame]).unwrap_err(),
            MRopeError::VideoUnsupported { index: 0 }
        );
        let rows = item(0..4, MediaGrid::Unknown);
        assert_eq!(
            positions(4, &[rows]).unwrap_err(),
            MRopeError::MissingGrid { index: 0 }
        );
    }

    #[test]
    fn errors_render_actionable_messages() {
        let msg = MRopeError::RunLengthMismatch {
            index: 1,
            placeholders: 9,
            positions: 4,
        }
        .to_string();
        assert!(
            msg.contains("9 placeholder token(s)") && msg.contains("positions for 4"),
            "{msg}"
        );
        let msg = MRopeError::VideoUnsupported { index: 0 }.to_string();
        assert!(msg.contains("video"), "{msg}");
    }

    /// A clip's `t` runs are NOT adjacent in the prompt: a timestamp label
    /// sits between them, which is why its concatenated indices are split by
    /// run rather than treated as one long run.
    #[test]
    fn a_clip_lays_out_each_run_at_its_own_start() {
        // t=2, merged 2x2. Run 0 at 10..14, a 3-token label, run 1 at 17..21.
        let clip = item(
            [10, 11, 12, 13, 17, 18, 19, 20],
            MediaGrid::VideoClip { t: 2, h: 2, w: 2 },
        );
        let runs = image_runs(&[clip]).unwrap();
        assert_eq!(runs.iter().map(|r| r.start).collect::<Vec<_>>(), [10, 17]);
        assert!(runs.iter().all(|r| r.positions == RunPositions::grid(2, 2)));
    }

    /// The load-bearing equivalence: a clip run and a still image of the same
    /// merged grid produce IDENTICAL positions. This is what makes a temporal
    /// branch unnecessary — the temporal progression lives in the timestamp
    /// text between runs, not in the position array.
    #[test]
    fn a_clip_run_positions_exactly_like_an_image() {
        let clip = item(
            [10, 11, 12, 13, 17, 18, 19, 20],
            MediaGrid::VideoClip { t: 2, h: 2, w: 2 },
        );
        let from_clip = positions(40, &[clip]).unwrap();
        let from_images = positions(40, &[image(10..14, 2, 2), image(17..21, 2, 2)]).unwrap();
        assert_eq!(from_clip, from_images);
    }

    #[test]
    fn a_clip_grouped_wrongly_is_rejected() {
        let grid = MediaGrid::VideoClip { t: 2, h: 2, w: 2 };
        assert_eq!(
            positions(40, &[item([0, 1, 2, 3], grid)]).unwrap_err(),
            MRopeError::RunLengthMismatch {
                index: 0,
                placeholders: 4,
                positions: 8
            }
        );
        // A gap INSIDE a run means the indices were grouped wrongly; its start
        // plus its length would silently cover the wrong tokens.
        assert_eq!(
            positions(40, &[item([10, 11, 12, 30, 17, 18, 19, 20], grid)]).unwrap_err(),
            MRopeError::RunNotContiguous { index: 0, run: 0 }
        );
    }
}
