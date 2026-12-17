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
//! Media ingestion: raw encoded media bytes → per-request [`RequestImage`]s.
//!
//! Pure and GPU-free. The service layer converts wire `MediaItem`s into
//! [`MediaInput`]s (this crate deliberately does not depend on the proto
//! crate) and calls [`prepare_request_media`], which decodes and preprocesses
//! each item, locates its placeholder runs by scanning the prompt for the
//! model's image and video soft-token ids ([`MultimodalTokens`]), and cross-checks
//! the declared token count against the one computed from the decoded pixels.
//!
//! Media items claim runs in prompt order: an image claims one run, and a video
//! claims `frame_count` runs (one per sampled frame for gemma4, one per
//! temporal group for `qwen3_5` and MiniMax-M3), because a clip travels as a
//! single item carrying the whole container. So the invariant is that the runs
//! claimed by all items exactly equal the runs the prompt carries, with each
//! claimed run's modality matching its item's.
//!
//! What a clip becomes depends on the family's [`VideoPipeline`]: one engine
//! item per frame (gemma4), one for the whole clip (`qwen3_5`), or one per
//! encoder attention segment (MiniMax-M3).
//!
//! The wire `content_key` is verified, never trusted: each item's key must
//! equal the one recomputed from the item's own bytes and its layout hint's
//! tier, because the key names embedding-cache entries that outlive the
//! request (see [`MediaIngestError::ContentKeyMismatch`]).
//!
//! A layout hint (MiniMax-M3's per-item size hint, resolved by the router) is
//! refused up front for a profile that takes none and re-validated for one
//! that does, then passed to the image preprocessor, so the declared counts
//! are checked against the hinted layout.
//!
//! Every check is a whole-request failure: an invalid item rejects the
//! request rather than being silently dropped, because a media-blind prefill
//! would generate from placeholder tokens with no embeddings.

use std::{
    sync::{Arc, Mutex, PoisonError},
    time::{Duration, Instant},
};

use engine_telemetry::metrics::{
    EncoderPullOutcome, MediaImageFormat, MediaIngestErrorReason, record_media_encoder_pull,
    record_media_image_decode, record_media_image_prepare_time, record_media_video_prepare_time,
};
use multimodal::{
    Profile,
    minimax_m3::{self, HintError, LayoutHint, MediaKind, video::ClipError},
};
use smallvec::SmallVec;
use vision_preprocess::{
    M3ClipPlan, MiniMaxM3Preprocessor, PreprocessError, Preprocessor, QwenPreprocessor,
};

pub mod video_plan;

use crate::{
    VisionEmbeddingCache,
    model_registry::{ClipSpanTokens, MultimodalTokens},
    mrope::RunPositions,
    request::{EmbeddingSource, MediaGrid, RequestImage},
};

/// One image item, preprocessed into its family's encoder payload plus the
/// two facts the shared ingest checks need: the soft-token count (checked
/// against the router's declared count and the prompt run) and the
/// merged-unit grid (`h * w == num_soft_tokens`) that M-RoPE positions are
/// computed from at prefill admission.
pub struct PreparedImageItem {
    /// Family-typed encoder payload, ready for `RequestImage::source`.
    pub source: EmbeddingSource,
    /// Placeholder tokens the image expands to (merged units).
    pub num_soft_tokens: usize,
    /// `(h, w)` in MERGED units — never the raw patch grid, whose use here
    /// would be a silent factor-of-`merge` M-RoPE position error.
    pub merged_grid: (u32, u32),
    /// The image's M-RoPE positions, from its preprocessing graph; `None` lays
    /// them out from `merged_grid`.
    pub positions: Option<RunPositions>,
    /// Time the image codec alone took, carried up from the preprocessor so
    /// the per-format decode counters can be emitted here rather than
    /// dragging a telemetry dependency into `vision-preprocess`.
    pub decode_time: Duration,
}

/// Per-family image preprocessing behind the shared ingest checks
/// (content-key verification, declared-vs-computed token count, run-length
/// match, grid population). One implementation per vision family; the bound
/// implementation must match the engine's encoder family, since the payload
/// variant it produces is what the executor's encoder consumes.
pub trait ImageItemPreprocessor: Send + Sync {
    /// Decodes and preprocesses one encoded image into its family payload,
    /// laid out under `hint`. Ingest has already refused a hint the served
    /// profile does not take, so a family without hints only ever sees
    /// [`LayoutHint::NONE`].
    ///
    /// # Errors
    /// Any [`PreprocessError`] from decode, layout, or resize; ingest wraps
    /// it as [`MediaIngestError::Preprocess`].
    fn prepare_image(
        &self,
        bytes: &[u8],
        hint: LayoutHint,
    ) -> Result<PreparedImageItem, PreprocessError>;
}

impl ImageItemPreprocessor for Preprocessor {
    fn prepare_image(
        &self,
        bytes: &[u8],
        hint: LayoutHint,
    ) -> Result<PreparedImageItem, PreprocessError> {
        let (pre, decode_time) = self.preprocess(bytes, hint.max_long_side_pixel())?;
        Ok(PreparedImageItem {
            num_soft_tokens: pre.num_soft_tokens,
            merged_grid: (pre.merged_grid_h, pre.merged_grid_w),
            positions: None,
            decode_time,
            source: EmbeddingSource::Patches(Arc::new(pre)),
        })
    }
}

/// MiniMax-M3 images, laid out at the hint's long side (the profile default
/// without one). The encoder packs items into launches itself, so ingest
/// hands over one item's rows unpacked.
impl ImageItemPreprocessor for MiniMaxM3Preprocessor {
    fn prepare_image(
        &self,
        bytes: &[u8],
        hint: LayoutHint,
    ) -> Result<PreparedImageItem, PreprocessError> {
        let (inputs, decode_time) = self.preprocess(bytes, hint.max_long_side_pixel())?;
        Ok(PreparedImageItem {
            num_soft_tokens: inputs.num_soft_tokens,
            merged_grid: inputs.merged_grid(),
            positions: None,
            decode_time,
            source: EmbeddingSource::MiniMaxPatches(Arc::new(inputs)),
        })
    }
}

/// Qwen3.5 image pipeline: preprocess then pack each image into its own
/// single-launch [`vision_preprocess::QwenVisionInputs`], so the CPU-heavy
/// bilinear/position tables are built on the media pool, not the executor
/// thread. Carries `merge_size` because the merged grid is derived here and
/// `QwenPreprocessor` does not expose its bound geometry.
pub struct QwenImagePreprocessor {
    preproc: QwenPreprocessor,
    merge_size: u32,
}

impl QwenImagePreprocessor {
    /// Binds the pipeline; `merge_size` must be the same value the
    /// preprocessor's config carries (`QwenPreprocessor::new` already
    /// validated it against the profile).
    #[must_use]
    pub fn new(preproc: QwenPreprocessor, merge_size: u32) -> Self {
        assert!(merge_size > 0, "merge_size must be positive");
        Self {
            preproc,
            merge_size,
        }
    }
}

/// One whole clip, preprocessed: its embedding rows plus the geometry the
/// prompt's placeholder runs must match.
pub struct PreparedClipItem {
    /// The clip's embedding rows, as ONE vision item, though the tower
    /// attends within each temporal patch.
    pub source: EmbeddingSource,
    /// Temporal patches, which is how many placeholder RUNS the prompt
    /// carries for this clip (not how many frames were sampled).
    pub grid_t: u32,
    /// One temporal patch's grid in MERGED units, so a run is
    /// `merged_grid.0 * merged_grid.1` placeholders.
    pub merged_grid: (u32, u32),
    /// Soft tokens across the whole clip: `grid_t * merged_h * merged_w`.
    pub num_soft_tokens: usize,
    /// Each run's M-RoPE positions, from the clip's preprocessing graph;
    /// `None` lays them out from `merged_grid`.
    pub positions: Option<Arc<[RunPositions]>>,
}

/// Preprocesses a whole video clip for a family whose video config is
/// per-clip ([`multimodal::VideoLayoutMode::PerClip`]).
///
/// Distinct from [`ImageItemPreprocessor`] because the SHAPE differs, not just
/// the parameters: a clip is one item claiming `grid_t` runs, where a gemma4
/// clip is `frame_count` independent items claiming one run each.
pub trait ClipItemPreprocessor: Send + Sync {
    /// Decodes and preprocesses one clip from its encoded bytes.
    ///
    /// # Errors
    ///
    /// [`PreprocessError`] for a byte-cap, container, codec, decode or layout
    /// rejection.
    fn prepare_clip(&self, bytes: &[u8]) -> Result<PreparedClipItem, PreprocessError>;

    /// Preprocesses a clip of `num_frames` blank frames of `width` x
    /// `height` as [`Self::prepare_clip`] does once it has decoded a
    /// container's frames: the item the memory ledger's vision warmup
    /// encodes. The default cannot build one, and the warmup then measures
    /// no clip.
    ///
    /// # Errors
    ///
    /// [`PreprocessError`] for a layout rejection, or
    /// [`PreprocessError::UnsupportedFormat`] from the default.
    fn prepare_blank_clip(
        &self,
        num_frames: u32,
        width: u32,
        height: u32,
    ) -> Result<PreparedClipItem, PreprocessError> {
        let _ = (num_frames, width, height);
        Err(PreprocessError::UnsupportedFormat)
    }
}

/// Qwen3.5 clip pipeline: whole-clip preprocess then pack into one launch's
/// [`vision_preprocess::QwenVisionInputs`], mirroring
/// [`QwenImagePreprocessor`] but bound to the model's per-clip VIDEO config.
pub struct QwenClipPreprocessor {
    preproc: QwenPreprocessor,
    merge_size: u32,
}

impl QwenClipPreprocessor {
    /// Binds the pipeline. `preproc` must have been built with
    /// [`QwenPreprocessor::new_video`], which already validated that the
    /// profile's video config is a whole-clip one.
    #[must_use]
    pub fn new(preproc: QwenPreprocessor, merge_size: u32) -> Self {
        assert!(merge_size > 0, "merge_size must be positive");
        Self {
            preproc,
            merge_size,
        }
    }
}

impl ClipItemPreprocessor for QwenClipPreprocessor {
    fn prepare_clip(&self, bytes: &[u8]) -> Result<PreparedClipItem, PreprocessError> {
        self.pack_clip(&self.preproc.preprocess_video_clip(bytes)?)
    }

    fn prepare_blank_clip(
        &self,
        num_frames: u32,
        width: u32,
        height: u32,
    ) -> Result<PreparedClipItem, PreprocessError> {
        self.pack_clip(
            &self
                .preproc
                .preprocess_blank_clip(num_frames, width, height)?,
        )
    }
}

impl QwenClipPreprocessor {
    /// One preprocessed clip as its single-launch item.
    fn pack_clip(
        &self,
        pre: &vision_preprocess::QwenPreprocessedImage,
    ) -> Result<PreparedClipItem, PreprocessError> {
        // As on the image path, a non-merge-multiple grid would
        // truncate-divide into a wrong merged grid, and M-RoPE positions are
        // computed from it — so reject rather than debug-assert.
        if !pre.grid_h.is_multiple_of(self.merge_size)
            || !pre.grid_w.is_multiple_of(self.merge_size)
        {
            return Err(PreprocessError::Layout(format!(
                "qwen clip patch grid {}x{} is not a multiple of merge_size {}",
                pre.grid_w, pre.grid_h, self.merge_size,
            )));
        }
        let merged = (pre.grid_h / self.merge_size, pre.grid_w / self.merge_size);
        let num_soft_tokens = pre.num_soft_tokens;
        let grid_t = pre.grid_t;
        let inputs = self.preproc.pack(std::slice::from_ref(pre))?;
        Ok(PreparedClipItem {
            source: EmbeddingSource::QwenPatches(Arc::new(inputs)),
            grid_t,
            merged_grid: merged,
            num_soft_tokens,
            positions: None,
        })
    }
}

/// Preprocesses a clip's sampled frames as one engine item each, for a
/// family whose video config lays frames out on their own
/// ([`multimodal::VideoLayoutMode::PerFrame`]).
pub trait FrameItemPreprocessor: Send + Sync {
    /// Plans a pulled gemma4 clip without decoding pixels.
    ///
    /// # Errors
    /// Returns an unsupported error for pipelines without this contract.
    fn plan_frames(
        &self,
        _bytes: &[u8],
    ) -> Result<vision_preprocess::FrameClipPlan, PreprocessError> {
        Err(PreprocessError::UnsupportedFormat)
    }

    /// Prepares the exact frames selected by the header plan.
    ///
    /// # Errors
    /// Returns a decode error or an unsupported pipeline error.
    fn prepare_planned_frames(
        &self,
        _bytes: &[u8],
        _plan: &vision_preprocess::FrameClipPlan,
    ) -> Result<Vec<(usize, PreparedImageItem)>, PreprocessError> {
        Err(PreprocessError::UnsupportedFormat)
    }

    /// Decodes and preprocesses `num_frames` uniformly sampled frames of one
    /// clip (the profile's default when 0), in presentation order: each
    /// frame's sample-table index and its item.
    ///
    /// # Errors
    ///
    /// [`PreprocessError`] for a byte-cap, container, codec, decode or layout
    /// rejection.
    fn prepare_frames(
        &self,
        bytes: &[u8],
        num_frames: usize,
    ) -> Result<Vec<(usize, PreparedImageItem)>, PreprocessError>;

    /// How many items [`prepare_frames`](Self::prepare_frames) will return for
    /// this clip, when the family knows it from the container header alone.
    /// Ingest checks it against the prompt's runs before decoding a frame, so
    /// a router that disagrees about the layout fails fast. `None` for a
    /// family whose count follows the request's `num_frames` instead.
    ///
    /// # Errors
    ///
    /// [`PreprocessError`] for a container the header read refuses.
    fn planned_runs(&self, _bytes: &[u8]) -> Result<Option<usize>, PreprocessError> {
        Ok(None)
    }
}

/// gemma4 frames: each is an image laid out under the video config.
impl FrameItemPreprocessor for Preprocessor {
    fn plan_frames(
        &self,
        bytes: &[u8],
    ) -> Result<vision_preprocess::FrameClipPlan, PreprocessError> {
        self.plan_video(bytes, multimodal::DEFAULT_NUM_FRAMES)
    }

    fn prepare_planned_frames(
        &self,
        bytes: &[u8],
        plan: &vision_preprocess::FrameClipPlan,
    ) -> Result<Vec<(usize, PreparedImageItem)>, PreprocessError> {
        Ok(self
            .prepare_video(bytes, plan)?
            .into_iter()
            .map(|frame| {
                let pre = frame.image;
                (
                    frame.source_index,
                    PreparedImageItem {
                        num_soft_tokens: pre.num_soft_tokens,
                        merged_grid: (pre.merged_grid_h, pre.merged_grid_w),
                        positions: None,
                        decode_time: Duration::ZERO,
                        source: EmbeddingSource::Patches(Arc::new(pre)),
                    },
                )
            })
            .collect())
    }

    fn prepare_frames(
        &self,
        bytes: &[u8],
        num_frames: usize,
    ) -> Result<Vec<(usize, PreparedImageItem)>, PreprocessError> {
        Ok(self
            .preprocess_video(bytes, num_frames)?
            .into_iter()
            .map(|frame| {
                let pre = frame.image;
                let item = PreparedImageItem {
                    num_soft_tokens: pre.num_soft_tokens,
                    merged_grid: (pre.merged_grid_h, pre.merged_grid_w),
                    positions: None,
                    decode_time: Duration::ZERO,
                    source: EmbeddingSource::Patches(Arc::new(pre)),
                };
                (frame.source_index, item)
            })
            .collect())
    }
}

/// Lays a clip out and preprocesses it as one engine item per encoder
/// attention segment, for a family whose video config is segmented
/// ([`multimodal::VideoLayoutMode::PerSegmentedClip`]).
pub trait SegmentedClipPreprocessor: Send + Sync {
    /// Lays a clip out from its container header at `hint`, without
    /// decoding a frame.
    ///
    /// # Errors
    ///
    /// [`PreprocessError`] for a byte-cap, container, codec, timing or
    /// layout rejection.
    fn plan_clip(&self, bytes: &[u8], hint: &LayoutHint) -> Result<M3ClipPlan, PreprocessError>;

    /// Decodes the planned clip and returns each segment's encoder inputs
    /// and their embedding rows, in segment order.
    ///
    /// # Errors
    ///
    /// [`PreprocessError`] for a decode or layout failure.
    fn prepare_segments(
        &self,
        bytes: &[u8],
        plan: &M3ClipPlan,
    ) -> Result<Vec<(EmbeddingSource, usize)>, PreprocessError>;
}

impl SegmentedClipPreprocessor for MiniMaxM3Preprocessor {
    fn plan_clip(&self, bytes: &[u8], hint: &LayoutHint) -> Result<M3ClipPlan, PreprocessError> {
        Self::plan_clip(self, bytes, hint)
    }

    fn prepare_segments(
        &self,
        bytes: &[u8],
        plan: &M3ClipPlan,
    ) -> Result<Vec<(EmbeddingSource, usize)>, PreprocessError> {
        Ok(self
            .preprocess_clip(bytes, plan)?
            .into_iter()
            .map(|inputs| {
                let rows = inputs.num_soft_tokens;
                (EmbeddingSource::MiniMaxPatches(Arc::new(inputs)), rows)
            })
            .collect())
    }
}

/// How the served family lays out and preprocesses a video item. The shapes
/// differ, not just the parameters, so each is its own arm.
#[derive(Clone, Copy)]
pub enum VideoPipeline<'a> {
    /// The family serves no video: a video item is
    /// [`MediaIngestError::VideoUnsupported`].
    None,
    /// One engine item per sampled frame, each claiming one run (gemma4).
    PerFrame(&'a dyn FrameItemPreprocessor),
    /// One engine item for the whole clip, claiming its `grid_t` runs
    /// (`qwen3_5`).
    PerClip(&'a dyn ClipItemPreprocessor),
    /// One engine item per encoder attention segment, each claiming its
    /// segment's runs (MiniMax-M3).
    PerSegmentedClip(&'a dyn SegmentedClipPreprocessor),
}

/// The disaggregated video contract supported by this profile and pipeline.
#[must_use]
pub fn video_contract(profile: &multimodal::Profile, pipeline: VideoPipeline<'_>) -> u32 {
    use multimodal::VideoLayoutMode;
    let Some(config) = profile.video() else {
        return 0;
    };
    u32::from(matches!(
        (profile.name(), config.video_layout_mode(), pipeline),
        (
            "gemma4",
            VideoLayoutMode::PerFrame,
            VideoPipeline::PerFrame(_)
        ) | (
            "minimax-m3",
            VideoLayoutMode::PerSegmentedClip { .. },
            VideoPipeline::PerSegmentedClip(_)
        )
    ))
}

/// A video pipeline: a family's Rust preprocessor, or a pipeline artifact's
/// `vision_preprocess` graphs.
pub trait VideoItemPreprocessor: Send + Sync {
    /// The pipeline, in the shape the served profile lays clips out in.
    fn pipeline(&self) -> VideoPipeline<'_>;
}

impl VideoItemPreprocessor for Preprocessor {
    fn pipeline(&self) -> VideoPipeline<'_> {
        VideoPipeline::PerFrame(self)
    }
}

impl VideoItemPreprocessor for QwenClipPreprocessor {
    fn pipeline(&self) -> VideoPipeline<'_> {
        VideoPipeline::PerClip(self)
    }
}

impl VideoItemPreprocessor for MiniMaxM3Preprocessor {
    fn pipeline(&self) -> VideoPipeline<'_> {
        if self.serves_video() {
            VideoPipeline::PerSegmentedClip(self)
        } else {
            VideoPipeline::None
        }
    }
}

impl ImageItemPreprocessor for QwenImagePreprocessor {
    // qwen3_5 sizes every image by its area budget, and its profile takes no
    // hint, so ingest never passes one.
    fn prepare_image(
        &self,
        bytes: &[u8],
        _hint: LayoutHint,
    ) -> Result<PreparedImageItem, PreprocessError> {
        let (pre, decode_time) = self.preproc.preprocess(bytes)?;
        // The layout only emits merge-multiple grids; a remainder here would
        // silently truncate-divide into a wrong merged grid downstream (M-RoPE
        // positions are computed from it), so this is a real reject rather
        // than a debug-only assertion.
        if !pre.grid_h.is_multiple_of(self.merge_size)
            || !pre.grid_w.is_multiple_of(self.merge_size)
        {
            return Err(PreprocessError::Layout(format!(
                "qwen patch grid {}x{} is not a multiple of merge_size {}",
                pre.grid_w, pre.grid_h, self.merge_size,
            )));
        }
        let merged = (pre.grid_h / self.merge_size, pre.grid_w / self.merge_size);
        let num_soft_tokens = pre.num_soft_tokens;
        let inputs = self.preproc.pack(std::slice::from_ref(&pre))?;
        Ok(PreparedImageItem {
            source: EmbeddingSource::QwenPatches(Arc::new(inputs)),
            num_soft_tokens,
            merged_grid: merged,
            positions: None,
            decode_time,
        })
    }
}

/// Media modality of one [`MediaInput`]. Mirrors the wire enum minus its
/// unspecified value, which the service rejects before converting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaModality {
    /// A single still image.
    Image,
    /// A video: one item carrying the whole container's encoded bytes, which
    /// claims `frame_count` placeholder runs.
    Video,
}

/// One media item as accepted at the service boundary: raw encoded bytes
/// plus the router's declared token count, content key and layout hint.
#[derive(Clone, Debug)]
pub struct MediaInput {
    /// What the bytes encode.
    pub modality: MediaModality,
    /// Raw encoded media bytes (e.g. the original JPEG/PNG). `Arc` so the
    /// input can move to a preprocess worker without copying the payload.
    pub bytes: Arc<[u8]>,
    /// Soft-token count the router computed from the item's header
    /// dimensions; checked against the count computed from decoded pixels.
    /// PER RUN for a video, which is well defined because every frame is
    /// resized to one target.
    pub declared_token_count: u32,
    /// Content key shared with the router (keys the embedding cache and the
    /// KV page-hash override): `content_key(bytes, tier)`, where the tier is
    /// [`LayoutHint::content_key_tier`] of [`Self::layout_hint`], so `0`
    /// without a hint.
    pub content_key: i64,
    /// How many placeholder runs this item owns: 1 for an image (0 is also
    /// accepted, since a pre-`frame_count` router never set it), and for a
    /// video the sampled frame count (gemma4) or temporal group count
    /// (`qwen3_5`, MiniMax-M3).
    pub frame_count: u32,
    /// The router's resolved size hint; [`LayoutHint::NONE`] for the default
    /// layout, including a wire hint with no field set.
    pub layout_hint: LayoutHint,
    /// The router's `(width, height)` for an image sent without its bytes,
    /// which ingest lays the pulled rows out with; `None` for an item that
    /// carries its bytes, whose header is read instead.
    pub dimensions: Option<(u32, u32)>,
    /// Independently cached parts of a pulled video, in prompt order.
    pub encoder_parts: Vec<PulledVideoPart>,
}

/// A video part declared by the router and filled by the pull transport.
#[derive(Clone, Debug)]
pub struct PulledVideoPart {
    /// Segment ordinal or source frame index.
    pub part_id: u32,
    /// Shared frame content key.
    pub content_key: i64,
    /// Declared embedding rows, verified against the engine layout.
    pub rows: u32,
    /// Optional leased transport handle.
    pub handle: Vec<u8>,
    /// Rows after a successful pull.
    pub embedding: Option<ExternalEmbedding>,
}

impl MediaInput {
    /// Whether this item has no bytes and must use pulled embedding rows.
    /// Images and video parts lay out from [`Self::dimensions`].
    #[must_use]
    pub fn is_pulled_only(&self) -> bool {
        self.bytes.is_empty() && self.dimensions.is_some()
    }

    /// The image's `(width, height)`: the router's for an item sent without
    /// its bytes, else read from the bytes' header.
    ///
    /// # Errors
    ///
    /// The header read's, mapped onto the preprocess error ingest reports.
    pub fn image_dimensions(&self) -> Result<(u32, u32), PreprocessError> {
        if let (true, Some(dimensions)) = (self.bytes.is_empty(), self.dimensions) {
            return Ok(dimensions);
        }
        multimodal::image_dimensions(&self.bytes).map_err(|e| match e {
            multimodal::DecodeError::Unsupported => PreprocessError::UnsupportedFormat,
            other => PreprocessError::Decode(other.to_string()),
        })
    }
}

impl MediaModality {
    /// The modality as the hint rules name it: images and video frames have
    /// different defaults and fields.
    fn hint_kind(self) -> MediaKind {
        match self {
            Self::Image => MediaKind::Image,
            Self::Video => MediaKind::Video,
        }
    }
}

/// Which modality a scanned placeholder run belongs to. A video frame's pooled
/// budget differs from a still image's, so the two soft-token ids are distinct
/// and a run of one must never be consumed as a run of the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunKind {
    /// A run of the image modality's soft-token id.
    Image,
    /// A run of the video modality's soft-token id.
    Video,
}

/// One placeholder run found in the prompt: which modality it is for, and the
/// prompt-relative absolute indices of its tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaRun {
    /// Modality the run's soft-token id belongs to.
    pub kind: RunKind,
    /// Prompt-relative absolute token indices (the shape
    /// `RequestImage::image_token_indices` wants).
    pub indices: SmallVec<[i32; 32]>,
}

/// Result of [`prepare_request_media`]: the request's images, ready to attach
/// to `Request::images`, plus the media content keys (in attachment order)
/// for `Request::media_content_keys`.
// No `Eq`: `images` holds `RequestImage`, which cannot derive it either (see
// the comment on `EmbeddingSource`).
#[allow(clippy::derive_partial_eq_without_eq)]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PreparedMedia {
    /// Prepared vision items in prompt order, carrying encoder inputs or
    /// cached host embeddings.
    pub images: SmallVec<[RequestImage; 2]>,
    /// Content keys of all media items, in attachment order.
    pub content_keys: SmallVec<[i64; 4]>,
}

/// Why media ingestion rejected a request. Every variant is a per-request
/// client error (`INVALID_ARGUMENT` at the service boundary); the index
/// names the offending media item so the caller can fix its payload.
#[derive(Debug)]
pub enum MediaIngestError {
    /// The prompt's placeholder-run count disagrees with the number of runs the
    /// request's media items claim — one per image, `frame_count` per video.
    /// Covers both a media-bearing request with no placeholders and a
    /// placeholder-bearing prompt with missing media.
    RunCountMismatch {
        /// Placeholder runs found in the prompt.
        runs: usize,
        /// Runs claimed by the request's media items.
        claimed: usize,
    },
    /// A media item's modality disagrees with the modality of the placeholder
    /// run it would consume — the prompt was spliced with image placeholders
    /// for a video payload, or vice versa.
    RunKindMismatch {
        /// Index of the failing item.
        index: usize,
        /// Modality the item expected to consume.
        expected: RunKind,
        /// Modality the prompt's run actually carries.
        found: RunKind,
    },
    /// The engine's own decoder produced a different number of temporal
    /// units than the item's placeholder runs claim — a clip whose `grid_t`
    /// disagrees, or a demuxer that sampled a different frame count. Unlike
    /// [`Self::RunCountMismatch`] this is a fact about the media the engine
    /// decoded rather than about how the router spliced the prompt, so it
    /// earns a `reason` of its own: a frame-sampler change that fails every
    /// video request has to move a media counter, not just `invalid_media`.
    FrameCountMismatch {
        /// Index of the failing item.
        index: usize,
        /// Placeholder runs the item claims.
        runs: usize,
        /// Temporal units the decoder produced.
        produced: usize,
    },
    /// A video item declared `frame_count` 0. A video owns one run per sampled
    /// frame, so zero frames cannot be reconciled against the prompt.
    VideoFrameCountInvalid {
        /// Index of the video item.
        index: usize,
    },
    /// A video item arrived for a model whose family declares no video
    /// soft-token id, so there is no placeholder id to scan for.
    VideoNotServed {
        /// Index of the video item.
        index: usize,
    },
    /// A video item arrived but no video preprocessor is bound — the served
    /// profile carries no video config, so its frames cannot be laid out.
    VideoUnsupported {
        /// Index of the video item.
        index: usize,
    },
    /// An item carried a layout hint, but the served profile lays every item
    /// out one way (gemma4, `qwen3_5`). The router sends hints only for a
    /// family that takes them, so a hint here means router and engine
    /// disagree about the served model; ignoring it would hide that drift.
    LayoutHintNotServed {
        /// Index of the hinted item.
        index: usize,
    },
    /// An item's layout hint is outside what the router's resolution
    /// produces: a long side that is not a multiple of 28 in `[150, 3584]`,
    /// an fps outside `[0.2, 5]`, or an fps on an image.
    InvalidLayoutHint {
        /// Index of the hinted item.
        index: usize,
        /// The rule the hint broke.
        source: HintError,
    },
    /// The wire-supplied `content_key` disagrees with the key the engine
    /// computes from the item's own bytes. The key names an entry in the
    /// embedding cache that outlives this request, so a forged or stale key
    /// could serve one client's embeddings for another client's pixels; the
    /// engine holds the bytes, so it never has to trust the wire value.
    ContentKeyMismatch {
        /// Index of the failing item.
        index: usize,
        /// Key the request declared.
        declared: i64,
        /// Key computed from the item's bytes.
        computed: i64,
    },
    /// The item's bytes could not be decoded / preprocessed.
    Preprocess {
        /// Index of the failing item.
        index: usize,
        /// The underlying preprocess failure.
        source: PreprocessError,
    },
    /// The token count computed from the decoded pixels disagrees with the
    /// count the router declared — router and engine layout math drifted.
    TokenCountMismatch {
        /// Index of the failing item.
        index: usize,
        /// Router-declared soft-token count.
        declared: u32,
        /// Count computed from the decoded pixels.
        computed: usize,
    },
    /// The prompt's placeholder run for this item has a different length than
    /// the computed soft-token count — the prompt was spliced for different
    /// image dimensions than the payload decodes to.
    RunLengthMismatch {
        /// Index of the failing item.
        index: usize,
        /// Length of the prompt's placeholder run.
        run_len: usize,
        /// Count computed from the decoded pixels.
        computed: usize,
    },
    /// The preprocessor's merged grid doesn't factor its own soft-token
    /// count — a preprocessor bug, since M-RoPE positions are computed from
    /// this grid and a mismatch would silently mis-position every subsequent
    /// prompt token.
    GridSizeMismatch {
        /// Index of the failing item.
        index: usize,
        /// Merged grid `(h, w)` the preprocessor reported.
        grid: (u32, u32),
        /// Soft-token count the preprocessor reported.
        num_soft_tokens: usize,
    },
    /// An image sent without its bytes has no usable pulled rows, so nothing
    /// can stand in for the local encode it has no pixels for.
    RowsUnavailable {
        /// Index of the failing item.
        index: usize,
        /// The item's content key, which the refusal names for a retry.
        content_key: i64,
    },
}

impl MediaIngestError {
    /// The stable `reason` this rejection reports on
    /// `max.media.ingest_error_count`, or `None` for the run-accounting
    /// mismatches and layout-hint refusals that counter deliberately does not
    /// represent: those describe a request the router built wrongly rather
    /// than a fact about the media, and
    /// `max.request.rejected_count{reason="invalid_media"}` already counts
    /// them. [`Self::FrameCountMismatch`] is on the other side of that line
    /// even though it reads like run accounting: the number it disagrees with
    /// came out of the engine's own decoder.
    #[must_use]
    pub fn metric_reason(&self) -> Option<MediaIngestErrorReason> {
        match self {
            Self::RunCountMismatch { .. }
            | Self::RunKindMismatch { .. }
            | Self::VideoFrameCountInvalid { .. }
            | Self::VideoNotServed { .. }
            | Self::LayoutHintNotServed { .. }
            | Self::InvalidLayoutHint { .. }
            | Self::RowsUnavailable { .. } => None,
            Self::FrameCountMismatch { .. } => Some(MediaIngestErrorReason::FrameCountMismatch),
            Self::VideoUnsupported { .. } => Some(MediaIngestErrorReason::VideoUnsupported),
            Self::ContentKeyMismatch { .. } => Some(MediaIngestErrorReason::ContentKeyMismatch),
            Self::TokenCountMismatch { .. } => Some(MediaIngestErrorReason::TokenCountMismatch),
            Self::RunLengthMismatch { .. } => Some(MediaIngestErrorReason::RunLengthMismatch),
            Self::GridSizeMismatch { .. } => Some(MediaIngestErrorReason::GridMismatch),
            Self::Preprocess { source, .. } => match source {
                PreprocessError::TooLarge(_) => Some(MediaIngestErrorReason::PixelBudgetExceeded),
                PreprocessError::Decode(_) => Some(MediaIngestErrorReason::DecodeFailed),
                PreprocessError::UnsupportedFormat | PreprocessError::UnsupportedVideoCodec(_) => {
                    Some(MediaIngestErrorReason::UnsupportedFormat)
                }
                // Config and Resize join Layout instead of earning series of
                // their own: all three are the preprocessor refusing a
                // geometry, and the label's budget is the ten values above.
                PreprocessError::Config(_)
                | PreprocessError::Layout(_)
                | PreprocessError::Resize(_) => Some(MediaIngestErrorReason::LayoutFailed),
                PreprocessError::Clip(clip) => Some(clip_reason(clip)),
                // The server's fault, not the media's; the request rejection
                // counts it.
                PreprocessError::Internal(_) | PreprocessError::Backend(_) => None,
            },
        }
    }

    /// Whether the server, not the media, failed the item, so the request
    /// fails as an internal error rather than an invalid argument.
    #[must_use]
    pub fn is_server_fault(&self) -> bool {
        matches!(
            self,
            Self::Preprocess {
                source: PreprocessError::Internal(_) | PreprocessError::Backend(_),
                ..
            }
        )
    }
}

/// The `reason` of a MiniMax-M3 clip refused from its header: a container
/// that does not parse is a decode failure, timing Mach cannot select frames
/// from is a format it does not serve, the pixel and segment caps are the
/// pixel budget, and the rest is the layout refusing the geometry or rate.
fn clip_reason(clip: &ClipError) -> MediaIngestErrorReason {
    match clip {
        ClipError::Container(_) => MediaIngestErrorReason::DecodeFailed,
        ClipError::IrregularTiming(_) => MediaIngestErrorReason::UnsupportedFormat,
        ClipError::TooManyPixels { .. } | ClipError::SegmentTooLarge { .. } => {
            MediaIngestErrorReason::PixelBudgetExceeded
        }
        ClipError::Hint(_) | ClipError::Layout(_) | ClipError::FpsExceedsNative { .. } => {
            MediaIngestErrorReason::LayoutFailed
        }
    }
}

impl std::fmt::Display for MediaIngestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RunCountMismatch { runs, claimed } => write!(
                f,
                "prompt has {runs} media placeholder run(s) but the request's \
                 media items claim {claimed}"
            ),
            Self::RunKindMismatch {
                index,
                expected,
                found,
            } => write!(
                f,
                "media item {index}: expected a {expected:?} placeholder run \
                 but the prompt carries a {found:?} run at that position"
            ),
            Self::FrameCountMismatch {
                index,
                runs,
                produced,
            } => write!(
                f,
                "media item {index}: the prompt claims {runs} frame run(s) \
                 but the engine's decoder produced {produced}"
            ),
            Self::VideoFrameCountInvalid { index } => write!(
                f,
                "media item {index}: video declared frame_count 0, but a video \
                 owns one placeholder run per sampled frame"
            ),
            Self::VideoNotServed { index } => write!(
                f,
                "media item {index}: this model's family declares no video \
                 soft-token id, so video cannot be served"
            ),
            Self::VideoUnsupported { index } => {
                write!(
                    f,
                    "media item {index}: this model serves no video (no video \
                     preprocessor is bound)"
                )
            }
            Self::LayoutHintNotServed { index } => write!(
                f,
                "media item {index}: this model takes no layout_hint; send the \
                 item without one"
            ),
            Self::InvalidLayoutHint { index, source } => {
                write!(f, "media item {index}: invalid layout_hint: {source}")
            }
            Self::ContentKeyMismatch {
                index,
                declared,
                computed,
            } => write!(
                f,
                "media item {index}: declared content_key {declared} but the \
                 item's bytes hash to {computed}; the key must be \
                 content_key(bytes, tier) over the payload actually sent"
            ),
            Self::Preprocess { index, source } => {
                write!(f, "media item {index}: {source}")
            }
            Self::TokenCountMismatch {
                index,
                declared,
                computed,
            } => write!(
                f,
                "media item {index}: declared token_count {declared} but the \
                 decoded image computes {computed} soft tokens"
            ),
            Self::RunLengthMismatch {
                index,
                run_len,
                computed,
            } => write!(
                f,
                "media item {index}: prompt placeholder run has {run_len} \
                 token(s) but the decoded image computes {computed} soft tokens"
            ),
            Self::GridSizeMismatch {
                index,
                grid: (h, w),
                num_soft_tokens,
            } => write!(
                f,
                "media item {index}: merged grid {h}x{w} does not factor the \
                 preprocessor's own soft-token count {num_soft_tokens}"
            ),
            Self::RowsUnavailable { index, content_key } => write!(
                f,
                "media item {index}: sent without a payload, but no usable \
                 encoder rows arrived for content_key {content_key}"
            ),
        }
    }
}

impl std::error::Error for MediaIngestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Preprocess { source, .. } => Some(source),
            Self::InvalidLayoutHint { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Contiguous runs of `soft_token_id` in `prompt`, in prompt order. Each run
/// is the prompt-relative absolute indices of its tokens (the shape
/// `RequestImage::image_token_indices` wants).
// Prompt indices are bounded by max_seq_len, far below i32::MAX.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
#[must_use]
pub fn scan_placeholder_runs(
    prompt: &[i64],
    soft_token_id: i64,
) -> SmallVec<[SmallVec<[i32; 32]>; 2]> {
    let mut runs: SmallVec<[SmallVec<[i32; 32]>; 2]> = SmallVec::new();
    let mut in_run = false;
    for (i, &tok) in prompt.iter().enumerate() {
        if tok == soft_token_id {
            if !in_run {
                runs.push(SmallVec::new());
                in_run = true;
            }
            runs.last_mut().expect("run pushed above").push(i as i32);
        } else {
            in_run = false;
        }
    }
    runs
}

/// Placeholder runs of EITHER modality, in a single prompt-order pass so
/// interleaved image and video runs come back in document order.
///
/// A run ends at any token that is not the same soft-token id, so two runs of
/// different modalities that happen to abut stay separate runs.
// Prompt indices are bounded by max_seq_len, far below i32::MAX.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
#[must_use]
pub fn scan_media_runs(prompt: &[i64], tokens: &MultimodalTokens) -> SmallVec<[MediaRun; 4]> {
    if let Some(span) = tokens.video_scan_span() {
        return scan_span_scoped_runs(prompt, tokens, span);
    }
    let mut runs: SmallVec<[MediaRun; 4]> = SmallVec::new();
    // `None` between runs; otherwise the id the current run is made of.
    let mut current: Option<i64> = None;
    for (i, &tok) in prompt.iter().enumerate() {
        let kind = if tok == tokens.image.soft_token_id {
            Some(RunKind::Image)
        } else if tokens.video.is_some_and(|v| tok == v.soft_token_id) {
            Some(RunKind::Video)
        } else {
            None
        };
        match kind {
            Some(kind) => {
                if current != Some(tok) {
                    runs.push(MediaRun {
                        kind,
                        indices: SmallVec::new(),
                    });
                    current = Some(tok);
                }
                runs.last_mut()
                    .expect("run pushed above")
                    .indices
                    .push(i as i32);
            }
            None => current = None,
        }
    }
    runs
}

/// [`scan_media_runs`] for a family whose video frames reuse the image
/// soft-token id and declare the clip span (GLM-5.3-Flash,
/// [`MultimodalTokens::video_scan_span`]): a run is a video frame run exactly
/// when a `begin..end` clip span is open
/// where it starts, and an image run otherwise.
///
/// The markers a span is made of are not soft tokens, so they end a run and a
/// run never straddles a span edge. A span left open runs to the end of the
/// prompt, which turns the image runs after it into video runs the request's
/// items then refuse as a [`RunKind`] mismatch; a stray end marker closes
/// nothing.
// Prompt indices are bounded by max_seq_len, far below i32::MAX.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn scan_span_scoped_runs(
    prompt: &[i64],
    tokens: &MultimodalTokens,
    span: ClipSpanTokens,
) -> SmallVec<[MediaRun; 4]> {
    let mut runs: SmallVec<[MediaRun; 4]> = SmallVec::new();
    let mut in_video = false;
    let mut in_run = false;
    for (i, &tok) in prompt.iter().enumerate() {
        if tok == tokens.image.soft_token_id {
            if !in_run {
                runs.push(MediaRun {
                    kind: if in_video {
                        RunKind::Video
                    } else {
                        RunKind::Image
                    },
                    indices: SmallVec::new(),
                });
                in_run = true;
            }
            runs.last_mut()
                .expect("run pushed above")
                .indices
                .push(i as i32);
            continue;
        }
        in_run = false;
        if tok == span.begin_token_id {
            in_video = true;
        } else if tok == span.end_token_id {
            in_video = false;
        }
    }
    runs
}

/// Splits an image run that holds several adjacent images by the token
/// counts the router declared, in item order, when the image span has no
/// begin or end marker. Without markers nothing in the prompt separates two
/// adjacent spans: DeepSeek-V4.1 writes its image id at every span position,
/// delimiters included, so a scan finds one run where the router placed two.
/// Each image takes its declared count from the front of the run, and the
/// rest stays a run for the next item. A count that does not match the
/// pixels, or runs that the items do not fill exactly, fail later as
/// [`MediaIngestError::TokenCountMismatch`] and
/// [`MediaIngestError::RunCountMismatch`] do, so splitting removes no check.
/// Spans with markers keep one run per span.
fn split_adjacent_image_runs(
    mut runs: SmallVec<[MediaRun; 4]>,
    media: &[MediaInput],
    tokens: &MultimodalTokens,
) -> SmallVec<[MediaRun; 4]> {
    if tokens.image.begin_token_id.is_some() || tokens.image.end_token_id.is_some() {
        return runs;
    }
    let mut cursor = 0;
    for item in media {
        let Some(run) = runs.get_mut(cursor) else {
            break;
        };
        match item.modality {
            MediaModality::Image => {
                let take = item.declared_token_count as usize;
                if run.kind == RunKind::Image && take > 0 && take < run.indices.len() {
                    let rest = MediaRun {
                        kind: RunKind::Image,
                        indices: run.indices.drain(take..).collect(),
                    };
                    runs.insert(cursor + 1, rest);
                }
                cursor += 1;
            }
            MediaModality::Video => cursor += item.frame_count.max(1) as usize,
        }
    }
    runs
}

/// Refuses, before any decode, a layout hint the served profile cannot
/// honor: any hint for a profile that takes none, and otherwise one that
/// fails [`LayoutHint::validate`].
fn check_layout_hints(media: &[MediaInput], profile: &Profile) -> Result<(), MediaIngestError> {
    let takes_hints = minimax_m3::takes_layout_hints(profile);
    for (index, item) in media.iter().enumerate() {
        if item.layout_hint == LayoutHint::NONE {
            continue;
        }
        if !takes_hints {
            return Err(MediaIngestError::LayoutHintNotServed { index });
        }
        item.layout_hint
            .validate(item.modality.hint_kind())
            .map_err(|source| MediaIngestError::InvalidLayoutHint { index, source })?;
    }
    Ok(())
}

/// How many placeholder runs each media item owns, and where its runs start.
struct Claim {
    /// First run index this item owns.
    start: usize,
    /// Number of consecutive runs this item owns.
    len: usize,
}

/// Maps media items onto placeholder runs without decoding anything: one run
/// per image, `frame_count` runs per video, and every claimed run's modality
/// must match its item's. Runs must be claimed exactly, with none left over.
///
/// Planned before any preprocessing so a malformed request fails before the
/// bounded pool does expensive decode work.
fn plan_claims(
    media: &[MediaInput],
    runs: &[MediaRun],
    tokens: &MultimodalTokens,
) -> Result<SmallVec<[Claim; 4]>, MediaIngestError> {
    let mut claims: SmallVec<[Claim; 4]> = SmallVec::new();
    let mut cursor = 0usize;
    for (index, item) in media.iter().enumerate() {
        let (want, len) = match item.modality {
            // A pre-frame_count router leaves the field 0 for images.
            MediaModality::Image => (RunKind::Image, 1),
            MediaModality::Video => {
                if tokens.video.is_none() {
                    return Err(MediaIngestError::VideoNotServed { index });
                }
                if item.frame_count == 0 {
                    return Err(MediaIngestError::VideoFrameCountInvalid { index });
                }
                (RunKind::Video, item.frame_count as usize)
            }
        };
        for offset in 0..len {
            let run = runs.get(cursor + offset).ok_or({
                // Report the total the request claims, which needs the
                // remaining items' claims counted too.
                let claimed = claimed_total(media, tokens);
                MediaIngestError::RunCountMismatch {
                    runs: runs.len(),
                    claimed,
                }
            })?;
            if run.kind != want {
                return Err(MediaIngestError::RunKindMismatch {
                    index,
                    expected: want,
                    found: run.kind,
                });
            }
        }
        claims.push(Claim { start: cursor, len });
        cursor += len;
    }
    if cursor != runs.len() {
        return Err(MediaIngestError::RunCountMismatch {
            runs: runs.len(),
            claimed: cursor,
        });
    }
    Ok(claims)
}

/// Ingests one whole clip under a per-clip video config.
///
/// One [`RequestImage`] for the clip, not one per run: the tower's
/// `cu_seqlens` multiply the temporal extent into the sequence length, so a
/// clip is a single attention window and splitting it into `grid_t` items
/// would drop cross-frame attention. The prompt's `grid_t` runs are
/// concatenated into the item's placeholder indices and split apart again for
/// positions (`mrope::image_runs`).
///
/// Validates the engine's own recomputed geometry against what the router
/// declared, on three independent axes — run count, per-run length, and total
/// token count — because a router/engine disagreement here is silent output
/// corruption rather than a failure.
fn prepare_clip_item(
    index: usize,
    item: &MediaInput,
    runs: &[MediaRun],
    preproc: &dyn ClipItemPreprocessor,
    prepared: &mut PreparedMedia,
) -> Result<(), MediaIngestError> {
    let clip = preproc
        .prepare_clip(&item.bytes)
        .map_err(|source| MediaIngestError::Preprocess { index, source })?;

    // The router claims one run per TEMPORAL PATCH for a clip (its
    // `frame_count` field carries the run count, which for a per-clip family
    // is `grid_t`, not the sampled frame count).
    if runs.len() != clip.grid_t as usize {
        return Err(MediaIngestError::FrameCountMismatch {
            index,
            runs: runs.len(),
            produced: clip.grid_t as usize,
        });
    }
    let (merged_h, merged_w) = clip.merged_grid;
    let per_run = merged_h as usize * merged_w as usize;
    let mut indices: SmallVec<[i32; 32]> = SmallVec::new();
    for run in runs {
        if run.indices.len() != per_run {
            return Err(MediaIngestError::RunLengthMismatch {
                index,
                run_len: run.indices.len(),
                computed: per_run,
            });
        }
        indices.extend_from_slice(&run.indices);
    }
    if clip.num_soft_tokens != per_run * clip.grid_t as usize {
        return Err(MediaIngestError::GridSizeMismatch {
            index,
            grid: (merged_h, merged_w),
            num_soft_tokens: clip.num_soft_tokens,
        });
    }
    // `declared_token_count` is per-run for a clip, matching what the router
    // spliced for each temporal patch.
    if per_run != item.declared_token_count as usize {
        return Err(MediaIngestError::TokenCountMismatch {
            index,
            declared: item.declared_token_count,
            computed: per_run,
        });
    }

    prepared.images.push(RequestImage {
        content_key: item.content_key,
        image_token_indices: indices,
        #[allow(
            clippy::cast_possible_truncation,
            reason = "clip soft tokens are bounded by the video config's whole-clip ceiling"
        )]
        num_tokens: clip.num_soft_tokens as u32,
        grid: MediaGrid::VideoClip {
            t: clip.grid_t,
            h: merged_h,
            w: merged_w,
        },
        positions: clip.positions,
        source: clip.source,
    });
    prepared.content_keys.push(item.content_key);
    Ok(())
}

/// Attaches pulled rows without decoding. Part counts and ids must match the
/// clip layout; `pulled_parts` returning `None` becomes `RowsUnavailable`, as
/// do missing rows, so the router can retry the whole clip.
fn prepare_pulled_video(
    index: usize,
    item: &MediaInput,
    runs: &[MediaRun],
    profile: &Profile,
    prepared: &mut PreparedMedia,
) -> Result<(), MediaIngestError> {
    let unavailable = || MediaIngestError::RowsUnavailable {
        index,
        content_key: item.content_key,
    };
    let parts = video_plan::pulled_parts(item, profile).ok_or_else(unavailable)?;
    for (part, wire) in parts.iter().zip(&item.encoder_parts) {
        let embedding = wire
            .embedding
            .as_ref()
            .filter(|e| e.rows == part.rows)
            .ok_or_else(unavailable)?;
        let first = part.first_run as usize;
        let claimed = runs
            .get(first..first + part.runs as usize)
            .ok_or_else(unavailable)?;
        if claimed
            .iter()
            .any(|run| run.indices.len() != item.declared_token_count as usize)
        {
            return Err(unavailable());
        }
        let source = if let Some(device) = &embedding.device {
            EmbeddingSource::DeviceRows(device.clone())
        } else {
            EmbeddingSource::HostBytes(Arc::clone(&embedding.bytes))
        };
        record_media_encoder_pull(EncoderPullOutcome::Used);
        prepared.images.push(RequestImage {
            content_key: part.key,
            num_tokens: part.rows,
            image_token_indices: claimed
                .iter()
                .flat_map(|run| run.indices.iter().copied())
                .collect(),
            grid: part.grid,
            positions: None,
            source,
        });
        prepared.content_keys.push(part.key);
    }
    Ok(())
}

/// Decodes one video item and attaches its frames as consecutive image-like
/// spans, one per claimed run.
///
/// Each frame gets a DISTINCT cache key: the item's content key mixed with the
/// frame's SOURCE sample-table index, not its ordinal within the sampled set.
/// The embedding cache is keyed on it and outlives the request, so the key
/// must name the pixels. Reusing the clip key across frames would make every
/// frame resolve to the first frame's embeddings; keying on the ordinal would
/// alias different source frames across requests that sample the same bytes
/// at different densities (`frame_count` is wire-supplied): ordinal 1 of a
/// 4-frame sampling and of an 8-frame sampling are different frames, but they
/// would share a key and silently serve each other's cached embeddings.
fn prepare_video_item(
    index: usize,
    item: &MediaInput,
    runs: &[MediaRun],
    preproc: &dyn FrameItemPreprocessor,
    prepared: &mut PreparedMedia,
) -> Result<(), MediaIngestError> {
    let planned = preproc
        .planned_runs(&item.bytes)
        .map_err(|source| MediaIngestError::Preprocess { index, source })?;
    if let Some(planned) = planned
        && planned != runs.len()
    {
        return Err(MediaIngestError::FrameCountMismatch {
            index,
            runs: runs.len(),
            produced: planned,
        });
    }
    let frames = preproc
        .prepare_frames(&item.bytes, runs.len())
        .map_err(|source| MediaIngestError::Preprocess { index, source })?;
    if frames.len() != runs.len() {
        return Err(MediaIngestError::FrameCountMismatch {
            index,
            runs: runs.len(),
            produced: frames.len(),
        });
    }
    for ((source_index, pre), run) in frames.into_iter().zip(runs) {
        if pre.num_soft_tokens != item.declared_token_count as usize {
            return Err(MediaIngestError::TokenCountMismatch {
                index,
                declared: item.declared_token_count,
                computed: pre.num_soft_tokens,
            });
        }
        if run.indices.len() != pre.num_soft_tokens {
            return Err(MediaIngestError::RunLengthMismatch {
                index,
                run_len: run.indices.len(),
                computed: pre.num_soft_tokens,
            });
        }
        // The clip's key mixed with the frame's SOURCE index, from the SHARED
        // crate: the router must derive byte-identical keys once content keys
        // fold into KV page hashes, so there is exactly one implementation.
        // Sample-table indices are bounded by the u32 `frame_count`.
        #[allow(clippy::cast_possible_truncation)]
        let key = multimodal::frame_content_key(item.content_key, source_index as u32);
        prepared.images.push(RequestImage {
            content_key: key,
            image_token_indices: run.indices.clone(),
            #[allow(clippy::cast_possible_truncation)]
            num_tokens: pre.num_soft_tokens as u32,
            // VideoFrame, never Image, even though the frame has a grid:
            // M-RoPE's per-frame temporal layout is unimplemented, so a
            // position consumer must reject the frame rather than lay it out
            // as a still (see `crate::mrope`).
            grid: MediaGrid::VideoFrame,
            positions: None,
            source: pre.source,
        });
        prepared.content_keys.push(key);
    }
    Ok(())
}

/// Ingests one MiniMax-M3 clip as one [`RequestImage`] per encoder attention
/// segment.
///
/// The layout comes from the container header and the item's hint before
/// anything decodes, so a router that disagrees about the clip fails fast:
/// the wire `frame_count` must be the layout's run count (temporal groups)
/// and `token_count` its per-run tokens, and each claimed run must be that
/// long. Each segment then claims its runs' placeholders in order and keys on
/// the clip key mixed with its index, so the cache and the KV page hashes pin
/// segments, not clips. A segment is exactly one of MAX's attention windows,
/// so encoding it alone is MAX's computation, and segments of one clip may
/// land in different launches.
fn prepare_segmented_clip_item(
    index: usize,
    item: &MediaInput,
    runs: &[MediaRun],
    preproc: &dyn SegmentedClipPreprocessor,
    prepared: &mut PreparedMedia,
    cache: Option<&Mutex<VisionEmbeddingCache>>,
) -> Result<(), MediaIngestError> {
    let preprocess = |source| MediaIngestError::Preprocess { index, source };
    let plan = video_plan::VideoPlan::new(
        VideoPipeline::PerSegmentedClip(preproc),
        &item.bytes,
        item.content_key,
        &item.layout_hint,
    )
    .map_err(preprocess)?;
    let layout = plan.m3_layout();
    if runs.len() != layout.runs() as usize {
        return Err(MediaIngestError::FrameCountMismatch {
            index,
            runs: runs.len(),
            produced: layout.runs() as usize,
        });
    }
    let per_run = layout.frame.tokens_per_run as usize;
    if item.declared_token_count as usize != per_run {
        return Err(MediaIngestError::TokenCountMismatch {
            index,
            declared: item.declared_token_count,
            computed: per_run,
        });
    }
    if let Some(run) = runs.iter().find(|run| run.indices.len() != per_run) {
        return Err(MediaIngestError::RunLengthMismatch {
            index,
            run_len: run.indices.len(),
            computed: per_run,
        });
    }

    let cached: Option<Vec<Arc<[u8]>>> = cache.and_then(|cache| {
        let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
        layout
            .segments()
            .map(|segment| {
                cache
                    .lookup(segment.content_key(item.content_key))
                    .filter(|hit| hit.rows == segment.rows)
                    .map(|hit| Arc::clone(&hit.bytes))
            })
            .collect()
    });
    let sources = if let Some(cached) = cached {
        layout
            .segments()
            .zip(cached)
            .map(|(segment, bytes)| (EmbeddingSource::HostBytes(bytes), segment.rows as usize))
            .collect::<Vec<_>>()
    } else {
        plan.prepare(VideoPipeline::PerSegmentedClip(preproc), &item.bytes)
            .map_err(preprocess)?
            .into_iter()
            .zip(&plan.parts)
            .map(|(source, part)| (source, part.rows as usize))
            .collect()
    };
    let merged = (
        layout.frame.grid_h / vision_preprocess::minimax::MERGE_SIZE,
        layout.frame.grid_w / vision_preprocess::minimax::MERGE_SIZE,
    );
    for (segment, (source, rows)) in layout.segments().zip(sources) {
        if rows != segment.rows as usize {
            return Err(MediaIngestError::GridSizeMismatch {
                index,
                grid: merged,
                num_soft_tokens: rows,
            });
        }
        let first = segment.first_run as usize;
        let mut indices: SmallVec<[i32; 32]> = SmallVec::with_capacity(segment.rows as usize);
        for run in &runs[first..first + segment.runs as usize] {
            indices.extend_from_slice(&run.indices);
        }
        let key = segment.content_key(item.content_key);
        prepared.images.push(RequestImage {
            content_key: key,
            image_token_indices: indices,
            num_tokens: segment.rows,
            grid: MediaGrid::VideoClip {
                t: segment.runs,
                h: merged.0,
                w: merged.1,
            },
            positions: None,
            source,
        });
        prepared.content_keys.push(key);
    }
    Ok(())
}

fn cached_image(
    item: &MediaInput,
    hint: LayoutHint,
    profile: &Profile,
    cache: Option<&Mutex<VisionEmbeddingCache>>,
) -> Result<Option<PreparedImageItem>, PreprocessError> {
    let embedding = cache.and_then(|cache| {
        cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .lookup(item.content_key)
            .cloned()
    });
    let Some(embedding) = embedding else {
        return Ok(None);
    };
    let (width, height) = item.image_dimensions()?;
    if u64::from(width) * u64::from(height) > vision_preprocess::MAX_IMAGE_PIXELS {
        return Err(PreprocessError::TooLarge(format!(
            "{width}x{height} exceeds the image pixel limit"
        )));
    }
    let layout = profile
        .image_layout(width, height, hint.max_long_side_pixel())
        .map_err(|e| PreprocessError::Layout(e.to_string()))?;
    if embedding.rows != layout.token_count {
        return Ok(None);
    }
    Ok(Some(PreparedImageItem {
        source: EmbeddingSource::HostBytes(embedding.bytes),
        num_soft_tokens: layout.token_count as usize,
        merged_grid: (
            layout.grid_h / vision_preprocess::minimax::MERGE_SIZE,
            layout.grid_w / vision_preprocess::minimax::MERGE_SIZE,
        ),
        positions: None,
        decode_time: Duration::ZERO,
    }))
}

/// Rows this image needs no local encode for: a disaggregated encoder's
/// (recorded as used or unusable), else a MiniMax-M3 cache hit.
fn ready_rows(
    item: &MediaInput,
    hint: LayoutHint,
    profile: &Profile,
    cache: Option<&Mutex<VisionEmbeddingCache>>,
    external: Option<&ExternalEmbedding>,
) -> Result<Option<PreparedImageItem>, PreprocessError> {
    if let Some(ext) = external {
        let used = external_image(item, hint, profile, ext)?;
        record_media_encoder_pull(if used.is_some() {
            EncoderPullOutcome::Used
        } else {
            EncoderPullOutcome::Unusable
        });
        return Ok(used);
    }
    if minimax_m3::takes_layout_hints(profile) {
        return cached_image(item, hint, profile, cache);
    }
    Ok(None)
}

/// Lays out an image whose rows a disaggregated encoder produced, from a
/// header-only dimension read: the same sizing the router and the encoder
/// used, so no pixel decode runs here. `None` sends the item down the local
/// encode path.
fn external_image(
    item: &MediaInput,
    hint: LayoutHint,
    profile: &Profile,
    external: &ExternalEmbedding,
) -> Result<Option<PreparedImageItem>, PreprocessError> {
    let (width, height) = item.image_dimensions()?;
    if u64::from(width) * u64::from(height) > vision_preprocess::MAX_IMAGE_PIXELS {
        return Err(PreprocessError::TooLarge(format!(
            "{width}x{height} exceeds the image pixel limit"
        )));
    }
    let layout = profile
        .image_layout(width, height, hint.max_long_side_pixel())
        .map_err(|e| PreprocessError::Layout(e.to_string()))?;
    let Some(merged_grid) = profile.vision().merged_grid(&layout) else {
        return Ok(None);
    };
    if external.rows != layout.token_count {
        return Ok(None);
    }
    Ok(Some(PreparedImageItem {
        source: match &external.device {
            Some(rows) => EmbeddingSource::DeviceRows(rows.clone()),
            None => EmbeddingSource::HostBytes(Arc::clone(&external.bytes)),
        },
        num_soft_tokens: layout.token_count as usize,
        merged_grid,
        positions: None,
        decode_time: Duration::ZERO,
    }))
}

/// Refuses an item whose wire key disagrees with its bytes' key at the
/// hint's tier. An image sent without its bytes has none to rehash: the
/// encoder keyed the bytes it holds, and the pull checked its rows' compat
/// digest.
fn check_key(
    index: usize,
    item: &MediaInput,
    kind: MediaKind,
    hint: LayoutHint,
) -> Result<(), MediaIngestError> {
    if item.is_pulled_only() {
        return Ok(());
    }
    let computed = multimodal::content_key(&item.bytes, hint.content_key_tier(kind));
    if item.content_key == computed {
        Ok(())
    } else {
        Err(MediaIngestError::ContentKeyMismatch {
            index,
            declared: item.content_key,
            computed,
        })
    }
}

/// Why an image sent without its bytes has no rows to stand in for them: a
/// count its own wire dimensions contradict is the router's layout error,
/// which another pull would not fix; anything else is rows that did not come.
fn unready_bare_image(
    index: usize,
    item: &MediaInput,
    hint: LayoutHint,
    profile: &Profile,
) -> MediaIngestError {
    let layout = item.image_dimensions().and_then(|(width, height)| {
        profile
            .image_layout(width, height, hint.max_long_side_pixel())
            .map_err(|e| PreprocessError::Layout(e.to_string()))
    });
    match layout {
        Err(source) => MediaIngestError::Preprocess { index, source },
        Ok(layout) if layout.token_count != item.declared_token_count => {
            MediaIngestError::TokenCountMismatch {
                index,
                declared: item.declared_token_count,
                computed: layout.token_count as usize,
            }
        }
        Ok(_) => MediaIngestError::RowsUnavailable {
            index,
            content_key: item.content_key,
        },
    }
}

/// Total runs the request's media items claim, for error reporting.
fn claimed_total(media: &[MediaInput], tokens: &MultimodalTokens) -> usize {
    media
        .iter()
        .map(|item| match item.modality {
            MediaModality::Image => 1,
            MediaModality::Video if tokens.video.is_some() => item.frame_count as usize,
            MediaModality::Video => 0,
        })
        .sum()
}

/// Maps `multimodal`'s format onto the telemetry label enum. Two enums
/// because engine-telemetry carries no domain dependency; the six values are
/// the same allow-list either way.
fn telemetry_format(format: multimodal::ImageFormat) -> MediaImageFormat {
    match format {
        multimodal::ImageFormat::Jpeg => MediaImageFormat::Jpeg,
        multimodal::ImageFormat::Png => MediaImageFormat::Png,
        multimodal::ImageFormat::Gif => MediaImageFormat::Gif,
        multimodal::ImageFormat::Webp => MediaImageFormat::Webp,
        multimodal::ImageFormat::Bmp => MediaImageFormat::Bmp,
        multimodal::ImageFormat::Tiff => MediaImageFormat::Tiff,
    }
}

/// Decodes and preprocesses a request's media against its prompt: each media
/// item claims its placeholder runs in prompt order (one per image,
/// `frame_count` per video, scanned via [`scan_media_runs`]), producing
/// [`RequestImage`]s with the family's encoder payload: one per image, and
/// per frame, clip or segment as `video` lays a clip out. `profile` is the
/// served model's layout profile, which decides whether items may carry a
/// [`LayoutHint`].
///
/// # Errors
///
/// See [`MediaIngestError`] — a layout hint the profile does not take or
/// that is out of range, run-count vs media-count mismatch, video
/// modality, content-key vs byte-hash mismatch, decode/preprocess failure,
/// declared-vs-computed token-count mismatch, and run-length vs
/// computed-count mismatch. Any failing item rejects the whole request;
/// nothing is silently dropped.
pub fn prepare_request_media(
    prompt: &[i64],
    media: &[MediaInput],
    preproc: &dyn ImageItemPreprocessor,
    video: VideoPipeline<'_>,
    tokens: &MultimodalTokens,
    profile: &Profile,
) -> Result<PreparedMedia, MediaIngestError> {
    prepare_request_media_with_cache(prompt, media, preproc, video, tokens, profile, None)
}

/// Ingests media with an early MiniMax-M3 embedding-cache lookup. Retained
/// host bytes survive eviction between preprocessing and scheduler admission.
///
/// # Errors
///
/// Returns the same validation errors as [`prepare_request_media`].
pub fn prepare_request_media_with_cache(
    prompt: &[i64],
    media: &[MediaInput],
    preproc: &dyn ImageItemPreprocessor,
    video: VideoPipeline<'_>,
    tokens: &MultimodalTokens,
    profile: &Profile,
    cache: Option<&Mutex<VisionEmbeddingCache>>,
) -> Result<PreparedMedia, MediaIngestError> {
    prepare_request_media_with_external(prompt, media, preproc, video, tokens, profile, cache, &[])
}

/// Embedding rows a disaggregated encoder produced for one image item, keyed
/// by the item's verified `content_key`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalEmbedding {
    /// Row count the encoder reported; must equal the item's soft-token count.
    pub rows: u32,
    /// Row-major `[rows, hidden]` bf16 bytes; empty when `device` holds them.
    pub bytes: Arc<[u8]>,
    /// The same rows in GPU memory, in place of `bytes`.
    pub device: Option<crate::device_rows::DeviceRows>,
}

/// [`prepare_request_media_with_cache`], plus rows a disaggregated encoder
/// already produced: `external[i]`, when present, stands in for image item
/// `i`'s pixel preprocessing and tower encode. A row count that disagrees with
/// the header-derived layout is dropped and the item encodes locally, so a
/// wrong encoder costs latency, never correctness.
///
/// # Errors
///
/// Returns the same validation errors as [`prepare_request_media`].
#[allow(clippy::too_many_arguments)]
pub fn prepare_request_media_with_external(
    prompt: &[i64],
    media: &[MediaInput],
    preproc: &dyn ImageItemPreprocessor,
    video: VideoPipeline<'_>,
    tokens: &MultimodalTokens,
    profile: &Profile,
    cache: Option<&Mutex<VisionEmbeddingCache>>,
    external: &[Option<ExternalEmbedding>],
) -> Result<PreparedMedia, MediaIngestError> {
    check_layout_hints(media, profile)?;
    let runs = split_adjacent_image_runs(scan_media_runs(prompt, tokens), media, tokens);
    let claims = plan_claims(media, &runs, tokens)?;

    let mut prepared = PreparedMedia::default();
    for ((index, item), claim) in media.iter().enumerate().zip(&claims) {
        // The wire key of an item that carries bytes is never trusted (a
        // bare image's is the encoder's; see `check_key`): it names an
        // embedding-cache entry
        // that outlives this request, so a forged key could serve one
        // client's embeddings for another client's pixels (the row-count
        // checks downstream only catch different-shape reuse). Recomputing
        // xxh3 over bytes the engine already holds is cheap next to the
        // decode (measured 10-25 GB/s: ~29 ms for a worst-case 512 MiB clip,
        // well under 1 ms for a typical image). Checked before the decode so
        // a lying key fails fast, and before frame keys are derived so every
        // frame_content_key mixes a verified clip key. The hint's tier keeps
        // one image laid out two ways from sharing a cache entry.
        let kind = item.modality.hint_kind();
        let hint = item.layout_hint.normalized(kind);
        check_key(index, item, kind, hint)?;
        let pulled_only = item.is_pulled_only();
        if item.modality == MediaModality::Video {
            let item_runs = &runs[claim.start..claim.start + claim.len];
            if pulled_only {
                prepare_pulled_video(index, item, item_runs, profile, &mut prepared)?;
                continue;
            }
            let started = Instant::now();
            let result = match video {
                VideoPipeline::None => return Err(MediaIngestError::VideoUnsupported { index }),
                VideoPipeline::PerFrame(preproc) => {
                    prepare_video_item(index, item, item_runs, preproc, &mut prepared)
                }
                VideoPipeline::PerClip(preproc) => {
                    prepare_clip_item(index, item, item_runs, preproc, &mut prepared)
                }
                VideoPipeline::PerSegmentedClip(preproc) => prepare_segmented_clip_item(
                    index,
                    item,
                    item_runs,
                    preproc,
                    &mut prepared,
                    cache,
                ),
            };
            // Recorded before the `?`: a demux that dies halfway through a
            // 200 MB container is the most expensive thing this pool ever
            // does, and dropping it would leave the timer flat while
            // prefill_wait climbed.
            record_media_video_prepare_time(started.elapsed().as_secs_f64() * 1000.0);
            result?;
            continue;
        }
        // An image claims exactly one run, validated by plan_claims.
        let run = runs[claim.start].indices.clone();
        debug_assert_eq!(claim.len, 1, "an image claims exactly one run");
        let started = Instant::now();
        let cached = ready_rows(
            item,
            hint,
            profile,
            cache,
            external.get(index).and_then(Option::as_ref),
        )
        .map_err(|source| MediaIngestError::Preprocess { index, source })?;
        if pulled_only && cached.is_none() {
            return Err(unready_bare_image(index, item, hint, profile));
        }
        let cache_hit = cached.is_some();
        let result = cached.map_or_else(|| preproc.prepare_image(&item.bytes, hint), Ok);
        record_media_image_prepare_time(started.elapsed().as_secs_f64() * 1000.0);
        let pre = result.map_err(|source| MediaIngestError::Preprocess { index, source })?;
        // Only a format the sizing stage vouched for gets attributed; it read
        // the same header to plan the resize, so a decode that got this far
        // always has one.
        if !cache_hit && let Ok(format) = multimodal::image_format(&item.bytes) {
            record_media_image_decode(
                telemetry_format(format),
                pre.decode_time.as_secs_f64() * 1000.0,
            );
        }
        if pre.num_soft_tokens != item.declared_token_count as usize {
            return Err(MediaIngestError::TokenCountMismatch {
                index,
                declared: item.declared_token_count,
                computed: pre.num_soft_tokens,
            });
        }
        if run.len() != pre.num_soft_tokens {
            return Err(MediaIngestError::RunLengthMismatch {
                index,
                run_len: run.len(),
                computed: pre.num_soft_tokens,
            });
        }
        let (merged_h, merged_w) = pre.merged_grid;
        if merged_h as usize * merged_w as usize != pre.num_soft_tokens {
            return Err(MediaIngestError::GridSizeMismatch {
                index,
                grid: (merged_h, merged_w),
                num_soft_tokens: pre.num_soft_tokens,
            });
        }
        prepared.images.push(RequestImage {
            content_key: item.content_key,
            image_token_indices: run,
            // Soft-token counts are bounded by the model's patch budget,
            // well within u32.
            #[allow(clippy::cast_possible_truncation)]
            num_tokens: pre.num_soft_tokens as u32,
            grid: MediaGrid::Image {
                h: merged_h,
                w: merged_w,
            },
            positions: pre.positions.map(|run| Arc::from([run])),
            source: pre.source,
        });
        prepared.content_keys.push(item.content_key);
    }
    Ok(prepared)
}

// `SQUARE_SOFT_TOKENS as u32` casts are exact (256).
#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
#[path = "media_ingest_tests.rs"]
mod tests;
