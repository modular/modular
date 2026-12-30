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
//! The model registry: per-model *profiles*, resolved once by name.
//!
//! The encoder binds one model for the life of the process (the CLI passes
//! `--model`), so a name resolves to a [`Profile`] exactly once at startup and
//! every per-request call is a method on that profile — never a repeated string
//! lookup. A profile carries the model's vision config (its tower sizing,
//! [`ResizeStrategy`], and how its image span tokens are sourced) and, for a
//! family that serves video, the per-frame video config; an audio config joins
//! it as a field when that modality lands.
//!
//! Models are data, not code: [`REGISTRY`] maps a name to a [`Profile`], so
//! adding a model that reuses an existing [`ResizeStrategy`] is one entry.
//! Some strategies (Inkling 2's padded blocks, Kimi K3's navit resize) have no
//! profile here: only an artifact's `vision_config.json` names them.

use serde::Deserialize;

use crate::{
    minimax_m3,
    span::{SpanMarkers, SpanSpec, SpanTokens, TemplateMarkers},
};

/// How a tower maps a source image to its resized `(h_bar, w_bar)`.
///
/// TODO(DISTINF-523): a closed set of the rules shipped models use, so a
/// model whose processor resizes by another rule needs a new variant here and
/// in its twin in MAX's `max/_artifact/vision.py` before it can serve from an
/// artifact. The orchestrator reads the rule through this crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(tag = "rule", rename_all = "snake_case", deny_unknown_fields)]
pub enum ResizeStrategy {
    /// Qwen-VL / MiniMax-M3 `smart_resize`: round to a multiple of
    /// `patch*merge`, then either limit the long side (M3's serve image path)
    /// or clamp the area into `[min_pixels, max_pixels]`.
    SmartResize {
        /// Lower bound on the resized area `h*w` (area-budget branch only).
        min_pixels: u64,
        /// Upper bound on the resized area `h*w` (area-budget branch only).
        max_pixels: u64,
        /// Lower bound on the short side; the long-side branch scales up to it.
        /// Unused by a tower whose long-side branch is disabled.
        min_short_side_pixel: u32,
        /// Long-side limit used when the request gives no `max_long_side_pixel`.
        /// `0` disables the long-side branch entirely: the area budget always
        /// applies and per-request hints are ignored (the hint is a `MiniMax`
        /// request extension; `qwen3_5`'s image path never sizes by long side).
        default_max_long_side_pixel: u32,
        /// Each merged row ends with one more placeholder, the projector's
        /// newline row (Hy4 VL): `rows * (cols + 1)` tokens.
        #[serde(default)]
        newline_per_row: bool,
    },
    /// Kimi K3's floor-patch budget applies before bottom/right padding.
    /// Padding can therefore produce more than `in_patch_limit / merge^2`
    /// tokens; the actual padded grid determines every request's span.
    KimiK3Navit {
        /// The floor-patch count used to choose the content scale.
        in_patch_limit: u32,
        /// Maximum padded patch-grid side.
        patch_limit_on_one_side: u32,
    },
    /// Gemma4 aspect-ratio-preserving resize: the largest dimensions, multiples
    /// of `pooling*patch`, that stay within `max_patches` patches.
    AspectRatioPreserving {
        /// Maximum number of patches (`max_soft_tokens * pooling^2`).
        max_patches: u32,
    },
    /// Qwen3-VL video `smart_resize`: the area budget spans the WHOLE CLIP, so
    /// the per-frame `(h_bar, w_bar)` depends on the frame count. A 720x1280
    /// source resizes to 704x1280 at 16 frames but 640x1152 at 32, which is
    /// why a video under this strategy cannot be laid out one frame at a time
    /// the way [`AspectRatioPreserving`](ResizeStrategy::AspectRatioPreserving)
    /// video (gemma4) can — see [`VisionConfig::clip_layout`].
    ///
    /// Mirrors `transformers/models/qwen3_vl/video_processing_qwen3_vl.py`
    /// `smart_resize`, which differs from the image function in three ways
    /// beyond the temporal term: `beta` is formed from the RAW frame count
    /// rather than `t_bar`, the over-budget branch floors each side to at
    /// least one `factor`, and there is no post-resize total-pixel rejection.
    VideoSmartResize {
        /// Frames per temporal patch (`temporal_patch_size`). `t_bar` rounds
        /// the frame count up to a multiple of this, the reference padding by
        /// repeating the last frame.
        temporal_patch_size: u32,
        /// Lower bound on `t_bar * h_bar * w_bar`.
        min_pixels: u64,
        /// Upper bound on `t_bar * h_bar * w_bar`.
        max_pixels: u64,
    },
    /// Muse Glimmer `smart_resize`
    /// (`muse_glimmer/image_processor.py`): the ideal grid in
    /// `patch * merge` units is capped by the MERGED-token budget, then the
    /// floor/ceil candidate pair closest to the source aspect ratio wins.
    /// Unlike [`SmartResize`], which rounds the raw pixel sides to a
    /// `factor` multiple and bounds the pixel area, this bounds tokens
    /// directly and never rounds the raw sides — sharing that arithmetic
    /// would produce different grids (1000x300 is 72x22 patches here), so
    /// the strategy gets its own arm.
    MuseSmartResize {
        /// Most merged tokens one image may produce
        /// (`processor_config.json` `max_image_tokens`, 4096).
        max_tokens: u32,
    },
    /// Inkling (`inkling/processor.py`): grow the long edge toward
    /// `upscale_long_edge` by at most `max_upscale` times, never shrink, then
    /// tile the image with patches plus one trailing column of pure padding.
    /// No resize budget caps the token count: MAX lays a 3000x2200 image out
    /// as 55x76 patches, one token each. Only the source pixel cap
    /// ([`crate::MAX_IMAGE_PIXELS`]) and a padded grid no larger than an
    /// 8192 x 8192 source's bound it.
    InklingPatchRows {
        /// Most the long edge may grow by (the reference's `_RESCALE_FRAC`, 2).
        max_upscale: u32,
        /// The long edge a small image grows toward
        /// (`_MAX_UPSCALED_LONG_EDGE`, 2048).
        upscale_long_edge: u32,
    },
    /// Inkling 2 (`inkling2/image_processor.py`): never resize, and pad the
    /// bottom and right edges to whole blocks of `patch_size * merge_size`
    /// pixels, one token per block. Unlike [`InklingPatchRows`], a side at a
    /// block multiple gets no padding: MAX lays a 3000x2200 image out as 55x75
    /// blocks. As there, only the source pixel cap
    /// ([`crate::MAX_IMAGE_PIXELS`]) and the padded-grid cap bound the count.
    Inkling2Blocks,
    /// GLM-5.3-Flash `smart_resize` (`glm5_next/image_processor.py`): the
    /// raw sides align UP to `patch * merge`, a canvas under `min_tokens`
    /// scales up, and one over `max_tokens` binary-searches the tallest
    /// content height whose aligned canvas fits. The budget counts a still
    /// as `temporal_patch_size` frames. See [`crate::glm5_next`].
    Glm5NextSmartResize {
        /// Frames one temporal patch spans; a still is replicated to fill it.
        temporal_patch_size: u32,
        /// Fewest decoder tokens an image may produce (`min_image_tokens`).
        min_tokens: u32,
        /// Most decoder tokens an image may produce (`max_image_tokens`).
        max_tokens: u32,
        /// Video only, `0` for none: the most decoder tokens one temporal
        /// patch may span, past which the canvas shrinks until it fits
        /// (`Glm5NextVideoProcessor.max_entry_tokens`). MAX sets it to the
        /// serving `max_batch_input_tokens`, because the model encodes a
        /// temporal patch in one pass.
        max_entry_tokens: u32,
    },
    /// `DeepSeek-V4.1` (`deepseekV41/image_processor.py` `plan`): grow an
    /// image smaller than `min_pixels` to that area, round each side up to
    /// whole patches, and shrink to the largest aspect-preserving size whose
    /// span fits `max_span_tokens`. A strip too thin for one merged cell
    /// across at that cap gets a target one merged cell across, as long as
    /// the cap allows. The processor letterboxes the image into the target,
    /// so it pads rather than stretches.
    ///
    /// The span is not one token per merged patch. The aligner pads the patch
    /// grid to whole `merge` blocks, each merged row ends with a newline
    /// position, and a start and an end position frame the rows:
    /// `ceil(h / merge) * (ceil(w / merge) + 1) + 2` positions. All of them
    /// carry the one image token id, and the vision model emits one
    /// embedding for each, so the span is still a bare placeholder run.
    DeepseekV41Letterbox {
        /// Smallest source area; a smaller image grows to it
        /// (`vision_config.min_pixels`).
        min_pixels: u64,
        /// Most span positions one image may take, the start, newline and
        /// end positions included (`vision_config.max_image_tokens`).
        max_span_tokens: u32,
    },
    /// LFM2-VL's `Lfm2VlImageProcessor`: a small image takes one
    /// `smart_resize` run; a large one is split into a grid of square tiles
    /// plus a thumbnail, each its own run inside the image's span.
    ///
    /// The thumbnail, or the single run, rounds each side to `patch * merge`
    /// and clamps the area between `min_image_tokens` and
    /// `max_image_tokens` merged tokens. An image is split when its rounded
    /// area passes `split_pixels` and `max_tiles > 1`; the grid is the
    /// `min_tiles..=max_tiles` aspect ratio nearest the image's.
    ///
    /// The span of a split image puts a marker token before each tile run
    /// and before the thumbnail run (see [`TileGrid`](crate::TileGrid)).
    /// Those markers are text tokens inside the run, so the run's
    /// placeholder positions have gaps; `token_count` is the placeholders
    /// alone.
    Lfm2VlTiles {
        /// Fewest merged tokens of the thumbnail or single run.
        min_image_tokens: u32,
        /// Most merged tokens of the thumbnail or single run.
        max_image_tokens: u32,
        /// Rounded area above which an image is split:
        /// `max_image_tokens * (patch * merge)^2 * max_pixels_tolerance`.
        split_pixels: u64,
        /// Fewest tiles of a split image's grid.
        min_tiles: u32,
        /// Most tiles of a split image's grid; `1` never splits.
        max_tiles: u32,
        /// A tile's side in pixels, a multiple of `patch * merge`.
        tile_size: u32,
        /// The marker before the tile in row 1, column 1. The marker of row
        /// `r`, column `c` (both from 1) is
        /// `tile_marker_base + (r - 1) * tile_marker_stride + (c - 1)`.
        tile_marker_base: i32,
        /// How many columns the marker table holds per row.
        tile_marker_stride: u32,
        /// The marker before the thumbnail run.
        thumbnail_marker: i32,
    },
}

/// How a model's video config lays a clip out, which decides the shape of the
/// layout call a caller has to make. Declared on every [`VisionConfig`]
/// ([`VisionConfig::video_layout`]) rather than inferred from its resize
/// strategy: MiniMax-M3 frames resize with the image strategy yet are laid out
/// per clip.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum VideoLayoutMode {
    /// Every sampled frame resizes independently of the others, so one
    /// `(width, height)` layout call describes the whole clip and each frame
    /// carries its own placeholder run (gemma4). A still-image config is
    /// `PerFrame` too: an image is one frame, laid out by
    /// [`VisionConfig::layout`].
    PerFrame,
    /// The clip resizes as a unit: the frame count enters the budget, so the
    /// clip is ONE encoder grid item with one `grid_thw` (Qwen3-VL). A caller
    /// must know the sampled frame count before it can ask for a token count.
    ///
    /// One grid item does NOT mean one prompt run. The clip expands to one run
    /// per TEMPORAL PATCH — `grid_t` of them, two frames each — with a
    /// timestamp label between consecutive runs, so a caller building the wire
    /// layout sends `grid_t` runs of `token_count` each and not a single run
    /// of their sum. The encoder-side grouping and the prompt-side runs are
    /// separate facts; see `max/mach/docs/qwen35-video-contract.md`.
    PerClip,
    /// Every frame resizes on its own (the config's strategy, at the clip's
    /// long side), consecutive frames pair into temporal groups, and the
    /// encoder attends within segments of at most `groups_per_segment`
    /// groups (MiniMax-M3). The prompt has one run per group, each preceded
    /// by a timestamp label; the engine encodes each segment as its own item,
    /// which [`VisionConfig::max_soft_tokens`] bounds as it bounds an image.
    /// Laid out by [`crate::minimax_m3::video::clip_layout`].
    PerSegmentedClip {
        /// Frames per temporal group (`temporal_patch_size`); an odd frame
        /// count is padded by repeating the last frame.
        temporal_patch_size: u32,
        /// Temporal groups per encoder attention segment
        /// (`vision_segment_max_frames`).
        groups_per_segment: u32,
    },
    /// The clip resizes as a unit onto one canvas, consecutive frames pair
    /// into temporal patches, and each patch is its own encoder item with its
    /// own run (GLM-5.3-Flash). The prompt has one run per patch, each
    /// followed by its timestamp label. Laid out by
    /// [`crate::glm5_next::video::clip_layout`].
    PerTemporalPatch,
}

/// One modality's full per-model config: the vision tower's sizing
/// (patch/merge/strategy) and how its image span tokens are sourced. Keeping the
/// span beside the sizing makes each modality config self-contained, so video
/// and audio configs carry their own spans (gemma4's video frames swap only the
/// placeholder; M3's do too). Held as data, not per-model code, so the layout
/// math and span construction stay model-generic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VisionConfig {
    /// `ViT` patch size in pixels.
    pub patch_size: u32,
    /// Spatial reduction: `merge_size^2` patches collapse into one LM token
    /// (M3 spatial-merge 2, gemma4 pooling 3).
    pub merge_size: u32,
    /// The tower's resize strategy and its parameters.
    pub strategy: ResizeStrategy,
    /// How this model's image span tokens (placeholder plus optional markers)
    /// are sourced: engine constants ([`SpanTokens::Static`]) or the checkpoint
    /// tokenizer ([`SpanTokens::FromTokenizer`]).
    pub span: SpanTokens,
    /// The markers this model's chat template renders around the placeholder
    /// for an image content part, and which [`VisionConfig::span`] therefore
    /// leaves out.
    ///
    /// `None` for a family whose template renders the bare placeholder, where
    /// `span` is complete for every caller. See [`TemplateMarkers`].
    #[serde(default)]
    pub template_markers: Option<TemplateMarkers>,
    /// How a clip laid out under this config is shaped, and so which layout
    /// entry point serves it. [`VideoLayoutMode::PerFrame`] for every image
    /// config.
    pub video_layout: VideoLayoutMode,
}

impl VisionConfig {
    /// The most soft tokens (placeholder-run length, and so embedding rows)
    /// one item under this config can produce, or `None` for Inkling's and
    /// Inkling 2's strategies, bounded only by the source pixel cap and the
    /// padded-grid cap, far past any inject buffer (the engine then sizes it
    /// from the chunked-prefill budget).
    ///
    /// `SmartResize`'s ceiling holds on BOTH branches, per-request hint or
    /// not: the layout mirrors MAX's `check_total_pixels` and rejects any
    /// resized grid whose area exceeds `max_pixels` (see `layout.rs`), so a
    /// successful layout never yields more than
    /// `max_pixels / (patch^2 * merge^2)` tokens. The bound is tight for an
    /// area-only tower (a large square resizes to exactly `max_pixels`), and
    /// for MiniMax-M3 at its largest hinted tier: a 3584 long side reaches the
    /// cap exactly (16,384 rows), while the default 2016 tier peaks at 5,329.
    ///
    /// For a [`VideoLayoutMode::PerSegmentedClip`] config the item is one
    /// encoder segment, not one frame: a frame's run can reach this ceiling
    /// (the frame resize ends in the same area budget), and the clip layout
    /// refuses a segment whose runs together pass it, so the figure bounds a
    /// segment as it bounds an image.
    #[must_use]
    pub fn max_soft_tokens(&self) -> Option<u32> {
        match self.strategy {
            // A newline per merged row adds at most one token per cell.
            ResizeStrategy::SmartResize {
                max_pixels,
                newline_per_row: true,
                ..
            } => {
                let cells = max_pixels / u64::from(self.patch_size * self.merge_size).pow(2);
                u32::try_from(2 * cells).ok()
            }
            // Both smart-resize strategies reduce to the same arithmetic, for
            // different reasons, which is why they share an arm.
            //
            // For an image the budget bounds `h_bar * w_bar` directly, so
            // `max_pixels / (patch^2 * merge^2)` is the tight bound.
            //
            // For a CLIP it is tight for a subtler reason. A clip's patch rows
            // are `t_bar * h_bar * w_bar` over `temporal_patch * patch^2`, so
            // dividing by `temporal_patch` looks right and is not: the
            // reference scales the frame by a beta formed from the RAW frame
            // count while the budget it checks uses the PADDED `t_bar`, so an
            // odd count overshoots by that padding. One frame pads to `t_bar`
            // 2 with the spatial dimensions chosen as though `t` were 1, which
            // cancels the divisor exactly. A ceiling that kept it would report
            // half the reachable count -- a 1-frame 4096x4096 clip yields
            // 24336 against a 12288 ceiling, and a caller sizing an inject
            // buffer from it would under-allocate.
            ResizeStrategy::SmartResize { max_pixels, .. }
            | ResizeStrategy::VideoSmartResize { max_pixels, .. } => {
                let patch = u64::from(self.patch_size) * u64::from(self.patch_size);
                let merge = u64::from(self.merge_size) * u64::from(self.merge_size);
                Some((max_pixels / (patch * merge)) as u32)
            }
            ResizeStrategy::KimiK3Navit {
                patch_limit_on_one_side,
                ..
            } => {
                // This is a safe allocation ceiling, not the floor budget's
                // token count: padding can cross that nominal budget.
                let cells = patch_limit_on_one_side / self.merge_size;
                cells.checked_mul(cells)
            }
            ResizeStrategy::AspectRatioPreserving { max_patches } => {
                Some(max_patches / (self.merge_size * self.merge_size))
            }
            ResizeStrategy::InklingPatchRows { .. } | ResizeStrategy::Inkling2Blocks => None,
            // Both budgets already ARE merged-token counts: a muse grid at
            // the cap is `max_tokens` tokens exactly, and GLM's over-budget
            // search keeps the aligned canvas within it.
            ResizeStrategy::MuseSmartResize { max_tokens } => Some(max_tokens),
            // A temporal patch past the entry cap is laid out at the cap.
            ResizeStrategy::Glm5NextSmartResize {
                max_tokens,
                max_entry_tokens,
                ..
            } => Some(if max_entry_tokens == 0 {
                max_tokens
            } else {
                max_tokens.min(max_entry_tokens)
            }),
            // Tight: a long strip shrinks to a span of exactly the cap.
            ResizeStrategy::DeepseekV41Letterbox {
                max_span_tokens, ..
            } => Some(max_span_tokens),
            ResizeStrategy::Lfm2VlTiles {
                max_image_tokens,
                max_tiles,
                tile_size,
                ..
            } => {
                // A split image is its tiles and a thumbnail of at most the
                // single-run budget.
                let side = tile_size / (self.patch_size * self.merge_size);
                let tiles = max_tiles.checked_mul(side.checked_mul(side)?)?;
                tiles.checked_add(max_image_tokens)
            }
        }
    }

    /// How a clip under this config must be laid out: the declared
    /// [`video_layout`](Self::video_layout). `PerFrame` configs need no frame
    /// count; `PerClip` and `PerSegmentedClip` ones lay the sampled clip out as
    /// a unit.
    #[must_use]
    pub fn video_layout_mode(&self) -> VideoLayoutMode {
        self.video_layout
    }
}

/// The most media items of each kind one request may carry. The engine and
/// the orchestrator both check a request against its model's caps before any
/// item is fetched, decoded or preprocessed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaCountCaps {
    /// Images per request.
    pub images: usize,
    /// Videos per request.
    pub videos: usize,
    /// Items of either kind per request.
    pub items: usize,
}

impl MediaCountCaps {
    /// The caps of a model whose MAX tokenizer declares none: 16 items of
    /// either kind.
    pub const DEFAULT: Self = Self::uniform(16);

    /// One cap of `items` for images, videos and their sum.
    #[must_use]
    pub const fn uniform(items: usize) -> Self {
        Self {
            images: items,
            videos: items,
            items,
        }
    }

    /// Separate image and video caps with no further bound on their sum, as
    /// MAX's tokenizers declare them (`max_images_per_request`,
    /// `max_videos_per_request`).
    #[must_use]
    pub const fn per_kind(images: usize, videos: usize) -> Self {
        Self {
            images,
            videos,
            items: images.saturating_add(videos),
        }
    }

    /// Checks a request's counts: images first, then videos, then the sum. A
    /// kind's cap no tighter than the sum's is reported as the sum's, so a
    /// [`uniform`](Self::uniform) cap always names media items.
    ///
    /// # Errors
    /// The first cap the request is over.
    pub fn check(&self, images: usize, videos: usize) -> Result<(), MediaCountExceeded> {
        let over = |kind, count, limit| {
            (count > limit).then_some(MediaCountExceeded { kind, count, limit })
        };
        let kind = |kind, count, limit| {
            if limit < self.items {
                over(kind, count, limit)
            } else {
                None
            }
        };
        match kind(MediaCountKind::Images, images, self.images)
            .or_else(|| kind(MediaCountKind::Videos, videos, self.videos))
            .or_else(|| {
                over(
                    MediaCountKind::Items,
                    images.saturating_add(videos),
                    self.items,
                )
            }) {
            Some(exceeded) => Err(exceeded),
            None => Ok(()),
        }
    }
}

/// Which of [`MediaCountCaps`]' caps a request is over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaCountKind {
    /// [`MediaCountCaps::images`].
    Images,
    /// [`MediaCountCaps::videos`].
    Videos,
    /// [`MediaCountCaps::items`].
    Items,
}

impl MediaCountKind {
    /// The plural noun an error names the cap by.
    #[must_use]
    pub fn noun(self) -> &'static str {
        match self {
            Self::Images => "images",
            Self::Videos => "videos",
            Self::Items => "media items",
        }
    }
}

/// A request over one of its model's [`MediaCountCaps`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaCountExceeded {
    /// The cap the request is over.
    pub kind: MediaCountKind,
    /// What the request carries of that kind.
    pub count: usize,
    /// The cap.
    pub limit: usize,
}

impl std::fmt::Display for MediaCountExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "too many {} in request: {} exceeds the limit of {}",
            self.kind.noun(),
            self.count,
            self.limit
        )
    }
}

impl std::error::Error for MediaCountExceeded {}

/// A registered model's profile: its name and its per-modality configs (an
/// audio config joins as a field here when that modality lands, carrying its
/// own span). Resolve one with [`profile`] at startup, or parse a pipeline
/// artifact's with [`crate::VisionConfigFile::parse`], and call its methods
/// per request rather than re-looking-up the name each time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Profile {
    /// Empty for a profile parsed from an artifact, which names no model.
    pub(crate) name: &'static str,
    pub(crate) vision: VisionConfig,
    /// Per-frame layout config for a sampled video frame. `None` for a family
    /// that serves no video, which makes a video request a typed rejection
    /// rather than a silent "no video" from a missed name lookup.
    pub(crate) video: Option<VisionConfig>,
    /// Per-image encoded-byte cap (`0` = unbounded); see [`Profile::max_image_bytes`].
    pub(crate) image_max_bytes: u64,
    /// Per-video encoded-byte cap (`0` = unbounded); see [`Profile::max_video_bytes`].
    pub(crate) video_max_bytes: u64,
    /// Per-request item caps; see [`Profile::media_count_caps`].
    pub(crate) media_counts: MediaCountCaps,
}

impl Profile {
    /// The model's registry name (a stable family key, not a checkpoint path),
    /// or empty for a profile parsed from an artifact.
    #[must_use]
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// The model's vision config: tower sizing, resize strategy, and image span
    /// source.
    #[must_use]
    pub fn vision(&self) -> VisionConfig {
        self.vision
    }

    /// The model's per-frame VIDEO config, or `None` for a family that serves
    /// no video. Same tower as [`vision`](Profile::vision) for gemma4, but a
    /// frame's soft-token budget is a quarter of a still image's, so laying a
    /// frame out under the image config would produce four times the
    /// embeddings the router spliced placeholders for.
    #[must_use]
    pub fn video(&self) -> Option<VisionConfig> {
        self.video
    }

    /// The per-image encoded-byte cap for this model, or `0` for "unbounded".
    /// This is the media-blind admission boundary — an image larger than this
    /// routes media-blind — so it must mirror the engine's own per-model cap, or
    /// the same image is admitted by one side and dropped by the other. Values
    /// track MAX's per-model tokenizer `ClassVar`s (`max_image_bytes`). It caps
    /// the raw encoded bytes, not pixels, and does not change the `content_key`.
    #[must_use]
    pub fn max_image_bytes(&self) -> u64 {
        self.image_max_bytes
    }

    /// The per-video encoded-byte cap for this model, or `0` for "unbounded".
    /// The video sibling of [`max_image_bytes`](Profile::max_image_bytes), used
    /// once this pipeline lays out video (MAX keys video on its own, larger cap).
    #[must_use]
    pub fn max_video_bytes(&self) -> u64 {
        self.video_max_bytes
    }

    /// How many images and videos one request may carry. Values track MAX's
    /// per-model tokenizer `ClassVar`s (`max_images_per_request`,
    /// `max_videos_per_request`); a family that declares none keeps
    /// [`MediaCountCaps::DEFAULT`].
    #[must_use]
    pub fn media_count_caps(&self) -> MediaCountCaps {
        self.media_counts
    }

    /// How this model's image span tokens are sourced. [`SpanTokens::Static`]
    /// carries the constant ids directly; [`SpanTokens::FromTokenizer`] means
    /// they must be resolved from the loaded tokenizer before a span can be
    /// built.
    #[must_use]
    pub fn image_span(&self) -> SpanTokens {
        self.vision.span
    }

    /// The size class folded into the prefix-cache *routing* hash for one
    /// image, given the per-request `max_long_side_pixel` hint (`None` if
    /// absent). It must separate any two hints that [`Profile::image_layout`]
    /// would resize differently, or the same bytes at two resolutions alias to
    /// one `content_key` (a wrong-embedding cache hit). The tier on the engine
    /// wire is a different value: `0` for a hint-free item, and for a hinted
    /// M3 item
    /// [`LayoutHint::content_key_tier`](crate::minimax_m3::LayoutHint::content_key_tier).
    ///
    /// `SmartResize` towers mirror the resize gate in [`Profile::image_layout`]:
    /// a positive hint keys on the effective long side (clamped to `u32::MAX`,
    /// as the layout does); an absent hint keys on the tower default long side;
    /// a present non-positive hint selects the area-budget branch — a different
    /// layout than the default long side — and so keys on the distinct sentinel
    /// `0`. An area-only tower (default long side `0`) ignores the hint and has
    /// exactly one layout per image, so it keys on the constant `0` — which is
    /// also the tier every deployed wire-key producer folds, so such a model
    /// needs no per-model tier threading in the engine's ingest check.
    /// `AspectRatioPreserving` towers have no per-request size knob and key
    /// on the soft-token budget (`max_patches / merge_size^2`).
    #[must_use]
    pub fn content_key_tier(&self, max_long_side_pixel: Option<i64>) -> u64 {
        match self.vision.strategy {
            // An area-only tower (default long side 0) has exactly one layout
            // per image, so it keys on the constant 0 -- which is also the tier
            // every deployed wire-key producer folds.
            //
            // `VideoSmartResize` shares that arm rather than getting its own:
            // it is unreachable here (this reads the IMAGE config, and no family
            // sizes stills by a clip budget), and were it ever reached it would
            // want the same constant.
            ResizeStrategy::SmartResize {
                default_max_long_side_pixel: 0,
                ..
            }
            | ResizeStrategy::VideoSmartResize { .. }
            // Muse, Kimi K3, Inkling, Inkling 2, GLM, DeepSeek-V4.1 and LFM2-VL
            // take no size hint either: one layout per image.
            | ResizeStrategy::MuseSmartResize { .. }
            | ResizeStrategy::KimiK3Navit { .. }
            | ResizeStrategy::InklingPatchRows { .. }
            | ResizeStrategy::Inkling2Blocks
            | ResizeStrategy::Glm5NextSmartResize { .. }
            | ResizeStrategy::DeepseekV41Letterbox { .. }
            | ResizeStrategy::Lfm2VlTiles { .. } => 0,
            ResizeStrategy::SmartResize {
                default_max_long_side_pixel,
                ..
            } => match max_long_side_pixel {
                // Positive hint: the long-side branch. Clamp to `u32::MAX` as
                // `image_layout` does — a larger value already pins the long
                // side, so the clamp cannot change the grid.
                Some(v) if v > 0 => v.min(i64::from(u32::MAX)) as u64,
                // Present non-positive hint: `image_layout` routes this to the
                // area-budget branch (a different layout than the default long
                // side), independent of the hint value. Key it on a sentinel
                // distinct from every long-side tier so it cannot alias with an
                // absent hint.
                Some(_) => 0,
                // Absent hint: the tower default long side.
                None => u64::from(default_max_long_side_pixel),
            },
            ResizeStrategy::AspectRatioPreserving { max_patches } => {
                let merge = u64::from(self.vision.merge_size);
                u64::from(max_patches) / (merge * merge)
            }
        }
    }

    /// The largest placeholder run a single media item can produce for this
    /// model, across its modalities — the per-item ceiling on the embedding
    /// rows one image, or one sampled video frame, contributes (a video item
    /// owns one run per frame, each laid out under the smaller video config;
    /// under [`VideoLayoutMode::PerSegmentedClip`] the engine item is one
    /// encoder segment of several runs, bounded the same way).
    /// Sizes the engine's inject-buffer admission bound. `None` when any
    /// served modality has no static ceiling
    /// ([`VisionConfig::max_soft_tokens`]).
    #[must_use]
    pub fn max_item_rows(&self) -> Option<u32> {
        let image = self.vision.max_soft_tokens()?;
        match self.video {
            None => Some(image),
            Some(video) => Some(image.max(video.max_soft_tokens()?)),
        }
    }
}

/// The model registry. Adding a model is one entry here. Names are the stable,
/// self-describing family keys the encoder is launched with (`--model`).
static REGISTRY: &[Profile] = &[
    // max_private/minimax_m3/image_preprocessing.py + video_validation.py
    Profile {
        name: "minimax-m3",
        vision: VisionConfig {
            patch_size: 14,
            merge_size: 2,
            strategy: ResizeStrategy::SmartResize {
                min_pixels: 4 * 28 * 28,           // DEFAULT_MIN_PIXELS = 3136
                max_pixels: 3584 * 3584,           // DEFAULT_MAX_PIXELS = 12_845_056
                min_short_side_pixel: 112,         // MIN_SHORT_SIDE_PIXEL
                default_max_long_side_pixel: 2016, // IMAGE_DEFAULT_MAX_LONG_SIDE_PIXEL
                newline_per_row: false,
            },
            // 200029 + N x 200025 + 200030: MAX's tokenizer wraps every image
            // run in the begin/end-of-image markers
            // (max_private/minimax_m3/vision_tokenizer.py
            // `expand_image_placeholders`), so they belong to the span.
            span: SpanTokens::Static(minimax_m3::IMAGE_SPAN),
            // The chat template renders the bare `]<]image[>[`; the markers
            // above are the tokenizer's, so `span` is the whole substitution
            // for every caller.
            template_markers: None,
            video_layout: VideoLayoutMode::PerFrame,
        },
        // Frames resize one by one at the clip's long side and pair into
        // temporal groups; the engine encodes each attention segment of four
        // groups as its own item. Laid out by
        // `minimax_m3::video::clip_layout`, not `VisionConfig::layout`.
        video: Some(minimax_m3::video::VIDEO_CONFIG),
        // Per-kind encoded-byte caps, from the MiniMax-M3 tokenizer ClassVars
        // in max_private/minimax_m3/vision_tokenizer.py: `max_image_bytes`
        // (image 64 MiB) and `max_video_bytes` (video 512 MiB, =
        // VIDEO_MAX_BYTES in video_validation.py).
        // Mirrors MAX; change here if the "50 MB URL/base64" policy is confirmed.
        image_max_bytes: 64 << 20,  // 67_108_864
        video_max_bytes: 512 << 20, // 536_870_912
        // vision_tokenizer.py `max_images_per_request` and
        // `max_videos_per_request`, the vendor's IMAGE_MAX_COUNT and
        // VIDEO_MAX_COUNT (video_validation.py).
        media_counts: MediaCountCaps::per_kind(200, 20),
    },
    // max/python/max/pipelines/architectures/gemma4_modulev3/{image_processor,processing_utils}.py
    Profile {
        name: "gemma4",
        vision: VisionConfig {
            patch_size: 16,
            merge_size: 3, // pooling_kernel_size
            strategy: ResizeStrategy::AspectRatioPreserving {
                max_patches: 280 * 9, // max_soft_tokens(280) * pooling^2(9) = 2520
            },
            // image/boi/eoi ids are read from the checkpoint config at load time
            // (gemma4/tokenizer.py _require_attr), not constants, so resolve them
            // from the loaded tokenizer. The marker *strings* are the
            // checkpoint-independent part we can pin; `resolve_image_span` maps
            // them to ids via the tokenizer. Names follow gemma4's convention:
            // `<|image>` = begin, `<|image|>` = placeholder, `<image|>` = end.
            span: SpanTokens::FromTokenizer(SpanMarkers {
                image: "<|image|>",
                begin: Some("<|image>"),
                end: Some("<image|>"),
            }),
            // gemma4's chat template renders the bare `<|image|>` for an image
            // part and no markers, so `span` carries them and is complete for
            // every caller.
            template_markers: None,
            video_layout: VideoLayoutMode::PerFrame,
        },
        // max/python/max/pipelines/architectures/gemma4_modulev3/video_processor.py — one
        // sampled VIDEO FRAME. Same tower and the very same resize function as
        // the image config; only the soft-token budget differs
        // (`Gemma4VideoProcessor` defaults `max_soft_tokens` to 70 against the
        // image processor's 280), so a frame is a config rather than new code.
        //
        // 70 is a ceiling, not the answer: a 16:9 frame lands on 66 soft
        // tokens, 4:3 on 63, square on 64. Compute per frame; never assume the
        // budget.
        //
        // Kept value-identical to the gemma4 video config in mammoth's
        // `rust/multimodal`, because a per-frame token count that disagrees
        // between the two makes every video request fail its own
        // declared-count assertion.
        video: Some(VisionConfig {
            patch_size: 16,
            merge_size: 3, // pooling_kernel_size
            strategy: ResizeStrategy::AspectRatioPreserving {
                max_patches: 70 * 9, // max_soft_tokens(70) * pooling^2(9) = 630
            },
            // Frames reuse the image begin/end markers and differ only in the
            // placeholder, matching the checkpoint's `video_token_id` 258884.
            span: SpanTokens::FromTokenizer(SpanMarkers {
                image: "<|video|>",
                begin: Some("<|image>"),
                end: Some("<image|>"),
            }),
            template_markers: None,
            video_layout: VideoLayoutMode::PerFrame,
        }),
        // gemma4 sets no per-model IMAGE byte cap in MAX (no tokenizer
        // ClassVar), so images stay unbounded here too; only a server-global
        // override can cap them. Video keeps its own 64 MiB gate, independent
        // of the transport's limit. An
        // unbounded value would leave any future non-gRPC caller (an encoder
        // service, a file path) with no decompression-bomb byte gate at all.
        // Enforced by the video preprocessor before demux.
        image_max_bytes: 0,
        video_max_bytes: 64 << 20, // 67_108_864
        media_counts: MediaCountCaps::DEFAULT,
    },
    // max/python/max/pipelines/architectures/qwen3vl_moe/tokenizer.py
    // (qwen3vl_image_preprocessing) over qwen3vl_moe/data_processing.py's
    // smart_resize. The image path always takes the area-budget branch: MAX
    // calls smart_resize with min/max_pixels only, never a long side, so the
    // long-side branch is disabled here (default 0) and hints are ignored.
    Profile {
        name: "qwen3_5",
        vision: VisionConfig {
            patch_size: 16,
            merge_size: 2, // spatial_merge_size
            strategy: ResizeStrategy::SmartResize {
                min_pixels: 65536,       // preprocessor_config.json size.shortest_edge = 256^2
                max_pixels: 16777216,    // size.longest_edge = 4096^2
                min_short_side_pixel: 0, // unused: no long-side branch
                default_max_long_side_pixel: 0, // 0 = area budget only
                newline_per_row: false,
            },
            // image_token_id 248056 (`<|image_pad|>`) is a config constant
            // shared by the family's checkpoints. The expansion carries no
            // markers: the chat template supplies `<|vision_start|>` /
            // `<|vision_end|>` (248053/248054) as literal text around the one
            // `<|image_pad|>` MAX expands, so the span spliced per image is
            // the bare placeholder run.
            span: SpanTokens::Static(SpanSpec {
                image_token_id: 248056,
                begin_marker: None,
                end_marker: None,
            }),
            // The chat template's image branch renders
            // `<|vision_start|><|image_pad|><|vision_end|>` verbatim
            // (`chat_template.jinja` on RadixArk/Qwen3.8-27B-NVFP4), so MAX
            // substitutes only the pad run and `span` carries no markers. A
            // caller that injects `<|image_pad|>` as *text* takes the
            // template's text branch instead, which emits the text and
            // nothing else — so it has to splice these itself.
            template_markers: Some(TemplateMarkers {
                begin: 248053,
                end: 248054,
            }),
            video_layout: VideoLayoutMode::PerFrame,
        },
        // transformers `Qwen3VLVideoProcessor` (the checkpoint's declared
        // `video_processor_type`), parameterized by its own
        // `video_preprocessor_config.json` rather than the image config: the
        // clip budget is `size.shortest_edge`/`longest_edge` there, which are
        // far wider than the image pair (4096 / 25165824 against 65536 /
        // 16777216) because the budget spans every frame at once.
        //
        // This is a PerClip config: `t_bar * h_bar * w_bar` is what the budget
        // bounds, so the frame count changes the per-frame resize. Laying a
        // qwen3_5 clip out frame-by-frame silently produces the wrong token
        // count — 7040 tokens at 16 frames of 720x1280 against 11520 at 32 —
        // which is why `VideoLayoutMode` exists.
        video: Some(VisionConfig {
            patch_size: 16,
            merge_size: 2,
            strategy: ResizeStrategy::VideoSmartResize {
                temporal_patch_size: 2,
                min_pixels: 4096, // video_preprocessor_config size.shortest_edge
                max_pixels: 25_165_824, // size.longest_edge
            },
            // `<|video_pad|>` 248057, the checkpoint's `video_token_id`, the
            // video twin of the image path's 248056. Markers stay absent for
            // the same reason: the chat template supplies
            // `<|vision_start|>`/`<|vision_end|>` as literal text, so the
            // spliced span is the bare placeholder run.
            span: SpanTokens::Static(SpanSpec {
                image_token_id: 248057,
                begin_marker: None,
                end_marker: None,
            }),
            // The template's video branch renders
            // `<|vision_start|><|video_pad|><|vision_end|>` verbatim, the same
            // markers as its image branch around the video pad, so a caller
            // injecting the pad as text has the same splicing to do.
            template_markers: Some(TemplateMarkers {
                begin: 248053,
                end: 248054,
            }),
            video_layout: VideoLayoutMode::PerClip,
        }),
        // MAX's qwen3vl tokenizer declares no per-model byte-cap ClassVars, so
        // images stay unbounded like gemma4's. Video carries the largest cap in
        // the registry, and the engine's wire limit is sized above it rather
        // than the other way round, so a clip at exactly this size still gets
        // this typed rejection instead of an opaque transport error. An
        // unbounded value would leave a future non-gRPC caller with no
        // decompression-bomb gate at all. Real lecture clips run to hundreds of
        // MiB, so a cap sized for images would reject many of them.
        image_max_bytes: 0,
        video_max_bytes: 512 << 20, // 536_870_912
        media_counts: MediaCountCaps::DEFAULT,
    },
    // max/python/max/pipelines/architectures/muse_glimmer/image_processor.py.
    // Images only: Muse Glimmer raises on video inputs (tokenizer.py
    // `new_context`), so no video config and the wire never reaches one.
    Profile {
        name: "muse",
        vision: VisionConfig {
            patch_size: 14,
            merge_size: 2,
            strategy: ResizeStrategy::MuseSmartResize {
                max_tokens: 4096, // processor_config.json max_image_tokens
            },
            // `<|patch|>` (200092) is the placeholder MAX's processor expands
            // into `<|image_start|>`, the patch run and `<|image_end|>`; the
            // ids are checkpoint-driven (`config.json` image_token_id), so
            // resolve them from the loaded tokenizer like gemma4's.
            span: SpanTokens::FromTokenizer(SpanMarkers {
                image: "<|patch|>",
                begin: Some("<|image_start|>"),
                end: Some("<|image_end|>"),
            }),
            // The chat template writes one bare `<|patch|>` per image and the
            // processor expands it in place, so the span is complete for
            // every caller.
            template_markers: None,
            video_layout: VideoLayoutMode::PerFrame,
        },
        video: None,
        // Muse's tokenizer sets no per-model image byte cap (no MAX
        // ClassVar); the shared decompression-bomb pixel guard still applies.
        image_max_bytes: 0,
        video_max_bytes: 0,
        media_counts: MediaCountCaps::DEFAULT,
    },
    // max/python/max/pipelines/architectures/inkling/processor.py. Images
    // only: the processor takes no video.
    Profile {
        name: "inkling",
        vision: VisionConfig {
            patch_size: 40,
            merge_size: 1,
            strategy: ResizeStrategy::InklingPatchRows {
                max_upscale: 2,
                upscale_long_edge: 2048,
            },
            // processor_config.json `image_token`; the processor grows the
            // single placeholder into one per patch and adds no markers.
            span: SpanTokens::FromTokenizer(SpanMarkers {
                image: "<|unused_200054|>",
                begin: None,
                end: None,
            }),
            // The template frames each image part as its own message chunk,
            // `<|content_image|>` before the placeholder and `<|end_message|>`
            // after it. That is no begin/end pair a caller adds around a run:
            // a caller injecting the placeholder as text gets a text chunk and
            // must retag it, which the orchestrator's vision family does.
            template_markers: None,
            video_layout: VideoLayoutMode::PerFrame,
        },
        video: None,
        // MAX sets no Inkling image byte cap; the pixel guard still applies.
        image_max_bytes: 0,
        video_max_bytes: 0,
        media_counts: MediaCountCaps::DEFAULT,
    },
    // max/python/max/pipelines/architectures/glm5_next/{image_processor,
    // tokenizer}.py, with the checkpoint's `processor_config.json`
    // `image_processor` values, and its `video_processor` ones for video: one
    // placeholder run per temporal patch with second labels.
    Profile {
        name: "glm5_next",
        vision: VisionConfig {
            patch_size: 14,
            merge_size: 2,
            strategy: ResizeStrategy::Glm5NextSmartResize {
                temporal_patch_size: 2,
                min_tokens: 16,
                max_tokens: 8000,
                max_entry_tokens: 0,
            },
            // `<|image|>` 154854 (`config.json` image_token_id). MAX widens
            // the one placeholder the template renders in place and adds no
            // markers of its own, so the spliced span is the bare run.
            span: SpanTokens::Static(SpanSpec {
                image_token_id: 154854,
                begin_marker: None,
                end_marker: None,
            }),
            // The chat template's image branch renders
            // `<|begin_of_image|><|image|><|end_of_image|>` (154830/154831),
            // so a caller that injects `<|image|>` as text supplies them.
            template_markers: Some(TemplateMarkers {
                begin: 154830,
                end: 154831,
            }),
            video_layout: VideoLayoutMode::PerFrame,
        },
        video: Some(crate::glm5_next::video::VIDEO_CONFIG),
        // GLM's tokenizer sets no per-model image byte cap.
        image_max_bytes: 0,
        video_max_bytes: 0,
        // MAX's GLM tokenizer caps images at `max_length // min_image_tokens`,
        // which depends on the serving length, so the router keeps the default.
        media_counts: MediaCountCaps::DEFAULT,
    },
    // max/python/max/pipelines/architectures/deepseekV41/image_processor.py,
    // with the checkpoint's `vision_config`. Images only: the tokenizer
    // refuses video.
    Profile {
        name: "deepseek-v41",
        vision: VisionConfig {
            patch_size: 14,
            merge_size: 3, // the aligner's downsample_ratio
            strategy: ResizeStrategy::DeepseekV41Letterbox {
                min_pixels: 295_936,   // 544^2
                max_span_tokens: 1024, // max_image_tokens
            },
            // MAX grows the placeholder into a run of `token_count` copies,
            // the start, newline and end positions included, so the span has
            // no markers. 129264 (`<｜deepseek_image｜>`) is `image_token_id`
            // in the 1017 and the NVFP4 checkpoints. The token is not a
            // special token, so a lookup in a vocabulary's specials cannot
            // find it.
            span: SpanTokens::Static(SpanSpec {
                image_token_id: 129264,
                begin_marker: None,
                end_marker: None,
            }),
            // The V4.1 encoder writes the bare placeholder for an image block.
            template_markers: None,
            video_layout: VideoLayoutMode::PerFrame,
        },
        video: None,
        // MAX sets no DeepSeek-V4.1 image byte cap.
        image_max_bytes: 0,
        video_max_bytes: 0,
        // MAX's DeepSeek-V4.1 tokenizer caps images only by a per-deployment
        // `max_images_per_request` override, so the router keeps the default.
        media_counts: MediaCountCaps::DEFAULT,
    },
];

/// Resolves a model name to its [`Profile`], or `None` if unregistered. Called
/// once at startup; the returned reference is `'static`. An unknown model is
/// handled here (a `None`), so the per-image layout and routing methods never
/// have to account for one.
#[must_use]
pub fn profile(model: &str) -> Option<&'static Profile> {
    REGISTRY.iter().find(|p| p.name == model)
}

/// The per-frame video config for the named model, or `None` when the model is
/// unregistered or serves no video. [`profile`] then [`Profile::video`];
/// mammoth's `rust/multimodal` exposes the same lookup, so the shared
/// `video.rs` tests read identically in both crates.
#[must_use]
pub fn video_config_for(model: &str) -> Option<VisionConfig> {
    profile(model).and_then(Profile::video)
}

/// The names of every registered model, for diagnostics and callers that want
/// to validate a model up front.
pub fn registered_models() -> impl Iterator<Item = &'static str> {
    REGISTRY.iter().map(|p| p.name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_lookup() {
        assert!(profile("minimax-m3").is_some());
        assert!(profile("gemma4").is_some());
        assert!(profile("qwen3_5").is_some());
        assert!(profile("nope").is_none());
        // Video is a field on the model's profile, not a sibling entry.
        assert!(profile("gemma4-video").is_none());
        let names: Vec<_> = registered_models().collect();
        assert!(names.contains(&"minimax-m3"));
        assert!(names.contains(&"gemma4"));
        assert!(names.contains(&"qwen3_5"));
        assert!(names.contains(&"muse"));
        assert!(names.contains(&"inkling"));
        assert!(names.contains(&"deepseek-v41"));
    }

    /// The `deepseek-v41` profile: the checkpoint's `vision_config` (patch 14,
    /// `downsample_ratio` 3, `min_pixels` 295936, `max_image_tokens` 1024),
    /// images only, and a bare run of `image_token_id` 129264.
    #[test]
    fn deepseek_v41_profile_is_images_only_with_a_bare_static_span() {
        let ds = profile("deepseek-v41").expect("deepseek-v41 is registered");
        let vision = ds.vision();
        assert_eq!((vision.patch_size, vision.merge_size), (14, 3));
        assert_eq!(
            vision.strategy,
            ResizeStrategy::DeepseekV41Letterbox {
                min_pixels: 295_936,
                max_span_tokens: 1024,
            }
        );
        assert_eq!(
            ds.image_span(),
            SpanTokens::Static(SpanSpec {
                image_token_id: 129264,
                begin_marker: None,
                end_marker: None,
            })
        );
        assert_eq!(vision.template_markers, None);
        assert!(ds.video().is_none(), "DeepSeek-V4.1 refuses video");
        assert_eq!((ds.max_image_bytes(), ds.max_video_bytes()), (0, 0));
        assert_eq!(ds.media_count_caps(), MediaCountCaps::DEFAULT);
        // The span cap bounds the embedding rows, delimiters included.
        assert_eq!(ds.max_item_rows(), Some(1024));
        // No size hint: one layout per image, so one routing tier.
        assert_eq!(ds.content_key_tier(None), 0);
        assert_eq!(ds.content_key_tier(Some(1008)), 0);
    }

    /// The `muse` profile: Muse Glimmer's tower constants from
    /// `processor_config.json` (patch 14, merge 2, `max_image_tokens` 4096),
    /// images only, and a `<|patch|>` placeholder framed by
    /// `<|image_start|>`/`<|image_end|>`, all resolved from the served
    /// checkpoint's tokenizer.
    #[test]
    fn muse_profile_is_images_only_with_a_tokenizer_resolved_span() {
        let muse = profile("muse").expect("muse is registered");
        let vision = muse.vision();
        assert_eq!((vision.patch_size, vision.merge_size), (14, 2));
        assert!(matches!(
            vision.strategy,
            ResizeStrategy::MuseSmartResize { max_tokens: 4096 }
        ));
        assert_eq!(
            vision.span,
            SpanTokens::FromTokenizer(SpanMarkers {
                image: "<|patch|>",
                begin: Some("<|image_start|>"),
                end: Some("<|image_end|>"),
            })
        );
        assert_eq!(vision.template_markers, None);
        assert!(muse.video().is_none(), "Muse Glimmer rejects video");
        assert_eq!(muse.max_image_bytes(), 0);
        assert_eq!(muse.max_video_bytes(), 0);
        assert_eq!(muse.vision().max_soft_tokens(), Some(4096));
        // Hint-free tower: one layout per image, so one routing tier.
        assert_eq!(muse.content_key_tier(None), 0);
        assert_eq!(muse.content_key_tier(Some(1234)), 0);
    }

    /// Soft-token counts and merged grids of the 448x448, 224x896 and
    /// 1920x1080 images Muse Spark's parity runs used, as MAX's
    /// `muse_glimmer/image_processor.py` `smart_resize` gives them
    /// (`grid_h * grid_w / 4`).
    #[test]
    fn muse_layouts_match_max_for_the_spark_parity_images() {
        let muse = profile("muse").expect("muse is registered");
        for (w, h, grid, tokens) in [
            (448, 448, (32, 32), 256),
            (896, 224, (16, 64), 256),
            (1920, 1080, (78, 138), 2691),
        ] {
            let layout = muse.image_layout(w, h, None).unwrap();
            assert_eq!((layout.grid_h, layout.grid_w), grid, "{w}x{h}");
            assert_eq!(layout.token_count, tokens, "{w}x{h}");
            assert_eq!((grid.0 / 2) * (grid.1 / 2), tokens, "{w}x{h} merged grid");
        }
    }

    /// The reference layout tie-breaks MAX's `smart_resize` makes: a square's
    /// floor/ceil tie, a probe collision in the candidate set, and the
    /// long-side fallback.
    #[test]
    fn muse_layout_tie_breaks_match_the_reference() {
        let muse = profile("muse").expect("muse is registered");
        // 500x500 pins the floor tie; 1896x2133 pins a probe collision.
        for (w, h, grid) in [(500, 500, (34, 34)), (1896, 2133, (134, 120))] {
            let layout = muse.image_layout(w, h, None).unwrap();
            assert_eq!((layout.grid_h, layout.grid_w), grid, "{w}x{h}");
        }
        // Rounding the short side up can leave no candidate within the
        // token cap, so the fallback caps the long side: patch grid (2, 8192).
        let layout = muse.image_layout(1_000_000, 1, None).unwrap();
        assert_eq!((layout.grid_h, layout.grid_w), (2, 8192));
        assert_eq!(layout.token_count, 4096);
    }

    #[test]
    fn video_config_is_explicit_per_family() {
        // gemma4 serves video: same tower, quarter budget, video placeholder.
        let video = profile("gemma4").unwrap().video().expect("gemma4 video");
        assert_eq!((video.patch_size, video.merge_size), (16, 3));
        assert!(matches!(
            video.strategy,
            ResizeStrategy::AspectRatioPreserving { max_patches: 630 }
        ));
        assert_eq!(
            video.span,
            SpanTokens::FromTokenizer(SpanMarkers {
                image: "<|video|>",
                begin: Some("<|image>"),
                end: Some("<image|>"),
            })
        );
        // M3 serves video as segmented clips: frames resize with the image
        // strategy at the clip's long side, two frames to a group, four
        // groups to an encoder segment.
        let m3_video = profile("minimax-m3").unwrap().video().expect("M3 video");
        assert_eq!(
            m3_video.video_layout_mode(),
            VideoLayoutMode::PerSegmentedClip {
                temporal_patch_size: 2,
                groups_per_segment: 4,
            }
        );
        assert_eq!(m3_video.span, SpanTokens::Static(minimax_m3::VIDEO_SPAN));

        // qwen3_5 serves video under a whole-clip budget, so its config is a
        // different SHAPE from gemma4's per-frame one, not just different
        // numbers: the frame count enters the resize.
        let qwen_video = profile("qwen3_5").unwrap().video().unwrap();
        assert_eq!(qwen_video.video_layout_mode(), VideoLayoutMode::PerClip);
        assert!(matches!(
            qwen_video.strategy,
            ResizeStrategy::VideoSmartResize {
                temporal_patch_size: 2,
                min_pixels: 4096,
                max_pixels: 25_165_824,
            }
        ));
        // `<|video_pad|>` 248057, distinct from the image path's 248056.
        assert_eq!(
            qwen_video.span,
            SpanTokens::Static(SpanSpec {
                image_token_id: 248057,
                begin_marker: None,
                end_marker: None,
            })
        );
        // gemma4's video stays per-frame.
        assert_eq!(video.video_layout_mode(), VideoLayoutMode::PerFrame);
    }

    /// The mode is declared, not inferred, so nothing but this test keeps a
    /// declaration consistent with the strategy it travels with: a clip
    /// budget only makes sense per clip, every image config is per-frame, and
    /// a segmented clip resizes each frame with the image strategy.
    #[test]
    fn declared_video_layout_modes_match_their_strategies() {
        let videos = REGISTRY.iter().filter_map(Profile::video);
        for config in REGISTRY.iter().map(Profile::vision) {
            assert_eq!(config.video_layout_mode(), VideoLayoutMode::PerFrame);
        }
        for config in videos {
            let clip_budget = matches!(config.strategy, ResizeStrategy::VideoSmartResize { .. });
            match config.video_layout_mode() {
                VideoLayoutMode::PerClip => assert!(clip_budget),
                VideoLayoutMode::PerFrame => assert!(!clip_budget),
                VideoLayoutMode::PerTemporalPatch => assert!(matches!(
                    config.strategy,
                    ResizeStrategy::Glm5NextSmartResize { .. }
                )),
                VideoLayoutMode::PerSegmentedClip { .. } => assert!(matches!(
                    config.strategy,
                    ResizeStrategy::SmartResize { .. }
                )),
            }
        }
    }

    #[test]
    fn profile_exposes_name_and_span_source() {
        let m3 = profile("minimax-m3").unwrap();
        assert_eq!(m3.name(), "minimax-m3");
        // m3's ids are constants: the placeholder wrapped in the
        // begin/end-of-image markers MAX's tokenizer inserts.
        assert_eq!(
            m3.image_span(),
            SpanTokens::Static(SpanSpec {
                image_token_id: 200025,
                begin_marker: Some(200029),
                end_marker: Some(200030),
            })
        );
        // gemma4 ids are checkpoint-driven, resolved from the tokenizer; the
        // profile pins the marker strings, not the ids.
        assert_eq!(
            profile("gemma4").unwrap().image_span(),
            SpanTokens::FromTokenizer(SpanMarkers {
                image: "<|image|>",
                begin: Some("<|image>"),
                end: Some("<image|>"),
            })
        );
        // qwen3_5's placeholder id is a family config constant, and the
        // expansion has no markers (vision_start/end are chat-template text,
        // not part of the spliced span).
        assert_eq!(
            profile("qwen3_5").unwrap().image_span(),
            SpanTokens::Static(SpanSpec {
                image_token_id: 248056,
                begin_marker: None,
                end_marker: None,
            })
        );
    }

    #[test]
    fn content_key_tier_per_strategy() {
        // gemma4 (aspect-ratio): soft-token budget = max_patches / merge^2 = 280,
        // model-invariant — no per-request size knob, so a hint is ignored.
        let g4 = profile("gemma4").unwrap();
        assert_eq!(g4.content_key_tier(None), 280);
        assert_eq!(g4.content_key_tier(Some(1008)), 280);
        // minimax-m3 (smart-resize): the tier mirrors the `image_layout` resize
        // gate. An absent hint keys on the tower default long side; a positive
        // hint keys on itself; both take the long-side branch, so `None` and
        // `Some(default)` share a tier.
        let m3 = profile("minimax-m3").unwrap();
        assert_eq!(m3.content_key_tier(None), 2016);
        assert_eq!(m3.content_key_tier(Some(2016)), 2016);
        assert_eq!(m3.content_key_tier(Some(1008)), 1008);
        // A present non-positive hint takes the area-budget branch — a different
        // layout than the default long side (see `layout.rs`
        // `m3_present_nonpositive_hint_uses_area_branch_not_default`) — so it
        // keys on the distinct `0` sentinel rather than aliasing with `None`.
        assert_eq!(m3.content_key_tier(Some(0)), 0);
        assert_eq!(m3.content_key_tier(Some(-1)), 0);
        assert_ne!(m3.content_key_tier(Some(0)), m3.content_key_tier(None));
        // A positive hint past u32::MAX clamps exactly as `image_layout` does.
        assert_eq!(m3.content_key_tier(Some(i64::MAX)), u64::from(u32::MAX));
        // qwen3_5 (area-only smart-resize): one layout per image, so one tier
        // — the constant 0 the engine's ingest recompute folds. A hint must
        // not move it, or the router and engine key the same bytes apart.
        let qwen = profile("qwen3_5").unwrap();
        assert_eq!(qwen.content_key_tier(None), 0);
        assert_eq!(qwen.content_key_tier(Some(1008)), 0);
        assert_eq!(qwen.content_key_tier(Some(0)), 0);
        assert_eq!(qwen.content_key_tier(Some(-1)), 0);
    }

    #[test]
    fn max_item_rows_is_the_larger_modality_ceiling_or_none() {
        // gemma4: image 2520/9 = 280 dominates the video frame's 630/9 = 70.
        // The engine's inject-buffer admission bound is sized from this, so a
        // change here must be deliberate.
        assert_eq!(profile("gemma4").unwrap().max_item_rows(), Some(280));
        // SmartResize ceilings come from the total-pixel cap the layout
        // enforces on both branches: max_pixels / (patch^2 * merge^2).
        // M3: 12_845_056 / (196 * 4), for an image and for a clip's encoder
        // segment alike (the clip layout refuses a larger segment);
        // qwen3_5's IMAGE ceiling is
        // 16_777_216 / (256 * 4) = 16384, tight because a 4096x4096 input
        // reaches it exactly.
        assert_eq!(profile("minimax-m3").unwrap().max_item_rows(), Some(16384));
        // qwen3_5 is the larger of its two modalities, and video wins: the
        // clip budget is 25_165_824, so 25_165_824 / (256 * 4) = 24576. The
        // engine's inject buffer is sized from this, and a clip genuinely
        // reaches it — an odd frame count is sized as though `t` were 1 and
        // then padded, so a 1-frame 4096x4096 clip produces 24336 rows.
        assert_eq!(profile("qwen3_5").unwrap().max_item_rows(), Some(24576));
    }

    #[test]
    fn per_model_count_caps_mirror_max() {
        // vision_tokenizer.py max_images_per_request / max_videos_per_request.
        let m3 = profile("minimax-m3").unwrap().media_count_caps();
        assert_eq!((m3.images, m3.videos, m3.items), (200, 20, 220));
        for name in ["gemma4", "qwen3_5", "muse", "inkling"] {
            assert_eq!(
                profile(name).unwrap().media_count_caps(),
                MediaCountCaps::uniform(16),
                "{name}"
            );
        }
    }

    #[test]
    fn count_caps_name_the_first_cap_a_request_is_over() {
        let m3 = MediaCountCaps::per_kind(200, 20);
        assert_eq!(m3.check(200, 0), Ok(()));
        assert_eq!(m3.check(200, 20), Ok(()));
        let images = m3.check(201, 21).unwrap_err();
        assert_eq!(
            (images.kind, images.count, images.limit),
            (MediaCountKind::Images, 201, 200)
        );
        assert_eq!(
            images.to_string(),
            "too many images in request: 201 exceeds the limit of 200"
        );
        assert_eq!(
            m3.check(0, 21).unwrap_err().to_string(),
            "too many videos in request: 21 exceeds the limit of 20"
        );
        // Under the default, each kind fits alone and the sum does not.
        let mixed = MediaCountCaps::DEFAULT.check(10, 7).unwrap_err();
        assert_eq!(
            mixed.to_string(),
            "too many media items in request: 17 exceeds the limit of 16"
        );
        assert_eq!(MediaCountCaps::DEFAULT.check(16, 0), Ok(()));
        // A uniform cap names the sum even when one kind alone is over it.
        assert_eq!(
            MediaCountCaps::DEFAULT
                .check(17, 0)
                .unwrap_err()
                .to_string(),
            "too many media items in request: 17 exceeds the limit of 16"
        );
    }

    #[test]
    fn per_model_byte_caps_mirror_the_engine() {
        // MiniMax-M3 tokenizer ClassVars (vision_tokenizer.py:399,401).
        let m3 = profile("minimax-m3").unwrap();
        assert_eq!(m3.max_image_bytes(), 64 << 20); // 64 MiB
        assert_eq!(m3.max_video_bytes(), 512 << 20); // 512 MiB
        // gemma4 has no engine per-model image cap → unbounded (0); video has
        // its own 64 MiB gate (see the registry comment).
        let g4 = profile("gemma4").unwrap();
        assert_eq!(g4.max_image_bytes(), 0);
        assert_eq!(g4.max_video_bytes(), 64 << 20);
        // qwen3_5 mirrors MAX for images (no per-model ClassVar cap declared);
        // video carries the registry's largest cap, sized for clips rather
        // than for stills.
        let qwen = profile("qwen3_5").unwrap();
        assert_eq!(qwen.max_image_bytes(), 0);
        assert_eq!(qwen.max_video_bytes(), 512 << 20);
    }
}
