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
//! `multimodal` — pure, model-shaped functions for multimodal prefix-cache
//! routing (no GPU, no pixel resampling).
//!
//! The pieces: the byte-level primitives (`content_key`, `image_dimensions`),
//! the per-model `Profile` registry resolved once with `profile`, the
//! `routing_span` a hashed prefix must reproduce, and the `Profile` methods that
//! compose them — `image_layout` (pixel dimensions to placeholder `token_count`)
//! and `image_routing_tokens` (the full token sequence the orchestrator splices
//! at an image's placeholder). [`minimax_m3`] adds that family's request size
//! hints, spans, content-key tiers and clip layout, and [`mp4_timing`] the
//! container timing its clips are checked against. All values match MAX's
//! preprocessing so
//! multimodal prefix-cache routing hashes agree with the engine's. Consumed
//! in-process as an rlib by the encoder pipeline; no transport, no FFI.

#![warn(missing_docs)]
// This crate is a faithful port of Mammoth's `rust/multimodal` identity/layout
// math, kept close at the source level so the two compute identical results —
// `video.rs` and `content_key.rs` are byte-identical to Mammoth's copies,
// enforced by mammoth's `scripts/check-multimodal-sync.sh`. The
// layout math casts between bounded integer/float domains intentionally and model
// token ids are written as bare constants; relax the pedantic lints that fire on
// that numeric code here rather than diverge from upstream line by line.
#![allow(
    clippy::unreadable_literal,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss
)]

mod content_key;
mod decode;
pub mod glm5_next;
mod layout;
pub mod minimax_m3;
pub mod mp4_timing;
mod profile;
mod routing;
mod span;
mod video;
mod vision_config;

pub use content_key::{content_key, frame_content_key};
pub use decode::{DecodeError, ImageFormat, image_dimensions, image_format};
pub use layout::{
    Layout, LayoutError, MAX_IMAGE_PIXELS, MAX_RATIO, TileGrid, inkling_scaled_size,
    kimi_k3_content_size, lfm2_vl_tile_markers,
};
pub use profile::{
    MediaCountCaps, MediaCountExceeded, MediaCountKind, Profile, ResizeStrategy, VideoLayoutMode,
    VisionConfig, profile, registered_models, video_config_for,
};
pub use routing::RoutingError;
pub use span::{
    SpanMarkers, SpanSpec, SpanTokens, TemplateMarkers, first_placeholder, image_span,
    placeholder_span, routing_span,
};
pub use video::{
    DEFAULT_NUM_FRAMES, FALLBACK_FPS, Mp4Metadata, QWEN_MAX_FRAMES, QWEN_MIN_FRAMES,
    QWEN_TARGET_FPS, VideoError, format_timestamp, frame_timestamps, parse_mp4_metadata,
    qwen_frame_timestamps, qwen_sample_frame_indices, qwen_sampled_frame_count,
    sample_frame_indices,
};
pub use vision_config::{PromptText, VisionConfigFile};
