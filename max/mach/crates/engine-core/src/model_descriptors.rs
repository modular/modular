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
//! Model facts the pipeline-artifact boot carries: the multimodal
//! special-token ids and the draft-score descriptor.

/// Special token ids one modality's tokenized prompt spans are built from: an
/// optional begin marker, one soft-token placeholder per embedding row, and
/// an optional end marker. The engine scans `soft_token_id` runs to locate
/// where the modality's embeddings land; the markers delimit the run but are
/// ordinary prompt tokens to the language model.
///
/// Values must match the checkpoint's `config.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModalityTokens {
    /// Placeholder id repeated once per embedding row.
    pub soft_token_id: i64,
    /// Begin marker preceding each placeholder run, when present.
    pub begin_token_id: Option<i64>,
    /// End marker following each placeholder run, when present.
    pub end_token_id: Option<i64>,
    /// Markers that sit inside one item's run without ending it, when the
    /// family has them: LFM2-VL's tile and thumbnail markers.
    #[serde(default)]
    pub inner_markers: Option<InnerMarkers>,
}

/// The markers inside a split LFM2-VL image's run: a tile marker before each
/// tile's placeholders and a thumbnail marker before the thumbnail's. They
/// are ordinary prompt tokens to the language model; the scan steps over
/// them, so the image's placeholder positions have gaps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InnerMarkers {
    /// The lowest tile marker id.
    pub first_tile: i64,
    /// The highest tile marker id.
    pub last_tile: i64,
    /// The thumbnail marker id.
    pub thumbnail: i64,
}

impl InnerMarkers {
    /// Whether `token` is one of the markers.
    #[must_use]
    pub fn contains(&self, token: i64) -> bool {
        (self.first_tile..=self.last_tile).contains(&token) || token == self.thumbnail
    }
}

/// Per-modality special-token metadata for a multimodal model. Each served
/// modality carries its own full id triple rather than sharing one marker
/// pair, so a family may give a modality its own markers. Gemma-4, Qwen3.5 and
/// MiniMax-M3 all wrap video runs in the image begin/end markers (M3's
/// vocabulary has begin/end-of-video tokens, but MAX never emits them). Audio
/// slots in later as a third field. The soft-token ids are always distinct
/// across modalities (a video frame's pooled budget differs from a still
/// image's), so a run of one is never mistaken for a run of the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultimodalTokens {
    /// Still-image token ids.
    pub image: ModalityTokens,
    /// Video-frame token ids, when the family serves video. `None` makes
    /// "video requested against an image-only model" a typed rejection
    /// rather than a silent mis-scan.
    pub video: Option<ModalityTokens>,
    /// The markers that open and close a whole clip, around its frame runs,
    /// for a family whose frames carry the image soft-token id
    /// ([`Self::video_runs_share_image_token`]). `None` for every family with
    /// a soft-token id of its own for video.
    pub video_span: Option<ClipSpanTokens>,
}

/// The tokens that delimit one video clip in the prompt, apart from the
/// begin/end markers around each frame run ([`ModalityTokens`]): GLM-5.3-Flash's
/// `<|begin_of_video|>` and `<|end_of_video|>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClipSpanTokens {
    /// Opens a clip.
    pub begin_token_id: i64,
    /// Closes a clip.
    pub end_token_id: i64,
}

impl MultimodalTokens {
    /// Whether video frame runs carry the image soft-token id, rather than
    /// having a soft-token id of their own, as GLM-5.3-Flash's frames reuse
    /// `<|image|>`. A pipeline artifact declares the clip span for such a
    /// model in `vision_config.json`'s `video_clip_markers`.
    #[must_use]
    pub fn video_runs_share_image_token(&self) -> bool {
        self.video
            .is_some_and(|video| video.soft_token_id == self.image.soft_token_id)
    }

    /// The clip span the prompt scan tracks, when frames share the image id and
    /// the family declares the span. Without the span a shared id cannot be
    /// told apart, so the scan stays id-only: an image run is an image run, and
    /// a clip is refused as a run-kind mismatch rather than every image.
    #[must_use]
    pub fn video_scan_span(&self) -> Option<ClipSpanTokens> {
        self.video_span
            .filter(|_| self.video_runs_share_image_token())
    }
}
