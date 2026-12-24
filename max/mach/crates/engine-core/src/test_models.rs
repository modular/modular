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
//! Multimodal token fixtures shared by the engine crates' tests. Gated like
//! `test_logs`, not inside `test_util`, so engine-core's own tests reach
//! it through `cfg(test)` without the `test-util` feature.

use crate::{InnerMarkers, ModalityTokens, MultimodalTokens};

/// `LiquidAI/d1-3B`'s multimodal token ids (`<image>` 124907, `<|image_start|>`
/// 125009, `<|image_end|>` 125010, `<|img_row_1_col_1|>` 124908 through
/// `<|img_row_10_col_10|>` 125007, `<|img_thumbnail|>` 125008), for tests of
/// the `lfm2_vl_tiles` layout. A split image's tile and thumbnail markers sit
/// inside its run.
pub const LFM2_VL_MULTIMODAL_TOKENS: MultimodalTokens = MultimodalTokens {
    image: ModalityTokens {
        soft_token_id: 124_907,
        begin_token_id: Some(125_009),
        end_token_id: Some(125_010),
        inner_markers: Some(InnerMarkers {
            first_tile: 124_908,
            last_tile: 125_007,
            thumbnail: 125_008,
        }),
    },
    video: None,
    video_span: None,
};

/// Gemma 4's multimodal token ids, as its `config.json` declares them
/// (`image_token_id` 258880, `boi_token_id` 255999, `eoi_token_id` 258882,
/// `video_token_id` 258884), for tests of the `gemma4` preprocessing profile.
/// A video frame takes the image markers.
pub const GEMMA4_MULTIMODAL_TOKENS: MultimodalTokens = MultimodalTokens {
    image: ModalityTokens {
        soft_token_id: 258_880,
        begin_token_id: Some(255_999),
        end_token_id: Some(258_882),
        inner_markers: None,
    },
    video: Some(ModalityTokens {
        soft_token_id: 258_884,
        begin_token_id: Some(255_999),
        end_token_id: Some(258_882),
        inner_markers: None,
    }),
    video_span: None,
};

/// MiniMax-M3's multimodal token ids (`added_tokens.json`: `]<]image[>[`
/// 200025, `]<]video[>[` 200026, `]<]start of image[>[` 200029,
/// `]<]end of image[>[` 200030; the same in every M3 and M3.1 checkpoint),
/// for tests of the `minimax-m3` preprocessing profile. Image and video runs
/// both take the image markers.
pub const MINIMAX_M3_MULTIMODAL_TOKENS: MultimodalTokens = MultimodalTokens {
    image: ModalityTokens {
        soft_token_id: 200_025,
        begin_token_id: Some(200_029),
        end_token_id: Some(200_030),
        inner_markers: None,
    },
    video: Some(ModalityTokens {
        soft_token_id: 200_026,
        begin_token_id: Some(200_029),
        end_token_id: Some(200_030),
        inner_markers: None,
    }),
    video_span: None,
};
