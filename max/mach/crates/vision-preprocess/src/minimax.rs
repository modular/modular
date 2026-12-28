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
//! MiniMax-M3 vision geometry and clip planning.
//!
//! The constants are MAX's (`max_private/minimax_m3`), hardcoded as MAX
//! hardcodes them; the pixels come from the artifact's `vision_preprocess`
//! graph. [`plan_m3_clip`] lays a clip out from its container header.

mod video;

pub use video::{M3ClipPlan, plan_m3_clip};

/// `ViT` patch side in pixels.
pub const PATCH_SIZE: u32 = 14;
/// Frames per temporal patch. A still image is duplicated to fill one.
pub const TEMPORAL_PATCH_SIZE: u32 = 2;
/// Side of the square of patches the tower merges into one embedding row.
pub const MERGE_SIZE: u32 = 2;
/// Features per patch row: 3 channels x 2 frames x 14 x 14.
pub const PATCH_DIM: usize = 1176;
/// The most temporal patches one attention segment holds
/// (`vision_segment_max_frames`); `rope.py` `split_max_frames`.
pub const SEGMENT_MAX_GRID_T: u32 = 4;

const _: () = assert!(PATCH_DIM == 3 * (TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE) as usize);

#[cfg(test)]
mod tests;
