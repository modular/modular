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
//! GLM-5.3-Flash's token-budget `smart_resize`
//! (`glm5_next/image_processor.py`), the one sizing rule both the router's
//! token count and the engine's pixel path take, so the two cannot drift.

pub mod video;

use crate::LayoutError;

/// `smart_resize`: the aligned canvas `(height, width)` an entry of
/// `num_frames` frames is padded up to. Both edges are multiples of `factor`
/// (`patch_size * merge_size`) and the canvas holds between `min_tokens` and
/// `max_tokens` decoder tokens of `temporal_factor * factor^2` pixels each.
///
/// Every float step is the reference's own (true division, `sqrt`, `floor`,
/// `ceil` on f64), so the edge cases round as Python does. Over the budget,
/// a binary search on the content height picks the tallest content whose
/// aligned canvas fits, which is why the result is not a closed form.
///
/// # Errors
///
/// [`LayoutError::NonPositiveDimension`] for a zero side or factor, and
/// [`LayoutError::ExceedsPatchBudget`] for a budget that cannot hold one
/// aligned patch, or a canvas edge past `u32`.
pub fn smart_resize(
    num_frames: u32,
    height: u32,
    width: u32,
    temporal_factor: u32,
    factor: u32,
    min_tokens: u32,
    max_tokens: u32,
) -> Result<(u32, u32), LayoutError> {
    if height == 0 || width == 0 || factor == 0 || temporal_factor == 0 {
        return Err(LayoutError::NonPositiveDimension);
    }
    let (height, width, factor) = (u64::from(height), u64::from(width), u64::from(factor));
    let temporal = u64::from(temporal_factor);
    let align = |v: u64| v.div_ceil(factor) * factor;
    let pixels_per_token = temporal * factor * factor;
    let min_pixels = u64::from(min_tokens) * pixels_per_token;
    let max_pixels = u64::from(max_tokens) * pixels_per_token;

    let aligned_frames = temporal
        .max(((f64::from(num_frames) / temporal as f64).round_ties_even() as u64) * temporal);
    let (mut aligned_h, mut aligned_w) = (align(height), align(width));
    let mut budget = aligned_frames * aligned_h * aligned_w;

    if budget < min_pixels {
        let scale = (min_pixels as f64 / (u64::from(num_frames) * height * width) as f64).sqrt();
        aligned_h = align(((height as f64 * scale).ceil() as u64).max(1));
        aligned_w = align(((width as f64 * scale).ceil() as u64).max(1));
        budget = aligned_frames * aligned_h * aligned_w;
    }

    if budget > max_pixels {
        if max_pixels < aligned_frames * factor * factor {
            return Err(LayoutError::ExceedsPatchBudget);
        }
        let (mut low, mut high) = (1u64, height);
        (aligned_h, aligned_w) = (factor, factor);
        while low <= high {
            let content_h = u64::midpoint(low, high);
            let content_w = ((((width * content_h) as f64) / height as f64).floor() as u64).max(1);
            let (cand_h, cand_w) = (align(content_h), align(content_w));
            if aligned_frames * cand_h * cand_w <= max_pixels {
                (aligned_h, aligned_w) = (cand_h, cand_w);
                low = content_h + 1;
            } else {
                high = content_h - 1;
            }
        }
    }
    let narrow = |v: u64| u32::try_from(v).map_err(|_| LayoutError::ExceedsPatchBudget);
    Ok((narrow(aligned_h)?, narrow(aligned_w)?))
}

/// `content_size`: the `(height, width)` a `height x width` frame is resized
/// to inside its `canvas`, for an entry of `num_frames` frames.
///
/// The frame scales to fit the canvas. An entry at or above the token floor
/// (`temporal_factor * factor^2 * min_tokens` pixels over its frames) never
/// grows; one below it grows to its canvas, the only way it reaches the floor.
/// Every float step is the reference's own, so the edges floor as Python's do.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the reference's floor of a non-negative f64 below the canvas edge"
)]
#[must_use]
pub fn content_size(
    height: u32,
    width: u32,
    canvas: (u32, u32),
    num_frames: u32,
    temporal_factor: u32,
    factor: u32,
    min_tokens: u32,
) -> (u32, u32) {
    let (canvas_h, canvas_w) = canvas;
    let (h, w) = (f64::from(height), f64::from(width));
    let mut scale = (f64::from(canvas_h) / h).min(f64::from(canvas_w) / w);
    let factor = u64::from(factor);
    let floor_pixels = u64::from(temporal_factor) * factor * factor * u64::from(min_tokens);
    if u64::from(num_frames) * u64::from(height) * u64::from(width) >= floor_pixels {
        scale = scale.min(1.0);
    }
    let edge = |v: f64, canvas: u32| ((v * scale).floor().max(0.0) as u32).min(canvas).max(1);
    (edge(h, canvas_h), edge(w, canvas_w))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile;

    /// The checkpoint's processor: patch 14, merge 2, temporal 2, 16..8000
    /// tokens.
    fn canvas(width: u32, height: u32) -> (u32, u32) {
        smart_resize(2, height, width, 2, 28, 16, 8000).expect("sizes")
    }

    #[test]
    fn an_in_budget_image_aligns_up() {
        assert_eq!(canvas(640, 480), (504, 644));
        assert_eq!(canvas(28, 28), (112, 112));
    }

    #[test]
    fn an_over_budget_image_stays_under_the_cap() {
        let (h, w) = canvas(4000, 3000);
        assert_eq!((h % 28, w % 28), (0, 0));
        assert!((h / 14) * (w / 14) / 4 <= 8000, "{h}x{w}");
    }

    #[test]
    fn the_profile_layout_is_this_canvas() {
        let glm = profile("glm5_next").expect("registered");
        for (w, h) in [(640, 480), (4000, 3000), (17, 900), (1920, 1080)] {
            let (ch, cw) = canvas(w, h);
            let layout = glm.image_layout(w, h, None).expect("lays out");
            assert_eq!((layout.grid_h, layout.grid_w), (ch / 14, cw / 14));
            assert_eq!(layout.token_count, (ch / 14) * (cw / 14) / 4);
        }
    }

    #[test]
    fn content_grows_only_below_the_token_floor() {
        // 2 x 61 x 47 pixels are under the 16-token floor: the frame grows.
        assert_eq!(content_size(61, 47, (140, 112), 2, 2, 28, 16), (140, 107));
        // Six 80x60 frames reach it, so they keep their size; two would not.
        assert_eq!(content_size(60, 80, (84, 84), 6, 2, 28, 16), (60, 80));
        assert_eq!(content_size(60, 80, (84, 84), 2, 2, 28, 16), (63, 84));
        // Over the floor, a frame larger than its canvas shrinks to fit it.
        assert_eq!(
            content_size(3000, 4000, (2072, 2744), 2, 2, 28, 16),
            (2058, 2744)
        );
    }

    #[test]
    fn a_zero_side_is_refused() {
        assert_eq!(
            smart_resize(2, 0, 10, 2, 28, 16, 8000),
            Err(LayoutError::NonPositiveDimension)
        );
    }
}
