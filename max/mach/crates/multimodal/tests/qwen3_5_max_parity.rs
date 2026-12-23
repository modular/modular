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
//! `qwen3_5` layout parity against MAX's own `smart_resize`.
//!
//! The goldens below were computed by `generate_qwen3_5_goldens.py` (beside
//! this file), which drives MAX's authoritative implementation
//! (`max/python/max/pipelines/architectures/qwen3vl_moe/data_processing.py`)
//! at the `qwen3_5` tower parameters. The router splices `token_count`
//! placeholders per image and the engine recomputes the same figure, so any
//! drift here is a per-request failure, not a perf loss — regenerate the
//! table with the script, never by running the Rust port on itself.
//!
//! Parity note: MAX's `smart_resize` clamps the `max_pixels`-branch dimensions
//! to `factor` (`max(factor, floor_by_factor(...))`); the Rust port does not.
//! The clamp is unreachable under the shared `MAX_RATIO` (200) guard — floor
//! to 0 would need an aspect ratio above `max_pixels / factor^2` (~16384 for
//! this tower) — so the ports agree everywhere both accept an input.

use multimodal::{LayoutError, profile};

/// `(width, height, grid_w, grid_h, token_count)` — output of
/// `generate_qwen3_5_goldens.py`. 768x768 is `.work/scripts/golden_gate.png`.
const CASES: &[(u32, u32, u32, u32, u32)] = &[
    (768, 768, 48, 48, 576),
    (1280, 720, 80, 44, 880),
    (1920, 1080, 120, 68, 2040),
    (640, 480, 40, 30, 300),
    (3024, 4032, 188, 252, 11844),
    (100, 100, 16, 16, 64),
    (512, 512, 32, 32, 256),
    (4096, 4096, 256, 256, 16384),
    (5000, 3000, 312, 188, 14664),
    (33, 17, 24, 12, 72),
    (8000, 2000, 500, 124, 15500),
    (6000, 100, 376, 6, 564),
    (1424, 1424, 88, 88, 1936),
    (10000, 10000, 256, 256, 16384),
    (1, 1, 16, 16, 64),
    (200, 39999, 12, 2500, 7500),
];

#[test]
fn qwen3_5_layout_matches_max_smart_resize() {
    let qwen = profile("qwen3_5").expect("qwen3_5 is registered");
    for &(w, h, grid_w, grid_h, tokens) in CASES {
        let l = qwen.image_layout(w, h, None).unwrap();
        assert_eq!(
            (l.grid_t, l.grid_w, l.grid_h, l.token_count),
            (1, grid_w, grid_h, tokens),
            "qwen3_5 {w}x{h}"
        );
        // Every golden respects the ceiling the inject buffer is sized from.
        assert!(l.token_count <= 16384, "{w}x{h} exceeded max_soft_tokens");
    }
}

/// MAX's `smart_resize` raises past `MAX_RATIO`=200; the port must reject the
/// same inputs rather than fold a token count MAX would never emit.
#[test]
fn qwen3_5_rejects_what_max_rejects() {
    let qwen = profile("qwen3_5").expect("qwen3_5 is registered");
    assert_eq!(
        qwen.image_layout(40200, 200, None),
        Err(LayoutError::AspectRatioTooExtreme)
    );
    assert_eq!(
        qwen.image_layout(0, 100, None),
        Err(LayoutError::NonPositiveDimension)
    );
}
