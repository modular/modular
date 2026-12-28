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
//! LFM2-VL layout parity against transformers' `Lfm2VlImageProcessor`.
//!
//! `generate_lfm2_vl_goldens.py` (beside this file) computed the goldens with
//! a line-for-line copy of the reference's layout arithmetic at
//! `LiquidAI/d1-3B`'s processor config. The router splices the span and the
//! engine recomputes it, so drift here fails requests. Regenerate the table
//! with the script, never by running the Rust port on itself.

use multimodal::{Profile, TileGrid, VisionConfigFile};

/// `(width, height, rows, cols, thumb_h, thumb_w, token_count)`, the output
/// of `generate_lfm2_vl_goldens.py`. `rows = cols = 0` is an unsplit image,
/// whose single run is the thumbnail size.
const CASES: &[(u32, u32, u32, u32, u32, u32, u32)] = &[
    (96, 96, 0, 0, 256, 256, 64),
    (1, 1, 0, 0, 256, 256, 64),
    (16, 16, 0, 0, 256, 256, 64),
    (256, 256, 0, 0, 256, 256, 64),
    (512, 512, 0, 0, 512, 512, 256),
    (720, 720, 0, 0, 512, 512, 256),
    (724, 724, 2, 2, 512, 512, 1280),
    (736, 736, 2, 2, 512, 512, 1280),
    (768, 768, 2, 2, 512, 512, 1280),
    (1024, 1024, 2, 2, 512, 512, 1280),
    (640, 480, 0, 0, 416, 576, 234),
    (1280, 720, 1, 2, 384, 672, 764),
    (1920, 1080, 2, 4, 384, 672, 2300),
    (3024, 4032, 3, 2, 576, 416, 1770),
    (4096, 4096, 3, 3, 512, 512, 2560),
    (8000, 2000, 1, 4, 256, 1024, 1280),
    (6000, 100, 1, 10, 64, 3936, 2806),
    (100, 6000, 10, 1, 3936, 64, 2806),
    (33, 17, 0, 0, 192, 384, 72),
    (1000, 1500, 3, 2, 608, 416, 1783),
    (2048, 512, 1, 4, 256, 1024, 1280),
    (512, 2048, 4, 1, 1024, 256, 1280),
    (1536, 1024, 2, 3, 416, 608, 1783),
    (777, 1333, 2, 1, 640, 384, 752),
];

/// d1-3B's `vision_config.json`, as MAX's export writes it.
fn d1_3b() -> &'static Profile {
    let json = r#"{
            "image": {
                "patch_size": 16,
                "merge_size": 2,
                "strategy": {
                    "rule": "lfm2_vl_tiles",
                    "min_image_tokens": 64,
                    "max_image_tokens": 256,
                    "split_pixels": 524288,
                    "min_tiles": 2,
                    "max_tiles": 10,
                    "tile_size": 512,
                    "tile_marker_base": 124908,
                    "tile_marker_stride": 10,
                    "thumbnail_marker": 125008
                },
                "span": {"static": {
                    "image_token_id": 124907,
                    "begin_marker": 125009,
                    "end_marker": 125010
                }},
                "template_markers": null,
                "video_layout": {"mode": "per_frame"}
            },
            "video": null,
            "max_image_bytes": 0,
            "max_video_bytes": 0,
            "prompt": {
                "video_unit_separator": "",
                "video_label_suffix": "",
                "video_clip_open": "",
                "video_clip_close": "",
                "text_part_separator": "\n\n"
            }
        }"#;
    VisionConfigFile::parse(json.as_bytes())
        .expect("the d1-3B config parses")
        .profile
}

#[test]
fn lfm2_vl_layout_matches_the_reference_processor() {
    let lfm2 = d1_3b();
    for &(w, h, rows, cols, thumb_h, thumb_w, tokens) in CASES {
        let l = lfm2.image_layout(w, h, None).unwrap();
        assert_eq!(
            (l.grid_h * 16, l.grid_w * 16, l.token_count),
            (thumb_h, thumb_w, tokens),
            "lfm2-vl {w}x{h}"
        );
        let grid = lfm2.vision().tile_grid(w, h).unwrap();
        assert_eq!(
            grid.map_or((0, 0), |g: TileGrid| (g.rows, g.cols)),
            (rows, cols),
            "lfm2-vl {w}x{h} tile grid"
        );
    }
}
