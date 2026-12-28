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
//! Pillow-exact decoding on the MiniMax-M3 fixtures
//! (`testdata/minimax_m3/goldens.json`, from
//! `parity/minimax_m3_goldens_reference.py`).

use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::{pil_opens_as_rgba, to_rgb_like_pil};

const GOLDENS: &str = include_str!("../../testdata/minimax_m3/goldens.json");

fn goldens() -> Value {
    serde_json::from_str(GOLDENS).expect("goldens.json parses")
}

fn testdata(file: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("testdata/minimax_m3")
        .join(file);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn digest_of(golden: &Value, field: &str) -> (usize, i64) {
    let d = &golden[field];
    (
        usize::try_from(d["len"].as_u64().unwrap()).unwrap(),
        d["xxh3"].as_i64().unwrap(),
    )
}

/// V2a: every checked-in JPEG (4:2:0, 4:2:2 and 4:4:4, baseline,
/// progressive and with restart markers, grayscale and CMYK) decodes to
/// Pillow's exact pixels after `to_rgb`.
#[test]
fn jpegs_decode_as_pillow_decodes_them() {
    let goldens = goldens();
    let records = goldens["jpeg"].as_array().unwrap();
    for record in records {
        let file = record["file"].as_str().unwrap();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("testdata")
            .join(file);
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(
            multimodal::content_key(&bytes, 0),
            record["file_xxh3"].as_i64().unwrap(),
            "{file}: not the file the goldens were made from"
        );
        let decoded = crate::decode::decode_image_like_pillow(&bytes).unwrap();
        let rgb = to_rgb_like_pil(&decoded, pil_opens_as_rgba(&bytes));
        assert_eq!(
            (rgb.as_raw().len(), multimodal::content_key(rgb.as_raw(), 0)),
            digest_of(record, "rgb"),
            "{file}: pixels differ from Pillow's"
        );
    }
    let modes: Vec<&str> = records
        .iter()
        .map(|r| r["source_mode"].as_str().unwrap())
        .collect();
    for mode in ["RGB", "L", "CMYK"] {
        assert!(modes.contains(&mode), "no {mode} JPEG is covered");
    }
}

/// Decodes every file in `M3_VISION_DECODE_DIR` as the M3 path does (decode,
/// then `to_rgb`), writing `<file>.rgb` (raw HWC) or `<file>.err` (the
/// refusal) to `M3_VISION_DECODE_DUMP`, for comparison with Pillow. A
/// measurement, not a gate.
#[test]
#[ignore = "measurement: needs M3_VISION_DECODE_DIR and M3_VISION_DECODE_DUMP"]
fn dump_decoded_pixels() {
    let dir = PathBuf::from(std::env::var_os("M3_VISION_DECODE_DIR").unwrap());
    let out = PathBuf::from(std::env::var_os("M3_VISION_DECODE_DUMP").unwrap());
    std::fs::create_dir_all(&out).unwrap();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let bytes = std::fs::read(&path).unwrap();
        match crate::decode::decode_image_like_pillow(&bytes) {
            Ok(decoded) => {
                let rgb = to_rgb_like_pil(&decoded, pil_opens_as_rgba(&bytes));
                std::fs::write(out.join(format!("{name}.rgb")), rgb.as_raw()).unwrap();
            }
            Err(e) => std::fs::write(out.join(format!("{name}.err")), e.to_string()).unwrap(),
        }
    }
}

#[test]
fn only_png_color_type_6_and_non_palette_formats_open_as_rgba() {
    for (file, rgba) in [
        ("rgba_sweep_112x140.png", true),
        ("noise_rgb_112x112.png", false),
        ("palette_trns_112x112.png", false),
        ("rgb_trns_112x112.png", false),
        ("la_112x112.png", false),
    ] {
        assert_eq!(pil_opens_as_rgba(&testdata(file)), rgba, "{file}");
    }
    assert!(!pil_opens_as_rgba(b"GIF89a"));
}
