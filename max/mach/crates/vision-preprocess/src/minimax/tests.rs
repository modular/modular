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
//! Parity with MAX's M3 image path (`testdata/minimax_m3/goldens.json`, from
//! `parity/minimax_m3_goldens_reference.py`) plus the port's own edges.

use std::path::{Path, PathBuf};

use image::{Rgb, RgbImage};
use serde_json::Value;

use super::*;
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

fn preprocessor() -> MiniMaxM3Preprocessor {
    MiniMaxM3Preprocessor::new(multimodal::profile(PROFILE_NAME).unwrap()).unwrap()
}

#[test]
fn encoded_image_byte_cap_accepts_the_boundary_and_refuses_one_more_byte() {
    let pre = preprocessor();
    let cap = usize::try_from(pre.profile().max_image_bytes()).unwrap();
    let mut bytes = testdata("noise_rgb_112x112.png");
    bytes.resize(cap, 0);
    assert!(pre.preprocess(&bytes, None).is_ok());
    bytes.push(0);
    assert!(matches!(
        pre.preprocess(&bytes, None),
        Err(PreprocessError::TooLarge(message)) if message.contains("byte cap")
    ));
    bytes.fill(0);
    assert!(matches!(
        pre.preprocess(&bytes, None),
        Err(PreprocessError::TooLarge(_))
    ));
}

/// `multimodal::content_key(bytes, 0)`, the goldens' hash.
fn key_u16(values: &[u16]) -> i64 {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    multimodal::content_key(&bytes, 0)
}

fn key_i32(values: &[i32]) -> i64 {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    multimodal::content_key(&bytes, 0)
}

fn digest_of(golden: &Value, field: &str) -> (usize, i64) {
    let d = &golden[field];
    (
        usize::try_from(d["len"].as_u64().unwrap()).unwrap(),
        d["xxh3"].as_i64().unwrap(),
    )
}

fn grid_of(golden: &Value) -> [u32; 3] {
    let g: Vec<u32> = golden["grid_thw"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
        .collect();
    [g[0], g[1], g[2]]
}

fn hint_of(golden: &Value) -> Option<i64> {
    golden["max_long_side"].as_i64()
}

/// One golden case's layout, and whether its pixels and positions match MAX.
fn check_case(golden: &Value, inputs: &M3VisionInputs) -> (bool, bool) {
    let name = golden["name"].as_str().unwrap();
    assert_eq!(inputs.grid_thw, grid_of(golden), "{name}: grid");
    assert_eq!(
        inputs.num_patches as u64,
        golden["num_patches"].as_u64().unwrap(),
        "{name}: patches"
    );
    assert_eq!(
        inputs.num_soft_tokens as u64,
        golden["num_soft_tokens"].as_u64().unwrap(),
        "{name}: rows"
    );
    let (len, pixels) = digest_of(golden, "pixel_values");
    assert_eq!(inputs.pixel_values.len(), len, "{name}: pixel values");
    let (len, positions) = digest_of(golden, "pos_ids");
    assert_eq!(inputs.pos_ids.len(), len, "{name}: positions");
    (
        key_u16(&inputs.pixel_values) == pixels,
        key_i32(&inputs.pos_ids) == positions,
    )
}

/// V2b/V2c: every checked-in image (RGB, L, LA, RGBA, and palette and RGB
/// images carrying tRNS, at the default tier and at an explicit long side,
/// laid out at its own size or resized) preprocesses to MAX's exact bf16
/// rows and positions.
#[test]
fn checked_in_images_match_max_bit_for_bit() {
    let goldens = goldens();
    let pre = preprocessor();
    let mut resized = 0;
    for golden in goldens["cases"].as_array().unwrap() {
        let name = golden["name"].as_str().unwrap();
        let bytes = testdata(golden["file"].as_str().unwrap());
        assert_eq!(
            multimodal::content_key(&bytes, 0),
            golden["file_xxh3"].as_i64().unwrap(),
            "{name}: the fixture differs from the one the goldens were made from"
        );
        let (inputs, _) = pre.preprocess(&bytes, hint_of(golden)).unwrap();
        let (pixels, positions) = check_case(golden, &inputs);
        assert!(positions, "{name}: positions differ from MAX");
        assert!(pixels, "{name}: bf16 rows differ from MAX");
        resized += usize::from(!golden["resize_skipped"].as_bool().unwrap());
    }
    assert!(resized > 0, "a resized case is covered");

    let first = &goldens["cases"][0];
    let (inputs, _) = pre
        .preprocess(&testdata(first["file"].as_str().unwrap()), None)
        .unwrap();
    let row0: Vec<u16> = first["pixel_values_row0"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| u16::try_from(v.as_u64().unwrap()).unwrap())
        .collect();
    assert_eq!(&inputs.pixel_values[..PATCH_DIM], row0.as_slice());
    let positions: Vec<i32> = first["pos_ids_full"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| i32::try_from(v.as_i64().unwrap()).unwrap())
        .collect();
    assert_eq!(inputs.pos_ids, positions);
}

/// Several images in one launch pack exactly as `_pack_vision_graph_inputs`
/// packs them.
#[test]
fn a_packed_launch_matches_max() {
    let goldens = goldens();
    let pre = preprocessor();
    let packed = &goldens["packed"];
    let cases = goldens["cases"].as_array().unwrap();
    let items: Vec<M3VisionInputs> = packed["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| {
            let golden = cases.iter().find(|c| c["name"] == *name).unwrap();
            pre.preprocess(&testdata(golden["file"].as_str().unwrap()), hint_of(golden))
                .unwrap()
                .0
        })
        .collect();
    let launch = M3VisionLaunch::pack(&items.iter().collect::<Vec<_>>()).unwrap();

    assert_eq!(
        (launch.pixel_values.len(), key_u16(&launch.pixel_values)),
        digest_of(packed, "pixel_values")
    );
    assert_eq!(
        (launch.pos_ids.len(), key_i32(&launch.pos_ids)),
        digest_of(packed, "pos_ids")
    );
    assert_eq!(
        i64::from(launch.max_grid_size),
        packed["max_grid_size"].as_i64().unwrap()
    );
    let cu: Vec<u32> = serde_json::from_value(packed["cu_seqlens"].clone()).unwrap();
    assert_eq!(launch.cu_seqlens, cu);
    let max_seqlen: Vec<u32> = serde_json::from_value(packed["max_seqlen"].clone()).unwrap();
    assert_eq!(vec![launch.max_seqlen], max_seqlen);
    assert_eq!(
        launch.item_rows,
        items.iter().map(|i| i.num_soft_tokens).collect::<Vec<_>>()
    );
    assert_eq!(launch.num_soft_tokens * PATCHES_PER_ROW, launch.num_patches);
}

/// Clip grids split into segments of at most four temporal patches, with
/// `t` restarting per segment, as `rope.py` does. Images never split, but
/// the packing the encoder runs is the same for both.
#[test]
fn positions_and_segments_match_max_for_clip_grids() {
    for case in goldens()["rope"].as_array().unwrap() {
        let grids: Vec<[u32; 3]> = serde_json::from_value(case["grids"].clone()).unwrap();
        let positions: Vec<i32> = serde_json::from_value(case["pos_ids"].clone()).unwrap();
        let cu: Vec<u32> = serde_json::from_value(case["cu_seqlens"].clone()).unwrap();
        assert_eq!(rope_pos_ids(&grids), positions, "{grids:?}");

        let items: Vec<M3VisionInputs> = grids
            .iter()
            .map(|&[t, h, w]| {
                let rows = (t * h * w) as usize;
                M3VisionInputs::from_grid(vec![0; rows * PATCH_DIM], [t, h, w]).unwrap()
            })
            .collect();
        let launch = M3VisionLaunch::pack(&items.iter().collect::<Vec<_>>()).unwrap();
        assert_eq!(launch.cu_seqlens, cu, "{grids:?}");
        assert_eq!(launch.pos_ids, positions, "{grids:?}");
        let longest = cu.windows(2).map(|p| p[1] - p[0]).max().unwrap();
        assert_eq!(launch.max_seqlen, longest);
    }
}

/// The T3 fixture set (`.work/m3-vision/fixtures`), when
/// `M3_VISION_FIXTURES_DIR` points at it: every image, PNG or JPEG, laid out
/// at its size or resized, preprocesses to MAX's exact bf16 rows.
#[test]
#[ignore = "needs M3_VISION_FIXTURES_DIR"]
fn external_fixtures_match_max() {
    let Some(dir) = std::env::var_os("M3_VISION_FIXTURES_DIR").map(PathBuf::from) else {
        eprintln!("M3_VISION_FIXTURES_DIR unset; skipping the T3 fixture parity check");
        return;
    };
    let goldens = goldens();
    let pre = preprocessor();
    let mut checked = 0;
    for golden in goldens["external"].as_array().unwrap() {
        let file = golden["file"].as_str().unwrap();
        let bytes = std::fs::read(dir.join(file)).unwrap();
        assert_eq!(
            multimodal::content_key(&bytes, 0),
            golden["file_xxh3"].as_i64().unwrap(),
            "{file}: not the file the goldens were made from"
        );
        let (inputs, _) = pre.preprocess(&bytes, None).unwrap();
        let (pixels, positions) = check_case(golden, &inputs);
        assert!(positions, "{file}: positions");
        assert!(pixels, "{file}: bf16 rows differ from MAX");
        checked += 1;
    }
    eprintln!("{checked} T3 fixtures bit-exact");
    assert!(checked > 0);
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

/// Writes the post-resize uint8 pixels of every resized image and every
/// JPEG (checked-in and T3) to `M3_VISION_RESIZE_DUMP` as raw HWC, for
/// comparison with the generator's `--resize-dump` of MAX's. A measurement,
/// not a gate.
#[test]
#[ignore = "measurement: needs M3_VISION_RESIZE_DUMP and M3_VISION_FIXTURES_DIR"]
fn dump_resized_pixels() {
    let out = PathBuf::from(std::env::var_os("M3_VISION_RESIZE_DUMP").unwrap());
    let fixtures = std::env::var_os("M3_VISION_FIXTURES_DIR").map(PathBuf::from);
    std::fs::create_dir_all(&out).unwrap();
    let goldens = goldens();
    let mut sources = Vec::new();
    for golden in goldens["cases"].as_array().unwrap() {
        if !golden["resize_skipped"].as_bool().unwrap() {
            let file = golden["file"].as_str().unwrap();
            sources.push((file.to_owned(), testdata(file), grid_of(golden)));
        }
    }
    if let Some(dir) = fixtures {
        for golden in goldens["external"].as_array().unwrap() {
            if !golden["resize_skipped"].as_bool().unwrap() || golden["format"] != "png" {
                let file = golden["file"].as_str().unwrap();
                let name = Path::new(file).file_name().unwrap().to_string_lossy();
                sources.push((
                    name.into_owned(),
                    std::fs::read(dir.join(file)).unwrap(),
                    grid_of(golden),
                ));
            }
        }
    }
    for (name, bytes, [_, h, w]) in sources {
        let rgb = to_rgb_like_pil(
            &crate::decode::decode_image_like_pillow(&bytes).unwrap(),
            pil_opens_as_rgba(&bytes),
        );
        let resized = resize_like_max(rgb, w * PATCH_SIZE, h * PATCH_SIZE);
        std::fs::write(out.join(format!("{name}.rgb")), resized.as_raw()).unwrap();
    }
}

/// `parity/minimax_m3_goldens_reference.py` `synth_rgb`: 16-pixel tiles of
/// hash noise, a gradient and a one-pixel checker.
fn synth_rgb(width: u32, height: u32) -> RgbImage {
    RgbImage::from_fn(width, height, |x, y| {
        let channel = |c: u32| {
            let noise = (x.wrapping_mul(73_856_093)
                ^ y.wrapping_mul(19_349_663)
                ^ c.wrapping_mul(83_492_791))
            .wrapping_mul(2_654_435_761)
                >> 24;
            let gradient = (x + 2 * y + 40 * c) % 256;
            let checker = 255 * ((x ^ y ^ c) & 1);
            let value = match (x / 16 + y / 16) % 3 {
                0 => noise,
                1 => gradient,
                _ => checker,
            };
            u8::try_from(value).unwrap()
        };
        Rgb([channel(0), channel(1), channel(2)])
    })
}

fn key_f32(values: &[f32]) -> i64 {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    multimodal::content_key(&bytes, 0)
}

/// One generator resize record against both resizes of `synth_rgb`, or why
/// it differs.
fn check_resize_record(record: &Value) -> Result<(), String> {
    let pair = |field: &str| -> (u32, u32) {
        let v: Vec<u32> = serde_json::from_value(record[field].clone()).unwrap();
        (v[0], v[1])
    };
    let ((sw, sh), (dw, dh)) = (pair("src_wh"), pair("dst_wh"));
    let src = synth_rgb(sw, sh);
    let mut errors = Vec::new();
    let rounded = resize::resize_rgb_u8(&src, dw, dh);
    let ours = multimodal::content_key(rounded.as_raw(), 0);
    if (rounded.as_raw().len(), ours) != digest_of(record, "uint8") {
        errors.push("uint8");
    }
    let float = resize::resize_rgb_f32(src.as_raw(), sw, sh, dw, dh);
    if (float.len(), key_f32(&float)) != digest_of(record, "float32") {
        errors.push("float32");
    }
    let widened: Vec<f32> = src.as_raw().iter().map(|&v| f32::from(v)).collect();
    if resize::resize_rgb_f32(&widened, sw, sh, dw, dh) != float {
        errors.push("float32 from float32 input");
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{sw}x{sh} -> {dw}x{dh}: {} differ",
            errors.join(" and ")
        ))
    }
}

/// V2b: the image resize (rounded to uint8) and the video resize (float) match
/// MAX's native `max_preprocessing.resize` bit for bit, up and down, on one
/// axis or both, at ulp-overshoot and one-pixel sizes.
#[test]
fn the_resize_matches_max_bit_for_bit() {
    let goldens = goldens();
    let cases = goldens["resize"].as_array().unwrap();
    let failures: Vec<String> = cases
        .iter()
        .filter_map(|c| check_resize_record(c).err())
        .collect();
    assert!(failures.is_empty(), "{failures:#?}");
    assert!(cases.len() >= 10);
}

/// The generator's seeded `--resize-sweep` (camera-sized sources at every
/// tier), when `M3_VISION_RESIZE_SWEEP` names its output. Run it in release.
#[test]
#[ignore = "measurement: needs M3_VISION_RESIZE_SWEEP from the generator's --resize-sweep"]
fn resize_sweep_matches_max() {
    let path = std::env::var_os("M3_VISION_RESIZE_SWEEP").unwrap();
    let sweep: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let cases = sweep["resize"].as_array().unwrap();
    let failures: Vec<String> = cases
        .iter()
        .filter_map(|c| check_resize_record(c).err())
        .collect();
    eprintln!(
        "{} of {} sweep cases bit-exact",
        cases.len() - failures.len(),
        cases.len()
    );
    assert!(failures.is_empty(), "{failures:#?}");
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
fn bf16_narrowing_rounds_ties_to_even_and_canonicalizes_nan() {
    assert_eq!(f32_to_bf16_bits(1.0), 0x3F80);
    // Exactly halfway between two bf16 values: ties go to the even one.
    assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F80_8000)), 0x3F80);
    assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F81_8000)), 0x3F82);
    assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F80_8001)), 0x3F81);
    assert_eq!(f32_to_bf16_bits(f32::INFINITY), 0x7F80);
    assert_eq!(f32_to_bf16_bits(f32::from_bits(0x7F80_0001)), 0x7FC0);
    assert_eq!(f32_to_bf16_bits(f32::from_bits(0xFFFF_FFFF)), 0xFFC0);
}

#[test]
fn rint_rounds_ties_to_even_and_clips() {
    use resize::to_u8_like_rint;
    assert_eq!(to_u8_like_rint(0.5), 0);
    assert_eq!(to_u8_like_rint(1.5), 2);
    assert_eq!(to_u8_like_rint(2.5), 2);
    assert_eq!(to_u8_like_rint(-3.2), 0);
    assert_eq!(to_u8_like_rint(255.6), 255);
}

/// A still is its own two frames: every channel block repeats, and the
/// rows follow the 2x2 merge blocks.
#[test]
fn a_still_fills_both_frames_in_merge_block_order() {
    let pre = preprocessor();
    // 112x112: an 8x8 patch grid, each patch a flat color naming its (h, w).
    let img = RgbImage::from_fn(112, 112, |x, y| {
        Rgb([
            u8::try_from(y / 14).unwrap(),
            u8::try_from(x / 14).unwrap(),
            200,
        ])
    });
    let inputs = pre.preprocess_rgb(img, None).unwrap();
    assert_eq!(inputs.grid_thw, [1, 8, 8]);
    assert_eq!(inputs.segment_patches, vec![64]);
    assert_eq!(inputs.merged_grid(), (4, 4));
    let table = normalized_bf16_table();
    for (row, chunk) in inputs
        .pixel_values
        .as_chunks::<PATCH_DIM>()
        .0
        .iter()
        .enumerate()
    {
        let (h, w) = (inputs.pos_ids[row * 3 + 1], inputs.pos_ids[row * 3 + 2]);
        for (c, value) in [h, w, 200].into_iter().enumerate() {
            let expected = table[c][usize::try_from(value).unwrap()];
            let block = &chunk[c * 2 * FRAME_PATCH..(c + 1) * 2 * FRAME_PATCH];
            assert!(
                block.iter().all(|&v| v == expected),
                "row {row} channel {c}"
            );
        }
    }
    // Rows 0..4 are the first 2x2 block: (0,0) (0,1) (1,0) (1,1).
    assert_eq!(&inputs.pos_ids[..12], &[0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1]);
}

/// The hint picks the layout: the default tier keeps 1344x672 at its size,
/// the low tier halves it.
#[test]
fn the_long_side_hint_sets_the_layout() {
    let pre = preprocessor();
    let img = RgbImage::from_pixel(1344, 672, Rgb([1, 2, 3]));
    assert_eq!(
        pre.preprocess_rgb(img.clone(), None).unwrap().grid_thw,
        [1, 48, 96]
    );
    let low = pre.preprocess_rgb(img, Some(672)).unwrap();
    assert_eq!(low.grid_thw, [1, 24, 48]);
    assert_eq!(low.num_soft_tokens, 288);
}

#[test]
fn layouts_max_refuses_are_layout_errors() {
    let pre = preprocessor();
    // Aspect 201.
    let err = pre
        .preprocess_rgb(RgbImage::new(4020, 20), None)
        .unwrap_err();
    assert!(matches!(err, PreprocessError::Layout(_)), "{err}");
}

/// MiniMax-M3 has always served 16-bit PNGs, rescaled by the `image` crate,
/// and still does.
#[test]
fn a_16_bit_png_is_served() {
    let pre = preprocessor();
    let images = [
        image::DynamicImage::ImageLuma16(image::ImageBuffer::from_pixel(
            112,
            112,
            image::Luma([1000]),
        )),
        image::DynamicImage::ImageRgb16(image::ImageBuffer::from_pixel(
            112,
            112,
            image::Rgb([1000, 2000, 3000]),
        )),
    ];
    for img in images {
        let mut png = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        pre.preprocess(&png, None).unwrap();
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

#[test]
fn packing_refuses_an_empty_or_inconsistent_launch() {
    assert!(matches!(
        M3VisionLaunch::pack(&[]),
        Err(PreprocessError::Layout(_))
    ));
    let mut item = M3VisionInputs::from_grid(vec![0; 4 * PATCH_DIM], [1, 2, 2]).unwrap();
    item.pos_ids.pop();
    assert!(matches!(
        M3VisionLaunch::pack(&[&item]),
        Err(PreprocessError::Layout(_))
    ));
    assert!(matches!(
        M3VisionInputs::from_grid(vec![0; 3 * PATCH_DIM], [1, 1, 3]),
        Err(PreprocessError::Layout(_))
    ));
}

#[test]
fn only_the_minimax_m3_profile_binds() {
    assert!(MiniMaxM3Preprocessor::new(multimodal::profile("gemma4").unwrap()).is_err());
    assert!(MiniMaxM3Preprocessor::new(multimodal::profile("qwen3_5").unwrap()).is_err());
}
