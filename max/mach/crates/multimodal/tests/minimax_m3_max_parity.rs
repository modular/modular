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
//! `minimax-m3` parity against MAX's own preprocessing, hint handling and
//! tokenizer spans.
//!
//! The goldens in `testdata/minimax_m3_max_goldens.json` were computed by
//! `generate_minimax_m3_goldens.py` (beside this file), which executes MAX's
//! code (`max_private/minimax_m3/{image_preprocessing,video_validation}.py`,
//! `vision_tokenizer.py`, `openai_routes.py`'s coercion). The router splices
//! `token_count` placeholders per image and the engine recomputes the same
//! figure from the same crate, so neither side can catch a disagreement with
//! MAX: only these goldens can. Regenerate them with the script, never by
//! running the Rust port on itself.
//! `//max/mach/internal/tools/m3-vision-goldens:m3_vision_goldens_test` fails when MAX's
//! output and the file drift apart.
//!
//! The video goldens also run MAX's sampler (`video_sampling.py`), its clip
//! path (`vision_processor.py`, `video_preprocessing.py`, `vision_rope.py`) and
//! its label expansion. `testdata/m3_clip_headers` holds the `ftyp` and `moov`
//! of the M3 vision fixture clips, and `clip_probes` what `PyAV` (MAX's pin)
//! reads from them, so Mach's container parser is checked against MAX's probe
//! and the layout against MAX's clip path, end to end.

use std::{collections::HashSet, path::PathBuf};

use multimodal::{
    LayoutError, Profile,
    minimax_m3::{
        HintError, HintValue, IMAGE_SPAN, ImageHintFields, LayoutHint, MediaKind, VIDEO_SPAN,
        VideoHintFields, max_image_tier, resolve_image_hint, resolve_video_hint,
        video::{
            ClipError, ClipLayout, ClipProbe, VIDEO_CONFIG, clip_layout, clip_layout_at,
            frame_layout, sample_frame_indices, timestamp_label,
        },
    },
    mp4_timing::{IrregularTiming, parse_track_timing},
    parse_mp4_metadata, placeholder_span, profile,
};
use serde_json::Value;

const GOLDENS: &str = include_str!("testdata/minimax_m3_max_goldens.json");

fn goldens() -> Value {
    serde_json::from_str(GOLDENS).expect("the goldens are JSON")
}

fn m3() -> &'static Profile {
    profile("minimax-m3").expect("minimax-m3 is registered")
}

fn int(v: &Value) -> u32 {
    v.as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or_else(|| panic!("{v} is not a u32"))
}

/// `(resized height, resized width, tokens)`, or the layout error MAX's
/// rejection maps to.
type Outcome = Result<(u32, u32, u32), LayoutError>;

fn expected(outcome: &[Value]) -> Outcome {
    match outcome {
        [rh, rw, tokens] => Ok((int(rh), int(rw), int(tokens))),
        [reason] => Err(match reason.as_str() {
            Some("aspect") => LayoutError::AspectRatioTooExtreme,
            Some("total_pixels") => LayoutError::ExceedsTotalPixels,
            Some("non_positive") => LayoutError::NonPositiveDimension,
            _ => panic!("unknown rejection {reason}"),
        }),
        _ => panic!("malformed outcome {outcome:?}"),
    }
}

/// Lays an image out the way the engine will: from a resolved hint, which is
/// `None` at the default tier.
fn layout(w: u32, h: u32, long_side: u32) -> Outcome {
    let hint = LayoutHint {
        max_long_side: Some(long_side),
        fps: None,
    }
    .normalized(MediaKind::Image);
    let l = m3().image_layout(w, h, hint.max_long_side_pixel())?;
    // The raw long side reaches the same branch with the same arithmetic.
    assert_eq!(
        m3().image_layout(w, h, Some(i64::from(long_side))),
        Ok(l),
        "{w}x{h} at {long_side}"
    );
    assert_eq!(l.grid_t, 1);
    let patch = m3().vision().patch_size;
    Ok((l.grid_h * patch, l.grid_w * patch, l.token_count))
}

/// Checks `[w, h, long_side, outcome...]` rows and reports every mismatch.
fn check_rows(rows: &[Value]) -> usize {
    let mut mismatches = Vec::new();
    for row in rows {
        let row = row.as_array().expect("a row is an array");
        let (w, h, long_side) = (int(&row[0]), int(&row[1]), int(&row[2]));
        let want = expected(&row[3..]);
        let got = layout(w, h, long_side);
        if got != want {
            mismatches.push(format!("{w}x{h} at {long_side}: got {got:?}, MAX {want:?}"));
        }
    }
    assert!(
        mismatches.is_empty(),
        "{} of {} rows differ from MAX:\n{}",
        mismatches.len(),
        rows.len(),
        mismatches[..mismatches.len().min(20)].join("\n")
    );
    rows.len()
}

/// Token counts from mirrored production traffic (CLIN-1523), as MAX's
/// `test_customer_token_parity.py` pins them, images and video frames.
#[test]
fn production_fixtures_match_max() {
    let g = goldens();
    let rows = g["customer_layouts"].as_array().unwrap();
    assert_eq!(check_rows(rows), 10);
}

/// Every tier, factor edge, floor case, rejection and a sample of the
/// narrow sources whose long side overshoots by an ulp.
#[test]
fn image_layouts_match_max() {
    let g = goldens();
    let rows = g["image_layouts"].as_array().unwrap();
    assert!(check_rows(rows) > 3000);
    // MAX skips the resize when the target equals the source; the goldens
    // must hold such inputs for the dimensions above to pin that condition.
    let identity = rows
        .iter()
        .filter(|r| r.get(3).is_some_and(Value::is_u64) && (r[0] == r[4] && r[1] == r[3]))
        .count();
    assert!(identity > 10, "only {identity} identity-size rows");
}

/// Every square source past each named tier: the ulp overshoots land one
/// factor larger (or past the total-pixel cap at 3584), the rest exactly on
/// the tier.
#[test]
fn square_sweeps_match_max_including_every_ulp_overshoot() {
    let g = goldens();
    for sweep in g["square_sweeps"].as_array().unwrap() {
        let long_side = int(&sweep["long_side"]);
        let over: HashSet<u32> = sweep["overshoot_long_sides"]
            .as_array()
            .unwrap()
            .iter()
            .map(int)
            .collect();
        assert!(!over.is_empty(), "no overshoot at {long_side}");
        let exact = expected(sweep["exact"].as_array().unwrap());
        let overshoot = expected(sweep["overshoot"].as_array().unwrap());
        for n in long_side + 1..int(&sweep["end"]) {
            let want = if over.contains(&n) { overshoot } else { exact };
            assert_eq!(layout(n, n, long_side), want, "{n}x{n} at {long_side}");
        }
    }
}

/// Maps a JSON field onto the crate's input the way a caller holding a
/// `serde_json::Value` would. `f64_bits` is the generator's exact value for a
/// float literal, which this workspace's `serde_json` (no `float_roundtrip`)
/// may parse an ulp off; the orchestrator's has `float_roundtrip`.
fn hint_value<'a>(v: Option<&'a Value>, f64_bits: Option<&Value>) -> HintValue<'a> {
    match v {
        None | Some(Value::Null) => HintValue::Absent,
        Some(Value::Bool(b)) => HintValue::Bool(*b),
        Some(Value::Number(n)) => n
            .as_i64()
            .map(i128::from)
            .or_else(|| n.as_u64().map(i128::from))
            .map_or_else(
                // An integer past u64 (2^64) parses as a float here and in
                // a default-featured serde_json, and is exact.
                || {
                    let exact = f64_bits
                        .and_then(Value::as_str)
                        .map(|bits| f64::from_bits(u64::from_str_radix(bits, 16).unwrap()));
                    HintValue::Float(exact.or_else(|| n.as_f64()).unwrap())
                },
                HintValue::Int,
            ),
        Some(Value::String(s)) => HintValue::Str(s),
        Some(_) => HintValue::Other,
    }
}

/// MAX's coercion, tier mapping and validation, case by case.
#[test]
fn hint_resolution_matches_max() {
    let g = goldens();
    let cases = g["hints"].as_array().unwrap();
    assert!(cases.len() > 250);
    for case in cases {
        let fields = &case["fields"];
        let field = |name| hint_value(fields.get(name), case["f64_bits"].get(name));
        let expect = &case["expect"];
        let (kind, got) = match case["kind"].as_str() {
            Some("image") => {
                let fields = ImageHintFields {
                    detail: field("detail"),
                    max_long_side_pixel: field("max_long_side_pixel"),
                };
                let tier = max_image_tier(&fields);
                match expect.get("tier") {
                    Some(want) => assert_eq!(tier, Ok(want.as_u64().unwrap()), "{case}"),
                    None => assert!(tier.is_err(), "{case}: got {tier:?}"),
                }
                (MediaKind::Image, resolve_image_hint(&fields))
            }
            Some("video") => (
                MediaKind::Video,
                resolve_video_hint(&VideoHintFields {
                    fps: field("fps"),
                    max_frames: field("max_frames"),
                    detail: field("detail"),
                    max_long_side_pixel: field("max_long_side_pixel"),
                }),
            ),
            other => panic!("unknown kind {other:?}"),
        };
        match (expect.get("error").and_then(Value::as_str), got) {
            (Some("detail"), Err(HintError::UnknownDetail { .. }))
            | (Some("long_side"), Err(HintError::LongSideOutOfRange(_)))
            | (Some("fps"), Err(HintError::FpsOutOfRange(_))) => {}
            (None, Ok(hint)) => {
                assert_eq!(hint.long_side(kind), int(&expect["long_side"]), "{case}");
                match kind {
                    MediaKind::Image => assert_eq!(hint.fps, None, "{case}"),
                    MediaKind::Video => {
                        #[allow(clippy::cast_possible_truncation)]
                        let fps = expect["fps"].as_f64().unwrap() as f32;
                        assert_eq!(hint.fps_or_default().to_bits(), fps.to_bits(), "{case}");
                    }
                }
                assert_eq!(hint.normalized(kind), hint, "not normalized: {case}");
                assert_eq!(hint.validate(kind), Ok(()), "{case}");
            }
            (_, got) => panic!("{case}: got {got:?}"),
        }
    }
}

/// MAX's tokenizer expansion of one image and one clip, mapped through the
/// checkpoint vocabulary, against the crate's spans.
#[test]
fn spans_match_maxs_placeholder_expansion() {
    let g = goldens();
    let spans = &g["spans"];
    let vocab = |name: &str| -> i32 {
        let id = spans["vocab"][name]
            .as_i64()
            .unwrap_or_else(|| panic!("{name}"));
        i32::try_from(id).unwrap()
    };
    let expand = |runs: &[Value]| -> Vec<i32> {
        runs.iter()
            .flat_map(|run| {
                let n = usize::try_from(run[1].as_u64().unwrap()).unwrap();
                std::iter::repeat_n(vocab(run[0].as_str().unwrap()), n)
            })
            .collect()
    };

    assert_eq!(
        m3().image_span(),
        multimodal::SpanTokens::Static(IMAGE_SPAN)
    );
    for image in spans["image"].as_array().unwrap() {
        let grid: Vec<u32> = image["grid"].as_array().unwrap().iter().map(int).collect();
        let tokens = grid[0] * grid[1] * grid[2] / 4;
        let runs = image["runs"].as_array().unwrap();
        assert_eq!(placeholder_span(&IMAGE_SPAN, tokens), expand(runs));
    }

    for video in spans["video"].as_array().unwrap() {
        let grid: Vec<u32> = video["grid"].as_array().unwrap().iter().map(int).collect();
        let per_group = grid[1] * grid[2] / 4;
        // Each group is a plain-text timestamp label, then the span.
        let runs = video["runs"].as_array().unwrap();
        let groups: Vec<&[Value]> = runs
            .split(|run| run[0] == "text")
            .filter(|group| !group.is_empty())
            .collect();
        assert_eq!(groups.len(), grid[0] as usize);
        for group in groups {
            assert_eq!(placeholder_span(&VIDEO_SPAN, per_group), expand(group));
        }
    }
}

/// Every valid long side a hint can resolve to: the multiples of 28 in
/// `[150, 3584]`, which include all the detail tiers.
fn hinted_long_sides() -> impl Iterator<Item = u32> {
    (168..=3584).step_by(28)
}

/// The peak row count over sources up to 7999 px a side at one long side,
/// asserting every accepted layout stays within `bound`. `shorts` picks the
/// short sides tried for a long side `n`.
fn peak_rows(long_side: u32, bound: u32, shorts: impl Fn(u32) -> Vec<u32>) -> u32 {
    let mut peak = 0;
    for n in 1..8000_u32 {
        for s in shorts(n) {
            for (w, h) in [(n, s), (s, n)] {
                if let Ok(l) = m3().image_layout(w, h, Some(i64::from(long_side))) {
                    assert!(
                        l.token_count <= bound,
                        "{w}x{h} at {long_side}: {} rows",
                        l.token_count
                    );
                    peak = peak.max(l.token_count);
                }
            }
        }
    }
    peak
}

/// The per-item row bound the engine sizes its inject buffer from holds at
/// every tier a hint can resolve to, and is reached at the 3584 tier.
///
/// A fast sweep: for every long side up to 7999 it tries the narrowest
/// accepted source (aspect 200) and its neighbor, which take the short-side
/// floor and grow the long side with it, and the square and its neighbor.
/// Those ends hold the peak at every named tier; seven other tiers peak in
/// between, a few rows higher, which the exhaustive sweep below covers. The
/// named-tier peaks pin the 1-ulp overshoot (2044^2 at 2016) and the narrow
/// upscale (4000 rows at 504 and 672, 4005 at 1288) against the values
/// brute-forced over MAX's Python for the design review.
#[test]
fn no_accepted_image_at_any_tier_exceeds_the_item_row_bound() {
    let bound = m3().max_item_rows().expect("M3 has a static row bound");
    assert_eq!(bound, 16_384);
    assert_eq!(m3().vision().max_soft_tokens(), Some(16_384));

    let ends = |n: u32| {
        let narrowest = n.div_ceil(200);
        let mut shorts = vec![narrowest, narrowest + 1, n.saturating_sub(1).max(1), n];
        shorts.retain(|&s| s <= n);
        shorts
    };
    let peaks: std::collections::BTreeMap<u32, u32> = hinted_long_sides()
        .map(|long_side| (long_side, peak_rows(long_side, bound, ends)))
        .collect();
    assert_eq!(peaks[&3584], 16_384);
    assert_eq!(peaks[&2016], 5_329);
    assert_eq!(peaks[&1288], 4_005);
    assert_eq!(peaks[&672], 4_000);
    assert_eq!(peaks[&504], 4_000);
}

/// The bound over every source shape up to 7999 px a side (aspect at most
/// 200) at every hinted long side: 123 tiers of about 32 million layouts
/// each, threaded. Too slow unoptimized; run it in release:
///
/// `cargo test -p multimodal --release --test it -- minimax_m3_max_parity:: --ignored`
#[test]
#[ignore = "exhaustive; run with --release"]
fn no_source_shape_at_any_tier_exceeds_the_item_row_bound() {
    let bound = m3().max_item_rows().expect("M3 has a static row bound");
    let all = |n: u32| (n.div_ceil(200)..=n).collect::<Vec<_>>();
    let tiers: Vec<u32> = hinted_long_sides().collect();
    let peak = std::thread::scope(|scope| {
        let handles: Vec<_> = tiers
            .iter()
            .map(|&long_side| scope.spawn(move || peak_rows(long_side, bound, all)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a sweep thread panicked"))
            .max()
    });
    assert_eq!(peak, Some(16_384));
}

/// A float the generator wrote as its 16 hex digits of IEEE bits.
fn f64_bits(v: &Value) -> f64 {
    let hex = v.as_str().unwrap_or_else(|| panic!("{v} is not hex bits"));
    f64::from_bits(u64::from_str_radix(hex, 16).unwrap())
}

/// Expands the generator's run-length gaps of an index list starting at 0.
fn indices(gaps: &Value) -> Vec<u32> {
    let mut out = vec![0];
    for gap in gaps.as_array().unwrap() {
        let (delta, count) = (int(&gap[0]), int(&gap[1]));
        for _ in 0..count {
            out.push(out.last().unwrap() + delta);
        }
    }
    out
}

/// The generator's `fnv1a64`.
fn fnv1a64(text: &str) -> String {
    let hash = text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    format!("{hash:016x}")
}

fn clip_header(name: &str) -> Vec<u8> {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "tests/testdata/m3_clip_headers",
        name,
    ]
    .iter()
    .collect();
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Whether each fixture clip is regular, as design D2 decides it: constant
/// frame durations, and either no edit list with no composition delay or one
/// edit starting at the first frame's delay. `-use_editlist 0` and the
/// variable frame rate are not, so their frames are selected by timestamp.
fn d2_verdict(name: &str) -> Result<(), IrregularTiming> {
    match name {
        "cfr_bframes_noelst_320x240_24fps_10s.mp4" => {
            Err(IrregularTiming::UncompensatedCompositionOffset { offset: 1024 })
        }
        "vfr_nob_320x240_30fps.mp4" => Err(IrregularTiming::VariableFrameDuration {
            first: 6000,
            other: 3000,
        }),
        _ => Ok(()),
    }
}

fn gcd(a: u128, b: u128) -> u128 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// `PyAV`'s probe of every header, from Mach's parsers: dimensions from the
/// sample entry, `stream.frames` as the `stts` total, and `average_rate` as
/// libavformat's `timescale * N / sum(stts durations)` in lowest terms. The
/// formula is checked on every clip, the variable-rate one included; the
/// regular clips' probes are what the layout consumes.
#[test]
fn clip_headers_probe_as_pyav_does() {
    let g = goldens();
    let probes = g["clip_probes"].as_object().unwrap();
    assert_eq!(probes.len(), 18);
    let mut regular = 0;
    for (name, want) in probes {
        let bytes = clip_header(name);
        let meta = parse_mp4_metadata(&bytes).unwrap();
        let timing = parse_track_timing(&bytes).unwrap();
        assert_eq!(
            (meta.width, meta.height),
            (int(&want["width"]), int(&want["height"])),
            "{name}"
        );
        let stts: Vec<(u32, u32)> = timing.time_to_sample().collect();
        let frames: u128 = stts.iter().map(|&(count, _)| u128::from(count)).sum();
        let ticks: u128 = stts
            .iter()
            .map(|&(count, delta)| u128::from(count) * u128::from(delta))
            .sum();
        assert_eq!(frames, u128::from(int(&want["stream_frames"])), "{name}");
        let (num, den) = (u128::from(timing.media_timescale) * frames, ticks);
        let g = gcd(num, den);
        let rate = if den == g {
            format!("{}", num / g)
        } else {
            format!("{}/{}", num / g, den / g)
        };
        assert_eq!(rate, want["average_rate"].as_str().unwrap(), "{name}");

        let verdict = timing.regular().map(|_| ());
        assert_eq!(verdict, d2_verdict(name), "{name}");
        let native_fps = match timing.regular() {
            Ok(timing) => {
                regular += 1;
                timing.native_fps()
            }
            // Laid out from the presentation timeline, frames selected by
            // timestamp (`m3_presentation.rs`).
            Err(_) => timing.presentation().expect(name).native_fps(),
        };
        assert_eq!(
            native_fps.to_bits(),
            f64_bits(&want["native_fps"]).to_bits(),
            "{name}"
        );
        assert_eq!(
            ClipProbe::from_mp4(&bytes),
            Ok(ClipProbe {
                width: meta.width,
                height: meta.height,
                total_frames: int(&want["stream_frames"]),
                native_fps: f64_bits(&want["native_fps"]),
            }),
            "{name}"
        );
    }
    assert_eq!(regular, 16);
}

/// A frame's two resizes and patch grid at the video tiers, the explicit long
/// sides around the segment bound, and the ulp overshoots, including the
/// 3584 ones MAX shrinks to the area budget rather than refusing.
#[test]
fn video_frame_layouts_match_max() {
    let g = goldens();
    let rows = g["video_frame_layouts"].as_array().unwrap();
    assert!(rows.len() > 1000);
    let mut shrunk = 0;
    for row in rows {
        let row = row.as_array().unwrap();
        let (w, h, long_side) = (int(&row[0]), int(&row[1]), int(&row[2]));
        let got = frame_layout(&VIDEO_CONFIG, w, h, long_side);
        let want = match &row[3..] {
            [reason] => Err(match reason.as_str() {
                Some("aspect") => LayoutError::AspectRatioTooExtreme,
                Some("non_positive") => LayoutError::NonPositiveDimension,
                _ => panic!("unknown refusal {reason}"),
            }),
            [th, tw, rh, rw, tokens] => {
                let l = got.unwrap_or_else(|e| panic!("{w}x{h} at {long_side}: {e}"));
                assert_eq!(
                    (l.target, l.resized, l.tokens_per_run),
                    ((int(th), int(tw)), (int(rh), int(rw)), int(tokens)),
                    "{w}x{h} at {long_side}"
                );
                shrunk += usize::from(l.target != l.resized);
                continue;
            }
            other => panic!("malformed row {other:?}"),
        };
        assert_eq!(got, want, "{w}x{h} at {long_side}");
    }
    assert!(shrunk > 0, "no row reaches the area budget");
}

/// MAX's constant-mode walk over native rates (NTSC fractions and sub-1 fps
/// sources included), requested rates and clip lengths.
#[test]
fn video_sampler_matches_max() {
    let g = goldens();
    let rows = g["video_sampler"].as_array().unwrap();
    assert!(rows.len() > 1000);
    for row in rows {
        let (total, native, fps) = (int(&row[0]), f64_bits(&row[1]), f64_bits(&row[2]));
        assert_eq!(
            sample_frame_indices(total, native, fps),
            indices(&row[3]),
            "{total} frames at {native} fps sampled at {fps}"
        );
    }
}

/// MAX's `.1f` label for every frame index of clips whose rates put labels on
/// the decimal ties (20 and 40 fps).
#[test]
fn video_labels_match_max() {
    let g = goldens();
    for row in g["video_labels"].as_array().unwrap() {
        let native = f64_bits(&row[0]);
        for (index, label) in row[1].as_array().unwrap().iter().enumerate() {
            let label = label.as_str().unwrap();
            assert_eq!(
                timestamp_label(f64::from(u32::try_from(index).unwrap()) / native),
                format!("]<]{label} seconds[>["),
                "frame {index} at {native} fps"
            );
        }
    }
}

/// Checks a Mach clip layout against MAX's, or Mach's segment refusal where
/// MAX's largest segment passes the item bound.
fn check_clip(case: &Value, got: &Result<ClipLayout, ClipError>) {
    let want = &case["max"];
    if let Some(reason) = want.get("refused").and_then(Value::as_str) {
        let ok = matches!(
            (reason, got),
            (
                "fps_range",
                Err(ClipError::Hint(HintError::FpsOutOfRange(_)))
            ) | (
                "long_side",
                Err(ClipError::Hint(HintError::LongSideOutOfRange(_)))
            ) | (
                "aspect",
                Err(ClipError::Layout(LayoutError::AspectRatioTooExtreme))
            ) | (
                "non_positive",
                Err(ClipError::Layout(LayoutError::NonPositiveDimension))
            ) | ("total_pixels", Err(ClipError::TooManyPixels { .. }))
                | ("fps_native", Err(ClipError::FpsExceedsNative { .. }))
        );
        assert!(ok, "{case}: MAX refuses ({reason}), Mach gave {got:?}");
        return;
    }
    let segments: Vec<u32> = want["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(int)
        .collect();
    let rows = u64::from(segments[0]) * u64::from(int(&want["tokens_per_run"]));
    if rows > 16_384 {
        assert_eq!(
            got,
            &Err(ClipError::SegmentTooLarge {
                rows,
                bound: 16_384
            }),
            "{case}"
        );
        return;
    }
    let l = got.as_ref().unwrap_or_else(|e| panic!("{case}: {e}"));
    let pair = |v: &Value| (int(&v[0]), int(&v[1]));
    assert_eq!(l.frame_indices, indices(&want["indices"]), "{case}");
    assert_eq!(l.frame.target, pair(&want["target"]), "{case}");
    assert_eq!(l.frame.resized, pair(&want["resized"]), "{case}");
    let grid: Vec<u32> = want["grid"].as_array().unwrap().iter().map(int).collect();
    assert_eq!(
        vec![l.grid_t, l.frame.grid_h, l.frame.grid_w],
        grid,
        "{case}"
    );
    assert_eq!(l.runs(), grid[0], "{case}");
    assert_eq!(
        l.frame.tokens_per_run,
        int(&want["tokens_per_run"]),
        "{case}"
    );
    let got_segments: Vec<u32> = l.segments().map(|s| s.runs).collect();
    assert_eq!(got_segments, segments, "{case}");
    let numbers: Vec<&str> = l
        .labels
        .iter()
        .map(|label| {
            label
                .strip_prefix("]<]")
                .and_then(|s| s.strip_suffix(" seconds[>["))
                .unwrap_or_else(|| panic!("malformed label {label}"))
        })
        .collect();
    if let Some(listed) = want.get("labels") {
        let listed: Vec<&str> = listed
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(numbers, listed, "{case}");
    }
    assert_eq!(
        fnv1a64(&numbers.join("\n")),
        want["labels_fnv1a64"].as_str().unwrap(),
        "{case}"
    );
}

/// Every fixture clip at the manifest's fps and tiers plus the fps range ends
/// and the explicit long sides, and a sweep of frame shapes, long sides and
/// clip timings: sampled indices, both resizes, the grid, per-run tokens,
/// segments, labels, and MAX's refusals in MAX's order. Fixture clips are
/// also laid out from their header bytes through Mach's parser and a wire
/// hint, which must give the same answer wherever Mach's timing rule
/// accepts the clip.
#[test]
fn video_clips_match_max() {
    let g = goldens();
    let cases = g["video_clips"].as_array().unwrap();
    assert!(cases.len() > 500);
    let (mut from_bytes, mut segment_refusals) = (0, 0);
    for case in cases {
        let probe = ClipProbe {
            width: int(&case["width"]),
            height: int(&case["height"]),
            total_frames: int(&case["total_frames"]),
            native_fps: f64_bits(&case["native_fps"]),
        };
        let (fps, long_side) = (f64_bits(&case["fps"]), int(&case["long_side"]));
        let got = clip_layout_at(&VIDEO_CONFIG, &probe, fps, long_side);
        segment_refusals += usize::from(matches!(got, Err(ClipError::SegmentTooLarge { .. })));
        check_clip(case, &got);

        let Some(name) = case["clip"].as_str() else {
            continue;
        };
        let Ok(parsed) = ClipProbe::from_mp4(&clip_header(name)) else {
            continue;
        };
        assert_eq!(parsed, probe, "{name}");
        #[allow(clippy::cast_possible_truncation)]
        let hint = LayoutHint {
            max_long_side: Some(long_side),
            fps: Some(fps as f32),
        }
        .normalized(MediaKind::Video);
        assert_eq!(hint.sampling_fps().to_bits(), fps.to_bits(), "{case}");
        assert_eq!(clip_layout(&VIDEO_CONFIG, &parsed, &hint), got, "{case}");
        from_bytes += 1;
    }
    // Every fixture clip, the two laid out from their presentation timeline
    // (variable rate, B-frames without an edit list) included.
    assert_eq!(from_bytes, 18 * 11);
    assert!(segment_refusals > 0, "no case reaches the segment bound");
}

/// The segment bound never refuses a clip at the video detail tiers, or at
/// any explicit long side up to 1764: no frame's run there passes a quarter
/// of the 16,384-row item bound. The narrow-source peak (4000 rows at 504 and
/// 672, 4005 at 1288) and 1764's overshooting square (4096) are reached.
///
/// A fast sweep of the same shapes as the image bound test: for every long
/// side up to 7999, the narrowest accepted source and its neighbor, and the
/// square and its neighbor. The exhaustive version below covers every shape.
#[test]
fn no_frame_at_or_below_1764_fills_more_than_a_quarter_segment() {
    let ends = |n: u32| {
        let narrowest = n.div_ceil(200);
        let mut shorts = vec![narrowest, narrowest + 1, n.saturating_sub(1).max(1), n];
        shorts.retain(|&s| s <= n);
        shorts
    };
    let peaks: std::collections::BTreeMap<u32, u32> = (168..=1764)
        .step_by(28)
        .map(|long_side| (long_side, video_peak_run(long_side, ends)))
        .collect();
    assert_eq!(peaks[&504], 4_000);
    assert_eq!(peaks[&672], 4_000);
    assert_eq!(peaks[&1288], 4_005);
    assert_eq!(peaks[&1764], 4_096);
    assert!(peaks.values().all(|&p| p <= 4_096));
}

/// The peak run over sources up to 7999 px a side at one long side.
fn video_peak_run(long_side: u32, shorts: impl Fn(u32) -> Vec<u32>) -> u32 {
    let mut peak = 0;
    for n in 1..8000_u32 {
        for s in shorts(n) {
            for (w, h) in [(n, s), (s, n)] {
                if let Ok(l) = frame_layout(&VIDEO_CONFIG, w, h, long_side) {
                    peak = peak.max(l.tokens_per_run);
                }
            }
        }
    }
    peak
}

/// Every source shape up to 7999 px a side at every long side up to 1764.
///
/// `cargo test -p multimodal --release --test it -- minimax_m3_max_parity:: --ignored`
#[test]
#[ignore = "exhaustive; run with --release"]
fn no_source_shape_at_or_below_1764_fills_more_than_a_quarter_segment() {
    let all = |n: u32| (n.div_ceil(200)..=n).collect::<Vec<_>>();
    let tiers: Vec<u32> = (168..=1764).step_by(28).collect();
    let peak = std::thread::scope(|scope| {
        let handles: Vec<_> = tiers
            .iter()
            .map(|&long_side| scope.spawn(move || video_peak_run(long_side, all)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a sweep thread panicked"))
            .max()
    });
    assert_eq!(peak, Some(4_096));
}
