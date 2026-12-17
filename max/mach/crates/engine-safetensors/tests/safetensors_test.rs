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
//! Synthetic `.safetensors` round-trip tests.
//!
//! No C++ test file exists for `SafeTensors.h/.cpp`; the bd task
//! description for T7 prescribes writing small synthetic files in
//! test, parsing them, and verifying shape/dtype/byte offsets.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::doc_markdown,
    clippy::manual_let_else,
    clippy::needless_borrows_for_generic_args,
    clippy::redundant_closure,
    clippy::redundant_closure_for_method_calls,
    clippy::useless_vec
)]

use std::{fs, path::Path};

use engine_safetensors::{SafeTensorsError, SafeTensorsFile, WeightLoader};

/// Build a `.safetensors` file in memory and write it to `dest`.
///
/// `tensors` is a list of `(name, dtype, shape, raw_bytes)`. Bytes
/// are written in the order given; the JSON header records each
/// tensor's `[start, end)` data_offsets relative to the data region.
/// Write a raw header + data-region payload to `dest`. Lets tests
/// build malformed files that the packed `write_safetensors` helper
/// can't express (overlapping ranges, holes, mismatched dtype × shape).
fn write_raw(dest: &Path, header_json: &str, data: &[u8]) {
    use std::io::Write;
    let header_bytes = header_json.as_bytes();
    let mut file = fs::File::create(dest).unwrap();
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(header_bytes).unwrap();
    file.write_all(data).unwrap();
}

fn write_safetensors(dest: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
    use std::io::Write;

    // Build JSON header.
    let mut header = serde_json::Map::new();
    let mut offset: usize = 0;
    for (name, dtype, shape, bytes) in tensors {
        let mut entry = serde_json::Map::new();
        entry.insert(
            "dtype".into(),
            serde_json::Value::String((*dtype).to_string()),
        );
        entry.insert(
            "shape".into(),
            serde_json::Value::Array(
                shape
                    .iter()
                    .map(|d| serde_json::Value::Number((*d as u64).into()))
                    .collect(),
            ),
        );
        let end = offset + bytes.len();
        entry.insert(
            "data_offsets".into(),
            serde_json::Value::Array(vec![
                serde_json::Value::Number((offset as u64).into()),
                serde_json::Value::Number((end as u64).into()),
            ]),
        );
        header.insert((*name).to_string(), serde_json::Value::Object(entry));
        offset = end;
    }

    let header_json = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let header_len = header_json.len() as u64;

    let mut file = fs::File::create(dest).unwrap();
    file.write_all(&header_len.to_le_bytes()).unwrap();
    file.write_all(&header_json).unwrap();
    for (_, _, _, bytes) in tensors {
        file.write_all(bytes).unwrap();
    }
}

#[test]
fn open_parses_header_and_records_offsets() {
    let dir = tempdir();
    let path = dir.path().join("model.safetensors");
    let weight_bytes: Vec<u8> = (0u8..16).collect(); // F32 [2,2] = 16 bytes
    let bias_bytes: Vec<u8> = (100u8..108).collect(); // F32 [2] = 8 bytes
    write_safetensors(
        &path,
        &[
            ("weight", "F32", &[2, 2], &weight_bytes),
            ("bias", "F32", &[2], &bias_bytes),
        ],
    );

    let file = SafeTensorsFile::open(&path).expect("open");
    assert_eq!(file.path(), path.as_path());
    assert_eq!(file.tensors().len(), 2);

    let weight = file.tensors().get("weight").expect("weight present");
    assert_eq!(weight.dtype, "F32");
    assert_eq!(weight.shape.as_slice(), &[2, 2]);
    assert_eq!(weight.data_offset, 0); // first tensor sits at the start
    assert_eq!(weight.byte_size, 16);

    let bias = file.tensors().get("bias").expect("bias present");
    assert_eq!(bias.dtype, "F32");
    assert_eq!(bias.shape.as_slice(), &[2]);
    assert_eq!(bias.data_offset, 16); // immediately after weight (16 bytes)
    assert_eq!(bias.byte_size, 8);

    // tensor_bytes returns the exact raw bytes we wrote.
    assert_eq!(
        file.tensor_bytes("weight").unwrap(),
        weight_bytes.as_slice()
    );
    assert_eq!(file.tensor_bytes("bias").unwrap(), bias_bytes.as_slice());
    assert!(file.tensor_bytes("missing").is_none());
}

#[test]
fn stage_loader_opens_only_the_selected_artifact() {
    let dir = tempdir();
    let stage = dir.path().join("stage-0.safetensors");
    write_safetensors(&stage, &[("layers.0.weight", "U8", &[2], &[7, 8])]);
    write_safetensors(
        &dir.path().join("stage-1.safetensors"),
        &[("layers.1.weight", "U8", &[2], &[9, 10])],
    );
    let loader = WeightLoader::load(&stage, str::to_owned).unwrap();
    assert_eq!(loader.file_count(), 1);
    assert_eq!(loader.len(), 1);
    assert_eq!(
        loader.iter().next().unwrap(),
        ("layers.0.weight", &[7, 8][..])
    );
}

#[test]
fn open_skips_metadata_key() {
    use std::io::Write;
    let dir = tempdir();
    let path = dir.path().join("with_meta.safetensors");

    // Hand-roll a header that has both a real tensor and a
    // __metadata__ entry.
    let header =
        r#"{"__metadata__":{"foo":"bar"},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let header_bytes = header.as_bytes();
    let mut file = fs::File::create(&path).unwrap();
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(header_bytes).unwrap();
    file.write_all(&[1u8, 2, 3, 4]).unwrap();

    let st = SafeTensorsFile::open(&path).expect("open");
    assert_eq!(st.tensors().len(), 1, "__metadata__ should be skipped");
    assert!(st.tensors().contains_key("w"));
    assert_eq!(st.tensor_bytes("w").unwrap(), &[1, 2, 3, 4]);
}

#[test]
fn open_rejects_file_shorter_than_eight_bytes() {
    let dir = tempdir();
    let path = dir.path().join("tiny.safetensors");
    fs::write(&path, &[0u8, 0, 0]).unwrap();

    let err = match SafeTensorsFile::open(&path) {
        Err(e) => e,
        Ok(_) => panic!("expected error"),
    };
    assert!(matches!(err, SafeTensorsError::TooSmall { .. }), "{err:?}");
}

#[test]
fn open_rejects_header_length_over_cap() {
    // A malformed header_length of 200 MiB on a tiny file must hit
    // the 100 MiB cap, not BadHeaderLength. Guards against unbounded
    // serde_json parsing on adversarial input. Mirrors the C++ cap
    // at SafeTensors.cpp:240.
    let dir = tempdir();
    let path = dir.path().join("huge_header.safetensors");
    let huge = 200u64 * 1024 * 1024;
    let mut bytes = huge.to_le_bytes().to_vec();
    bytes.extend_from_slice(b"{}");
    fs::write(&path, &bytes).unwrap();

    let err = match SafeTensorsFile::open(&path) {
        Err(e) => e,
        Ok(_) => panic!("expected error"),
    };
    assert!(
        matches!(err, SafeTensorsError::HeaderLengthOverCap { .. }),
        "{err:?}"
    );
}

#[test]
fn open_rejects_oversized_header_length() {
    let dir = tempdir();
    let path = dir.path().join("bad_len.safetensors");
    // header_len = 1_000_000 but file body has only a few bytes.
    let mut bytes = 1_000_000u64.to_le_bytes().to_vec();
    bytes.extend_from_slice(b"{}");
    fs::write(&path, &bytes).unwrap();

    let err = match SafeTensorsFile::open(&path) {
        Err(e) => e,
        Ok(_) => panic!("expected error"),
    };
    assert!(
        matches!(err, SafeTensorsError::BadHeaderLength { .. }),
        "{err:?}"
    );
}

#[test]
fn open_rejects_malformed_json() {
    use std::io::Write;
    let dir = tempdir();
    let path = dir.path().join("bad_json.safetensors");
    let bad_json = b"not json";
    let mut file = fs::File::create(&path).unwrap();
    file.write_all(&(bad_json.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(bad_json).unwrap();

    let err = match SafeTensorsFile::open(&path) {
        Err(e) => e,
        Ok(_) => panic!("expected error"),
    };
    assert!(matches!(err, SafeTensorsError::BadJson { .. }), "{err:?}");
}

#[test]
fn open_rejects_offsets_past_data_region() {
    use std::io::Write;
    let dir = tempdir();
    let path = dir.path().join("oob.safetensors");

    // data_offsets goes past the file's data region.
    let header = r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,1000]}}"#;
    let header_bytes = header.as_bytes();
    let mut file = fs::File::create(&path).unwrap();
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(header_bytes).unwrap();
    file.write_all(&[0u8, 0, 0, 0]).unwrap(); // only 4 bytes of data

    let err = match SafeTensorsFile::open(&path) {
        Err(e) => e,
        Ok(_) => panic!("expected error"),
    };
    assert!(
        matches!(err, SafeTensorsError::OffsetsOutOfBounds { .. }),
        "{err:?}"
    );
}

// ---- Byte-size mismatch (dtype × shape vs data_offsets span) ----

#[test]
fn open_rejects_byte_size_too_small_for_dtype_shape() {
    // F32 [2] = 8 bytes expected; data_offsets gives only 4.
    let dir = tempdir();
    let path = dir.path().join("short.safetensors");
    write_raw(
        &path,
        r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    let err = match SafeTensorsFile::open(&path) {
        Err(e) => e,
        Ok(_) => panic!("expected error"),
    };
    assert!(
        matches!(
            err,
            SafeTensorsError::ByteSizeMismatch {
                expected: 8,
                actual: 4,
                ..
            }
        ),
        "{err:?}"
    );
}

#[test]
fn open_rejects_byte_size_too_large_for_dtype_shape() {
    // F32 [1] = 4 bytes expected; data_offsets gives 8.
    let dir = tempdir();
    let path = dir.path().join("long.safetensors");
    write_raw(
        &path,
        r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,8]}}"#,
        &[0u8; 8],
    );
    let err = match SafeTensorsFile::open(&path) {
        Err(e) => e,
        Ok(_) => panic!("expected error"),
    };
    assert!(
        matches!(
            err,
            SafeTensorsError::ByteSizeMismatch {
                expected: 4,
                actual: 8,
                ..
            }
        ),
        "{err:?}"
    );
}

#[test]
fn open_rejects_unknown_dtype() {
    // Unknown / typo'd dtypes (e.g. "FOOBAR", "F32 ", "fp32") are
    // out-of-spec and must be rejected so a typo doesn't silently
    // bypass byte-size validation.
    let dir = tempdir();
    let path = dir.path().join("unknown_dtype.safetensors");
    write_raw(
        &path,
        r#"{"w":{"dtype":"FOOBAR","shape":[1],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    let err = match SafeTensorsFile::open(&path) {
        Err(e) => e,
        Ok(_) => panic!("expected error"),
    };
    assert!(
        matches!(err, SafeTensorsError::UnknownDtype { ref dtype, .. } if dtype == "FOOBAR"),
        "{err:?}"
    );
}

#[test]
fn open_rejects_dtype_with_trailing_whitespace() {
    // "F32 " (with trailing space) is a common typo / corruption
    // case that must NOT match the "F32" entry in the dtype table.
    let dir = tempdir();
    let path = dir.path().join("trailing_ws_dtype.safetensors");
    write_raw(
        &path,
        r#"{"w":{"dtype":"F32 ","shape":[1],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    let err = match SafeTensorsFile::open(&path) {
        Err(e) => e,
        Ok(_) => panic!("expected error"),
    };
    assert!(
        matches!(err, SafeTensorsError::UnknownDtype { .. }),
        "{err:?}"
    );
}

#[test]
fn open_rejects_duplicate_tensor_names() {
    // serde_json::Value silently collapses duplicate keys. The
    // safetensors spec disallows them. The custom visitor preserves
    // duplicates so we can reject with a typed error before any
    // tensor would be silently dropped.
    let dir = tempdir();
    let path = dir.path().join("dup.safetensors");
    write_raw(
        &path,
        // Two entries named "w". Without the visitor + dup check,
        // the first entry's metadata would be lost silently.
        r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"w":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#,
        &[0u8; 8],
    );
    let err = match SafeTensorsFile::open(&path) {
        Err(e) => e,
        Ok(_) => panic!("expected error"),
    };
    assert!(
        matches!(err, SafeTensorsError::DuplicateTensorName { ref name, .. } if name == "w"),
        "{err:?}"
    );
}

// ---- Sub-byte and recently-added dtypes ----

#[test]
fn open_accepts_f4_with_packed_byte_size() {
    // F4 is 4 bits per element; safetensors packs 2 F4 values per byte.
    // shape [8] → 8 * 4 / 8 = 4 bytes.
    let dir = tempdir();
    let path = dir.path().join("f4.safetensors");
    write_raw(
        &path,
        r#"{"w":{"dtype":"F4","shape":[8],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    let file = SafeTensorsFile::open(&path).expect("F4 should parse");
    let entry = file.tensors().get("w").expect("w present");
    assert_eq!(entry.dtype, "F4");
    assert_eq!(entry.byte_size, 4);
}

#[test]
fn open_accepts_f4_with_odd_element_count_ceil_rounding() {
    // Odd element count requires ceil rounding: shape [5] F4 →
    // ceil(5 * 4 / 8) = ceil(20/8) = 3 bytes. The 4th nibble in the
    // 3rd byte is padding.
    let dir = tempdir();
    let path = dir.path().join("f4_odd.safetensors");
    write_raw(
        &path,
        r#"{"w":{"dtype":"F4","shape":[5],"data_offsets":[0,3]}}"#,
        &[0u8; 3],
    );
    let file = SafeTensorsFile::open(&path).expect("F4 with odd count");
    assert_eq!(file.tensors().get("w").unwrap().byte_size, 3);
}

#[test]
fn open_rejects_f4_byte_size_mismatch() {
    // shape [8] F4 expects 4 bytes; giving 5 must be rejected.
    let dir = tempdir();
    let path = dir.path().join("f4_bad.safetensors");
    write_raw(
        &path,
        r#"{"w":{"dtype":"F4","shape":[8],"data_offsets":[0,5]}}"#,
        &[0u8; 5],
    );
    let err = match SafeTensorsFile::open(&path) {
        Err(e) => e,
        Ok(_) => panic!("expected ByteSizeMismatch"),
    };
    assert!(
        matches!(
            err,
            SafeTensorsError::ByteSizeMismatch {
                expected: 4,
                actual: 5,
                ..
            }
        ),
        "{err:?}"
    );
}

#[test]
fn open_accepts_f6_e2m3_with_packed_byte_size() {
    // F6_E2M3 is 6 bits per element. shape [4] → ceil(4 * 6 / 8) =
    // ceil(24/8) = 3 bytes.
    let dir = tempdir();
    let path = dir.path().join("f6.safetensors");
    write_raw(
        &path,
        r#"{"w":{"dtype":"F6_E2M3","shape":[4],"data_offsets":[0,3]}}"#,
        &[0u8; 3],
    );
    let file = SafeTensorsFile::open(&path).expect("F6_E2M3 should parse");
    assert_eq!(file.tensors().get("w").unwrap().byte_size, 3);
}

#[test]
fn open_accepts_f8_e8m0_as_one_byte_per_element() {
    // F8_E8M0 is 8 bits per element; shape [3] → 3 bytes.
    let dir = tempdir();
    let path = dir.path().join("f8e8m0.safetensors");
    write_raw(
        &path,
        r#"{"w":{"dtype":"F8_E8M0","shape":[3],"data_offsets":[0,3]}}"#,
        &[0u8; 3],
    );
    let file = SafeTensorsFile::open(&path).expect("F8_E8M0 should parse");
    let entry = file.tensors().get("w").unwrap();
    assert_eq!(entry.dtype, "F8_E8M0");
    assert_eq!(entry.byte_size, 3);
}

#[test]
fn open_accepts_c64_as_eight_bytes_per_element() {
    // C64 (complex with 32-bit parts) is 64 bits per element;
    // shape [2] → 16 bytes.
    let dir = tempdir();
    let path = dir.path().join("c64.safetensors");
    write_raw(
        &path,
        r#"{"w":{"dtype":"C64","shape":[2],"data_offsets":[0,16]}}"#,
        &[0u8; 16],
    );
    let file = SafeTensorsFile::open(&path).expect("C64 should parse");
    let entry = file.tensors().get("w").unwrap();
    assert_eq!(entry.dtype, "C64");
    assert_eq!(entry.byte_size, 16);
}

// ---- Contiguous coverage (no overlap, no holes, no trailing bytes) ----

#[test]
fn open_rejects_overlapping_ranges() {
    // Two F32 [1] tensors that share bytes [0, 4).
    let dir = tempdir();
    let path = dir.path().join("overlap.safetensors");
    write_raw(
        &path,
        r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    let err = match SafeTensorsFile::open(&path) {
        Err(e) => e,
        Ok(_) => panic!("expected error"),
    };
    assert!(
        matches!(err, SafeTensorsError::NonContiguousRanges { .. }),
        "{err:?}"
    );
}

#[test]
fn open_rejects_hole_between_ranges() {
    // a: [0, 4), b: [8, 12). Bytes [4, 8) are unindexed.
    let dir = tempdir();
    let path = dir.path().join("hole.safetensors");
    write_raw(
        &path,
        r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}}"#,
        &[0u8; 12],
    );
    let err = match SafeTensorsFile::open(&path) {
        Err(e) => e,
        Ok(_) => panic!("expected error"),
    };
    assert!(
        matches!(err, SafeTensorsError::NonContiguousRanges { .. }),
        "{err:?}"
    );
}

#[test]
fn open_rejects_trailing_unindexed_bytes() {
    // Only one tensor covering [0, 4) but data region is 8 bytes.
    let dir = tempdir();
    let path = dir.path().join("trailing.safetensors");
    write_raw(
        &path,
        r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &[0u8; 8],
    );
    let err = match SafeTensorsFile::open(&path) {
        Err(e) => e,
        Ok(_) => panic!("expected error"),
    };
    assert!(
        matches!(err, SafeTensorsError::NonContiguousRanges { .. }),
        "{err:?}"
    );
}

#[test]
fn open_rejects_leading_unindexed_bytes() {
    // First tensor starts at offset 4, not 0. Bytes [0, 4) are
    // unindexed. The coverage check reports the hole at the start.
    let dir = tempdir();
    let path = dir.path().join("leading.safetensors");
    write_raw(
        &path,
        r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#,
        &[0u8; 8],
    );
    let err = match SafeTensorsFile::open(&path) {
        Err(e) => e,
        Ok(_) => panic!("expected error"),
    };
    assert!(
        matches!(err, SafeTensorsError::NonContiguousRanges { .. }),
        "{err:?}"
    );
}

#[test]
fn open_accepts_zero_sized_tensors_alongside_full_coverage() {
    // Zero-sized tensors (data_offsets [N, N]) can appear anywhere
    // without breaking the contiguous-coverage invariant. The
    // non-zero tensors must still tile the data region.
    let dir = tempdir();
    let path = dir.path().join("with_zero.safetensors");
    write_raw(
        &path,
        // a: F32 [1] [0, 4); empty: I32 [0] [4, 4) (zero-sized);
        // b: F32 [1] [4, 8).
        r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"empty":{"dtype":"I32","shape":[0],"data_offsets":[4,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#,
        &[0u8; 8],
    );
    let file = SafeTensorsFile::open(&path).expect("zero-sized tensor should be allowed");
    assert_eq!(file.tensors().len(), 3);
    assert_eq!(file.tensors().get("empty").unwrap().byte_size, 0);
}

#[test]
fn open_accepts_empty_data_region_when_no_non_zero_tensors() {
    // Edge case: a file with only a zero-sized tensor and no data
    // region must parse successfully.
    let dir = tempdir();
    let path = dir.path().join("only_zero.safetensors");
    write_raw(
        &path,
        r#"{"e":{"dtype":"I32","shape":[0],"data_offsets":[0,0]}}"#,
        &[],
    );
    let file = SafeTensorsFile::open(&path).expect("empty data region with zero-sized tensor");
    assert_eq!(file.tensors().len(), 1);
    assert_eq!(file.tensors().get("e").unwrap().byte_size, 0);
}

#[test]
fn weight_loader_walks_directory_in_sorted_order() {
    let dir = tempdir();

    // Write three .safetensors files, plus an unrelated .txt that should be ignored.
    write_safetensors(
        &dir.path().join("c.safetensors"),
        &[("c_w", "F32", &[1], &[3u8, 0, 0, 0])],
    );
    write_safetensors(
        &dir.path().join("a.safetensors"),
        &[("a_w", "F32", &[1], &[1u8, 0, 0, 0])],
    );
    write_safetensors(
        &dir.path().join("b.safetensors"),
        &[("b_w", "F32", &[1], &[2u8, 0, 0, 0])],
    );
    fs::write(dir.path().join("notes.txt"), "unrelated").unwrap();

    let loader = WeightLoader::load(dir.path(), |n| n.to_string()).expect("load");
    assert_eq!(loader.file_count(), 3);
    assert_eq!(loader.len(), 3);
    assert!(!loader.is_empty());

    // Files are sorted: a, b, c. Within a single-tensor file, the
    // iterator hands back that one tensor.
    let collected: Vec<(String, Vec<u8>)> = loader
        .iter()
        .map(|(n, b)| (n.to_string(), b.to_vec()))
        .collect();
    assert_eq!(
        collected,
        vec![
            ("a_w".into(), vec![1, 0, 0, 0]),
            ("b_w".into(), vec![2, 0, 0, 0]),
            ("c_w".into(), vec![3, 0, 0, 0]),
        ],
    );
}

#[test]
fn weight_loader_applies_name_transform() {
    let dir = tempdir();
    write_safetensors(
        &dir.path().join("0.safetensors"),
        &[
            ("layers.0.weight", "F32", &[1], &[1, 0, 0, 0]),
            ("layers.0.bias", "F32", &[1], &[2, 0, 0, 0]),
        ],
    );

    let loader = WeightLoader::load(dir.path(), |n| format!("model.{n}")).expect("load");
    assert_eq!(loader.len(), 2);

    let mut names: Vec<String> = loader.iter().map(|(n, _)| n.to_string()).collect();
    names.sort();
    assert_eq!(
        names,
        vec![
            "model.layers.0.bias".to_string(),
            "model.layers.0.weight".to_string(),
        ]
    );
}

#[test]
fn weight_loader_iter_with_metadata_carries_dtype_and_shape() {
    let dir = tempdir();
    write_safetensors(
        &dir.path().join("m.safetensors"),
        &[("w", "BF16", &[3, 4], &vec![7u8; 24])],
    );

    let loader = WeightLoader::load(dir.path(), |n| n.to_string()).expect("load");
    let mut seen = 0;
    for (renamed, original, meta) in loader.iter_with_metadata() {
        assert_eq!(renamed, "w");
        assert_eq!(original, "w");
        assert_eq!(meta.dtype, "BF16");
        assert_eq!(meta.shape.as_slice(), &[3, 4]);
        assert_eq!(meta.byte_size, 24);
        seen += 1;
    }
    assert_eq!(seen, 1);
}

#[test]
fn weight_loader_errors_on_empty_directory() {
    let dir = tempdir();
    let err = match WeightLoader::load(dir.path(), |n| n.to_string()) {
        Err(e) => e,
        Ok(_) => panic!("expected error"),
    };
    assert!(
        matches!(err, SafeTensorsError::EmptyDirectory { .. }),
        "{err:?}"
    );
}

fn weight_transform(json: &str) -> engine_core::pipeline_artifact::WeightTransform {
    serde_json::from_str(json).unwrap()
}

#[test]
fn weight_loader_applies_a_weight_transform() {
    let dir = tempdir();
    write_safetensors(
        &dir.path().join("m.safetensors"),
        &[
            ("model.norm.weight", "BF16", &[2], &[1u8; 4]),
            ("model.attn.k_scale", "F32", &[1], &[2u8; 4]),
            ("model.mlp.weight_scale", "U8", &[4], &[3u8; 4]),
        ],
    );
    let transform = weight_transform(
        r#"{"rules": [
            {"rule": "Ignore", "pattern": "_scale$", "reason": "unused"},
            {"rule": "WeightRenaming", "pattern": "^model\\.", "replacement": ""}
        ]}"#,
    );
    let transform_with_bitcast = weight_transform(
        r#"{"rules": [
            {"rule": "WeightRenaming", "pattern": "^model\\.", "replacement": ""},
            {"rule": "Bitcast", "pattern": "\\.weight_scale$", "src": "uint8",
             "dst": "float8_e8m0fnu"}
        ]}"#,
    );

    let loader = WeightLoader::load_with_transform(dir.path(), &transform).expect("load");
    let names: Vec<&str> = loader.iter().map(|(name, _)| name).collect();
    assert_eq!(names, ["norm.weight"]);
    assert_eq!(loader.ignored().len(), 1);
    assert_eq!(
        (
            loader.ignored()[0].reason.as_str(),
            loader.ignored()[0].count
        ),
        ("unused", 2)
    );

    let loader =
        WeightLoader::load_with_transform(dir.path(), &transform_with_bitcast).expect("load");
    let mut supplied: Vec<(&str, &str)> = loader
        .supplied_weights()
        .iter()
        .map(|w| (w.name, w.dtype))
        .collect();
    supplied.sort_unstable();
    assert_eq!(
        supplied,
        [
            ("attn.k_scale", "F32"),
            ("mlp.weight_scale", "F8_E8M0"),
            ("norm.weight", "BF16"),
        ]
    );
}

#[test]
fn weight_loader_refuses_a_transform_that_merges_weights() {
    let dir = tempdir();
    write_safetensors(
        &dir.path().join("m.safetensors"),
        &[
            ("language_model.norm", "BF16", &[2], &[1u8; 4]),
            ("model.language_model.norm", "BF16", &[2], &[1u8; 4]),
        ],
    );
    let transform = weight_transform(
        r#"{"rules": [{"rule": "WeightRenaming", "pattern": "^(model\\.)?language_model\\.",
                       "replacement": ""}]}"#,
    );
    let Err(err) = WeightLoader::load_with_transform(dir.path(), &transform) else {
        panic!("expected a collision");
    };
    assert!(
        matches!(&err, SafeTensorsError::WeightTransformCollision { name, .. } if name == "norm"),
        "{err:?}"
    );
}

// ---- Minimal tempdir helper (no extra dep) ---------------------------------

struct TempDir {
    path: std::path::PathBuf,
}

impl TempDir {
    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn released_pages_read_back_unchanged() {
    // The engine drops a checkpoint's resident pages after initialization but
    // keeps the slices it handed out, so every slice must read the same bytes
    // afterwards: from a span of whole pages and from a page shared at an edge.
    let dir = tempdir();
    let path = dir.path().join("model.safetensors");
    let big: Vec<u8> = (0..3 * 4096 + 17_usize).map(|i| (i % 251) as u8).collect();
    let small = [42u8; 8];
    write_safetensors(
        &path,
        &[
            ("big", "U8", &[big.len()], &big),
            ("small", "U8", &[small.len()], &small),
        ],
    );
    let loader = WeightLoader::load(&path, |n| n.to_string()).expect("load");
    let borrowed: Vec<(String, &[u8])> = loader
        .iter()
        .map(|(name, bytes)| (name.to_string(), bytes))
        .collect();

    assert!(loader.release_all_pages() >= big.len() + small.len());

    for (name, bytes) in borrowed {
        let expected: &[u8] = if name == "big" { &big } else { &small };
        assert_eq!(bytes, expected, "{name} changed across the release");
    }
}

#[test]
fn pinned_span_is_page_aligned_and_skipped_by_release() {
    // A registered table must stay mapped: its span rounds out to whole pages
    // and `release_all_pages` advises every other byte of the file.
    let dir = tempdir();
    let path = dir.path().join("model.safetensors");
    let head = [1u8; 100];
    let table: Vec<u8> = (0..2 * 4096 + 9_usize).map(|i| (i % 251) as u8).collect();
    let tail = vec![7u8; 3 * 4096];
    write_safetensors(
        &path,
        &[
            ("head", "U8", &[head.len()], &head),
            ("table", "U8", &[table.len()], &table),
            ("tail", "U8", &[tail.len()], &tail),
        ],
    );
    let file_len = fs::metadata(&path).unwrap().len() as usize;
    let loader = WeightLoader::load(&path, |n| n.to_string()).expect("load");
    let bytes = loader
        .iter()
        .find_map(|(name, b)| (name == "table").then_some(b))
        .expect("table");

    let page = engine_safetensors::host_page_size();
    let (ptr, len) = loader
        .pin_span(bytes, |ptr, len| Ok::<_, ()>((ptr, len)))
        .expect("span inside the mapping")
        .unwrap();
    let (start, end) = (ptr as usize, ptr as usize + len);
    assert_eq!(start % page, 0);
    assert_eq!(len % page, 0);
    assert!(start <= bytes.as_ptr() as usize);
    assert!(bytes.as_ptr() as usize + bytes.len() <= end);
    assert!(
        len < bytes.len() + 2 * page,
        "rounds out by under a page per end"
    );

    assert_eq!(loader.release_all_pages(), file_len - len);
    assert_eq!(bytes, &table[..], "pinned bytes read back unchanged");

    let register = |_, _| Ok::<(), ()>(());
    assert!(loader.pin_span(&[], register).is_none());
    assert!(
        loader.pin_span(&table, register).is_none(),
        "another mapping"
    );
}

#[test]
fn failed_registration_leaves_pages_releasable() {
    let dir = tempdir();
    let path = dir.path().join("model.safetensors");
    let table = vec![3u8; 4 * 4096];
    write_safetensors(&path, &[("table", "U8", &[table.len()], &table)]);
    let file_len = fs::metadata(&path).unwrap().len() as usize;
    let loader = WeightLoader::load(&path, |n| n.to_string()).expect("load");
    let (_, bytes) = loader.iter().next().expect("table");

    let refused = loader.pin_span(bytes, |_, _| Err::<(), _>("refused"));
    assert_eq!(refused, Some(Err("refused")));
    assert_eq!(loader.release_all_pages(), file_len);
}

fn tempdir() -> TempDir {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "engine-safetensors-test-{}-{}-{}",
        std::process::id(),
        std::thread::current()
            .name()
            .unwrap_or("anon")
            .replace(['/', ':'], "_"),
        id,
    ));
    fs::create_dir_all(&path).unwrap();
    TempDir { path }
}
