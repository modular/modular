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
//! End-to-end MEF-versus-checkpoint contract tests: real `.safetensors` files
//! read through the real [`WeightLoader`], against a real
//! `<mef>.weight-registry.json` sidecar bound to a real file hash.
//!
//! The unit tests in `src/contract.rs` cover the comparison in isolation. These
//! cover the wiring around it — that the loader's own dtype/shape metadata is
//! what reaches the check, that the adaptation's *output* is compared rather
//! than the raw header, and that the sidecar's hash binding actually refuses a
//! contract written for a different MEF.
//!
//! The failure being prevented: Mach hands MAX `(name, pointer)` with no dtype,
//! no shape and no length, MAX reads each pointer at the MEF's declared width,
//! and the safetensors data region is contiguous — so a mis-sized read lands in
//! a plausible neighbouring tensor and the model generates fluent, wrong
//! output. Nothing else in the stack catches it.

#![allow(clippy::doc_markdown)]

use std::{fs, path::Path};

use engine_safetensors::{
    WeightLoader, check_weights_against_contract, read_weight_contract, weight_contract_path,
};

/// Write a `.safetensors` file holding `tensors` as `(name, dtype, shape,
/// bytes)`, laid out contiguously in the order given — the same layout the real
/// converter emits, and the reason an over-read finds valid-looking data.
fn write_safetensors(dest: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
    use std::io::Write;

    let mut header = serde_json::Map::new();
    let mut offset: usize = 0;
    for (name, dtype, shape, bytes) in tensors {
        let end = offset + bytes.len();
        header.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }

    let header_json = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut file = fs::File::create(dest).unwrap();
    file.write_all(&(header_json.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(&header_json).unwrap();
    for (_, _, _, bytes) in tensors {
        file.write_all(bytes).unwrap();
    }
}

/// Write a stand-in MEF (any bytes: the binding is a content hash) plus the
/// weight-registry sidecar beside it, and return the MEF path.
fn write_mef_and_contract(dir: &Path, weights: &serde_json::Value) -> String {
    let mef = dir.join("model.mef");
    fs::write(&mef, b"not a real MEF, but a real hash").unwrap();
    let mef_path = mef.to_string_lossy().into_owned();
    let sha = engine_core::mef_hash::mef_sha256(&mef_path).unwrap();
    fs::write(
        weight_contract_path(&mef_path),
        serde_json::to_vec_pretty(&serde_json::json!({
            "model": "test/model",
            "ep_size": 1,
            "mef_sha256": sha,
            "num_weights": weights.as_object().unwrap().len(),
            "weights": weights.clone(),
        }))
        .unwrap(),
    )
    .unwrap();
    mef_path
}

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

fn tempdir() -> TempDir {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "engine-safetensors-contract-{}-{}",
        std::process::id(),
        id,
    ));
    fs::create_dir_all(&path).unwrap();
    TempDir { path }
}

/// The exact failure the guard exists for, end to end.
///
/// The checkpoint stores `A_log` as bf16; the MEF declares it f32. The bytes
/// that follow it belong to a real neighbouring tensor, so MAX's 64-byte read
/// through a 32-byte tensor's pointer returns plausible values and nothing
/// downstream can tell. The loader's metadata is enough to refuse it here.
#[test]
fn a_f32_mef_over_a_bf16_checkpoint_is_caught_before_the_pointer_handoff() {
    let dir = tempdir();
    write_safetensors(
        &dir.path().join("model.safetensors"),
        &[
            ("layers.0.linear_attn.A_log", "BF16", &[16], &[0x11u8; 32]),
            // The tensor an over-read would walk into.
            ("layers.0.linear_attn.dt_bias", "BF16", &[16], &[0x22u8; 32]),
        ],
    );
    let mef_path = write_mef_and_contract(
        dir.path(),
        &serde_json::json!({
            "layers.0.linear_attn.A_log": {"dtype": "DType.float32", "shape": [16]},
            "layers.0.linear_attn.dt_bias": {"dtype": "DType.bfloat16", "shape": [16]},
        }),
    );

    let loader = WeightLoader::load(dir.path(), std::string::ToString::to_string).expect("load");
    let contract = read_weight_contract(&mef_path)
        .expect("readable sidecar")
        .expect("sidecar present");
    let err = check_weights_against_contract(&contract, &loader.supplied_weights())
        .expect_err("an f32 MEF over bf16 bytes must be refused");

    assert!(err.contains("layers.0.linear_attn.A_log"), "{err}");
    assert!(err.contains("64 bytes"), "expected the MEF width: {err}");
    assert!(err.contains("32 bytes"), "expected the actual width: {err}");
    // The reason the mismatch is dangerous rather than merely wrong belongs in
    // the message: whoever reads it at 3am should not have to rediscover it.
    assert!(err.contains("neighbouring tensor"), "{err}");
}

/// A name the MEF resolves that the loader's rename never produces. MAX would
/// fail the lookup, but only after the pointer table is built, and with no
/// statement of which side is wrong.
#[test]
fn a_rename_drift_names_the_missing_weight() {
    let dir = tempdir();
    write_safetensors(
        &dir.path().join("model.safetensors"),
        &[("model.embed_tokens.weight", "BF16", &[4, 4], &[0u8; 32])],
    );
    let mef_path = write_mef_and_contract(
        dir.path(),
        &serde_json::json!({
            "embed_tokens.weight": {"dtype": "DType.bfloat16", "shape": [4, 4]},
        }),
    );

    // The rename the registry entry would have carried is absent, so the
    // checkpoint name reaches MAX unchanged.
    let loader = WeightLoader::load(dir.path(), std::string::ToString::to_string).expect("load");
    let contract = read_weight_contract(&mef_path)
        .expect("readable sidecar")
        .expect("sidecar present");
    let err = check_weights_against_contract(&contract, &loader.supplied_weights())
        .expect_err("a missing name must be refused");
    assert!(err.contains("embed_tokens.weight"), "{err}");
}

/// A sidecar found beside a different MEF must not be trusted: the path alone
/// cannot reveal a re-export, and a stale contract that happens to parse is
/// worse than none.
#[test]
fn a_contract_written_for_a_different_mef_is_refused() {
    let dir = tempdir();
    let mef_path = write_mef_and_contract(
        dir.path(),
        &serde_json::json!({"a.weight": {"dtype": "DType.bfloat16", "shape": [2]}}),
    );
    fs::write(&mef_path, b"re-exported, different bytes").unwrap();

    let err = read_weight_contract(&mef_path).expect_err("stale contract must be refused");
    assert!(err.contains("describes a different MEF"), "{err}");
}

#[test]
fn a_contract_with_no_hash_is_refused_rather_than_trusted() {
    let dir = tempdir();
    let mef = dir.path().join("model.mef");
    fs::write(&mef, b"mef").unwrap();
    let mef_path = mef.to_string_lossy().into_owned();
    fs::write(
        weight_contract_path(&mef_path),
        br#"{"weights": {"a.weight": {"dtype": "BF16", "shape": [2]}}}"#,
    )
    .unwrap();

    let err = read_weight_contract(&mef_path).expect_err("an unbound contract must be refused");
    assert!(err.contains("mef_sha256"), "{err}");
}

/// No sidecar is a distinct state from a passing check, and the caller has to
/// be able to say so in the log.
#[test]
fn a_missing_contract_reads_as_absent_not_as_agreement() {
    let dir = tempdir();
    let mef = dir.path().join("model.mef");
    fs::write(&mef, b"mef").unwrap();
    assert!(
        read_weight_contract(&mef.to_string_lossy())
            .expect("absence is not an error")
            .is_none(),
    );
}
