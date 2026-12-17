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
//! The weights a vision MEF binds: which tensors, under which names, from
//! which bytes, checked against the export's weight registry.
//!
//! The model's [`WeightAdaptation`], the rule its language weights load by,
//! selects the vision set too. Gemma 4 and Qwen3.5 hand MAX every checkpoint
//! tensor under the registry's renames and let it resolve the names it
//! declares. MiniMax-M3 hands it exactly the vision set its adaptation
//! produces, every tensor as stored.
//!
//! `<vision mef>.weight-registry.json`, when present, records every weight the
//! vision graph declares. Every declared weight must then be supplied with
//! exactly that dtype and shape: the pointer table drops both, and a vision
//! tower has no quantized weights whose dtype could legitimately be relabelled.

use std::borrow::Cow;

use engine_core::WeightAdaptation;
use engine_safetensors::{
    AdaptedWeight, SuppliedWeight, WeightContract, WeightLoader, check_weights_exactly,
    read_weight_contract, supplied_from_adapted, weight_contract_path,
};

/// The vision MEF's weights as MAX receives them.
pub struct VisionWeightBinding {
    /// Weight names, in step with [`Self::ptrs`].
    pub names: Vec<String>,
    /// Host pointers into the loader's mmap or into [`Self::owned`].
    pub ptrs: Vec<*const u8>,
    /// Buffers an adaptation materialized. Moving them keeps the pointers
    /// valid (a `Vec`'s heap buffer does not move), so the executor holds them
    /// beside the loader for as long as the vision model lives.
    pub owned: Vec<Vec<u8>>,
    /// Weight-registry entries checked, or `None` when the vision MEF has no
    /// sidecar and the binding went unchecked.
    pub checked: Option<usize>,
    /// What this binding captured of the vision MEF's weight-registry
    /// contract — the encoder identity the dKV store hash folds, so a
    /// revised encoder export whose MEF bytes moved rekeys the share (a
    /// graph-only fix at an unchanged registry included; a pure recompile
    /// rekeys too), and a fine-tune at identical shapes rekeys through
    /// the shard digests its re-export records — `Unrecorded` when
    /// the MEF ships no sidecar, or `Refused` when the gated shard
    /// verification found the record disagreeing with the bytes (the
    /// driver skips the tier on it).
    pub checkpoint_identity: engine_core::CheckpointIdentity,
}

/// Selects the vision weights `adaptation` adapts from `loader` and checks
/// them against the weight-registry sidecar beside `vision_mef_path`, if any:
/// names, dtypes, shapes — and, when the sidecar records the checkpoint's
/// shard digests and `verify_shards` (the dKV gate: the pass runs only on
/// a boot whose tier attaches) is set, the bytes `weights_path` holds
/// against them, since the identity below folds them and must never claim
/// bytes no load verified. A disagreement there refuses the tier, never
/// the boot: it lands in the binding's
/// [`CheckpointIdentity::Refused`] capture for the driver to skip the
/// tier with. A `gen_mef` vision export records none, so the gate
/// matters only to a hand-built record.
///
/// The returned pointers borrow `loader`'s mmap: keep the loader alive as long
/// as the binding's pointers are in use.
///
/// # Errors
/// An adaptation refusal, an unusable or stale sidecar (one bound to another
/// MEF's sha256), or any missing, extra or mismatched weight. A checkpoint
/// whose shards disagree with the sidecar's record is not an error: it is
/// the `Refused` capture above.
pub fn bind_vision_weights(
    loader: &WeightLoader,
    adaptation: &WeightAdaptation,
    vision_mef_path: &str,
    weights_path: &std::path::Path,
    verify_shards: bool,
) -> Result<VisionWeightBinding, String> {
    let contract = read_weight_contract(vision_mef_path)?;
    let check = |supplied: &[SuppliedWeight<'_>], exhaustive| {
        check_against(contract.as_ref(), supplied, exhaustive, vision_mef_path)
    };
    let adapted = match adaptation {
        WeightAdaptation::MiniMaxM3 { .. } => Some(loader.adapt_minimax_m3_vision()?),
        WeightAdaptation::Standard => None,
    };
    let binding = if let Some(adapted) = adapted {
        let checked = check(&supplied_from_adapted(&adapted), true)?;
        bind_adapted(adapted, checked)
    } else {
        let checked = check(&loader.supplied_weights(), false)?;
        let (names, ptrs) = loader
            .iter()
            .map(|(name, bytes)| (name.to_owned(), bytes.as_ptr()))
            .unzip();
        VisionWeightBinding {
            names,
            ptrs,
            owned: Vec::new(),
            checked,
            checkpoint_identity: engine_core::CheckpointIdentity::Unrecorded,
        }
    };
    // The registry and MEF binding the sidecar check already hashed, plus
    // the recorded shard digests once the gate verified them: a revised
    // export rekeys even at an unchanged registry, a pure recompile rekeys
    // with it, and a fine-tune at identical shapes rekeys through the
    // digests its re-export records (the same fold the target term makes).
    // The shard hash is the expensive step, so it runs after the registry
    // checks above refused the boots it would never verify.
    Ok(VisionWeightBinding {
        checkpoint_identity: contract_identity(contract.as_ref(), weights_path, verify_shards),
        ..binding
    })
}

/// An adaptation's exact vision set as MAX receives it, keeping the buffers
/// it materialized.
fn bind_adapted(adapted: Vec<AdaptedWeight<'_>>, checked: Option<usize>) -> VisionWeightBinding {
    let mut binding = VisionWeightBinding {
        names: Vec::with_capacity(adapted.len()),
        ptrs: Vec::with_capacity(adapted.len()),
        owned: Vec::new(),
        checked,
        checkpoint_identity: engine_core::CheckpointIdentity::Unrecorded,
    };
    for w in adapted {
        binding.names.push(w.name);
        match w.bytes {
            Cow::Borrowed(bytes) => binding.ptrs.push(bytes.as_ptr()),
            Cow::Owned(bytes) => {
                binding.ptrs.push(bytes.as_ptr());
                binding.owned.push(bytes);
            }
        }
    }
    binding
}

/// The encoder identity [`bind_vision_weights`] captures for
/// `vision_mef_path`, read from its weight-registry contract without loading
/// the MEF or binding any weight. A pipeline folds it into every stage's dKV
/// share, and only its first stage loads the encoder. `verify_shards` gates
/// the shard check as it does there.
///
/// # Errors
/// An unusable or stale sidecar, which the first stage's load refuses too.
pub fn vision_encoder_identity(
    vision_mef_path: &str,
    weights_path: &std::path::Path,
    verify_shards: bool,
) -> Result<engine_core::CheckpointIdentity, String> {
    let contract = read_weight_contract(vision_mef_path)?;
    Ok(contract_identity(
        contract.as_ref(),
        weights_path,
        verify_shards,
    ))
}

fn contract_identity(
    contract: Option<&WeightContract>,
    weights_path: &std::path::Path,
    verify_shards: bool,
) -> engine_core::CheckpointIdentity {
    contract.map_or(engine_core::CheckpointIdentity::Unrecorded, |c| {
        crate::runtime_bridge::verified_target_identity(c, weights_path, verify_shards)
    })
}

fn check_against(
    contract: Option<&WeightContract>,
    supplied: &[SuppliedWeight<'_>],
    exhaustive: bool,
    vision_mef_path: &str,
) -> Result<Option<usize>, String> {
    contract
        .map(|c| {
            check_weights_exactly(c, supplied, exhaustive).map_err(|e| {
                format!(
                    "vision weights do not match {}: {e}",
                    weight_contract_path(vision_mef_path).display()
                )
            })
        })
        .transpose()
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashMap,
        fs,
        io::Write,
        path::{Path, PathBuf},
    };

    use serde_json::{Value, json};

    use super::*;

    struct TempDir(PathBuf);

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn tempdir(tag: &str) -> TempDir {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "engine-rt-vision-weights-{tag}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir_all(&path).unwrap();
        TempDir(path)
    }

    fn write_safetensors(dest: &Path, tensors: &[(&str, &str, &[usize], Vec<u8>)]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, bytes) in tensors {
            header.insert(
                (*name).to_owned(),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes.len()]}),
            );
            offset += bytes.len();
        }
        let header = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut file = fs::File::create(dest).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header).unwrap();
        for (.., bytes) in tensors {
            file.write_all(bytes).unwrap();
        }
    }

    /// A stand-in MEF and, when `weights` is given, the sidecar bound to its
    /// sha256 (or to `sha` when that is given instead).
    fn write_mef(dir: &Path, weights: Option<&Value>, sha: Option<&str>) -> String {
        let mef = dir.join("vision.mef");
        fs::write(&mef, b"a vision MEF").unwrap();
        let mef = mef.to_string_lossy().into_owned();
        if let Some(weights) = weights {
            let real = engine_core::mef_hash::mef_sha256(&mef).unwrap();
            fs::write(
                weight_contract_path(&mef),
                json!({"mef_sha256": sha.unwrap_or(&real), "weights": weights}).to_string(),
            )
            .unwrap();
        }
        mef
    }

    const M3: WeightAdaptation = WeightAdaptation::MiniMaxM3 {
        num_hidden_layers: 60,
    };

    const PATCH: &str = "vision_tower.vision_model.embeddings.patch_embedding.weight";

    /// A tiny M3 checkpoint: an f32 `[2, 1, 2, 1, 1]` patch embedding, one
    /// encoder bias, one projector bias, and a language tensor.
    fn m3_checkpoint(dir: &Path) -> WeightLoader {
        let patch: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        write_safetensors(
            &dir.join("model.safetensors"),
            &[
                (PATCH, "F32", &[2, 1, 2, 1, 1], patch),
                (
                    "vision_tower.vision_model.encoder.layers.0.mlp.fc1.bias",
                    "BF16",
                    &[2],
                    vec![1; 4],
                ),
                (
                    "multi_modal_projector.linear_1.bias",
                    "BF16",
                    &[2],
                    vec![2; 4],
                ),
                ("language_model.lm_head.weight", "BF16", &[2], vec![3; 4]),
            ],
        );
        WeightLoader::load(dir, ToString::to_string).unwrap()
    }

    fn m3_registry() -> Value {
        json!({
            "vision_model.embeddings.patch_embedding.weight":
                {"dtype": "float32", "shape": [2, 1, 2, 1, 1], "device": "cpu"},
            "vision_model.encoder.layers.0.mlp.fc1.bias":
                {"dtype": "bfloat16", "shape": [2], "device": "cpu"},
            "multi_modal_projector.linear_1.bias":
                {"dtype": "bfloat16", "shape": [2], "device": "cpu"},
        })
    }

    #[test]
    fn m3_binds_its_adapted_vision_set_from_the_mmap() {
        let dir = tempdir("m3");
        let loader = m3_checkpoint(&dir.0);
        let mef = write_mef(&dir.0, Some(&m3_registry()), None);
        let b = bind_vision_weights(&loader, &M3, &mef, &dir.0, true).expect("binds");
        assert_eq!(b.checked, Some(3));
        assert_eq!(
            b.names,
            [
                "multi_modal_projector.linear_1.bias",
                "vision_model.embeddings.patch_embedding.weight",
                "vision_model.encoder.layers.0.mlp.fc1.bias",
            ]
        );
        assert!(b.owned.is_empty());
        let mmap: HashMap<&str, *const u8> = loader
            .iter()
            .map(|(n, bytes)| (n, bytes.as_ptr()))
            .collect();
        assert_eq!(
            b.ptrs,
            [
                mmap["multi_modal_projector.linear_1.bias"],
                mmap[PATCH],
                mmap["vision_tower.vision_model.encoder.layers.0.mlp.fc1.bias"],
            ]
        );
    }

    #[test]
    fn without_a_sidecar_the_binding_is_unchecked() {
        let dir = tempdir("m3-nosidecar");
        let loader = m3_checkpoint(&dir.0);
        let mef = write_mef(&dir.0, None, None);
        let b = bind_vision_weights(&loader, &M3, &mef, &dir.0, true).expect("binds");
        assert_eq!((b.checked, b.names.len()), (None, 3));
        assert!(
            matches!(
                b.checkpoint_identity,
                engine_core::CheckpointIdentity::Unrecorded
            ),
            "no sidecar leaves no identity to fold"
        );
    }

    /// The identity inside a `Verified` capture, for the tests that key on
    /// the digest alone.
    fn verified_identity(capture: &engine_core::CheckpointIdentity) -> String {
        match capture {
            engine_core::CheckpointIdentity::Verified { identity, .. } => identity.clone(),
            other => panic!("expected a verified identity, got {other:?}"),
        }
    }

    /// The binding carries the identity of the contract it verified: the
    /// registry digest plus the MEF's own binding hash. The same export
    /// keys the same identity; a revised export rekeys — including one at
    /// an unchanged registry, which is how a graph-only fix arrives, and
    /// which a registry-only digest kept silent on.
    #[test]
    fn the_binding_carries_the_verified_contracts_identity() {
        let dir = tempdir("m3-identity");
        let loader = m3_checkpoint(&dir.0);
        let mef = write_mef(&dir.0, Some(&m3_registry()), None);
        let a = bind_vision_weights(&loader, &M3, &mef, &dir.0, true).expect("binds");
        let identity = verified_identity(&a.checkpoint_identity);
        assert_eq!(
            verified_identity(
                &bind_vision_weights(&loader, &M3, &mef, &dir.0, true)
                    .expect("binds")
                    .checkpoint_identity
            ),
            identity,
            "the same export keys the same identity"
        );

        // A revised encoder export at an unchanged registry — a
        // graph-only fix (projector, preprocessing, attention) arrives as
        // re-exported MEF bytes, re-bound to the same recorded registry.
        // The registry digest alone would keep the key and reattach image
        // pages the old embeddings computed; the folded binding hash must
        // rekey it.
        std::fs::write(dir.0.join("vision.mef"), b"a revised vision encoder MEF").unwrap();
        let sha = engine_core::mef_hash::mef_sha256(&mef).unwrap();
        std::fs::write(
            weight_contract_path(&mef),
            json!({"mef_sha256": sha, "weights": m3_registry()}).to_string(),
        )
        .unwrap();
        let revised_export = verified_identity(
            &bind_vision_weights(&loader, &M3, &mef, &dir.0, true)
                .expect("binds")
                .checkpoint_identity,
        );
        assert_ne!(
            revised_export, identity,
            "a revised encoder export must rekey the identity, registry unchanged"
        );

        // The registry half stays load-bearing: a revised registry — the
        // patch embedding's device spelling moved, which the
        // name/dtype/shape check still accepts — rekeys at one MEF binding.
        let mut revised = m3_registry();
        revised["vision_model.embeddings.patch_embedding.weight"] =
            json!({"dtype": "float32", "shape": [2, 1, 2, 1, 1], "device": "cpu:0"});
        std::fs::write(
            weight_contract_path(&mef),
            json!({"mef_sha256": sha, "weights": revised}).to_string(),
        )
        .unwrap();
        assert_ne!(
            verified_identity(
                &bind_vision_weights(&loader, &M3, &mef, &dir.0, true)
                    .expect("binds")
                    .checkpoint_identity
            ),
            revised_export,
            "a revised registry must rekey the identity"
        );
    }

    /// A pipeline's later stages load no encoder, so the supervisor reads the
    /// identity for them. It must be the one the first stage's load captures.
    #[test]
    fn the_identity_read_without_a_load_is_the_one_the_binding_captures() {
        let dir = tempdir("m3-identity-read");
        let loader = m3_checkpoint(&dir.0);
        let mef = write_mef(&dir.0, Some(&m3_registry()), None);
        let bound = bind_vision_weights(&loader, &M3, &mef, &dir.0, true).expect("binds");
        assert_eq!(
            vision_encoder_identity(&mef, &dir.0, true).expect("reads the contract"),
            bound.checkpoint_identity,
        );
        let bare = tempdir("m3-identity-read-bare");
        let unsidecarred = write_mef(&bare.0, None, None);
        assert_eq!(
            vision_encoder_identity(&unsidecarred, &bare.0, true).expect("no sidecar reads"),
            engine_core::CheckpointIdentity::Unrecorded,
        );
    }

    /// A sidecar that records the checkpoint's shard digests gets them
    /// verified against the bytes the loader read: a fine-tune at
    /// identical shapes — the registry agrees, the shard bytes moved — is
    /// refused here, and a re-export recording the new digests rekeys the
    /// encoder identity.
    #[test]
    fn recorded_shard_digests_are_verified_and_key_the_identity() {
        let dir = tempdir("m3-shards");
        let loader = m3_checkpoint(&dir.0);
        let mef = write_mef(&dir.0, Some(&m3_registry()), None);
        let real = engine_core::mef_hash::mef_sha256(&mef).unwrap();
        let shard = sha256_of_file(&dir.0.join("model.safetensors"));
        let sidecar_with_shards = |digest: &str| {
            json!({"mef_sha256": real, "weights": m3_registry(),
                   "checkpoint_weights_sha256": {"model.safetensors": digest}})
        };
        std::fs::write(
            weight_contract_path(&mef),
            sidecar_with_shards(&shard).to_string(),
        )
        .unwrap();
        let recorded =
            bind_vision_weights(&loader, &M3, &mef, &dir.0, true).expect("recorded shards verify");
        let identity = verified_identity(&recorded.checkpoint_identity);
        assert_eq!(
            recorded.checkpoint_identity,
            engine_core::CheckpointIdentity::Verified {
                identity: identity.clone(),
                verified_shards: [("model.safetensors".to_owned(), shard.clone())]
                    .into_iter()
                    .collect(),
            },
            "the verified capture keeps the map the load hashed"
        );

        // A re-export of the same checkpoint records the same digests, so
        // the identity is stable — no spurious rekey.
        assert_eq!(
            verified_identity(
                &bind_vision_weights(&loader, &M3, &mef, &dir.0, true)
                    .expect("binds")
                    .checkpoint_identity
            ),
            identity,
            "an unchanged checkpoint keys the same identity"
        );

        // A record-less sidecar folds the unrecorded marker, so it keys
        // apart from the recorded one over the same registry and MEF.
        std::fs::write(
            weight_contract_path(&mef),
            json!({"mef_sha256": real, "weights": m3_registry()}).to_string(),
        )
        .unwrap();
        let unrecorded = bind_vision_weights(&loader, &M3, &mef, &dir.0, true)
            .expect("record-less sidecar binds")
            .checkpoint_identity;
        assert_ne!(
            verified_identity(&unrecorded),
            identity,
            "a record-less export keys apart from a recorded one's"
        );

        // A fine-tune — the shard bytes move and the re-export records
        // their new digest — rekeys through the record.
        std::fs::write(dir.0.join("model.safetensors"), b"fine-tuned M3").unwrap();
        let finetuned_shard = sha256_of_file(&dir.0.join("model.safetensors"));
        std::fs::write(
            weight_contract_path(&mef),
            sidecar_with_shards(&finetuned_shard).to_string(),
        )
        .unwrap();
        let finetuned = bind_vision_weights(&loader, &M3, &mef, &dir.0, true)
            .expect("a re-exported record matches the fine-tuned bytes")
            .checkpoint_identity;
        assert_ne!(
            verified_identity(&finetuned),
            identity,
            "a recorded fine-tune must rekey the encoder identity"
        );

        // A checkpoint whose bytes moved under an old record refuses the
        // TIER, not the boot: the binding carries the reason for the
        // driver to skip the tier with (the tier never blocks serving).
        std::fs::write(
            weight_contract_path(&mef),
            sidecar_with_shards(&shard).to_string(),
        )
        .unwrap();
        let capture = bind_vision_weights(&loader, &M3, &mef, &dir.0, true)
            .expect("the boot keeps serving")
            .checkpoint_identity;
        let engine_core::CheckpointIdentity::Refused(reason) = capture else {
            panic!("a fine-tuned checkpoint must refuse at its old record, got {capture:?}");
        };
        assert!(reason.contains("does not match the sha256"), "{reason}");
    }

    fn sha256_of_file(path: &Path) -> String {
        use sha2::{Digest, Sha256};
        let bytes = fs::read(path).unwrap();
        format!("{:x}", Sha256::digest(bytes))
    }

    fn m3_refusal(registry: &Value, sha: Option<&str>) -> String {
        let dir = tempdir("m3-refusal");
        let loader = m3_checkpoint(&dir.0);
        let mef = write_mef(&dir.0, Some(registry), sha);
        bind_vision_weights(&loader, &M3, &mef, &dir.0, true)
            .err()
            .expect("refused")
    }

    #[test]
    fn a_weight_the_mef_declares_and_the_checkpoint_lacks_is_refused() {
        let mut registry = m3_registry();
        registry["vision_model.post_layernorm.weight"] = json!({"dtype": "bfloat16", "shape": [2]});
        let err = m3_refusal(&registry, None);
        assert!(
            err.contains("declared by the MEF but not supplied: vision_model.post_layernorm"),
            "{err}"
        );
    }

    #[test]
    fn a_vision_weight_the_mef_does_not_declare_is_refused() {
        let mut registry = m3_registry();
        registry
            .as_object_mut()
            .unwrap()
            .remove("multi_modal_projector.linear_1.bias");
        let err = m3_refusal(&registry, None);
        assert!(
            err.contains("supplied but not declared by the MEF: multi_modal_projector"),
            "{err}"
        );
    }

    #[test]
    fn a_dtype_or_shape_disagreement_is_refused() {
        let mut registry = m3_registry();
        registry["vision_model.embeddings.patch_embedding.weight"]["dtype"] = json!("bfloat16");
        let err = m3_refusal(&registry, None);
        assert!(
            err.contains("patch_embedding.weight: MEF declares dtype=bfloat16"),
            "{err}"
        );

        let mut registry = m3_registry();
        registry["vision_model.embeddings.patch_embedding.weight"]["shape"] = json!([2, 2]);
        let err = m3_refusal(&registry, None);
        assert!(err.contains("shape=[2, 2]"), "{err}");
    }

    #[test]
    fn a_sidecar_bound_to_another_mef_is_refused() {
        let err = m3_refusal(&m3_registry(), Some("0123abcd"));
        assert!(err.contains("describes a different MEF"), "{err}");
    }

    #[test]
    fn a_checkpoint_without_the_tower_is_refused_for_m3() {
        let dir = tempdir("m3-text");
        write_safetensors(
            &dir.0.join("model.safetensors"),
            &[("language_model.lm_head.weight", "BF16", &[2], vec![0; 4])],
        );
        let loader = WeightLoader::load(&dir.0, ToString::to_string).unwrap();
        let mef = write_mef(&dir.0, None, None);
        let err = bind_vision_weights(&loader, &M3, &mef, &dir.0, true)
            .err()
            .unwrap();
        assert!(err.contains("no MiniMax-M3 vision tower"), "{err}");
    }

    /// Gemma 4 and Qwen3.5 keep the rename-only binding: every tensor the
    /// loader holds, under the loader's names, at the mmap's own pointers, in
    /// the loader's order, with nothing copied.
    #[test]
    fn gemma_and_qwen_bind_the_whole_renamed_checkpoint_unchanged() {
        let dir = tempdir("rename");
        write_safetensors(
            &dir.0.join("model.safetensors"),
            &[
                (
                    "model.vision_tower.encoder.linear.weight",
                    "BF16",
                    &[2],
                    vec![1; 4],
                ),
                ("model.language_model.embed.weight", "F32", &[1], vec![2; 4]),
            ],
        );
        let loader = WeightLoader::load(&dir.0, |n: &str| {
            n.strip_prefix("model.vision_tower.")
                .or_else(|| n.strip_prefix("model.language_model."))
                .unwrap_or(n)
                .replace(".linear.", ".")
        })
        .unwrap();
        let mef = write_mef(&dir.0, None, None);
        let want: Vec<(String, *const u8)> = loader
            .iter()
            .map(|(n, bytes)| (n.to_owned(), bytes.as_ptr()))
            .collect();
        let b = bind_vision_weights(&loader, &WeightAdaptation::Standard, &mef, &dir.0, true)
            .expect("binds");
        let got: Vec<(String, *const u8)> = b.names.into_iter().zip(b.ptrs).collect();
        assert_eq!(got, want);
        assert!(b.owned.is_empty() && b.checked.is_none());
    }

    /// With a sidecar, a rename-only adaptation's language tensors are not
    /// extra (MAX picks its names from the whole checkpoint), but every
    /// declared vision weight must match exactly.
    #[test]
    fn a_rename_only_adaptation_with_a_sidecar_checks_the_declared_weights_only() {
        let dir = tempdir("rename-sidecar");
        write_safetensors(
            &dir.0.join("model.safetensors"),
            &[
                ("encoder.weight", "BF16", &[2], vec![1; 4]),
                ("embed.weight", "F32", &[1], vec![2; 4]),
            ],
        );
        let loader = WeightLoader::load(&dir.0, ToString::to_string).unwrap();
        let ok = json!({"encoder.weight": {"dtype": "DType.bfloat16", "shape": [2]}});
        let mef = write_mef(&dir.0, Some(&ok), None);
        let b = bind_vision_weights(&loader, &WeightAdaptation::Standard, &mef, &dir.0, true)
            .expect("binds");
        assert_eq!((b.checked, b.names.len()), (Some(1), 2));

        let wrong = json!({"encoder.weight": {"dtype": "float16", "shape": [2]}});
        let mef = write_mef(&dir.0, Some(&wrong), None);
        let err = bind_vision_weights(&loader, &WeightAdaptation::Standard, &mef, &dir.0, true)
            .err()
            .unwrap();
        assert!(
            err.contains("encoder.weight: MEF declares dtype=float16"),
            "{err}"
        );
    }

    /// The real slice against the real vision export: the sidecar's sha256
    /// binding to the MEF, and all 523 declared weights by name, dtype and
    /// shape.
    #[test]
    #[ignore = "needs MACH_TEST_M3_CHECKPOINT and MACH_TEST_M3_VISION_MEF"]
    fn a_real_m3_checkpoint_binds_against_its_vision_export() {
        let dir = std::env::var("MACH_TEST_M3_CHECKPOINT").expect("checkpoint directory");
        let mef = std::env::var("MACH_TEST_M3_VISION_MEF").expect("vision MEF beside its sidecar");
        let loader = WeightLoader::load(&dir, ToString::to_string).unwrap();
        let b = bind_vision_weights(&loader, &M3, &mef, std::path::Path::new(&dir), true)
            .expect("binds");
        assert_eq!(
            (b.checked, b.names.len(), b.owned.len()),
            (Some(523), 523, 1)
        );
    }
}
