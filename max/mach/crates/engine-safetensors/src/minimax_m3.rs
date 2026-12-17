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
//! MiniMax-M3 checkpoint adaptation. The shared loader dispatches to this
//! model leaf through `WeightAdaptation`, retaining borrowed mmap bytes for
//! every tensor it does not re-encode.

use std::borrow::Cow;

use smallvec::SmallVec;

use crate::adapt::{AdaptedWeight, RawWeight};

const DTYPE_U8: &str = "U8";
const DTYPE_F8_E8M0: &str = "F8_E8M0";

/// safetensors dtype string for `float8_e4m3fn` (MXFP8 weights).
const DTYPE_F8_E4M3: &str = "F8_E4M3";

/// Checkpoint-to-decoder renames, applied in order to the full checkpoint
/// name: the names MAX's `minimax_m3` weight rules give the decoder.
const M3_RENAMES: &[(&str, &str)] = &[
    ("language_model.", ""),
    ("model.", ""),
    ("block_sparse_moe.gate.weight", "mlp.gate.gate_score.weight"),
    (
        "block_sparse_moe.e_score_correction_bias",
        "mlp.gate.e_score_correction_bias",
    ),
    ("block_sparse_moe.", "mlp."),
    (".w1.", ".gate_proj."),
    (".w3.", ".up_proj."),
    (".w2.", ".down_proj."),
    ("weight_scale_inv", "weight_scale"),
    // compressed-tensors NVFP4 experts (MiniMax-M3.1).
    (".weight_packed", ".weight"),
];

// Modules outside the language graph.
const M3_SKIP_PREFIXES: &[&str] = &[
    "vision_tower.",
    "multi_modal_projector.",
    "patch_merge_mlp.",
    "mtp.",
    "dspark.",
];

const M3_SKIP_SUFFIXES: &[&str] = &[
    "input_quantizer",
    "weight_quantizer",
    "k_bmm_quantizer",
    "v_bmm_quantizer",
];

const M3_SKIP_PATTERNS: &[&str] = &[".self_attn.index_v_proj.", ".self_attn.index_o_proj."];

fn m3_should_skip(stripped: &str, num_hidden_layers: usize) -> bool {
    M3_SKIP_PREFIXES.iter().any(|p| stripped.starts_with(p))
        || M3_SKIP_SUFFIXES.iter().any(|s| stripped.ends_with(s))
        || M3_SKIP_PATTERNS.iter().any(|p| stripped.contains(p))
        || m3_layer(stripped).is_some_and(|layer| layer >= num_hidden_layers)
}

/// The layer MAX's `re.search(r"(?:^|\.)?layers\.(\d+)\.", name)` reads.
/// Its boundary group is optional, so the search is unanchored: the first
/// `layers.` followed by digits and a dot, anywhere in the name, even inside
/// a longer word.
fn m3_layer(name: &str) -> Option<usize> {
    name.match_indices("layers.").find_map(|(at, m)| {
        let rest = &name[at + m.len()..];
        let digits = rest.len() - rest.trim_start_matches(|c: char| c.is_ascii_digit()).len();
        // Digits too long for `usize` are past any cutoff, as Python's
        // unbounded `int` is.
        (digits > 0 && rest[digits..].starts_with('.'))
            .then(|| rest[..digits].parse().unwrap_or(usize::MAX))
    })
}

fn m3_rename(raw_name: &str) -> String {
    let mut name = raw_name.to_owned();
    for (from, to) in M3_RENAMES {
        name = name.replace(from, to);
    }
    name
}

/// Adapt a MiniMax-M3 checkpoint (MXFP8, or NVFP4 routed experts with MXFP8
/// elsewhere) to the language graph's weight set. See
/// `engine_core::WeightAdaptation::MiniMaxM3`.
///
/// NVFP4 leaves come in two spellings, and both keep their stored values.
/// modelopt's (`nvidia/MiniMax-M3-NVFP4`) passes through by dtype: the packed
/// `U8` weight, the `F8_E4M3` group-16 `weight_scale`, and the `F32`
/// `weight_scale_2` and `input_scale`. compressed-tensors' (MiniMax-M3.1)
/// has its `weight_packed` renamed `weight`; its `F32` `weight_global_scale`
/// and `input_global_scale`, the reciprocals of modelopt's, keep their names,
/// as MAX's rules do. Every output borrows the checkpoint.
pub(crate) fn adapt_minimax_m3<'a>(
    raws: &[RawWeight<'a>],
    num_hidden_layers: usize,
    out: &mut dyn FnMut(AdaptedWeight<'a>),
) {
    for raw in raws {
        let stripped = raw.name.strip_prefix("language_model.").unwrap_or(raw.name);
        let stripped = stripped.strip_prefix("model.").unwrap_or(stripped);
        if m3_should_skip(stripped, num_hidden_layers) {
            continue;
        }
        let name = m3_rename(raw.name);
        // The byte IS the E8M0 exponent, so the relabel needs no decode.
        let dtype = if name.ends_with(".weight_scale") && raw.dtype == DTYPE_U8 {
            DTYPE_F8_E8M0
        } else {
            raw.dtype
        };
        debug_assert!(
            dtype != DTYPE_F8_E4M3 || name.ends_with(".weight") || name.ends_with(".weight_scale"),
            "{name}: an F8_E4M3 tensor outside a projection weight or its NVFP4 scale",
        );
        out(AdaptedWeight {
            name,
            dtype: dtype.to_owned(),
            shape: SmallVec::from_slice(raw.shape),
            bytes: Cow::Borrowed(raw.bytes),
        });
    }
}

/// Checkpoint prefix of every tensor of MiniMax-M3.1's `DSpark` drafter.
const M3_DSPARK_PREFIX: &str = "language_model.model.dspark.";

/// Drafter modules MAX never reads: it verifies without the confidence gate.
const M3_DSPARK_SKIP_PREFIXES: &[&str] = &["confidence_head."];

/// Adapt MiniMax-M3.1's `DSpark` drafter checkpoint (`dspark/`) to the weight
/// names of MAX's `MiniMaxM3DSparkDraft`, as
/// `minimax_m3.dspark_weight_adapters.dspark_draft_weight_rules` names them:
/// drop the `dspark.` module prefix so the tensors read as target tensors,
/// apply the target's renames (the MXFP8 `weight_scale_inv` becomes an E8M0
/// `weight_scale`), fold `layers.N.decoder_layer.` into `layers.N.`, and skip
/// the confidence head. Every tensor is borrowed; the spec MEF binds them
/// under `draft.`.
///
/// # Panics
/// On a tensor outside the drafter module, which means the wrong checkpoint
/// (the target's own shards, say) was passed as the drafter.
pub(crate) fn adapt_minimax_m3_dspark_draft<'a>(
    raws: &[RawWeight<'a>],
    num_draft_layers: usize,
    out: &mut dyn FnMut(AdaptedWeight<'a>),
) {
    let mut outside: Vec<&str> = raws
        .iter()
        .filter(|r| !r.name.starts_with(M3_DSPARK_PREFIX))
        .map(|r| r.name)
        .collect();
    outside.sort_unstable();
    assert!(
        outside.is_empty(),
        "the DSpark drafter checkpoint has tensors outside dspark.: {:?}",
        &outside[..outside.len().min(3)],
    );
    for raw in raws {
        let rest = &raw.name[M3_DSPARK_PREFIX.len()..];
        if m3_should_skip(rest, num_draft_layers) {
            continue;
        }
        let name =
            m3_rename(&format!("language_model.model.{rest}")).replace(".decoder_layer.", ".");
        if M3_DSPARK_SKIP_PREFIXES.iter().any(|p| name.starts_with(p)) {
            continue;
        }
        let dtype = if name.ends_with(".weight_scale") && raw.dtype == DTYPE_U8 {
            DTYPE_F8_E8M0
        } else {
            raw.dtype
        };
        out(AdaptedWeight {
            name,
            dtype: dtype.to_owned(),
            shape: SmallVec::from_slice(raw.shape),
            bytes: Cow::Borrowed(raw.bytes),
        });
    }
}

/// MiniMax-M3 against MAX's own rules, recorded from `weight_adapters.py` by
/// `//max/mach/tools/minimax-m3-contract:record_m3_weight_contract --rules-out`; the
/// `m3_weight_rules_test` Bazel test keeps that recording current.
#[cfg(test)]
mod m3_rules_tests {
    use std::collections::BTreeMap;

    use serde_json::Value;

    use super::*;

    const DTYPE_F32: &str = "F32";

    fn rules() -> Value {
        serde_json::from_str(include_str!("../tests/m3_adapt_rules.json")).expect("rules parse")
    }

    fn adapt(names: &[(&str, &str)], num_hidden_layers: usize) -> BTreeMap<String, String> {
        let raws: Vec<RawWeight<'_>> = names
            .iter()
            .map(|&(name, dtype)| RawWeight {
                name,
                dtype,
                shape: &[1],
                bytes: &[],
            })
            .collect();
        let mut out = BTreeMap::new();
        adapt_minimax_m3(&raws, num_hidden_layers, &mut |w| {
            let prev = out.insert(w.name.clone(), w.dtype);
            assert!(prev.is_none(), "{} emitted twice", w.name);
        });
        out
    }

    /// MAX's rules over a synthetic checkpoint with one tensor per kind the
    /// published checkpoints ship, the modules the decoder does not load and a
    /// layer past its depth included.
    #[test]
    fn the_m3_adaptation_matches_max_on_every_rule() {
        let r = rules();
        let checkpoint: Vec<(&str, &str)> = r["checkpoint"]
            .as_object()
            .expect("checkpoint")
            .iter()
            .map(|(n, d)| (n.as_str(), d.as_str().expect("a dtype")))
            .collect();
        let target: BTreeMap<String, String> = r["target"]
            .as_object()
            .expect("target")
            .iter()
            .map(|(n, e)| (n.clone(), e["dtype"].as_str().expect("a dtype").to_owned()))
            .collect();
        let layers =
            usize::try_from(r["num_hidden_layers"].as_u64().expect("a depth")).expect("fits");
        assert_eq!(adapt(&checkpoint, layers), target);
    }

    /// A recorded tensor: `F32` ones carry their values, the rest are zeros.
    struct Tensor {
        name: String,
        dtype: String,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    fn tensors(side: &Value) -> Vec<Tensor> {
        side.as_object()
            .expect("tensors")
            .iter()
            .map(|(name, e)| {
                let dtype = e["dtype"].as_str().expect("a dtype").to_owned();
                let shape: Vec<usize> = e["shape"]
                    .as_array()
                    .expect("a shape")
                    .iter()
                    .map(|d| usize::try_from(d.as_u64().expect("a dim")).expect("fits"))
                    .collect();
                let bytes = match e.get("values") {
                    #[allow(clippy::cast_possible_truncation)]
                    Some(values) => values
                        .as_array()
                        .expect("values")
                        .iter()
                        .flat_map(|v| (v.as_f64().expect("a float") as f32).to_le_bytes())
                        .collect(),
                    None => vec![0; shape.iter().product()],
                };
                Tensor {
                    name: name.clone(),
                    dtype,
                    shape,
                    bytes,
                }
            })
            .collect()
    }

    /// `name -> (dtype, shape, F32 bytes)`.
    type Adapted = BTreeMap<String, (String, Vec<usize>, Option<Vec<u8>>)>;

    fn raws(checkpoint: &[Tensor]) -> Vec<RawWeight<'_>> {
        checkpoint
            .iter()
            .map(|t| RawWeight {
                name: &t.name,
                dtype: &t.dtype,
                shape: &t.shape,
                bytes: &t.bytes,
            })
            .collect()
    }

    fn adapt_tensors(checkpoint: &[Tensor], num_hidden_layers: usize) -> Adapted {
        let mut out = BTreeMap::new();
        adapt_minimax_m3(&raws(checkpoint), num_hidden_layers, &mut |w| {
            let f32_bytes = (w.dtype == DTYPE_F32).then(|| w.bytes.to_vec());
            let prev = out.insert(w.name.clone(), (w.dtype, w.shape.to_vec(), f32_bytes));
            assert!(prev.is_none(), "{} emitted twice", w.name);
        });
        out
    }

    fn rules_depth(r: &Value) -> usize {
        usize::try_from(r["num_hidden_layers"].as_u64().expect("a depth")).expect("fits")
    }

    /// MAX's adaptation of a compressed-tensors NVFP4 checkpoint, values
    /// included: the packed weight renamed, the global scales as stored.
    #[test]
    fn the_compressed_tensors_adaptation_matches_max_bit_for_bit() {
        let r = rules();
        let target: Adapted = tensors(&r["ct_target"])
            .into_iter()
            .map(|t| {
                let f32_bytes = (t.dtype == DTYPE_F32).then_some(t.bytes);
                (t.name, (t.dtype, t.shape, f32_bytes))
            })
            .collect();
        let produced = adapt_tensors(&tensors(&r["ct_checkpoint"]), rules_depth(&r));
        assert_eq!(
            produced.keys().collect::<Vec<_>>(),
            target.keys().collect::<Vec<_>>()
        );
        for (name, want) in &target {
            assert_eq!(&produced[name], want, "{name}");
        }
    }

    #[test]
    fn every_tensor_borrows_the_checkpoint() {
        let r = rules();
        let checkpoint = tensors(&r["ct_checkpoint"]);
        let mut owned = Vec::new();
        adapt_minimax_m3(&raws(&checkpoint), rules_depth(&r), &mut |w| {
            if matches!(w.bytes, Cow::Owned(_)) {
                owned.push(w.name);
            }
        });
        assert!(owned.is_empty(), "{owned:?}");
    }
}

/// The `DSpark` drafter adaptation against MAX's, recorded by
/// `//max/mach/tools/minimax-m3-contract:record_m31_dspark_weight_rules`; the
/// `m31_dspark_weight_rules_test` Bazel test keeps that recording current.
#[cfg(test)]
mod m3_dspark_rules_tests {
    use std::collections::BTreeMap;

    use serde_json::Value;

    use super::*;

    fn rules() -> Value {
        serde_json::from_str(include_str!("../tests/m31_dspark_adapt_rules.json"))
            .expect("rules parse")
    }

    fn adapt(checkpoint: &[(String, String)], layers: usize) -> BTreeMap<String, String> {
        let raws: Vec<RawWeight<'_>> = checkpoint
            .iter()
            .map(|(name, dtype)| RawWeight {
                name,
                dtype,
                shape: &[1],
                bytes: &[],
            })
            .collect();
        let mut out = BTreeMap::new();
        adapt_minimax_m3_dspark_draft(&raws, layers, &mut |w| {
            assert!(matches!(w.bytes, Cow::Borrowed(_)), "{} copied", w.name);
            let prev = out.insert(w.name.clone(), w.dtype);
            assert!(prev.is_none(), "{} emitted twice", w.name);
        });
        out
    }

    fn checkpoint(r: &Value) -> Vec<(String, String)> {
        r["checkpoint"]
            .as_object()
            .expect("checkpoint")
            .iter()
            .map(|(n, d)| (n.clone(), d.as_str().expect("dtype").to_owned()))
            .collect()
    }

    #[test]
    fn the_drafter_adapts_as_max_does() {
        let r = rules();
        let layers = usize::try_from(r["num_draft_layers"].as_u64().expect("depth")).expect("fits");
        let want: BTreeMap<String, String> = r["adapted"]
            .as_object()
            .expect("adapted")
            .iter()
            .map(|(n, d)| (n.clone(), d.as_str().expect("dtype").to_owned()))
            .collect();
        assert_eq!(adapt(&checkpoint(&r), layers), want);
    }

    #[test]
    #[should_panic(expected = "outside dspark.")]
    fn a_tensor_outside_the_drafter_is_refused() {
        let mut ckpt = checkpoint(&rules());
        ckpt.push((
            "language_model.model.embed_tokens.weight".to_owned(),
            "BF16".to_owned(),
        ));
        adapt(&ckpt, 5);
    }
}
