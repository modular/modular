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
//! MiniMax-M3 vision-tower weight adaptation: the checkpoint tensors the
//! vision MEF binds, under the names it declares.
//!
//! The names are the ones MAX's `minimax_m3` weight rules give the vision
//! graph (`max_private/minimax_m3/weight_adapters.py`). Every tensor passes
//! through as stored, borrowed from the mmap: the graph declares the f32
//! `[C, 3, 2, 14, 14]` patch embedding and casts it itself. The language
//! adaptation (`WeightAdaptation::MiniMaxM3`) drops all of these tensors; the
//! two sets are disjoint.

use std::{borrow::Cow, collections::HashMap};

use smallvec::SmallVec;

use crate::adapt::{AdaptedWeight, RawWeight};

/// The patch embedding's name: a checkpoint without it has no vision tower.
pub const MINIMAX_M3_VISION_PATCH_EMBED: &str = "vision_model.embeddings.patch_embedding.weight";

/// The vision graph's name for a checkpoint tensor, or `None` for one the
/// vision MEF does not bind.
#[must_use]
pub fn minimax_m3_vision_weight_name(checkpoint: &str) -> Option<String> {
    if checkpoint.starts_with("multi_modal_projector.")
        || checkpoint.starts_with("patch_merge_mlp.")
    {
        return Some(checkpoint.to_owned());
    }
    checkpoint.strip_prefix("vision_tower.").map(str::to_owned)
}

/// Adapts a checkpoint to the vision MEF's weights, sorted by name.
///
/// # Errors
///
/// No patch embedding (a checkpoint without the tower), or two checkpoint
/// tensors mapping to one name.
pub(crate) fn adapt_minimax_m3_vision<'a>(
    raw: &[RawWeight<'a>],
) -> Result<Vec<AdaptedWeight<'a>>, String> {
    let mut sources: HashMap<String, &str> = HashMap::new();
    let mut out = Vec::new();
    for w in raw {
        let Some(name) = minimax_m3_vision_weight_name(w.name) else {
            continue;
        };
        if let Some(first) = sources.insert(name.clone(), w.name) {
            return Err(format!(
                "checkpoint tensors {first:?} and {:?} both map to vision weight {name:?}",
                w.name
            ));
        }
        out.push(AdaptedWeight {
            name,
            dtype: w.dtype.to_owned(),
            shape: SmallVec::from_slice(w.shape),
            bytes: Cow::Borrowed(w.bytes),
        });
    }
    if !sources.contains_key(MINIMAX_M3_VISION_PATCH_EMBED) {
        return Err(format!(
            "checkpoint has no MiniMax-M3 vision tower: nothing maps to \
             {MINIMAX_M3_VISION_PATCH_EMBED}"
        ));
    }
    out.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_names_strip_the_tower_and_keep_the_projectors() {
        for (checkpoint, max) in [
            (
                "vision_tower.vision_model.embeddings.patch_embedding.weight",
                "vision_model.embeddings.patch_embedding.weight",
            ),
            (
                "vision_tower.vision_model.encoder.layers.31.mlp.fc2.bias",
                "vision_model.encoder.layers.31.mlp.fc2.bias",
            ),
            (
                "vision_tower.vision_model.pre_layrnorm.weight",
                "vision_model.pre_layrnorm.weight",
            ),
            (
                "multi_modal_projector.linear_1.weight",
                "multi_modal_projector.linear_1.weight",
            ),
            (
                "patch_merge_mlp.linear_2.bias",
                "patch_merge_mlp.linear_2.bias",
            ),
        ] {
            assert_eq!(
                minimax_m3_vision_weight_name(checkpoint).as_deref(),
                Some(max)
            );
        }
    }

    #[test]
    fn language_tensors_are_not_vision_weights() {
        for name in [
            "language_model.model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.mlp.gate.weight",
            "lm_head.weight",
            "mtp.layers.0.weight",
        ] {
            assert_eq!(minimax_m3_vision_weight_name(name), None, "{name}");
        }
    }

    fn raw<'a>(
        name: &'a str,
        dtype: &'a str,
        shape: &'a [usize],
        bytes: &'a [u8],
    ) -> RawWeight<'a> {
        RawWeight {
            name,
            dtype,
            shape,
            bytes,
        }
    }

    #[test]
    fn every_tensor_passes_through_as_stored() {
        let patch = [7u8; 16];
        let bias = [9u8; 4];
        let out = adapt_minimax_m3_vision(&[
            raw(
                "vision_tower.vision_model.embeddings.patch_embedding.weight",
                "F32",
                &[2, 1, 2, 1, 1],
                &patch,
            ),
            raw("multi_modal_projector.linear_1.bias", "BF16", &[2], &bias),
            raw("language_model.lm_head.weight", "BF16", &[2], &bias),
        ])
        .expect("adapts");
        assert_eq!(
            out.iter().map(|w| w.name.as_str()).collect::<Vec<_>>(),
            [
                "multi_modal_projector.linear_1.bias",
                MINIMAX_M3_VISION_PATCH_EMBED
            ]
        );
        let embedding = &out[1];
        assert_eq!(
            (embedding.dtype.as_str(), embedding.shape.as_slice()),
            ("F32", &[2, 1, 2, 1, 1][..])
        );
        assert!(matches!(embedding.bytes, Cow::Borrowed(b) if std::ptr::eq(b, patch.as_slice())));
        assert!(matches!(out[0].bytes, Cow::Borrowed(b) if std::ptr::eq(b, bias.as_slice())));
    }

    #[test]
    fn a_text_only_checkpoint_or_a_colliding_alias_is_refused() {
        let b = [0u8; 2];
        let err = adapt_minimax_m3_vision(&[raw("lm_head.weight", "BF16", &[1], &b)])
            .expect_err("no tower");
        assert!(err.contains("no MiniMax-M3 vision tower"), "{err}");

        let err = adapt_minimax_m3_vision(&[
            raw("patch_merge_mlp.linear_1.bias", "BF16", &[1], &b),
            raw(
                "vision_tower.patch_merge_mlp.linear_1.bias",
                "BF16",
                &[1],
                &b,
            ),
        ])
        .expect_err("collision");
        assert!(err.contains("both map to"), "{err}");
    }
}
