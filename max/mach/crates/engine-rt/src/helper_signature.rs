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
//! The inputs and outputs each overlap helper graph declares, checked when the
//! helper loads.
//!
//! The engine finds a helper by its file name and wires it by slot, so any
//! loadable graph under a helper's name would otherwise pass the load and fail
//! its first launch, after the boot reports ready and with rows in flight.
//! These are the signatures `max/python/max/_artifact/overlap_helpers.py`
//! builds; the engine already wires each helper to them.

use engine_core::{
    DeclaredTensor, Dtype, RuntimeBridge, TensorSide, capi_handle::CompiledModelHandle,
};

/// One declared tensor of a helper: its dtype and rank. Dims are symbolic in
/// every helper, so the rank is all a load can check.
pub(crate) type Slot = (Dtype, usize);

const TOKENS: Slot = (Dtype::Int64, 1);
const DRAFTS: Slot = (Dtype::Int64, 2);
const CACHE_LENGTHS: Slot = (Dtype::Uint32, 1);

/// What one helper graph declares.
pub(crate) struct HelperSignature {
    /// The graph's name, for the refusal.
    pub name: &'static str,
    pub inputs: &'static [Slot],
    /// `None` for a helper whose outputs the engine never reads: the in-place
    /// realize writes its first input and returns only its device chain.
    pub outputs: Option<&'static [Slot]>,
}

/// `realize_future_tokens_inplace`: this step's staged tokens, the previous
/// step's, and where each previous row lands; writes its first input.
pub(crate) const REALIZE_INPLACE: HelperSignature = HelperSignature {
    name: "realize_future_tokens_inplace",
    inputs: &[TOKENS, TOKENS, TOKENS],
    outputs: None,
};

/// `update_cache_lengths`: this step's cache lengths bumped by the previous
/// step's accepted counts.
pub(crate) const UPDATE_CACHE_LENGTHS: HelperSignature = HelperSignature {
    name: "update_cache_lengths",
    inputs: &[CACHE_LENGTHS, TOKENS, TOKENS],
    outputs: Some(&[CACHE_LENGTHS]),
};

/// `realize_draft_tokens`: [`REALIZE_INPLACE`]'s inputs over `[batch, k]`
/// drafts, returning the realized drafts.
pub(crate) const REALIZE_DRAFTS: HelperSignature = HelperSignature {
    name: "realize_draft_tokens",
    inputs: &[DRAFTS, DRAFTS, TOKENS],
    outputs: Some(&[DRAFTS]),
};

/// `realize_spec_next_tokens`: [`REALIZE_INPLACE`]'s inputs over a verify
/// step's bonus tokens, returning the realized tokens.
pub(crate) const REALIZE_SPEC_TOKENS: HelperSignature = HelperSignature {
    name: "realize_spec_next_tokens",
    inputs: &[TOKENS, TOKENS, TOKENS],
    outputs: Some(&[TOKENS]),
};

/// Checks the graph loaded from `path` against `signature`.
///
/// A bridge that cannot introspect the graph (a test fake, an older shim)
/// passes it, as the load did before this check.
///
/// # Errors
/// The first count, dtype or rank that differs, naming `path`.
pub(crate) fn check(
    rt: &dyn RuntimeBridge,
    compiled: &CompiledModelHandle,
    path: &str,
    signature: &HelperSignature,
) -> Result<(), String> {
    let sides = [
        ("input", TensorSide::Inputs, Some(signature.inputs)),
        ("output", TensorSide::Outputs, signature.outputs),
    ];
    for (side, which, expected) in sides {
        let Some(expected) = expected else { continue };
        let Some(declared) = rt.submodel_tensors(compiled, None, which) else {
            continue;
        };
        check_side(side, &declared, expected).map_err(|why| {
            format!(
                "{path} is not the {} helper graph: {why} (expected {side}s {})",
                signature.name,
                describe(expected)
            )
        })?;
    }
    Ok(())
}

fn check_side(side: &str, declared: &[DeclaredTensor], expected: &[Slot]) -> Result<(), String> {
    if declared.len() != expected.len() {
        return Err(format!("it declares {} {side}s", declared.len()));
    }
    for (i, (actual, &(dtype, rank))) in declared.iter().zip(expected).enumerate() {
        let actual_rank = actual.shape.as_ref().map(Vec::len);
        if actual.dtype != dtype || actual_rank.is_some_and(|r| r != rank) {
            let rank = actual_rank.map_or_else(|| "dynamic".to_owned(), |r| r.to_string());
            return Err(format!(
                "its {side} {i} is {:?} of rank {rank}",
                actual.dtype
            ));
        }
    }
    Ok(())
}

fn describe(slots: &[Slot]) -> String {
    let slots: Vec<String> = (slots.iter())
        .map(|(dtype, rank)| format!("{dtype:?} rank {rank}"))
        .collect();
    format!("[{}]", slots.join(", "))
}

#[cfg(test)]
mod tests {
    use engine_core::{DeclaredTensor, Dtype};

    use super::{REALIZE_INPLACE, check_side};

    fn tensor(dtype: Dtype, rank: usize) -> DeclaredTensor {
        DeclaredTensor {
            dtype,
            shape: Some(vec![None; rank]),
            device: None,
        }
    }

    #[test]
    fn a_helper_matches_its_own_signature() {
        let inputs = vec![tensor(Dtype::Int64, 1); 3];
        assert_eq!(check_side("input", &inputs, REALIZE_INPLACE.inputs), Ok(()));
    }

    /// The sampler MEF under a realize helper's name: one `[*, *]` f32 logits
    /// input first.
    #[test]
    fn a_sampler_graph_is_not_a_realize_helper() {
        let sampler = vec![
            tensor(Dtype::Float32, 2),
            tensor(Dtype::Int64, 1),
            tensor(Dtype::Int64, 1),
        ];
        let why = check_side("input", &sampler, REALIZE_INPLACE.inputs).unwrap_err();
        assert!(why.contains("input 0 is Float32 of rank 2"), "{why}");
        let why = check_side("input", &sampler[..2], REALIZE_INPLACE.inputs).unwrap_err();
        assert!(why.contains("declares 2 inputs"), "{why}");
    }

    #[test]
    fn a_dynamic_rank_passes_on_its_dtype() {
        let mut inputs = vec![tensor(Dtype::Int64, 1); 3];
        inputs[1].shape = None;
        assert_eq!(check_side("input", &inputs, REALIZE_INPLACE.inputs), Ok(()));
        inputs[1].dtype = Dtype::Int32;
        let why = check_side("input", &inputs, REALIZE_INPLACE.inputs).unwrap_err();
        assert!(why.contains("input 1 is Int32 of rank dynamic"), "{why}");
    }
}
