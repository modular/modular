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
//! A pipeline artifact's trees, checked against the inputs and outputs its
//! compiled graph declares, so a tree that disagrees with the MEF fails the
//! load rather than a forward.

use engine_batch::Dim;

use crate::{DeclaredDevice, DeclaredTensor, Dtype};

/// Checks the leaves of one `side` of a graph's tree (`"input"` or
/// `"output"`) against the tensors the compiled graph declares there: their
/// count, and each leaf's dtype, device, rank and static dims. A symbolic dim
/// in the tree must be dynamic in the MEF.
///
/// # Errors
/// A message naming the first leaf whose declaration disagrees with the
/// graph, or the count that differs.
pub fn check_leaves(
    side: &str,
    declared: &[(String, &engine_batch::Tensor)],
    compiled: &[DeclaredTensor],
) -> Result<(), String> {
    if declared.len() != compiled.len() {
        return Err(format!(
            "the artifact's {side} tree has {} leaves but the compiled graph has {} {side}s",
            declared.len(),
            compiled.len()
        ));
    }
    for ((path, tensor), actual) in declared.iter().zip(compiled) {
        let fail = |why: String| Err(format!("{path}: {why}"));
        if Dtype::from_max_name(&tensor.dtype) != Some(actual.dtype) {
            return fail(format!(
                "the tree declares {}, the compiled graph {:?}",
                tensor.dtype, actual.dtype
            ));
        }
        if let Some(device) = actual.device {
            let compiled = match device {
                DeclaredDevice::Cpu => "cpu:0".to_owned(),
                DeclaredDevice::Gpu(id) => format!("gpu:{id}"),
            };
            if tensor.device != compiled {
                return fail(format!(
                    "the tree declares {}, the compiled graph {compiled}",
                    tensor.device
                ));
            }
        }
        let Some(dims) = &actual.shape else {
            continue;
        };
        let matches = tensor.shape.len() == dims.len()
            && tensor.shape.iter().zip(dims).all(|(d, m)| match (d, m) {
                (Dim::Static(n), Some(m)) => u64::try_from(*n) == Ok(*m),
                (Dim::Symbolic(_), None) => true,
                _ => false,
            });
        if !matches {
            let shape: Vec<String> = tensor.shape.iter().map(ToString::to_string).collect();
            return fail(format!(
                "the tree declares [{}], the compiled graph {dims:?} (None is dynamic)",
                shape.join(", ")
            ));
        }
    }
    Ok(())
}
