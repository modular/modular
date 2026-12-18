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
//! The trace window a step opens around the kernels it launches for one
//! batch, which a profiler timeline and the kernel export join to the batch.

use engine_core::{ReadyBatch, nvtx, phase::Phase};
use max_sys_internal::profiling::{self, CorrelationScope};

/// A batch's NVTX range and, while a capture records the sampled batch, its
/// correlation scope. Both close when it drops.
pub struct BatchTrace {
    // Declared first so the scope closes inside the range that opened first.
    _correlation: Option<CorrelationScope>,
    _range: nvtx::Range,
}

impl BatchTrace {
    /// Opens `batch`'s window. Its name is formatted only when NVTX is
    /// loaded or a capture records the batch, so the disabled path pays
    /// nothing.
    #[must_use]
    pub fn begin(batch: &ReadyBatch) -> Self {
        let range = nvtx::Range::with_dynamic_name(
            || label(batch),
            // Deliberately NOT a phase id; see `label`.
            Phase::ExecExecute.color(),
        );
        Self {
            _correlation: correlation_scope(batch),
            _range: range,
        }
    }
}

/// Name of a batch's trace range. `kernel_export` parses `batch id=N` out of it
/// to join kernels to their batch, so the format is a wire contract, not a
/// display name.
fn label(batch: &ReadyBatch) -> String {
    let kind = if batch.is_prefill() {
        "prefill"
    } else if batch.is_decode() {
        "decode"
    } else {
        "mixed"
    };
    format!(
        "batch id={} type={kind} n={}",
        batch.batch_id,
        batch.batch_size()
    )
}

/// Groups the kernels launched while it is held under the batch's
/// `batch id=N` user annotation, when the batch is sampled and a capture is
/// recording.
fn correlation_scope(batch: &ReadyBatch) -> Option<CorrelationScope> {
    if !(batch.sampled && profiling::is_recording()) {
        return None;
    }
    std::ffi::CString::new(label(batch))
        .ok()
        .map(|name| CorrelationScope::begin(batch.batch_id, &name))
}

#[cfg(test)]
mod tests {
    use engine_core::{RequestId, SequenceInfo};

    use super::*;

    fn batch(id: u64, rows: u64, prefilling: bool) -> ReadyBatch {
        ReadyBatch {
            batch_id: id,
            sequences: (0..rows)
                .map(|row| SequenceInfo {
                    id: RequestId(row + 1),
                    active_tokens: smallvec::smallvec![1],
                    is_prefilling: prefilling,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
    }

    /// `kernel_export` joins kernels to batches by parsing this name.
    #[test]
    fn the_label_keeps_the_kernel_export_wire_format() {
        assert_eq!(label(&batch(42, 3, false)), "batch id=42 type=decode n=3");
        assert_eq!(label(&batch(7, 2, true)), "batch id=7 type=prefill n=2");
    }

    #[test]
    fn the_correlation_scope_is_absent_unless_recording() {
        let mut batch = batch(1, 1, false);
        batch.sampled = true;
        // No capture is armed in unit tests, so even a sampled batch gets none.
        assert!(correlation_scope(&batch).is_none());
    }
}
