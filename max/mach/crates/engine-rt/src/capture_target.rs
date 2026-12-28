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
//! The seams between a decode graph capture and the forward it records: the
//! input set a capture stages and replays over, and the graphs a launch
//! replays.

use engine_core::{ReadyBatch, RuntimeBridge, TensorMapHandle};

/// The forward a decode capture records and replays: the input set it stages
/// batches into, and the model that reads them.
pub trait CaptureTarget {
    /// Stages `batch` into the input set.
    fn stage(&mut self, rt: &mut dyn RuntimeBridge, batch: &ReadyBatch);

    /// Captures the forward over the input set as staged, under `key`. A null
    /// map when the capture fails.
    fn capture(&mut self, rt: &mut dyn RuntimeBridge, batch_id: u64, key: u64) -> TensorMapHandle;

    /// Replays the graph captured under `key` over the input set as staged.
    fn replay(&mut self, rt: &mut dyn RuntimeBridge, batch_id: u64, key: u64);
}

/// The decode graphs a launch replays: the artifact executor's capture
/// runner. The overlap chains stage a step, then replay through this.
pub trait DecodeReplay {
    /// Replays the graph captured for `batch` over `target`'s inputs as
    /// staged, returning its key; `None` on a miss, which runs eager.
    fn replay(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        target: &mut dyn CaptureTarget,
        batch: &ReadyBatch,
    ) -> Option<u64>;

    /// The output map of the capture under `key`, as its last replay left it.
    fn output_map_mut(&mut self, key: u64) -> Option<&mut TensorMapHandle>;
}
