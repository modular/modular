# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Two collective groups of one size in one graph, as two pipeline stages run.

Devices split into two halves, each an independent allreduce group. The graph
reduces each half, moves every first-half rank's result to its second-half
counterpart (the stage boundary), and reduces the second half again. Rank `i`
contributes `i + 1`, so with 8-rank halves the sums are 36, 100 and
8 * (36 + 100) = 1088, all exact in fp16. A group that shared another's
communicator would reduce the wrong devices or hang.
"""

import numpy as np
import pytest
from max.driver import Accelerator, Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

_HIDDEN = 6144
_SIG_BYTES = 1024
_EXECUTES = 5


# A collective group holds at most 8 ranks, so two groups use at most 16
# devices; a host that exposes more runs on the first 16.
_MAX_DEVICES = 16


def _devices() -> list[Accelerator]:
    count = min(accelerator_count(), _MAX_DEVICES)
    if count < 4 or count % 2:
        pytest.fail(f"needs an even device count >= 4, found {count}")
    return [Accelerator(i) for i in range(count)]


@pytest.mark.parametrize("rows", [1, 32])
def test_two_groups_and_boundary(rows: int) -> None:
    devs = _devices()
    n = len(devs)
    half = n // 2
    refs = [DeviceRef.from_device(d) for d in devs]
    # Opening a device for the first time after this graph loads fails to
    # create its JIT device (QS_ERROR); the serve path allocates weights on
    # every device before loading, so open each one first here too.
    for d in devs:
        Buffer.zeros((16,), dtype=DType.uint8, device=d)
    with Graph(
        f"collective_groups_r{rows}",
        input_types=[
            *(
                TensorType(DType.float16, shape=(rows, _HIDDEN), device=r)
                for r in refs
            ),
            *(
                BufferType(DType.uint8, shape=(_SIG_BYTES,), device=r)
                for r in refs
            ),
        ],
    ) as graph:
        xs = [graph.inputs[i].tensor for i in range(n)]
        sigs = [graph.inputs[n + i].buffer for i in range(n)]
        head = ops.allreduce.sum(xs[:half], sigs[:half])
        tail = ops.allreduce.sum(xs[half:], sigs[half:])
        moved = [h.to(refs[half + r]) for r, h in enumerate(head)]
        joined = ops.allreduce.sum(
            [m + t for m, t in zip(moved, tail, strict=True)], sigs[half:]
        )
        graph.output(*head, *tail, *joined)
    model = InferenceSession(devices=devs).load(graph)

    inputs = [
        Buffer.from_numpy(np.full((rows, _HIDDEN), i + 1, np.float16)).to(d)
        for i, d in enumerate(devs)
    ]
    sigs_in = [
        Buffer.zeros((_SIG_BYTES,), dtype=DType.uint8).to(d) for d in devs
    ]
    head_sum = half * (half + 1) // 2
    tail_sum = sum(range(half + 1, n + 1))
    want = (
        [head_sum] * half
        + [tail_sum] * half
        + [half * (head_sum + tail_sum)] * half
    )
    for _ in range(_EXECUTES):
        results = model.execute(*inputs, *sigs_in)
        assert len(results) == len(want)
        for r, w in zip(results, want, strict=True):
            np.testing.assert_array_equal(
                r.to_numpy(), np.full((rows, _HIDDEN), w, np.float16)
            )
