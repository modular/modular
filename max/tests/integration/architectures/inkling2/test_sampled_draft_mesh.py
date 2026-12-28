# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Checks how Inkling 2's DSpark chain hands sampled drafts to the driver.

On a tensor-parallel mesh the step logits are replicated: the driver's
sampler draws once, from one device's copy, and every device must draft the
same pick. Graph shapes and wiring only: nothing compiles.
"""

from __future__ import annotations

from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, Dim, TensorValue, ops
from max.pipelines.architectures.inkling2.spec_adapters import _sample_next
from max.tensor import Tensor
from max.tensor.compilation import stage
from max.tensor.sharding import DeviceMapping, DeviceMesh, TensorLayout

VOCAB = 16
POSITION = 3


class _Recorder:
    """A draft sampler that records each draw and picks the argmax."""

    def __init__(self) -> None:
        self.draws: list[tuple[TensorValue, int]] = []

    def sample_all(self, logits: TensorValue) -> TensorValue:
        raise AssertionError("the chain draws one position at a time")

    def sample_next(
        self,
        logits: TensorValue,
        position: int,
        token_ids: TensorValue | None = None,
    ) -> TensorValue:
        self.draws.append((logits, position))
        return ops.argmax(logits, axis=-1)


def _layout(device: CPU | DeviceMesh) -> TensorLayout:
    return TensorLayout(DType.float32, [Dim("rows"), VOCAB], device)


def test_a_mesh_draws_once_and_replicates_the_pick() -> None:
    mesh = DeviceMesh(tuple(CPU() for _ in range(4)), (4,), ("tp",))
    sampler = _Recorder()
    sample = _sample_next(sampler)
    picks: list[Tensor] = []

    def step(logits: Tensor) -> Tensor:
        picks.append(sample(logits, POSITION))
        return picks[-1]

    stage(step)(_layout(mesh))

    assert len(sampler.draws) == 1
    logits, position = sampler.draws[0]
    assert position == POSITION
    assert logits.device == DeviceRef.CPU()
    assert logits.shape[-1] == Dim(VOCAB)
    (picked,) = picks
    assert picked.mapping == DeviceMapping.replicated(mesh)


def test_one_device_samples_the_logits_as_they_are() -> None:
    sampler = _Recorder()
    sample = _sample_next(sampler)
    picks: list[Tensor] = []

    def step(logits: Tensor) -> Tensor:
        picks.append(sample(logits, POSITION))
        return picks[-1]

    stage(step)(_layout(CPU()))

    assert len(sampler.draws) == 1
    assert sampler.draws[0][1] == POSITION
    assert not picks[0].is_distributed
