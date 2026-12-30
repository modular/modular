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
"""CPU checks for the shared stored-expert FP4 container.

The stored-expert modules are model-agnostic, so their tests live here
rather than in any model's suite. The grouped kernels that consume the
stacks run only on SM100, so these check what a CPU can: the declared
leaves under both checkpoint trees' scale names, and the host-side
stacks and their per-device split.
"""

from __future__ import annotations

import pytest
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn.common_layers.mesh_axis import TP
from max.nn.common_layers.stored_experts import (
    StoredExpert,
    StoredExperts,
)
from max.tensor import default_device
from max.tensor.sharding import DeviceMesh


def _stored_expert_names(count: int, scale_name: str) -> set[str]:
    """The parameter names one stored-expert container declares."""
    return {
        f"{index}.{proj}.{leaf}"
        for index in range(count)
        for proj in ("w1", "w3", "w2")
        for leaf in ("weight", scale_name)
    }


def test_stored_experts_bind_both_checkpoint_trees() -> None:
    """One stored-expert container serves both checkpoints' scale names.

    One model's rules rename the checkpoint's ``.scale`` sibling to
    ``.weight_scale``; another's keep ``.scale``. The container takes the
    name as ``scale_name``, so each checkpoint's tree binds with no rename
    at load time.
    """
    for scale_name in ("weight_scale", "scale"):
        with F.lazy(), default_device(CPU()):
            experts = StoredExperts(2, 64, 32, scale_name=scale_name)
            held = dict(experts.parameters)
            assert set(held) == _stored_expert_names(2, scale_name)
            for index in range(2):
                weight = held[f"{index}.w1.weight"]
                assert weight.dtype == DType.uint8
                assert tuple(int(d) for d in weight.shape) == (32, 32)
                scale = held[f"{index}.w3.{scale_name}"]
                assert scale.dtype == DType.float8_e8m0fnu
                assert tuple(int(d) for d in scale.shape) == (32, 2)


@pytest.mark.parametrize("n_devices", [1, 2])
@pytest.mark.parametrize("scale_name", ["weight_scale", "scale"])
def test_the_stacks_build_on_the_host_and_split_per_device(
    n_devices: int,
    scale_name: str,
) -> None:
    """Leaves and stacks stay on the host until one placement per device.

    Call chain: this test -> StoredExpertProjection.__init__ (the CPU
    leaves) -> StoredExperts.stack (F.concat and F.stack on the host) ->
    StackedExpertWeights.shard_experts (a sharded placement on axis 0).
    The deciding asserts: every leaf and the unplaced stack is on CPU, and
    after placement both stacks are whole-expert sharded over the mesh, one
    device included.
    """
    count, hidden, inter = 4, 64, 32
    mesh = DeviceMesh((CPU(),) * n_devices, (n_devices,), (TP,))
    with F.lazy():
        experts = StoredExperts(count, hidden, inter, scale_name=scale_name)
        for index in range(count):
            expert = getattr(experts, str(index))
            assert isinstance(expert, StoredExpert)
            assert expert.w1.weight.device == CPU()
        stacked = experts.stack(("w1", "w3"))
        assert stacked.weight.device == CPU()
        assert stacked.weight_scale.device == CPU()
        stacked.shard_experts(mesh)

    assert stacked.weight.mesh.devices == mesh.devices
    assert stacked.weight_scale.mesh.devices == mesh.devices
    for weight, scale in zip(
        stacked.weight.local_shards,
        stacked.weight_scale.local_shards,
        strict=True,
    ):
        assert [int(d) for d in weight.shape] == [
            count // n_devices,
            2 * inter,
            hidden // 2,
        ]
        assert [int(d) for d in scale.shape] == [
            count // n_devices,
            2 * inter,
            hidden // 32,
        ]
