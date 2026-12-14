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
"""The drafter's BF16 building blocks: placements and leaf names.

The DFly2 drafter's dense leaves are BF16 with no scales, so none of the
trunk's MXFP8 forms serve them. These are surface checks: they build and
shard the modules and never compile or run a graph.
"""

from __future__ import annotations

import pytest
from dfly_test_support import FixtureWidths
from max.driver import CPU
from max.nn import Module
from max.pipelines.architectures.deepseekV41.layers.dfly_blocks import (
    BF16SharedExpert,
    GroupedBF16Linear,
    JoinedBF16Linear,
)
from max.pipelines.architectures.deepseekV41.layers.dspark_moe import (
    DSparkMoE,
)
from max.tensor import Tensor, default_device
from max.tensor.sharding import DeviceMesh, Sharded


def _mesh(axis: str) -> DeviceMesh:
    """Two CPU devices under one named axis, as the distributed suites do."""
    return DeviceMesh((CPU(), CPU()), (2,), (axis,))


def test_grouped_tp2_holds_whole_groups_per_rank() -> None:
    """TP2 splits the weight by whole groups and refuses a split group."""
    mesh = _mesh("tp")
    with default_device(mesh):
        sharded = GroupedBF16Linear(8, 4 * 6, 4)
        sharded.shard(mesh)
    assert sharded.weight.placements == (Sharded(0),)
    with pytest.raises(ValueError, match="whole multiple"):
        GroupedBF16Linear(8, 10, 3)
    with default_device(CPU()):
        linear = GroupedBF16Linear(8, 12, 3)
    with pytest.raises(ValueError, match="must divide the group count"):
        linear.shard(_mesh("tp"))


class _Holder(Module[[Tensor], tuple[Tensor, Tensor]]):
    def __init__(self) -> None:
        super().__init__()
        self.joined = JoinedBF16Linear(16, 4, 12)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return self.joined(x)


def test_joined_parameter_names() -> None:
    """Under a parent, the leaves bind at the checkpoint's sibling names."""
    with default_device(CPU()):
        holder = _Holder()
    assert {name for name, _ in holder.parameters} == {
        "wq_a.weight",
        "wkv.weight",
    }


def test_shared_expert_tp2_splits_the_intermediate_axis() -> None:
    """Each rank holds half the intermediate axis, reduced after ``w2``."""
    mesh = _mesh("tp")
    with default_device(mesh):
        sharded = BF16SharedExpert(16, 8, mesh=mesh, swiglu_limit=10.0)
    assert sharded.w1.weight.placements == (Sharded(0),)
    assert sharded.w3.weight.placements == (Sharded(0),)
    assert sharded.w2.weight.placements == (Sharded(1),)


def test_dspark_moe_accepts_a_bf16_shared_expert() -> None:
    """A passed shared expert replaces the hard-wired MXFP8 one."""
    config = FixtureWidths(
        hidden=128, heads=2, q_lora=64, o_groups=2, o_lora=32
    ).target_config()
    mesh = DeviceMesh((CPU(),), (1,), ("tp",))
    with default_device(mesh):
        expert = BF16SharedExpert(
            config.hidden_size, config.moe_intermediate_size
        )
        moe = DSparkMoE(config, mesh, shared_expert=expert)
    assert moe.shared_experts is expert
    assert {name for name, _ in moe.shared_experts.parameters} == {
        "w1.weight",
        "w3.weight",
        "w2.weight",
    }
