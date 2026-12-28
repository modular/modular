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
"""CPU surface checks of the V4.1 DFly2 drafter's module half.

The draft rows sit at the absolute positions ``anchor + slot``, the
drafter builds at TP2 and DP2 on the simulated two-CPU mesh the
distributed suites use, and widths the checkpoint cannot serve are
refused. Nothing here compiles a graph.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from dfly_test_support import FixtureWidths, rope
from max.driver import CPU
from max.pipelines.architectures.deepseekV41.dfly import (
    V41DFlyCorrection,
    V41DFlyDrafter,
    draft_plan,
    draft_row_positions,
)
from max.pipelines.architectures.deepseekV41.layers.dfly_blocks import (
    BF16SharedExpert,
)
from max.tensor import Tensor, default_device
from max.tensor.sharding import DeviceMesh, Replicated, Sharded

HIDDEN = 64
HEADS = 2
HEAD_DIM = 512
Q_LORA = 64
O_GROUPS = 2
O_LORA = 32
MOE = 64
EXPERTS = 4
TOP_K = 3
WIDTH = 6
ROPE_HEAD_DIM = 64
TARGET_LAYERS = [0, 1, 2]
TABLE_COLS = 16

_WIDTHS = FixtureWidths(
    hidden=HIDDEN,
    heads=HEADS,
    q_lora=Q_LORA,
    o_groups=O_GROUPS,
    o_lora=O_LORA,
    head_dim=HEAD_DIM,
    moe=MOE,
    experts=EXPERTS,
    top_k=TOP_K,
    width=WIDTH,
    table_cols=TABLE_COLS,
    layers=tuple(TARGET_LAYERS),
)


def _drafter(mesh: DeviceMesh, data_parallel_degree: int = 1) -> V41DFlyDrafter:
    """The drafter on ``mesh`` at the fixture's widths."""
    dfly = _WIDTHS.dfly_config()
    plan = draft_plan(dfly, WIDTH - 1)
    with default_device(mesh):
        return V41DFlyDrafter(
            _WIDTHS.target_config(),
            dfly,
            plan,
            mesh,
            rope=rope(ROPE_HEAD_DIM),
            data_parallel_degree=data_parallel_degree,
        )


def test_the_draft_rows_sit_at_the_absolute_positions() -> None:
    """Two unequal anchors: each block row sits at ``anchor + slot``.

    A flat ``0 .. t - 1`` table would rope both requests' first rows at
    the same position.
    """
    anchors = np.array([5, 9], np.int32)
    positions = draft_row_positions(Tensor.from_dlpack(anchors), 4).to_numpy()
    np.testing.assert_array_equal(positions, [5, 6, 7, 8, 9, 10, 11, 12])


def test_tp2_shards_the_projection_and_replicates_the_correction() -> None:
    """TP2 splits heads, groups and the output rows; the rest stays whole."""
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    drafter = _drafter(mesh)
    attn = drafter.layers[0].attn
    assert attn.query_proj.wq_b.weight.placements == (Sharded(0),)
    assert attn.attn_sink.placements == (Sharded(0),)
    assert attn.wo_a.weight.placements == (Sharded(0),)
    assert attn.wo_b.weight.placements == (Sharded(1),)
    assert attn.query_proj.wqa_wkv.wq_a.weight.placements == (Replicated(),)
    assert attn.query_proj.wqa_wkv.wkv.weight.placements == (Replicated(),)
    assert drafter.hidden_correction.wo_a.weight.placements == (Replicated(),)
    assert drafter.hidden_correction.wo_b.weight.placements == (Replicated(),)
    shared = drafter.layers[0].ffn.shared_experts
    assert isinstance(shared, BF16SharedExpert)
    assert shared.w1.weight.placements == (Sharded(0),)
    assert shared.w2.weight.placements == (Sharded(1),)
    assert shared.data_parallel is False


def test_dp2_replicates_every_weight() -> None:
    """Under data parallelism each replica holds the whole drafter."""
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("dp",))
    drafter = _drafter(mesh, data_parallel_degree=2)
    for name, leaf in drafter.parameters:
        assert leaf.placements == (Replicated(),), name
    shared = drafter.layers[0].ffn.shared_experts
    assert isinstance(shared, BF16SharedExpert)
    assert shared.data_parallel is True


def test_the_correction_refuses_a_block_past_its_bias_table() -> None:
    """The block read gathers a bias column per slot, so a block wider
    than the checkpoint's table has no column to read."""
    dfly = _WIDTHS.dfly_config()
    narrow = replace(
        dfly,
        hidden_correction=replace(
            dfly.hidden_correction,
            attentive=replace(
                dfly.hidden_correction.attentive, max_block_slots=WIDTH - 1
            ),
        ),
    )
    with pytest.raises(ValueError, match="bias columns"):
        V41DFlyCorrection(
            _WIDTHS.target_config(),
            narrow,
            draft_plan(narrow, WIDTH - 1),
            rope=rope(ROPE_HEAD_DIM),
        )


def test_a_tp_degree_that_misses_the_output_groups_is_refused() -> None:
    """The output groups split by the tensor-parallel degree, so a degree
    that does not divide them cannot shard the output projection."""
    mesh = DeviceMesh((CPU(), CPU(), CPU()), (3,), ("tp",))
    with pytest.raises(ValueError, match="must divide o_groups"):
        _drafter(mesh)
