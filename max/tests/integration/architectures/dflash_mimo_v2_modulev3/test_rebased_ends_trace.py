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
"""The adaptive verify rows rebase each replica's live ends, traced.

Nothing compiles or runs. On a two-replica CPU mesh, the verify-rows builder
the draft target calls cuts each replica's requests and live ends out with
the replica splits and subtracts the replica's first offset, so every replica
indexes its own rows. Main read the span ends instead for a fixed width. The
splits and the live ends are symbolic, so an empty replica is a zero-length
slice.
"""

from __future__ import annotations

from collections import Counter

import pytest
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.pipelines.speculative.draft_prefix import (
    replica_frame_mapping,
    verify_rows,
)
from max.tensor import Tensor
from max.tensor import realization_context as rc
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated

_CPU = DeviceRef.CPU()
_MESH = DeviceMesh((CPU(), CPU()), (2,), ("dp",))


def _rows(adaptive: bool) -> tuple[Graph, Tensor]:
    types = [
        *(TensorType(DType.int64, ["offsets"], _CPU),) * 2,
        TensorType(DType.int64, [3], _CPU),
        TensorType(DType.int64, ["requests"], _CPU),
        TensorType(DType.int64, ["requests"], _CPU),
    ]
    graph = Graph("dflash_rebased_ends", input_types=types)
    with (
        rc.GraphRealizationContext(graph) as context,
        rc.realization_context(context),
    ):
        v = [Tensor.from_graph_value(x.tensor) for x in graph.inputs]
        offsets = Tensor.from_shard_values(
            v[0:2], DeviceMapping(_MESH, (Replicated(),))
        )
        frames = verify_rows(
            offsets,
            4,
            lengths=v[3] if adaptive else None,
            live_ends=v[4] if adaptive else None,
            splits=v[2],
            degree=2,
            mesh=_MESH,
        )
    return graph, frames


def _text(graph: Graph) -> str:
    return graph.module._to_mlir_str()


def _ops(graph: Graph) -> Counter[str]:
    return Counter(
        op.name for op in graph._mlir_op.regions[0].blocks[0].operations
    )


@pytest.mark.parametrize("adaptive", [True, False], ids=["adaptive", "fixed"])
def test_each_replica_builds_its_own_frame(adaptive: bool) -> None:
    """Matches main: one frame per replica, in each replica's local rows."""
    _, frames = _rows(adaptive)
    assert len(frames.local_shards) == 2
    assert frames.mapping == replica_frame_mapping(frames.mapping.mesh, 2)


def test_the_adaptive_rows_read_rebased_live_ends_not_span_ends() -> None:
    """Matches main: a fixed width reads the offsets, adaptive the live ends."""
    adaptive = _rows(True)[0]
    fixed = _rows(False)[0]
    adaptive_text, fixed_text = _text(adaptive), _text(fixed)
    for replica in (0, 1):
        # Adaptive cuts the live ends by the replica's own request range and
        # never builds the rebased span offsets; the fixed width does the
        # reverse.
        assert f"verify_requests_{replica}" in adaptive_text
        assert f"verify_offsets_{replica}" not in adaptive_text
        assert f"verify_offsets_{replica}" in fixed_text
        assert f"verify_requests_{replica}" not in fixed_text
    # The rebase is one subtraction per replica; the fixed width needs one
    # per replica too, for its offsets, so adaptive adds no subtraction
    # beyond the lengths' arithmetic.
    subs = _ops(adaptive)
    assert sum(n for name, n in subs.items() if "sub" in name) >= 2
