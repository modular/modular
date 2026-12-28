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
"""Mistral Large 4's logits head keeps main's op order, traced on a TP2 mesh.

Nothing compiles or runs. Main gathered the vocabulary in the head's dtype,
cast to float32, then soft-capped; the shared tail picks the first copy
between the gather and the cast, so the cast and the cap act on one device's
logits. Decode and the DSpark verify both reach the same `_tail`.
"""

from __future__ import annotations

from types import MethodType, SimpleNamespace

import numpy as np
import pytest
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.architectures.mistral_large4_modulev3.mistral_large4 import (
    MistralLarge4TextModel,
)
from max.pipelines.lib.output_tail import (
    LastRows,
    TailOutputs,
    TapRecorder,
    no_norm,
)
from max.tensor import Tensor
from max.tensor import realization_context as rc
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated, Sharded

_CPU = DeviceRef.CPU()
_HIDDEN = 4
_VOCAB = 8


def _ops(graph: Graph) -> list[str]:
    return [op.name for op in graph._mlir_op.regions[0].blocks[0].operations]


def test_the_head_gathers_then_casts_then_softcaps() -> None:
    """Matches main: gather in bf16, cast to float32, then tanh, all after the
    first-copy pick, with a one-row-per-request frame."""
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    types = [
        *(TensorType(DType.bfloat16, ["rows", _HIDDEN], _CPU),) * 2,
        *(TensorType(DType.bfloat16, [_VOCAB // 2, _HIDDEN], _CPU),) * 2,
        *(TensorType(DType.uint32, ["offsets"], _CPU),) * 2,
    ]
    graph = Graph("mistral_head_order", input_types=types)
    with (
        rc.GraphRealizationContext(graph) as context,
        rc.realization_context(context),
    ):
        v = [Tensor.from_graph_value(x.tensor) for x in graph.inputs]
        whole = DeviceMapping(mesh, (Replicated(),))
        split = DeviceMapping(mesh, (Sharded(0),))
        h = Tensor.from_shard_values(v[0:2], whole)
        weight = Tensor.from_shard_values(v[2:4], split)
        offsets = Tensor.from_shard_values(v[4:6], whole)

        def lm_head(rows: Tensor) -> Tensor:
            return rows @ weight.T

        model = SimpleNamespace(
            norm=no_norm,
            lm_head=lm_head,
            row_invariant_decode=False,
            config=SimpleNamespace(final_logit_softcapping=30.0),
        )
        for name in ("_project", "_convert", "_tail"):
            setattr(
                model,
                name,
                MethodType(getattr(MistralLarge4TextModel, name), model),
            )
        out = model._tail(h, TapRecorder(()), LastRows(offsets), offsets)
        names = _ops(graph)
    assert out.logits.dtype == DType.float32
    assert not out.logits.is_distributed
    # A CPU trace lowers the vocabulary allgather to a concat.
    gather = min(
        i for i, n in enumerate(names) if "allgather" in n or "concat" in n
    )
    cast = max(i for i, n in enumerate(names) if "cast" in n)
    cap = max(i for i, n in enumerate(names) if "tanh" in n)
    assert gather < cast < cap
    assert sum("tanh" in n for n in names) == 1


@pytest.mark.parametrize("entry", ["forward", "verify"])
def test_decode_and_verify_both_reach_the_shared_tail(entry: str) -> None:
    """Matches main's two output paths, now one `_tail` call."""
    seen: list[object] = []
    rows = object()

    def tail(
        h: object, recorder: object, logit_rows: object, offsets: object
    ) -> TailOutputs:
        seen.append(logit_rows)
        return TailOutputs(logits=Tensor.from_dlpack(np.zeros(1, np.float32)))

    model = SimpleNamespace(
        taps=(TapSpec((1,), rows=LogitRows.ALL),),
        target_layer_ids=(1,),
        _place=lambda tokens, offsets: (tokens, offsets),
        _stack=lambda *args, **kwargs: "h",
        _tail=tail,
    )
    call = getattr(MistralLarge4TextModel, entry)
    if entry == "forward":
        call(model, "t", "kv", None, "ikv", rows, "o", "ctx")
    else:
        call(model, "t", "kv", None, "ikv", rows, "o")
    assert seen == [rows]
