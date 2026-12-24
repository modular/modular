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
"""Checks GPT-OSS returns the tail's logits as its head leaves them.

Nothing compiles or runs. The real text-model `forward` runs over a stand-in
with no layers and a spy for the tail. The head adds no cast, so the logits
keep the projection's dtype; a post-tail wrapper fails the first check.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TypeVar

import pytest
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.pipelines.architectures.gpt_oss_modulev3 import (
    gpt_oss as gpt_oss_module,
)
from max.pipelines.architectures.gpt_oss_modulev3.gpt_oss import GptOssTextModel
from max.pipelines.lib.output_tail import LogitsHead, no_norm
from max.tensor import Tensor
from max.tensor import realization_context as rc
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated

_CPU = DeviceRef.CPU()
_VOCAB = 8
_SENTINEL = object()
_M = TypeVar("_M")


@contextmanager
def _trace(*types: TensorType) -> Iterator[tuple[Graph, list[Tensor]]]:
    graph = Graph("gpt_oss_head_conversion", input_types=list(types))
    with (
        rc.GraphRealizationContext(graph) as context,
        rc.realization_context(context),
    ):
        yield graph, [Tensor.from_graph_value(v.tensor) for v in graph.inputs]


def _model_of(cls: type[_M], **attributes: object) -> _M:
    model = object.__new__(cls)
    for name, value in attributes.items():
        setattr(model, name, value)
    return model


def _identity(rows: Tensor) -> Tensor:
    return rows


def test_the_text_model_returns_the_tail_result_in_the_projection_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    heads: list[LogitsHead] = []

    def tail(*args: object, **kwargs: object) -> object:
        head = args[3]
        assert isinstance(head, LogitsHead)
        heads.append(head)
        return _SENTINEL

    monkeypatch.setattr(gpt_oss_module, "unified_tail", tail)
    monkeypatch.setattr(F, "distributed_broadcast", lambda tensor, mesh: tensor)
    mesh = DeviceMesh((CPU(),), (1,), ("tp",))
    sizes = TensorType(DType.int64, ["tokens"], _CPU)
    freqs = TensorType(DType.float32, [4, 2], _CPU)
    with _trace(sizes, freqs) as (_, (tokens, table)):
        model = _model_of(
            GptOssTextModel,
            mesh=mesh,
            dtype=DType.float32,
            residual_scale=1.0,
            rope=SimpleNamespace(freqs_cis=table),
            embed_tokens=lambda ids: ids,
            norm=no_norm,
            lm_head=_identity,
            layers=[],
            _layer_kv_key=[],
        )
        forward: Callable[..., object] = model.forward
        assert forward(tokens, None, None, None, tokens) is _SENTINEL
    (head,) = heads
    two = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    full = TensorType(DType.bfloat16, ["rows", _VOCAB], _CPU)
    with _trace(full, full) as (graph, (a, b)):
        logits = head.finish(
            Tensor.from_shard_values(
                [a, b], DeviceMapping(two, (Replicated(),))
            )
        )
        names = [
            op.name for op in graph._mlir_op.regions[0].blocks[0].operations
        ]
        assert logits.dtype == DType.bfloat16
        assert not logits.is_distributed
    assert not [n for n in names if "cast" in n], names
