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
"""Checks the contrib decoders convert their logits inside the tail's head.

Nothing compiles or runs. Each text model's real `forward` runs over a stand-in
with no layers and a spy for the tail, so it shows which head the model hands
the tail and whether the model returns the tail's result untouched. Main cast
the tail's logits after it returned; an old post-tail wrapper fails both checks.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TypeVar

import max_contrib.architectures.gemma3.gemma3 as gemma3_module
import max_contrib.architectures.gemma3.vision_model.gemma3multimodal as vision_module
import max_contrib.architectures.qwen3.qwen3 as qwen3_module
import pytest
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.pipelines.lib.output_tail import LogitsHead, no_norm
from max.tensor import Tensor
from max.tensor import realization_context as rc
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated
from max_contrib.architectures.gemma3.gemma3 import Gemma3TextModel
from max_contrib.architectures.gemma3.vision_model.gemma3multimodal import (
    Gemma3LanguageModel,
)
from max_contrib.architectures.qwen3.qwen3 import Qwen3TextModel

_CPU = DeviceRef.CPU()
_VOCAB = 8
_SENTINEL = object()
_M = TypeVar("_M")


@contextmanager
def _trace(*types: TensorType) -> Iterator[tuple[Graph, list[Tensor]]]:
    graph = Graph("logits_head_conversion", input_types=list(types))
    with (
        rc.GraphRealizationContext(graph) as context,
        rc.realization_context(context),
    ):
        yield graph, [Tensor.from_graph_value(v.tensor) for v in graph.inputs]


def _ops(graph: Graph) -> list[str]:
    return [op.name for op in graph._mlir_op.regions[0].blocks[0].operations]


def _identity(rows: Tensor) -> Tensor:
    return rows


def _model_of(cls: type[_M], **attributes: object) -> _M:
    model = object.__new__(cls)
    for name, value in attributes.items():
        setattr(model, name, value)
    return model


def _head_model() -> Gemma3TextModel:
    return _model_of(
        Gemma3TextModel,
        tie_word_embeddings=False,
        lm_head=_identity,
        norm=no_norm,
        mesh=DeviceMesh((CPU(),), (1,), ("tp",)),
        embed_tokens=lambda tokens: tokens,
        prepare_freq_cis=lambda mesh: None,
        layers=[],
        taps=(),
        _layer_kv_key=[],
    )


def _spy(
    monkeypatch: pytest.MonkeyPatch, module: object, heads: list[LogitsHead]
) -> None:
    def tail(*args: object, **kwargs: object) -> object:
        head = args[3]
        assert isinstance(head, LogitsHead)
        heads.append(head)
        return _SENTINEL

    monkeypatch.setattr(module, "unified_tail", tail)


def _assert_head_converts(head: LogitsHead) -> None:
    """The head's `finish` casts the first copy of complete logits, once."""
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    full = TensorType(DType.bfloat16, ["rows", _VOCAB], _CPU)
    with _trace(full, full) as (graph, (a, b)):
        logits = head.finish(
            Tensor.from_shard_values(
                [a, b], DeviceMapping(mesh, (Replicated(),))
            )
        )
        names = _ops(graph)
        assert logits.dtype == DType.float32
        assert not logits.is_distributed
    assert len([n for n in names if "cast" in n]) == 1, names


def test_gemma3_text_returns_the_tail_result_with_the_conversion_in_the_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _head_model()
    forward: Callable[..., object] = model.forward
    tokens = TensorType(DType.int64, ["tokens"], _CPU)
    heads: list[LogitsHead] = []
    _spy(monkeypatch, gemma3_module, heads)
    with _trace(tokens) as (_, (t,)):
        assert forward(t, None, None, None, t) is _SENTINEL
    (head,) = heads
    _assert_head_converts(head)


def test_gemma3_vision_returns_the_tail_result_with_the_conversion_in_the_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model_of(
        Gemma3LanguageModel,
        language_model=_head_model(),
        kv_params=SimpleNamespace(
            unflatten_basic_kv_tree=lambda inputs: (None, None)
        ),
    )
    monkeypatch.setattr(vision_module, "kv_input_values", lambda values: ())
    monkeypatch.setattr(
        vision_module,
        "PagedCacheValues",
        SimpleNamespace(from_upstream=lambda leaves, mapping: None),
    )
    monkeypatch.setattr(
        vision_module,
        "F_merge_multimodal_embeddings",
        lambda embeds, images, indices: embeds,
    )
    heads: list[LogitsHead] = []
    _spy(monkeypatch, vision_module, heads)
    forward: Callable[..., object] = model.forward
    tokens = TensorType(DType.int64, ["tokens"], _CPU)
    with _trace(tokens) as (_, (t,)):
        assert forward(t, None, t, t, t) is _SENTINEL
    (head,) = heads
    _assert_head_converts(head)


def test_qwen3_returns_the_tail_result_with_the_conversion_in_the_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model_of(
        Qwen3TextModel,
        lm_head=None,
        norm=no_norm,
        embed_tokens=lambda tokens: tokens,
        layers=[],
        taps=(),
    )
    forward: Callable[..., object] = model.forward
    tokens = TensorType(DType.int64, ["tokens"], _CPU)
    heads: list[LogitsHead] = []
    _spy(monkeypatch, qwen3_module, heads)
    with _trace(tokens) as (_, (t,)):
        assert forward(t, t, None, None) is _SENTINEL
    (head,) = heads
    _assert_head_converts(head)
