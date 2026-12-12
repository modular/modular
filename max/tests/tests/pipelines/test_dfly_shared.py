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
"""Unit tests for the shared DFly2 module's generic pieces.

Two tests compile and run a graph, because each guards a bug that every
op in it can be correct without catching: the sparse-row packing (a
wrong offset or tail puts the wrong cache rows under the drafter's
attention) and the serial head's slot order (slot ``k`` correcting with
the wrong row or the wrong previous token). The fusion and correction
modules are compositions of ops the kernel tests cover, so their tests
trace the graph and check the weights and output type only.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, TensorValue, ops
from max.graph.weights import WeightData, WeightsFormat
from max.nn import Module
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.norm import RMSNorm
from max.nn.outputs import ReturnHiddenStates
from max.nn.quant_config import (
    InputScaleSpec,
    QuantConfig,
    QuantFormat,
    ScaleGranularity,
    ScaleOrigin,
    WeightScaleSpec,
)
from max.pipelines.context import TextContext
from max.pipelines.lib import GraphRole, SupportedArchitecture
from max.pipelines.lib.interfaces.arch_config import ArchConfig
from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext
from max.pipelines.lib.registration_dfly import dfly_draft_arch
from max.pipelines.lib.registration_draft import TargetHiddenStates
from max.pipelines.lib.weight_transform import WeightRule
from max.pipelines.modeling.types import PipelineTask, PipelineTokenizer
from max.pipelines.speculative import SpeculativeConfig
from max.pipelines.speculative.block_driver import Accepted
from max.pipelines.speculative.dfly import (
    DFlyDraftPlan,
    MLPHiddenCorrection,
    MTPFusion,
    block_sparse_rows,
    narrow_draft_config,
    serial_corrected_head,
)
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.realization_context import GraphRealizationContext
from max.tensor.tensor import realization_context
from transformers import PretrainedConfig

_HID = 4
_MID = 8
_CPU = DeviceRef.CPU()


def _session() -> InferenceSession:
    return InferenceSession(devices=[CPU()])


def _run(graph: Graph, *inputs: np.ndarray) -> list[np.ndarray]:
    """Compiles and runs ``graph`` once, returning each output as numpy."""
    compiled = _session().load(graph)
    outputs = compiled.execute(*(Buffer.from_numpy(value) for value in inputs))
    results = []
    for out in outputs:
        assert isinstance(out, Buffer)
        results.append(out.to_numpy())
    return results


def _block_fp8() -> QuantConfig:
    return QuantConfig(
        format=QuantFormat.BLOCKSCALED_FP8,
        weight_scale=WeightScaleSpec(
            dtype=DType.float32,
            granularity=ScaleGranularity.BLOCK,
            block_size=(128, 128),
        ),
        input_scale=InputScaleSpec(
            dtype=DType.float32,
            granularity=ScaleGranularity.BLOCK,
            origin=ScaleOrigin.DYNAMIC,
            block_size=(1, 128),
        ),
        mlp_quantized_layers=set(),
        attn_quantized_layers=set(),
    )


def _kv_input_types(
    cache_lengths: np.ndarray, lookup: np.ndarray
) -> list[TensorType]:
    """The graph input types of a one-device MLA-shaped cache leaf."""
    batch = cache_lengths.shape[0]
    cols = lookup.shape[1]
    return [
        TensorType(DType.uint16, [1, 1], _CPU),
        TensorType(DType.uint32, [batch], _CPU),
        TensorType(DType.int64, [batch, cols], _CPU),
        TensorType(DType.int64, [1], _CPU),
        TensorType(DType.int64, [1], _CPU),
        TensorType(DType.int64, [1], _CPU),
    ]


def test_sparse_rows_pack_topk_then_block_then_tail() -> None:
    """Row ``j`` holds the valid top-k, then positions ``anchor..anchor+j``,
    then ``-1``; the packing is per-request and the tail is exact."""
    # Two requests, page size 2, block width 3. Request 0's anchor is 5
    # (pages 0-3 hold rows 0..7); request 1's anchor is 3 (pages 4-6 hold
    # rows 8..13).
    lookup = np.array([[0, 1, 2, 3], [4, 5, 6, -1]])
    cache_lengths = np.array([5, 3], np.uint32)
    topk = np.array(
        [
            [0, 2, 4, -1],  # 3 valid: rows 0, 2, 4 of request 0
            [8, 10, -1, -1],  # 2 valid: rows 8, 10 of request 1
        ],
        dtype=np.int32,
    )
    with Graph(
        "dfly_sparse_rows",
        input_types=[
            TensorType(DType.int32, [2, 4], _CPU),
            *_kv_input_types(cache_lengths, lookup),
        ],
    ) as graph:
        with _graph_scope(graph):
            topk_in = graph.inputs[0].tensor
            (blocks, lengths, table, prompt, cache, stride) = (
                Tensor.from_graph_value(v.tensor) for v in graph.inputs[1:]
            )
            kv = PagedCacheValues(
                kv_blocks=blocks,
                cache_lengths=lengths,
                lookup_table=table,
                max_prompt_length=prompt,
                max_cache_length=cache,
                page_stride=stride,
            )
            rows = block_sparse_rows(
                Tensor.from_graph_value(topk_in),
                kv,
                width=3,
                index_topk=8,
                page_size=2,
            )
            graph.output(rows)
    (got,) = _run(
        graph,
        topk,
        np.zeros((1, 1), np.uint16),
        cache_lengths,
        lookup,
        np.zeros(1, np.int64),
        np.zeros(1, np.int64),
        np.zeros(1, np.int64),
    )
    got = got.reshape(2, 3, 8)
    # Request 0, row 0: topk (3 valid) + block[5] + -1 tail.
    np.testing.assert_array_equal(got[0, 0], [0, 2, 4, 5, -1, -1, -1, -1])
    # Row 1 adds block position 6 = page 3 * 2 + 0.
    np.testing.assert_array_equal(got[0, 1], [0, 2, 4, 5, 6, -1, -1, -1])
    # Row 2 adds block position 7 = page 3 * 2 + 1.
    np.testing.assert_array_equal(got[0, 2], [0, 2, 4, 5, 6, 7, -1, -1])
    # Request 1: 2 valid top-k, anchor 3, block rows 11, 12, 13.
    np.testing.assert_array_equal(got[1, 0], [8, 10, 11, -1, -1, -1, -1, -1])
    np.testing.assert_array_equal(got[1, 1], [8, 10, 11, 12, -1, -1, -1, -1])
    np.testing.assert_array_equal(got[1, 2], [8, 10, 11, 12, 13, -1, -1, -1])


def _shapes(module: Module[..., Tensor]) -> dict[str, list[int]]:
    return {
        name: [int(d) for d in value.shape] for name, value in module.parameters
    }


@contextmanager
def _graph_scope(graph: Graph) -> Iterator[None]:
    """Traces the tensor ops of the enclosed block into ``graph``."""
    ctx = GraphRealizationContext(graph)
    with realization_context(ctx), ctx:
        yield


def _two_row_graph(name: str) -> Graph:
    return Graph(
        name,
        input_types=[
            TensorType(DType.float32, [2, _HID], _CPU),
            TensorType(DType.float32, [2, _HID], _CPU),
        ],
    )


def test_fusion_declares_its_weights_and_keeps_the_hidden_shape() -> None:
    """The fusion reads the checkpoint's four weights and returns the
    embedding's shape and dtype; traced, never compiled."""
    with (
        default_device(_CPU.to_device()),
        default_dtype(DType.float32),
        _two_row_graph("dfly_fusion") as graph,
    ):
        with _graph_scope(graph):
            ops.random.set_seed(0)
            fusion = MTPFusion(
                hidden_size=_HID, rms_norm_eps=1e-6, norm_factory=RMSNorm
            )
            e_in, h_in = (v.tensor for v in graph.inputs)
            out = fusion(
                Tensor.from_graph_value(e_in), Tensor.from_graph_value(h_in)
            )
    assert _shapes(fusion) == {
        "enorm.weight": [_HID],
        "hnorm.weight": [_HID],
        "eh_proj.weight": [_HID, 2 * _HID],
        "gate": [_HID],
    }
    assert [int(d) for d in out.shape] == [2, _HID]
    assert out.dtype == DType.float32


def test_correction_declares_its_weights_and_keeps_the_shape() -> None:
    """The correction reads the checkpoint's five weights and returns the
    hidden state's shape and dtype; traced, never compiled."""
    with (
        default_device(_CPU.to_device()),
        default_dtype(DType.float32),
        _two_row_graph("dfly_hidden_correction") as graph,
    ):
        with _graph_scope(graph):
            correction = MLPHiddenCorrection(
                hidden_size=_HID,
                intermediate_size=_MID,
                rms_norm_eps=1e-6,
                norm_factory=RMSNorm,
                quant_config=None,
            )
            h_in, e_in = (v.tensor for v in graph.inputs)
            out = correction.correct(
                Tensor.from_graph_value(h_in), Tensor.from_graph_value(e_in)
            )
    assert _shapes(correction) == {
        "gate_proj.weight": [_MID, 2 * _HID],
        "up_proj.weight": [_MID, 2 * _HID],
        "down_proj.weight": [_HID, _MID],
        "hidden_norm.weight": [_HID],
        "embed_norm.weight": [_HID],
    }
    assert [int(d) for d in out.shape] == [2, _HID]
    assert out.dtype == DType.float32


def test_narrow_sets_the_served_width_and_the_quant_coverage() -> None:
    """The narrowing sets block_size to ``N + 1``, rounds the sparse width
    up to a 128 multiple, and widens block-FP8 attention coverage to every
    drafter layer. The trained block bounds the served width, so a width
    past it is refused."""

    def narrow(
        quant: QuantConfig | None,
        draft_tokens: int,
        target_index_topk: int = 2048,
    ) -> DFlyDraftPlan:
        return narrow_draft_config(
            num_hidden_layers=5,
            block_size=7,
            target_index_topk=target_index_topk,
            quant_config=quant,
            num_draft_tokens=draft_tokens,
        )

    for quant in (None, _block_fp8()):
        narrowed = narrow(quant, 5)
        assert narrowed.block_size == 6
        # round_up(2048 + 5 + 1, 128) = 2176.
        assert narrowed.index_topk == 2176
        if quant is None:
            assert narrowed.quant_config is None
        else:
            assert narrowed.quant_config is not None
            assert narrowed.quant_config.attn_quantized_layers == set(range(5))
    # The widest served width the trained block of 7 allows.
    assert narrow(None, 6).block_size == 7
    # A width already on a 128 multiple stays: 2042 + 5 + 1 = 2048.
    assert narrow(None, 5, target_index_topk=2042).index_topk == 2048
    with pytest.raises(ValueError, match="trained block"):
        # The served width of 8 (one bonus token plus 7) passes the
        # trained block of 7.
        narrow(None, 7)


def test_the_entry_factory_registers_the_dfly_shape() -> None:
    """The factory builds the registration shape: method ``dfly``, the
    DRAFT module, and ALL_NORMALIZED target hidden states."""

    class _StubDrafter(Module[..., Tensor]):
        pass

    class _StubArchConfig:
        pass

    def _configure(
        context: ModelLoadContext, state_dict: Mapping[str, WeightData]
    ) -> ArchConfig:
        return cast(ArchConfig, _StubArchConfig())

    def _weight_rules(
        hf_config: PretrainedConfig,
    ) -> Sequence[WeightRule]:
        return ()

    class _Ctx(TextContext):
        pass

    def _tokenizer(
        *args: Any, **kwargs: Any
    ) -> PipelineTokenizer[Any, Any, Any]:
        return cast("PipelineTokenizer[Any, Any, Any]", None)

    arch = dfly_draft_arch(
        name="DFlyStubDraftModel",
        drafter=_StubDrafter,
        config=cast("type[ArchConfig]", _StubArchConfig),
        configure=cast(
            "Callable[[ModelLoadContext, Mapping[str, WeightData]], ArchConfig]",
            _configure,
        ),
        weight_rules=cast(
            "Callable[[PretrainedConfig], Sequence[WeightRule]]", _weight_rules
        ),
        default_encoding="bfloat16",
        supported_encodings={"bfloat16"},
        example_repo_ids=["example/dfly-target"],
        context_type=_Ctx,
        tokenizer=cast(
            "Callable[..., PipelineTokenizer[Any, Any, Any]]", _tokenizer
        ),
    )
    assert isinstance(arch, SupportedArchitecture)
    assert arch.name == "DFlyStubDraftModel"
    assert arch.example_repo_ids == ["example/dfly-target"]
    assert arch.modules == {GraphRole.DRAFT: _StubDrafter}
    assert arch.draft is not None
    assert arch.draft.method == "dfly"
    assert arch.use_weight_rules
    assert arch.task == PipelineTask.TEXT_GENERATION
    # The load path reads these forwards; each must be the object passed in.
    assert arch.weight_rules is _weight_rules
    assert arch.config is _StubArchConfig
    assert arch.tokenizer is _tokenizer
    assert arch.context_type is _Ctx
    assert arch.draft.configure is _configure
    assert arch.default_weights_format == WeightsFormat.safetensors
    assert arch.default_encoding == "bfloat16"
    assert arch.supported_encodings == {"bfloat16"}
    speculative = SpeculativeConfig(
        speculative_method="dfly", num_speculative_tokens=5
    )
    states = arch.draft.target_hidden_states(speculative, None)
    assert isinstance(states, TargetHiddenStates)
    assert states.mode == ReturnHiddenStates.ALL_NORMALIZED


class _RecordingSampler:
    """Records each sample_next call and replays fixed picks."""

    def __init__(self, picks: list[int]) -> None:
        self._picks = picks
        self.positions: list[int] = []

    def sample_all(self, logits: TensorValue) -> TensorValue:
        raise NotImplementedError("the serial head samples slot by slot")

    def sample_next(
        self,
        logits: TensorValue,
        position: int,
        token_ids: TensorValue | None = None,
    ) -> TensorValue:
        del token_ids
        self.positions.append(position)
        return ops.constant(
            np.array([self._picks[position]] * int(logits.shape[0]), np.int64),
            DType.int64,
            logits.device,
        )


def test_serial_head_corrects_each_slot_in_order() -> None:
    """The head walks the block's slots serially: slot ``k`` corrects with
    the embedding of the token picked at slot ``k - 1``. Slot 0 is the
    committed token's and is never corrected.

    ``block_hs`` arrives as the drafter emits it: flat ``[rows, hidden]``
    with a symbolic row count, as the driver's block forward returns it.
    """
    batch, block, vocab = 2, 3, 3
    embeds_seen: list[Tensor] = []
    hiddens_seen: list[Tensor] = []

    def correct(hidden: Tensor, embeds: Tensor) -> Tensor:
        embeds_seen.append(embeds)
        hiddens_seen.append(hidden)
        return hidden

    def embed(ids: TensorValue) -> Tensor:
        # One-hot rows: token i embeds as eye(3)[i].
        table = ops.constant(
            np.eye(vocab, _HID, dtype=np.float32), DType.float32, _CPU
        )
        flat = ops.gather(
            table, ops.cast(ids, DType.int64).reshape((-1,)), axis=0
        )
        return Tensor.from_graph_value(flat).reshape([-1, _HID])

    def logits(h: Tensor) -> TensorValue:
        return TensorValue(h.cast(DType.float32))

    with Graph(
        "dfly_serial_head",
        input_types=[
            TensorType(DType.float32, ["rows", _HID], _CPU),
            TensorType(DType.int64, [batch, 1], _CPU),
        ],
    ) as graph:
        with _graph_scope(graph):
            block_hs_in, next_tokens_in = (v.tensor for v in graph.inputs)
            accepted = cast(
                "Accepted", SimpleNamespace(next_tokens=next_tokens_in)
            )
            sampler = _RecordingSampler(picks=[0, 1])
            drafts = serial_corrected_head(
                block_hs=Tensor.from_graph_value(block_hs_in),
                accepted=accepted,
                sampler=sampler,
                correct=correct,
                embed=embed,
                logits=logits,
                block_size=block,
            )
            graph.output(drafts, *embeds_seen, *hiddens_seen)

    block_hs_np = np.arange(batch * block * _HID, dtype=np.float32).reshape(
        batch * block, _HID
    )
    next_tokens_np = np.array([[1], [2]], dtype=np.int64)
    got_drafts, got_embeds_0, got_embeds_1, got_hidden_0, got_hidden_1 = _run(
        graph, block_hs_np, next_tokens_np
    )
    # Slots 1 and 2 are drafted, as sampler positions 0 and 1, in order.
    assert sampler.positions == [0, 1]
    # Slot 1's correction embeds the committed tokens [1, 2].
    np.testing.assert_array_equal(
        got_embeds_0, np.eye(vocab, _HID)[np.array([1, 2])]
    )
    # Slot 2's correction embeds slot 1's picks [0, 0].
    np.testing.assert_array_equal(
        got_embeds_1, np.eye(vocab, _HID)[np.array([0, 0])]
    )
    # Slot k corrects the block's row k, not a neighbouring row.
    slots_np = block_hs_np.reshape(batch, block, _HID)
    np.testing.assert_array_equal(got_hidden_0, slots_np[:, 1])
    np.testing.assert_array_equal(got_hidden_1, slots_np[:, 2])
    np.testing.assert_array_equal(
        got_drafts, np.array([[0, 1], [0, 1]], np.int64)
    )
