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

"""Tests the Gemma 3 ModuleV3 config's checkpoint finalization."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import NonCallableMock

import numpy as np
from max import functional as F
from max import tree
from max.driver import CPU, DeviceSpec
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.graph.weights import WeightData
from max.nn import Module
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.lib import (
    KVCacheConfig,
    MAXModelConfig,
    PipelineConfig,
)
from max.pipelines.lib.interfaces.arch_config import ModelOutputConfig
from max.pipelines.lib.model_manifest import ModelManifest
from max.pipelines.lib.module_registration import (
    _DecoderGraph,
    decoder_input_types,
)
from max.pipelines.lib.output_tail import (
    LogitsHead,
    TapRecorder,
    no_norm,
    unified_tail,
)
from max.tensor import Tensor, default_device
from max.tensor import realization_context as rc
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated, Sharded
from max_contrib.architectures.gemma3.gemma3 import Gemma3, Gemma3TextModel
from max_contrib.architectures.gemma3.model_config import Gemma3Config


def _config() -> Gemma3Config:
    return Gemma3Config(
        vocab_size=8,
        hidden_size=4,
        intermediate_size=8,
        num_hidden_layers=2,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=4,
        hidden_activation="gelu_tanh",
        max_position_embeddings=16,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=False,
        query_pre_attn_scalar=None,
        sliding_window=4,
        final_logit_softcapping=None,
        attn_logit_softcapping=None,
        rope_scaling=None,
        rope_local_base_freq=10000.0,
        sliding_window_pattern=2,
        dtype=DType.bfloat16,
        mesh=NonCallableMock(),
        interleaved_rope_weights=False,
        kv_params=NonCallableMock(),
    )


def _weight() -> WeightData:
    return WeightData.from_numpy(np.zeros((1,), np.float32), "w")


def test_finalize_returns_a_finalized_copy() -> None:
    config = _config()
    finalized = config.finalize(
        SimpleNamespace(tie_word_embeddings=False),
        {"language_model.lm_head.weight": _weight()},
        ModelOutputConfig(logit_row_kind=LogitRows.ALL),
    )

    assert finalized is not config
    assert finalized.logit_row_kind is LogitRows.ALL
    assert finalized.taps == ()
    assert not finalized.tie_word_embeddings
    assert config.logit_row_kind is LogitRows.LAST


def test_finalize_ties_embeddings_without_an_lm_head() -> None:
    finalized = _config().finalize(
        SimpleNamespace(tie_word_embeddings=False), {}, ModelOutputConfig()
    )

    assert finalized.tie_word_embeddings


def test_finalize_reads_a_multimodal_checkpoints_text_config() -> None:
    hf_config = SimpleNamespace(
        tie_word_embeddings=False,
        text_config=SimpleNamespace(tie_word_embeddings=True),
    )
    finalized = _config().finalize(
        hf_config,
        {"language_model.lm_head.weight": _weight()},
        ModelOutputConfig(),
    )

    assert finalized.tie_word_embeddings


def test_a_default_config_asks_for_last_rows_and_no_taps() -> None:
    config = _config()
    assert config.logit_row_kind is LogitRows.LAST
    assert config.taps == ()


class _IdentityAttention(Module[..., Tensor]):
    """Identity stand-in for Gemma3Attention; ignores the KV collection."""

    def forward(
        self,
        x: Tensor,
        kv_collection: Any,
        *,
        input_row_offsets: Tensor,
    ) -> Tensor:
        return x


_INNER_TAP = TapSpec(layers=(0,), rows=LogitRows.ALL)


def _traced_config(taps: tuple[TapSpec, ...]) -> Gemma3Config:
    """The text-only decoder with a real one-device hybrid KV tree."""
    model_config = MAXModelConfig.model_construct(
        model_path="test/gemma3",
        weight_path=[Path("test/gemma3/model.safetensors")],
        device_specs=[DeviceSpec.cpu()],
        kv_cache=KVCacheConfig(),
        quantization_encoding="bfloat16",
        data_parallel_degree=1,
    )
    pipeline_config = PipelineConfig.model_construct(
        models=ModelManifest({"main": model_config})
    )
    hf_config = SimpleNamespace(
        _sliding_window_pattern=2,
        num_hidden_layers=2,
        sliding_window=4,
        num_key_value_heads=1,
        head_dim=4,
    )
    return Gemma3Config(
        vocab_size=8,
        hidden_size=4,
        intermediate_size=8,
        num_hidden_layers=2,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=4,
        hidden_activation="gelu_tanh",
        max_position_embeddings=16,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=False,
        query_pre_attn_scalar=None,
        sliding_window=4,
        final_logit_softcapping=None,
        attn_logit_softcapping=None,
        rope_scaling=None,
        rope_local_base_freq=10000.0,
        sliding_window_pattern=2,
        dtype=DType.float32,
        mesh=DeviceMesh((CPU(),), (1,), ("tp",)),
        interleaved_rope_weights=False,
        taps=taps,
        kv_params=Gemma3Config.construct_kv_params(
            hf_config,
            pipeline_config,
            [DeviceRef.CPU()],
            KVCacheConfig(),
            DType.float32,
        ),
    )


def _trace(taps: tuple[TapSpec, ...]) -> tuple[Gemma3Config, Any]:
    """Traces the text decoder with identity attention and returns its grouped
    output tree. Lazy mode builds the graph without compiling or running it."""
    config = _traced_config(taps)
    with F.lazy(), default_device(config.mesh):
        decoder = Gemma3(config)
        for layer in decoder.language_model.layers:
            layer.self_attn = _IdentityAttention()
        staged = _DecoderGraph(decoder, taps=config.taps).trace(
            decoder_input_types(
                config.kv_params, DeviceRef.CPU(), logit_rows=True
            )
        )
    return config, staged


def test_a_layer_tap_returns_its_captured_hidden_states() -> None:
    """The tap over an inner layer is declared and takes its own group."""
    config, staged = _trace((_INNER_TAP,))
    assert config.taps == (_INNER_TAP,)
    outputs = tree.unflatten(staged.out_tree, list(staged.out_layouts))
    assert list(outputs["hidden_states"]) == [_INNER_TAP.name]
    (capture,) = outputs["hidden_states"][_INNER_TAP.name]
    assert capture.shape[-1] == config.hidden_size


_SHARD_VOCAB = 4


@contextmanager
def _graph_tensors(*types: TensorType) -> Generator[list[Tensor]]:
    graph = Graph("gemma3_untied_head", input_types=list(types))
    with (
        rc.GraphRealizationContext(graph) as context,
        rc.realization_context(context),
    ):
        yield [Tensor.from_graph_value(v.tensor) for v in graph.inputs]


def test_the_untied_head_returns_the_full_vocabulary_undistributed() -> None:
    """The column-parallel head leaves each device a slice of the vocabulary,
    so the head gathers it whole before the tail keeps one device's copy."""
    cpu = DeviceRef.CPU()
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    types = [
        TensorType(DType.float32, ["tokens", 4], cpu),
        TensorType(DType.int32, ["logit_rows"], cpu),
        TensorType(DType.float32, ["logit_rows", _SHARD_VOCAB], cpu),
        TensorType(DType.float32, ["logit_rows", _SHARD_VOCAB], cpu),
    ]
    with _graph_tensors(*types) as (shard, rows, vocab_0, vocab_1):
        h = Tensor.from_shard_values(
            [shard, shard], DeviceMapping(mesh, (Replicated(),))
        )
        sharded = Tensor.from_shard_values(
            [vocab_0, vocab_1], DeviceMapping(mesh, (Sharded(1),))
        )

        def project(_rows: Tensor) -> Tensor:
            return sharded

        model = NonCallableMock(spec=Gemma3TextModel)
        model.tie_word_embeddings = False
        model.lm_head = project

        outputs = unified_tail(
            h,
            rows,
            TapRecorder(()),
            LogitsHead(
                norm=no_norm,
                project=partial(Gemma3TextModel._compute_logits, model),
            ),
        )

    assert not outputs.logits.is_distributed
    assert str(outputs.logits.shape[-1]) == str(2 * _SHARD_VOCAB)
