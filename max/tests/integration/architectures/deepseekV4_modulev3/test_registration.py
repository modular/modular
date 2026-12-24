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
"""The registered DeepSeek-V4 decoder's ABI and its named input tree.

The decoder registers by role, so an exported graph names its inputs and
engine-executor serves the artifact. The checks mirror what
``artifact_route.py`` refuses at boot: a named input tree, and the
weight rules naming the target checkpoint's weights for the decoder.
"""

from __future__ import annotations

import os
import tempfile
from collections import OrderedDict
from pathlib import Path
from unittest.mock import NonCallableMock

import numpy as np
from max.driver import Buffer, DeviceSpec
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.graph.type import Shape
from max.graph.value import BufferValue
from max.graph.weights import WeightData, WeightsFormat
from max.nn.kv_cache import (
    KVCacheParamInterface,
    KVCacheParams,
    MultiKVCacheParams,
)
from max.pipelines.architectures.deepseekV4_modulev3.arch import (
    deepseekV4_modulev3_arch,
)
from max.pipelines.architectures.deepseekV4_modulev3.deepseekV4 import (
    DeepseekV4,
)
from max.pipelines.architectures.deepseekV4_modulev3.model_config import (
    DeepseekV4Config,
)
from max.pipelines.architectures.deepseekV4_modulev3.registration import (
    RegisteredDeepseekV4Config,
    RegisteredDeepseekV4Decoder,
)
from max.pipelines.lib import (
    GraphRole,
    KVCacheConfig,
    MAXModelConfig,
    ModelManifest,
    PipelineConfig,
    WeightTransform,
)
from max.pipelines.lib.interfaces.arch_config import ModelOutputConfig
from max.pipelines.lib.module_registration import decoder_input_types
from max.pipelines.lib.output_tail import LogitRowsArg, TailOutputs
from max.pipelines.lib.role_contracts import RowDecoderInputs
from max.tensor import Tensor
from transformers import PreTrainedConfig


def _hf_config() -> PreTrainedConfig:
    return PreTrainedConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=1,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        tie_word_embeddings=False,
        attention_bias=False,
        attention_dropout=0.0,
        head_dim=512,
        qk_rope_head_dim=64,
        q_lora_rank=128,
        o_lora_rank=128,
        o_groups=8,
        sliding_window=128,
        compress_ratios=[4, 128],
        compress_rope_theta=160000.0,
        index_head_dim=128,
        index_n_heads=8,
        index_topk=8,
        moe_intermediate_size=64,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        routed_scaling_factor=1.5,
        scoring_func="sqrtsoftplus",
        norm_topk_prob=True,
        swiglu_limit=10.0,
        expert_dtype="fp4",
        num_hash_layers=0,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        dspark_block_size=5,
        dspark_noise_token_id=128799,
        dspark_target_layer_ids=[],
        dspark_markov_rank=256,
        max_position_embeddings=1024,
        rope_theta=10000.0,
        rope_scaling=None,
        rope_interleave=True,
        quantization_config={
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "scale_fmt": "ue8m0",
            "weight_block_size": [128, 128],
        },
    )


_WEIGHTS_DIR = tempfile.TemporaryDirectory()
"""Holds the weights files; cleaned up when the module tears down."""


def _pipeline_config(artifact_export: bool) -> PipelineConfig:
    # A local weights file keeps the encoding resolver off the HF hub; it
    # outlives this call and the directory cleans up at exit.
    fd, weights = tempfile.mkstemp(suffix=".safetensors", dir=_WEIGHTS_DIR.name)
    os.close(fd)
    model = MAXModelConfig(
        quantization_encoding="float8_e4m3fn",
        device_specs=[DeviceSpec.cpu()],
        weight_path=[Path(weights)],
    )
    model._huggingface_config = _hf_config()
    return PipelineConfig(
        models=ModelManifest({"main": model}),
        artifact_export=artifact_export,
    )


def _kv_params(devices: list[DeviceRef]) -> KVCacheParamInterface:
    return DeepseekV4Config.construct_kv_params(
        _hf_config(),
        _pipeline_config(artifact_export=False),
        devices,
        KVCacheConfig(kv_cache_page_size=128),
        DType.bfloat16,
    )


def _weight(name: str, dtype: DType) -> WeightData:
    """A one-element checkpoint tensor of ``dtype``."""
    # bf16 has no numpy dtype, so the bytes come in as uint8 and are viewed.
    array = np.zeros(dtype.size_in_bytes, dtype=np.uint8)
    buffer = Buffer.from_numpy(array).view(dtype)
    return WeightData(buffer, name, dtype, Shape(buffer.shape))


def _config(artifact_export: bool = False) -> RegisteredDeepseekV4Config:
    return RegisteredDeepseekV4Config(
        dtype=DType.bfloat16,
        kv_params=NonCallableMock(),
        devices=[DeviceRef.CPU()],
        max_seq_len=128,
        num_hidden_layers=2,
        compress_ratios=[4, 128],
        # The compressed layers take the Yarn path, which reads these.
        rope_scaling={
            "factor": 16.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "original_max_position_embeddings": 65536,
        },
        quantization_encoding="float8_e4m3fn",
        raw_checkpoint_weights=artifact_export,
        pipeline_config=_pipeline_config(artifact_export),
    )


def test_the_registered_decoder_keeps_the_modulev3_graph_name() -> None:
    assert RegisteredDeepseekV4Decoder.graph_name == "DeepseekV4Model"


def test_forward_rebuilds_the_positional_call_from_decoder_inputs() -> None:
    """The role tree reaches the trunk's positional call unchanged."""
    calls: list[tuple[LogitRowsArg, ...]] = []

    class Trunk(DeepseekV4):
        def forward(
            self,
            tokens: Tensor,
            logit_rows: LogitRowsArg,
            input_row_offsets: Tensor,
            *rest: Tensor,
        ) -> TailOutputs:
            calls.append((tokens, logit_rows, input_row_offsets, *rest))
            return NonCallableMock()

    class Decoder(RegisteredDeepseekV4Decoder, Trunk):
        pass

    swa = TensorType(DType.bfloat16, ["total_seq_len"], DeviceRef.GPU(0))
    state = TensorType(DType.bfloat16, ["batch_size"], DeviceRef.GPU(0))
    kv = OrderedDict([("swa", [swa]), ("state", [state])])
    inputs = RowDecoderInputs[Tensor, BufferValue](
        tokens=Tensor.zeros([1], dtype=DType.int64),
        logit_rows=Tensor.zeros([2], dtype=DType.int32),
        input_row_offsets=Tensor.zeros([1], dtype=DType.uint32),
        kv=kv,
    )
    decoder = object.__new__(Decoder)
    decoder.forward(inputs)
    # Written out, not re-derived: the leaves must arrive in declared order.
    assert calls == [
        (
            inputs.tokens,
            inputs.logit_rows,
            inputs.input_row_offsets,
            swa,
            state,
        )
    ]


def test_the_decoder_records_a_named_input_tree() -> None:
    """The graph's one argument is the kinded role tree, in its order."""
    devices = [DeviceRef.GPU(0), DeviceRef.GPU(1)]
    types = decoder_input_types(
        _kv_params(devices),
        devices[0],
        logit_rows=True,
        input_layout=RegisteredDeepseekV4Decoder.input_layout,
    )
    assert list(types) == [
        "tokens",
        "logit_rows",
        "input_row_offsets",
        "kv",
    ]
    assert isinstance(types["tokens"], TensorType)
    assert isinstance(types["logit_rows"], TensorType)
    assert isinstance(types["input_row_offsets"], TensorType)
    # Seven cache groups: the window, three zones and three state caches.
    assert len(types["kv"]) == 7


def test_paged_leaves_declare_a_stride_alignment() -> None:
    """Every paged leaf records the alignment the pool may pad its stride to.

    The registry derive computes ``lcm(row_bytes, 16)`` per leaf; the
    artifact route reads only this record, so a leaf without one plans
    packed pages and pins a huge block per leaf.
    """
    params = _kv_params([DeviceRef.CPU()])
    assert isinstance(params, MultiKVCacheParams)
    alignments: dict[str, int] = {}
    for key, child in params.children.items():
        assert isinstance(child, KVCacheParams)
        alignment = child.stride_alignment
        assert alignment is not None, f"leaf {key} declares no alignment"
        assert alignment % child.row_bytes == 0, key
        assert alignment % 16 == 0, key
        alignments[key] = alignment
    # The values the registry derive gives for a bf16, a float32 state and
    # an index leaf.
    assert alignments["swa"] == 1024
    assert alignments["c4a_state"] == 4096
    assert alignments["idx_c4a"] == 256


def test_the_arch_serves_the_artifact_through_the_weight_rules() -> None:
    arch = deepseekV4_modulev3_arch
    assert arch.modules == {GraphRole.DECODER: RegisteredDeepseekV4Decoder}
    assert arch.use_weight_rules
    assert arch.weight_rules_for_artifacts_only
    assert arch.weight_rules is not None
    # Serving and bare MEF exports keep the converter.
    assert set(arch.weight_adapters) == {WeightsFormat.safetensors}
    assert arch.required_arguments == {}
    assert not arch.prefix_caching_in_artifacts
    # The rules rename the decoder's checkpoint scale sibling and drop
    # the draft stage's tensors.
    transform = WeightTransform(
        arch.weight_rules(PreTrainedConfig(quantization_config={}))
    )
    adapted = transform.apply_data(
        {
            "layers.0.ffn.experts.0.w1.scale": _weight(
                "layers.0.ffn.experts.0.w1.scale", DType.float32
            ),
            "mtp.0.x": _weight("mtp.0.x", DType.bfloat16),
        }
    )
    assert list(adapted) == ["layers.0.ffn.experts.0.w1.weight_scale"]


def test_the_arch_names_its_format_spec() -> None:
    """``max export`` copies the package's tool-call and reasoning document,
    which ``formatspec`` also ships as ``deepseek_v4``."""
    spec = deepseekV4_modulev3_arch.format_spec
    assert isinstance(spec, Path)
    assert spec.name == "formatspec.json"
    assert spec.is_file()


def test_only_an_artifact_export_loads_raw_checkpoint_weights() -> None:
    """``initialize`` reads the export mode the rules path keys on."""
    for artifact_export, expected in [(True, True), (False, False)]:
        config = RegisteredDeepseekV4Config.initialize(
            _pipeline_config(artifact_export),
            max_seq_len=128,
        )
        assert config.raw_checkpoint_weights is expected


def test_finalize_completes_the_config_from_the_state_dict() -> None:
    config = _config(artifact_export=True)
    state_dict = {
        "norm.weight": _weight("norm.weight", DType.float32),
        "embed.weight": _weight("embed.weight", DType.bfloat16),
    }
    finalized = config.finalize(_hf_config(), state_dict, ModelOutputConfig())
    assert finalized.norm_dtype == DType.float32
    assert finalized.quant_config is not None
    assert finalized.dtype == DType.bfloat16
