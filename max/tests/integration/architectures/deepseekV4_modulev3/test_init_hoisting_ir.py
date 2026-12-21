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
"""The artifact's weight stacks and casts sit in `$init`, not `$exec`.

The rules path declares the checkpoint's tensors as stored, so the data
changes the old converter made run as graph ops: the expert stacks, the
projection concats and the e8m0-to-f32 scale casts. Only weights feed
them, so exec-invariant code motion must hoist every one into the model's
`$init` callable; a stack left in `$exec` would rerun per decode step.

The check stages the registered decoder at a two-layer cut of the L8
fixture's shape on two virtual sm_100a devices, compiles, and reads the
post-EICM `.mgp.mlir` dump: no weight buffer is created in `$exec`; the
concat and cast kernels appear in `$init`. Graph staging and compile
only; no GPU, no execution.
"""

from __future__ import annotations

import re
from pathlib import Path

from max import functional as F
from max.driver import (
    CPU,
    Accelerator,
    Buffer,
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)

set_virtual_device_api("cuda")
set_virtual_device_target_arch("sm_100a")
set_virtual_device_count(2)

from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef
from max.nn.outputs import LogitRows
from max.nn.quant_config import QuantConfig
from max.pipelines.architectures.deepseekV4_modulev3.model_config import (
    DeepseekV4Config,
)
from max.pipelines.architectures.deepseekV4_modulev3.registration import (
    RegisteredDeepseekV4Decoder,
)
from max.pipelines.lib import (
    KVCacheConfig,
    MAXModelConfig,
    ModelManifest,
    PipelineConfig,
)
from max.pipelines.lib.module_registration import (
    _DecoderGraph,
    construct_module,
    decoder_input_types,
)
from max.tensor import default_device
from max.tensor.sharding import DeviceMesh
from test_common.mef_callables import mef_callable_bodies
from transformers.configuration_utils import PretrainedConfig

NUM_DEVICES = 2
# Two layers keep every rules-path op kind live: the attention and expert
# stacks in both, the compressor concat in the ratio-4 layer.
_LAYERS = 2
_EXPERTS = 64
_HIDDEN = 4096
_HEAD_DIM = 512
_Q_LORA = 1024
_INTER = 2048
_BLOCK = 128
_MAX_SEQ_LEN = 128

_QUANT_CONFIG = QuantConfig.blockscaled_fp8(
    mlp_quantized_layers=range(_LAYERS),
    attn_quantized_layers=range(_LAYERS),
    block_size=_BLOCK,
)


def _hf_config() -> PretrainedConfig:
    """The fixture's shape: 2 layers, 64 experts, full widths."""
    return PretrainedConfig(
        vocab_size=129280,
        hidden_size=_HIDDEN,
        num_hidden_layers=_LAYERS,
        num_attention_heads=64,
        num_key_value_heads=1,
        head_dim=_HEAD_DIM,
        qk_rope_head_dim=64,
        q_lora_rank=_Q_LORA,
        o_lora_rank=1024,
        o_groups=8,
        sliding_window=128,
        compress_ratios=[0, 4],
        index_head_dim=128,
        index_n_heads=64,
        index_topk=512,
        moe_intermediate_size=_INTER,
        n_routed_experts=_EXPERTS,
        num_experts_per_tok=6,
        expert_dtype="fp4",
        num_hash_layers=1,
        hc_mult=4,
        dspark_target_layer_ids=[],
        max_position_embeddings=1024,
        # The compressed layer takes the Yarn path, which reads these.
        rope_scaling={
            "factor": 16.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "original_max_position_embeddings": 65536,
        },
        quantization_config={
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "scale_fmt": "ue8m0",
            "weight_block_size": [_BLOCK, _BLOCK],
        },
    )


def _config(hf: PretrainedConfig, devices: list[DeviceRef]) -> DeepseekV4Config:
    kv_params = DeepseekV4Config.construct_kv_params(
        hf,
        _pipeline_config(),
        devices,
        KVCacheConfig(kv_cache_page_size=_BLOCK),
        DType.bfloat16,
    )
    return DeepseekV4Config(
        dtype=DType.bfloat16,
        kv_params=kv_params,
        devices=devices,
        max_seq_len=_MAX_SEQ_LEN,
        num_hidden_layers=_LAYERS,
        compress_ratios=list(hf.compress_ratios),
        rope_scaling=hf.rope_scaling,
        quantization_encoding="float8_e4m3fn",
        raw_checkpoint_weights=True,
        quant_config=_QUANT_CONFIG,
        n_routed_experts=_EXPERTS,
    )


def _pipeline_config() -> PipelineConfig:
    # construct_kv_params reads only speculative off the pipeline config.
    return PipelineConfig.model_construct(
        models=ModelManifest({"main": MAXModelConfig()}),
    )


def _device_mesh() -> DeviceMesh:
    return DeviceMesh(
        tuple(Accelerator(i) for i in range(NUM_DEVICES)),
        (NUM_DEVICES,),
        ("tp",),
    )


def test_the_weight_stacks_and_casts_run_in_init(tmp_path: Path) -> None:
    """No weight buffer is created in `$exec`; the concat and cast
    kernels appear in `$init`.

    Call chain: this test -> construct_module -> RegisteredDeepseekV4Decoder
    -> DeepseekV4.__init__ with `raw_checkpoint_weights=True`, so the
    `StoredExperts` leaves, `ConcatenatedFp8Linear` and
    `ConcatenatedCompressorProjections` all declare stored tensors ->
    `_DecoderGraph.stage` traces `forward`, whose rules-path branches build
    the stacks and casts -> the compile's EICM pass hoists them. The
    deciding asserts: no `mgp.buffer.constant.external` in `$exec`, and
    `mo.concat` and `mo.cast` kernel summaries in `$init`.
    """
    hf = _hf_config()
    devices = [DeviceRef.GPU(i) for i in range(NUM_DEVICES)]
    config = _config(hf, devices)
    mesh = _device_mesh()
    with F.lazy(), default_device(mesh):
        decoder = construct_module(RegisteredDeepseekV4Decoder, config, mesh)

    # The values are never read, so every weight of one shape and dtype
    # shares a single zero buffer.
    zeros: dict[tuple[tuple[int, ...], DType], Buffer] = {}
    weights: dict[str, Buffer] = {}
    for name, parameter in decoder.parameters:
        shape = tuple(int(dim) for dim in parameter.shape)
        key = (shape, parameter.dtype)
        if key not in zeros:
            zeros[key] = Buffer.zeros(list(shape), parameter.dtype)
        weights[name] = zeros[key]

    staged, registry = _DecoderGraph(
        decoder, derived_rows=LogitRows.LAST
    ).stage(
        decoder_input_types(
            config.kv_params,
            config.devices[0],
            derived_rows=LogitRows.LAST,
            input_layout=RegisteredDeepseekV4Decoder.input_layout,
        ),
        weights=weights,
        name=RegisteredDeepseekV4Decoder.graph_name,
    )

    session = InferenceSession(devices=[CPU(), *mesh.devices])
    session.debug.ir_output_dir = str(tmp_path)
    session.load(staged.graph, weights_registry=registry)
    chunks = mef_callable_bodies(tmp_path)

    # An unhoisted weight keeps its external constant and transform kernel
    # in `$exec`; hoisted, `$exec` reads the buffer back from the cache.
    assert "mgp.buffer.constant.external" not in chunks["$exec"], (
        "a weight buffer is created in every execution, so its stack or "
        "cast was not hoisted into init"
    )
    init_summaries = re.findall(r'dSummary = "([^"]*)"', chunks["$init"])
    assert any("mo.concat" in s for s in init_summaries), (
        "the expert or projection concats are no longer hoisted into init"
    )
    assert any("mo.cast" in s for s in init_summaries), (
        "the e8m0 scale casts are no longer hoisted into init"
    )


if __name__ == "__main__":
    raise SystemExit("run via bazel or pytest")
