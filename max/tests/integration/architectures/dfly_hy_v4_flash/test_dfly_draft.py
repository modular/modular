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
"""Checks the DFly drafter against the published Hy4-flash checkpoint.

``testdata/dfly_weights.json`` lists the checkpoint's ``model.dfly_layers.*``
tensors with the dtypes and shapes its shard headers declare. Nothing here
compiles a graph.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import NonCallableMock

import max.pipelines.architectures.hf_config_shims  # noqa: F401
import numpy as np
from max import functional as F
from max import tree
from max.driver import CPU, Buffer
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.graph.type import Shape
from max.graph.weights import WeightData
from max.nn.kv_cache import KVCacheParams
from max.nn.legacy.graph_groups import StaticBuffers
from max.pipelines.architectures import register_all_models
from max.pipelines.architectures.dfly_hy_v4_flash import (
    HYV4FlashDFly,
    HYV4FlashDFlyConfig,
    spec_adapters,
)
from max.pipelines.architectures.dfly_hy_v4_flash.weight_adapters import (
    dfly_weight_rules,
)
from max.pipelines.architectures.hy_v4_flash.engram_init import table_name
from max.pipelines.architectures.hy_v4_flash.model_config import (
    HYV4FlashConfig,
)
from max.pipelines.lib import KVCacheConfig
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    spec_decode_architecture,
)
from max.pipelines.lib.registration_runtime import ConstantInputs
from max.pipelines.lib.registry import PIPELINE_REGISTRY
from max.pipelines.lib.weight_transform import WeightTransform
from max.tensor import default_device
from transformers import AutoConfig

TESTDATA = Path(__file__).parent / "testdata"
PUBLISHED_CONFIG = (
    Path(__file__).parents[1] / "hy_v4_flash" / "testdata" / "config.json"
)

_TARGET_WEIGHTS = [
    "model.embed_tokens.weight",
    "model.layers.25.self_attn.q_a_proj.weight",
    "model.norm.weight",
    "lm_head.weight",
    "vit.layers.0.input_layernorm.weight",
]
"""Names the drafter's rules must drop: the target's own weights."""


def _published() -> Any:
    return AutoConfig.from_pretrained(str(PUBLISHED_CONFIG))


def _checkpoint() -> dict[str, tuple[DType, tuple[int, ...]]]:
    listed = json.loads((TESTDATA / "dfly_weights.json").read_text())
    assert {dtype for dtype, _ in listed.values()} == {"BF16"}
    return {
        name: (DType.bfloat16, tuple(shape))
        for name, (_, shape) in listed.items()
    }


def _adapted() -> dict[str, WeightData]:
    """The drafter's weights as its rules name them, with their shapes."""
    buffer = Buffer.from_numpy(np.zeros(1, dtype=np.uint16)).view(
        DType.bfloat16
    )
    weights = {}
    shapes = {
        **_checkpoint(),
        **{n: (DType.bfloat16, (1,)) for n in _TARGET_WEIGHTS},
    }
    for name, (dtype, shape) in shapes.items():
        weight = NonCallableMock()
        weight.data.return_value = WeightData(buffer, name, dtype, Shape(shape))
        weights[name] = weight
    return WeightTransform(dfly_weight_rules(_published()))(weights)


def _target_leaf() -> KVCacheParams:
    text = _published().text_config
    return KVCacheConfig().to_params(
        dtype=DType.bfloat16,
        n_kv_heads=1,
        head_dim=text.kv_lora_rank + text.qk_rope_head_dim,
        num_layers=text.layer_types.count("deepseek_sparse_attention"),
        devices=[DeviceRef.CPU()],
        is_mla=True,
        num_q_heads=text.num_attention_heads,
    )


def _config() -> HYV4FlashDFlyConfig:
    return HYV4FlashDFlyConfig.from_checkpoint(
        _published(), _adapted(), _target_leaf()
    )


def test_the_rules_name_each_draft_weight_as_the_module_does() -> None:
    """Every kept checkpoint tensor is a module parameter of its dtype and
    shape, and the module has no other parameter."""
    adapted = {
        name: (data.dtype, tuple(int(d) for d in data.shape))
        for name, data in _adapted().items()
    }
    with F.lazy(), default_device(CPU()):
        module = HYV4FlashDFly(_config())
    declared = {
        name: (tensor.dtype, tuple(int(d) for d in tensor.shape))
        for name, tensor in module.parameters
    }
    assert declared == adapted


def test_the_rules_drop_the_confidence_head_and_the_targets_weights() -> None:
    sources = {data.name for data in _adapted().values()}
    assert not any("confidence_head" in name for name in sources)
    assert not sources & set(_TARGET_WEIGHTS)


def test_the_target_pairs_with_the_drafter_its_checkpoint_ships() -> None:
    """The target names DFly as its checkpoint's draft, and spec decoding
    holds its call, so the method builds the fused graph."""
    register_all_models()
    target = PIPELINE_REGISTRY.retrieve_architecture(
        "HYV4FlashForConditionalGeneration", prefer_module_v3=True
    )
    assert target is not None
    arch = spec_decode_architecture(
        "HYV4FlashForConditionalGeneration",
        "dfly",
        None,
        prefer_module_v3=True,
    )
    assert arch is not None
    assert arch.name == "HYV4FlashForConditionalGeneration_ModuleV3+dfly"


def _target_config() -> NonCallableMock:
    """The target config fields the trailing inputs read, with one small
    Engram table per Engram layer of the published config."""
    text = _published().text_config
    tables = StaticBuffers(
        **{
            table_name(ordinal): TensorType(
                DType.bfloat16, [2, 4], device=DeviceRef.CPU()
            )
            for ordinal in range(len(text.engram_layer_ids))
        }
    )
    buffers = tree.map(
        lambda t: Buffer(t.dtype, [int(d) for d in t.shape], CPU()), tables
    )
    return NonCallableMock(
        spec=HYV4FlashConfig,
        devices=[DeviceRef.CPU()],
        engram_max_ngram_size=text.engram_max_ngram_size,
        static_constants=ConstantInputs(tables, buffers),
    )


def test_the_trailing_inputs_name_the_lookback_then_each_table() -> None:
    """An export binds the trailing inputs by these names, which must come
    in the order of the batch's buffers: the lookback, then each table."""
    config = _target_config()
    named = tree.paths(spec_adapters.trailing_input_tree(config))
    tables = len(_published().text_config.engram_layer_ids)
    assert list(named) == [
        "state.lookback_tokens",
        *(f"constants.{table_name(ordinal)}" for ordinal in range(tables)),
    ]
