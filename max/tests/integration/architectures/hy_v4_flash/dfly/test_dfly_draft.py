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
from unittest.mock import NonCallableMock

import max.pipelines.architectures.hf_config_shims  # noqa: F401
import numpy as np
import pytest
from max import functional as F
from max import tree
from max.driver import CPU, Buffer
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.graph.type import Shape
from max.graph.weights import WeightData, Weights
from max.nn.kv_cache import KVCacheParams, MultiKVCacheParams
from max.nn.legacy.graph_groups import StaticBuffers
from max.nn.outputs import ReturnHiddenStates, ReturnLogits
from max.pipelines.architectures import register_all_models
from max.pipelines.architectures.hy_v4_flash import dfly_spec_adapters
from max.pipelines.architectures.hy_v4_flash.dfly import (
    DSA_LATENT,
    HYV4FlashDFly,
    HYV4FlashDFlyConfig,
    configure_dfly_draft,
    dfly_draft_width,
)
from max.pipelines.architectures.hy_v4_flash.engram_init import table_name
from max.pipelines.architectures.hy_v4_flash.model_config import (
    HYV4FlashConfig,
)
from max.pipelines.architectures.hy_v4_flash.weight_adapters import (
    hy_v4_flash_dfly_weight_rules,
)
from max.pipelines.lib import (
    KVCacheConfig,
    MAXModelConfig,
    MemoryPlan,
    PipelineConfig,
)
from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    spec_decode_architecture,
)
from max.pipelines.lib.registration_runtime import ConstantInputs
from max.pipelines.lib.registry import PIPELINE_REGISTRY
from max.pipelines.lib.weight_transform import WeightTransform
from max.pipelines.speculative import SpeculativeConfig
from max.tensor import default_device
from transformers import AutoConfig, PretrainedConfig

TESTDATA = Path(__file__).parent / "testdata"
PUBLISHED_CONFIG = Path(__file__).parents[1] / "testdata" / "config.json"

_TARGET_WEIGHTS = [
    "model.embed_tokens.weight",
    "model.layers.25.self_attn.q_a_proj.weight",
    "model.norm.weight",
    "lm_head.weight",
    "vit.layers.0.input_layernorm.weight",
]
"""Names the drafter's rules must drop: the target's own weights."""

_TRAINED_DRAFTS = 5
"""The published checkpoint's ``speculative_config.num_speculative_tokens``."""


def _published() -> PretrainedConfig:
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
    return WeightTransform(hy_v4_flash_dfly_weight_rules(_published()))(weights)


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


def _speculative(num_draft_tokens: int | None) -> SpeculativeConfig:
    return SpeculativeConfig(
        speculative_method="dfly", num_speculative_tokens=num_draft_tokens
    )


def _load_context(
    huggingface_config: PretrainedConfig, num_draft_tokens: int
) -> ModelLoadContext:
    """A load context whose pipeline config holds only the fields
    ``configure_dfly_draft`` reads."""
    return ModelLoadContext(
        pipeline_config=NonCallableMock(
            spec=PipelineConfig,
            model=NonCallableMock(
                spec=MAXModelConfig, huggingface_config=huggingface_config
            ),
            speculative=_speculative(num_draft_tokens),
        ),
        weights=NonCallableMock(spec=Weights),
        adapter=None,
        memory_plan=MemoryPlan(
            planned_max_batch_size=1, footprint=0, planned_max_length=None
        ),
        return_logits=ReturnLogits.LAST_TOKEN,
        return_hidden_states=ReturnHiddenStates.NONE,
        kv_params=MultiKVCacheParams.from_params({DSA_LATENT: _target_leaf()}),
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


def test_the_target_pairs_with_the_drafter_its_checkpoint_ships() -> None:
    """The target names DFly as its checkpoint's draft, and spec decoding
    holds its wired registration: the drafter's weight rules and width, and
    the target layers its selections come from."""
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
    draft = PIPELINE_REGISTRY.retrieve_architecture("DFlyHYV4FlashDraftModel")
    assert draft is not None
    assert draft.weight_rules is hy_v4_flash_dfly_weight_rules
    assert draft.checkpoint_draft_width is dfly_draft_width
    registration = draft.draft
    assert registration is not None
    reads = registration.target_hidden_states(_speculative(None), _config())
    assert reads.mode == ReturnHiddenStates.SELECTED_LAYERS
    assert reads.layer_ids == _config().target_index_layers


def test_configure_narrows_the_published_block_to_the_served_width() -> None:
    """The block runs at the served width, and the sparse row holds the
    target's top-k and that block, rounded to the kernel's tile."""
    config = configure_dfly_draft(_load_context(_published(), 3), _adapted())
    assert config.block_size == 4
    assert config.selection_width == 2176


def test_configure_refuses_a_checkpoint_the_graph_does_not_bake() -> None:
    """A diverging ``dfly_*`` key or target top-k fails the load rather than
    serving a drafter trained for another graph."""
    published = _published()
    published.dfly_mtp_fusion = "slot1"
    with pytest.raises(ValueError, match="dfly_mtp_fusion"):
        configure_dfly_draft(
            _load_context(published, _TRAINED_DRAFTS), _adapted()
        )

    published = _published()
    published.dfly_target_index_topk = 1024
    with pytest.raises(ValueError, match="dfly_target_index_topk"):
        configure_dfly_draft(
            _load_context(published, _TRAINED_DRAFTS), _adapted()
        )


def test_the_draft_width_defaults_to_the_trained_block() -> None:
    """An omitted width runs the block the checkpoint trained, and a wider
    request fails instead of reading past it."""
    assert (
        dfly_draft_width(_speculative(None), _published(), None)
        == _TRAINED_DRAFTS
    )
    with pytest.raises(ValueError, match="block holds"):
        dfly_draft_width(_speculative(_TRAINED_DRAFTS + 1), _published(), None)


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
    named = tree.paths(dfly_spec_adapters.trailing_input_tree(config))
    tables = len(_published().text_config.engram_layer_ids)
    assert list(named) == [
        "state.lookback_tokens",
        *(f"constants.{table_name(ordinal)}" for ordinal in range(tables)),
    ]
