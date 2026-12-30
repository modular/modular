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
"""Where GLM-5.3-Flash cuts into pipeline stages, and what each stage caches."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache import (
    KVCacheParams,
    MultiKVCacheParams,
    RecurrentStateParams,
)
from max.pipelines.architectures.glm5_next.batch_processor import (
    Glm5NextBatchProcessor,
)
from max.pipelines.architectures.glm5_next.hybrid_layout import (
    LINEAR_ATTENTION,
    SPARSE_ATTENTION,
    stage_layer_types,
    stage_slots,
)
from max.pipelines.architectures.glm5_next.model_config import Glm5NextConfig
from max.pipelines.architectures.glm5_next.modules import Glm5NextDecoder
from max.pipelines.architectures.glm5_next.state_cache import (
    CONV_LEAF_ID,
    RECURRENT_LEAF_ID,
    TAIL_RING_LEAF_ID,
    VERIFY_RING_LEAF_ID,
)
from max.pipelines.architectures.glm5_next.vision.tower import (
    Glm5NextVisionEncoder,
)
from max.pipelines.lib import KVCacheConfig
from max.pipelines.lib.graph_specs import GraphRole
from max.pipelines.lib.module_registration import (
    device_mesh,
    supports_pipeline_stages,
)
from max.pipelines.lib.pipeline_parallel import (
    PipelinedModel,
    pipeline_stages,
    split_layers,
)
from max.pipelines.lib.pipeline_stage import PipelineStage
from max.pipelines.lib.registration_graph_api import registered_pipeline_model
from max.pipelines.modeling.types import PipelineTask
from max.pipelines.speculative import spec_adapters

NUM_LAYERS = 45
"""GLM-5.3-Flash: 34 KDA layers and 11 sparse-MLA layers, one every fourth
layer from layer 3, plus the MTP layer the checkpoint ships."""


def _flash() -> Any:
    """GLM-5.3-Flash's text config, as far as the cache tree reads it."""
    return SimpleNamespace(
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=64,
        kv_lora_rank=512,
        qk_rope_head_dim=0,
        index_topk=2048,
        index_head_dim=128,
        index_kpool=4,
        index_kpool_always_select_tail=True,
        num_nextn_predict_layers=1,
        linear_attn_config={
            "num_heads": 64,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
        },
    )


def _schedule() -> list[str]:
    return [
        SPARSE_ATTENTION if i % 4 == 3 else LINEAR_ATTENTION
        for i in range(NUM_LAYERS)
    ]


def _stage(index: int, sizes: list[int]) -> PipelineStage:
    return pipeline_stages(sizes)[index]


def _kv_params(
    stage: PipelineStage | None, *, mtp: bool = False
) -> tuple[KVCacheParams, KVCacheParams, dict[str, Any]]:
    """Returns a stage's latent and indexer params and its state regions by
    leaf."""
    pipeline_config: Any = SimpleNamespace(
        model=SimpleNamespace(data_parallel_degree=1, pipeline_stage=stage),
        draft_model=None,
        speculative=(
            SimpleNamespace(
                speculative_method="mtp",
                num_speculative_tokens=5,
                draft_width=5,
            )
            if mtp
            else None
        ),
    )
    params = Glm5NextConfig.construct_kv_params(
        huggingface_config=_flash(),
        pipeline_config=pipeline_config,
        devices=[DeviceRef.CPU()],
        kv_cache_config=KVCacheConfig(),
        cache_dtype=DType.bfloat16,
    )
    assert isinstance(params, MultiKVCacheParams)
    mla, indexer = params.children["mla"], params.children["indexer"]
    state = params.children["state"]
    assert isinstance(mla, KVCacheParams)
    assert isinstance(indexer, KVCacheParams)
    assert isinstance(state, RecurrentStateParams)
    return mla, indexer, {region.leaf_id: region for region in state.regions}


def _cached_layers(
    stage: PipelineStage | None, *, mtp: bool = False
) -> tuple[int, int, int, int]:
    """Returns the latent, indexer, KDA and tail-ring layer counts a stage's
    caches hold."""
    mla, indexer, by_leaf = _kv_params(stage, mtp=mtp)
    return (
        mla.num_layers,
        indexer.num_layers,
        by_leaf[CONV_LEAF_ID].num_layers,
        by_leaf[TAIL_RING_LEAF_ID].num_layers,
    )


def _held_layers(
    stage: PipelineStage | None, *, mtp: bool = False
) -> tuple[int | None, ...]:
    """Returns the latent, indexer, KDA conv, KDA state and tail-ring layers
    a stage's slots hold."""
    mla, indexer, by_leaf = _kv_params(stage, mtp=mtp)
    return (
        mla.held_layers,
        indexer.held_layers,
        by_leaf[CONV_LEAF_ID].held_layers,
        by_leaf[RECURRENT_LEAF_ID].held_layers,
        by_leaf[TAIL_RING_LEAF_ID].held_layers,
    )


def test_pp8_splits_the_layers_evenly() -> None:
    """Every layer's state and caches are its own, so no cut is forbidden."""
    spec = Glm5NextConfig.construct_partition_spec(_flash())
    assert spec.num_layers == NUM_LAYERS
    assert split_layers(spec, 8) == [6, 6, 6, 6, 6, 5, 5, 5]
    assert split_layers(spec, 2, [3, 42]) == [3, 42]


def test_pipeline_stages_carry_the_partition() -> None:
    stages = pipeline_stages([6, 6, 6, 6, 6, 5, 5, 5])
    assert stages[3].partition == (6, 6, 6, 6, 6, 5, 5, 5)
    assert stages[3].stage_ranges[3] == range(18, 24)
    assert stage_layer_types(_schedule(), stages[7]) == [
        LINEAR_ATTENTION,
        LINEAR_ATTENTION,
        LINEAR_ATTENTION,
        SPARSE_ATTENTION,
        LINEAR_ATTENTION,
    ]
    with pytest.raises(ValueError, match="whole partition"):
        _ = PipelineStage(1, 2, range(3, 45)).stage_ranges


def test_every_stage_holds_the_widest_stages_slots() -> None:
    """Stages share one KV pool, so each holds the widest stage's slot count
    per leaf: the even PP8 cut's 6-layer stages hold two sparse layers and
    five KDA layers, and the 5-layer stages pad up to them."""
    sizes = [6, 6, 6, 6, 6, 5, 5, 5]
    schedule = _schedule()
    assert stage_slots(schedule, SPARSE_ATTENTION, _stage(0, sizes)) == 2
    assert stage_slots(schedule, LINEAR_ATTENTION, _stage(0, sizes)) == 5
    assert stage_slots(schedule, LINEAR_ATTENTION, _stage(7, sizes)) == 5
    assert stage_slots(schedule, SPARSE_ATTENTION, None) == 11
    assert stage_slots(schedule, LINEAR_ATTENTION, None) == 34
    assert _cached_layers(_stage(5, sizes)) == (2, 2, 5, 2)
    assert _cached_layers(None) == (11, 11, 34, 11)
    assert _cached_layers(PipelineStage(0, 1, range(NUM_LAYERS))) == (
        11,
        11,
        34,
        11,
    )


def test_the_mtp_layer_pads_every_stages_sparse_slots() -> None:
    """The last stage's MTP layer takes one more sparse slot, which every
    stage then holds: with [3, 42] the last stage has 11 sparse layers and
    the MTP layer, so both stages hold 12 latent, indexer and tail slots,
    and the last stage's 31 KDA layers set every stage's KDA slots."""
    assert _cached_layers(_stage(1, [3, 42]), mtp=True) == (12, 12, 31, 12)
    assert _cached_layers(_stage(0, [3, 42]), mtp=True) == (12, 12, 31, 12)
    assert _cached_layers(None, mtp=True) == (12, 12, 34, 12)
    sizes = [6, 6, 6, 6, 6, 5, 5, 5]
    assert _cached_layers(_stage(7, sizes), mtp=True) == (2, 2, 5, 2)
    assert _cached_layers(_stage(0, sizes), mtp=True) == (2, 2, 5, 2)
    # An export builds the stages before the last without the speculative
    # config; the partition's draft slot pads them the same.
    padded = pipeline_stages([3, 42], draft_slots=1)
    assert _cached_layers(padded[0]) == (12, 12, 31, 12)
    assert _cached_layers(padded[1], mtp=True) == (12, 12, 31, 12)
    assert _cached_layers(pipeline_stages([3, 42])[0]) == (11, 11, 31, 11)


def test_a_stage_records_the_slots_its_own_layers_hold() -> None:
    """Slots pad to the widest stage's, so a hand-off to a whole decoder maps
    the layers each stage records: the deployed PP8 cut's sparse and KDA
    layers, and the MTP layer after the last stage's sparse layers. The
    stages' counts sum to the whole decoder's 12 sparse and 34 KDA layers."""
    sizes = [6, 6, 6, 6, 6, 6, 5, 4]
    held = [
        _held_layers(_stage(i, sizes), mtp=i == len(sizes) - 1)
        for i in range(len(sizes))
    ]
    assert held[0] == (1, 1, 5, 5, 1)
    assert held[1] == (2, 2, 4, 4, 2)
    assert held[6] == (1, 1, 4, 4, 1)
    assert held[7] == (2, 2, 3, 3, 2)
    sparse = [h[0] for h in held if h[0] is not None]
    kda = [h[2] for h in held if h[2] is not None]
    assert len(sparse) == len(kda) == len(sizes)
    assert sum(sparse) == 12
    assert sum(kda) == 34
    _, _, regions = _kv_params(_stage(7, sizes), mtp=True)
    assert regions[VERIFY_RING_LEAF_ID].held_layers is None
    assert _held_layers(None, mtp=True) == (None,) * 5


def test_a_stage_counts_its_layers_from_its_first() -> None:
    """A stage's KDA and sparse layers are the global ids it builds, and the
    MTP layer's cache slot is one past the stage's sparse layers."""
    config = _config(layer_ids=range(18, 24))
    assert config.kda_layers == (18, 20, 21, 22)
    assert config.sparse_attention_layers == (19, 23)
    whole = _config(layer_ids=None)
    assert len(whole.kda_layers) == 34
    assert len(whole.sparse_attention_layers) == 11


def test_a_stage_refuses_data_parallel_attention() -> None:
    with pytest.raises(ValueError, match="one attention replica"):
        _config(layer_ids=range(18, 24), data_parallel_degree=2)


def _config(*, layer_ids: range | None, data_parallel_degree: int = 1) -> Any:
    devices = [DeviceRef.CPU(), DeviceRef.CPU()]
    pipeline_config: Any = SimpleNamespace(
        model=SimpleNamespace(data_parallel_degree=1, pipeline_stage=None),
        speculative=None,
    )
    return Glm5NextConfig(
        dtype=DType.bfloat16,
        kv_params=Glm5NextConfig.construct_kv_params(
            huggingface_config=_flash(),
            pipeline_config=pipeline_config,
            devices=devices,
            kv_cache_config=KVCacheConfig(),
            cache_dtype=DType.bfloat16,
        ),
        devices=devices,
        data_parallel_degree=data_parallel_degree,
        layer_ids=layer_ids,
        num_hidden_layers=NUM_LAYERS,
        qk_rope_head_dim=0,
        layer_types=_schedule(),
        max_seq_len=4096,
    )


def test_the_registered_flash_decoder_builds_stages() -> None:
    assert supports_pipeline_stages(Glm5NextDecoder)
    model = registered_pipeline_model(
        PipelineTask.TEXT_GENERATION,
        Glm5NextConfig,
        (
            (GraphRole.DECODER, Glm5NextDecoder),
            (GraphRole.VISION, Glm5NextVisionEncoder),
        ),
        Glm5NextBatchProcessor,
    )
    assert issubclass(model, PipelinedModel)


def test_every_stage_declares_the_image_inputs() -> None:
    mesh = device_mesh([CPU()], 1)
    config: Any = SimpleNamespace(
        vision_config=SimpleNamespace(dtype=DType.bfloat16), hidden_size=4096
    )
    vision = Glm5NextDecoder.vision_input_types(config, mesh)
    assert vision is not None
    assert vision.embeddings.dtype == DType.bfloat16
    assert vision.embeddings.shape[-1] == 4096
    assert vision.scatter_indices.dtype == DType.int32
    text_only: Any = SimpleNamespace(vision_config=None, hidden_size=4096)
    assert Glm5NextDecoder.vision_input_types(text_only, mesh) is None


def test_the_mtp_layer_drafts_on_the_last_stage() -> None:
    assert spec_adapters.speculates_on_last_stage(
        "Glm5NextForConditionalGeneration_ModuleV3", "mtp"
    )
