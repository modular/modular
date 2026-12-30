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
"""Where GLM-5.3 cuts into pipeline stages, and what each stage caches."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache import KVCacheParams, MultiKVCacheParams
from max.pipelines.architectures.glm5_1_modulev3.glm5_1 import Glm5_1Decoder
from max.pipelines.architectures.glm5_1_modulev3.model_config import (
    Glm5_1Config,
    indexer_cache_layer_map,
    nextn_drafts,
    resolve_indexer_types,
    stage_indexer_types,
)
from max.pipelines.lib import KVCacheConfig
from max.pipelines.lib.graph_specs import GraphRole
from max.pipelines.lib.module_registration import supports_pipeline_stages
from max.pipelines.lib.pipeline_parallel import (
    PipelinedModel,
    split_layers,
)
from max.pipelines.lib.pipeline_stage import PipelineStage
from max.pipelines.lib.registration_graph_api import registered_pipeline_model
from max.pipelines.modeling.types import PipelineTask
from max.pipelines.speculative import spec_adapters


def _glm_5_3() -> Any:
    """GLM-5.3's config: 78 layers, full at 0-2, then every fourth from 6."""
    return SimpleNamespace(
        num_hidden_layers=78,
        num_attention_heads=64,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        index_topk=2048,
        index_head_dim=128,
        indexer_types=None,
        index_topk_pattern=None,
        index_topk_freq=4,
        index_skip_topk_offset=3,
    )


def _cached_layers(stage: PipelineStage | None) -> tuple[int, int]:
    """Returns the MLA and indexer layer counts a stage's caches hold."""
    mla, indexer = _stage_caches(stage)
    return mla.num_layers, indexer.num_layers


def _held_layers(stage: PipelineStage | None) -> tuple[int | None, int | None]:
    """Returns the MLA and indexer layers a stage records it holds."""
    mla, indexer = _stage_caches(stage)
    return mla.held_layers, indexer.held_layers


def _stage_caches(
    stage: PipelineStage | None,
) -> tuple[KVCacheParams, KVCacheParams]:
    """Returns a stage's MLA and indexer cache params."""
    pipeline_config: Any = SimpleNamespace(
        model=SimpleNamespace(
            data_parallel_degree=1,
            decode_context_parallel_degree=1,
            pipeline_stage=stage,
        ),
        speculative=None,
    )
    params = Glm5_1Config.construct_kv_params(
        huggingface_config=_glm_5_3(),
        pipeline_config=pipeline_config,
        devices=[DeviceRef.CPU()],
        kv_cache_config=KVCacheConfig(),
        cache_dtype=DType.bfloat16,
    )
    assert isinstance(params, MultiKVCacheParams)
    mla, indexer = params.children["mla"], params.children["indexer"]
    assert isinstance(mla, KVCacheParams)
    assert isinstance(indexer, KVCacheParams)
    return mla, indexer


def test_pp8_splits_the_layers_evenly() -> None:
    """A stage may start on a ``shared`` layer, which reuses the selection
    the previous stage hands it, so no cut is forbidden."""
    spec = Glm5_1Config.construct_partition_spec(_glm_5_3())
    assert split_layers(spec, 8) == [10, 10, 10, 10, 10, 10, 9, 9]
    assert split_layers(spec, 2, [3, 75]) == [3, 75]


def test_every_stage_keeps_the_latent_to_indexer_proportion() -> None:
    """Stages share one KV pool, so each holds four latent slots per full
    layer: layers 10-21 hold three full layers, 10, 14 and 18, and the first
    stage's four full layers (0, 1, 2 and 6) get six spare slots."""
    assert _cached_layers(PipelineStage(1, 8, range(10, 22))) == (12, 3)
    assert _cached_layers(PipelineStage(0, 8, range(10))) == (16, 4)
    assert _cached_layers(PipelineStage(0, 1, range(78))) == (78, 21)
    assert _cached_layers(None) == (78, 21)


def test_a_stage_that_starts_mid_group_counts_that_group() -> None:
    """Layers 20 and 21 reuse layer 18's selection, so layers 20-29 touch
    three groups (18, 22 and 26): twelve latent slots and a spare indexer
    slot past its two full layers' slots, the proportion every stage keeps."""
    assert _cached_layers(PipelineStage(2, 8, range(20, 30))) == (12, 3)
    assert _cached_layers(PipelineStage(7, 8, range(69, 78))) == (12, 3)


def test_a_padded_stage_records_the_layers_it_holds() -> None:
    """A hand-off to a whole decoder counts a stage's layers, not its spare
    slots: the first stage holds 10 layers in its 16 latent slots, and a
    stage that starts mid-group holds 2 full layers in its 3 indexer slots.
    A cache whose every slot holds a layer records nothing."""
    assert _held_layers(PipelineStage(0, 8, range(10))) == (10, None)
    assert _held_layers(PipelineStage(1, 8, range(10, 22))) == (None, None)
    assert _held_layers(PipelineStage(2, 8, range(20, 30))) == (10, 2)
    assert _held_layers(PipelineStage(7, 8, range(69, 78))) == (9, 2)
    assert _held_layers(PipelineStage(0, 1, range(78))) == (None, None)
    assert _held_layers(None) == (None, None)


def test_a_partitions_held_layers_add_up_to_the_whole_decoder() -> None:
    """Over the stages of a partition, the layers each stage holds (its slots
    where it records none) sum to the whole decoder's 78 MLA and 21 indexer
    layers, whatever spare slots the stages pad with."""
    spec = Glm5_1Config.construct_partition_spec(_glm_5_3())
    for counts in (split_layers(spec, 8), [10, 8, 12, 8, 12, 8, 12, 8]):
        start, latent, index = 0, 0, 0
        for i, n in enumerate(counts):
            stage = PipelineStage(i, len(counts), range(start, start + n))
            mla, indexer = _stage_caches(stage)
            latent += mla.held_layers or mla.num_layers
            index += indexer.held_layers or indexer.num_layers
            start += n
        assert (latent, index) == (78, 21), counts


def test_a_stage_numbers_its_indexer_slots_from_its_first_layer() -> None:
    schedule = resolve_indexer_types(_glm_5_3(), 78)
    stage = stage_indexer_types(schedule, range(10, 20))
    assert indexer_cache_layer_map(stage, 10) == [0, 0, 0, 0, 1, 0, 0, 0, 2, 0]
    assert stage_indexer_types(schedule, range(78)) == schedule


def test_the_registered_glm_decoder_builds_stages() -> None:
    assert supports_pipeline_stages(Glm5_1Decoder)
    model = registered_pipeline_model(
        PipelineTask.TEXT_GENERATION,
        Glm5_1Config,
        ((GraphRole.DECODER, Glm5_1Decoder),),
        None,
    )
    assert issubclass(model, PipelinedModel)


def test_the_nextn_layer_drafts_on_the_last_stage() -> None:
    """Under MTP the last stage runs the NextN layer, which embeds each
    position's successor token, so that stage builds the embedding too."""
    assert spec_adapters.speculates_on_last_stage("GlmMoeDsaForCausalLM", "mtp")
    mtp: Any = SimpleNamespace(speculative=SimpleNamespace(is_mtp=lambda: True))
    plain: Any = SimpleNamespace(speculative=None)
    assert nextn_drafts(mtp)
    assert not nextn_drafts(plain)
