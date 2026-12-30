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
"""Checks Muse Spark's role contracts."""

import json
import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, NonCallableMock

import pytest
from max._artifact.export import (
    _verify_facts,
    pipeline_engine_config,
    pipeline_kv_cache,
)
from max.driver import DeviceSpec
from max.dtype import DType
from max.graph import DeviceRef
from max.graph.weights import Weights
from max.nn.kv_cache import MHAKVCacheParams
from max.pipelines.architectures import hf_config_shims  # noqa: F401
from max.pipelines.architectures.dspark_muse_spark.dspark_muse_spark import (
    MuseSparkDraftConfig,
)
from max.pipelines.architectures.dspark_muse_spark.model_config import (
    MuseSparkDSparkDraftArchConfig,
)
from max.pipelines.architectures.muse_spark.arch import muse_spark_arch
from max.pipelines.architectures.muse_spark.model_config import MuseSparkConfig
from max.pipelines.architectures.muse_spark.modules import MuseSparkDecoder
from max.pipelines.architectures.muse_spark.spec_adapters import (
    MuseSparkBlockTarget,
    block_proposer,
)
from max.pipelines.architectures.speculators_common import (
    DSparkSpeculatorsDraftArchConfig,
    DSparkSpeculatorsDraftConfig,
)
from max.pipelines.lib import (
    KVCacheConfig,
    MemoryPlan,
    PipelineConfig,
    PipelineRuntimeConfig,
    WeightTransform,
)
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    SpecDecodePipelineModel,
)
from max.pipelines.lib.pipeline_variants.text_generation import (
    TextGenerationPipelineInterface,
)
from max.pipelines.lib.role_contracts import RowDecoderInputs, VisionInputs
from max.pipelines.speculative import SpeculativeConfig, spec_adapters
from max.pipelines.speculative.block_driver import BlockDriver
from max.pipelines.speculative.spec_input_types import SpecDecodeInputTypeSpec
from transformers import AutoConfig

_TESTDATA = Path(os.environ["MUSE_SPARK_TESTDATA"])
_CONFIGS = ["config_nvfp4.json", "config_bf16.json"]


@pytest.mark.parametrize("ep_buffers", [None, ("counters", "pointers")])
def test_decoder_feeds_the_text_tower_in_its_graph_input_order(
    ep_buffers: tuple[str, ...] | None,
) -> None:
    tokens, offsets, count, rows, embeddings, indices, full, sliding = (
        NonCallableMock() for _ in range(8)
    )
    tail = NonCallableMock()
    model = MagicMock(return_value=tail)
    decoder = NonCallableMock(spec=MuseSparkDecoder, model=model)
    outputs = MuseSparkDecoder.forward(
        decoder,
        RowDecoderInputs(
            tokens=tokens,
            input_row_offsets=offsets,
            return_n_logits=count,
            logit_rows=rows,
            vision=VisionInputs(embeddings=embeddings, scatter_indices=indices),
            kv=(full, sliding),
            ep=ep_buffers,
        ),
    )
    # The tower takes the host's row indices right after the tokens.
    model.assert_called_once_with(
        tokens,
        rows,
        offsets,
        embeddings,
        indices,
        full,
        sliding,
        ep=ep_buffers,
    )
    assert outputs is tail


@pytest.mark.parametrize("name", _CONFIGS)
def test_registered_weights_adapt_both_roles_without_cross_contamination(
    name: str,
) -> None:
    language = NonCallableMock(data=lambda: "language")
    vision = NonCallableMock(data=lambda: "vision")
    gate_up_bf16 = NonCallableMock(data=lambda: "gate_up_bf16")
    gate_up_quantized = NonCallableMock(data=lambda: "gate_up_quantized")
    gate_up_last_layer = NonCallableMock(data=lambda: "gate_up_last_layer")
    weights: dict[str, Weights] = {
        "model.language_model.embed_tokens.weight": language,
        "model.vision_tower.patch_embedder.position_embedding_table.weight": vision,
        "model.language_model.layers.0.mlp.experts.gate_up_proj": gate_up_bf16,
        "model.language_model.layers.1.mlp.experts.gate_up_proj": (
            gate_up_quantized
        ),
        "model.language_model.layers.61.mlp.experts.gate_up_proj": (
            gate_up_last_layer
        ),
    }
    hf = AutoConfig.from_pretrained(str(_TESTDATA / name))
    transform = muse_spark_arch.checkpoint_adapters(hf, artifact_export=False)[
        muse_spark_arch.default_weights_format
    ]
    assert isinstance(transform, WeightTransform)
    adapted = transform(dict(weights.items()))
    assert adapted["decoder.language_model.embed_tokens.weight"] == "language"
    assert (
        adapted["vision.vision_tower.patch_embedder.position_embedding_table"]
        == "vision"
    )
    # A BF16 stack keeps its bare name; the packed NVFP4 stack takes
    # `.weight` only on the layers the config quantizes.
    assert (
        adapted["decoder.language_model.layers.0.mlp.experts.gate_up_proj"]
        == "gate_up_bf16"
    )
    quantized_name = (
        "decoder.language_model.layers.1.mlp.experts.gate_up_proj.weight"
        if name == "config_nvfp4.json"
        else "decoder.language_model.layers.1.mlp.experts.gate_up_proj"
    )
    assert adapted[quantized_name] == "gate_up_quantized"
    assert (
        adapted["decoder.language_model.layers.61.mlp.experts.gate_up_proj"]
        == "gate_up_last_layer"
    )


def test_configured_query_heads_and_mask_windows() -> None:
    pipeline = NonCallableMock(spec=PipelineConfig)
    pipeline.model.data_parallel_degree = 1
    pipeline.speculative = SpeculativeConfig(
        speculative_method="dspark", num_speculative_tokens=7
    )
    pipeline.artifact_export = False
    devices = [DeviceRef.CPU()]
    cache = KVCacheConfig()
    target = AutoConfig.from_pretrained(str(_TESTDATA / "config_nvfp4.json"))
    params = MuseSparkConfig.construct_kv_params(
        target, pipeline, devices, cache, DType.bfloat16
    )
    for name, window in [("full_attention", None), ("sliding_attention", 2048)]:
        leaf = params.children[name]
        assert isinstance(leaf, MHAKVCacheParams)
        assert leaf.num_q_heads == 128
        assert leaf.attention_mask_window == leaf.window_size == window

    draft = AutoConfig.from_pretrained(str(_TESTDATA / "config_dspark.json"))
    assert draft.num_attention_heads == 128
    for heads in (128, 64):
        draft.num_attention_heads = heads
        leaf = MuseSparkDSparkDraftArchConfig.construct_kv_params(
            draft, pipeline, devices, cache, DType.bfloat16
        )
        assert isinstance(leaf, MHAKVCacheParams)
        assert (leaf.num_q_heads, leaf.attention_mask_window) == (heads, 2048)
        assert leaf.window_size is None

    # Only an artifact's draft cache keeps just the drafter's window, from
    # Muse's builder and from the speculators format's own.
    pipeline.artifact_export = True
    # The speculators builder reads the pipeline's own KV cache config.
    pipeline.model.kv_cache = cache
    for arch in (
        MuseSparkDSparkDraftArchConfig,
        DSparkSpeculatorsDraftArchConfig,
    ):
        leaf = arch.construct_kv_params(
            draft, pipeline, devices, cache, DType.bfloat16
        )
        assert isinstance(leaf, MHAKVCacheParams)
        assert leaf.window_size == 2048, arch
    spec = DSparkSpeculatorsDraftConfig.from_huggingface_config(draft)
    assert (spec.cache_window, replace(spec, sliding=False).cache_window) == (
        2048,
        None,
    )


def test_spec_decoding_holds_a_call_for_the_registered_target() -> None:
    # A registered decoder verifies drafts only under its exact arch name.
    assert spec_adapters.has_adapter(muse_spark_arch.name)


def test_partial_proposals_export_the_trained_query_width() -> None:
    config = NonCallableMock(spec=PipelineConfig)
    config.model.data_parallel_degree = 1
    config.artifact_export = True
    config.runtime = PipelineRuntimeConfig.model_construct(
        ep_size=1,
        max_batch_input_tokens=2048,
    )
    config.sampling = NonCallableMock(
        enable_penalties=False, enable_variable_logits=False
    )
    config.needs_bitmask_constraints = False
    config.speculative = SpeculativeConfig(
        speculative_method="dspark",
        num_speculative_tokens=3,
        use_greedy_acceptance=True,
    )
    hf = AutoConfig.from_pretrained(str(_TESTDATA / "config_dspark.json"))
    draft = MagicMock(config=MuseSparkDraftConfig.from_huggingface_config(hf))
    target = MagicMock()
    verify = MuseSparkBlockTarget(target, ())
    proposer = block_proposer(verify, draft, draft.config, config.speculative)
    devices = [DeviceRef.CPU()]
    driver = BlockDriver(
        verify,
        proposer,
        target_model=target,
        draft_model=draft,
        input_spec=SpecDecodeInputTypeSpec(devices=devices, distributed=False),
        speculative_config=config.speculative,
        num_speculative_tokens=config.speculative.draft_width,
        use_greedy_acceptance=True,
    )
    model = NonCallableMock(
        spec=SpecDecodePipelineModel,
        verify_takes_prefill_rows=False,
        verify_commits_long_rows=False,
        successor_replay=False,
        export_synthetic_acceptance_length=None,
        watermark_profile=None,
    )
    model.arch_config_as.return_value.input_spec = driver.input_spec
    pipeline = NonCallableMock(
        spec=TextGenerationPipelineInterface, _pipeline_model=model
    )
    plan = MemoryPlan(
        planned_max_batch_size=25,
        footprint=0,
        planned_max_length=65_536,
        device_specs=(DeviceSpec.cpu(),),
    )
    leaf = MuseSparkDSparkDraftArchConfig.construct_kv_params(
        hf, config, devices, KVCacheConfig(), DType.bfloat16
    )
    assert isinstance(leaf, MHAKVCacheParams)
    engine = pipeline_engine_config(
        config,
        plan,
        verify_facts=_verify_facts(pipeline, pipeline_kv_cache(leaf)),
    )
    spec = engine.speculative
    assert spec is not None
    assert spec.num_speculative_tokens == 3
    assert spec.draft_query_len == driver.block_size == 7
    fixture = (
        Path(__file__).parents[1]
        / "testdata"
        / "partial_block_speculative.json"
    )
    expected = json.loads(fixture.read_text())
    assert engine.__serialize__()["speculative"] == expected
    assert engine.watermark is None
    legacy_cache = pipeline_kv_cache(
        replace(leaf, num_q_heads=None, attention_mask_window=None)
    )
    legacy = pipeline_engine_config(
        config, plan, verify_facts=_verify_facts(pipeline, legacy_cache)
    )
    assert legacy.__serialize__()["speculative"] == expected | {
        "draft_query_len": 3
    }
