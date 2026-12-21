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

"""Config compatibility test for Gemma 4 E*B checkpoints.

The google/gemma-4-E*B checkpoints ship ``"num_global_key_value_heads": null``
in ``text_config`` (Hugging Face semantics: null/absent falls back to
``num_key_value_heads``). Exercises the config entry points the pipeline
framework calls with a local E4B config.json (no network), which previously
crashed with ``TypeError: unsupported operand type(s) for %: 'NoneType' and
'int'`` in ``construct_kv_params``.
"""

from pathlib import Path
from unittest.mock import Mock

import pytest
from max.driver import DeviceSpec
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache.cache_params import MHAKVCacheParams, MultiKVCacheParams
from max.nn.legacy.graph_groups import HiddenStates, Logits
from max.nn.legacy.transformer import DecoderOutputs
from max.pipelines.architectures import hf_config_shims  # noqa: F401
from max.pipelines.architectures.gemma4.gemma4 import last_token_outputs
from max.pipelines.architectures.gemma4.model_config import (
    Gemma4ForConditionalGenerationConfig,
    Gemma4TextConfig,
    _resolve_head_dims,
    _resolve_num_global_kv_heads,
    max_images_per_request,
)
from max.pipelines.architectures.gemma4_modulev3.model_config import (
    Gemma4Config,
)
from max.pipelines.lib import KVCacheConfig
from max.pipelines.lib.pipeline_parallel import PipelineStage
from transformers import AutoConfig, PretrainedConfig

CONFIG_DIR = Path(__file__).parent / "configs" / "gemma4_e4b"


_MAX_SEQ_LEN = 1024


def _load_hf_config() -> PretrainedConfig:
    # No trust_remote_code: importing model_config above registers the
    # gemma4 config shim, so AutoConfig resolves the local fixture natively.
    return AutoConfig.from_pretrained(str(CONFIG_DIR))


def _mock_pipeline_config() -> Mock:
    """Builds a minimal PipelineConfig mock for config init."""
    model = Mock()
    model.kv_cache = KVCacheConfig()
    model.quantization_encoding = "bfloat16"
    model.weight_path = [Path("model.safetensors")]
    model.rope_type = "default"
    model.device_specs = [DeviceSpec.cpu()]
    model.max_length = None
    model.data_parallel_degree = 1
    model.pipeline_stage = None
    model.vision_config_overrides = {}

    pipeline_config = Mock()
    pipeline_config.model = model
    pipeline_config.speculative = None
    return pipeline_config


def test_resolve_num_global_kv_heads() -> None:
    """null/absent falls back to num_key_value_heads; explicit value wins."""
    null_config = Mock(num_global_key_value_heads=None, num_key_value_heads=2)
    assert _resolve_num_global_kv_heads(null_config) == 2

    explicit = Mock(num_global_key_value_heads=4, num_key_value_heads=2)
    assert _resolve_num_global_kv_heads(explicit) == 4

    # Absent attribute (a bare Mock auto-creates attributes, so use a plain
    # object to reach the getattr default branch).
    class AbsentFieldConfig:
        num_key_value_heads = 2

    assert _resolve_num_global_kv_heads(AbsentFieldConfig()) == 2


def test_resolve_head_dims_reads_the_per_layer_config() -> None:
    """A heterogeneous config carries the widths on the per-layer configs."""

    class Layer:
        def __init__(self, head_dim: int) -> None:
            self.head_dim = head_dim

    config = Mock(
        layer_types=["sliding_attention", "full_attention"],
        per_layer_config=[Layer(256), Layer(512)],
    )
    assert _resolve_head_dims(config) == (256, 512)


def test_resolve_head_dims_falls_back_to_the_global_attributes() -> None:
    """A homogeneous config (older transformers) exposes both widths."""

    class HomogeneousConfig:
        head_dim = 256
        global_head_dim = 512

    assert _resolve_head_dims(HomogeneousConfig()) == (256, 512)


def test_resolve_head_dims_fails_loudly_when_a_width_is_missing() -> None:
    """An unresolvable width is an error, not a silently wrong model."""

    class LayerWithoutWidth:
        pass

    config = Mock(
        layer_types=["full_attention"],
        per_layer_config=[LayerWithoutWidth()],
    )
    with pytest.raises(ValueError, match="head width"):
        _resolve_head_dims(config)


def test_construct_kv_params_with_null_global_kv_heads() -> None:
    """construct_kv_params must not crash on the E4B config -- the path that
    raised TypeError before the null fallback existed."""
    hf_config = _load_hf_config()
    pipeline_config = _mock_pipeline_config()

    kv_params = Gemma4ForConditionalGenerationConfig.construct_kv_params(
        hf_config,
        pipeline_config,
        [DeviceRef.CPU()],
        KVCacheConfig(),
        DType.bfloat16,
    )
    # E4B: sliding-window cache uses (num_key_value_heads=2, head_dim=256);
    # the global (full-attention) cache must resolve null -> 2 KV heads with
    # global_head_dim=512.
    sliding_params, global_params = kv_params.children.values()
    assert isinstance(sliding_params, MHAKVCacheParams)
    assert isinstance(global_params, MHAKVCacheParams)
    assert sliding_params.n_kv_heads == 2
    assert sliding_params.head_dim == 256
    assert global_params.n_kv_heads == 2
    assert global_params.head_dim == 512


def test_text_config_init_with_null_global_kv_heads() -> None:
    """Gemma4TextConfig.initialize_from_config resolves null to
    num_key_value_heads."""
    hf_config = _load_hf_config()
    pipeline_config = _mock_pipeline_config()

    text_config = Gemma4TextConfig.initialize_from_config(
        pipeline_config, hf_config.text_config, max_seq_len=_MAX_SEQ_LEN
    )
    assert text_config.num_global_key_value_heads == 2
    assert (
        text_config.num_global_key_value_heads
        == text_config.num_key_value_heads
    )


def test_top_level_initialize_from_config() -> None:
    """The framework entry point composes vision + text configs and builds
    the KV params from the same E4B config without crashing."""
    hf_config = _load_hf_config()
    pipeline_config = _mock_pipeline_config()

    config = Gemma4ForConditionalGenerationConfig.initialize_from_config(
        pipeline_config, hf_config, max_seq_len=_MAX_SEQ_LEN
    )
    assert config.text_config.num_global_key_value_heads == 2
    assert config.vision_config is not None
    _, global_params = config.kv_params.children.values()
    assert isinstance(global_params, MHAKVCacheParams)
    assert global_params.n_kv_heads == 2


def test_an_image_cap_of_zero_serves_text_only() -> None:
    """``max_images_per_request`` 0 leaves the vision tower out."""
    hf_config = _load_hf_config()
    pipeline_config = _mock_pipeline_config()
    pipeline_config.model.vision_config_overrides = {
        "max_images_per_request": 0
    }

    config = Gemma4ForConditionalGenerationConfig.initialize_from_config(
        pipeline_config, hf_config, max_seq_len=_MAX_SEQ_LEN
    )
    assert config.vision_config is None

    pipeline_config.model.vision_config_overrides = {
        "max_images_per_request": 2
    }
    config = Gemma4ForConditionalGenerationConfig.initialize_from_config(
        pipeline_config, hf_config, max_seq_len=_MAX_SEQ_LEN
    )
    assert config.vision_config is not None


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"max_num_images": 0}, "accepts only"),
        ({"max_images_per_request": -1}, "non-negative integer"),
        ({"max_images_per_request": False}, "non-negative integer"),
    ],
)
def test_bad_vision_config_overrides_raise(
    overrides: dict[str, object], match: str
) -> None:
    pipeline_config = _mock_pipeline_config()
    pipeline_config.model.vision_config_overrides = overrides
    with pytest.raises(ValueError, match=match):
        max_images_per_request(pipeline_config)


def test_a_pipeline_stage_builds_only_its_layers() -> None:
    """A stage's config holds its layers and their KV, and serves text."""
    hf_config = _load_hf_config()
    layer_types = list(hf_config.text_config.layer_types)
    first_full = layer_types.index("full_attention")
    pipeline_config = _mock_pipeline_config()
    pipeline_config.model.pipeline_stage = PipelineStage(
        1, 2, range(first_full, len(layer_types))
    )

    config = Gemma4ForConditionalGenerationConfig.initialize_from_config(
        pipeline_config, hf_config, max_seq_len=_MAX_SEQ_LEN
    )
    assert config.layer_ids == range(first_full, len(layer_types))
    assert config.vision_config is None
    sliding_params, global_params = config.kv_params.children.values()
    assert isinstance(sliding_params, MHAKVCacheParams)
    assert isinstance(global_params, MHAKVCacheParams)
    held = layer_types[first_full:]
    assert sliding_params.num_layers == held.count("sliding_attention")
    assert global_params.num_layers == held.count("full_attention")

    # The layers before the first full attention layer have no full cache.
    pipeline_config.model.pipeline_stage = PipelineStage(
        0, 2, range(first_full)
    )
    with pytest.raises(ValueError, match="both sliding and full"):
        Gemma4ForConditionalGenerationConfig.construct_kv_params(
            hf_config,
            pipeline_config,
            [DeviceRef.CPU()],
            KVCacheConfig(),
            DType.bfloat16,
        )


@pytest.mark.parametrize(
    "config_cls", [Gemma4ForConditionalGenerationConfig, Gemma4Config]
)
def test_only_the_modulev3_config_replicates_kv_heads(
    config_cls: type[Gemma4ForConditionalGenerationConfig],
) -> None:
    """Four devices exceed the E4B config's two KV heads."""
    hf_config = _load_hf_config()
    pipeline_config = _mock_pipeline_config()
    pipeline_config.model.device_specs = [
        DeviceSpec.accelerator(i) for i in range(4)
    ]
    if not config_cls.ALLOW_KV_HEAD_REPLICATION:
        with pytest.raises(ValueError, match="divisible"):
            config_cls.initialize_from_config(
                pipeline_config, hf_config, max_seq_len=_MAX_SEQ_LEN
            )
        return
    config = config_cls.initialize_from_config(
        pipeline_config, hf_config, max_seq_len=_MAX_SEQ_LEN
    )
    for params in (config.text_config.kv_params, config.kv_params):
        assert isinstance(params, MultiKVCacheParams)
        for leaf in params.children.values():
            assert isinstance(leaf, MHAKVCacheParams)
            assert leaf.n_kv_heads_per_device == 1


def test_a_last_token_decoder_returns_the_shared_logits_entry() -> None:
    """Mach plans one ``logits`` field, not ``next_token_logits``."""
    taps = (object(),)
    outputs = DecoderOutputs(
        logits=Logits(next_token_logits=object()),
        hidden_states=HiddenStates({"last": taps}),
    )
    renamed = last_token_outputs(outputs)
    assert list(renamed) == ["logits", "hidden_states"]
    assert list(renamed.logits) == ["logits"]
    assert renamed.logits["logits"] is outputs.logits["next_token_logits"]
    assert renamed["hidden_states"] is outputs["hidden_states"]
