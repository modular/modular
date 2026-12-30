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
"""``KimiDSAConfig`` (ModuleV3): parsing, fail-fast, and the K3 path unchanged.

CPU-only: config resolution and a dictionary parse, no graph construction.

The parse is exercised against the two checkpoints' own ``config.json``
(``testdata/``), so the field names, the 1-indexed ``dsa_layers`` and the
24-layer geometry are the published ones rather than a re-typed fixture. The
fail-fast cases mutate one knob at a time on the real K3.1 config.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from max.driver import DeviceSpec
from max.dtype import DType
from max.nn.kv_cache import MLAKVCacheParams
from max.pipelines.architectures.kimi_k3_modulev3.dsa_config import (
    KimiDSAConfig,
)
from max.pipelines.architectures.kimi_k3_modulev3.model import (
    KimiK3ModelConfig,
    KimiK3TapMode,
)
from max.pipelines.architectures.kimi_k3_modulev3.model_config import (
    KimiK3Config,
    KimiK31Config,
)
from max.pipelines.architectures.kimi_k3_modulev3.spec_mla import (
    kimi_k3_mla_buffer_size,
    kimi_k3_mla_folds_on_decode_branch,
    kimi_k3_mla_verify_rows,
)
from max.pipelines.architectures.kimi_k3_modulev3.state_cache import (
    attn_cache,
)
from max.pipelines.lib import KVCacheConfig, PipelineRuntimeConfig
from max.support.math import ceildiv

# The published geometry of `moonshotai/Kimi-K3.1-Pro`, 1-indexed.
_PUBLISHED_DSA_LAYERS = (
    4,
    8,
    12,
    16,
    20,
    24,
    28,
    32,
    36,
    40,
    44,
    48,
    52,
    56,
    60,
    64,
    68,
    72,
    76,
    80,
    84,
    88,
    92,
    93,
)
_NUM_HIDDEN_LAYERS = 93

_INDEXER_CACHE_DTYPES = (DType.float8_e4m3fn, DType.float32)

# A small geometry `KimiK3Config.initialize` can build a cache tree for, used
# only for the two architecture gates: the check they make is on the config's
# `dsa` block, not on the model's width.
_TINY_HIDDEN_SIZE = 1024
_TINY_NUM_ATTENTION_HEADS = 8
_TINY_QK_NOPE_HEAD_DIM = 64
_TINY_QK_ROPE_HEAD_DIM = 32
_TINY_V_HEAD_DIM = 64
_TINY_NUM_HIDDEN_LAYERS = 8
_TINY_FULL_ATTN_LAYERS = [4, 8]
_TINY_KDA_LAYERS = [1, 2, 3, 5, 6, 7]
_TINY_MAX_LENGTH = 512


def _testdata_dir() -> Path:
    return Path(os.environ["KIMI_K31_TESTDATA"])


def _checkpoint_config(name: str) -> dict[str, Any]:
    """The parsed ``config.json`` of one of the fixtures."""
    text = (_testdata_dir() / name).read_text()
    config: dict[str, Any] = json.loads(text)
    return config


def _k31_text_config() -> dict[str, Any]:
    """The real K3.1 ``text_config``, which is where ``dsa_config`` lives."""
    config = _checkpoint_config("kimi_k31_pro_config.json")
    text_config: dict[str, Any] = config["text_config"]
    return text_config


def _model_config(text_config: dict[str, Any]) -> KimiK3ModelConfig:
    return KimiK3ModelConfig.from_huggingface_config(
        {"text_config": text_config}
    )


def _dsa_config(**overrides: Any) -> KimiDSAConfig | None:
    """Parses the real ``dsa_config`` with ``overrides`` applied to it."""
    text_config = _k31_text_config()
    dsa_config = dict(text_config["dsa_config"])
    dsa_config.update(overrides)
    return KimiDSAConfig.from_dsa_config(
        dsa_config,
        text_config=text_config,
        num_hidden_layers=text_config["num_hidden_layers"],
        full_attn_layers=text_config["linear_attn_config"]["full_attn_layers"],
    )


def test_a_k3_checkpoint_parses_with_no_dsa_block() -> None:
    """K3 has no ``dsa_config``, so nothing about its parse changes."""
    config = _checkpoint_config("kimi_k3_config.json")
    text_config = config["text_config"]

    model = _model_config(text_config)

    assert model.dsa is None
    assert model.num_hidden_layers == _NUM_HIDDEN_LAYERS
    assert model.full_attn_layer_indices == sorted(
        layer - 1 for layer in _PUBLISHED_DSA_LAYERS
    )


def test_a_k31_checkpoint_parses_24_gated_dsa_layers() -> None:
    model = _model_config(_k31_text_config())

    dsa = model.dsa
    assert isinstance(dsa, KimiDSAConfig)
    assert dsa.num_dsa_layers == 24
    # The layers the decoder builds attention for, 0-indexed; the checkpoint
    # states them 1-based and the parse converts once.
    assert dsa.layer_indices == tuple(
        layer - 1 for layer in _PUBLISHED_DSA_LAYERS
    )
    assert dsa.layer_indices == tuple(model.full_attn_layer_indices)

    # The published knobs.
    assert dsa.index_topk == 2048
    assert dsa.index_head_dim == 128
    assert dsa.index_num_heads == 32
    assert dsa.index_rope_dim == 0
    assert dsa.index_k_norm_type == "layernorm"
    assert dsa.index_topk_freq == 1
    assert dsa.index_skip_topk_offset == 1

    # The schedule and cache dtypes are the reused DeepSeek-V3.2 indexer's,
    # not re-derived here; at `index_topk_freq == 1` every layer runs its own
    # indexer.
    assert len(dsa.indexer_types) == _NUM_HIDDEN_LAYERS
    assert set(dsa.indexer_types) == {"full"}
    assert dsa.indexer_cache_dtypes == _INDEXER_CACHE_DTYPES


def test_dsa_layers_must_be_the_full_attention_layers() -> None:
    with pytest.raises(ValueError, match=r"dsa_layers.*full_attn_layers"):
        _dsa_config(dsa_layers=[4, 8, 93])


@pytest.mark.parametrize(
    ("knob", "value"),
    [
        ("index_rope_dim", 64),
        ("index_topk_freq", 2),
        ("index_skip_topk_offset", 2),
        # The checkpoint's other legal value: it needs the reused Indexer's key
        # norm parametrized before this package can honor it.
        ("index_k_norm_type", "rmsnorm"),
        ("index_head_dim", 96),
    ],
)
def test_an_unhonored_knob_raises_by_name(knob: str, value: Any) -> None:
    with pytest.raises(ValueError, match=knob):
        _dsa_config(**{knob: value})


def test_an_unknown_knob_raises_by_name() -> None:
    """A knob we do not know about is a knob we would silently ignore."""
    with pytest.raises(ValueError, match="index_something_new"):
        _dsa_config(index_something_new=1)


def test_a_missing_knob_raises_by_name() -> None:
    text_config = _k31_text_config()
    dsa_config = dict(text_config["dsa_config"])
    del dsa_config["index_topk"]

    with pytest.raises(ValueError, match="index_topk"):
        KimiDSAConfig.from_dsa_config(
            dsa_config,
            text_config=text_config,
            num_hidden_layers=_NUM_HIDDEN_LAYERS,
            full_attn_layers=_PUBLISHED_DSA_LAYERS,
        )


def test_the_k31_serve_config_takes_the_fp8_decode_fold() -> None:
    """An FP8 latent at K3.1's per-rank head count folds the DSpark verify.

    The drafter shares the target's latent cache dtype, so the served cache
    dtype decides which arm both towers take on a verify step. FP8 at 12 heads
    per device (96 heads / TP8) and 8 rows folds on AMD; a BF16 latent at the
    same head count does not, and routes the step through the one-shot
    decompression prefill arm that sizes the plan over every batch slot.
    """
    text_config = _k31_text_config()
    huggingface_config, pipeline_config, model_config = _pipeline_configs(
        dsa=True
    )
    # The published geometry, so the leaf is the production latent one rather
    # than the tiny fixture's.
    fake_text = huggingface_config.text_config
    fake_text.kv_lora_rank = text_config["kv_lora_rank"]
    fake_text.qk_rope_head_dim = text_config["qk_rope_head_dim"]
    fake_text.qk_nope_head_dim = text_config["qk_nope_head_dim"]
    fake_text.v_head_dim = text_config["v_head_dim"]
    fake_text.num_attention_heads = text_config["num_attention_heads"]
    tp_degree = 8
    model_config.device_specs = [
        DeviceSpec(id=i, device_type="gpu") for i in range(tp_degree)
    ]
    model_config.kv_cache = KVCacheConfig(kv_cache_format="float8_e4m3fn")

    config = KimiK31Config.initialize(
        pipeline_config, model_config, max_seq_len=_TINY_MAX_LENGTH
    )
    leaf = attn_cache(config.kv_params)
    assert isinstance(leaf, MLAKVCacheParams)
    assert leaf.dtype == DType.float8_e4m3fn
    assert leaf.head_dim == (
        text_config["kv_lora_rank"] + text_config["qk_rope_head_dim"]
    )
    # Sparse-keyed, which is what the DSA layer's kernel dispatch reads.
    assert leaf.sparse_indices_stride is not None
    assert leaf.sparse_indices_stride > 0

    heads_per_device = text_config["num_attention_heads"] // tp_degree
    assert heads_per_device == 12
    draft_tokens = 7
    verify_rows = kimi_k3_mla_verify_rows(draft_tokens)
    assert verify_rows == 8
    assert kimi_k3_mla_folds_on_decode_branch(
        heads_per_device, leaf.dtype, "hip", verify_rows
    )
    assert not kimi_k3_mla_folds_on_decode_branch(
        heads_per_device, DType.bfloat16, "hip", verify_rows
    )
    # The drafter's plan cap collapses to the rope table on the fold arm; the
    # BF16 arm reserves one window per batch slot (the ~12 GB transient).
    page_size = 128
    fold = kimi_k3_mla_buffer_size(
        max_batch_context_length=_TINY_MAX_LENGTH,
        max_seq_len=_TINY_MAX_LENGTH,
        page_size=page_size,
        num_draft_tokens=draft_tokens,
        max_batch_size=4,
        num_q_heads_per_device=heads_per_device,
        cache_dtype=leaf.dtype,
        device_api="hip",
    )
    assert (
        fold == ceildiv(_TINY_MAX_LENGTH + verify_rows, page_size) * page_size
    )


class _FakeTextConfig(SimpleNamespace):
    """Minimal stand-in for the HuggingFace text sub-config; see
    ``test_model_config.py``'s identical fixture."""

    def to_dict(self) -> dict[str, Any]:
        return dict(vars(self))


def _pipeline_configs(*, dsa: bool) -> tuple[Any, Any, Any]:
    """Returns ``(huggingface_config, pipeline_config, model_config)``."""
    text_config = _FakeTextConfig(
        hidden_size=_TINY_HIDDEN_SIZE,
        num_attention_heads=_TINY_NUM_ATTENTION_HEADS,
        num_hidden_layers=_TINY_NUM_HIDDEN_LAYERS,
        qk_nope_head_dim=_TINY_QK_NOPE_HEAD_DIM,
        qk_rope_head_dim=_TINY_QK_ROPE_HEAD_DIM,
        v_head_dim=_TINY_V_HEAD_DIM,
        q_lora_rank=256,
        kv_lora_rank=128,
        linear_attn_config={
            "full_attn_layers": _TINY_FULL_ATTN_LAYERS,
            "kda_layers": _TINY_KDA_LAYERS,
            "num_heads": 8,
            "head_dim": 32,
            "short_conv_kernel_size": 4,
        },
        intermediate_size=2048,
        vocab_size=163840,
        rms_norm_eps=1e-5,
        max_position_embeddings=4096,
        attn_res_block_size=4,
        first_k_dense_replace=1,
        routed_expert_hidden_size=512,
        moe_intermediate_size=256,
        num_experts=8,
        num_experts_per_token=2,
        num_shared_experts=1,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
    )
    if dsa:
        text_config.dsa_config = {
            "dsa_layers": _TINY_FULL_ATTN_LAYERS,
            "index_topk": 2048,
            "index_head_dim": 128,
            "index_num_heads": 32,
            "index_rope_dim": 0,
            "index_k_norm_type": "layernorm",
            "index_topk_freq": 1,
            "index_skip_topk_offset": 1,
        }
    huggingface_config = SimpleNamespace(text_config=text_config)
    model_config = SimpleNamespace(
        kv_cache=KVCacheConfig(),
        quantization_encoding="bfloat16",
        graph_quantization_encoding=None,
        # The name carries the encoding on purpose; encoding resolution reads
        # the file name and this namespace has no repo path to fall back to.
        weight_path=[Path("model-bfloat16.safetensors")],
        device_specs=[DeviceSpec(id=0, device_type="cpu")],
        default_device_spec=DeviceSpec(id=0, device_type="cpu"),
        data_parallel_degree=1,
        # The knobs `MAXModelConfig` carries that the cache tree reads, so a
        # fixture without them is not a `MAXModelConfig`.
        decode_context_parallel_degree=1,
        decode_context_parallel_interleave=1,
        dcp_q_replicate=None,
        prefill_context_parallel=None,
        deterministic=True,
        pipeline_stage=None,
        huggingface_config=huggingface_config,
        max_length=_TINY_MAX_LENGTH,
        model_path="kimi-k3-modulev3-tiny",
    )
    pipeline_config = SimpleNamespace(
        model=model_config,
        speculative=None,
        runtime=PipelineRuntimeConfig(
            max_batch_size=4,
            max_batch_input_tokens=8192,
            max_batch_total_tokens=None,
            ep_size=1,
            ep_use_allreduce=False,
        ),
    )
    return huggingface_config, pipeline_config, model_config


def test_the_k3_architecture_serves_a_k3_checkpoint() -> None:
    _huggingface_config, pipeline_config, model_config = _pipeline_configs(
        dsa=False
    )

    config = KimiK3Config.initialize(
        pipeline_config, model_config, max_seq_len=_TINY_MAX_LENGTH
    )

    assert config.dsa is None


def test_the_k31_architecture_serves_a_k31_checkpoint() -> None:
    _huggingface_config, pipeline_config, model_config = _pipeline_configs(
        dsa=True
    )

    config = KimiK31Config.initialize(
        pipeline_config, model_config, max_seq_len=_TINY_MAX_LENGTH
    )

    assert isinstance(config, KimiK31Config)
    assert config.dsa is not None
    assert config.dsa.index_topk == 2048


def test_a_requested_indexer_cache_format_must_be_the_one_it_uses() -> None:
    """``--indexer-kv-cache-format`` cannot pick this indexer's storage.

    The indexer scores against the FP8 quantization of its own keys, so the
    cache format is trained numerics rather than a storage trade. The flag is
    therefore honored only when it names that format: anything else fails at
    cache construction, by name, instead of building a cache the checkpoint
    never saw and leaving the user's knob silently inert.
    """
    _hf, pipeline_config, model_config = _pipeline_configs(dsa=True)
    model_config.kv_cache = KVCacheConfig(indexer_kv_cache_format="bfloat16")
    with pytest.raises(ValueError, match="indexer-kv-cache-format"):
        KimiK31Config.initialize(
            pipeline_config, model_config, max_seq_len=_TINY_MAX_LENGTH
        )

    # Naming the format the checkpoint uses is a no-op: the derived cache
    # dtypes are the same either way.
    _hf, pipeline_config, model_config = _pipeline_configs(dsa=True)
    model_config.kv_cache = KVCacheConfig(
        indexer_kv_cache_format="float8_e4m3fn"
    )
    config = KimiK31Config.initialize(
        pipeline_config, model_config, max_seq_len=_TINY_MAX_LENGTH
    )
    assert config.dsa is not None
    assert config.dsa.indexer_cache_dtypes == _INDEXER_CACHE_DTYPES


def test_the_k3_architecture_refuses_a_k31_checkpoint() -> None:
    """Dense gated MLA over a sparse checkpoint is fluent but wrong."""
    _huggingface_config, pipeline_config, model_config = _pipeline_configs(
        dsa=True
    )

    with pytest.raises(
        ValueError, match="KimiK31ForConditionalGeneration_ModuleV3"
    ):
        KimiK3Config.initialize(
            pipeline_config, model_config, max_seq_len=_TINY_MAX_LENGTH
        )


def test_the_k31_architecture_requires_a_dsa_checkpoint() -> None:
    _huggingface_config, pipeline_config, model_config = _pipeline_configs(
        dsa=False
    )

    with pytest.raises(
        ValueError, match="KimiK3ForConditionalGeneration_ModuleV3"
    ):
        KimiK31Config.initialize(
            pipeline_config, model_config, max_seq_len=_TINY_MAX_LENGTH
        )


# The DSpark draft tap: which architecture serves which feature. K3.1's
# acceptance numbers were measured against a reference target that feeds its
# drafter the running stream; K3's tap has no reference measurement, so it
# keeps the mixture default.
@pytest.mark.parametrize(
    ("config_cls", "dsa", "expected"),
    [
        pytest.param(KimiK3Config, False, KimiK3TapMode.MIXTURE, id="k3"),
        pytest.param(KimiK31Config, True, KimiK3TapMode.PREFIX, id="k31"),
    ],
)
def test_each_architecture_defaults_to_its_own_draft_tap(
    config_cls: type[KimiK3Config],
    dsa: bool,
    expected: KimiK3TapMode,
) -> None:
    """K3.1 serves the running stream its reference serves; K3 keeps the
    mixture, which no measurement backs. One default per architecture,
    chosen by the same signal that tells the two checkpoints apart."""
    _huggingface_config, pipeline_config, model_config = _pipeline_configs(
        dsa=dsa
    )

    config = config_cls.initialize(
        pipeline_config, model_config, max_seq_len=_TINY_MAX_LENGTH
    )

    assert config.tap_mode is expected
