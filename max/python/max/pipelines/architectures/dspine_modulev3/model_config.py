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
"""Validates the checkpoint contract before building the draft.

DSpine, Apache-2.0, https://github.com/Tencent-DSpine-Lab/DSpine
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from max.dtype import DType
from max.nn.kv_cache import KVCacheParams
from max.pipelines.lib.config import SpeculativeConfig
from max.pipelines.speculative.unified_graph_ops import TOPK_CANDIDATES_MAX
from transformers import PreTrainedConfig

from ..speculators_common.draft_config import config_get

__all__ = [
    "DSpineConfig",
    "DSpineModuleConfig",
    "dspine_draft_width",
    "parse_dspine_config",
    "require_full_width_for_artifact",
]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _require_keys(fields: Mapping[str, object], path: str, *keys: str) -> None:
    for key in keys:
        _require(
            fields.get(key) is not None,
            f"Missing checkpoint key ``{path}.{key}``.",
        )


def _require_config_fields(huggingface_config: object, *fields: str) -> None:
    """Refuses a config that omits or nulls a field the parser converts."""
    for field in fields:
        _require(
            config_get(huggingface_config, field) is not None,
            f"DSpine draft HF config is missing ``{field}``.",
        )


@dataclass(frozen=True)
class DSpineConfig:
    """The DSpine draft's structural constants, from its checkpoint."""

    hidden_size: int
    num_hidden_layers: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    block_size: int
    mask_token_id: int
    target_layer_ids: tuple[int, ...]
    num_target_layers: int
    code_size: int
    rank: int
    bridge_eps: float
    feature_layers: tuple[int, ...]
    head_topk: int
    # None means full attention over absolute positions.
    sliding_window: int | None

    @property
    def concat_size(self) -> int:
        """The width of the concatenated target-layer features the draft reads."""
        return len(self.target_layer_ids) * self.hidden_size


def _parse_sliding_window(
    huggingface_config: object, num_layers: int
) -> int | None:
    """Returns the one window every draft layer shares, or None for full attention.

    Mixed layer types are refused: the draft's mask is built from one window.
    """
    layer_types = config_get(huggingface_config, "layer_types")
    if layer_types is not None:
        _require(
            len(layer_types) == num_layers,
            f"layer_types length != num_hidden_layers ({num_layers})",
        )
    use = bool(config_get(huggingface_config, "use_sliding_window", False))
    declares = use or (
        layer_types is not None and "sliding_attention" in layer_types
    )
    if not declares:
        _require(
            layer_types is None
            or all(t == "full_attention" for t in layer_types),
            f"unsupported layer_types {sorted(set(layer_types or []))}",
        )
        _require(
            config_get(huggingface_config, "sliding_window") is None,
            "sliding_window is set but use_sliding_window is false",
        )
        return None
    window = config_get(huggingface_config, "sliding_window")
    # transformers reads an all-sliding layer_types as authoritative, with
    # or without the flag.
    _require(
        layer_types == ["sliding_attention"] * num_layers
        and int(config_get(huggingface_config, "max_window_layers", num_layers))
        == num_layers
        and type(window) is int,
        "only one sliding window on every draft layer is supported",
    )
    _require(window > 1, "sliding_window must exceed 1")
    return window


def _parse_head_topk(
    dflash_config: Mapping[str, Any],
    huggingface_config: object,
    num_layers: int,
) -> int:
    """Returns the refinement width, which both refinement blocks must agree on."""
    refine = dflash_config.get("selected_prefix_last_write_refine")
    second = config_get(huggingface_config, "code_bridge_second_pass")
    found: list[int] = []
    if refine is not None:
        _require(
            isinstance(refine, dict),
            "bad selected_prefix_last_write_refine",
        )
        keys = ("kind", "version", "head_topk", "weight")
        path = "dflash_config.selected_prefix_last_write_refine"
        _require_keys(refine, path, *keys)
        _require(
            set(refine) == set(keys),
            f"selected_prefix_last_write_refine has unexpected keys:"
            f" {sorted(refine)}",
        )
        _require(
            refine["kind"] == "exact_sender",
            "DSpine requires selected_prefix_last_write_refine kind ="
            " exact_sender",
        )
        _require(
            int(refine["version"]) == 1,
            "unsupported selected_prefix_last_write_refine version",
        )
        _require(
            float(refine["weight"]) == 1.0,
            "selected_prefix_last_write_refine weight must be 1.0: the"
            " served refinement applies no weight",
        )
        found.append(int(refine["head_topk"]))
    if second is not None:
        _require(isinstance(second, dict), "bad code_bridge_second_pass")
        _require(
            set(second) <= {"mode", "first_exact", "head_topk"},
            f"code_bridge_second_pass has unexpected keys: {sorted(second)}",
        )
        _require(
            second.get("mode") == "serial_table",
            "DSpine serves code_bridge_second_pass mode = serial_table only",
        )
        _require_keys(
            second, "code_bridge_second_pass", "first_exact", "head_topk"
        )
        _require(
            int(second["first_exact"]) == num_layers - 1,
            "code_bridge_second_pass serial_table must redo the last layer"
            " only",
        )
        found.append(int(second["head_topk"]))
    _require(bool(found), "checkpoint names no refinement width")
    _require(len(set(found)) == 1, f"refinement widths disagree: {found}")
    return found[0]


def parse_dspine_config(huggingface_config: object) -> DSpineConfig:
    """Parses and validates a DSpine draft checkpoint's HuggingFace config.

    Raises:
        ValueError: If a key this graph needs is missing, or the checkpoint
            asks for a training-time behavior the served draft does not
            implement.
    """
    dflash_config: Mapping[str, Any] = config_get(
        huggingface_config, "dflash_config"
    )
    _require(
        isinstance(dflash_config, dict),
        "DSpine draft HF config is missing ``dflash_config``.",
    )

    for key in (
        "selector_rank",
        "selector_top_k",
        "projector_type",
        "attention_sink_bias",
    ):
        _require(
            not dflash_config.get(key),
            f"unsupported DSpine draft key dflash_config.{key}",
        )
    _require(
        dflash_config.get("attention_value_scale") is None,
        "unsupported dflash_config.attention_value_scale",
    )
    _require(
        dflash_config.get("selected_prefix_feature_reliability") is None,
        "unsupported dflash_config.selected_prefix_feature_reliability",
    )
    _require(
        not dflash_config.get("selected_prefix_feature_next_token_rows", False),
        "unsupported dflash_config.selected_prefix_feature_next_token_rows",
    )
    _require(
        not (dflash_config.get("conv_kernel_size", 0) or 0)
        and not (dflash_config.get("conv_group_size", 0) or 0),
        "DSpine does not implement the grouped convolution",
    )

    _require(
        dflash_config.get("selected_prefix_terminal") is False,
        "DSpine requires dflash_config.selected_prefix_terminal = false",
    )
    _require(
        dflash_config.get("selected_prefix_decode_mode") == "serial",
        "DSpine requires dflash_config.selected_prefix_decode_mode = serial",
    )
    _require(
        dflash_config.get("selected_prefix_feature_writes") is True,
        "DSpine requires dflash_config.selected_prefix_feature_writes = true",
    )
    _require(
        dflash_config.get("selected_prefix_feature_write_mode")
        == "independent",
        "DSpine requires"
        " dflash_config.selected_prefix_feature_write_mode = independent",
    )
    _require(
        dflash_config.get("draft_block_causal") is True,
        "DSpine requires dflash_config.draft_block_causal = true",
    )

    bridge = dflash_config.get("selected_prefix_code_bridge")
    if not isinstance(bridge, dict):
        raise ValueError(
            "DSpine draft HF config is missing"
            " ``dflash_config.selected_prefix_code_bridge``."
        )
    _require_keys(
        bridge,
        "dflash_config.selected_prefix_code_bridge",
        "code_size",
        "rank",
        "eps",
    )
    _require_keys(
        dflash_config, "dflash_config", "mask_token_id", "target_layer_ids"
    )

    _require_config_fields(
        huggingface_config,
        "num_hidden_layers",
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "vocab_size",
        "rms_norm_eps",
        "max_position_embeddings",
        "block_size",
        "num_target_layers",
    )

    num_layers = int(config_get(huggingface_config, "num_hidden_layers"))
    feature_raw = dflash_config.get("selected_prefix_feature_layers")
    if not isinstance(feature_raw, list):
        raise ValueError(
            "DSpine draft HF config is missing"
            " ``dflash_config.selected_prefix_feature_layers``."
        )
    # Checkpoint layer labels are ordinal.
    feature_layers = tuple(int(x) - 1 for x in feature_raw)
    _require(
        all(0 <= x < num_layers for x in feature_layers),
        "dflash_config.selected_prefix_feature_layers out of range",
    )

    head_topk = _parse_head_topk(dflash_config, huggingface_config, num_layers)
    sliding_window = _parse_sliding_window(huggingface_config, num_layers)

    rope_theta = config_get(huggingface_config, "rope_theta")
    rope_params = config_get(huggingface_config, "rope_parameters")
    if rope_theta is None and isinstance(rope_params, dict):
        rope_theta = rope_params.get("rope_theta")
    _require(
        rope_theta is not None,
        "DSpine draft HF config is missing rope_theta",
    )
    # Config normalization can expose the same scaling under either key.
    for name in ("rope_parameters", "rope_scaling"):
        rope = config_get(huggingface_config, name)
        if isinstance(rope, Mapping):
            rope_type = rope.get("rope_type", rope.get("type", "default"))
            _require(
                rope_type == "default",
                f"DSpine supports default RoPE only, got {rope_type!r} in"
                f" {name}",
            )

    config = DSpineConfig(
        hidden_size=int(config_get(huggingface_config, "hidden_size")),
        num_hidden_layers=num_layers,
        intermediate_size=int(
            config_get(huggingface_config, "intermediate_size")
        ),
        num_attention_heads=int(
            config_get(huggingface_config, "num_attention_heads")
        ),
        num_key_value_heads=int(
            config_get(huggingface_config, "num_key_value_heads")
        ),
        head_dim=int(config_get(huggingface_config, "head_dim")),
        vocab_size=int(config_get(huggingface_config, "vocab_size")),
        rms_norm_eps=float(config_get(huggingface_config, "rms_norm_eps")),
        rope_theta=float(rope_theta),
        max_position_embeddings=int(
            config_get(huggingface_config, "max_position_embeddings")
        ),
        block_size=int(config_get(huggingface_config, "block_size")),
        mask_token_id=int(dflash_config["mask_token_id"]),
        target_layer_ids=tuple(
            int(x) for x in dflash_config["target_layer_ids"]
        ),
        num_target_layers=int(
            config_get(huggingface_config, "num_target_layers")
        ),
        code_size=int(bridge["code_size"]),
        rank=int(bridge["rank"]),
        bridge_eps=float(bridge["eps"]),
        feature_layers=feature_layers,
        head_topk=head_topk,
        sliding_window=sliding_window,
    )
    _validate(config, huggingface_config)
    return config


def _validate(config: DSpineConfig, huggingface_config: object) -> None:
    """Refuses a geometry or a training flag the served draft cannot serve."""
    _require(config.hidden_size > 0, "hidden_size must be positive")
    _require(config.num_hidden_layers > 0, "num_hidden_layers must be positive")
    _require(config.intermediate_size > 0, "intermediate_size must be positive")
    _require(
        config.num_attention_heads > 0, "num_attention_heads must be positive"
    )
    _require(
        config.num_key_value_heads > 0, "num_key_value_heads must be positive"
    )
    _require(
        config.num_attention_heads % config.num_key_value_heads == 0,
        "num_attention_heads must be divisible by num_key_value_heads",
    )
    _require(config.head_dim > 0, "head_dim must be positive")
    _require(config.vocab_size > 0, "vocab_size must be positive")
    _require(config.rms_norm_eps > 0, "rms_norm_eps must be positive")
    _require(config.rope_theta > 0, "rope_theta must be positive")
    _require(
        config.max_position_embeddings > 0,
        "max_position_embeddings must be positive",
    )
    _require(config.block_size >= 2, "block_size must be >= 2")
    _require(
        0 <= config.mask_token_id < config.vocab_size,
        f"mask_token_id {config.mask_token_id} outside vocab"
        f" {config.vocab_size}",
    )
    _require(config.num_target_layers > 0, "num_target_layers must be positive")
    _require(
        len(config.target_layer_ids) > 0, "target_layer_ids must not be empty"
    )
    _require(
        all(
            a < b
            for a, b in zip(
                config.target_layer_ids,
                config.target_layer_ids[1:],
                strict=False,
            )
        ),
        f"target_layer_ids {config.target_layer_ids} must be strictly"
        " increasing: the target captures taps in ascending layer order",
    )
    for layer_id in config.target_layer_ids:
        _require(
            0 <= layer_id < config.num_target_layers,
            f"target_layer_ids {layer_id} outside"
            f" [0,{config.num_target_layers})",
        )
    _require(config.code_size > 0, "bridge code_size must be positive")
    _require(config.rank > 0, "bridge rank must be positive")
    _require(config.bridge_eps > 0, "bridge eps must be positive")
    _require(
        config.feature_layers == tuple(range(config.num_hidden_layers)),
        "DSpine requires every draft layer to carry a bridge write (got"
        f" {config.feature_layers})",
    )
    topk = config.head_topk
    _require(
        topk & (topk - 1) == 0 and 2 <= topk <= TOPK_CANDIDATES_MAX,
        f"head_topk must be a power of two in [2,{TOPK_CANDIDATES_MAX}],"
        f" got {topk}",
    )
    model_type = config_get(huggingface_config, "model_type")
    if model_type is not None:
        _require(
            model_type == "qwen3",
            f"unsupported draft model_type {model_type!r}",
        )
    attention_bias = config_get(huggingface_config, "attention_bias")
    if attention_bias is not None:
        _require(not attention_bias, "draft attention_bias must be false")
    hidden_act = config_get(huggingface_config, "hidden_act")
    if hidden_act is not None:
        _require(
            hidden_act == "silu", f"unsupported draft hidden_act {hidden_act!r}"
        )
    tie_word_embeddings = config_get(huggingface_config, "tie_word_embeddings")
    if tie_word_embeddings is not None:
        _require(
            not tie_word_embeddings,
            "draft tie_word_embeddings must be false (it shares the target"
            " head)",
        )
    draft_vocab_size = config_get(huggingface_config, "draft_vocab_size")
    if draft_vocab_size is not None:
        _require(
            int(draft_vocab_size) == config.vocab_size,
            "draft_vocab_size != vocab_size",
        )


def require_full_width_for_artifact(width: int, block_size: int) -> None:
    """Refuses a width an exported artifact cannot reserve.

    Raises:
        ValueError: If the width is not the block's drafted slots.
    """
    if width != block_size - 1:
        raise ValueError(
            f"Draft width {width} differs from the block's"
            f" {block_size - 1} drafted slots; narrow widths serve only"
            " without an artifact."
        )


def dspine_draft_width(
    speculative: SpeculativeConfig,
    target_huggingface_config: PreTrainedConfig,
    draft_huggingface_config: PreTrainedConfig | None,
) -> int:
    """Resolves the requested draft width within the checkpoint's block.

    Raises:
        ValueError: If the draft is absent or the build cannot use the width.
    """
    del target_huggingface_config
    if draft_huggingface_config is None:
        raise ValueError("DSpine requires a draft model.")
    maximum = parse_dspine_config(draft_huggingface_config).block_size - 1
    requested = speculative.num_speculative_tokens
    if requested is None:
        return maximum
    if not 1 <= requested <= maximum:
        raise ValueError(f"Draft width {requested} must be in [1, {maximum}].")
    return requested


@dataclass(frozen=True, kw_only=True)
class DSpineModuleConfig:
    """The finalized config the draft module is constructed from."""

    dspine: DSpineConfig
    kv_params: KVCacheParams
    max_seq_len: int
    dtype: DType = DType.bfloat16

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        """The target layers the draft reads, from its checkpoint."""
        return self.dspine.target_layer_ids

    @property
    def num_target_layers(self) -> int:
        """The target depth the draft was trained against."""
        return self.dspine.num_target_layers

    @property
    def hidden_size(self) -> int:
        """The target's hidden width the draft embeds in."""
        return self.dspine.hidden_size

    @property
    def vocab_size(self) -> int:
        """The target's vocabulary the draft shares."""
        return self.dspine.vocab_size

    @property
    def mask_token_id(self) -> int:
        """The target's mask token the draft fills its block with."""
        return self.dspine.mask_token_id

    @property
    def block_size(self) -> int:
        """The draft block's width, whose first slot holds the committed token."""
        return self.dspine.block_size
