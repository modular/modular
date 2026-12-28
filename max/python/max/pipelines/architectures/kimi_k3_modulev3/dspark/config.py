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
"""Config parsing for the Kimi-K3 DSpark draft checkpoints.

The published checkpoints (``model_type: k3_dspark``) are DSpark drafters:
five dense layers of MLA attention with yarn RoPE, reading five taps of a
target's residual stream. Two are served: ``Inferact/Kimi-K3-DSpark`` and
``Inferact/Kimi-K3.1-Pro-DSpark-preview``, which differ in their geometry,
their rope base, and their block's causality.

The parser refuses every config field this implementation does not build, so
a checkpoint variant silently unsupported here fails at config time instead of
at the first draft step. Two kinds of field are deliberately inert and listed
as such (:data:`_INERT_KEYS`): a tokenizer's ids, which this module never
reads, and the bookkeeping transformers adds when it round-trips a config
through :class:`~transformers.AutoConfig`, which every production load does.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from max.pipelines.speculative.config import SpeculativeConfig
from transformers import PreTrainedConfig

__all__ = [
    "K3_BLOCK_SIZE",
    "K3DSparkDraftConfig",
    "k3_dspark_draft_width",
    "parse_k3_dspark_config",
    "yarn_get_mscale",
]

K3_BLOCK_SIZE = 7
"""The widest block the published DSpark checkpoints were trained at.

DSpark's DeepSpec supervision predicts every block slot -- not DFlash's
masked-anchor scheme -- and both the K3 and the K3.1 checkpoint train a
7-slot block. The K3.1 checkpoint declares it as ``block_size``; the K3
checkpoint names no width, so 7 is its declared default here. A build may
serve a narrower block (:func:`k3_dspark_draft_width`), never a wider one.
"""

_FULL_ATTENTION = "full_attention"
_SLIDING_ATTENTION = "sliding_attention"

_INERT_KEYS: dict[str, str] = {
    # Tokenizer ids. This module never tokenizes: the pairing embeds the
    # anchor the target committed, and the block's filler is `mask_token_id`.
    "bos_token_id": "tokenizer",
    "eos_token_id": "tokenizer",
    "pad_token_id": "tokenizer",
    # Weight-initialisation only; a served drafter loads every weight.
    "initializer_range": "weight initialisation",
    # Provenance of the training config that produced the checkpoint.
    "_torchspec_version": "provenance",
}
"""Checkpoint keys no part of this drafter can read, and why."""

_TRANSFORMERS_KEYS = frozenset(
    {
        "_name_or_path",
        "chunk_size_feed_forward",
        "id2label",
        "is_encoder_decoder",
        "label2id",
        "output_attentions",
        "output_hidden_states",
        "problem_type",
        "return_dict",
        "transformers_version",
    }
)
"""Bookkeeping ``PreTrainedConfig`` adds, so an ``AutoConfig`` round trip keeps
them and the parse must tolerate them. They describe no model behaviour."""

_HANDLED_KEYS = frozenset(
    {
        "architectures",
        "attention_bias",
        "attention_dropout",
        "block_size",
        "confidence_head_with_markov",
        "dflash_config",
        "draft_vocab_size",
        "dtype",
        "enable_confidence_head",
        "full_attention_causal",
        "head_dim",
        "hidden_act",
        "hidden_size",
        "intermediate_size",
        "is_causal",
        "kv_lora_rank",
        "layer_types",
        "markov_head_type",
        "markov_rank",
        "mask_token_id",
        "max_position_embeddings",
        "mla_use_nope",
        "mla_use_output_gate",
        "mla_use_qk_norm",
        "model_type",
        "num_attention_heads",
        "num_hidden_layers",
        "num_key_value_heads",
        "num_target_layers",
        "q_lora_rank",
        "qk_head_dim",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
        "rms_norm_eps",
        "rope_interleave",
        "rope_parameters",
        "rope_scaling",
        "rope_theta",
        "sample_from_anchor",
        "sliding_window",
        "sliding_window_non_causal",
        "target_hidden_size",
        "target_layer_ids",
        "target_num_hidden_layers",
        "tie_word_embeddings",
        "torch_dtype",
        "use_cache",
        "use_sliding_window",
        "v_head_dim",
        "vocab_size",
    }
)
"""Every config key this package reads or validates.

``max_position_embeddings`` is the one the parse leaves to the arch config
(``model_config.K3DSparkDraftArchConfig``), which reads it as the drafter's
length bound.
"""

_DFLASH_KEYS = frozenset({"causal", "use_swa", "swa_window_size"})
"""``dflash_config`` keys this drafter reads: the causal flag and the sliding
window it must never be asked for."""


@dataclass(frozen=True)
class K3DSparkDraftConfig:
    """The DSpark draft's hyperparameters, from its checkpoint config."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    vocab_size: int
    mask_token_id: int
    target_layer_ids: tuple[int, ...]
    """The target layers whose outputs the draft taps, post-layer (no shift)."""
    num_target_layers: int
    """The target depth the drafter was trained against (93 for Kimi K3/K3.1).

    Read from the checkpoint's ``target_num_hidden_layers``, not its
    ``num_target_layers`` key (which counts the taps); the spec-decode
    pairing gate compares it with the served target's depth, and the
    parser bounds ``target_layer_ids`` by it.
    """
    markov_rank: int
    rms_norm_eps: float
    rope_theta: float
    rope_factor: float
    rope_original_max_position_embeddings: int
    rope_beta_fast: float
    rope_beta_slow: float
    rope_mscale: float
    rope_mscale_all_dim: float
    trained_block_size: int = K3_BLOCK_SIZE
    """The widest block the checkpoint was trained at (its ``block_size``)."""
    block_size: int = K3_BLOCK_SIZE
    """The block width this build runs, and so the tokens one step drafts.

    ``num_speculative_tokens`` when the pipeline names one, else the
    checkpoint's trained width: DSpark predicts every slot of the block, so
    a narrower block drafts fewer tokens off the same weights. A build may
    never widen it past :attr:`trained_block_size`.
    """
    causal: bool = False
    """Whether the block's rows attend causally, self included.

    K3's checkpoint leaves the block bidirectional inside itself
    (``dflash_config`` absent); K3.1's declares ``causal: true``, which makes
    block row *i* see the context and block rows ``0..i``.
    """
    rope_interleave: bool = True
    """Whether the rope slice rotates adjacent pairs (``true``) or halves.

    Both published checkpoints interleave; the fused rope kernel's table
    layout is the interleaved one.
    """
    attn_factor: float | None = None
    """The K3.1 checkpoint's rope-magnitude field, checked, never applied.

    The reference draft MLA builds its table from ``mscale`` and
    ``mscale_all_dim`` alone, so :attr:`attention_scale` and
    :func:`~.dspark.k3_dspark_yarn_freqs_cis` already carry the whole
    correction; ``attn_factor`` reaches neither. The K3.1 value is exactly
    the reciprocal of the table's mscale, and the parser refuses any other
    value rather than drop a correction nobody applied.
    """
    enable_confidence_head: bool = False
    """Whether the checkpoint carries the acceptance-confidence head.

    The weights are dropped (nothing in a block driver's proposal reads
    them): adaptive proposal lengths are the only thing the head drives and
    this pipeline drafts a fixed block.
    """

    @property
    def q_head_dim(self) -> int:
        """The per-head query width: nope plus rope."""
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def num_context_features(self) -> int:
        """How many target taps the ``context_proj`` consumes."""
        return len(self.target_layer_ids)

    @property
    def rope_table_mscale(self) -> float:
        """The magnitude the drafter's cos/sin table carries."""
        return yarn_get_mscale(
            self.rope_factor, self.rope_mscale
        ) / yarn_get_mscale(self.rope_factor, self.rope_mscale_all_dim)

    @property
    def attention_scale(self) -> float:
        """The softmax scale: YaRN mscale squared over ``sqrt(q_head_dim)``.

        The mscale is ``mscale_all_dim``'s, not ``mscale``'s: the table
        carries their ratio (:attr:`rope_table_mscale`) and the softmax
        carries ``mscale_all_dim`` squared, as the reference draft MLA does.
        K3 declares both fields 1.0, so the ratio is 1.0 and the correction
        rides the scale alone; K3.1 declares ``mscale_all_dim: 0.0``, so the
        table carries the whole 1.35 and the scale falls to
        ``1/sqrt(q_head_dim)``.
        """
        mscale = yarn_get_mscale(self.rope_factor, self.rope_mscale_all_dim)
        return (mscale * mscale) / math.sqrt(self.q_head_dim)


def yarn_get_mscale(scale: float, mscale: float) -> float:
    """Returns the YaRN attention-magnitude correction."""
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _mapping(
    hf_config: PreTrainedConfig | Mapping[str, object],
) -> Mapping[str, object]:
    """Returns the config's fields, whether passed as a mapping or not."""
    if isinstance(hf_config, Mapping):
        return hf_config
    return hf_config.to_dict()


def _int(config: Mapping[str, object], key: str) -> int:
    if key not in config:
        raise ValueError(f"k3_dspark config is missing required key {key!r}.")
    value = config[key]
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(
            f"k3_dspark config {key!r}: expected int, got {value!r}"
        )
    return value


def _int_or(config: Mapping[str, object], key: str, default: int) -> int:
    return _int(config, key) if key in config else default


def _float_or(config: Mapping[str, object], key: str, default: float) -> float:
    if key not in config:
        return default
    value = config[key]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(
            f"k3_dspark config {key!r}: expected number, got {value!r}"
        )
    return float(value)


def _bool_or(config: Mapping[str, object], key: str, default: bool) -> bool:
    value = config.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(
            f"k3_dspark config {key!r}: expected bool, got {value!r}"
        )
    return value


def _int_tuple(config: Mapping[str, object], key: str) -> tuple[int, ...]:
    if key not in config:
        raise ValueError(f"k3_dspark config is missing required key {key!r}.")
    value = config[key]
    if not isinstance(value, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    ):
        raise ValueError(
            f"k3_dspark config {key!r}: expected ints, got {value!r}"
        )
    return tuple(value)


def _rope(config: Mapping[str, object]) -> Mapping[str, object]:
    """Returns the rope parameters, from either name a config gives them under.

    A config that carries ``rope_parameters: null`` (as a normalized
    config.json can) falls back to ``rope_scaling``, as the reference does.
    """
    value = config.get("rope_parameters")
    if value is None:
        value = config.get("rope_scaling")
    if not isinstance(value, Mapping):
        return {}
    return value


def _refuse_unknown_keys(config: Mapping[str, object]) -> None:
    """Raises on a key this parser neither reads nor declares inert.

    A knob the drafter drops cannot surface anywhere else: the checkpoint
    loads, the block runs, and only the drafts are quietly wrong.
    """
    known = _HANDLED_KEYS | _TRANSFORMERS_KEYS | frozenset(_INERT_KEYS)
    unknown = sorted(key for key in config if key not in known)
    if unknown:
        raise ValueError(
            "The k3_dspark config carries keys this drafter does not"
            f" implement: {unknown}. Every field a checkpoint declares must"
            " be honored or refused here, never dropped."
        )


def _dflash(config: Mapping[str, object]) -> dict[str, object]:
    """Returns ``dflash_config``, refusing the keys nothing reads."""
    value = config.get("dflash_config")
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(
            f"k3_dspark config 'dflash_config': expected a mapping, got {value!r}"
        )
    unknown = sorted(key for key in value if key not in _DFLASH_KEYS)
    if unknown:
        raise ValueError(
            "The k3_dspark config's dflash_config carries keys this drafter"
            f" does not implement: {unknown}."
        )
    if value.get("use_swa") or value.get("swa_window_size") is not None:
        raise ValueError(
            "The k3_dspark drafter implements no sliding-window block"
            " attention; dflash_config.use_swa / swa_window_size are refused."
        )
    return dict(value)


def _layer_types(config: Mapping[str, object]) -> tuple[str, ...]:
    """Returns ``layer_types``, refusing the layer kinds nothing builds."""
    value = config.get("layer_types")
    if value is None:
        return ()
    if not isinstance(value, list) or not all(
        isinstance(item, str) for item in value
    ):
        raise ValueError(
            f"k3_dspark config 'layer_types': expected strings, got {value!r}"
        )
    refused = sorted({item for item in value if item != _FULL_ATTENTION})
    if refused:
        raise ValueError(
            "The k3_dspark drafter builds only full_attention layers;"
            f" layer_types names {refused}."
        )
    return tuple(value)


def _layer_causal(
    config: Mapping[str, object],
    layer_types: tuple[str, ...],
    dflash: Mapping[str, object],
) -> bool:
    """Resolves the block's causality, in the reference's order of precedence.

    A top-level ``is_causal`` wins, then ``dflash_config.causal``, then the
    layer's own type, where a sliding layer is the causal one. Only the last
    rule can differ per layer and :func:`_layer_types` has already refused
    every layer kind but ``full_attention``, so the block runs one mask.
    """
    if "is_causal" in config:
        return _bool_or(config, "is_causal", False)
    if "causal" in dflash:
        value = dflash["causal"]
        if not isinstance(value, bool):
            raise ValueError(
                "k3_dspark config 'dflash_config.causal': expected bool, got"
                f" {value!r}"
            )
        return value
    return any(layer == _SLIDING_ATTENTION for layer in layer_types)


def parse_k3_dspark_config(
    hf_config: PreTrainedConfig | Mapping[str, object],
    *,
    num_speculative_tokens: int | None = None,
) -> K3DSparkDraftConfig:
    """Reads the ``k3_dspark`` checkpoint config.

    Args:
        hf_config: The draft checkpoint's config, as a mapping or as the
            ``AutoConfig`` production loads it through.
        num_speculative_tokens: The block width the pipeline serves, when it
            named one. Defaults to the checkpoint's trained width.

    Returns:
        The parsed config, whose ``block_size`` is the width to run.

    Raises:
        ValueError: If the config describes a drafter this implementation does
            not build, or names a width it was not trained for.
    """
    config = _mapping(hf_config)
    if config.get("model_type") != "k3_dspark":
        raise ValueError(
            "The Kimi K3 DSpark draft requires model_type k3_dspark, got"
            f" {config.get('model_type')!r}."
        )
    _refuse_unknown_keys(config)
    architectures = config.get("architectures")
    if architectures is not None and (
        not isinstance(architectures, list)
        or "K3DSparkModel" not in architectures
    ):
        raise ValueError(
            "The Kimi K3 DSpark draft requires the K3DSparkModel"
            f" architecture, got {architectures!r}."
        )
    if config.get("markov_head_type", "vanilla") != "vanilla":
        raise ValueError(
            "The Kimi K3 DSpark draft's Markov head must be 'vanilla', got"
            f" {config.get('markov_head_type')!r}."
        )
    if not _int_or(config, "markov_rank", 0):
        raise ValueError(
            "The Kimi K3 DSpark draft config declares no markov_rank."
        )
    if _bool_or(config, "mla_use_output_gate", False):
        raise ValueError(
            "The Kimi K3 DSpark draft has no output gate; the published"
            " checkpoint carries no gate weights."
        )
    if _bool_or(config, "mla_use_nope", False):
        raise ValueError(
            "The Kimi K3 DSpark draft applies yarn RoPE to its rope slice."
        )
    if _bool_or(config, "mla_use_qk_norm", False):
        raise ValueError(
            "The Kimi K3 DSpark draft applies no qk norm; the published"
            " checkpoint carries no such weights."
        )
    rope = _rope(config)
    if rope.get("rope_type", rope.get("type")) != "yarn":
        raise ValueError(
            "The Kimi K3 DSpark draft requires yarn rope_scaling, got"
            f" {rope!r}."
        )
    if not _bool_or(config, "rope_interleave", True):
        raise ValueError(
            "The Kimi K3 DSpark draft rotates interleaved pairs"
            " (rope_interleave: true); a split-half table is not built."
        )
    hidden_size = _int(config, "hidden_size")
    num_layers = _int(config, "num_hidden_layers")
    num_heads = _int(config, "num_attention_heads")
    if _int_or(config, "num_key_value_heads", num_heads) != num_heads:
        raise ValueError(
            "The Kimi K3 DSpark draft's MLA caches one latent KV per token, so"
            " num_key_value_heads must equal its"
            f" {num_heads} query heads; got"
            f" {config.get('num_key_value_heads')!r}."
        )
    qk_nope_head_dim = _int(config, "qk_nope_head_dim")
    qk_rope_head_dim = _int(config, "qk_rope_head_dim")
    q_head_dim = qk_nope_head_dim + qk_rope_head_dim
    declared_qk = _int_or(config, "qk_head_dim", q_head_dim)
    if declared_qk != q_head_dim:
        raise ValueError(
            f"The Kimi K3 DSpark draft's qk_head_dim must be nope + rope"
            f" ({q_head_dim}); the checkpoint declares {declared_qk}."
        )
    declared_head_dim = _int_or(config, "head_dim", qk_rope_head_dim)
    if declared_head_dim != qk_rope_head_dim:
        raise ValueError(
            f"The Kimi K3 DSpark draft's head_dim must be its rope slice"
            f" ({qk_rope_head_dim}); the checkpoint declares"
            f" {declared_head_dim}."
        )
    vocab_size = _int(config, "vocab_size")
    draft_vocab_size = _int_or(config, "draft_vocab_size", vocab_size)
    if draft_vocab_size != vocab_size:
        raise ValueError(
            "The Kimi K3 DSpark draft shares its target's embedding and LM"
            f" head, so draft_vocab_size ({draft_vocab_size}) must equal"
            f" vocab_size ({vocab_size})."
        )
    if _bool_or(config, "attention_bias", False):
        raise ValueError(
            "The Kimi K3 DSpark draft's projections carry no bias; got"
            " attention_bias: true."
        )
    if _float_or(config, "attention_dropout", 0.0) != 0.0:
        raise ValueError(
            "The Kimi K3 DSpark draft runs no attention dropout; got"
            f" attention_dropout {config.get('attention_dropout')!r}."
        )
    hidden_act = config.get("hidden_act")
    if hidden_act is not None and hidden_act != "silu":
        raise ValueError(
            f"The Kimi K3 DSpark draft's MLP is SiLU-gated; got {hidden_act!r}."
        )
    if _bool_or(config, "tie_word_embeddings", False):
        raise ValueError(
            "The Kimi K3 DSpark draft owns its embedding and borrows its"
            " target's LM head, so it cannot tie them; got"
            " tie_word_embeddings: true."
        )
    declared_dtype = config.get("torch_dtype", config.get("dtype"))
    if declared_dtype is not None and not str(declared_dtype).endswith(
        "bfloat16"
    ):
        raise ValueError(
            "The Kimi K3 DSpark draft is built at bfloat16; the checkpoint"
            f" declares {declared_dtype!r}."
        )
    if not _bool_or(config, "use_cache", True):
        raise ValueError(
            "The Kimi K3 DSpark draft attends over its own paged cache; got"
            " use_cache: false."
        )
    if (
        _bool_or(config, "use_sliding_window", False)
        or config.get("sliding_window") is not None
    ):
        raise ValueError(
            "The Kimi K3 DSpark draft implements no sliding-window block"
            " attention; got sliding_window"
            f" {config.get('sliding_window')!r}."
        )
    if _bool_or(config, "sliding_window_non_causal", False):
        raise ValueError(
            "The Kimi K3 DSpark draft implements no sliding-window block"
            " attention; got sliding_window_non_causal: true."
        )
    sample_from_anchor = _bool_or(config, "sample_from_anchor", True)
    if not sample_from_anchor:
        raise ValueError(
            "The Kimi K3 DSpark drafter samples the block from its anchor"
            " (sample_from_anchor: true), the layout its checkpoints were"
            " trained at; the 1+N fill-in layout is not built."
        )
    dflash = _dflash(config)
    layer_types = _layer_types(config)
    if layer_types and len(layer_types) != num_layers:
        raise ValueError(
            f"k3_dspark config 'layer_types' names {len(layer_types)} layers,"
            f" but the draft has {num_layers}."
        )
    causal = _layer_causal(config, layer_types, dflash)
    if (
        "full_attention_causal" in config
        and _bool_or(config, "full_attention_causal", causal) != causal
    ):
        raise ValueError(
            "k3_dspark config 'full_attention_causal' disagrees with the"
            f" dflash_config / layer_types causality ({causal}); the block"
            " runs one mask."
        )
    trained_block_size = _int_or(config, "block_size", K3_BLOCK_SIZE)
    if trained_block_size != K3_BLOCK_SIZE:
        raise ValueError(
            "The Kimi K3 DSpark checkpoints were trained at block_size"
            f" {K3_BLOCK_SIZE}; got {trained_block_size}."
        )
    block_size = _block_width(trained_block_size, num_speculative_tokens)
    rope_factor = _float_or(rope, "factor", 1.0)
    rope_mscale = _float_or(rope, "mscale", 1.0)
    rope_mscale_all_dim = _float_or(rope, "mscale_all_dim", 0.0)
    attn_factor = _attn_factor(
        rope, rope_factor, rope_mscale, rope_mscale_all_dim
    )
    target_layer_ids = _int_tuple(config, "target_layer_ids")
    target_depth = _int(config, "target_num_hidden_layers")
    if any(not 0 <= layer < target_depth for layer in target_layer_ids):
        raise ValueError(
            "The Kimi K3 DSpark draft's target_layer_ids must index the"
            f" {target_depth} layers of the target it declares"
            f" (target_num_hidden_layers); got {list(target_layer_ids)}."
        )
    # The reference sizes context_proj's input at num_target_layers *
    # target_hidden_size, while the module concatenates the tapped rows
    # at the draft's own width: len(target_layer_ids) * hidden_size. The
    # published checkpoints' values agree, so refuse the variants whose
    # would not, here rather than at the first weight load.
    target_hidden_size = _int_or(config, "target_hidden_size", hidden_size)
    if target_hidden_size != hidden_size:
        raise ValueError(
            "The Kimi K3 DSpark draft projects its target's taps at its"
            f" own hidden_size {hidden_size}, but the checkpoint declares"
            f" target_hidden_size {target_hidden_size}."
        )
    trained_taps = _int(config, "num_target_layers")
    if trained_taps != len(target_layer_ids):
        raise ValueError(
            "The Kimi K3 DSpark draft reads len(target_layer_ids)="
            f"{len(target_layer_ids)} taps, but the checkpoint declares"
            f" num_target_layers={trained_taps}."
        )
    return K3DSparkDraftConfig(
        hidden_size=hidden_size,
        intermediate_size=_int(config, "intermediate_size"),
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        q_lora_rank=_int(config, "q_lora_rank"),
        kv_lora_rank=_int(config, "kv_lora_rank"),
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        v_head_dim=_int(config, "v_head_dim"),
        vocab_size=vocab_size,
        mask_token_id=_int(config, "mask_token_id"),
        target_layer_ids=target_layer_ids,
        num_target_layers=target_depth,
        markov_rank=_int(config, "markov_rank"),
        rms_norm_eps=_float_or(config, "rms_norm_eps", 1e-5),
        # The reference resolves the base top-level first, then the rope
        # dict, then its own 10000.0 default; follow it exactly.
        rope_theta=_float_or(
            config, "rope_theta", _float_or(rope, "rope_theta", 10000.0)
        ),
        rope_factor=rope_factor,
        rope_original_max_position_embeddings=_int_or(
            rope, "original_max_position_embeddings", 32768
        ),
        rope_beta_fast=_float_or(rope, "beta_fast", 32.0),
        rope_beta_slow=_float_or(rope, "beta_slow", 1.0),
        rope_mscale=rope_mscale,
        # 0.0 when a yarn config omits it, deliberately not 1.0: at 0.0 the
        # mscale correction rides the cos/sin tables and the scale falls to
        # 1/sqrt(q_head_dim).
        rope_mscale_all_dim=rope_mscale_all_dim,
        trained_block_size=trained_block_size,
        block_size=block_size,
        causal=causal,
        rope_interleave=True,
        attn_factor=attn_factor,
        enable_confidence_head=_bool_or(
            config, "enable_confidence_head", False
        ),
    )


def _attn_factor(
    rope: Mapping[str, object],
    rope_factor: float,
    rope_mscale: float,
    rope_mscale_all_dim: float,
) -> float | None:
    """Checks the K3.1 rope-magnitude field against the table this build uses.

    Neither the reference draft MLA nor this module applies ``attn_factor``:
    the table carries ``mscale / mscale_all_dim`` and the softmax
    ``mscale_all_dim`` squared. The K3.1 checkpoint's value is exactly the
    reciprocal of that table's mscale, so accepting it claims nothing new;
    any other value would be a correction no engine in the chain applies, and
    is refused by name instead.
    """
    if "attn_factor" not in rope:
        return None
    value = _float_or(rope, "attn_factor", 0.0)
    table_mscale = yarn_get_mscale(rope_factor, rope_mscale) / yarn_get_mscale(
        rope_factor, rope_mscale_all_dim
    )
    expected = 1.0 / table_mscale
    if not math.isclose(value, expected, rel_tol=1e-6):
        raise ValueError(
            "The Kimi K3 DSpark drafter reads its rope magnitude from"
            " mscale / mscale_all_dim only, so the checkpoint's attn_factor"
            f" {value!r} would be dropped; this build applies none, and the"
            f" field only matches when it is the reciprocal of the table's"
            f" mscale ({expected!r})."
        )
    return value


def _block_width(trained: int, requested: int | None) -> int:
    """Resolves the block width to serve: the request, bounded by training.

    Raises:
        ValueError: If the request is not a width this checkpoint was trained
            to predict.
    """
    if requested is None:
        return trained
    if not isinstance(requested, int) or isinstance(requested, bool):
        raise ValueError(
            f"num_speculative_tokens: expected int, got {requested!r}"
        )
    if not 1 <= requested <= trained:
        raise ValueError(
            "The Kimi K3 DSpark draft predicts every slot of a block at most"
            f" {trained} wide (its trained block_size), so"
            f" num_speculative_tokens must be in 1..{trained}; got"
            f" {requested}."
        )
    return requested


def k3_dspark_draft_width(
    speculative: SpeculativeConfig,
    target_huggingface_config: PreTrainedConfig | None,
    draft_huggingface_config: PreTrainedConfig | Mapping[str, object] | None,
) -> int:
    """Returns the draft width this checkpoint serves at.

    Every block slot drafts, so the width is the block size the pipeline
    asks for, or the checkpoint's trained width when it asks for none
    (7 for both published checkpoints). A narrower block is legal -- the
    K3.1 recipe serves 5 off the 7-slot checkpoint -- and a wider one is not.

    Raises:
        ValueError: If no draft config is given, or the requested width is
            one the checkpoint was not trained to predict.
    """
    del target_huggingface_config
    if draft_huggingface_config is None:
        raise ValueError("DSpark requires a draft model.")
    trained = _int_or(
        _mapping(draft_huggingface_config), "block_size", K3_BLOCK_SIZE
    )
    return _block_width(trained, speculative.num_speculative_tokens)
