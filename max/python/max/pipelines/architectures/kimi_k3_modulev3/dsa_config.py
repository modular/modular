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
"""Kimi K3.1's ``dsa_config``, parsed once at config time.

Both the model (which builds the gated DSA layers) and the architecture config
(which builds their cache leaves) need this type, and the two modules cannot
import each other, so it lives here. Parsing is also where every knob this
package does not honor fails -- at config parse, by name, rather than at the
first forward.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from max.dtype import DType

from ..deepseekV3_2_modulev3.model_config import (
    resolve_indexer_cache_dtypes,
    resolve_indexer_types,
)

__all__ = ["KimiDSAConfig", "KimiIndexKNormType"]

KimiIndexKNormType = Literal["rmsnorm", "layernorm"]
"""The K normalisations ``dsa_config.index_k_norm_type`` may name."""

# The K normalisation this package honors. The reused indexer's key norm is the
# bias-full LayerNorm, so a checkpoint stating ``rmsnorm`` would need that class
# parametrized first and is refused by name.
_KIMI_INDEX_K_NORM_TYPES: tuple[KimiIndexKNormType, ...] = ("layernorm",)

# The `dsa_config` keys this package reads. Anything else is a knob the
# checkpoint sets and we would ignore silently, so it fails at parse.
_DSA_CONFIG_KNOBS = frozenset(
    {
        "dsa_layers",
        "index_topk",
        "index_head_dim",
        "index_num_heads",
        "index_rope_dim",
        "index_k_norm_type",
        "index_topk_freq",
        "index_skip_topk_offset",
    }
)

# The `index_skip_topk_offset` values this package accepts: the checkpoint's
# own 1. The field is checkpoint-schema parity -- neither reference engine
# reads it at inference, so parsing and asserting it is all we do. It cannot
# change which keys are selected here anyway: at `index_topk_freq == 1` the
# per-layer schedule is offset-independent, and the selection is `index_topk`
# deep over the visible positions with no offset applied.
_DSA_SKIP_TOPK_OFFSETS = frozenset({1})

# The FP8 indexer quantizes its query and keys in this many elements, so the
# indexer head dim must be a whole number of blocks (`indexer.py::act_quant`).
_INDEXER_QUANT_BLOCK = 128


def _config_field(config: object, name: str, default: object = None) -> object:
    """Reads ``name`` off a config that may be a parsed dict or an object.

    The registry path hands :meth:`KimiDSAConfig.from_dsa_config` an
    ``AutoConfig``, whose ``text_config`` reads by attribute; the parsed
    ``config.json`` dict that ``model.py`` consumes reads by key. Both shapes
    reach the same parse, so both work.
    """
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def _dsa_knob(dsa_config: Mapping[str, object], name: str) -> object:
    """Returns one required ``dsa_config`` knob, naming it when it is absent."""
    if name not in dsa_config:
        raise ValueError(
            "Kimi K3.1: text_config.dsa_config is missing the required knob"
            f" {name!r}."
        )
    return dsa_config[name]


def _dsa_int(dsa_config: Mapping[str, object], name: str) -> int:
    """Returns one required integer knob, naming it when it is not an integer."""
    value = _dsa_knob(dsa_config, name)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(
            f"Kimi K3.1: text_config.dsa_config.{name} must be an integer;"
            f" got {value!r}."
        )
    return value


def _dsa_int_tuple(
    dsa_config: Mapping[str, object], name: str
) -> tuple[int, ...]:
    """Returns one required integer list, naming it when it is not one."""
    value = _dsa_knob(dsa_config, name)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(
            f"Kimi K3.1: text_config.dsa_config.{name} must be a list of"
            f" integers; got {value!r}."
        )
    out: list[int] = []
    for item in value:
        if not isinstance(item, int) or isinstance(item, bool):
            raise ValueError(
                f"Kimi K3.1: text_config.dsa_config.{name} must hold integers;"
                f" got {item!r}."
            )
        out.append(item)
    return tuple(out)


def _dsa_str(dsa_config: Mapping[str, object], name: str) -> str:
    """Returns one required string knob, naming it when it is not a string."""
    value = _dsa_knob(dsa_config, name)
    if not isinstance(value, str):
        raise ValueError(
            f"Kimi K3.1: text_config.dsa_config.{name} must be a string;"
            f" got {value!r}."
        )
    return value


class _IndexerScheduleSource:
    """Presents K3.1's knobs where the reused indexer-schedule resolver reads them.

    ``resolve_indexer_types`` (DeepSeek-V3.2's) decides, per decoder layer,
    whether the layer runs its own lightning indexer or reuses the previous
    full layer's selection. It reads four fields off a config object;
    K3.1 states the last two under ``text_config.dsa_config`` and so has no
    top-level spelling of them. Handing it this view keeps the schedule a
    product of that one function rather than a second copy of its rule.
    """

    def __init__(
        self, text_config: object, dsa_config: Mapping[str, object]
    ) -> None:
        self.indexer_types = _config_field(text_config, "indexer_types")
        self.index_topk_pattern = _config_field(
            text_config, "index_topk_pattern"
        )
        self.index_topk_freq = dsa_config["index_topk_freq"]
        self.index_skip_topk_offset = dsa_config["index_skip_topk_offset"]


@dataclass(frozen=True, kw_only=True)
class KimiDSAConfig:
    """Kimi K3.1's gated DeepSeek-style sparse attention, from ``dsa_config``.

    Every full-attention layer of a K3.1 checkpoint is a gated MLA layer whose
    latent attention reads the top-k keys a lightning indexer selects, instead
    of every causal key. This type carries the knobs that decide how, named
    after the checkpoint's own ``text_config.dsa_config`` keys so a reader can
    line them up field by field; the layer math itself lives in
    :mod:`~.layers`, over the reused
    :class:`~max.pipelines.architectures.deepseekV3_2_modulev3.layers.indexer.Indexer`.

    :meth:`from_dsa_config` is the only constructor, and it is also where every
    knob this package does not honor fails.
    """

    layer_indices: tuple[int, ...]
    """The DSA layers, 0-indexed, one per full-attention layer.

    The checkpoint states them 1-based under ``dsa_config.dsa_layers`` and the
    parse converts once, so every consumer (the decoder's layer loop, the
    indexer cache's slot, the weight map) reads the same 0-based numbers as
    ``full_attn_layer_indices``.
    """

    index_topk: int
    """Keys each query attends to (2048 on K3.1)."""

    index_head_dim: int
    """Per-head width of the indexer's query and keys (128)."""

    index_num_heads: int
    """Indexer heads, all replicated on every TP rank (32)."""

    index_rope_dim: int
    """RoPE width of the indexer's query and keys; only 0 is honored."""

    index_k_norm_type: KimiIndexKNormType
    """The indexer K's normalisation; only the bias-full ``layernorm``."""

    index_topk_freq: int
    """How many layers apart the indexer runs; only 1 is honored."""

    index_skip_topk_offset: int
    """Checkpoint-schema parity field, parsed and never acted on.

    Only the value 1 is honored (see :data:`_DSA_SKIP_TOPK_OFFSETS`).
    """

    indexer_types: tuple[str, ...]
    """Per decoder layer, ``"full"`` or ``"shared"``, 0-indexed.

    Resolved by DeepSeek-V3.2's ``resolve_indexer_types``, not re-derived.
    """

    indexer_cache_dtypes: tuple[DType, DType]
    """``(values, scales)`` storage dtypes of the indexer's K cache.

    Resolved through DeepSeek-V3.2's ``resolve_indexer_cache_dtypes``, so the
    cache a K3.1 graph allocates cannot disagree with the same indexer's
    DeepSeek-V3.2 leaf about how it is stored.
    """

    @classmethod
    def from_dsa_config(
        cls,
        dsa_config: Mapping[str, object] | None,
        *,
        text_config: object,
        num_hidden_layers: int,
        full_attn_layers: Sequence[int],
    ) -> KimiDSAConfig | None:
        """Parses ``text_config.dsa_config``, or returns ``None`` for K3.

        Args:
            dsa_config: The checkpoint's ``dsa_config`` mapping, or ``None``
                when the checkpoint has none (every K3 checkpoint).
            text_config: The text sub-config, a dict or an object: K3.1 also
                states the indexer's per-layer schedule's inputs there.
            num_hidden_layers: Decoder layers, which the schedule spans.
            full_attn_layers: ``linear_attn_config.full_attn_layers``,
                1-indexed as the checkpoint states it, which ``dsa_layers``
                must equal exactly.

        Returns:
            The parsed config, or ``None`` when the checkpoint declares no
            ``dsa_config``.

        Raises:
            ValueError: If a knob is unknown, missing, or holds a value this
                architecture does not honor, or if ``dsa_layers`` is not the
                full-attention layer list exactly. Every message names the
                knob.
        """
        if dsa_config is None:
            return None

        unknown = sorted(set(dsa_config) - _DSA_CONFIG_KNOBS)
        if unknown:
            raise ValueError(
                "Kimi K3.1: text_config.dsa_config sets knob(s) this"
                f" architecture does not honor: {', '.join(unknown)}."
            )

        dsa_layers = _dsa_int_tuple(dsa_config, "dsa_layers")
        declared_full = tuple(int(layer) for layer in full_attn_layers)
        if dsa_layers != declared_full:
            raise ValueError(
                "Kimi K3.1: dsa_config.dsa_layers must equal"
                " linear_attn_config.full_attn_layers; got dsa_layers="
                f"{list(dsa_layers)} and full_attn_layers="
                f"{list(declared_full)}."
            )

        index_rope_dim = _dsa_int(dsa_config, "index_rope_dim")
        if index_rope_dim != 0:
            raise ValueError(
                "Kimi K3.1: dsa_config.index_rope_dim="
                f"{index_rope_dim} is not honored; the indexer runs without"
                " RoPE, so 0 is the only supported width."
            )

        index_topk_freq = _dsa_int(dsa_config, "index_topk_freq")
        if index_topk_freq != 1:
            raise ValueError(
                "Kimi K3.1: dsa_config.index_topk_freq="
                f"{index_topk_freq} is not honored; 1 is the only supported"
                " value, because every DSA layer selects its own top-k."
            )

        index_skip_topk_offset = _dsa_int(dsa_config, "index_skip_topk_offset")
        if index_skip_topk_offset not in _DSA_SKIP_TOPK_OFFSETS:
            raise ValueError(
                "Kimi K3.1: dsa_config.index_skip_topk_offset="
                f"{index_skip_topk_offset} is not supported; the supported"
                f" set is {sorted(_DSA_SKIP_TOPK_OFFSETS)}."
            )

        index_k_norm_type = _dsa_str(dsa_config, "index_k_norm_type")
        if index_k_norm_type not in _KIMI_INDEX_K_NORM_TYPES:
            raise ValueError(
                "Kimi K3.1: dsa_config.index_k_norm_type="
                f"{index_k_norm_type!r} is not honored; the supported values"
                f" are {list(_KIMI_INDEX_K_NORM_TYPES)}. A bias-free RMS norm"
                " would need the reused Indexer parametrized first."
            )
        # The check above is what makes the cast sound: `KimiIndexKNormType`
        # is the literal union of exactly these strings.
        index_k_norm: KimiIndexKNormType = cast(
            KimiIndexKNormType, index_k_norm_type
        )

        index_head_dim = _dsa_int(dsa_config, "index_head_dim")
        if index_head_dim % _INDEXER_QUANT_BLOCK:
            raise ValueError(
                "Kimi K3.1: dsa_config.index_head_dim="
                f"{index_head_dim} is not honored; the indexer quantizes its"
                f" query and keys in {_INDEXER_QUANT_BLOCK}-element blocks, so"
                " the head dim must be a whole number of them."
            )

        # K3.1 also states the indexer's schedule inputs, then the schedule
        # itself is DeepSeek-V3.2's rule rather than a second copy of it.
        indexer_types = tuple(
            resolve_indexer_types(
                _IndexerScheduleSource(text_config, dsa_config),
                num_hidden_layers,
            )
        )
        if len(indexer_types) != num_hidden_layers:
            raise ValueError(
                "Kimi K3.1: the indexer schedule covers"
                f" {len(indexer_types)} layers but the model has"
                f" {num_hidden_layers}; check text_config.indexer_types."
            )
        # The checkpoint states its layers 1-based; this is the one place
        # that converts.
        layer_indices = tuple(layer - 1 for layer in dsa_layers)
        for layer in layer_indices:
            if indexer_types[layer] != "full":
                raise ValueError(
                    "Kimi K3.1: the indexer schedule runs layer"
                    f" {layer + 1} as {indexer_types[layer]!r}, so it"
                    " would reuse another layer's selection; every DSA"
                    " layer must run its own indexer. Check"
                    " text_config.indexer_types and index_topk_pattern."
                )

        return cls(
            layer_indices=layer_indices,
            index_topk=_dsa_int(dsa_config, "index_topk"),
            index_head_dim=index_head_dim,
            index_num_heads=_dsa_int(dsa_config, "index_num_heads"),
            index_rope_dim=index_rope_dim,
            index_k_norm_type=index_k_norm,
            index_topk_freq=index_topk_freq,
            index_skip_topk_offset=index_skip_topk_offset,
            indexer_types=indexer_types,
            indexer_cache_dtypes=resolve_indexer_cache_dtypes(),
        )

    @property
    def num_dsa_layers(self) -> int:
        """How many layers run a gated DSA instead of dense MLA."""
        return len(self.layer_indices)
