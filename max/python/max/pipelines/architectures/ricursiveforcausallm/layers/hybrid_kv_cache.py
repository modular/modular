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
"""Hybrid sliding/full KV cache: one paged cache per attention type.

Archs that interleave sliding-window and full attention layers get a
``MultiKVCacheParams`` tree with two children, ``"sliding_attention"``
(window-bounded) and ``"full_attention"`` (unbounded), each stacking
only its own layers.

Invariants:
    * Only ``sliding_attention``/``sliding_window`` map to the sliding
      child and ``full_attention`` to the full child; anything else
      raises. ``linear_attention``, ``conv``, ``chunked_attention``
      and the like are different cache kinds and must never be silently
      treated as "full".
    * ``layer_idx`` is indexed within each cache child, not globally:
      each child stacks only its own layers.
    * Both layer-type vocabularies occur: ``sliding_window`` (older
      configs) vs ``sliding_attention`` (transformers 5.x). Normalize,
      or a layer routes to a cache child that does not exist.
    * Children order is sliding then full: ``unflatten_basic_kv_tree``
      yields leaves in the ``from_params`` dict order; swapping the
      tuple silently feeds full layers the windowed cache.
    * ``head_dim`` must be explicit from the config when it is not
      hidden/heads, or the cache geometry corrupts.
    * A config whose layers are all one type should not build the
      hybrid tree; a zero-layer child is untested.
    * Keep the sliding mask per layer in the attention
      (``is_sliding`` -> sliding-window causal mask with
      ``local_window_size=sliding_window``); the cache window alone
      does not mask prefill.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from max import tree
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.common_layers.kv_cache import PagedCacheValues, kv_input_values
from max.nn.kv_cache import KVCacheParams, MultiKVCacheParams
from max.pipelines.lib import KVCacheConfig, PipelineConfig
from max.tensor import Tensor

SLIDING = "sliding_attention"
FULL = "full_attention"
_SLIDING_ALIASES = frozenset(
    {
        "sliding_attention",
        "sliding_window",
        "sliding",
        "local",
        "local_attention",
    }
)
_FULL_ALIASES = frozenset(
    {"full_attention", "full", "global", "global_attention", "attention"}
)


def alternating_sliding_first(num_layers: int) -> list[str]:
    """gemma2 (configs vintage 4.42 carry no list): even layers slide."""
    return [SLIDING if i % 2 == 0 else FULL for i in range(num_layers)]


def full_every(k: int, final_full: bool = True) -> Callable[[int], list[str]]:
    """Builds a full-every-k-th-layer default pattern, sliding between.

    The final layer is full too when ``final_full``.
    """

    def pattern(num_layers: int) -> list[str]:
        """Lays out k-periodic types over the decoder's layers."""
        return [
            FULL
            if (i % k == 0 or (final_full and i == num_layers - 1))
            else SLIDING
            for i in range(num_layers)
        ]

    return pattern


def normalize_layer_types(
    hf_cfg: Any,
    default: Callable[[int], list[str]] | None = None,
) -> list[str]:
    """Per-layer attention types in the engine's vocabulary.

    Accepts both vocabularies (``sliding_window``/``sliding_attention``)
    and raises on any type that is not a sliding or full alias.
    """
    num_layers = hf_cfg.num_hidden_layers
    raw = getattr(hf_cfg, "layer_types", None)
    if not raw:
        if default is None:
            raise ValueError(
                "config carries no layer_types and no default pattern was "
                "given (pass default=alternating_sliding_first / "
                "full_every(k))"
            )
        raw = default(num_layers)
    raw = list(raw)
    if len(raw) != num_layers:
        raise ValueError(
            f"layer_types covers {len(raw)} layers, config has {num_layers}"
        )
    out = []
    for t in raw:
        if t in _SLIDING_ALIASES:
            out.append(SLIDING)
        elif t in _FULL_ALIASES:
            out.append(FULL)
        else:
            raise ValueError(
                f"unknown layer type {t!r}: not a sliding/full attention "
                "alias (a different cache kind needs its own tree)"
            )
    return out


def hybrid_swa_full_kv_params(
    *,
    layer_types: Sequence[str],
    sliding_window: int,
    pipeline_config: PipelineConfig,
    devices: list[DeviceRef],
    kv_cache_config: KVCacheConfig,
    cache_dtype: DType,
    n_kv_heads: int,
    head_dim: int,
    allow_kv_head_replication: bool = False,
    sliding_n_kv_heads: int | None = None,
    sliding_head_dim: int | None = None,
    full_n_kv_heads: int | None = None,
    full_head_dim: int | None = None,
) -> MultiKVCacheParams:
    """Builds the ``sliding_attention`` + ``full_attention`` KV tree.

    Kept self-contained rather than importing a sibling architecture's
    helper, which drags its EP/TP machinery into the port. Tracks the
    shape of the stock hybrid helper, including the per-type head
    overrides for layers whose sliding and full entries differ in kv
    heads or head_dim.
    """
    sliding_layers = 0
    full_layers = 0
    for attention_type in layer_types:
        if attention_type == SLIDING:
            sliding_layers += 1
        elif attention_type == FULL:
            full_layers += 1
        else:
            raise ValueError(f"Unknown attention type: {attention_type}")

    num_spec_tokens = (
        (pipeline_config.speculative.num_speculative_tokens or 0)
        if pipeline_config.speculative
        else 0
    )
    speculative_method = (
        pipeline_config.speculative.speculative_method
        if pipeline_config.speculative
        else None
    )
    sliding_kv_params = kv_cache_config.to_params(
        dtype=cache_dtype,
        n_kv_heads=(
            n_kv_heads if sliding_n_kv_heads is None else sliding_n_kv_heads
        ),
        head_dim=head_dim if sliding_head_dim is None else sliding_head_dim,
        num_layers=sliding_layers,
        devices=devices,
        data_parallel_degree=pipeline_config.model.data_parallel_degree,
        speculative_method=speculative_method,
        num_draft_tokens=num_spec_tokens,
        allow_kv_head_replication=allow_kv_head_replication,
        window_size=sliding_window,
    )
    full_kv_params = kv_cache_config.to_params(
        dtype=cache_dtype,
        n_kv_heads=n_kv_heads if full_n_kv_heads is None else full_n_kv_heads,
        head_dim=head_dim if full_head_dim is None else full_head_dim,
        num_layers=full_layers,
        devices=devices,
        data_parallel_degree=pipeline_config.model.data_parallel_degree,
        speculative_method=speculative_method,
        num_draft_tokens=num_spec_tokens,
        allow_kv_head_replication=allow_kv_head_replication,
        window_size=None,
    )
    # Children order matters: unflatten_basic_kv_tree yields sliding first.
    return MultiKVCacheParams.from_params(
        {SLIDING: sliding_kv_params, FULL: full_kv_params}
    )


@dataclass(frozen=True)
class HybridLayerSlot:
    """Where layer i lives in the hybrid cache."""

    layer_type: str
    is_sliding: bool
    kv_params: KVCacheParams
    layer_idx_in_cache: int


def hybrid_layer_plan(
    kv_params: Any, layer_types: Sequence[str]
) -> list[HybridLayerSlot]:
    """Per-layer (type, leaf params, layer_idx WITHIN the child)."""
    if not isinstance(kv_params, MultiKVCacheParams):
        raise TypeError(
            "hybrid attention needs the Multi KV cache params; got "
            f"{type(kv_params).__name__}"
        )
    by_type: dict[str, KVCacheParams] = {}
    for key, leaf in kv_params.children.items():
        if not isinstance(leaf, KVCacheParams):
            raise TypeError(f"child {key!r} is not a KVCacheParams leaf")
        by_type[key] = leaf
    counts = {SLIDING: 0, FULL: 0}
    plan = []
    for t in layer_types:
        plan.append(
            HybridLayerSlot(
                layer_type=t,
                is_sliding=(t == SLIDING),
                kv_params=by_type[t],
                layer_idx_in_cache=counts[t],
            )
        )
        counts[t] += 1
    return plan


def unflatten_hybrid_kv(
    kv_params: Any, kv: tree.Tree[Tensor], tokens: Tensor
) -> tuple[PagedCacheValues, PagedCacheValues]:
    """Splits the shared KV tree into sliding and full cache values."""
    if not isinstance(kv_params, MultiKVCacheParams):
        raise TypeError(
            "hybrid attention needs the Multi KV cache params; got "
            f"{type(kv_params).__name__}"
        )
    kv_inputs = iter(kv_input_values(kv))
    sliding_inputs, full_inputs = kv_params.unflatten_basic_kv_tree(kv_inputs)
    return (
        PagedCacheValues.from_upstream(sliding_inputs, tokens.mapping),
        PagedCacheValues.from_upstream(full_inputs, tokens.mapping),
    )
