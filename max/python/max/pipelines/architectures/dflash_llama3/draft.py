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
"""The DFlash draft on ModuleV3.

The draft is a Qwen3-style transformer: per-head Q/K RMSNorm and non-causal
attention over its own KV cache. Each step it writes the K/V of
``hidden_norm(fc(taps))``, the target's captured layers projected to its
width, then runs one block ``[anchor, mask, ..., mask]`` through its layers.

It embeds the block and scores its drafts through its target's embedding and
head. The pairing puts the target's modules into its ``embed_tokens`` and
``lm_head`` slots before it compiles.

Weight names are the checkpoint's.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn import Embedding, Linear, Module, ModuleList, RMSNorm
from max.nn.attention_mask import MHAMaskVariant
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.linear import QKVLinear
from max.nn.common_layers.mlp import MLP
from max.nn.common_layers.rotary_embedding import RotaryEmbedding
from max.nn.kernels import flash_attention_ragged, rope_split_store_ragged
from max.nn.kv_cache import KVCacheParams
from max.nn.kv_cache import PagedCacheValues as PagedCacheGraphValues
from max.pipelines.lib.pipeline_variants.utils import get_rope_theta
from max.pipelines.speculative._dflash import parse_dflash_draft_hf_config
from max.tensor import Tensor, default_dtype

__all__ = [
    "DFlashLlama3Draft",
    "DFlashLlama3DraftConfig",
    "draft_head_dim",
]

_SLIDING = "sliding_attention"
_FULL = "full_attention"


def draft_head_dim(huggingface_config: Any) -> int:
    """Returns the checkpoint's ``head_dim``, or its hidden size per head."""
    head_dim = getattr(huggingface_config, "head_dim", None)
    if head_dim is not None:
        return int(head_dim)
    return int(
        huggingface_config.hidden_size // huggingface_config.num_attention_heads
    )


@dataclass(frozen=True)
class DFlashLlama3DraftConfig:
    """The DFlash draft's geometry, read off its checkpoint config."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    attention_scale: float
    vocab_size: int
    mask_token_id: int
    target_layer_ids: list[int]
    """The target layers whose outputs the draft reads, in ``fc`` order."""
    layer_windows: tuple[int | None, ...]
    """Each layer's sliding window, or ``None`` for full attention."""
    max_seq_len: int
    """The longest sequence, which sizes the RoPE table."""
    dtype: DType
    kv_params: KVCacheParams

    @property
    def num_context_features(self) -> int:
        """How many target taps the ``fc`` projection reads.

        It is independent of the layer count: the Gemma 4 draft fuses six
        taps into five layers.
        """
        return len(self.target_layer_ids)

    @classmethod
    def from_huggingface_config(
        cls,
        huggingface_config: Any,
        *,
        kv_params: KVCacheParams,
        max_seq_len: int,
        dtype: DType,
    ) -> DFlashLlama3DraftConfig:
        """Reads the draft's checkpoint config.

        Raises:
            ValueError: If the config names an RMSNorm epsilon of ``None``, a
                RoPE scaling the draft does not build, or a layer type it
                does not run.
        """
        hf = huggingface_config
        if hf.rms_norm_eps is None:
            raise ValueError("The DFlash draft config sets no rms_norm_eps.")
        rope_scaling = getattr(hf, "rope_scaling", None) or {}
        rope_type = rope_scaling.get("rope_type", rope_scaling.get("type"))
        if rope_type in ("llama3", "longrope"):
            raise ValueError(
                "The ModuleV3 DFlash draft builds unscaled RoPE, got"
                f" rope_type={rope_type!r}."
            )
        num_layers = int(hf.num_hidden_layers)
        # Without layer_types, every layer takes the config's window.
        window = getattr(hf, "sliding_window", None)
        layer_types = list(getattr(hf, "layer_types", None) or [])
        if not layer_types:
            windows: tuple[int | None, ...] = (window,) * num_layers
        else:
            if len(layer_types) != num_layers:
                raise ValueError(
                    "DFlash layer_types must have one entry per draft layer."
                    f" Got {len(layer_types)} entries for {num_layers}"
                    " layers."
                )
            unknown = sorted(set(layer_types) - {_SLIDING, _FULL})
            if unknown:
                raise ValueError(
                    f"DFlash draft has unsupported layer_types {unknown};"
                    f" expected only {_SLIDING!r} or {_FULL!r}."
                )
            if _SLIDING in layer_types and window is None:
                raise ValueError(
                    "DFlash sliding_attention layers require a"
                    " sliding_window on the draft config."
                )
            windows = tuple(
                window if kind == _SLIDING else None for kind in layer_types
            )
        dflash = parse_dflash_draft_hf_config(hf)
        head_dim = draft_head_dim(hf)
        return cls(
            hidden_size=int(hf.hidden_size),
            intermediate_size=int(hf.intermediate_size),
            num_hidden_layers=num_layers,
            num_attention_heads=int(hf.num_attention_heads),
            num_key_value_heads=int(hf.num_key_value_heads),
            head_dim=head_dim,
            rms_norm_eps=float(hf.rms_norm_eps),
            rope_theta=float(get_rope_theta(hf)),
            attention_scale=float(
                getattr(hf, "attention_multiplier", math.sqrt(1.0 / head_dim))
            ),
            vocab_size=int(hf.vocab_size),
            mask_token_id=dflash.mask_token_id,
            target_layer_ids=dflash.target_layer_ids,
            layer_windows=windows,
            max_seq_len=max_seq_len,
            dtype=dtype,
            kv_params=kv_params,
        )


def _rms_norm(dim: int, config: DFlashLlama3DraftConfig) -> RMSNorm:
    return RMSNorm(dim, eps=config.rms_norm_eps, multiply_before_cast=True)


class DFlashLlama3Attention(Module[..., Tensor]):
    """A draft layer's attention, with per-head Q/K RMSNorm before RoPE.

    The context rows and the block's rows reach the cache through the same
    projection, so the K/V a block query reads was computed one way.
    """

    def __init__(self, config: DFlashLlama3DraftConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.window = config.layer_windows[layer_idx]
        self.q_dim = config.num_attention_heads * config.head_dim
        self.kv_dim = config.num_key_value_heads * config.head_dim
        self.qkv_proj = QKVLinear(
            config.hidden_size, q_dim=self.q_dim, kv_dim=self.kv_dim
        )
        self.o_proj = Linear(self.q_dim, config.hidden_size, bias=False)
        self.q_norm = _rms_norm(config.head_dim, config)
        self.k_norm = _rms_norm(config.head_dim, config)

    def _store(
        self,
        x: Tensor,
        kv_collection: PagedCacheValues,
        freqs_cis: Tensor,
        input_row_offsets: Tensor,
        layer_idx: Tensor,
    ) -> Tensor:
        """Writes the K/V of ``x`` at its rows' positions.

        Returns:
            The rows' normalized and rotated queries.
        """
        head_dim = self.config.head_dim
        q, k, v = self.qkv_proj(x).split(
            [self.q_dim, self.kv_dim, self.kv_dim], axis=-1
        )
        q = self.q_norm(q.reshape([-1, head_dim])).reshape([-1, self.q_dim])
        k = self.k_norm(k.reshape([-1, head_dim])).reshape([-1, self.kv_dim])
        qkv = F.concat([q, k, v], axis=-1)
        return rope_split_store_ragged(
            kv_params=self.config.kv_params,
            qkv=qkv,
            input_row_offsets=input_row_offsets,
            freqs_cis=freqs_cis.cast(qkv.dtype).to(qkv.device),
            kv_collection=kv_collection,
            layer_idx=layer_idx,
            n_heads=self.config.num_attention_heads,
            interleaved=False,
        ).rebind_mapping(qkv.mapping)

    def _layer_idx(self) -> Tensor:
        return F.constant(self.layer_idx, DType.uint32, device=CPU())

    def write_context(
        self,
        ctx: Tensor,
        kv_collection: PagedCacheValues,
        freqs_cis: Tensor,
        input_row_offsets: Tensor,
    ) -> None:
        """Writes the K/V of the context rows, which run no attention."""
        self._store(
            ctx, kv_collection, freqs_cis, input_row_offsets, self._layer_idx()
        )

    def forward(
        self,
        x: Tensor,
        kv_collection: PagedCacheValues,
        freqs_cis: Tensor,
        input_row_offsets: Tensor,
    ) -> Tensor:
        """Runs the block's attention over its normalized rows."""
        config = self.config
        layer_idx = self._layer_idx()
        q = self._store(
            x, kv_collection, freqs_cis, input_row_offsets, layer_idx
        ).reshape([-1, config.num_attention_heads, config.head_dim])
        attn = flash_attention_ragged(
            config.kv_params,
            input=q,
            kv_collection=kv_collection,
            layer_idx=layer_idx,
            input_row_offsets=input_row_offsets,
            mask_variant=(
                MHAMaskVariant.NULL_MASK
                if self.window is None
                else MHAMaskVariant.SLIDING_WINDOW_NONCAUSAL_MASK
            ),
            scale=config.attention_scale,
            local_window_size=-1 if self.window is None else self.window,
        ).rebind_mapping(q.mapping)
        return self.o_proj(attn.reshape([x.shape[0], self.q_dim]))


class DFlashLlama3Layer(Module[..., Tensor]):
    """A pre-norm draft layer: attention, then a SiLU-gated MLP."""

    def __init__(self, config: DFlashLlama3DraftConfig, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = DFlashLlama3Attention(config, layer_idx)
        self.mlp = MLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = _rms_norm(config.hidden_size, config)
        self.post_attention_layernorm = _rms_norm(config.hidden_size, config)

    def forward(
        self,
        h: Tensor,
        kv_collection: PagedCacheValues,
        freqs_cis: Tensor,
        input_row_offsets: Tensor,
    ) -> Tensor:
        """Runs the layer over the block's residual stream."""
        h = h + self.self_attn(
            self.input_layernorm(h), kv_collection, freqs_cis, input_row_offsets
        )
        # The MLP's row-parallel projection leaves a partial sum.
        return h + self.mlp(self.post_attention_layernorm(h)).to(h.mapping)


class DFlashLlama3Draft(Module[[], None]):
    """The DFlash draft: the tap projection, the layers and the final norm.

    It makes :class:`~max.pipelines.speculative.dflash.DFlashDraft`'s calls
    on ``Tensor`` values, on one device. No ``forward``: the fused graph
    calls it through those entries only.
    """

    supports_zero_draft_rows = True
    ctx_at_draft_cache_length = False

    def __init__(self, config: DFlashLlama3DraftConfig) -> None:
        super().__init__()
        self.config = config
        with default_dtype(config.dtype):
            # RoPE spans the heads, which need not span the hidden size: the
            # Gemma 4 draft has 64 heads of 128 over a hidden size of 5376.
            self.rope = RotaryEmbedding(
                dim=config.num_attention_heads * config.head_dim,
                n_heads=config.num_attention_heads,
                theta=config.rope_theta,
                max_seq_len=config.max_seq_len,
                device=config.kv_params.devices[0].to_device(),
                head_dim=config.head_dim,
                interleaved=False,
            )
            self.fc = Linear(
                config.num_context_features * config.hidden_size,
                config.hidden_size,
                bias=False,
            )
            self.hidden_norm = _rms_norm(config.hidden_size, config)
            self.layers = ModuleList(
                [
                    DFlashLlama3Layer(config, i)
                    for i in range(config.num_hidden_layers)
                ]
            )
            self.norm = _rms_norm(config.hidden_size, config)
            # Slots the pairing fills with the target's modules.
            self.embed_tokens = Embedding(
                config.vocab_size, dim=config.hidden_size
            )
            self.lm_head = Linear(
                config.hidden_size, config.vocab_size, bias=False
            )

    def materialize(
        self,
        target_hidden: Sequence[Tensor],
        input_row_offsets: Sequence[Tensor],
        kv_collections: Sequence[PagedCacheGraphValues],
        signal_buffers: Sequence[Tensor],
    ) -> None:
        """Writes every layer's K/V of the context rows.

        Args:
            target_hidden: The target's captured layers, concatenated,
                ``[rows, taps * hidden]``.
            input_row_offsets: The context rows' ragged offsets.
            kv_collections: The draft's cache, whose lengths are the rows'
                first positions.
            signal_buffers: Unused on one device.
        """
        del signal_buffers
        (hidden,), (offsets,) = target_hidden, input_row_offsets
        ctx = self.hidden_norm(self.fc(hidden))
        kv_collection = PagedCacheValues.from_upstream(
            kv_collections, ctx.mapping
        )
        freqs_cis = self.rope.freqs_cis
        for layer in self.layers:
            layer.self_attn.write_context(
                ctx, kv_collection, freqs_cis, offsets
            )

    def mask_embeddings(self, target_mask: Sequence[Tensor]) -> list[Tensor]:
        """Returns the target's embedding of the mask token, as trained."""
        return list(target_mask)

    def forward_block(
        self,
        input_embeds: Sequence[Tensor],
        kv_collections: Sequence[PagedCacheGraphValues],
        input_row_offsets: Sequence[Tensor],
        signal_buffers: Sequence[Tensor],
    ) -> list[Tensor]:
        """Runs the block, whose K/V lands at the cache's lengths.

        Returns:
            The final-normed ``[rows, hidden]`` hidden states, in a list of
            one.
        """
        del signal_buffers
        (h,), (offsets,) = input_embeds, input_row_offsets
        kv_collection = PagedCacheValues.from_upstream(
            kv_collections, h.mapping
        )
        freqs_cis = self.rope.freqs_cis
        for layer in self.layers:
            h = layer(h, kv_collection, freqs_cis, offsets)
        return [self.norm(h)]
