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
"""The EAGLE3 draft: one Llama layer over its target's captured layers.

``fc`` joins the hidden states the target captures at a few of its layers,
each first normalized by its ``fc_norm`` when the checkpoint ships them. The
layer attends over each token's normalized embedding beside the normalized
joined state, with its own RoPE and its own one-layer cache, and adds both
residuals to the joined state.

The target's proposer embeds the tokens and scores the rows, with the
draft's ``lm_head`` or, for a checkpoint without one, the target's.

The draft is built on its deployment's mesh. Its attention heads and its
MLP split over the ``tp`` axis and its vocabulary over every device. Its
``fc`` and its norms stay whole.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn import Linear, Module, ModuleList, RMSNorm
from max.nn.attention_mask import MHAMaskVariant
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.linear import ColumnParallelLinear, RowParallelLinear
from max.nn.common_layers.mesh_axis import TP
from max.nn.common_layers.mlp import MLP
from max.nn.common_layers.rotary_embedding import RotaryEmbedding
from max.nn.kernels import flash_attention_ragged, rope_split_store_ragged
from max.nn.kv_cache import KVCacheParams
from max.tensor import Tensor, default_dtype
from max.tensor.sharding import DeviceMapping, Partial

__all__ = ["Eagle3Draft", "Eagle3DraftConfig"]


@dataclass(frozen=True)
class Eagle3DraftConfig:
    """What the draft is built from: its checkpoint's shapes and its cache."""

    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    max_seq_len: int
    kv_params: KVCacheParams
    target_layer_ids: tuple[int, ...]
    """The target layers whose outputs ``fc`` joins, as MAX indices."""
    fc_bias: bool = False
    fc_norm: bool = False
    """Whether each captured layer has its own norm before ``fc``."""
    norm_output: bool = False
    """Whether the next step continues from the normalized rows. Otherwise
    it continues from the rows before the final norm."""
    lm_head: bool = True
    """Whether the checkpoint ships its own head."""
    sliding_window: int | None = None
    """The window the draft attends within, or ``None`` for all tokens."""


def _attention(
    x: Tensor,
    q_proj: Tensor,
    k_proj: Tensor,
    v_proj: Tensor,
    o_proj: Tensor,
    kv: PagedCacheValues,
    layer_idx: Tensor,
    freqs_cis: Tensor,
    input_row_offsets: Tensor,
    *,
    kv_params: KVCacheParams,
    scale: float,
    window: int | None,
) -> Tensor:
    """Runs one device's heads and returns its ``o_proj`` partial sums."""
    head_dim = kv_params.head_dim
    n_heads = int(q_proj.shape[0]) // head_dim
    qkv = x @ F.concat([q_proj, k_proj, v_proj]).T
    query = rope_split_store_ragged(
        kv_params,
        qkv,
        input_row_offsets,
        freqs_cis.cast(qkv.dtype),
        kv,
        layer_idx,
        n_heads,
        interleaved=False,
    )
    out = flash_attention_ragged(
        kv_params,
        input=query.reshape([-1, n_heads, head_dim]),
        input_row_offsets=input_row_offsets,
        kv_collection=kv,
        layer_idx=layer_idx,
        mask_variant=MHAMaskVariant.CAUSAL_MASK
        if window is None
        else MHAMaskVariant.SLIDING_WINDOW_CAUSAL_MASK,
        scale=scale,
        local_window_size=-1 if window is None else window,
        output_dtype=x.dtype,
    )
    return out.reshape([x.shape[0], -1]) @ o_proj.T


class Eagle3Attention(Module[..., Tensor]):
    """Attention over the joined ``2 * hidden_size`` rows.

    Each device runs its own heads.
    """

    def __init__(self, config: Eagle3DraftConfig) -> None:
        super().__init__()
        q_dim = config.num_attention_heads * config.head_dim
        kv_dim = config.num_key_value_heads * config.head_dim
        in_dim = 2 * config.hidden_size
        self.q_proj = ColumnParallelLinear(in_dim, q_dim, bias=False)
        self.k_proj = ColumnParallelLinear(in_dim, kv_dim, bias=False)
        self.v_proj = ColumnParallelLinear(in_dim, kv_dim, bias=False)
        self.o_proj = RowParallelLinear(q_dim, config.hidden_size, bias=False)
        self.kv_params = config.kv_params
        self.window = config.sliding_window
        self.rope = RotaryEmbedding(
            config.hidden_size,
            config.num_attention_heads,
            config.rope_theta,
            config.max_seq_len,
            CPU(),
            head_dim=config.head_dim,
            interleaved=False,
        )

    def forward(
        self, x: Tensor, kv: PagedCacheValues, input_row_offsets: Tensor
    ) -> Tensor:
        """Returns the ``o_proj`` output.

        The output holds partial sums wherever the heads split.
        """
        mesh = x.mesh
        attention = functools.partial(
            _attention,
            kv_params=self.kv_params,
            scale=self.kv_params.head_dim**-0.5,
            window=self.window,
        )
        out = DeviceMapping(
            mesh,
            tuple(
                Partial() if axis == TP else placement
                for axis, placement in zip(
                    mesh.axis_names, x.placements, strict=True
                )
            ),
        )
        return F.call_on_mesh(attention, mesh, out_specs=out)(
            x,
            self.q_proj.weight,
            self.k_proj.weight,
            self.v_proj.weight,
            self.o_proj.weight,
            kv,
            F.constant(0, DType.uint32, device=CPU()),
            self.rope.freqs_cis.to(DeviceMapping.replicated(mesh)),
            input_row_offsets,
        )


class Eagle3Layer(Module[..., Tensor]):
    """The draft's decoder layer."""

    def __init__(self, config: Eagle3DraftConfig) -> None:
        super().__init__()
        hidden, eps = config.hidden_size, config.rms_norm_eps
        self.input_layernorm = RMSNorm(hidden, eps)
        self.hidden_norm = RMSNorm(hidden, eps)
        self.self_attn = Eagle3Attention(config)
        self.post_attention_layernorm = RMSNorm(hidden, eps)
        self.mlp = MLP(hidden, config.intermediate_size)

    def forward(
        self,
        embedded: Tensor,
        hidden: Tensor,
        kv: PagedCacheValues,
        input_row_offsets: Tensor,
    ) -> Tensor:
        """Returns the layer's output rows, before the final norm."""
        x = F.concat(
            [self.input_layernorm(embedded), self.hidden_norm(hidden)], axis=-1
        )
        # The row-parallel projections leave partial sums, reduced before
        # each residual add.
        h = hidden + self.self_attn(x, kv, input_row_offsets).to(hidden.mapping)
        return h + self.mlp(self.post_attention_layernorm(h)).to(h.mapping)


class Eagle3Draft(Module[..., Tensor]):
    """The EAGLE3 draft on its deployment's mesh, in bfloat16.

    Its proposer calls :meth:`join` on the target's captured layers once per
    verify, then :meth:`forward` on each step's embeddings and the rows it
    continues from, and scores :meth:`scored` rows with ``lm_head``.
    """

    def __init__(self, config: Eagle3DraftConfig) -> None:
        super().__init__()
        hidden, eps = config.hidden_size, config.rms_norm_eps
        captures = len(config.target_layer_ids)
        with default_dtype(DType.bfloat16):
            self.fc = Linear(captures * hidden, hidden, bias=config.fc_bias)
            self.fc_norm = (
                ModuleList(RMSNorm(hidden, eps) for _ in range(captures))
                if config.fc_norm
                else None
            )
            self.layers = ModuleList([Eagle3Layer(config)])
            self.norm = RMSNorm(hidden, eps)
            mesh = self.fc.weight.mesh
            # On every device, as a target's vocabulary-parallel head is.
            self.lm_head = ColumnParallelLinear(
                hidden,
                config.vocab_size,
                bias=False,
                tp_axis=tuple(mesh.axis_names),
            )
        self.norm_output = config.norm_output
        # A checkpoint's head is trained apart from its target's. A pairing
        # shares the target's head into the slot only for a checkpoint that
        # ships none.
        self.has_own_lm_head = config.lm_head

    def join(self, captures: list[Tensor]) -> Tensor:
        """Joins the target's captured layers into the first step's rows.

        ``captures`` holds the layers in layer order.
        """
        if self.fc_norm is not None:
            captures = [
                norm(c) for norm, c in zip(self.fc_norm, captures, strict=True)
            ]
        return self.fc(F.concat(captures, axis=-1))

    def forward(
        self,
        embedded: Tensor,
        hidden: Tensor,
        kv: PagedCacheValues,
        input_row_offsets: Tensor,
    ) -> Tensor:
        """Returns the rows the next step continues from.

        Args:
            embedded: The tokens' embeddings, placed as ``hidden``.
            hidden: The rows the step continues from, one per token.
            kv: The draft's cache.
            input_row_offsets: Each request's first row.
        """
        (layer,) = self.layers
        out = layer(embedded, hidden, kv, input_row_offsets)
        return self.norm(out) if self.norm_output else out

    def scored(self, rows: Tensor) -> Tensor:
        """Returns :meth:`forward`'s rows as the head scores them.

        The rows are normalized once: by :meth:`forward` when the next step
        continues from the normalized rows, otherwise here.
        """
        return rows if self.norm_output else self.norm(rows)
