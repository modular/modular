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
"""FLUX.2 attention and feed-forward layers.

Mojo kernels (``rope_ragged_with_position_ids``, ``flash_attention_gpu``) are
called through the ``F.functional`` wrappers in ``max.nn.kernels``, which
accept and return experimental ``Tensor`` objects directly.
"""

from __future__ import annotations

from max import functional as F
from max.dtype import DType
from max.graph import DimLike
from max.nn import Module
from max.nn.attention_mask import MHAMaskVariant
from max.nn.common_layers.quant_linear import QuantizedLinear
from max.nn.kernels import (
    flash_attention_gpu,
    rope_ragged_with_position_ids,
)
from max.nn.linear import Linear
from max.nn.norm import RMSNorm, rms_norm
from max.nn.quant_config import QuantConfig
from max.nn.sequential import ModuleList
from max.tensor import Tensor

from ..model_config import Flux2BlockQuant


class _QKNorm(RMSNorm):
    """QK RMSNorm matching the legacy ``RMSNorm``'s multiply order.

    The legacy ``RMSNorm`` the ModuleV2 transformer uses defaults to
    ``multiply_before_cast=True``: the normalized input is multiplied by
    the weight in the reduction dtype (float32) before the cast back to
    the activation dtype.  The experimental ``RMSNorm`` defaults to the
    Llama-style cast-first order, which rounds differently and diverges
    from the V2 reference on every attention's Q/K norm.  FLUX.2's V2
    numerics are the accuracy bar for this port, so the QK norms pin the
    legacy order here rather than changing the shared layer.
    """

    def forward(self, x: Tensor) -> Tensor:
        """Returns ``x`` normalized, scaled in float32 before the cast."""
        # The legacy layer casts the weight to the activation dtype before
        # the op (legacy/norm/rms_norm.py:88); mirror it so the weight's
        # parameter dtype never changes the result.
        return rms_norm(
            x,
            self.weight.cast(x.dtype),
            self.eps,
            multiply_before_cast=True,
        )


def _apply_flux2_qk_rope(
    query: Tensor,
    key: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> tuple[Tensor, Tensor]:
    """Apply FLUX.2 rotary embeddings to ``query`` and ``key``.

    Reuses the legacy ``rope_ragged_with_position_ids`` Mojo kernel.

    Args:
        query: Query tensor of shape ``[B, S, H, D]``.
        key: Key tensor of shape ``[B, S, H, D]``.
        cos: Rotary cosine of shape ``[S, D]``, repeat-interleaved.
        sin: Rotary sine of shape ``[S, D]``, repeat-interleaved.

    Returns:
        Tuple ``(query, key)`` with the same shapes and dtypes as the
        inputs.
    """
    batch_size = query.shape[0]
    seq_len = query.shape[1]
    num_heads = query.shape[2]
    head_dim = query.shape[3]

    query_ragged = query.reshape([batch_size * seq_len, num_heads, head_dim])
    key_ragged = key.reshape([batch_size * seq_len, num_heads, head_dim])

    # Convert repeat-interleaved ([cos, cos], [sin, sin]) to [cos, sin]
    # pairs.  The kernel expects packed (cos, sin) pairs along the last
    # axis; the legacy implementation does the same conversion.
    cos_pairs = cos.reshape([cos.shape[0], cos.shape[1] // 2, 2])[..., 0]
    sin_pairs = sin.reshape([sin.shape[0], sin.shape[1] // 2, 2])[..., 0]
    freqs_cis = F.stack([cos_pairs, sin_pairs], axis=-1).reshape(
        [cos.shape[0], cos.shape[1]]
    )

    position_ids = F.range(
        0, seq_len, 1, dtype=DType.uint32, device=query.device
    )
    # Keep this a broadcast: downstream kernels consume the expanded
    # [batch_size, seq_len] view without materializing batch_size copies.
    position_ids = F.broadcast_to(
        position_ids.unsqueeze(0), [batch_size, seq_len]
    )
    position_ids = position_ids.reshape([batch_size * seq_len])

    query_out = rope_ragged_with_position_ids(
        query_ragged,
        freqs_cis,
        position_ids,
        interleaved=True,
    ).reshape([batch_size, seq_len, num_heads, head_dim])
    key_out = rope_ragged_with_position_ids(
        key_ragged,
        freqs_cis,
        position_ids,
        interleaved=True,
    ).reshape([batch_size, seq_len, num_heads, head_dim])
    return query_out, key_out


def _flash_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    scale: float,
) -> Tensor:
    """Run ``flash_attention_gpu`` with a NULL mask."""
    return flash_attention_gpu(
        query,
        key,
        value,
        mask_variant=MHAMaskVariant.NULL_MASK,
        scale=scale,
    )


def _linear(
    in_dim: int,
    out_dim: int,
    *,
    bias: bool,
    quant_config: QuantConfig | None,
) -> Linear | QuantizedLinear:
    """Build a plain or quantized Linear per the NVFP4 plan.

    ``QuantizedLinear``'s ``NVFP4Tensor`` weight flattens transparently
    (``_TransparentKey`` in ``quant_linear.py``), so its checkpoint
    names are exactly ``<prefix>.{weight,weight_scale,weight_scale_2,
    input_scale}`` -- matching the converted BFL keys one-for-one.
    ``quant_ops.matmul`` inside ``QuantizedLinear.forward`` dispatches
    to the SM100 block-scaled FP4 matmul and returns bf16.
    """
    if quant_config is None:
        return Linear(in_dim, out_dim, bias=bias)
    return QuantizedLinear(
        in_dim=in_dim, out_dim=out_dim, bias=bias, quant_config=quant_config
    )


class Flux2FeedForward(Module[[Tensor], Tensor]):
    """Feed-forward block with a SwiGLU activation.

    Computes the same function as the legacy
    :class:`max.pipelines.architectures.flux2.layers.flux2_attention.Flux2FeedForward`
    single-device path. The checkpoint's fused ``linear_in`` is held as
    separate ``linear_gate`` and ``linear_up`` projections, so that tensor
    parallelism can shard each one evenly by its output features.
    :meth:`~max.pipelines.architectures.flux2_modulev3.components.Denoiser.adapt_loader`
    splits the checkpoint weight to match. When ``quant_config`` is set,
    every Linear is a
    :class:`~max.nn.common_layers.quant_linear.QuantizedLinear`.
    """

    def __init__(
        self,
        dim: int,
        dim_out: int | None = None,
        mult: float = 3.0,
        inner_dim: int | None = None,
        bias: bool = False,
        *,
        quant_config: QuantConfig | None = None,
    ) -> None:
        if inner_dim is None:
            inner_dim = int(dim * mult)
        dim_out = dim_out or dim
        self.dim = dim
        self.dim_out = dim_out
        self.inner_dim = inner_dim
        self.has_bias = bias

        self.linear_gate = _linear(
            dim, inner_dim, bias=bias, quant_config=quant_config
        )
        self.linear_up = _linear(
            dim, inner_dim, bias=bias, quant_config=quant_config
        )
        self.linear_out = _linear(
            inner_dim, dim_out, bias=bias, quant_config=quant_config
        )

    def forward(self, x: Tensor) -> Tensor:
        """Returns ``linear_out(silu(linear_gate(x)) * linear_up(x))``."""
        return self.linear_out(F.silu(self.linear_gate(x)) * self.linear_up(x))


class Flux2Modulation(
    Module[[Tensor], tuple[tuple[Tensor, Tensor, Tensor], ...]]
):
    """Projects ``temb`` into ``mod_param_sets`` modulation triples.

    Each triple is ``(shift, scale, gate)``; FLUX.2 uses two triples
    per dual-stream block (image + text) and one triple per single-stream
    block.
    """

    def __init__(
        self,
        dim: int,
        *,
        mod_param_sets: int = 2,
        bias: bool = False,
    ) -> None:
        self.mod_param_sets = mod_param_sets
        self.dim = dim
        self.linear = Linear(dim, dim * 3 * mod_param_sets, bias=bias)

    def forward(
        self, temb: Tensor
    ) -> tuple[tuple[Tensor, Tensor, Tensor], ...]:
        """Return ``mod_param_sets`` (shift, scale, gate) tuples.

        Args:
            temb: Time / guidance embedding, shape ``[B, dim]`` or
                ``[B, 1, dim]``.

        Returns:
            Tuple of length ``mod_param_sets``; each element is a triple
            ``(shift, scale, gate)`` with shape ``[B, 1, dim]``.
        """
        mod = self.linear(F.silu(temb))
        if len(mod.shape) == 2:
            mod = mod.unsqueeze(1)
        mod_params = mod.split(
            [self.dim] * (3 * self.mod_param_sets),
            axis=-1,
        )
        return tuple(
            (mod_params[3 * i], mod_params[3 * i + 1], mod_params[3 * i + 2])
            for i in range(self.mod_param_sets)
        )


class Flux2Attention(Module[..., Tensor | tuple[Tensor, Tensor]]):
    """Dual-stream joint image+text attention with optional encoder projections.

    Mirrors the legacy
    :class:`max.pipelines.architectures.flux2.layers.flux2_attention.Flux2Attention`
    single-device path.  When ``added_kv_proj_dim`` is set, separate
    Q/K/V/out projections are created for the text stream; otherwise
    the layer runs single-stream.

    The returned tuple is ``(hidden_out, encoder_out)`` in the dual-stream
    case and a single ``Tensor`` otherwise.  Single-device only;
    tensor-parallel sharding is out of scope here.
    """

    def __init__(
        self,
        query_dim: int,
        heads: int = 8,
        dim_head: int = 64,
        bias: bool = False,
        added_kv_proj_dim: int | None = None,
        added_proj_bias: bool | None = True,
        out_bias: bool = True,
        eps: float = 1e-5,
        out_dim: int | None = None,
        quant: Flux2BlockQuant = Flux2BlockQuant(),  # noqa: B008
    ) -> None:
        self.head_dim = dim_head
        self.inner_dim = out_dim if out_dim is not None else dim_head * heads
        self.heads = out_dim // dim_head if out_dim is not None else heads
        self.added_kv_proj_dim = added_kv_proj_dim
        out_dim = out_dim if out_dim is not None else query_dim

        self.to_q = _linear(
            query_dim, self.inner_dim, bias=bias, quant_config=quant.attn_qkv
        )
        self.to_k = _linear(
            query_dim, self.inner_dim, bias=bias, quant_config=quant.attn_qkv
        )
        self.to_v = _linear(
            query_dim, self.inner_dim, bias=bias, quant_config=quant.attn_qkv
        )
        self.norm_q = _QKNorm(dim_head, eps=eps)
        self.norm_k = _QKNorm(dim_head, eps=eps)
        # Legacy stores the single output projection inside a
        # ``LayerList`` so checkpoints carry ``to_out.0.weight``.  Match
        # that layout via a single-element ``ModuleList`` here.
        self.to_out = ModuleList[Linear | QuantizedLinear](
            [
                _linear(
                    self.inner_dim,
                    out_dim,
                    bias=out_bias,
                    quant_config=quant.attn_out,
                )
            ]
        )

        self.norm_added_q: RMSNorm | None
        self.norm_added_k: RMSNorm | None
        self.add_q_proj: Linear | QuantizedLinear | None
        self.add_k_proj: Linear | QuantizedLinear | None
        self.add_v_proj: Linear | QuantizedLinear | None
        self.to_add_out: Linear | QuantizedLinear | None

        if added_kv_proj_dim is not None:
            self.norm_added_q = _QKNorm(dim_head, eps=eps)
            self.norm_added_k = _QKNorm(dim_head, eps=eps)
            proj_bias = False if added_proj_bias is None else added_proj_bias
            self.add_q_proj = _linear(
                added_kv_proj_dim,
                self.inner_dim,
                bias=proj_bias,
                quant_config=quant.added_attn_qkv,
            )
            self.add_k_proj = _linear(
                added_kv_proj_dim,
                self.inner_dim,
                bias=proj_bias,
                quant_config=quant.added_attn_qkv,
            )
            self.add_v_proj = _linear(
                added_kv_proj_dim,
                self.inner_dim,
                bias=proj_bias,
                quant_config=quant.added_attn_qkv,
            )
            self.to_add_out = _linear(
                self.inner_dim,
                query_dim,
                bias=out_bias,
                quant_config=quant.added_attn_out,
            )
        else:
            self.norm_added_q = None
            self.norm_added_k = None
            self.add_q_proj = None
            self.add_k_proj = None
            self.add_v_proj = None
            self.to_add_out = None

    def forward(
        self,
        hidden_states: Tensor,
        encoder_hidden_states: Tensor | None = None,
        image_rotary_emb: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Apply joint image+text attention.

        Args:
            hidden_states: Image tokens of shape ``[B, S_img, D]``.
            encoder_hidden_states: Optional text tokens of shape
                ``[B, S_txt, D_enc]``.  When provided (and
                ``added_kv_proj_dim`` is set), enables dual-stream mode.
            image_rotary_emb: Optional ``(cos, sin)`` rotary embeddings
                applied jointly to Q/K.

        Returns:
            Tensor ``[B, S_img, out_dim]`` if ``encoder_hidden_states``
            is None; otherwise a tuple ``(hidden_out, encoder_out)``.
        """
        batch_size = hidden_states.shape[0]
        query = self.to_q(hidden_states)
        key = self.to_k(hidden_states)
        value = self.to_v(hidden_states)

        seq_len = query.shape[1]
        query = query.reshape([batch_size, seq_len, self.heads, self.head_dim])
        key = key.reshape([batch_size, seq_len, self.heads, self.head_dim])
        value = value.reshape([batch_size, seq_len, self.heads, self.head_dim])

        query = self.norm_q(query)
        key = self.norm_k(key)

        if (
            encoder_hidden_states is not None
            and self.added_kv_proj_dim is not None
        ):
            if (
                self.add_q_proj is None
                or self.add_k_proj is None
                or self.add_v_proj is None
            ):
                raise ValueError("Encoder projections are not initialized")
            encoder_query = self.add_q_proj(encoder_hidden_states)
            encoder_key = self.add_k_proj(encoder_hidden_states)
            encoder_value = self.add_v_proj(encoder_hidden_states)
            encoder_seq_len = encoder_query.shape[1]
            encoder_query = encoder_query.reshape(
                [batch_size, encoder_seq_len, self.heads, self.head_dim]
            )
            encoder_key = encoder_key.reshape(
                [batch_size, encoder_seq_len, self.heads, self.head_dim]
            )
            encoder_value = encoder_value.reshape(
                [batch_size, encoder_seq_len, self.heads, self.head_dim]
            )
            if self.norm_added_q is None or self.norm_added_k is None:
                raise ValueError("Encoder normalizations not initialized")
            encoder_query = self.norm_added_q(encoder_query)
            encoder_key = self.norm_added_k(encoder_key)

            query = F.concat([encoder_query, query], axis=1)
            key = F.concat([encoder_key, key], axis=1)
            value = F.concat([encoder_value, value], axis=1)

        if image_rotary_emb is not None:
            cos, sin = image_rotary_emb
            query, key = _apply_flux2_qk_rope(query, key, cos, sin)

        scale = 1.0 / (self.head_dim**0.5)
        hidden_states = _flash_attention(query, key, value, scale=scale)

        batch_size = hidden_states.shape[0]
        seq_len = hidden_states.shape[1]
        hidden_states = hidden_states.reshape(
            [batch_size, seq_len, self.inner_dim]
        )
        hidden_states = hidden_states.cast(query.dtype)

        if encoder_hidden_states is not None:
            encoder_seq_len = encoder_hidden_states.shape[1]
            encoder_out = hidden_states[:, :encoder_seq_len, :]
            hidden_out = hidden_states[:, encoder_seq_len:, :]

            hidden_out = self.to_out[0](hidden_out)
            if self.to_add_out is None:
                raise ValueError("Encoder output projection is not initialized")
            encoder_out = self.to_add_out(encoder_out)
            return hidden_out, encoder_out

        return self.to_out[0](hidden_states)


class Flux2ParallelSelfAttention(Module[..., Tensor]):
    """Single-stream parallel self-attention + MLP block.

    Computes the same function as the legacy
    :class:`max.pipelines.architectures.flux2.layers.flux2_attention.Flux2ParallelSelfAttention`:
    the attention and a SwiGLU MLP read the same input, and the sum of
    their output projections is the residual.

    The checkpoint fuses the input projections as one
    ``[Q | K | V | gate | up]`` weight. This layer holds each part as its
    own :class:`~max.nn.linear.Linear`, so that tensor parallelism can
    shard each one evenly, and
    :meth:`~max.pipelines.architectures.flux2_modulev3.components.Denoiser.adapt_loader`
    splits the checkpoint weight to match. The output projection stays one
    ``[attn | mlp]`` Linear, so that the two parts are summed in one
    matmul with a single rounding.
    """

    def __init__(
        self,
        query_dim: int,
        heads: int = 8,
        dim_head: int = 64,
        bias: bool = False,
        out_bias: bool = True,
        eps: float = 1e-5,
        out_dim: int | None = None,
        mlp_ratio: float = 4.0,
        mlp_mult_factor: int = 2,
        quant_config: QuantConfig | None = None,
    ) -> None:
        if mlp_mult_factor != 2:
            raise ValueError(
                "Flux2ParallelSelfAttention only supports "
                f"mlp_mult_factor=2 (SwiGLU expects two chunks); got "
                f"{mlp_mult_factor}"
            )
        self.head_dim = dim_head
        self.inner_dim = out_dim if out_dim is not None else dim_head * heads
        self.heads = out_dim // dim_head if out_dim is not None else heads
        out_dim = out_dim if out_dim is not None else query_dim

        self.mlp_hidden_dim = int(query_dim * mlp_ratio)

        def linear(
            in_dim: int, out_dim: int, bias: bool
        ) -> Linear | QuantizedLinear:
            return _linear(
                in_dim, out_dim, bias=bias, quant_config=quant_config
            )

        self.to_q = linear(query_dim, self.inner_dim, bias)
        self.to_k = linear(query_dim, self.inner_dim, bias)
        self.to_v = linear(query_dim, self.inner_dim, bias)
        self.to_mlp_gate = linear(query_dim, self.mlp_hidden_dim, bias)
        self.to_mlp_up = linear(query_dim, self.mlp_hidden_dim, bias)
        self.norm_q = _QKNorm(dim_head, eps=eps)
        self.norm_k = _QKNorm(dim_head, eps=eps)
        self.to_out = linear(
            self.inner_dim + self.mlp_hidden_dim, out_dim, out_bias
        )

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        image_rotary_emb: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Apply parallel self-attention and MLP, return fused residual."""
        del attention_mask  # not supported; kept to match legacy signature.

        batch_size = hidden_states.shape[0]
        seq_len = hidden_states.shape[1]
        heads_shape: list[DimLike] = [
            batch_size,
            seq_len,
            self.heads,
            self.head_dim,
        ]
        query = self.to_q(hidden_states).reshape(heads_shape)
        key = self.to_k(hidden_states).reshape(heads_shape)
        value = self.to_v(hidden_states).reshape(heads_shape)

        query = self.norm_q(query)
        key = self.norm_k(key)

        if image_rotary_emb is not None:
            cos, sin = image_rotary_emb
            query, key = _apply_flux2_qk_rope(query, key, cos, sin)

        attn_out = _flash_attention(
            query, key, value, scale=1.0 / (self.head_dim**0.5)
        )
        attn_out = attn_out.reshape([batch_size, seq_len, self.inner_dim])
        attn_out = attn_out.cast(query.dtype)

        mlp_out = F.silu(self.to_mlp_gate(hidden_states)) * self.to_mlp_up(
            hidden_states
        )
        return self.to_out(F.concat([attn_out, mlp_out], axis=-1))
