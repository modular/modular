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

The Mojo kernels ``rope_ragged_with_position_ids`` and
``flash_attention_gpu`` come from ``max.nn.kernels``, which runs them on each
device's shards.

The layers are tensor parallel over the device mesh they are built on. The
input projections are split by their output features, which splits the
attention by heads, and the output projections by their input features. Each
layer sums the partial results of its output projections, so its output is
replicated on every device.

Some projections are fused in the checkpoint: the single-stream
``to_qkv_mlp_proj`` and ``to_out``, and the feed-forward ``linear_in``. These
layers keep each fused weight under its checkpoint name. On one device they
run it as one matmul. On several devices the weight stays on the host, and the
graph sends each device its slice of every part (see :func:`_shard_parts`).

An NVFP4 projection loads BFL's bytes as stored, and
:func:`~..weight_adapters.convert_bfl_nvfp4` fixes them in the graph before
any layer reads them. BFL's interleaved block scales cannot be split by input
features, so on several devices every NVFP4 projection stays whole on the host
too, and the graph splits the converted weight: fix the bytes, split the
parts, then shard.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import DimLike
from max.nn import Module
from max.nn.attention_mask import MHAMaskVariant
from max.nn.common_layers import quant_ops
from max.nn.common_layers._sharding import shard_and_stack, stack_device_shards
from max.nn.common_layers.linear import ColumnParallelLinear, RowParallelLinear
from max.nn.common_layers.quant_linear import QuantizedLinear
from max.nn.common_layers.quant_tensor import NVFP4Tensor, QuantAwareTensor
from max.nn.kernels import (
    flash_attention_gpu,
    rope_ragged_with_position_ids,
)
from max.nn.linear import Linear
from max.nn.norm import RMSNorm, rms_norm
from max.nn.quant_config import QuantConfig
from max.nn.sequential import ModuleList
from max.tensor import Tensor, default_device, default_dtype, defaults
from max.tensor.realization_context import ensure_context
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated

from ..model_config import Flux2BlockQuant


def _replicated(x: Tensor) -> Tensor:
    # A row-parallel projection leaves a partial sum on each device. The
    # residual add and the next norm need the full sum.
    return F.transfer_to(
        x, DeviceMapping(x.mesh, (Replicated(),) * x.mesh.ndim)
    )


class _QKNorm(RMSNorm):
    """QK RMSNorm that applies the weight before the cast.

    The normalized input is multiplied by the weight in the reduction
    dtype (float32) before the cast back to the activation dtype, the
    order FLUX.2's accuracy thresholds were set with.  ``RMSNorm``
    defaults to the Llama-style cast-first order, which rounds
    differently on every attention's Q/K norm, so the QK norms pin the
    float32-first order here rather than changing the shared layer.
    """

    def forward(self, x: Tensor) -> Tensor:
        """Returns ``x`` normalized, scaled in float32 before the cast."""
        # Cast the weight to the activation dtype before the op, so the
        # weight's parameter dtype never changes the result.
        return rms_norm(
            x,
            self.weight.cast(x.dtype),
            self.eps,
            multiply_before_cast=True,
        )


def flux2_rope_freqs_cis(cos: Tensor, sin: Tensor) -> Tensor:
    """Packs FLUX.2 rotary embeddings into the layout the RoPE kernel reads.

    Args:
        cos: Rotary cosine of shape ``[S, D]``, repeat-interleaved.
        sin: Rotary sine of shape ``[S, D]``, repeat-interleaved.

    Returns:
        Interleaved ``(cos, sin)`` pairs of shape ``[S, D]``.
    """
    # Convert repeat-interleaved ([cos, cos], [sin, sin]) to [cos, sin]
    # pairs.
    cos_pairs = cos.reshape([cos.shape[0], cos.shape[1] // 2, 2])[..., 0]
    sin_pairs = sin.reshape([sin.shape[0], sin.shape[1] // 2, 2])[..., 0]
    return F.stack([cos_pairs, sin_pairs], axis=-1).reshape(
        [cos.shape[0], cos.shape[1]]
    )


def _apply_flux2_qk_rope(
    query: Tensor,
    key: Tensor,
    freqs_cis: Tensor,
) -> tuple[Tensor, Tensor]:
    """Apply FLUX.2 rotary embeddings to ``query`` and ``key``.

    Args:
        query: Query tensor of shape ``[B, S, H, D]``.
        key: Key tensor of shape ``[B, S, H, D]``.
        freqs_cis: Packed rotary embeddings from
            :func:`flux2_rope_freqs_cis`, of shape ``[S, D]``.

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

    position_ids = F.range(0, seq_len, 1, dtype=DType.uint32, device=query.mesh)
    # Keep this a broadcast: downstream kernels consume the expanded
    # [batch_size, seq_len] view without materializing batch_size copies.
    position_ids = F.broadcast_to(
        position_ids.unsqueeze(0), [batch_size, seq_len]
    )
    position_ids = position_ids.reshape([batch_size * seq_len])

    # The kernel has no sharding rule. Each device rotates its own heads, so
    # each result is split by heads the same way as the input.
    query_out = rope_ragged_with_position_ids(
        query_ragged, freqs_cis, position_ids, interleaved=True
    ).rebind_mapping(query_ragged.mapping)
    key_out = rope_ragged_with_position_ids(
        key_ragged, freqs_cis, position_ids, interleaved=True
    ).rebind_mapping(key_ragged.mapping)
    return (
        query_out.reshape([batch_size, seq_len, num_heads, head_dim]),
        key_out.reshape([batch_size, seq_len, num_heads, head_dim]),
    )


def _flash_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    scale: float,
) -> Tensor:
    """Run ``flash_attention_gpu`` with a NULL mask."""
    out = flash_attention_gpu(
        query,
        key,
        value,
        mask_variant=MHAMaskVariant.NULL_MASK,
        scale=scale,
    )
    # The kernel has no sharding rule. Each device attends over its own
    # heads, so the result is split by heads the same way ``query`` is.
    return out.rebind_mapping(query.mapping)


def _column_linear(
    in_dim: int,
    out_dim: int,
    *,
    quant_config: QuantConfig | None,
) -> ColumnParallelLinear | _SplitQuantizedLinear:
    """Builds an input projection, split by its output features.

    With a ``quant_config`` it is a :class:`_SplitQuantizedLinear`. Its
    ``NVFP4Tensor`` weight flattens transparently, so its checkpoint names
    are ``<prefix>.{weight,weight_scale,weight_scale_2,input_scale}``, the
    keys that ``rename_bfl_state_dict`` produces. They hold the BFL bytes as
    stored, until ``convert_bfl_nvfp4`` in ``weight_adapters.py`` converts
    them for the SM100 block-scaled FP4 matmul.
    """
    if quant_config is None:
        return ColumnParallelLinear(in_dim, out_dim, bias=False)
    return _SplitQuantizedLinear(
        in_dim, out_dim, axis=0, quant_config=quant_config
    )


def _row_linear(
    in_dim: int,
    out_dim: int,
    *,
    quant_config: QuantConfig | None,
) -> RowParallelLinear | _SplitQuantizedLinear:
    """Builds an output projection, split by its input features.

    With a ``quant_config`` it is a :class:`_SplitQuantizedLinear`, as in
    :func:`_column_linear`.
    """
    if quant_config is None:
        return RowParallelLinear(in_dim, out_dim, bias=False)
    return _SplitQuantizedLinear(
        in_dim, out_dim, axis=1, quant_config=quant_config
    )


def _linear(
    in_dim: int,
    out_dim: int,
    *,
    bias: bool,
    quant_config: QuantConfig | None,
) -> Linear | QuantizedLinear:
    """Builds a projection whose weight is not sharded.

    With a ``quant_config`` it is a ``QuantizedLinear``, as in
    :func:`_column_linear`.
    """
    if quant_config is None:
        return Linear(in_dim, out_dim, bias=bias)
    return QuantizedLinear(
        in_dim=in_dim, out_dim=out_dim, bias=bias, quant_config=quant_config
    )


@contextlib.contextmanager
def _fused_weight_scope(mesh: DeviceMesh) -> Iterator[None]:
    """Builds a fused weight on the host when the layer has several devices.

    Each device then receives only its own slice of the weight.
    """
    if mesh.num_devices == 1:
        yield
        return
    # A device scope also sets the default dtype, so keep the caller's.
    dtype, _ = defaults()
    with default_device(CPU()), default_dtype(dtype):
        yield


# A placement on a ``[units, width, K]`` view of a fused weight, with each
# part a whole number of units, does not replace ``_shard_parts``. A
# placement applies to a parameter as the checkpoint stores it, ``[M, K]``,
# where a device's slices of the parts are not one block of rows. A BFL
# NVFP4 weight must also be converted before it is split, and a placement
# splits it at load. In the graph, the view gives the same transfers as
# ``_shard_parts`` and still needs a per-device reshape to read the parts.
def _shard_parts(
    weight: QuantAwareTensor,
    sizes: Sequence[int],
    axis: int,
    mesh: DeviceMesh,
) -> Tensor | NVFP4Tensor:
    """Shards each part of a fused host weight evenly over ``mesh``.

    ``weight`` holds parts of ``sizes`` features along ``axis``. Device ``i``
    receives slice ``i`` of every part, concatenated in part order. The
    result is sharded along ``axis``, so its global order differs from
    ``weight``'s: only per-device ops (:func:`_split_shards`,
    :func:`_concat_shards`) may read it by part.

    An NVFP4 weight must be converted from BFL's layout first
    (``convert_bfl_nvfp4``). Its packed values and block scales split as its
    features do. Its per-tensor scales stay on the host, where every NVFP4
    weight keeps them. The transformer refuses the other quantized formats
    on several devices.
    """
    with ensure_context():
        if isinstance(weight, NVFP4Tensor):
            return NVFP4Tensor(
                weight=_shard_leaf_parts(weight.weight, sizes, axis, mesh),
                weight_scale=_shard_leaf_parts(
                    weight.weight_scale, sizes, axis, mesh
                ),
                weight_scale_2=weight.weight_scale_2,
                input_scale=weight.input_scale,
                block_size=weight.block_size,
            )
        assert isinstance(weight, Tensor), type(weight)
        return _shard_leaf_parts(weight, sizes, axis, mesh)


def _shard_leaf_parts(
    leaf: Tensor, sizes: Sequence[int], axis: int, mesh: DeviceMesh
) -> Tensor:
    """Shards each part of one tensor of a fused host weight over ``mesh``.

    ``sizes`` count features. A packed or block-scale tensor holds fewer
    columns than the weight has features, so each part keeps its share.
    """
    width = int(leaf.shape[axis])
    total = sum(sizes)
    per_device: list[list[Tensor]] = [[] for _ in range(mesh.num_devices)]
    for part in leaf.split(
        [size * width // total for size in sizes], axis=axis
    ):
        for shards, shard in zip(
            per_device,
            shard_and_stack([part], mesh.devices, axis=axis),
            strict=True,
        ):
            shards.append(shard[0])
    return stack_device_shards(
        [F.concat(shards, axis=axis) for shards in per_device], axis, mesh
    )


class _SplitQuantizedLinear(QuantizedLinear):
    """A quantized projection that the graph splits over the mesh.

    On one device it is a ``QuantizedLinear``. On several, the weight stays
    whole on the host, and the graph gives each device its slice along
    ``axis`` (0 for the output features, 1 for the input features), after
    ``convert_bfl_nvfp4`` has fixed BFL's layout. A projection split by its
    input features leaves a partial sum on each device. FLUX.2's projections
    have no bias.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        axis: int,
        quant_config: QuantConfig,
    ) -> None:
        _, mesh = defaults()
        with _fused_weight_scope(mesh):
            super().__init__(
                in_dim=in_dim,
                out_dim=out_dim,
                bias=False,
                quant_config=quant_config,
            )
        self.mesh = mesh
        self.axis = axis

    def forward(self, x: Tensor) -> Tensor:
        """Returns ``x @ weight.T``, on each device's slice of the weight."""
        if self.mesh.num_devices == 1:
            return super().forward(x)
        features = (self.out_dim, self.in_dim)[self.axis]
        weight = _shard_parts(self.weight, [features], self.axis, self.mesh)
        return quant_ops.matmul(x, weight)


def _split_shards(x: Tensor, sizes: Sequence[int]) -> list[Tensor]:
    """Splits every device's shard of ``x`` by ``sizes`` along the last axis.

    ``sizes`` are per-device sizes. Each result has ``x``'s placements.
    """
    split = F.call_on_mesh(
        lambda shard: shard.split(list(sizes), axis=-1),
        x.mapping.mesh,
        out_specs=[x.mapping] * len(sizes),
    )
    return list(split(x))


def _concat_shards(xs: Sequence[Tensor]) -> Tensor:
    """Concatenates every device's shards of ``xs`` along the last axis."""
    concat = F.call_on_mesh(
        lambda shards: F.concat(shards, axis=-1),
        xs[0].mapping.mesh,
        out_specs=xs[0].mapping,
    )
    return concat(list(xs))


class Flux2SwiGLU(Module[[Tensor], Tensor]):
    """SwiGLU activation: chunks input in half and gates with ``silu``.

    Stateless; no parameters.
    """

    def forward(self, x: Tensor) -> Tensor:
        """Return ``silu(x1) * x2`` where ``x1, x2 = chunk(x, 2, -1)``."""
        x1, x2 = F.chunk(x, chunks=2, axis=-1)
        return F.silu(x1) * x2


class Flux2FeedForward(Module[[Tensor], Tensor]):
    """Feed-forward block with a SwiGLU activation.

    ``linear_in`` is the checkpoint's fused ``[gate | up]`` projection. On
    several devices, each device holds its slice of the gate and of the up
    rows (see :func:`_shard_parts`). When ``quant_config`` is set, every
    Linear is a :class:`~max.nn.common_layers.quant_linear.QuantizedLinear`.
    FLUX.2's feed-forward Linears have no bias.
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
        if bias:
            raise ValueError("Flux2FeedForward has no bias.")
        if inner_dim is None:
            inner_dim = int(dim * mult)
        dim_out = dim_out or dim
        self.dim = dim
        self.dim_out = dim_out
        self.inner_dim = inner_dim

        _, self.mesh = defaults()
        with _fused_weight_scope(self.mesh):
            # ``inner_dim * 2`` because the SwiGLU activation chunks the
            # output in half along the channel axis.
            self.linear_in = _linear(
                dim, inner_dim * 2, bias=False, quant_config=quant_config
            )
        self.act_fn = Flux2SwiGLU()
        self.linear_out = _row_linear(
            inner_dim, dim_out, quant_config=quant_config
        )

    def _in_weight(self) -> Tensor | NVFP4Tensor:
        return _shard_parts(
            self.linear_in.weight,
            [self.inner_dim, self.inner_dim],
            axis=0,
            mesh=self.mesh,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Returns ``linear_out(SwiGLU(linear_in(x)))``."""
        if self.mesh.num_devices == 1:
            return self.linear_out(self.act_fn(self.linear_in(x)))
        weight = self._in_weight()
        per_device = self.inner_dim // self.mesh.num_devices
        gate, up = _split_shards(
            quant_ops.matmul(x, weight), [per_device, per_device]
        )
        return _replicated(self.linear_out(F.silu(gate) * up))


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
        return self.split(self.project(temb))

    def project(self, temb: Tensor) -> Tensor:
        """Returns the fused modulation parameters for ``temb``."""
        return self.linear(F.silu(temb))

    def split(self, mod: Tensor) -> tuple[tuple[Tensor, Tensor, Tensor], ...]:
        """Splits the output of :meth:`project` into (shift, scale, gate) triples."""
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

    When ``added_kv_proj_dim`` is set, separate Q/K/V/out projections are
    created for the text stream; otherwise the layer runs single-stream.

    The returned tuple is ``(hidden_out, encoder_out)`` in the dual-stream
    case and a single ``Tensor`` otherwise. FLUX.2's attention Linears have
    no bias: an output projection split by its input features would add it
    once per device.
    """

    def __init__(
        self,
        query_dim: int,
        heads: int = 8,
        dim_head: int = 64,
        bias: bool = False,
        added_kv_proj_dim: int | None = None,
        added_proj_bias: bool = False,
        out_bias: bool = False,
        eps: float = 1e-5,
        out_dim: int | None = None,
        quant: Flux2BlockQuant = Flux2BlockQuant(),  # noqa: B008
    ) -> None:
        if bias or added_proj_bias or out_bias:
            raise ValueError("Flux2Attention has no bias.")
        self.head_dim = dim_head
        self.inner_dim = out_dim if out_dim is not None else dim_head * heads
        self.heads = out_dim // dim_head if out_dim is not None else heads
        self.added_kv_proj_dim = added_kv_proj_dim
        out_dim = out_dim if out_dim is not None else query_dim

        self.to_q = _column_linear(
            query_dim, self.inner_dim, quant_config=quant.attn_qkv
        )
        self.to_k = _column_linear(
            query_dim, self.inner_dim, quant_config=quant.attn_qkv
        )
        self.to_v = _column_linear(
            query_dim, self.inner_dim, quant_config=quant.attn_qkv
        )
        self.norm_q = _QKNorm(dim_head, eps=eps)
        self.norm_k = _QKNorm(dim_head, eps=eps)
        # Checkpoints carry the single output projection as
        # ``to_out.0.weight``.  Match that layout via a single-element
        # ``ModuleList`` here.
        self.to_out = ModuleList[Linear | QuantizedLinear](
            [
                _row_linear(
                    self.inner_dim,
                    out_dim,
                    quant_config=quant.attn_out,
                )
            ]
        )

        self.norm_added_q: RMSNorm | None
        self.norm_added_k: RMSNorm | None
        self.add_q_proj: ColumnParallelLinear | QuantizedLinear | None
        self.add_k_proj: ColumnParallelLinear | QuantizedLinear | None
        self.add_v_proj: ColumnParallelLinear | QuantizedLinear | None
        self.to_add_out: RowParallelLinear | QuantizedLinear | None

        if added_kv_proj_dim is not None:
            self.norm_added_q = _QKNorm(dim_head, eps=eps)
            self.norm_added_k = _QKNorm(dim_head, eps=eps)
            self.add_q_proj = _column_linear(
                added_kv_proj_dim,
                self.inner_dim,
                quant_config=quant.added_attn_qkv,
            )
            self.add_k_proj = _column_linear(
                added_kv_proj_dim,
                self.inner_dim,
                quant_config=quant.added_attn_qkv,
            )
            self.add_v_proj = _column_linear(
                added_kv_proj_dim,
                self.inner_dim,
                quant_config=quant.added_attn_qkv,
            )
            self.to_add_out = _row_linear(
                self.inner_dim,
                query_dim,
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
        image_rotary_emb: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Apply joint image+text attention.

        Args:
            hidden_states: Image tokens of shape ``[B, S_img, D]``.
            encoder_hidden_states: Optional text tokens of shape
                ``[B, S_txt, D_enc]``.  When provided (and
                ``added_kv_proj_dim`` is set), enables dual-stream mode.
            image_rotary_emb: Optional packed rotary embeddings from
                :func:`flux2_rope_freqs_cis`, applied jointly to Q/K.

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
            query, key = _apply_flux2_qk_rope(query, key, image_rotary_emb)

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

            hidden_out = _replicated(self.to_out[0](hidden_out))
            if self.to_add_out is None:
                raise ValueError("Encoder output projection is not initialized")
            encoder_out = _replicated(self.to_add_out(encoder_out))
            return hidden_out, encoder_out

        return _replicated(self.to_out[0](hidden_states))


class Flux2ParallelSelfAttention(Module[..., Tensor]):
    """Single-stream parallel self-attention + MLP block.

    One fused ``[Q | K | V | gate | up]`` input projection feeds the
    attention and a SwiGLU MLP, and one fused ``[attn | mlp]`` output
    projection produces the residual. FLUX.2's single-stream Linears have
    no bias.

    Both projections keep their checkpoint weights. On several devices,
    each device holds its slice of every part of ``to_qkv_mlp_proj`` and
    the ``to_out`` columns for its own heads and MLP slice (see
    :func:`_shard_parts`), so each projection is one matmul per device.
    """

    def __init__(
        self,
        query_dim: int,
        heads: int = 8,
        dim_head: int = 64,
        bias: bool = False,
        out_bias: bool = False,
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
        if bias or out_bias:
            raise ValueError("Flux2ParallelSelfAttention has no bias.")
        self.head_dim = dim_head
        self.inner_dim = out_dim if out_dim is not None else dim_head * heads
        self.heads = out_dim // dim_head if out_dim is not None else heads
        out_dim = out_dim if out_dim is not None else query_dim

        self.mlp_hidden_dim = int(query_dim * mlp_ratio)
        self.mlp_mult_factor = mlp_mult_factor

        _, self.mesh = defaults()
        with _fused_weight_scope(self.mesh):
            fused_dim = (
                self.inner_dim * 3 + self.mlp_hidden_dim * mlp_mult_factor
            )
            self.to_qkv_mlp_proj = _linear(
                query_dim, fused_dim, bias=False, quant_config=quant_config
            )
            self.to_out = _linear(
                self.inner_dim + self.mlp_hidden_dim,
                out_dim,
                bias=False,
                quant_config=quant_config,
            )
        self.mlp_act_fn = Flux2SwiGLU()
        self.norm_q = _QKNorm(dim_head, eps=eps)
        self.norm_k = _QKNorm(dim_head, eps=eps)

    def _in_weight(self) -> Tensor | NVFP4Tensor:
        return _shard_parts(
            self.to_qkv_mlp_proj.weight,
            [self.inner_dim] * 3 + [self.mlp_hidden_dim] * 2,
            axis=0,
            mesh=self.mesh,
        )

    def _out_weight(self) -> Tensor | NVFP4Tensor:
        return _shard_parts(
            self.to_out.weight,
            [self.inner_dim, self.mlp_hidden_dim],
            axis=1,
            mesh=self.mesh,
        )

    def _project_in(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Returns the query, key, value and SwiGLU MLP output for ``x``."""
        qkv_dim = self.inner_dim * 3
        mlp_dim = self.mlp_hidden_dim * self.mlp_mult_factor
        if self.mesh.num_devices == 1:
            qkv, mlp = self.to_qkv_mlp_proj(x).split(
                [qkv_dim, mlp_dim], axis=-1
            )
            query, key, value = F.chunk(qkv, 3, axis=-1)
            return query, key, value, self.mlp_act_fn(mlp)
        sizes = [self.inner_dim] * 3 + [self.mlp_hidden_dim] * 2
        weight = self._in_weight()
        num_devices = self.mesh.num_devices
        query, key, value, gate, up = _split_shards(
            quant_ops.matmul(x, weight), [size // num_devices for size in sizes]
        )
        return query, key, value, F.silu(gate) * up

    def _project_out(self, attn: Tensor, mlp: Tensor) -> Tensor:
        """Returns ``to_out`` of the concatenated attention and MLP outputs."""
        if self.mesh.num_devices == 1:
            return self.to_out(F.concat([attn, mlp], axis=-1))
        weight = self._out_weight()
        return _replicated(
            quant_ops.matmul(_concat_shards([attn, mlp]), weight)
        )

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        image_rotary_emb: Tensor | None = None,
    ) -> Tensor:
        """Apply parallel self-attention and MLP, return fused residual."""
        del attention_mask  # FLUX.2 attends without a mask.

        batch_size = hidden_states.shape[0]
        seq_len = hidden_states.shape[1]
        heads_shape: list[DimLike] = [
            batch_size,
            seq_len,
            self.heads,
            self.head_dim,
        ]
        query, key, value, mlp_out = self._project_in(hidden_states)
        query = self.norm_q(query.reshape(heads_shape))
        key = self.norm_k(key.reshape(heads_shape))
        value = value.reshape(heads_shape)

        if image_rotary_emb is not None:
            query, key = _apply_flux2_qk_rope(query, key, image_rotary_emb)

        attn_out = _flash_attention(
            query, key, value, scale=1.0 / (self.head_dim**0.5)
        )
        attn_out = attn_out.reshape([batch_size, seq_len, self.inner_dim])
        attn_out = attn_out.cast(query.dtype)
        return self._project_out(attn_out, mlp_out)
