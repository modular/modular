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
"""The GLM-5.3-Flash decoder layer, on ModuleV3.

Manifold-constrained hyper-connections replace the residual add, so this layer
owns the residual arithmetic: each of its two sites collapses the
``[tokens, hc_mult, hidden]`` streams into the sublayer's input and writes the
sublayer's output back into all of them.

A layer returns its feed-forward output unwritten, as a :data:`Pending` write
back, and the next layer's attention site applies it. On SM100 each site that
follows a sublayer is then one ``hyper_connection.mega_mhc`` step: the write
back, the site's gates, the collapse and the input norm in one launch. On
gfx950 a site that follows a sublayer is one ``hyper_connection.mhc.post_pre``
op, which saves a launch per site at decode batch sizes.
"""

from __future__ import annotations

from typing import Generic, TypeVar, overload

from max import functional as F
from max.driver import accelerator_api
from max.dtype import DType
from max.nn import HyperConnection, Module, RMSNorm
from max.nn._graph_ops import (
    _is_sm10x_gpu,
    mhc_post_supports,
    mhc_pre_supports,
)
from max.nn.common_layers.moe_exchange import SupportsInputMapping, moe_forward
from max.nn.common_layers.quant_moe import ExpertParallelMoE
from max.nn.ep import EPBuffers
from max.nn.hyper_connection import collapse_streams
from max.nn.kernels import (
    hyper_connection_gates,
    mega_mhc,
    mega_mhc_shifted,
    mhc_post,
    mhc_post_pre,
)
from max.tensor import Tensor

from ..model_config import Glm5NextConfig
from .kda import KimiDeltaAttention
from .sparse_mla import Glm5NextSparseMLA
from .verify_capture import Captures, VerifyOperands, rebound

__all__ = ["Glm5NextDecoderLayer", "Pending", "feed_forward", "write_back"]


def write_back(
    streams: Tensor, y: Tensor, post: Tensor, comb: Tensor
) -> Tensor:
    """Places a sublayer output back into the streams.

    ``streams' = post * y + comb^T @ streams``. ``comb``'s columns sum to one,
    so contracting over its first stream axis makes the mix a convex
    combination of the incoming streams. On a GPU, for shapes it supports,
    the ``mhc_post`` kernel evaluates it in float32 and rounds once to the
    streams' dtype; elsewhere it is an outer product plus a small batched
    matmul in the streams' dtype.
    """
    hc_mult, hidden_size = streams.shape[1], streams.shape[2]
    # Under tensor parallelism the streams span a mesh, where Tensor.device
    # raises; every device in it shares one kind.
    if not streams.mesh.devices[0].is_host and mhc_post_supports(
        int(hc_mult), int(hidden_size), streams.dtype
    ):
        return mhc_post(streams, y, post, comb)
    dtype = streams.dtype
    placed = post.cast(dtype).unsqueeze(-1) * y.unsqueeze(1)
    mixed = comb.cast(dtype).transpose(-1, -2) @ streams
    return placed + mixed


def feed_forward(
    mlp: SupportsInputMapping, h: Tensor, ep: EPBuffers | None
) -> Tensor:
    """Runs a feed-forward block on the normalized ``h``.

    Args:
        mlp: The feed-forward block, dense or MoE.
        h: The normalized hidden states.
        ep: The exchange's buffers, for an expert-parallel MoE.

    Returns:
        The block's output, placed as ``h`` is: replicated over a
        tensor-parallel mesh, each replica's own rows under data parallelism.
    """
    # The dense blocks take no exchange buffers.
    if isinstance(mlp, ExpertParallelMoE):
        return moe_forward(mlp, h, ep=ep)
    return moe_forward(mlp, h)


Pending = tuple[Tensor, Tensor, Tensor]
"""A sublayer output not yet written back: ``(y, post, comb)``."""


def _mega_mhc_applies(streams: Tensor, hc: HyperConnection) -> bool:
    """Returns whether ``hyper_connection.mega_mhc`` can run a site.

    The op reads four bf16 streams whose width is a multiple of 1024, on
    SM100.
    """
    if any(device.is_host for device in streams.mesh.devices):
        return False
    return (
        _is_sm10x_gpu()
        and hc.hc_mult == 4
        and streams.dtype == DType.bfloat16
        and hc.hidden_size % 1024 == 0
    )


def _mhc_post_pre_applies(
    streams: Tensor, y: Tensor, hc: HyperConnection, norm: RMSNorm
) -> bool:
    """Returns whether ``hyper_connection.mhc.post_pre`` can run a site.

    The op fuses the write back with ``mhc_pre``, so it needs what
    ``HyperConnection`` needs of the fused ``mhc_pre`` path, plus a bf16
    sublayer output, and folds a plain ``RMSNorm`` of the streams' dtype.
    """
    return (
        accelerator_api() == "hip"
        and y.dtype == streams.dtype
        and type(norm) is RMSNorm
        and norm.weight.dtype == streams.dtype
        and mhc_pre_supports(
            hc.hc_mult,
            hc.hidden_size,
            streams.dtype,
            hc.hc_fn.dtype,
            streams.mesh.devices[0],
        )
    )


def _site(
    streams: Tensor, pending: Pending | None, hc: HyperConnection, norm: RMSNorm
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Applies a pending write back, then runs the hyper-connection site.

    Returns the streams, the site's ``post`` and ``comb``, and the sublayer's
    normalized input.
    """
    if pending is not None and _mega_mhc_applies(streams, hc):
        y, post, comb = pending
        new_streams, post, comb, h = mega_mhc(
            y.cast(DType.bfloat16),
            streams,
            post,
            comb,
            hc.hc_fn.cast(DType.float32),
            hc.hc_scale,
            hc.hc_base,
            norm.weight.cast(DType.bfloat16),
            hc.rms_norm_eps,
            hc.hc_eps,
            2.0,
            hc.hc_eps,
            hc.hc_sinkhorn_iters,
            norm.eps,
        )
        return new_streams, post, comb, h
    if pending is not None and _mhc_post_pre_applies(
        streams, pending[0], hc, norm
    ):
        y, post, comb = pending
        streams, post, comb, h, _ = mhc_post_pre(
            streams,
            y,
            post,
            comb,
            hc.hc_fn,
            hc.hc_base,
            hc.hc_scale,
            hc_sinkhorn_iters=hc.hc_sinkhorn_iters,
            rms_eps=hc.rms_norm_eps,
            hc_eps=hc.hc_eps,
            gamma=norm.weight,
            norm_eps=norm.eps,
        )
        return streams, post, comb, h
    if pending is not None:
        streams = write_back(streams, *pending)
    post, comb, h = hc(streams, norm)
    return streams, post, comb, h


def _delayed_site(
    streams: Tensor,
    pending: Pending | None,
    pre_mix: Tensor,
    hc: HyperConnection,
    norm: RMSNorm,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """As :func:`_site`, collapsing with the carried ``pre_mix``.

    The drafter's delayed schedule: each site's gates come from the
    post-updated streams, but the collapse weights are the previous
    site's ``pre``. Returns the streams, this site's ``post`` and
    ``comb``, its own ``pre`` for the next site, and the sublayer's
    normalized input.
    """
    if pending is not None and _mega_mhc_applies(streams, hc):
        y, post, comb = pending
        new_streams, pre, post, comb, h = mega_mhc_shifted(
            y.cast(DType.bfloat16),
            streams,
            post,
            comb,
            pre_mix,
            hc.hc_fn.cast(DType.float32),
            hc.hc_scale,
            hc.hc_base,
            norm.weight.cast(DType.bfloat16),
            hc.rms_norm_eps,
            hc.hc_eps,
            2.0,
            hc.hc_eps,
            hc.hc_sinkhorn_iters,
            norm.eps,
        )
        return new_streams, post, comb, pre, h
    if pending is not None:
        streams = write_back(streams, *pending)
    rows = streams.shape[0]
    flat = streams.cast(DType.float32).reshape(
        [rows, hc.hc_mult * hc.hidden_size]
    )
    rms = F.rsqrt(F.mean(flat * flat, axis=-1) + hc.rms_norm_eps)
    hc_fn = hc.hc_fn
    if hc_fn.dtype != DType.float32:
        hc_fn = hc_fn.cast(DType.float32)
    mix = (flat @ hc_fn.T) * rms
    pre, post, comb = hyper_connection_gates(
        mix,
        hc.hc_base,
        hc.hc_scale,
        hc_mult=hc.hc_mult,
        hc_eps=hc.hc_eps,
        hc_sinkhorn_iters=hc.hc_sinkhorn_iters,
    )
    # The gate op has no sharding rule, so claim its results on the
    # projection's mapping, as HyperConnection's own path does.
    pre, post, comb = (
        gate.rebind_mapping(mix.mapping) if mix.is_distributed else gate
        for gate in (pre, post, comb)
    )
    collapsed = collapse_streams(streams, pre_mix).cast(streams.dtype)
    return (
        streams,
        post,
        comb.reshape([rows, hc.hc_mult, hc.hc_mult]),
        pre,
        norm(collapsed),
    )


def _hyper_connection_site(config: Glm5NextConfig) -> HyperConnection:
    return HyperConnection(
        config.hidden_size,
        config.hc_mult,
        hc_sinkhorn_iters=config.hc_sinkhorn_iters,
        hc_eps=config.hc_eps,
        rms_norm_eps=config.rms_norm_eps,
        hc_fn_dtype=config.hc_fn_dtype,
    )


_MLP = TypeVar("_MLP", bound=SupportsInputMapping)


class Glm5NextDecoderLayer(Module[..., tuple[Tensor, Pending]], Generic[_MLP]):
    """One decoder layer: attention site, then feed-forward site.

    Args:
        config: The model config.
        self_attn: The attention sublayer, KDA or sparse MLA. Returns its
            output projection's partial sums.
        mlp: The feed-forward block, dense or MoE.
    """

    def __init__(
        self,
        config: Glm5NextConfig,
        self_attn: Module[..., Tensor],
        mlp: _MLP,
    ) -> None:
        self.self_attn = self_attn
        self.mlp = mlp
        self.input_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.hc_attn = _hyper_connection_site(config)
        self.hc_ffn = _hyper_connection_site(config)

    @overload
    def forward(
        self,
        streams: Tensor,
        attn_args: tuple[object, ...],
        ep: EPBuffers | None,
        pending: Pending | None = None,
        verify: None = None,
    ) -> tuple[Tensor, Pending]: ...

    @overload
    def forward(
        self,
        streams: Tensor,
        attn_args: tuple[object, ...],
        ep: EPBuffers | None,
        pending: Pending | None,
        verify: VerifyOperands,
    ) -> tuple[Tensor, Pending, Captures]: ...

    def forward(
        self,
        streams: Tensor,
        attn_args: tuple[object, ...],
        ep: EPBuffers | None,
        pending: Pending | None = None,
        verify: VerifyOperands | None = None,
    ) -> tuple[Tensor, Pending] | tuple[Tensor, Pending, Captures]:
        """Runs the layer's attention, then its MLP.

        Args:
            streams: The residual streams.
            attn_args: The attention sublayer's inputs after ``h``.
            ep: The exchange's buffers, for an expert-parallel MoE, or
                ``None``.
            pending: The previous layer's feed-forward output, not yet
                written back into ``streams``; ``None`` for the first layer.
            verify: The caller's verify binding, passed in so a shared
                layer subgraph can rebind it; ``None`` to use the binding
                set on the attention, if any.

        Returns:
            The streams and this layer's feed-forward output, not yet
            written back. With ``verify``, also the rollback captures the
            layer appended on each device.
        """
        if verify is None:
            return self._forward(streams, attn_args, ep, pending)
        attention = self.self_attn
        assert isinstance(attention, KimiDeltaAttention | Glm5NextSparseMLA)
        with rebound(attention, verify, streams.mesh.num_devices) as captures:
            out, out_pending = self._forward(streams, attn_args, ep, pending)
        return out, out_pending, captures

    def _forward(
        self,
        streams: Tensor,
        attn_args: tuple[object, ...],
        ep: EPBuffers | None,
        pending: Pending | None,
    ) -> tuple[Tensor, Pending]:
        streams, post, comb, h = _site(
            streams, pending, self.hc_attn, self.input_layernorm
        )
        # Under tensor parallelism the attention output is a sum of
        # per-device partials, reduced onto the replicated streams. A
        # data-parallel replica's output is already its own rows.
        y = self.self_attn(h, *attn_args).to(h.mapping)
        streams, post, comb, h = _site(
            streams, (y, post, comb), self.hc_ffn, self.post_attention_layernorm
        )
        return streams, (feed_forward(self.mlp, h, ep), post, comb)

    def forward_delayed(
        self,
        streams: Tensor,
        attn_args: tuple[object, ...],
        ep: EPBuffers | None,
        pending: Pending | None,
        pre_mix: Tensor,
    ) -> tuple[Tensor, Pending, Tensor]:
        """As :meth:`forward`, on the drafter's delayed mHC schedule.

        Each site collapses with the previous site's ``pre`` and returns
        its own for the next; the caller seeds the first site with the
        one-hot mix and collapses the final streams with the last
        feed-forward site's ``pre``.

        Args:
            streams: The residual streams.
            attn_args: The attention sublayer's inputs after ``h``.
            ep: The exchange's buffers, for an expert-parallel MoE, or
                ``None``.
            pending: The previous layer's feed-forward output, not yet
                written back into ``streams``; ``None`` for the first
                layer.
            pre_mix: The previous site's ``pre``, float32
                ``[rows, hc_mult]``.

        Returns:
            The streams, this layer's feed-forward output as a pending
            write back, and this layer's feed-forward site's ``pre``.
        """
        streams, post, comb, pre, h = _delayed_site(
            streams, pending, pre_mix, self.hc_attn, self.input_layernorm
        )
        y = self.self_attn(h, *attn_args).to(h.mapping)
        streams, post, comb, pre, h = _delayed_site(
            streams,
            (y, post, comb),
            pre,
            self.hc_ffn,
            self.post_attention_layernorm,
        )
        return streams, (feed_forward(self.mlp, h, ep), post, comb), pre
