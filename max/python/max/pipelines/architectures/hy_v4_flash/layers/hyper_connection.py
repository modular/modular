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

"""Identity hyper-connections (iHC) for Hy4-flash (ModuleV3).

Hy4-flash keeps ``hc_mult`` residual streams like DeepSeek-V4's mHC but drops the
``comb`` mixer and its Sinkhorn projection: each stream is carried forward
unchanged and only receives the sublayer output scaled by ``post``. That is
why this is not :class:`max.nn.HyperConnection`, whose fused gate
kernel always computes ``comb``.
"""

from __future__ import annotations

from max import functional as F
from max.dtype import DType
from max.nn import Module
from max.nn._graph_ops import ihc_pre_fused_supports, ihc_pre_supports
from max.nn.kernels.hyper_connection import (
    ihc_pre,
    ihc_pre_fused,
    ihc_pre_write_back,
)
from max.nn.norm import RMSNorm
from max.tensor import Tensor

from ..model_config import HYV4FlashConfig

__all__ = ["HYV4FlashHyperConnection", "HYV4FlashHyperHead", "write_back"]


def write_back(streams: Tensor, y: Tensor, gates: Tensor) -> Tensor:
    """Adds a sublayer output into every stream, scaled by ``post``.

    Args:
        streams: The ``[tokens, hc_mult, hidden_size]`` streams the site read.
        y: The sublayer output, ``[tokens, hidden_size]``.
        gates: The site's float32 ``[tokens, 2 * hc_mult]`` gates; ``post``
            is the second half.

    Returns:
        The updated streams, same shape and dtype as ``streams``.
    """
    post = gates[:, int(streams.shape[1]) :]
    updated = post.unsqueeze(-1) * y.cast(DType.float32).unsqueeze(
        1
    ) + streams.cast(DType.float32)
    return updated.cast(streams.dtype)


def _fused(streams: Tensor, fn: Tensor) -> bool:
    _, hc_mult, hidden = streams.shape
    return ihc_pre_fused_supports(
        int(hc_mult),
        int(hidden),
        int(fn.shape[0]),
        streams.dtype,
        streams.mesh.devices[0],
    )


def _collapse_norm(
    streams: Tensor,
    fn: Tensor,
    base: Tensor,
    scale: Tensor,
    norm: RMSNorm,
    *,
    hc_magnitude: float,
    hc_eps: float,
    rms_norm_eps: float,
) -> tuple[Tensor, Tensor]:
    """Returns ``(norm(sum_j pre_j * streams[:, j]), gates)``.

    ``gates`` is float32 ``[rows, len(fn)]``: ``pre``, then ``post`` when
    ``fn`` has ``2 * hc_mult`` rows. Where :func:`ihc_pre_fused_supports` or
    :func:`ihc_pre_supports` accepts the site, a fused op reads the streams
    in their own dtype and applies the norm; elsewhere, as on a host that
    does not see the target GPU, the same math runs in graph ops.
    """
    rows, hc_mult, hidden = streams.shape
    if _fused(streams, fn):
        x, gates = ihc_pre_fused(
            streams,
            fn,
            base,
            scale,
            norm.weight.cast(streams.dtype),
            hc_magnitude=hc_magnitude,
            hc_eps=hc_eps,
            rms_eps=rms_norm_eps,
            norm_eps=norm.eps,
        )
        return x.rebind_mapping(streams.mapping), gates.rebind_mapping(
            streams.mapping
        )
    if ihc_pre_supports(
        int(hc_mult),
        int(hidden),
        int(fn.shape[0]),
        streams.dtype,
        streams.mesh.devices[0],
    ):
        x, gates = ihc_pre(
            streams,
            fn,
            base,
            scale,
            norm.weight.cast(streams.dtype),
            hc_magnitude=hc_magnitude,
            hc_eps=hc_eps,
            rms_eps=rms_norm_eps,
            norm_eps=norm.eps,
        )
        return x.rebind_mapping(streams.mapping), gates.rebind_mapping(
            streams.mapping
        )
    flat = streams.cast(DType.float32).reshape([rows, hc_mult * hidden])
    rms = F.rsqrt((flat * flat).mean(axis=-1) + rms_norm_eps)
    mixes = (flat @ fn.T) * rms
    bands = [
        F.sigmoid(band * scale[i] + bias)
        for i, (band, bias) in enumerate(
            zip(
                mixes.split(int(hc_mult), axis=-1),
                base.split(int(hc_mult)),
                strict=True,
            )
        )
    ]
    gates = (
        F.concat([bands[0], *(hc_magnitude * b for b in bands[1:])], axis=-1)
        + hc_eps
    )
    pre = gates[:, : int(hc_mult)].unsqueeze(-1)
    x = (pre * streams.cast(DType.float32)).sum(axis=1).squeeze(1)
    return norm(x.cast(streams.dtype)), gates


class HYV4FlashHyperConnection(Module[..., tuple[Tensor, Tensor, Tensor]]):
    """One iHC site, wrapped around a decoder sublayer.

    Weights are ``fn [2 * hc_mult, hc_mult * hidden_size]``,
    ``base [2 * hc_mult]`` and ``scale [2]``, all float32; the first half of
    ``fn`` and ``base`` drives ``pre``, the second half ``post``. A site
    takes the previous site's pending write-back, so one kernel can write it
    and run this site's gates::

        streams, gates, x = hc(streams, norm, (y_prev, gates_prev))
        y = sublayer(x)
        # (y, gates) is the next site's pending write-back.

    Args:
        config: The model config; ``hc_mult``, ``hidden_size``,
            ``hc_magnitude``, ``hc_eps`` and ``rms_norm_eps`` are read from it.
    """

    fn: Tensor
    base: Tensor
    scale: Tensor

    def __init__(self, config: HYV4FlashConfig) -> None:
        super().__init__()
        self.hc_mult = config.hc_mult
        self.hc_magnitude = config.hc_magnitude
        self.hc_eps = config.hc_eps
        self.rms_norm_eps = config.rms_norm_eps
        self.fn = Tensor.zeros(
            [2 * self.hc_mult, self.hc_mult * config.hidden_size],
            dtype=DType.float32,
        )
        self.base = Tensor.zeros([2 * self.hc_mult], dtype=DType.float32)
        self.scale = Tensor.zeros([2], dtype=DType.float32)

    def forward(
        self,
        streams: Tensor,
        norm: RMSNorm,
        pending: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Writes back ``pending``, then computes the gates and sublayer input.

        Args:
            streams: ``[total_seq_len, hc_mult, hidden_size]``.
            norm: The sublayer's input norm, applied to the collapsed
                streams.
            pending: The previous site's sublayer output and gates, not yet
                written into ``streams``.

        Returns:
            ``(streams, gates, x)``: the streams with ``pending`` written
            back, the float32 ``[total_seq_len, 2 * hc_mult]`` gates, and
            ``norm`` of the collapse, ``[total_seq_len, hidden_size]`` in
            ``streams``' dtype.
        """
        if pending is not None and _fused(streams, self.fn):
            y, prev_gates = pending
            mapping = streams.mapping
            streams, x, gates = ihc_pre_write_back(
                streams,
                y,
                prev_gates,
                self.fn,
                self.base,
                self.scale,
                norm.weight.cast(streams.dtype),
                hc_magnitude=self.hc_magnitude,
                hc_eps=self.hc_eps,
                rms_eps=self.rms_norm_eps,
                norm_eps=norm.eps,
            )
            return (
                streams.rebind_mapping(mapping),
                gates.rebind_mapping(mapping),
                x.rebind_mapping(mapping),
            )
        if pending is not None:
            streams = write_back(streams, *pending)
        x, gates = _collapse_norm(
            streams,
            self.fn,
            self.base,
            self.scale,
            norm,
            hc_magnitude=self.hc_magnitude,
            hc_eps=self.hc_eps,
            rms_norm_eps=self.rms_norm_eps,
        )
        return streams, gates, x


class HYV4FlashHyperHead(Module[[Tensor, RMSNorm], Tensor]):
    """Collapses the residual streams into one normalized sequence.

    Weights are ``hc_fn [hc_mult, hc_mult * hidden_size]``,
    ``hc_base [hc_mult]`` and ``hc_scale [1]``, all float32.

    Args:
        config: The model config; ``hc_mult``, ``hidden_size``, ``hc_eps``
            and ``rms_norm_eps`` are read from it.
    """

    hc_fn: Tensor
    hc_base: Tensor
    hc_scale: Tensor

    def __init__(self, config: HYV4FlashConfig) -> None:
        super().__init__()
        self.hc_eps = config.hc_eps
        self.rms_norm_eps = config.rms_norm_eps
        hc_mult = config.hc_mult
        self.hc_fn = Tensor.zeros(
            [hc_mult, hc_mult * config.hidden_size], dtype=DType.float32
        )
        self.hc_base = Tensor.zeros([hc_mult], dtype=DType.float32)
        self.hc_scale = Tensor.zeros([1], dtype=DType.float32)

    def forward(self, streams: Tensor, norm: RMSNorm) -> Tensor:
        """Returns ``norm`` of the collapsed sequence, in ``streams``' dtype.

        Args:
            streams: ``[total_seq_len, hc_mult, hidden_size]``.
            norm: The model's final norm.
        """
        x, _ = _collapse_norm(
            streams,
            self.hc_fn,
            self.hc_base,
            self.hc_scale,
            norm,
            hc_magnitude=1.0,
            hc_eps=self.hc_eps,
            rms_norm_eps=self.rms_norm_eps,
        )
        return x
