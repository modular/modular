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
"""Single-pass manifold-constrained Hyper-Connections (mHC) for V4.1.

V4.1's mHC runs ``hc_mult`` parallel residual streams through every decoder
sublayer. Unlike V4 there is no ``hc_head``: the sublayer input is collapsed
with the *previous* sublayer's ``pre`` (the "shifted post+pre" schedule --
each site's coefficients are computed from the stream *after* the previous
site's post/comb write-back), and the final trunk output is collapsed with
the *last FFN's* ``pre``.

These are pure functions: the layer holds the checkpoint parameters
(``hc_{attn,ffn}_{fn,base,scale}``) and passes them in, so the caller owns
every tensor. The three ``pre_mix`` states are distinct (see
:class:`_PreMixOmitted` and :func:`mhc_shifted_post_pre`).

Each boundary between two sublayers is the one-kernel ``hyper_connection.mega_mhc``
step (:func:`mhc_fused_post_pre`); the composed :func:`mhc_post` and
:func:`mhc_pre` remain for the trunk's first site, the Engram sites and
the tap capture. A tensor-parallel caller reduces its sublayer partials
with the ordinary all-reduce and then feeds the whole ``y`` to the step.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Generic, TypeVar

from max import functional as F
from max.dtype import DType
from max.graph import BufferType, Dim, TensorType, TensorValue, ops
from max.nn import Module
from max.nn._graph_ops import (
    _block_scaled_quantize_out_types,
    _is_sm10x_gpu,
    mhc_post_supports,
)
from max.nn._graph_ops import mhc_post as _mhc_post_kernel
from max.nn.hyper_connection import (
    collapse_streams,
    identity_collapse,
    mhc_final_collapse,
)
from max.nn.kernels import hyper_connection_gates
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, DeviceMesh

from .mxfp8_linear import Mxfp8Rows, trace_device_is_gpu
from .norm import RMSNorm

if TYPE_CHECKING:
    from ..layer_resolver import LayerInfo
    from ..model_config import DeepseekV41Config

# Arrival counters one fused step keeps between calls.
_MEGA_MHC_COUNTERS = 1136


class _PreMixOmitted:
    """Sentinel distinguishing an omitted ``pre_mix`` from ``None``.

    ``pre_mix=None`` selects the V4.1 layer-0 identity collapse (copy stream
    0, unweighted); omitting the argument selects the classic behavior
    (collapse with this site's own freshly computed ``pre``). Conflating the
    two is a silent correctness bug: at the trunk's first sublayer every
    stream copy holds the same broadcast embedding, so a fresh-``pre``
    collapse there computes ``sum(pre) * stream[:, 0]`` and ``sum(pre)`` is
    generically not 1.
    """


_PRE_MIX_OMITTED = _PreMixOmitted()


def claim_replicated(t: Tensor, like: Tensor | None = None) -> Tensor:
    """Claims a rule-less op result on its mesh.

    Ops without a sharding rule (the mHC gate kernel, the Engram gather)
    return ``Unknown``-placed results under TP, which a rule-based ``F``
    op cannot consume. Every rank computes them from its whole,
    replicated operands, so the placement is genuinely ``Replicated``.
    Under data parallelism the operands are per-rank rows, so the claim
    follows a distributed ``like``'s mapping instead.

    Args:
        t: The rule-less op result, single-device or Unknown-distributed.
        like: The operand the result's rows follow; a distributed ``like``
            (data parallelism) puts the claim on its mapping.

    Returns:
        ``t``, claimed on its mesh (single-device tensors pass through
        unchanged).
    """
    if not t.is_distributed:
        return t
    if like is not None and like.is_distributed:
        return t.rebind_mapping(like.mapping)
    return t.rebind_mapping(DeviceMapping.replicated(t.mesh))


def _hc_gates(
    stream: Tensor,
    hc_fn: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    hc_mult: int,
    norm_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Computes the ``pre`` / ``post`` / ``comb`` coefficients for one site.

    ``stream`` is ``[rows, hc_mult, hidden]``; the RMS statistic runs over the
    whole flattened ``hc_mult * hidden`` vector, one statistic per row,
    matching the reference's ``hc_mixes``. The gate math runs in
    float32 and the graph op also expects a float32 projection, so the
    stream is cast up front.
    """
    rows = stream.shape[0]
    flat = stream.cast(DType.float32).reshape([rows, hc_mult * stream.shape[2]])
    rms = F.rsqrt(F.mean(flat * flat, axis=-1) + norm_eps)
    pre, post, comb = hyper_connection_gates(
        (flat @ hc_fn.T) * rms,
        hc_base,
        hc_scale,
        hc_mult=hc_mult,
        hc_eps=hc_eps,
        hc_sinkhorn_iters=sinkhorn_iters,
    )
    # The gate op has no sharding rule, so its results are Unknown-placed
    # under a mesh and the reshape below would carry that Unknown into
    # placements the collapse's rule math cannot match. Every rank
    # computes them from its whole (replicated) operands -- or, under
    # data parallelism, from its own row shard, which matches the
    # stream's mapping -- so claim them there before anything else.
    pre = claim_replicated(pre, stream)
    post = claim_replicated(post, stream)
    comb = claim_replicated(comb, stream)
    return pre, post, comb.reshape([rows, hc_mult, hc_mult])


def mhc_pre(
    stream: Tensor,
    hc_fn: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    hc_mult: int,
    pre_mix: Tensor | _PreMixOmitted | None = _PRE_MIX_OMITTED,
    norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Starts one site on an already post-updated stream: gates and collapse.

    This is the pre-only half of :func:`mhc_shifted_post_pre`. Use it when
    the caller must touch the stream between the previous site's write-back
    and this site's gates, which is the Engram case: the reference computes
    ``Engram(post(y, residual))`` and only then the gates and the carried
    collapse.
    Engram's per-stream gates do not commute with ``comb``, so the order is
    load-bearing::

        stream = mhc_post(y, stream, post, comb, hc_mult)
        stream = engram(stream)  # all hc_mult streams, per-stream gates
        post, comb, pre, collapsed = mhc_pre(
            stream, ..., hc_mult, pre_mix=carried_pre
        )

    Args:
        stream: The post-updated (and post-Engram, when applicable)
            streams, ``[rows, hc_mult, hidden]``.
        hc_fn: This site's projection, float32 ``[hc_mult * (hc_mult + 2),
            hc_mult * hidden]``.
        hc_scale: Per-band scale, float32 ``[3]``, ``pre``/``post``/``comb``.
        hc_base: Per-output bias, float32 ``[hc_mult * (hc_mult + 2)]``.
        hc_mult: The number of parallel streams.
        pre_mix: The collapse weights; three distinct states.

            - *omitted* (the default): this site's own freshly computed
              ``pre`` collapses the stream (the classic ModuleV3
              :class:`~max.nn.HyperConnection` reading).
            - ``None``: the identity carry. The trunk's first attention site
              copies stream 0 unweighted, because
              every stream holds the same broadcast embedding there.
            - a carried tensor: the previous site's ``pre``, float32
              ``[rows, hc_mult]``.
        norm_eps: The unweighted RMSNorm epsilon. V4.1 uses ``rms_norm_eps``
            (``1e-20``); the V3 module defaults to ``1e-6``, so pass it
            explicitly.
        hc_eps: The ``pre`` offset and Sinkhorn epsilon (``hc_eps``, ``1e-6``).
        sinkhorn_iters: Sinkhorn-Knott iterations (20).

    Returns:
        ``(post, comb, pre, collapsed)``: this site's write-back coefficients
        (for the next boundary), its collapse weights ``pre`` (the next
        site's ``pre_mix``; the final collapse's input at the last FFN), and
        the sublayer input ``collapsed`` ``[rows, hidden]`` in ``stream``'s
        dtype, for the caller to normalize.
    """
    pre, post, comb = _hc_gates(
        stream,
        hc_fn,
        hc_scale,
        hc_base,
        hc_mult,
        norm_eps,
        hc_eps,
        sinkhorn_iters,
    )
    if pre_mix is None:
        collapsed = identity_collapse(stream, hc_mult)
    else:
        mix = pre_mix if isinstance(pre_mix, Tensor) else pre
        collapsed = collapse_streams(stream, mix).cast(stream.dtype)
    return post, comb, pre, collapsed


def _mega_post_pre(
    sublayer_out: TensorValue,
    stream: TensorValue,
    post_mix: TensorValue,
    comb_mix: TensorValue,
    pre_mix: TensorValue,
    hc_fn: TensorValue,
    hc_scale: TensorValue,
    hc_base: TensorValue,
    norm_weight: TensorValue,
    norm_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    rms_eps: float,
    mxfp8: bool,
) -> tuple[TensorValue, ...]:
    """Run the fused mHC writeback, gates, collapse, and normalization step."""
    device = stream.device
    hc_mult, hidden = int(stream.shape[1]), int(stream.shape[2])
    rows = stream.shape[0]
    counters = ops.buffer_create(
        BufferType(DType.uint64, [_MEGA_MHC_COUNTERS], device=device),
        init_value=0,
    )
    out_types = [
        TensorType(DType.bfloat16, [rows, hc_mult, hidden], device),
        TensorType(DType.float32, [rows, hc_mult], device),
        TensorType(DType.float32, [rows, hc_mult], device),
        TensorType(DType.float32, [rows, hc_mult * hc_mult], device),
        TensorType(DType.bfloat16, [rows, hidden], device),
    ]
    if mxfp8:
        out_types += _block_scaled_quantize_out_types(
            rows,
            Dim(hidden),
            name="hidden",
            sf_vector_size=32,
            scales_type=DType.float8_e8m0fnu,
            out_type=DType.float8_e4m3fn,
            device=device,
        )
    results = ops.inplace_custom(
        "hyper_connection.mega_mhc.mxfp8"
        if mxfp8
        else "hyper_connection.mega_mhc",
        device=device,
        values=[
            ops.cast(sublayer_out, DType.bfloat16),
            stream,
            post_mix,
            ops.reshape(comb_mix, [rows, hc_mult * hc_mult]),
            pre_mix,
            ops.cast(hc_fn, DType.float32),
            ops.cast(hc_scale, DType.float32),
            ops.cast(hc_base, DType.float32),
            ops.cast(norm_weight, DType.bfloat16),
            counters,
        ],
        out_types=out_types,
        parameters={
            "hidden": hidden,
            "shifted": True,
            "hc_norm_eps": norm_eps,
            "hc_pre_eps": hc_eps,
            "hc_post_scale": 2.0,
            "sinkhorn_eps": hc_eps,
            "sinkhorn_iters": sinkhorn_iters,
            "rms_norm_eps": rms_eps,
        },
    )
    streams, new_pre, new_post, new_comb, normed, *quantized = (
        r.tensor for r in results
    )
    return (
        streams,
        new_pre,
        new_post,
        ops.reshape(new_comb, [rows, hc_mult, hc_mult]),
        normed,
        *quantized,
    )


_mega_post_pre_op = F.functional(_mega_post_pre)
# No sharding rule, like the step above: it runs on each rank's own rows
# (or its replicated copy), and the caller claims the placement.
_mhc_post_op = F.functional(_mhc_post_kernel)


def mhc_fused_post_pre(
    stream: Tensor,
    sublayer_out: Tensor,
    post_mix: Tensor,
    comb_mix: Tensor,
    pre_mix: Tensor,
    hc_fn: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    norm: RMSNorm,
    norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
    *,
    mxfp8: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Mxfp8Rows | None]:
    """Fuse the previous writeback with this site's mHC gates and normalization."""
    stream_next, pre, post, comb, normed, *quantized = _mega_post_pre_op(
        sublayer_out,
        stream,
        post_mix,
        comb_mix,
        pre_mix,
        hc_fn,
        hc_scale,
        hc_base,
        norm.weight,
        norm_eps,
        hc_eps,
        sinkhorn_iters,
        norm.eps,
        mxfp8 and _is_sm10x_gpu(),
    )
    rows = (
        Mxfp8Rows(*(claim_replicated(t, stream) for t in quantized))
        if quantized
        else None
    )
    return (
        claim_replicated(stream_next, stream),
        claim_replicated(post, stream),
        claim_replicated(comb, stream),
        claim_replicated(pre, stream),
        claim_replicated(normed, stream),
        rows,
    )


def mhc_post(
    sublayer_out: Tensor,
    stream: Tensor,
    post_mix: Tensor,
    comb_mix: Tensor,
    hc_mult: int,
) -> Tensor:
    """Applies the previous site's ``post`` and ``comb`` to the stream.

    ``post_out[j] = post[j] * y + sum_i comb[i, j] * stream[i]`` -- the
    ``comb`` axis order: row ``i`` is the *input* stream index, column
    ``j`` the *output* stream index (the reference's
    ``einsum("...ij,...ih->...jh", comb, residual)``).

    Args:
        sublayer_out: The previous site's output ``y``, ``[rows, hidden]``.
        stream: The streams to mix, ``[rows, hc_mult, hidden]``.
        post_mix: ``post``, float32 ``[rows, hc_mult]``.
        comb_mix: ``comb``, float32 ``[rows, hc_mult, hc_mult]``.
        hc_mult: The number of parallel streams.

    Returns:
        The mixed stream, ``[rows, hc_mult, hidden]``, in ``stream``'s dtype.
    """
    # The write-back kernel where it takes the shape: the batched matmul
    # below lowers to the naive kernel, which costs milliseconds at a full
    # prefill chunk. Both round once, from float32, to ``stream``'s dtype.
    if trace_device_is_gpu(stream.mesh.devices[0]) and mhc_post_supports(
        hc_mult, int(stream.shape[2]), stream.dtype
    ):
        written = _mhc_post_op(
            stream, sublayer_out.cast(stream.dtype), post_mix, comb_mix
        )
        return claim_replicated(written, stream)
    y = sublayer_out.cast(DType.float32)
    # mixed[r, j, d] = sum_i comb[i, j] * stream[i, d]: contract comb's
    # first (input-stream) axis against the stream axis of `stream`.
    mixed = comb_mix.permute([0, 2, 1]) @ stream.cast(DType.float32)
    out = post_mix.unsqueeze(-1) * y.unsqueeze(-2) + mixed
    return out.cast(stream.dtype)


def mhc_initial(
    stream: Tensor,
    hc_fn: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    hc_mult: int,
    norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The trunk's first site: gates from the initial stream, identity carry.

    The embedding is broadcast to ``hc_mult`` copies, so the first attention
    site collapses with the identity mix (copy stream 0 unweighted, HF
    the reference): :func:`mhc_pre` with ``pre_mix=None`` on the
    broadcast embedding, with no previous post to apply.

    Returns:
        ``(post, comb, pre, collapsed)`` for the first attention site.
        ``collapsed`` is the layer-0 attention input -- stream 0, copied
        unweighted -- in ``stream``'s dtype, for the caller to normalize;
        the identity collapse is applied here because this function holds
        no norm weights.
    """
    return mhc_pre(
        stream,
        hc_fn,
        hc_scale,
        hc_base,
        hc_mult,
        None,
        norm_eps,
        hc_eps,
        sinkhorn_iters,
    )


def mhc_identity_writeback(
    stream: Tensor, y: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """Return identity writeback gates, reusing the supplied ``y`` tensor."""
    if y is None:
        rows, hidden = stream.shape[0], stream.shape[2]
        y = F.zeros([rows, hidden], dtype=DType.bfloat16, device=stream.mapping)
    post, comb = _identity_gates(stream)
    return y, post, comb


def _identity_gates(
    stream: Tensor,
) -> tuple[Tensor, Tensor]:
    """The identity write-back's ``post`` and row-major ``comb``."""
    rows, hc_mult = stream.shape[0], int(stream.shape[1])
    post = F.zeros([rows, hc_mult], dtype=DType.float32, device=stream.mapping)
    one = F.ones([rows, 1], dtype=DType.float32, device=stream.mapping)
    # [1, 0..0, 1, 0..0, ...]: a one every hc_mult + 1 entries, row-major.
    pieces = []
    for _ in range(hc_mult - 1):
        pieces += [one, post]
    pieces.append(one)
    return post, F.concat(pieces, axis=1)


_WindowT = TypeVar("_WindowT")


class MHCDrafterStage(
    Module[..., tuple[Tensor, Tensor, Tensor, Tensor, Tensor]],
    Generic[_WindowT],
    ABC,
):
    """One drafter sublayer between two fused mHC boundaries.

    The shared body of a block drafter's stage: the checkpoint's hc
    tables, the two norms and the ``mhc_fused_post_pre`` schedule. A
    model sets ``attn`` and ``ffn`` and answers :meth:`attend`; the one
    difference between the drafter families is whether the attention
    also reads the block's absolute positions.
    """

    hc_attn_fn: Tensor
    hc_attn_base: Tensor
    hc_attn_scale: Tensor
    hc_ffn_fn: Tensor
    hc_ffn_base: Tensor
    hc_ffn_scale: Tensor
    attn: Module[..., Tensor]
    ffn: Module[..., Tensor]
    hc_mult: int

    def __init__(
        self, config: DeepseekV41Config, info: LayerInfo, mesh: DeviceMesh
    ) -> None:
        super().__init__()
        self.layer_id = info.layer_id
        self.hc_mult = config.hc_mult
        h = config.hidden_size
        self.attn_norm = RMSNorm(h, config.rms_norm_eps)
        self.ffn_norm = RMSNorm(h, config.rms_norm_eps)
        mix = (2 + config.hc_mult) * config.hc_mult
        for role in ("attn", "ffn"):
            setattr(
                self,
                f"hc_{role}_fn",
                Tensor.zeros(
                    [mix, config.hc_mult * h],
                    dtype=DType.float32,
                    device=mesh,
                ),
            )
            setattr(
                self,
                f"hc_{role}_base",
                Tensor.zeros([mix], dtype=DType.float32, device=mesh),
            )
            setattr(
                self,
                f"hc_{role}_scale",
                Tensor.zeros([3], dtype=DType.float32, device=mesh),
            )

    @abstractmethod
    def attend(
        self, x: Tensor, window: _WindowT, positions: Tensor | None = None
    ) -> Tensor:
        """Runs this stage's attention over ``x`` and its window."""

    def forward(
        self,
        y: Tensor,
        stream: Tensor,
        post: Tensor,
        comb: Tensor,
        pre: Tensor,
        window: _WindowT,
        positions: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """One stage on the deferred stream, returning its own deferred tail.

        Args:
            y: The previous stage's feed-forward output, unwritten.
            stream: The stream *before* that write-back, ``[t, hc, hidden]``.
            post: The previous stage's FFN ``post``, float32 ``[t, hc]``.
            comb: The previous stage's FFN ``comb``, row-major float32
                ``[t, hc * hc]``.
            pre: The carried collapse weights, float32 ``[t, hc]``.
            window: This stage's attention window.
            positions: ``[t]`` int32, each block row's absolute position,
                for an attention that reads them.

        Returns:
            ``(stream, pre, y, post, comb)``: the stream before this
            stage's feed-forward write-back, this stage's FFN ``pre``,
            and the unwritten feed-forward output with its gates.
        """
        stream, post, comb, pre, x, _ = mhc_fused_post_pre(
            stream,
            y,
            post,
            comb,
            pre,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            self.attn_norm,
        )
        y = self.attend(x, window, positions)
        stream, post, comb, pre, x, _ = mhc_fused_post_pre(
            stream,
            y,
            post,
            comb,
            pre,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            self.ffn_norm,
        )
        y = self.ffn(x)
        return stream, pre, y, post, comb


def run_mhc_stages(
    stages: Sequence[MHCDrafterStage[_WindowT]],
    hidden: Tensor,
    windows: Sequence[_WindowT],
    *,
    positions: Tensor | None = None,
) -> Tensor:
    """Runs a drafter's stages over the stream and collapses the result.

    The stage stack's shared schedule: the identity write-back seeds the
    stream, each stage runs between its two mHC boundaries, and the last
    stage's feed-forward write-back is materialized ahead of the final
    collapse. The caller applies its own final norm.

    Args:
        stages: The drafter's stages, in layer order.
        hidden: ``[rows, hidden]`` the already-embedded block rows.
        windows: Each stage's attention window, in stage order.
        positions: ``[rows]`` int32 absolute positions, for stages whose
            attention reads them.
    """
    hc = stages[0].hc_mult
    stream = F.stack([hidden] * hc, axis=1)
    pre = F.concat(
        [
            F.full(
                [hidden.shape[0], 1],
                1.0,
                dtype=DType.float32,
                device=hidden.mapping,
            ),
            F.full(
                [hidden.shape[0], hc - 1],
                0.0,
                dtype=DType.float32,
                device=hidden.mapping,
            ),
        ],
        axis=1,
    )
    # The embedding is finite, so it stands in for the identity's ``y``
    # instead of a zero fill.
    y, post, comb = mhc_identity_writeback(stream, hidden)
    for stage, window in zip(stages, windows, strict=True):
        stream, pre, y, post, comb = stage(
            y, stream, post, comb, pre, window, positions
        )
    # Materialize the last stage's feed-forward write-back, then collapse
    # with that stage's FFN ``pre`` -- the trunk's final-collapse schedule.
    stream = mhc_post(
        y,
        stream,
        post,
        comb.reshape([stream.shape[0], hc, hc]),
        hc,
    )
    return mhc_final_collapse(stream, pre)
