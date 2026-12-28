# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Dragonfly's `moe.topk.router`: each token's top-k experts and their weights,
with every step past the logits in f32.

Per token, as the builtin GPU kernel computes it:

```text
scores  = softmax(logits) or sigmoid(logits)
picks   = top k of scores + expert_bias, descending; a tie goes to the lower
          expert index
weights = scores[picks], divided by their sum when `norm_weights`,
          times expert_scale[picks] * routed_scaling_factor
```

Rows are split over cores and HVX threads, and each row stays whole on one
thread, so the row loop needs no barrier. A thread stages its row of logits
in VTCM, widens it to f32, and scores, selects and weighs it there. The
selection reuses `_topk_row`, the per-row top-k of Dragonfly's `mo.top_k`.

HVX has no f32 divide, so the sigmoid takes its reciprocal from
`rcp_approx_fp32`, and the softmax divides once per row, in scalar code. The
exponential is `exp_approx_fp32_accurate`, about 1e-6 relative, taken twice
below -80 so that it keeps its order down to f32 underflow. A sigmoid scores
0 where the builtin's `exp(-x)` overflows f32, as the builtin does.

A NaN or -inf logit scores 0, and a row whose picks sum to 0 weighs 0.
"""

from std.math import align_up, max, min
from std.sys import simd_width_of, size_of
from std.utils.numerics import FPUtils, inf, min_or_neg_inf, nan

import extensibility
from extensibility import Input, Output, TileTensorable
from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    num_hvx_threads,
)
from qaic_max.vtcm import VTCMAllocator

from ._device import DRAGONFLY
from .declarative import LaunchConfig, _dim, _num_cores
from .softmax.exp import exp_approx_fp32_accurate, rcp_approx_fp32
from .softmax.reduce import reduce_add, reduce_max
from .topk import _core_row_range, _topk_row
from .utils import DRAGONFLY_NUM_CORES, monotone_key
from qaic_max.dma import DMAOps

comptime _VF: Int = simd_width_of[
    DType.float32, target=default_qaic_accelerator()
]()
comptime _F32Vec = SIMD[DType.float32, _VF]

# The HMX thread and the DMA thread take no part in routing.
comptime _NUM_COMPUTE_THREADS: Int = num_hvx_threads()

# Per-thread VTCM regions: the staged logits row, its f32 widening, the
# unbiased scores, the biased copy the top-k consumes, the bias, and the
# top-k's values and indices.
comptime _ROW_REGIONS: Int = 7


@always_inline
def _is_dead(x: _F32Vec) -> SIMD[DType.bool, _VF]:
    """Returns the lanes that are NaN or -inf."""
    comptime fp = FPUtils[DType.float32]
    var bits = x.to_bits[DType.uint32]()
    var nan = (bits & UInt32(fp.exponent_mantissa_mask())).gt(
        UInt32(fp.exponent_mask())
    )
    return nan | bits.eq(UInt32(fp.sign_mask() | fp.exponent_mask()))


@always_inline
def _widen[dtype: DType](v: SIMD[dtype, _VF]) -> _F32Vec:
    """Returns `v` in f32, keeping the NaNs and infinities that the HVX
    conversion from f16 does not."""
    comptime assert dtype == DType.float16, "only f16 needs widening"
    comptime fp = FPUtils[dtype]
    var bits = v.to_bits[DType.uint16]()
    var magnitude = bits & UInt16(fp.exponent_mantissa_mask())
    var exponent = UInt16(fp.exponent_mask())
    var infinity = (
        (bits & UInt16(fp.sign_mask()))
        .ne(0)
        .select(
            _F32Vec(min_or_neg_inf[DType.float32]()),
            _F32Vec(inf[DType.float32]()),
        )
    )
    return magnitude.gt(exponent).select(
        _F32Vec(nan[DType.float32]()),
        magnitude.eq(exponent).select(infinity, v.cast[DType.float32]()),
    )


@always_inline
def _exp(x: _F32Vec) -> _F32Vec:
    """Returns `exp(x)` for `x <= 0`, down to f32 underflow.

    `exp_approx_fp32_accurate` clamps its argument at -80, which would give
    every score below that the same value; the second factor is exactly 1
    above -80.
    """
    comptime floor = _F32Vec(-80)
    return exp_approx_fp32_accurate(max(x, floor)) * exp_approx_fp32_accurate(
        min(x - floor, 0)
    )


@always_inline
def _sigmoid(x: _F32Vec) -> _F32Vec:
    """Returns `1 / (1 + exp(-x))`, from the exponential of `-|x|` so its
    argument stays in the range the approximation covers.

    Below `-log(FLT_MAX)` it returns 0, the builtin's result once its
    `exp(-x)` overflows to infinity.
    """
    comptime overflow = _F32Vec(-88.72283905206835)
    var t = _exp(-abs(x))
    var r = rcp_approx_fp32(1 + t)
    return x.ge(0).select(r, x.lt(overflow).select(_F32Vec(0), t * r))


@always_inline
def _route_row[
    dtype: DType,
    scale_type: DType,
    //,
    E: Int,
    K: Int,
    scoring: StaticString,
    norm_weights: Bool,
](
    logits: ImmPointer[Float32, _],
    bias: ImmPointer[Float32, _],
    scores: MutPointer[Float32, _],
    scan: MutPointer[Float32, _],
    vals: MutPointer[Float32, _],
    idx: MutPointer[Int32, _],
    expert_scale: ImmPointer[Scalar[scale_type], _],
    routed_scaling_factor: Float32,
    indices_row: MutPointer[Int32, _],
    weights_row: MutPointer[Scalar[dtype], _],
):
    """Scores, selects and weighs one token's `E` f32 logits, and writes its
    `K` picks and weights.

    `scores` keeps the unbiased scores that the weights read, and `scan` the
    keys of the biased scores, which `_topk_row` overwrites as it takes each
    pick.
    """
    comptime zero = _F32Vec(0)

    comptime if scoring == "softmax":
        var acc = _F32Vec(min_or_neg_inf[DType.float32]())
        for off in range(0, E, _VF):
            var x = logits.unsafe_load[width=_VF](off)
            acc = max(acc, _is_dead(x).select(acc, x))
        var shift = reduce_max(acc)[0]
        # A row with no live logit scores 0 everywhere; a shift of 0 keeps
        # its `x - shift` from reading -inf - -inf.
        if shift == min_or_neg_inf[DType.float32]():
            shift = 0
        var total = zero
        for off in range(0, E, _VF):
            var x = logits.unsafe_load[width=_VF](off)
            var e = _is_dead(x).select(zero, _exp(x - shift))
            scores.unsafe_store[width=_VF](off, e)
            total += e
        var denom = reduce_add(total)[0]
        var inv = Float32(1) / denom if denom > 0 else Float32(0)
        for off in range(0, E, _VF):
            scores.unsafe_store[width=_VF](
                off, scores.unsafe_load[width=_VF](off) * inv
            )
    else:
        comptime assert scoring == "sigmoid", "scoring is softmax or sigmoid"
        for off in range(0, E, _VF):
            var x = logits.unsafe_load[width=_VF](off)
            scores.unsafe_store[width=_VF](
                off, _is_dead(x).select(zero, _sigmoid(x))
            )

    # The top-k ranks each biased score by a uint32 key with the same order,
    # because `_topk_row` marks a taken lane with its dtype's lowest value. As
    # f32 that is -inf, which a live -inf expert would tie; as uint32 it is 0,
    # below the key of -inf. `monotone_key` gives a NaN key 0 too, so a NaN
    # ranks as -inf first.
    var scan_keys = scan.unsafe_bitcast[UInt32]()
    comptime neg_inf = _F32Vec(min_or_neg_inf[DType.float32]())
    for off in range(0, E, _VF):
        var b = scores.unsafe_load[width=_VF](off) + bias.unsafe_load[
            width=_VF
        ](off)
        scan_keys.unsafe_store[width=_VF](
            off, monotone_key(_is_dead(b).select(neg_inf, b))
        )

    _topk_row[DType.uint32, _VF](
        scan_keys, vals.unsafe_bitcast[UInt32](), idx, E, K
    )

    var total: Float32 = 0
    comptime if norm_weights:
        for k in range(K):
            total += scores.unsafe_load(Int(idx.unsafe_load(k)))
    for k in range(K):
        var expert = Int(idx.unsafe_load(k))
        var weight = scores.unsafe_load(expert)
        comptime if norm_weights:
            weight = weight / total if total > 0 else Float32(0)
        weight *= (
            expert_scale.unsafe_load(expert).cast[DType.float32]()
            * routed_scaling_factor
        )
        indices_row.unsafe_store(k, Int32(expert))
        weights_row.unsafe_store(k, weight.cast[dtype]())


def topk_router_kernel[
    dtype: DType,
    bias_type: DType,
    scale_type: DType,
    //,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    scoring: StaticString,
    norm_weights: Bool,
    num_cores: Int,
](
    expert_indices: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    expert_weights: MutPointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    logits: ImmPointer[Scalar[dtype], ImmUnsafeUntrackedOrigin],
    expert_bias: ImmPointer[Scalar[bias_type], ImmUnsafeUntrackedOrigin],
    expert_scale: ImmPointer[Scalar[scale_type], ImmUnsafeUntrackedOrigin],
    routed_scaling_factor: Float32,
    num_tokens: Int,
):
    """Runs `moe.topk.router` on the device.

    Parameters:
        dtype: DType of the logits and the weights.
        bias_type: DType of the selection bias.
        scale_type: DType of the expert scale.
        n_routed_experts: The number of experts, `E`.
        n_experts_per_tok: The experts each token selects, `K`.
        scoring: `"softmax"` or `"sigmoid"`.
        norm_weights: Whether the `K` weights are divided by their sum.
        num_cores: The number of cores the tokens are split over.

    Args:
        expert_indices: The picks, `[num_tokens, K]`.
        expert_weights: The weights of the picks, `[num_tokens, K]`.
        logits: The router logits, `[num_tokens, E]`.
        expert_bias: The selection bias, `[E]`, added to the scores before
            the top-k but not to the weights.
        expert_scale: The per-expert scale of the weights, `[E]`.
        routed_scaling_factor: The scale of every weight.
        num_tokens: The number of tokens.
    """
    comptime E = n_routed_experts
    comptime K = n_experts_per_tok
    comptime assert dtype in (
        DType.float16,
        DType.float32,
    ), "moe.topk.router: float16 and float32 logits only"
    comptime assert bias_type in (
        DType.float16,
        DType.float32,
    ), "moe.topk.router: a float16 or float32 expert_bias only"
    comptime assert scale_type in (
        DType.float16,
        DType.float32,
    ), "moe.topk.router: a float16 or float32 expert_scale only"
    comptime assert (
        E % _VF == 0
    ), "moe.topk.router: the expert count must be a multiple of the f32 width"
    comptime assert K >= 1 and K <= E, "moe.topk.router: 1 <= K <= E"

    var thread_id = npu_thread_idx()
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    # The runtime clamps a launch to the device's cores, so the split takes
    # the live count; a split over `num_cores` alone would leave the rows of a
    # core that never ran unwritten.
    var effective_num_cores = min(num_cores, npu_num_cores())
    var rows_this_core, start_row = _core_row_range(
        npu_core_idx(), num_tokens, effective_num_cores
    )
    if rows_this_core <= thread_id:
        return

    var vtcm = VTCMAllocator()
    comptime row_bytes = align_up(E * 4, HVX_VECTOR_SIZE)
    var scratch = vtcm.alloc(_NUM_COMPUTE_THREADS * _ROW_REGIONS * row_bytes)
    var mine = scratch.unsafe_offset(thread_id * _ROW_REGIONS * row_bytes)
    var staged = mine.unsafe_bitcast[Scalar[dtype]]()
    var widened = mine.unsafe_offset(row_bytes).unsafe_bitcast[Float32]()
    var scores = mine.unsafe_offset(2 * row_bytes).unsafe_bitcast[Float32]()
    var scan = mine.unsafe_offset(3 * row_bytes).unsafe_bitcast[Float32]()
    var bias = mine.unsafe_offset(4 * row_bytes).unsafe_bitcast[Float32]()
    var vals = mine.unsafe_offset(5 * row_bytes).unsafe_bitcast[Float32]()
    var idx = mine.unsafe_offset(6 * row_bytes).unsafe_bitcast[Int32]()
    var row_f32 = staged.unsafe_bitcast[Float32]()
    comptime if dtype != DType.float32:
        row_f32 = widened

    # A narrower bias lands in `widened`, free until the first row, and is
    # widened into `bias`.
    var bias_staged = bias.unsafe_bitcast[Scalar[bias_type]]()
    comptime if bias_type != DType.float32:
        bias_staged = widened.unsafe_bitcast[Scalar[bias_type]]()
    var hb = DMAOps.submit_linear(
        UInt32(thread_id),
        expert_bias.unsafe_bitcast[UInt8](),
        UInt32(E * size_of[bias_type, target=default_qaic_accelerator()]()),
        bias_staged.unsafe_bitcast[UInt8](),
        True,
        0,
    )
    _ = DMAOps.wait(hb)
    comptime if bias_type != DType.float32:
        for off in range(0, E, _VF):
            bias.unsafe_store[width=_VF](
                off,
                _widen(bias_staged.unsafe_load[width=_VF](off)),
            )

    comptime staged_bytes = E * size_of[
        dtype, target=default_qaic_accelerator()
    ]()
    for local_row in range(thread_id, rows_this_core, _NUM_COMPUTE_THREADS):
        var row = start_row + local_row
        var hl = DMAOps.submit_linear(
            UInt32(thread_id),
            logits.unsafe_offset(row * E).unsafe_bitcast[UInt8](),
            UInt32(staged_bytes),
            staged.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        _ = DMAOps.wait(hl)
        comptime if dtype != DType.float32:
            for off in range(0, E, _VF):
                widened.unsafe_store[width=_VF](
                    off,
                    _widen(staged.unsafe_load[width=_VF](off)),
                )
        _route_row[E, K, scoring, norm_weights](
            row_f32,
            bias,
            scores,
            scan,
            vals,
            idx,
            expert_scale,
            routed_scaling_factor,
            expert_indices.unsafe_offset(row * K),
            expert_weights.unsafe_offset(row * K),
        )


def topk_router_check_shapes(
    *,
    n_routed_experts: Int,
    n_experts_per_tok: Int,
    num_tokens: Int,
    logits_experts: Int,
    bias_experts: Int,
    scale_experts: Int,
    indices_tokens: Int,
    indices_k: Int,
    weights_tokens: Int,
    weights_k: Int,
) raises:
    """Raises unless the operands have the shapes `moe.topk.router` takes.

    Raises:
        If `logits` isn't `[T, E]`, `expert_bias` or `expert_scale` isn't
        `[E]`, or `expert_indices` or `expert_weights` isn't `[T, K]`.
    """
    if (
        logits_experts != n_routed_experts
        or bias_experts != n_routed_experts
        or scale_experts != n_routed_experts
    ):
        raise Error(
            "moe.topk.router: logits must be [T, E], and expert_bias and"
            " expert_scale [E]"
        )
    if (
        indices_tokens != num_tokens
        or weights_tokens != num_tokens
        or indices_k != n_experts_per_tok
        or weights_k != n_experts_per_tok
    ):
        raise Error(
            "moe.topk.router: expert_indices and expert_weights must be [T, K]"
        )


def _check_dense(t: Some[TileTensorable], name: StaticString) raises:
    """Raises unless a 1D or 2D operand is dense: the kernel addresses row
    `r` of a 2D operand at `r * width`."""
    comptime rank = type_of(t).rank
    comptime assert rank == 1 or rank == 2, "moe.topk.router: 1D or 2D only"
    var view = t.to_tile_tensor()
    var dense = Int(view.dynamic_stride(rank - 1)) == 1
    comptime if rank == 2:
        dense = dense and Int(view.dynamic_stride(0)) == _dim[1](t)
    if not dense:
        raise Error("moe.topk.router: ", name, " must be dense, not a view")


@extensibility.register("moe.topk.router", DRAGONFLY)
struct MoeTopkRouterOp:
    """Selects each token's top-k experts and their weights in f32:
    `moe.topk.router`.

    Its registration is scoped to the Dragonfly device, so a router on another
    device in the same graph keeps the builtin.
    """

    @staticmethod
    def execute_configuration[
        n_routed_experts: Int,
        n_experts_per_tok: Int,
        scoring: StaticString,
        norm_weights: Bool,
    ](
        expert_indices: Some[TileTensorable],
        expert_weights: Some[TileTensorable],
        logits: Some[TileTensorable],
        expert_bias: Some[TileTensorable],
        expert_scale: Some[TileTensorable],
        routed_scaling_factor: Float32,
    ) raises -> LaunchConfig:
        """Returns a launch on one core per token, up to every core, with
        every thread of each core; the device body splits the tokens among
        them.

        Raises:
            If `topk_router_check_shapes` refuses the shapes, or an operand
            is a strided view.
        """
        _check_dense(expert_indices, "expert_indices")
        _check_dense(expert_weights, "expert_weights")
        _check_dense(logits, "logits")
        _check_dense(expert_bias, "expert_bias")
        _check_dense(expert_scale, "expert_scale")
        var num_tokens = _dim[0](logits)
        topk_router_check_shapes(
            n_routed_experts=n_routed_experts,
            n_experts_per_tok=n_experts_per_tok,
            num_tokens=num_tokens,
            logits_experts=_dim[1](logits),
            bias_experts=_dim[0](expert_bias),
            scale_experts=_dim[0](expert_scale),
            indices_tokens=_dim[0](expert_indices),
            indices_k=_dim[1](expert_indices),
            weights_tokens=_dim[0](expert_weights),
            weights_k=_dim[1](expert_weights),
        )
        return LaunchConfig(num_cores=_num_cores(num_tokens))

    @staticmethod
    def execute_device[
        n_routed_experts: Int,
        n_experts_per_tok: Int,
        scoring: StaticString,
        norm_weights: Bool,
    ](
        expert_indices: Some[Output & TileTensorable],
        expert_weights: Some[Output & TileTensorable],
        logits: Some[Input & TileTensorable],
        expert_bias: Some[Input & TileTensorable],
        expert_scale: Some[Input & TileTensorable],
        routed_scaling_factor: Float32,
    ):
        comptime dtype = type_of(logits).dtype
        comptime assert (
            type_of(expert_indices).rank == 2
            and type_of(expert_weights).rank == 2
            and type_of(logits).rank == 2
            and type_of(expert_bias).rank == 1
            and type_of(expert_scale).rank == 1
        ), (
            "moe.topk.router: expert_indices, expert_weights, logits,"
            " expert_bias and expert_scale are 2D, 2D, 2D, 1D, 1D"
        )
        comptime assert (
            type_of(expert_indices).dtype == DType.int32
        ), "moe.topk.router: expert_indices are int32"
        comptime assert (
            type_of(expert_weights).dtype == dtype
        ), "moe.topk.router: expert_weights take the logits dtype"
        # Splitting the tokens over every core leaves cores past the token
        # count idle, so the kernel runs only on the cores
        # `execute_configuration` asks for.
        topk_router_kernel[
            n_routed_experts=n_routed_experts,
            n_experts_per_tok=n_experts_per_tok,
            scoring=scoring,
            norm_weights=norm_weights,
            num_cores=DRAGONFLY_NUM_CORES,
        ](
            expert_indices.to_tile_tensor[DType.int32]().unsafe_ptr(),
            expert_weights.to_tile_tensor[dtype]().unsafe_ptr(),
            logits.to_tile_tensor().as_imm().unsafe_ptr(),
            expert_bias.to_tile_tensor().as_imm().unsafe_ptr(),
            expert_scale.to_tile_tensor().as_imm().unsafe_ptr(),
            routed_scaling_factor,
            _dim[0](logits),
        )
