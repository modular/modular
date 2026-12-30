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
"""Fused gated group-RMSNorm for the Dragonfly NPU backend.

NPU implementation of the `gated_group_rmsnorm` custom op used by the DeltaNet
output path. The GPU reference lives at
`max/kernels/src/state_space/gated_group_rmsnorm.mojo`; the math is reproduced
element for element.

For row `n` and group `g` over contiguous `group_size`-wide slices of the
intermediate axis, with `col = g * group_size + j`:

    gated = f32(y[n, col]) * silu(f32(gate[n, col]))
    m2    = sum_j gated^2
    nf    = rsqrt(m2 / group_size + eps)
    out[n, col] = cast(f32(weight[col]) * f32(cast(gated * nf, y.dtype)))

The intermediate `cast(gated * nf, y.dtype)` before the fp32 `weight` multiply
is load bearing — it is what makes this op bit-comparable with the unfused
reference chain, which casts to the model dtype between the normalisation and
the weight scale.

Relative to the plain `mo.reduce.rms_norm` in `rms_norm.mojo`, this is a
re-tiling exercise plus a gate: the reduction structure is identical, but the
row is split into `intermediate // group_size` independently normalised groups
and the values being reduced are silu-gated first.

Work decomposition
------------------
One `elementwise[simd_width=1]` launch over
`(n_rows, num_groups)`: one work-item per `(row, group)` reduction, so no
cross-work-item collective or barrier is needed (unlike the GPU version, which
reduces across a warp). Each work-item makes two HVX-vectorized passes over its
own `group_size` slice — pass 1 accumulates the sum of squares in fp32, pass 2
normalises and scales. `group_size` need not be a multiple of the vector width;
the scalar tail is handled explicitly.

`gated_group_rmsnorm_sigmoid_gate_npu` is not this function with a different
activation. The Qwen Gated DeltaNet output normalises each head of `y` and
applies the weight first, then multiplies by sigmoid(gate). Gating before the
reduction, which is what this op does, is a different result.
"""

from max.algorithm import elementwise
from max.gpu.host import DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator
from layout import Coord, coord_to_index_list
from std.math import rsqrt
from std.sys import simd_width_of
from std.utils.index import IndexList

from ..softmax.exp import exp_approx_fp32
from ..softmax.reduce import reduce_add
from .hvx import from_f32, to_f32


# ===-----------------------------------------------------------------------===#
# Activation.
# ===-----------------------------------------------------------------------===#


@always_inline
def _silu_f32[W: SIMDLength](x: SIMD[.float32, W]) -> type_of(x):
    """`x * sigmoid(x)` on fp32 HVX vectors.

    Built on `exp_approx_fp32` rather than `std.math.exp` so the whole thing
    stays in HVX vector registers; there is no fp32 sigmoid lowering on this
    target.
    """
    return x / (SIMD[.float32, W](1) + exp_approx_fp32(-x))


@always_inline
def _sigmoid_f32[W: SIMDLength](x: SIMD[.float32, W]) -> type_of(x):
    """`1 / (1 + exp(-x))` on fp32 HVX vectors, on `exp_approx_fp32`."""
    return SIMD[.float32, W](1) / (SIMD[.float32, W](1) + exp_approx_fp32(-x))


# ===-----------------------------------------------------------------------===#
# Flat-pointer NPU kernel.
# ===-----------------------------------------------------------------------===#


def gated_group_rmsnorm_npu[
    dtype: DType,
    gate_dtype: DType,
    //,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    y: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gate: Pointer[Scalar[gate_dtype], MutUnsafeAnyOrigin],
    weight: Pointer[Float32, MutUnsafeAnyOrigin],
    n_rows: Int,
    num_groups: Int,
    group_size: Int,
    eps: Float32,
    ctx: DeviceContext,
) raises:
    """One work-item per `(row, group)`; two HVX passes over each group slice.
    """
    comptime W = simd_width_of[
        DType.float32, target=default_qaic_accelerator()
    ]()

    var p_out = output
    var p_y = y
    var p_gate = gate
    var p_w = weight
    var v_intermediate = num_groups * group_size
    var v_group_size = group_size
    var v_eps = eps

    @__allow_legacy_any_origin_fields
    def norm_body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {
        var p_out,
        var p_y,
        var p_gate,
        var p_w,
        var v_intermediate,
        var v_group_size,
        var v_eps,
    }:
        var idx = rebind[IndexList[2]](coord_to_index_list(coord))
        var row = idx[0]
        var group = idx[1]

        var gs = v_group_size
        var base = row * v_intermediate + group * gs

        # ── Pass 1: fp32 sum of squares of the silu-gated value ──────────────
        var acc = SIMD[.float32, W](0)
        var i = 0
        while i + W <= gs:
            var yv = p_y.unsafe_load[width=W](base + i).cast[.float32]()
            var gv = p_gate.unsafe_load[width=W](base + i).cast[.float32]()
            var gated = yv * _silu_f32(gv)
            acc += gated * gated
            i += W
        var m2 = reduce_add(acc)[0]
        while i < gs:
            var gated = (
                Float32(p_y.unsafe_offset(base + i)[])
                * _silu_f32(
                    SIMD[.float32, 1](Float32(p_gate.unsafe_offset(base + i)[]))
                )[0]
            )
            m2 += gated * gated
            i += 1

        var nf = rsqrt(m2 / Float32(gs) + v_eps)

        # ── Pass 2: normalise, round-trip through `dtype`, scale by weight ───
        # The `cast[dtype]` before the fp32 weight multiply reproduces the
        # reference chain exactly; dropping it changes the low bits.
        var nf_v = SIMD[.float32, W](nf)
        var j = 0
        var wbase = group * gs
        while j + W <= gs:
            var yv = p_y.unsafe_load[width=W](base + j).cast[.float32]()
            var gv = p_gate.unsafe_load[width=W](base + j).cast[.float32]()
            var gated = yv * _silu_f32(gv)
            var t_in = (gated * nf_v).cast[dtype]().cast[.float32]()
            var wv = p_w.unsafe_load[width=W](wbase + j)
            p_out.unsafe_store[width=W](base + j, (wv * t_in).cast[dtype]())
            j += W
        while j < gs:
            var gated = (
                Float32(p_y.unsafe_offset(base + j)[])
                * _silu_f32(
                    SIMD[.float32, 1](Float32(p_gate.unsafe_offset(base + j)[]))
                )[0]
            )
            var t_in = Float32(Scalar[dtype](gated * nf))
            p_out.unsafe_offset(base + j)[] = Scalar[dtype](
                Float32(p_w.unsafe_offset(wbase + j)[]) * t_in
            )
            j += 1

    elementwise[simd_width=1](
        norm_body,
        Coord(IndexList[2](n_rows, num_groups)),
        ctx,
    )


def gated_group_rmsnorm_sigmoid_gate_npu[
    dtype: DType,
    gate_dtype: DType,
    //,
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    y: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gate: Pointer[Scalar[gate_dtype], MutUnsafeAnyOrigin],
    weight: Pointer[Float32, MutUnsafeAnyOrigin],
    n_rows: Int,
    num_groups: Int,
    group_size: Int,
    eps: Float32,
    ctx: DeviceContext,
) raises:
    """Normalises each head of `y`, scales it, then multiplies sigmoid(gate).

    One work-item per `(row, group)`. `weight` has length `group_size` and is
    the same for every group: a Qwen value head broadcasts one head-dim
    weight, rather than the per-channel weight of `gated_group_rmsnorm_npu`.

    For `col = group * group_size + j`:

        nf   = rsqrt(sum_j f32(y)^2 / group_size + eps)
        norm = cast(f32(y) * nf, dtype) * cast(weight[j], dtype)
        out  = cast(f32(norm) * sigmoid(f32(gate)), dtype)
    """
    comptime W = simd_width_of[
        DType.float32, target=default_qaic_accelerator()
    ]()

    # Llama RMSNorm (`multiply_before_cast=False`, `weight_offset=0`) rounds
    # to `dtype` before the weight multiply. The layer then multiplies by
    # sigmoid(gate) in fp32 and rounds again. One cast across both would not
    # match that chain. `W` stays a concrete width: `to_f32` cannot infer its
    # width from a still-open parameter.
    @always_inline
    def _apply(
        yv: SIMD[dtype, W],
        gv: SIMD[gate_dtype, W],
        wv: SIMD[DType.float32, W],
        nf: SIMD[DType.float32, W],
    ) -> SIMD[dtype, W]:
        var normed = from_f32[dtype](to_f32(yv) * nf)
        var scaled = normed * from_f32[dtype](wv)
        return from_f32[dtype](to_f32(scaled) * _sigmoid_f32(to_f32(gv)))

    var p_out = output
    var p_y = y
    var p_gate = gate
    var p_w = weight
    var v_intermediate = num_groups * group_size
    var v_group_size = group_size
    var v_eps = eps

    @__allow_legacy_any_origin_fields
    def norm_body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {
        var p_out,
        var p_y,
        var p_gate,
        var p_w,
        var v_intermediate,
        var v_group_size,
        var v_eps,
    }:
        var idx = rebind[IndexList[2]](coord_to_index_list(coord))
        var row = idx[0]
        var group = idx[1]
        var gs = v_group_size
        var base = row * v_intermediate + group * gs

        var acc = SIMD[.float32, W](0)
        var i = 0
        while i + W <= gs:
            var yv = to_f32(p_y.unsafe_load[width=W](base + i))
            acc += yv * yv
            i += W
        var m2 = reduce_add(acc)[0]
        while i < gs:
            var yv = Float32(p_y.unsafe_load[width=1](base + i))
            m2 += yv * yv
            i += 1

        var nf = rsqrt(m2 / Float32(gs) + v_eps)
        var nf_v = SIMD[.float32, W](nf)
        var j = 0
        while j + W <= gs:
            p_out.unsafe_store[width=W](
                base + j,
                _apply(
                    p_y.unsafe_load[width=W](base + j),
                    p_gate.unsafe_load[width=W](base + j),
                    p_w.unsafe_load[width=W](j),
                    nf_v,
                ),
            )
            j += W
        while j < gs:
            # A one-lane vector decays to a scalar, which `to_f32` will not
            # infer a width for. Qwen's head dim is a whole number of vectors,
            # so this tail is only the leftover columns of a short group.
            var yv = Float32(p_y.unsafe_load[width=1](base + j))
            var normed = Scalar[dtype](yv * nf)
            var wv = Scalar[dtype](Float32(p_w.unsafe_load[width=1](j)))
            var scaled = normed * wv
            var gv = Float32(p_gate.unsafe_load[width=1](base + j))
            var sig = _sigmoid_f32(SIMD[.float32, 1](gv))[0]
            p_out.unsafe_offset(base + j)[] = Scalar[dtype](
                Float32(scaled) * sig
            )
            j += 1

    elementwise[simd_width=1](
        norm_body,
        Coord(IndexList[2](n_rows, num_groups)),
        ctx,
    )
