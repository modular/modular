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
"""Checks that `matmul_hmx_geometry` run on the device gives the tile geometry
the host launcher computes.

`adapter.matmul` derives the padded shape, `(MC, KC, NC)` and the prepack
decision on the host and hands them to `matmul_hmx_body`; a layer kernel that
calls the body has no host, so it calls `matmul_hmx_geometry` instead. The
launcher's own arithmetic is re-derived here the way the launcher writes it and
compared with the helper run on the host and on the device at the 22 GLM-5.3
prefill projection shapes (TP8: KDA, DSA, dense MLP and shared expert, at 128
and 1024 tokens), plus shapes that prepack B and a ragged token count.

Run with:
  ./bazelw test --config=local-ai100 \\
    //plugins/dragonfly/max/kernels/test/qaic:test_matmul_hmx_geometry.mojo.test
"""

from std.math import ceildiv
from std.testing import assert_equal

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.target import npu_core_idx, npu_thread_idx

from builtin_kernels.qaic.matmul.device_adapter import matmul_hmx_geometry
from builtin_kernels.qaic.matmul.matmul_hmx import get_matmul_params_generic
from builtin_kernels.qaic.matmul.matmul_smem_alloc import generic_use_prepack

comptime Words = Pointer[UInt32, MutUnsafeUntrackedOrigin]
comptime FIELDS = 7


@fieldwise_init
struct _Shape(Copyable):
    var m: Int
    var k: Int
    var n: Int
    var mxfp8: Bool


def _shapes() -> List[_Shape]:
    var shapes = List[_Shape]()
    for tokens in [128, 1024]:
        shapes.append(_Shape(tokens, 4096, 1024, False))  # kda_qkv
        shapes.append(_Shape(tokens, 1024, 4096, False))  # kda_o
        shapes.append(_Shape(tokens, 128, 1024, False))  # kda_fb
        shapes.append(_Shape(tokens, 4096, 8, False))  # kda_b
        shapes.append(_Shape(tokens, 1536, 4096, False))  # dsa_idx_wqb
        shapes.append(_Shape(tokens, 4096, 1536, True))  # dense_gate_up
        shapes.append(_Shape(tokens, 1536, 4096, True))  # dense_down
        shapes.append(_Shape(tokens, 1536, 2048, True))  # dsa_q_b
        shapes.append(_Shape(tokens, 2048, 4096, True))  # dsa_o
        shapes.append(_Shape(tokens, 4096, 512, True))  # dsa_kv_a
        shapes.append(_Shape(tokens, 4096, 256, True))  # shared_gate_up
    # Prepacks B (16 m-tiles at the fp16 tile height), and a ragged M.
    shapes.append(_Shape(8192, 256, 512, False))
    shapes.append(_Shape(8192, 512, 256, False))
    shapes.append(_Shape(100, 512, 150, False))
    shapes.append(_Shape(100, 512, 150, True))
    return shapes^


def _geometry_kernel[b_mxfp8: Bool](shapes: Words, dst: Words, count: Int32):
    if npu_core_idx() == 0 and npu_thread_idx() == 0:
        for i in range(Int(count)):
            var g = matmul_hmx_geometry[.float16, b_mxfp8](
                Int(shapes.unsafe_offset(3 * i)[]),
                Int(shapes.unsafe_offset(3 * i + 1)[]),
                Int(shapes.unsafe_offset(3 * i + 2)[]),
            )
            var o = FIELDS * i
            dst.unsafe_offset(o)[] = UInt32(g.M_pad)
            dst.unsafe_offset(o + 1)[] = UInt32(g.K_pad)
            dst.unsafe_offset(o + 2)[] = UInt32(g.N_pad)
            dst.unsafe_offset(o + 3)[] = UInt32(g.MC)
            dst.unsafe_offset(o + 4)[] = UInt32(g.KC)
            dst.unsafe_offset(o + 5)[] = UInt32(g.NC)
            dst.unsafe_offset(o + 6)[] = UInt32(1) if g.prepack else UInt32(0)


def _launcher_geometry(shape: _Shape) -> List[UInt32]:
    """The host launcher's arithmetic, as `adapter._matmul_impl_inner` has it.
    """
    comptime HMX_M = 32
    var M_pad = ceildiv(shape.m, HMX_M) * HMX_M
    var N_pad = ceildiv(shape.n, HMX_M) * HMX_M
    var K_pad = ceildiv(shape.k, HMX_M) * HMX_M
    var p = get_matmul_params_generic[.float16, mxfp6_fixed_grid=False](
        M_pad, N_pad, K_pad
    )
    if shape.mxfp8:
        p = get_matmul_params_generic[.float16, mxfp6_fixed_grid=True](
            M_pad, N_pad, K_pad
        )
    var prepack = generic_use_prepack(
        ceildiv(M_pad, p.MC), ceildiv(N_pad, p.NC)
    )
    var out = List[UInt32]()
    out.append(UInt32(M_pad))
    out.append(UInt32(K_pad))
    out.append(UInt32(N_pad))
    out.append(UInt32(p.MC))
    out.append(UInt32(p.KC))
    out.append(UInt32(p.NC))
    out.append(UInt32(1) if prepack else UInt32(0))
    return out^


def _helper_geometry(shape: _Shape) -> List[UInt32]:
    var g = matmul_hmx_geometry[.float16](shape.m, shape.k, shape.n)
    if shape.mxfp8:
        g = matmul_hmx_geometry[.float16, True](shape.m, shape.k, shape.n)
    var out = List[UInt32]()
    out.append(UInt32(g.M_pad))
    out.append(UInt32(g.K_pad))
    out.append(UInt32(g.N_pad))
    out.append(UInt32(g.MC))
    out.append(UInt32(g.KC))
    out.append(UInt32(g.NC))
    out.append(UInt32(1) if g.prepack else UInt32(0))
    return out^


def _run_device[
    b_mxfp8: Bool
](ctx: DeviceContext, shapes: List[_Shape]) raises -> List[List[UInt32]]:
    """Device geometry for the shapes whose `mxfp8` flag equals `b_mxfp8`."""
    var picked = List[_Shape]()
    for s in shapes:
        if s.mxfp8 == b_mxfp8:
            picked.append(s.copy())
    var count = len(picked)
    var h_shapes = ctx.enqueue_create_host_buffer[DType.uint32](3 * count)
    ctx.synchronize()
    for i in range(count):
        h_shapes[3 * i] = UInt32(picked[i].m)
        h_shapes[3 * i + 1] = UInt32(picked[i].k)
        h_shapes[3 * i + 2] = UInt32(picked[i].n)
    var d_shapes = ctx.enqueue_create_buffer[DType.uint32](3 * count)
    var d_out = ctx.enqueue_create_buffer[DType.uint32](FIELDS * count)
    d_out.enqueue_fill(0)
    ctx.enqueue_copy(d_shapes, h_shapes)
    var s_ptr: Words = d_shapes.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var o_ptr: Words = d_out.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var f = ctx.compile_function[_geometry_kernel[b_mxfp8]]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=1),
        f,
        s_ptr,
        o_ptr,
        Int32(count),
    )
    var h_out = ctx.enqueue_create_host_buffer[DType.uint32](FIELDS * count)
    ctx.enqueue_copy(h_out, d_out)
    ctx.synchronize()
    _ = d_shapes^
    _ = d_out^
    var result = List[List[UInt32]]()
    for i in range(count):
        var row = List[UInt32]()
        for j in range(FIELDS):
            row.append(h_out[FIELDS * i + j])
        result.append(row^)
    return result^


def main() raises:
    var shapes = _shapes()
    var prepacks = 0
    with DeviceContext.qaic() as ctx:
        var fp16_dev = _run_device[False](ctx, shapes)
        var mx8_dev = _run_device[True](ctx, shapes)
        var next_fp16 = 0
        var next_mx8 = 0
        for s in shapes:
            var dev: List[UInt32]
            if s.mxfp8:
                dev = mx8_dev[next_mx8].copy()
                next_mx8 += 1
            else:
                dev = fp16_dev[next_fp16].copy()
                next_fp16 += 1
            var launcher = _launcher_geometry(s)
            var helper = _helper_geometry(s)
            for j in range(FIELDS):
                assert_equal(helper[j], launcher[j])
                assert_equal(dev[j], launcher[j])
            prepacks += Int(launcher[FIELDS - 1])
            print(
                "PASS:",
                "mxfp8" if s.mxfp8 else "fp16",
                s.m,
                s.k,
                s.n,
                "MC/KC/NC",
                launcher[3],
                launcher[4],
                launcher[5],
                "prepack",
                launcher[6],
            )
    print(len(shapes), "shapes agree;", prepacks, "prepack")
    print("All matmul_hmx_geometry tests passed.")
