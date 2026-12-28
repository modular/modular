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

"""Controlled per-channel probe: Q=1,K=1,V[j][d]=d. Softmax uniform (K flat) =>
O[i][d] = mean_j V[j][d] = d, for every row/head. Any channel d where O[d]!=d is
corrupted -> exposes channel-coverage (D-scaling) bug. Single core, 1 seq, 1 tile."""
from max.gpu.host import DeviceContext
from std.math import sqrt as std_sqrt

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.attention.mha_ragged_paged import (
    flash_attention_ragged_paged,
)
from builtin_kernels.qaic.attention._mha_per_tile import FA_THREAD_MASK
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime H = 1
comptime Hkv = 1
comptime D = 64
comptime PS = 128
comptime NL = 1
comptime KV = 32


def probe(
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv: Pointer[Float16, MutUnsafeAnyOrigin],
    o: Pointer[Float16, MutUnsafeAnyOrigin],
    qo: Pointer[UInt32, MutUnsafeAnyOrigin],
    cl: Pointer[UInt32, MutUnsafeAnyOrigin],
    lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    mpps: Int,
    nl: Int,
    li: UInt32,
    bs: Int,
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(D)))
    flash_attention_ragged_paged[
        num_cores=1, n_heads=H, head_dim=D, n_kv_heads=Hkv, page_size=PS
    ](q, kv, o, qo, cl, lut, mpps, nl, li, bs, scale)


def main() raises:
    print("== per-channel probe: O[d] must == d ==")
    var qlen = KV
    var row_stride = Hkv * D
    var layer_stride = PS * row_stride
    var dim1 = NL * layer_stride
    var blk = 2 * dim1
    var qe = qlen * H * D
    var kve = 1 * blk
    var q_h = List(length=qe, fill=Float16(0.0))
    var kv_h = List(length=kve, fill=Float16(0.0))
    var o_h = List(length=qe, fill=Float16(0.0))
    for r in range(qlen):
        for d in range(D):
            q_h[r * H * D + d] = Float16(d)  # Q[r][d]=d, same across rows
    for t in range(KV):
        for d in range(D):
            var ko = 0 * blk + t * row_stride + d
            kv_h[ko] = Float16(1.0)  # K=1
            kv_h[ko + dim1] = Float16(d)  # V[t][d] = d
    var qo: List[UInt32] = [0, UInt32(qlen)]
    var cl: List[UInt32] = [0]
    var lut: List[UInt32] = [0]
    with DeviceContext.qaic() as ctx:
        var qd = ctx.enqueue_create_buffer[.float16](qe)
        var kvd = ctx.enqueue_create_buffer[.float16](kve)
        var od = ctx.enqueue_create_buffer[.float16](qe)
        var qod = ctx.enqueue_create_buffer[.uint32](2)
        var cld = ctx.enqueue_create_buffer[.uint32](1)
        var lutd = ctx.enqueue_create_buffer[.uint32](1)
        ctx.enqueue_copy(qd, q_h)
        ctx.enqueue_copy(kvd, kv_h)
        ctx.enqueue_copy(od, o_h)
        ctx.enqueue_copy(qod, qo)
        ctx.enqueue_copy(cld, cl)
        ctx.enqueue_copy(lutd, lut)
        ctx.synchronize()
        # These lists' last use is an async copy; keep them alive past the sync.
        _ = q_h^
        _ = kv_h^
        _ = qo^
        _ = cl^
        _ = lut^
        var c = ctx.compile_function[probe]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=DRAGONFLY_NUM_CORES,
                core_thread_mask=UInt32(FA_THREAD_MASK),
            ),
            c,
            qd,
            kvd,
            od,
            qod,
            cld,
            lutd,
            1,
            NL,
            UInt32(0),
            1,
        )
        ctx.synchronize()
        ctx.enqueue_copy(o_h, od)
        ctx.synchronize()
    print("  numerator per row at d=1 (expect 32*1=32 for all rows):")
    for r in range(KV):
        print(
            "    row=",
            r,
            " num[d1]=",
            Float32(o_h[r * H * D + 1]),
        )
    print("  row0 numerator[d] (expect 32*d):")
    for d in range(D):
        if d < 6 or d == 31 or d == 32 or d == 63:
            print(
                "    d=",
                d,
                " got=",
                Float32(o_h[d]),
                " exp=",
                32 * d,
            )
