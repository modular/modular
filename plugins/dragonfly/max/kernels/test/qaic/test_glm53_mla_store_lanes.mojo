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
# The GLM-5.3 prefill latent store's vector row helper,
# `mla._normalize_latent_rows`, against the scalar one the decode store uses,
# `mla._normalize_rows`, on the same rows in one launch: the two must agree
# bit for bit. Inputs: every finite fp16 value as `x`, every finite fp16
# value as `gamma`, rows scaled from fp16 subnormals to the top of the
# range, tiny rows with one large value (fp16 subnormal normalized values),
# and signed zeros.
#
# Dragonfly 200 only: there the vector form goes through the IEEE vector
# intrinsics. On Dragonfly 100 it is the plain cast form, whose vector converts
# round to nearest even where the scalar soft-float narrowing can round
# down, so the two can differ by an ulp and the test only prints a note.
#
# Run:
#   ./bazelw test --config=local-ai200 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_mla_store_lanes.mojo.test

from std.sys import exit

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.sync import sync_threads
from qaic_std.target import (
    is_aic200,
    npu_thread_idx,
)
from qaic_std.vtcm import VTCMAllocator

from builtin_kernels.qaic.glm53.common import (
    DMA_THREAD,
    NUM_COMPUTE_THREADS,
    split_range,
)
from builtin_kernels.qaic.glm53.mla import (
    _normalize_latent_rows,
    _normalize_rows,
)
from builtin_kernels.qaic.utils import DMAOps

comptime _DIM = 512
comptime _ROWS = 128
comptime _N = _ROWS * _DIM
comptime _EPS: Float32 = 1e-6


def _dma(
    tid: UInt32,
    src: Pointer[Float16, MutUnsafeAnyOrigin],
    dst: Pointer[Float16, MutUnsafeAnyOrigin],
    count: Int,
):
    _ = DMAOps.wait(
        DMAOps.submit_linear_copy(
            tid,
            src.unsafe_bitcast[UInt8](),
            count * 2,
            dst.unsafe_bitcast[UInt8](),
            0,
        )
    )


def store_lanes_kernel(
    x: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    out_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    out_vector: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """Both row helpers over the same VTCM rows."""
    var tid = UInt32(npu_thread_idx())
    var vtcm = VTCMAllocator()
    var gamma_v = vtcm.alloc[Float16](_DIM)
    var in_v = vtcm.alloc[Float16](_N)
    var scalar_v = vtcm.alloc[Float16](_N)
    var vector_v = vtcm.alloc[Float16](_N)
    if tid == DMA_THREAD:
        _dma(tid, gamma, gamma_v, _DIM)
        _dma(tid, x, in_v, _N)
    sync_threads(tid)
    if Int(tid) < NUM_COMPUTE_THREADS:
        var mine = split_range(Int(tid), _ROWS, NUM_COMPUTE_THREADS)
        _normalize_rows(in_v, scalar_v, gamma_v, mine[0], mine[1], _DIM, _EPS)
        _normalize_latent_rows(
            in_v, gamma_v, vector_v, mine[0], mine[1], _DIM, _EPS
        )
    sync_threads(tid)
    if tid == DMA_THREAD:
        _dma(tid, scalar_v, out_scalar, _N)
        _dma(tid, vector_v, out_vector, _N)


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def half(mut self, emin: Int, emax: Int) -> UInt16:
        """A random-sign fp16 pattern with its exponent field in
        `emin..emax` (0 is the subnormals)."""
        var r = self.next_u32()
        var e = UInt32(emin) + (r >> 16) % UInt32(emax - emin + 1)
        return UInt16(((r & 1) << 15) | (e << 10) | ((r >> 1) & 0x3FF))


def _finite(p: Int) -> UInt16:
    """`p` as an fp16 pattern, an infinity or NaN moved to the subnormal with
    its sign and mantissa."""
    var h = UInt16(p & 0xFFFF)
    return h & 0x83FF if h & 0x7C00 == 0x7C00 else h


def _scaled_rows(x: Pointer[UInt16, MutUnsafeAnyOrigin], mut rng: Rng):
    """Row `r` holds values up to exponent field `1 + r % 30`, eight
    binades deep: rows of fp16 subnormals up to rows near 65504."""
    for r in range(_ROWS):
        var emax = 1 + r % 30
        for d in range(_DIM):
            x.unsafe_offset(r * _DIM + d)[] = rng.half(max(0, emax - 8), emax)


@fieldwise_init
struct Tally(Copyable, Movable):
    var bad: Int
    var subnormal: Int
    var neg_zero: Int
    var inf: Int


comptime _GAMMA_CASES = 65536 // _DIM
comptime _CASES = _GAMMA_CASES + 4


def _fill(
    idx: Int,
    x: Pointer[UInt16, MutUnsafeAnyOrigin],
    gamma: Pointer[UInt16, MutUnsafeAnyOrigin],
    mut rng: Rng,
) -> String:
    """Fills `x` and `gamma` for one launch and returns its name."""
    if idx < _GAMMA_CASES:
        # Every finite fp16 value as gamma, 512 a launch, over scaled rows:
        # subnormal, zero and overflowing products.
        _scaled_rows(x, rng)
        for d in range(_DIM):
            gamma.unsafe_offset(d)[] = _finite(idx * _DIM + d)
        return String("every_gamma_", idx)
    if idx == _GAMMA_CASES:
        # Every finite fp16 value as x, 512 a row.
        for i in range(_N):
            x.unsafe_offset(i)[] = _finite(i)
        for d in range(_DIM):
            gamma.unsafe_offset(d)[] = rng.half(10, 15)
        return "every_x"
    if idx == _GAMMA_CASES + 1:
        _scaled_rows(x, rng)
        for d in range(_DIM):
            gamma.unsafe_offset(d)[] = rng.half(12, 17)
        return "scaled_rows"
    if idx == _GAMMA_CASES + 2:
        # Tiny rows with one large value: the normalized tiny values are fp16
        # subnormals; small gammas push the products further down.
        for r in range(_ROWS):
            for d in range(_DIM):
                x.unsafe_offset(r * _DIM + d)[] = rng.half(0, 2)
            var big = Int(rng.next_u32() % UInt32(_DIM))
            x.unsafe_offset(r * _DIM + big)[] = rng.half(24, 30)
        for d in range(_DIM):
            gamma.unsafe_offset(d)[] = rng.half(0, 15)
        return "outliers"
    # Signed zeros: rows of +0, of -0, of both, and of both with a few
    # subnormals; gammas of both signs, zeros among them.
    for r in range(_ROWS):
        for d in range(_DIM):
            var neg = r % 4 == 1 or (r % 4 >= 2 and d % 3 == 0)
            var z = UInt16(0x8000) if neg else UInt16(0)
            if r % 4 == 3 and d % 37 == 0:
                z = rng.half(0, 0)
            x.unsafe_offset(r * _DIM + d)[] = z
    for d in range(_DIM):
        gamma.unsafe_offset(d)[] = UInt16(
            0x8000 * (d % 2)
        ) if d % 16 == 0 else rng.half(0, 16)
    return "zeros"


def _compare(
    name: String,
    x: Pointer[UInt16, MutUnsafeAnyOrigin],
    gamma: Pointer[UInt16, MutUnsafeAnyOrigin],
    out_s: Pointer[UInt16, MutUnsafeAnyOrigin],
    out_v: Pointer[UInt16, MutUnsafeAnyOrigin],
    mut total: Tally,
):
    var run = Tally(0, 0, 0, 0)
    for i in range(_N):
        var s = out_s.unsafe_offset(i)[]
        var v = out_v.unsafe_offset(i)[]
        if s & 0x7C00 == 0 and s & 0x3FF != 0:
            run.subnormal += 1
        if s == 0x8000:
            run.neg_zero += 1
        if s & 0x7FFF == 0x7C00:
            run.inf += 1
        if s != v:
            if run.bad < 8:
                print(
                    "  mismatch",
                    name,
                    "row",
                    i // _DIM,
                    "col",
                    i % _DIM,
                    "x",
                    hex(x.unsafe_offset(i)[]),
                    "gamma",
                    hex(gamma.unsafe_offset(i % _DIM)[]),
                    "scalar",
                    hex(s),
                    "vector",
                    hex(v),
                )
            run.bad += 1
    total.bad += run.bad
    total.subnormal += run.subnormal
    total.neg_zero += run.neg_zero
    total.inf += run.inf
    if run.bad != 0 or not name.startswith("every_gamma"):
        print(
            " ",
            name,
            "mismatches",
            run.bad,
            "subnormal",
            run.subnormal,
            "neg_zero",
            run.neg_zero,
            "inf",
            run.inf,
        )


def main() raises:
    comptime if not is_aic200():
        print(
            "glm53 mla store lanes: bit-exact check is Dragonfly 200 only,"
            " skipped"
        )
        return
    var x = List(length=_N, fill=UInt16(0))
    var gamma = List(length=_DIM, fill=UInt16(0))
    var out_s = List(length=_N, fill=UInt16(0))
    var out_v = List(length=_N, fill=UInt16(0))
    var rng = Rng(s=0x2545F491)
    var total = Tally(0, 0, 0, 0)
    with DeviceContext.qaic() as ctx:
        var x_d = ctx.enqueue_create_buffer[DType.float16](_N)
        var gamma_d = ctx.enqueue_create_buffer[DType.float16](_DIM)
        var out_s_d = ctx.enqueue_create_buffer[DType.float16](_N)
        var out_v_d = ctx.enqueue_create_buffer[DType.float16](_N)
        var compiled = ctx.compile_function[store_lanes_kernel]()
        for idx in range(_CASES):
            var name = _fill(idx, x.unsafe_ptr(), gamma.unsafe_ptr(), rng)
            ctx.enqueue_copy(x_d, x.unsafe_ptr().unsafe_bitcast[Float16]())
            ctx.enqueue_copy(
                gamma_d, gamma.unsafe_ptr().unsafe_bitcast[Float16]()
            )
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=1),
                compiled,
                x_d.unsafe_ptr().as_unsafe_any_origin(),
                gamma_d.unsafe_ptr().as_unsafe_any_origin(),
                out_s_d.unsafe_ptr().as_unsafe_any_origin(),
                out_v_d.unsafe_ptr().as_unsafe_any_origin(),
            )
            ctx.enqueue_copy(
                out_s.unsafe_ptr().unsafe_bitcast[Float16](), out_s_d
            )
            ctx.enqueue_copy(
                out_v.unsafe_ptr().unsafe_bitcast[Float16](), out_v_d
            )
            ctx.synchronize()
            _compare(
                name,
                x.unsafe_ptr(),
                gamma.unsafe_ptr(),
                out_s.unsafe_ptr(),
                out_v.unsafe_ptr(),
                total,
            )

    print(
        "glm53 mla store lanes: mismatches",
        total.bad,
        "subnormal",
        total.subnormal,
        "neg_zero",
        total.neg_zero,
        "inf",
        total.inf,
    )
    # Each class has to be reached for the check to mean anything.
    var ok = (
        total.bad == 0
        and total.subnormal > 0
        and total.neg_zero > 0
        and total.inf > 0
    )
    print("glm53 mla store lanes:", "PASS" if ok else "FAIL")
    if not ok:
        exit(1)
