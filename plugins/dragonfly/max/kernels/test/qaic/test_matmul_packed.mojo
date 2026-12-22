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
# `matmul[b_packed=True]` with B packed on the host into `matmul.packed`'s
# tile grid. Each case checks a sample of C against the host and that nothing
# is written past C. Where the unpacked matmul runs the generic kernel with
# the packed grid's tile size, the result must also have the same bits as it,
# because both read the same tiles in the same order.
# The matmul must also raise for a tile size it can't read.

from qaic_max import DeviceContext  # extend DeviceContext
from std.math import ceildiv, sqrt
from std.sys import exit

from builtin_kernels.qaic.matmul.adapter import _GEMV_BATCH_M_MAX, matmul
from builtin_kernels.qaic.matmul.matmul_hmx import get_matmul_params_generic
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


comptime DTYPE = DType.float16
# Elements past the output that must stay unwritten: one HVX vector.
comptime GUARD = 64
# Outputs sampled for the host check.
comptime HOST_SAMPLES = 1024
# fp16 rounding of outputs of about 1.
comptime HOST_TOLERANCE: Float32 = 2e-2


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_signed(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / 32768.0 - 1.0


def _pack_b(
    b: List[Scalar[DTYPE]], N: Int, K: Int, kc: Int, nc: Int
) -> List[Scalar[DTYPE]]:
    """Packs the `[N, K]` weight `b` into `matmul.packed`'s tile grid."""
    var packed = List(length=N * K, fill=Scalar[DTYPE](0))
    var num_n_tiles = N // nc
    for n in range(N):
        var j = n // nc
        var nl = n % nc
        for k in range(K):
            var p = k // kc
            var kl = k % kc
            var off = (
                (p * num_n_tiles + j) * kc * nc
                + (nl // 32) * (kc // 32) * 1024
                + (kl // 32) * 1024
                + ((kl % 32) // 2) * 64
                + (nl % 32) * 2
                + kl % 2
            )
            packed[off] = b[n * K + k]
    return packed^


def _host_product(
    a: List[Scalar[DTYPE]], b: List[Scalar[DTYPE]], K: Int, row: Int, col: Int
) -> Scalar[DTYPE]:
    """Returns `(A @ B.T)[row, col]`, accumulated in fp32 and rounded to
    fp16."""
    var acc: Float32 = 0.0
    for k in range(K):
        acc += Float32(a[row * K + k]) * Float32(b[col * K + k])
    return acc.cast[DTYPE]()


def run_case(
    ctx: DeviceContext,
    M: Int,
    N: Int,
    K: Int,
    kc: Int,
    nc: Int,
    seed: UInt32,
    mut bit_compared: Int,
) raises -> Bool:
    """Runs `C = A @ B.T` with B packed in `kc` x `nc` tiles and checks it."""
    var c_elems = M * N
    var unwritten = Scalar[DTYPE](-7.0)
    var a_h = List(length=M * K, fill=Scalar[DTYPE](0))
    var b_h = List(length=N * K, fill=Scalar[DTYPE](0))
    var rng = Rng(seed)
    # Keeps the outputs about 1 at any K.
    var b_scale = 2.0 / sqrt(Float32(K))
    for i in range(M * K):
        a_h[i] = Scalar[DTYPE](rng.next_signed())
    for i in range(N * K):
        b_h[i] = Scalar[DTYPE](rng.next_signed() * b_scale)
    var bp_h = _pack_b(b_h, N, K, kc, nc)
    var c_init = List(length=c_elems + GUARD, fill=unwritten)
    var c_pk = List(length=c_elems + GUARD, fill=Scalar[DTYPE](0))
    var c_ref = List(length=c_elems + GUARD, fill=Scalar[DTYPE](0))

    var a_d = ctx.enqueue_create_buffer[DTYPE](M * K)
    var b_d = ctx.enqueue_create_buffer[DTYPE](N * K)
    var bp_d = ctx.enqueue_create_buffer[DTYPE](N * K)
    var c_d = ctx.enqueue_create_buffer[DTYPE](c_elems + GUARD)
    ctx.enqueue_copy(a_d, a_h)
    ctx.enqueue_copy(b_d, b_h)
    ctx.enqueue_copy(bp_d, bp_h)
    var a_p = a_d.unsafe_ptr().as_unsafe_any_origin()
    var b_p = b_d.unsafe_ptr().as_unsafe_any_origin()
    var bp_p = bp_d.unsafe_ptr().as_unsafe_any_origin()
    var c_p = c_d.unsafe_ptr().as_unsafe_any_origin()

    ctx.enqueue_copy(c_d, c_init)
    matmul[num_cores=DRAGONFLY_NUM_CORES, b_transposed=True, b_packed=True](
        c_p,
        a_p,
        bp_p,
        Int32(M),
        Int32(K),
        Int32(N),
        ctx,
        packed_kc=kc,
        packed_nc=nc,
    )
    ctx.enqueue_copy(c_pk, c_d)
    ctx.enqueue_copy(c_d, c_init)
    matmul[num_cores=DRAGONFLY_NUM_CORES, b_transposed=True](
        c_p, a_p, b_p, Int32(M), Int32(K), Int32(N), ctx
    )
    ctx.enqueue_copy(c_ref, c_d)
    ctx.synchronize()

    var p = get_matmul_params_generic[DTYPE](
        ceildiv(M, 32) * 32, ceildiv(N, 32) * 32, ceildiv(K, 32) * 32
    )
    # The unpacked matmul runs a GEMV for up to _GEMV_BATCH_M_MAX rows, which
    # sums in another order.
    var same_tiles = M > _GEMV_BATCH_M_MAX and p.KC == kc and p.NC == nc
    var mismatches = 0
    if same_tiles:
        bit_compared += 1
        var bits = c_pk.unsafe_ptr().unsafe_bitcast[UInt16]()
        var ref_bits = c_ref.unsafe_ptr().unsafe_bitcast[UInt16]()
        for i in range(c_elems):
            if bits.unsafe_offset(i)[] != ref_bits.unsafe_offset(i)[]:
                mismatches += 1
    var overwritten = 0
    for i in range(c_elems, c_elems + GUARD):
        if c_pk[i].to_bits() != unwritten.to_bits():
            overwritten += 1
    var host_diff: Float32 = 0.0
    var host_ok = True
    for _ in range(HOST_SAMPLES):
        var i = Int(rng.next_u32()) % c_elems
        var want = _host_product(a_h, b_h, K, i // N, i % N)
        var diff = abs(Float32(c_pk[i]) - Float32(want))
        # `max` drops a NaN operand, so check each sample: a NaN fails here.
        if not (diff <= HOST_TOLERANCE):
            host_ok = False
        host_diff = max(host_diff, diff)

    var passed = mismatches == 0 and overwritten == 0 and host_ok
    print(
        "  M=",
        M,
        " N=",
        N,
        " K=",
        K,
        " kc=",
        kc,
        " nc=",
        nc,
        " host_diff=",
        host_diff,
        " past_end=",
        overwritten,
        " vs_unpacked=",
        String(mismatches, " mismatches") if same_tiles else String(
            "skipped (GEMV or generic KC=", p.KC, " NC=", p.NC, ")"
        ),
        " -> ",
        "PASS" if passed else "FAIL",
    )
    return passed


def rejects_tile(
    ctx: DeviceContext, M: Int, N: Int, K: Int, kc: Int, nc: Int
) raises -> Bool:
    """Returns whether `matmul[b_packed=True]` rejects a tile size it can't
    read, with the tile check's error."""
    var a_d = ctx.enqueue_create_buffer[DTYPE](M * K)
    var b_d = ctx.enqueue_create_buffer[DTYPE](N * K)
    var c_d = ctx.enqueue_create_buffer[DTYPE](M * N)
    try:
        matmul[num_cores=DRAGONFLY_NUM_CORES, b_transposed=True, b_packed=True](
            c_d.unsafe_ptr().as_unsafe_any_origin(),
            a_d.unsafe_ptr().as_unsafe_any_origin(),
            b_d.unsafe_ptr().as_unsafe_any_origin(),
            Int32(M),
            Int32(K),
            Int32(N),
            ctx,
            packed_kc=kc,
            packed_nc=nc,
        )
    except e:
        var message = String(e)
        if "packed B needs" in message:
            return True
        print("  kc=", kc, " nc=", nc, ": raised another error:", message)
        return False
    ctx.synchronize()
    print("  kc=", kc, " nc=", nc, ": matmul took a tile it can't read")
    return False


def main() raises:
    var ok = True
    var compared = 0
    with DeviceContext.qaic() as ctx:
        # Two K tiles and two N tiles. On AI100 the generic picker takes the
        # same KC and NC, so the bits are compared with the unpacked matmul.
        ok = run_case(ctx, 1024, 512, 3072, 1024, 256, 1, compared) and ok
        # An M tail in one M tile, two K tiles of 768.
        ok = run_case(ctx, 96, 512, 1536, 768, 256, 2, compared) and ok
        # One row: the packed grid skips the GEMV.
        ok = run_case(ctx, 1, 256, 768, 768, 256, 3, compared) and ok
        # One K tile of 1536 and N tiles of 128.
        ok = run_case(ctx, 200, 384, 1536, 1536, 128, 4, compared) and ok
        # FLUX.2 single-block linear1 and linear2 after the TP split, at
        # 1024² TP8 and 512² TP4, with the tile size FLUX.2 packs.
        ok = run_case(ctx, 4608, 6912, 6144, 1024, 256, 5, compared) and ok
        ok = run_case(ctx, 4608, 6144, 3072, 1024, 256, 6, compared) and ok
        ok = run_case(ctx, 1536, 13824, 6144, 1024, 256, 7, compared) and ok
        ok = run_case(ctx, 1536, 6144, 6144, 1024, 256, 8, compared) and ok
        # Tile sizes the matmul can't read: kc that doesn't divide K, kc not
        # a multiple of 32, kc above 2048 and nc above 256.
        ok = rejects_tile(ctx, 64, 256, 1536, 1024, 256) and ok
        ok = rejects_tile(ctx, 64, 256, 1536, 48, 256) and ok
        ok = rejects_tile(ctx, 64, 256, 3072, 3072, 256) and ok
        ok = rejects_tile(ctx, 64, 512, 1536, 768, 512) and ok
    if compared == 0:
        print("  no case had the generic picker's tiles to compare bits with")
        ok = False
    if not ok:
        print("test_matmul_packed: FAIL")
        exit(1)
    print("test_matmul_packed: PASS")
