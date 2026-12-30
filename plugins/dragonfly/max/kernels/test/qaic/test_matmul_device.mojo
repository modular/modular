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
# `matmul_device`, launched on every thread with a `plain_store` output, must
# give the same bits as `matmul`, the host launch of the same bodies, on every
# shape: the GEMV, the batched GEMV and the generic backend's fresh and prepack
# variants. `matmul_device` packs B into a workspace of
# `matmul_device_workspace_size` bytes, where `matmul` allocates its own grid.
# Neither may leave an output unwritten or write past the output, and
# `matmul_device` may not write past its workspace.
#
# Both launches write through the same store, so a sample of each result is
# also checked against the host.
#
# `matmul_device` runs with the shape known only at run time, which chooses the
# body on the device, with it known at compile time, which chooses it there,
# and with only some dims known at compile time, which still chooses on the
# device but must hold only the bodies those dims let run.

from max.gpu.host import DeviceContext
from std.math import ceildiv
from std.sys import exit
from std.utils.coord import Coord, CoordLike, Idx

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.matmul.adapter import (
    _GEMV_BATCH_M_MAX,
    _gemv_applies,
    _gemv_batch_band_applies,
    matmul,
    matmul_device,
    matmul_device_workspace_size,
)
from builtin_kernels.qaic.matmul.epilogue import plain_store
from builtin_kernels.qaic.matmul.matmul_hmx import get_matmul_params_generic
from builtin_kernels.qaic.matmul.matmul_smem_alloc import generic_use_prepack
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max.target import compile_info_npu


comptime DTYPE = DType.float16
comptime AnyPtr = Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin]
# Elements past the output that must stay unwritten: one HVX vector.
comptime GUARD = 64
# Outputs sampled for the host check.
comptime HOST_SAMPLES = 1024
# fp16 rounding of outputs of about 1.
comptime HOST_TOLERANCE: Float32 = 2e-2
# The bytes of the workspace before the launch, to find writes past its end.
comptime WORKSPACE_FILL: UInt8 = 0xA5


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


def _branch[b_transposed: Bool](M: Int, K: Int, N: Int) -> String:
    """Names the body `matmul` launches for this shape."""
    comptime if b_transposed:
        if _gemv_applies(M, K):
            return "gemv"
        if _gemv_batch_band_applies(M, K, N):
            return "batched gemv"
    var M_pad = ceildiv(M, 32) * 32
    var N_pad = ceildiv(N, 32) * 32
    var K_pad = ceildiv(K, 32) * 32
    var p = get_matmul_params_generic[DTYPE, mxfp6_fixed_grid=False](
        M_pad, N_pad, K_pad
    )
    if generic_use_prepack(ceildiv(M_pad, p.MC), ceildiv(N_pad, p.NC)):
        return "generic prepack"
    return "generic fresh"


def _plain_kernel[
    b_transposed: Bool, *Ts: CoordLike
](
    c: AnyPtr,
    a: AnyPtr,
    b: AnyPtr,
    shape: Coord[*Ts],
    workspace: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    """Runs `matmul_device` with a store that writes `c` unchanged."""
    matmul_device[num_cores=DRAGONFLY_NUM_CORES, b_transposed=b_transposed](
        plain_store(c, Int(shape[0]), Int(shape[2])), a, b, shape, workspace
    )


def _static_label[static_M: Int, static_K: Int, static_N: Int]() -> String:
    """Names which of M, K and N the kernel knows at compile time."""
    comptime if static_M < 0 and static_K < 0 and static_N < 0:
        return String()
    var label = String("static ")
    comptime if static_M >= 0:
        label += "M"
    comptime if static_K >= 0:
        label += "K"
    comptime if static_N >= 0:
        label += "N"
    return label + " "


def _defines(asm: String, body: StaticString) -> Int:
    """Counts the instances of the function `body` that `asm` defines."""
    return asm.count(String('.type\t"', body, "["))


def _bodies(asm: String) -> String:
    """Counts the GEMV, batched GEMV and generic bodies `asm` defines, as
    `gemv/batched/generic`."""
    return String(
        _defines(asm, "builtin_kernels::qaic::gemv::gemv_store_kernel"),
        "/",
        _defines(asm, "builtin_kernels::qaic::gemv::gemv_batched_store_kernel"),
        "/",
        _defines(
            asm,
            "builtin_kernels::qaic::matmul::adapter::matmul_universal_combined_kernel",
        ),
    )


@fieldwise_init
struct _BodyCheck(Movable):
    var counts: String
    var expected: String
    var asm_bytes: Int
    var passed: Bool


def _check_bodies[
    b_transposed: Bool,
    static_M: Int,
    static_K: Int,
    static_N: Int,
](asm: String, branch: String, partial: StaticString) -> _BodyCheck:
    """Checks the bodies that the kernel's assembly `asm` holds: only
    `branch`'s with the whole shape static; `partial` with some dims static;
    otherwise every one for a transposed B, and only the two generic variants
    for a row-major B, which never runs a GEMV. Also reports the size of the
    assembly, since the generic body is several times the size of a batched
    GEMV."""
    var counts = _bodies(asm)
    var expected: String
    comptime if static_M >= 0 and static_K >= 0 and static_N >= 0:
        if branch == "gemv":
            expected = "1/0/0"
        elif branch == "batched gemv":
            expected = "0/1/0"
        else:
            expected = "0/0/1"
    elif static_M >= 0 or static_K >= 0 or static_N >= 0:
        expected = String(partial)
    elif b_transposed:
        # One batched GEMV for each row count in the band and each unroll.
        expected = String("1/", 2 * (_GEMV_BATCH_M_MAX - 1), "/2")
    else:
        expected = "0/0/2"
    var passed = counts == expected
    return _BodyCheck(counts^, expected^, asm.byte_length(), passed)


def _host_product[
    b_transposed: Bool
](
    a: ImmPointer[Scalar[DTYPE], _],
    b: ImmPointer[Scalar[DTYPE], _],
    K: Int,
    N: Int,
    row: Int,
    col: Int,
) -> Scalar[DTYPE]:
    """Returns `(A @ B)[row, col]`, accumulated in fp32 on the host and
    rounded to fp16 as the device bodies round it."""
    var acc: Float32 = 0.0
    for k in range(K):
        var b_val: Scalar[DTYPE]
        comptime if b_transposed:
            b_val = b.unsafe_offset(col * K + k)[]
        else:
            b_val = b.unsafe_offset(k * N + col)[]
        acc += Float32(a.unsafe_offset(row * K + k)[]) * Float32(b_val)
    return acc.cast[DTYPE]()


def _guard_writes(
    c: ImmPointer[Scalar[DTYPE], _], c_elems: Int, unwritten: Scalar[DTYPE]
) -> Int:
    """Counts the `GUARD` elements past the output that a launch wrote."""
    var written = 0
    for i in range(c_elems, c_elems + GUARD):
        if c.unsafe_offset(i)[].to_bits() != unwritten.to_bits():
            written += 1
    return written


def run_case[
    b_transposed: Bool
](
    ctx: DeviceContext,
    M: Some[CoordLike],
    K: Some[CoordLike],
    N: Some[CoordLike],
    seed: UInt32,
    prepack: Bool = False,
    partial_bodies: StaticString = "",
) raises -> Bool:
    """Runs `C = A @ B` with `matmul` and with `matmul_device`, given each dim
    as an `Idx` where the kernel knows it at compile time, and compares the
    bits of C. Also checks the bodies the kernel holds, which are
    `partial_bodies` when only some dims are static, and that the shape packs
    B into the workspace exactly when `prepack` says so."""
    comptime static_M = type_of(M).static_value
    comptime static_K = type_of(K).static_value
    comptime static_N = type_of(N).static_value
    comptime partly_static = (
        static_M >= 0 or static_K >= 0 or static_N >= 0
    ) and not (static_M >= 0 and static_K >= 0 and static_N >= 0)
    comptime if partly_static:
        if not partial_bodies:
            raise Error(
                "run_case: give partial_bodies for a partly static shape"
            )
    var m, k, n = Int(M), Int(K), Int(N)
    var branch = _branch[b_transposed](m, k, n)
    var a_elems = m * k
    var b_elems = k * n
    var c_elems = m * n

    var unwritten = Scalar[DTYPE](-7.0)
    var a_h = List(length=a_elems, fill=Scalar[DTYPE](0))
    var b_h = List(length=b_elems, fill=Scalar[DTYPE](0))
    var c_init = List(length=c_elems + GUARD, fill=unwritten)
    var c_ref = List(length=c_elems + GUARD, fill=Scalar[DTYPE](0))
    var c_h = List(length=c_elems + GUARD, fill=Scalar[DTYPE](0))
    var rng = Rng(seed)
    for i in range(a_elems):
        a_h[i] = Scalar[DTYPE](rng.next_signed())
    for i in range(b_elems):
        b_h[i] = Scalar[DTYPE](rng.next_signed() * 0.0625)

    var workspace_bytes = matmul_device_workspace_size[
        DTYPE, DRAGONFLY_NUM_CORES
    ](m, k, n)
    var workspace_init = List(
        length=workspace_bytes + GUARD, fill=WORKSPACE_FILL
    )
    var workspace_h = List(length=workspace_bytes + GUARD, fill=UInt8(0))

    var a_d = ctx.enqueue_create_buffer[DTYPE](a_elems)
    var b_d = ctx.enqueue_create_buffer[DTYPE](b_elems)
    var c_d = ctx.enqueue_create_buffer[DTYPE](c_elems + GUARD)
    var workspace_d = ctx.enqueue_create_buffer[DType.uint8](
        workspace_bytes + GUARD
    )
    ctx.enqueue_copy(a_d, a_h)
    ctx.enqueue_copy(b_d, b_h)
    ctx.enqueue_copy(workspace_d, workspace_init)
    var a_p = a_d.unsafe_ptr().as_unsafe_any_origin()
    var b_p = b_d.unsafe_ptr().as_unsafe_any_origin()
    var c_p = c_d.unsafe_ptr().as_unsafe_any_origin()
    var workspace_p = workspace_d.unsafe_ptr().as_unsafe_any_origin()

    ctx.enqueue_copy(c_d, c_init)
    matmul[num_cores=DRAGONFLY_NUM_CORES, b_transposed=b_transposed](
        c_p, a_p, b_p, Int32(m), Int32(k), Int32(n), ctx
    )
    ctx.enqueue_copy(c_ref, c_d)
    ctx.synchronize()

    ctx.enqueue_copy(c_d, c_init)
    var shape = Coord(M, K, N)
    comptime kernel = _plain_kernel[b_transposed, *type_of(shape).Ts]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
        compiled,
        c_p,
        a_p,
        b_p,
        shape,
        workspace_p,
    )
    ctx.enqueue_copy(c_h, c_d)
    ctx.enqueue_copy(workspace_h, workspace_d)
    ctx.synchronize()

    var ref_bits = c_ref.unsafe_ptr().unsafe_bitcast[UInt16]()
    var bits = c_h.unsafe_ptr().unsafe_bitcast[UInt16]()
    var unwritten_bits = unwritten.to_bits().cast[.uint16]()
    var mismatches = 0
    var ref_unwritten = 0
    var max_diff: Float32 = 0.0
    for i in range(c_elems):
        if bits.unsafe_offset(i)[] != ref_bits.unsafe_offset(i)[]:
            mismatches += 1
            var d = abs(Float32(c_h[i]) - Float32(c_ref[i]))
            max_diff = max(max_diff, d)
        if ref_bits.unsafe_offset(i)[] == unwritten_bits:
            ref_unwritten += 1
    var overwritten = _guard_writes(
        c_ref.unsafe_ptr(), c_elems, unwritten
    ) + _guard_writes(c_h.unsafe_ptr(), c_elems, unwritten)
    for i in range(workspace_bytes, workspace_bytes + GUARD):
        if workspace_h[i] != WORKSPACE_FILL:
            overwritten += 1
    var host_diff: Float32 = 0.0
    for _ in range(HOST_SAMPLES):
        var i = Int(rng.next_u32()) % c_elems
        var want = _host_product[b_transposed](
            a_h.unsafe_ptr(), b_h.unsafe_ptr(), k, n, i // n, i % n
        )
        host_diff = max(host_diff, abs(Float32(c_ref[i]) - Float32(want)))

    var passed = (
        (branch == "generic prepack") == prepack
        and ref_unwritten == 0
        and overwritten == 0
        and host_diff <= HOST_TOLERANCE
        and mismatches == 0
    )
    var bodies = _check_bodies[b_transposed, static_M, static_K, static_N](
        compile_info_npu[kernel, emission_kind=.asm]().asm,
        branch,
        partial_bodies,
    )
    passed = passed and bodies.passed
    print(
        "  ",
        _static_label[static_M, static_K, static_N](),
        "bodies=",
        bodies.counts,
        " asm_bytes=",
        bodies.asm_bytes,
        " (expected ",
        bodies.expected,
        ") b_transposed=",
        b_transposed,
        " M=",
        m,
        " K=",
        k,
        " N=",
        n,
        " [",
        branch,
        "] mismatches=",
        mismatches,
        " max_diff=",
        max_diff,
        " ref_unwritten=",
        ref_unwritten,
        " overwritten=",
        overwritten,
        " host_diff=",
        host_diff,
        " ->",
        "PASS" if passed else "FAIL",
    )

    # These buffers' last use is async work; keep them alive past the sync.
    _ = c_init^
    _ = workspace_init^
    _ = a_d^
    _ = b_d^
    _ = c_d^
    _ = workspace_d^
    return passed


def main() raises:
    print("== test_matmul_device ==")
    var all_passed = True
    with DeviceContext.qaic() as ctx:
        # GPT-2's projections at decode, few-row and prefill sizes, and the
        # edges of each branch.
        all_passed &= run_case[True](ctx, 1, 768, 2304, 0x11)
        all_passed &= run_case[True](ctx, 1, 3072, 768, 0x12)
        # K not a multiple of 64 leaves the GEMV.
        all_passed &= run_case[True](ctx, 1, 100, 256, 0x13)
        all_passed &= run_case[True](ctx, 2, 4096, 512, 0x14)
        all_passed &= run_case[True](ctx, 4, 768, 768, 0x15)
        all_passed &= run_case[True](ctx, 8, 3072, 768, 0x16)
        # N past the band leaves the batched GEMV.
        all_passed &= run_case[True](ctx, 5, 768, 9216, 0x17)
        all_passed &= run_case[True](ctx, 37, 768, 2304, 0x18)
        all_passed &= run_case[True](ctx, 40, 96, 80, 0x19)
        all_passed &= run_case[True](ctx, 336, 768, 768, 0x1A)
        all_passed &= run_case[True](ctx, 1024, 768, 768, 0x1B)
        # Just under the prepack's 16 M tiles, and one M tile with many N tiles
        # (GPT-2's lm_head): both croutonize B for every tile.
        all_passed &= run_case[True](ctx, 4096, 768, 768, 0x1E)
        all_passed &= run_case[True](ctx, 256, 768, 50257, 0x1F)
        # 16 M tiles pack B once into the workspace.
        all_passed &= run_case[True](ctx, 8192, 768, 768, 0x20, prepack=True)
        # A row-major B always takes the generic backend, and packs B at 16 M
        # tiles too.
        all_passed &= run_case[False](ctx, 1, 768, 768, 0x1C)
        all_passed &= run_case[False](ctx, 64, 768, 768, 0x1D)
        all_passed &= run_case[False](ctx, 8192, 768, 768, 0x21, prepack=True)

        # The same shapes with M, K and N known at compile time, which compiles
        # only the chosen body: each branch, both batched unrolls, each edge
        # that leaves a branch, and a ragged, a prefill and a prepack M on the
        # generic backend.
        all_passed &= run_case[True](ctx, Idx[1], Idx[768], Idx[2304], 0x31)
        all_passed &= run_case[True](ctx, Idx[1], Idx[3072], Idx[768], 0x32)
        all_passed &= run_case[True](ctx, Idx[1], Idx[100], Idx[256], 0x33)
        all_passed &= run_case[True](ctx, Idx[2], Idx[4096], Idx[512], 0x34)
        all_passed &= run_case[True](ctx, Idx[4], Idx[768], Idx[768], 0x35)
        all_passed &= run_case[True](ctx, Idx[8], Idx[3072], Idx[768], 0x36)
        all_passed &= run_case[True](ctx, Idx[5], Idx[768], Idx[9216], 0x37)
        all_passed &= run_case[True](ctx, Idx[37], Idx[768], Idx[2304], 0x38)
        all_passed &= run_case[True](ctx, Idx[336], Idx[768], Idx[768], 0x39)
        all_passed &= run_case[True](
            ctx, Idx[8192], Idx[768], Idx[768], 0x3C, prepack=True
        )
        all_passed &= run_case[False](ctx, Idx[1], Idx[768], Idx[768], 0x3A)
        # Some dims known at compile time, counted as `gemv/batched/generic`.
        # M alone keeps its batched GEMV, at both unrolls, and the generic
        # backend. Four rows fill one M tile, which never packs B, so the
        # compiler also drops the generic prepack variant.
        all_passed &= run_case[True](
            ctx, Idx[4], 768, 768, 0x3B, partial_bodies="0/2/1"
        )
        # Static weights with M dynamic, as a graph launches prefill. The static
        # K fixes the batched unroll.
        all_passed &= run_case[True](
            ctx, 336, Idx[768], Idx[768], 0x3D, partial_bodies="1/7/2"
        )
        all_passed &= run_case[True](
            ctx, 3, Idx[768], Idx[768], 0x3E, partial_bodies="1/7/2"
        )
        # N past the band leaves out the batched GEMV.
        all_passed &= run_case[True](
            ctx, 5, Idx[768], Idx[9216], 0x3F, partial_bodies="1/0/2"
        )
        # K not a multiple of 64 leaves out both GEMVs.
        all_passed &= run_case[True](
            ctx, 1, Idx[100], 256, 0x40, partial_bodies="0/0/2"
        )
        # M past the band leaves out both GEMVs.
        all_passed &= run_case[True](
            ctx, Idx[37], 768, 2304, 0x41, partial_bodies="0/0/2"
        )
        # M and K choose the GEMV without N.
        all_passed &= run_case[True](
            ctx, Idx[1], Idx[768], 2304, 0x42, partial_bodies="1/0/0"
        )
        # M and K in the band keep one batched GEMV and the generic backend.
        all_passed &= run_case[True](
            ctx, Idx[4], Idx[768], 768, 0x43, partial_bodies="0/1/1"
        )
        # N past the band alone leaves out the batched GEMV.
        all_passed &= run_case[True](
            ctx, 4, 768, Idx[9216], 0x44, partial_bodies="1/0/2"
        )
        # A row-major B never runs a GEMV, whatever is static.
        all_passed &= run_case[False](
            ctx, 4, Idx[768], Idx[768], 0x45, partial_bodies="0/0/2"
        )
    if not all_passed:
        print("FAIL")
        exit(1)
    print("PASS")
