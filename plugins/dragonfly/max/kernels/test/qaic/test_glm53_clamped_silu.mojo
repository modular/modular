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
"""`ffn_clamped_silu` (the vector spelling of `exp` and the reciprocal) against
`ffn_clamped_silu_library` (the library `exp` and divide) on one SoC.

Every finite fp16 gate value (all 63488 of them) is paired with up values and
scales spanning the clamp, the typical magnitudes and the extremes. The
vector spelling may differ from the library path only where the fp32 value
sits within ~1e-7 of an fp16 rounding boundary: the test requires that at most
1 in 2000 outputs differ and that none differ by more than one fp16 step.

The same runs at `limit` 0, the GLM 744B layer's SwiGLU with no clamp, where
every output whose gate is past `LIMIT` must also be the unclamped
`silu(gate) * up * scale` (within one fp16 step of the float64 value), not
the clamped one.

Run:
  ./bazelw test --config=local-ai100 \
    //plugins/dragonfly/max/kernels/test/qaic:test_glm53_clamped_silu.mojo.test
"""

from std.math import exp, isfinite
from std.memory import bitcast
from std.sys import exit

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.ffn_mega_moe.ffn_activation import (
    ffn_clamped_silu,
    ffn_clamped_silu_library,
)
from qaic_std.target import npu_core_idx, npu_thread_idx

comptime LIMIT: Float32 = 10.0
comptime CORES: Int = 16
comptime LANES: Int = 64
comptime COPIES: Int = 8
comptime FINITE: Int = 0x7C00
comptime N: Int = 2 * FINITE * COPIES
"""Elements: both signs of every finite magnitude, `COPIES` times."""


@__llvm_metadata(`llvm.hexagon_hvx`)
def _compare_body[
    limit: Float32
](
    gate: Pointer[Float16, MutUnsafeAnyOrigin],
    up: Pointer[Float16, MutUnsafeAnyOrigin],
    scale: Pointer[Float16, MutUnsafeAnyOrigin],
    vector_out: Pointer[Float16, MutUnsafeAnyOrigin],
    library_out: Pointer[Float16, MutUnsafeAnyOrigin],
):
    var core = Int(npu_core_idx())
    var per_core = N // CORES
    for i in range(core * per_core, (core + 1) * per_core, LANES):
        var g = gate.unsafe_load[width=LANES](i)
        var u = up.unsafe_load[width=LANES](i)
        var s = scale.unsafe_load[width=LANES](i)
        vector_out.unsafe_store[width=LANES](
            i, ffn_clamped_silu[limit, LANES](g, u, s)
        )
        library_out.unsafe_store[width=LANES](
            i, ffn_clamped_silu_library[limit, LANES](g, u, s)
        )


def _compare_kernel[
    limit: Float32
](
    gate: Pointer[Float16, MutUnsafeAnyOrigin],
    up: Pointer[Float16, MutUnsafeAnyOrigin],
    scale: Pointer[Float16, MutUnsafeAnyOrigin],
    vector_out: Pointer[Float16, MutUnsafeAnyOrigin],
    library_out: Pointer[Float16, MutUnsafeAnyOrigin],
):
    if Int(npu_thread_idx()) == 0:
        _compare_body[limit](gate, up, scale, vector_out, library_out)


def _next(mut state: UInt64) -> Float64:
    """A uniform value in [0, 1) from a 64-bit LCG."""
    state = state * 6364136223846793005 + 1442695040888963407
    return Float64(Int((state >> 33) & 0x7FFFFFFF)) / 2147483648.0


def _ordered(x: Float16) -> Int:
    """The fp16 value's rank on the number line, so a difference of ranks is
    the distance in representable values."""
    var bits = Int(_bits(x))
    if bits & 0x8000 != 0:
        return -(bits & 0x7FFF)
    return bits


def _bits(x: Float16) -> UInt16:
    return bitcast[DType.uint16, 1](SIMD[DType.float16, 1](x))[0]


def main() raises:
    var gate = List[Float16](length=N, fill=0)
    var up = List[Float16](length=N, fill=0)
    var scale = List[Float16](length=N, fill=0)
    var state = UInt64(12345)
    var i = 0
    for copy in range(COPIES):
        for sign in range(2):
            for mag in range(FINITE):
                var bits = UInt16(mag) | (UInt16(0x8000) if sign == 1 else 0)
                gate[i] = SIMD[DType.float16, 1](from_bits=bits)[0]
                # Up: the clamp range, typical, tiny and extreme values.
                var r = _next(state)
                var span = 1.0
                if copy == 1:
                    span = 0.01
                elif copy == 2:
                    span = 12.0
                elif copy == 3:
                    span = 3000.0
                up[i] = Float16((_next(state) * 2.0 - 1.0) * span)
                scale[i] = Float16(1.0) if copy < 4 else Float16(
                    0.25 + 1.75 * r
                )
                i += 1

    var failures = _run[LIMIT](gate, up, scale)
    failures += _run[Float32(0.0)](gate, up, scale)
    if failures != 0:
        exit(1)


def _run[
    limit: Float32
](gate: List[Float16], up: List[Float16], scale: List[Float16]) raises -> Int:
    """Runs both spellings at `limit` and grades them; returns the failure
    count."""
    var failures = 0
    with DeviceContext.qaic() as ctx:
        var gate_d = ctx.enqueue_create_buffer[DType.float16](N)
        var up_d = ctx.enqueue_create_buffer[DType.float16](N)
        var scale_d = ctx.enqueue_create_buffer[DType.float16](N)
        var vector_d = ctx.enqueue_create_buffer[DType.float16](N)
        var library_d = ctx.enqueue_create_buffer[DType.float16](N)
        ctx.enqueue_copy(gate_d, gate.unsafe_ptr())
        ctx.enqueue_copy(up_d, up.unsafe_ptr())
        ctx.enqueue_copy(scale_d, scale.unsafe_ptr())
        ctx.synchronize()
        var compiled = ctx.compile_function[_compare_kernel[limit]]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=CORES),
            compiled,
            gate_d.unsafe_ptr().as_unsafe_any_origin(),
            up_d.unsafe_ptr().as_unsafe_any_origin(),
            scale_d.unsafe_ptr().as_unsafe_any_origin(),
            vector_d.unsafe_ptr().as_unsafe_any_origin(),
            library_d.unsafe_ptr().as_unsafe_any_origin(),
        )
        ctx.synchronize()
        var vector = List[Float16](length=N, fill=0)
        var library = List[Float16](length=N, fill=0)
        ctx.enqueue_copy(vector.unsafe_ptr(), vector_d)
        ctx.enqueue_copy(library.unsafe_ptr(), library_d)
        ctx.synchronize()

        var differing = 0
        var max_ulp = 0
        var max_abs = Float64(0)
        var max_abs_at = 0
        for j in range(N):
            var a = vector[j]
            var b = library[j]
            if a.__ne__(b):
                var ulp = abs(_ordered(a) - _ordered(b))
                # Both infinite or NaN (an overflowing product) must agree.
                differing += 1
                max_ulp = max(max_ulp, ulp)
                var d = abs(Float64(a) - Float64(b))
                if d > max_abs:
                    max_abs = d
                    max_abs_at = j
        # At `limit` 0, the outputs past `LIMIT` against the unclamped
        # float64 value, where it is finite.
        var unclamped = 0
        var unclamped_bad = 0
        comptime if limit == 0:
            for j in range(N):
                var g = Float64(gate[j])
                if g <= Float64(LIMIT):
                    continue
                var want = Float16(
                    g / (1.0 + exp(-g)) * Float64(up[j]) * Float64(scale[j])
                )
                if not isfinite(want) or want == 0:
                    continue
                unclamped += 1
                if abs(_ordered(vector[j]) - _ordered(want)) > 1:
                    unclamped_bad += 1
            print(
                "clamped_silu limit 0: outputs past the clamp",
                unclamped,
                "not the unclamped value",
                unclamped_bad,
            )
            if unclamped == 0 or unclamped_bad != 0:
                failures += 1
        print(
            "clamped_silu limit",
            limit,
            ": elements",
            N,
            "differing",
            differing,
            "max_ulp",
            max_ulp,
            "max_abs",
            max_abs,
            "(at gate",
            Float64(gate[max_abs_at]),
            "up",
            Float64(up[max_abs_at]),
            "scale",
            Float64(scale[max_abs_at]),
            ")",
        )
        if max_ulp > 1 or differing * 2000 > N:
            failures += 1
    return failures
