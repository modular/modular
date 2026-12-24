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

# Fails to compile if a `comptime` `std.math` call in a kernel reaches a GPU
# intrinsic or a negative shift, which the compile-time interpreter rejects.

from std.math import (
    cos,
    exp,
    exp2,
    gamma,
    hypot,
    j1,
    log2,
    recip,
    remainder,
    rsqrt,
    scalb,
    sin,
    sqrt,
    tanh,
)
from std.sys.info import CompilationTarget

from max.gpu.host.info import H100, MI355X, MetalM4
from max.gpu.host.compile import _compile_code

comptime _UnaryFn = def[dtype: DType, width: SIMDLength, //](
    SIMD[dtype, width]
) thin -> SIMD[dtype, width] where dtype.is_floating_point()


def _kernel[
    func: _UnaryFn, dtype: DType, output_origin: MutOrigin
](
    output: MutPointer[Scalar[dtype], output_origin]
) where dtype.is_floating_point():
    comptime result = func(Scalar[dtype](2))
    output[] = result


def _kernel_flush_subnormals[
    dtype: DType, output_origin: MutOrigin
](
    output: MutPointer[Scalar[dtype], output_origin]
) where dtype.is_floating_point():
    comptime h = hypot(Scalar[dtype](3), Scalar[dtype](4))
    comptime g = gamma(Scalar[dtype](0.5))
    comptime j = j1(Scalar[dtype](0.5))
    # Only a tiny divisor reaches the rescaling path.
    comptime r = remainder(Scalar[dtype](1e-30), Scalar[dtype](3e-36))
    comptime s = scalb(Scalar[dtype](1), Scalar[dtype](-3))
    output[] = h
    output.unsafe_offset(1)[] = g
    output.unsafe_offset(2)[] = j
    output.unsafe_offset(3)[] = r
    output.unsafe_offset(4)[] = s


def _compile[func: _UnaryFn, target: CompilationTarget]():
    _ = _compile_code[
        _kernel[func, .float32, MutUnsafeUntrackedOrigin], target=target
    ]()
    _ = _compile_code[
        _kernel[func, .float16, MutUnsafeUntrackedOrigin], target=target
    ]()
    _ = _compile_code[
        _kernel[func, .bfloat16, MutUnsafeUntrackedOrigin], target=target
    ]()


def _compile_all[target: CompilationTarget]():
    _compile[sqrt, target]()
    _compile[rsqrt, target]()
    _compile[recip, target]()
    _compile[exp2, target]()
    _compile[exp, target]()
    _compile[tanh, target]()
    _compile[log2, target]()
    _compile[sin, target]()
    _compile[cos, target]()
    _ = _compile_code[
        _kernel_flush_subnormals[.float32, MutUnsafeUntrackedOrigin],
        target=target,
    ]()
    _ = _compile_code[
        _kernel_flush_subnormals[.float16, MutUnsafeUntrackedOrigin],
        target=target,
    ]()
    _ = _compile_code[
        _kernel_flush_subnormals[.bfloat16, MutUnsafeUntrackedOrigin],
        target=target,
    ]()


def main():
    _compile_all[H100]()
    _compile_all[MI355X]()
    _compile_all[MetalM4]()
