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
"""Target-dependent NPU thread and compile helpers, moved from `qaic_std.target`."""

from qaic_std.target import (
    _NpuWrappedKernelType,
    make_npu_wrapper,
    npu_num_cores,
)
from std._gpu.host.info import TargetAccelerator
from std.compile import CompiledFunctionInfo, compile_info
from std.sys.info import _accelerator_arch

from ._qaic_target_info import (
    QualcommTargetCollection,
    default_qaic_accelerator,
    default_qaic_gpu_info,
)


comptime NPU_NUM_THREADS: Int = default_qaic_gpu_info().threads_per_multiprocessor
"""Number of hardware threads per NSP core on the configured accelerator."""


comptime NPU_NUM_CORES: Int = default_qaic_gpu_info().sm_count
"""Number of NSP cores on the configured accelerator."""


comptime NPU_ALL_THREADS: Int = (1 << NPU_NUM_THREADS) - 1
"""Thread bitmask selecting every thread of an NSP core.

Hardware dispatch takes a per-core thread bitmask, not a thread count, so
"all threads" is the low `NPU_NUM_THREADS` bits set (`0x1F` on aic100).
"""


@inline(.nodebug)
def num_threads[target_arch: StaticString = _accelerator_arch()]() -> Int:
    comptime Q_TARGETS = TypeList.Of[QualcommTargetCollection]()

    comptime result = TargetAccelerator.FromArch[target_arch, Q_TARGETS]
    comptime value = result.gpu_info.threads_per_multiprocessor
    return value


@inline(.nodebug)
def nsp_mask(num_cores: Int = npu_num_cores()) -> Int:
    debug_assert(
        num_cores <= NPU_NUM_CORES,
        "nsp_mask: num_cores exceeds the NSP count of this accelerator",
    )
    return (1 << num_cores) - 1


@inline(.nodebug)
def thread_mask[
    target_arch: StaticString = _accelerator_arch(),
]() -> Int:
    return (1 << num_threads[target_arch]()) - 1


@inline(.always)
def compile_info_npu[
    kernel: _NpuWrappedKernelType,
    /,
    *,
    emission_kind: StaticString = "object",
    compile_options: StaticString = default_qaic_accelerator().default_compile_options(),
    link_options: StaticString = "",
]() -> CompiledFunctionInfo[
    _NpuWrappedKernelType, kernel, default_qaic_accelerator()
]:
    """Compile a raw QAIC kernel (no wrapping needed).

    Parameters:
        kernel: A kernel with the raw QAIC signature.
        emission_kind: Output format ("object", "asm", "llvm", "llvm-opt").
        compile_options: Additional compiler flags and options as a string.
        link_options: Additional linker flags and options as a string.

    Returns:
        A CompiledFunctionInfo with the compiled ELF, function name, etc.
    """
    return compile_info[
        kernel,
        emission_kind=emission_kind,
        target=default_qaic_accelerator(),
        compile_options=compile_options,
        link_options=link_options,
    ]()


@inline(.always)
def compile_info_npu[
    declared_arg_types: TypeList[Trait=AnyType, ...],
    //,
    user_def: def(*args: *declared_arg_types) thin -> None,
    /,
    *,
    emission_kind: StaticString = "object",
    compile_options: StaticString = default_qaic_accelerator().default_compile_options(),
    link_options: StaticString = "",
]() -> CompiledFunctionInfo[
    _NpuWrappedKernelType,
    make_npu_wrapper[user_def],
    default_qaic_accelerator(),
]:
    """Compile a variadic NPU kernel, auto-wrapping with make_npu_wrapper.

    Accepts kernels with any combination of Pointer, TileTensor,
    and scalar argument types. The compiler infers declared_arg_types
    from the user_def signature.

    Parameters:
        declared_arg_types: The argument types of the user kernel (inferred).
        user_def: The user's kernel function with typed parameters.
        emission_kind: Output format ("object", "asm", "llvm", "llvm-opt").
        compile_options: Additional compiler flags and options as a string.
        link_options: Additional linker flags and options as a comma separated string.

    Returns:
        A CompiledFunctionInfo with the compiled ELF, function name, etc.
    """
    return compile_info_npu[
        make_npu_wrapper[user_def],
        emission_kind=emission_kind,
        compile_options=compile_options,
        link_options=link_options,
    ]()
