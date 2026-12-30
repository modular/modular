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
"""Defines the stdlib plugin for the OpenCL targets."""

from std._gpu.primitives.id import _GPUIdPluginHookFnType, _is_cluster_id
from std._plugin._trait import PluginHooks, StdPlugin, TargetDeviceKind
from std.collections import OptionalReg
from std.collections.string.string_span import _get_kgen_string
from std.ffi import external_call
from std.io.file_descriptor import RawFileDescriptor
from std.io.io import _PrintfEmitPluginHookFnType
from std.reflection import SourceLocation
from std.sys.info import CompilationTarget


def _opencl_gpu_id_fn[
    name: StaticString, dim: StaticString
]() -> OptionalReg[_GPUIdPluginHookFnType]:
    """Returns the OpenCL work-item query behind `name`, or `None` for a
    thread block cluster id or a lane id, which OpenCL C has no builtin for."""
    comptime if _is_cluster_id(name) or name == "lane_id":
        return None
    else:
        return comptime (
            OptionalReg[_GPUIdPluginHookFnType](_opencl_gpu_id[name, dim])
        )


@inline(.always)
def _opencl_gpu_id[name: StaticString, dim: StaticString]() -> Int:
    """Reads the GPU index or size `name` along `dim` through its OpenCL C
    work-item builtin.

    The SPIR-V backend lowers each builtin by its Itanium-mangled name, so the
    names spell `size_t get_*(uint)`. `size_t` is 64 bits on `spirv64`.
    """
    comptime index = UInt32(0) if dim == "x" else (
        UInt32(1) if dim == "y" else UInt32(2)
    )
    comptime if name == "thread_idx":
        return Int(external_call["_Z12get_local_idj", UInt64](index))
    elif name == "block_idx":
        return Int(external_call["_Z12get_group_idj", UInt64](index))
    elif name == "block_dim":
        return Int(external_call["_Z14get_local_sizej", UInt64](index))
    else:
        comptime assert name == "grid_dim", "unknown GPU id"
        return Int(external_call["_Z14get_num_groupsj", UInt64](index))


def _drop_printf[
    fmt: StaticString, *Ts: AnyType
](*args: *Ts, file: RawFileDescriptor):
    """Drops a stdlib-internal `_printf` message.

    The stdlib's failure paths (a failed assertion's message buffer, `abort`)
    reach `_printf` even when they are not taken; this hook lets a kernel that
    can assert compile. OpenCL `printf` needs its format string in
    UniformConstant, which docs/spirv-address-spaces.md defers, so the message
    is dropped rather than printed. In the IR, a failing assertion reaches
    `abort`, which the address-space pass lowers to a volatile store to the
    Generic null pointer (rule 9); what each runtime does with that store is
    an open finding in docs/spirv-address-spaces.md. User `print()` goes
    through `print_emit_fn`, which stays unset, so it is still a compile-time
    error.
    """
    pass


struct OpenCLPlugin(StdPlugin):
    """Identifies OpenCL targets to the plugin selectors.

    `OpenCLPluginHooks` sets `device_kind`, `gpu_id_fn`, `printf_emit_fn` and
    the debug-assert emission; every other hook keeps its `PluginHooks`
    default. Each OpenCL target carries this plugin in its `opaque_plugin`
    payload, which `CompilationTarget.stdlib_plugin` reads. The target's
    `stdlib_plugin` string equals it by convention.
    """

    comptime name: __mlir_type.`!kgen.string` = _get_kgen_string["opencl"]()
    comptime HookFor[target: CompilationTarget] = OpenCLPluginHooks[target]


struct OpenCLPluginHooks[target: CompilationTarget](PluginHooks):
    # `.gpu` also turns on the stdlib's GPU paths. Those that need a hook this
    # plugin leaves `None` (`print`, the timers, `sleep`) stop the compile
    # with an unsupported-target error. The GPU `malloc` and `free` reach the
    # address-space pass, which turns an allocation into a trap and deletes
    # `free` (rule 8 of docs/spirv-address-spaces.md).
    comptime device_kind = TargetDeviceKind.gpu()

    comptime gpu_id_fn[name: StaticString, dim: StaticString]: OptionalReg[
        _GPUIdPluginHookFnType
    ] = _opencl_gpu_id_fn[name, dim]()

    comptime printf_emit_fn[fmt: StaticString, *Ts: AnyType]: OptionalReg[
        _PrintfEmitPluginHookFnType[*Ts]
    ] = _drop_printf[fmt, *Ts]

    # The generic failed-assertion path formats through `_printf`, which
    # recurses into `debug_assert`; owning the emission avoids that. The
    # message is dropped (see `_drop_printf`) and `debug_assert` then aborts,
    # which traps.
    comptime _handles_debug_assert: Bool = True

    @staticmethod
    def debug_assert_emit_fn[
        O: Origin
    ](message: Pointer[Byte, O], length: Int, loc: SourceLocation):
        pass
