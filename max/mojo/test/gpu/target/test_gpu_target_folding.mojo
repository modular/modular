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

# Verifies that an accelerator `CompilationTarget` used as a type parameter
# stays compact. The accelerator-table lookup can't fold while types are
# parsed, and if it is inlined into the type, the whole table is serialized
# into the symbol name of every function whose signature mentions it. That
# costs hundreds of KB per symbol and gigabytes of compiler memory in
# kernel-heavy programs.
#
# The test checks two ways a function can take a target: inside an argument
# type (`_Parameterized[...]`), and as the function's own parameter, as a
# kernel parameterized on its target does.
#
# A target constant inside an argument type, such as `_Parameterized[H100]`,
# gets a long name, about 21 KB. The constant holds its `GPUInfo` as an
# unevaluated `GPUInfo.from_family(...)` call, and the compiler writes that
# whole call into the name. The symbol in the object file is about 1 KB. A
# launched kernel with such a type in its signature would use the long name.
# The test limits that case to 24,000 bytes. The limit is a ceiling that
# catches growth, not a goal.
#
# Compile-only: every check is a `comptime assert` on a linkage name.
# RUN: %mojo-build --emit object --target-accelerator sm_90  %s -o %t
# RUN: %mojo-build --emit object --target-accelerator gfx950 %s -o %t

from std.sys.info import CompilationTarget
from std.reflection import get_linkage_name

from max.gpu.host.info import (
    H100,
    MI355X,
    default_accelerator,
    get_gpu_target,
)


struct _Parameterized[target: CompilationTarget]:
    pass


def _takes_default_accelerator(
    x: _Parameterized[default_accelerator()],
):
    pass


def _takes_gpu_target_literal(x: _Parameterized[get_gpu_target["sm_90"]()]):
    pass


def _takes_nvidia_constant(x: _Parameterized[H100]):
    pass


def _takes_amd_constant(x: _Parameterized[MI355X]):
    pass


def _with_target_param[target: CompilationTarget]() -> Int:
    comptime if target.is_nvidia_gpu():
        return 1
    else:
        return 0


# Far above the length of a symbol carrying one `#kgen.target`, far below one
# carrying the inlined lookup table.
comptime _MAX_SYMBOL_BYTES = 2048

# The limit for a target constant inside an argument type, which is about
# 21 KB today.
comptime _MAX_CONSTANT_IN_ARGUMENT_BYTES = 24000


def _check_compact[name: StaticString, max_bytes: Int = _MAX_SYMBOL_BYTES]():
    comptime prefix = name[byte = : min(name.byte_length(), 400)]

    comptime assert "TargetAccelerator" not in name, String(
        "accelerator target table was inlined into the type; symbol is ",
        name.byte_length(),
        " bytes: ",
        prefix,
    )
    comptime assert name.byte_length() <= max_bytes, String(
        "symbol is ",
        name.byte_length(),
        " bytes, over the limit of ",
        max_bytes,
        ": ",
        prefix,
    )


def main():
    _check_compact[get_linkage_name[_takes_default_accelerator]()]()
    _check_compact[get_linkage_name[_takes_gpu_target_literal]()]()
    _check_compact[
        get_linkage_name[_with_target_param[default_accelerator()]]()
    ]()
    _check_compact[get_linkage_name[_with_target_param[H100]]()]()
    _check_compact[
        get_linkage_name[_takes_nvidia_constant](),
        _MAX_CONSTANT_IN_ARGUMENT_BYTES,
    ]()
    _check_compact[
        get_linkage_name[_takes_amd_constant](),
        _MAX_CONSTANT_IN_ARGUMENT_BYTES,
    ]()
