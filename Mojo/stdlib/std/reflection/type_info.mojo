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
"""Provides function name introspection utilities.

For type-name introspection, use the static methods on `Reflected[T]`
(obtained via `reflect[T]`):

- `reflect[T].name()` - returns the name of a type.
- `reflect[T].base_name()` - returns the unqualified name of a type's base
  type.

This module exposes the function-side counterparts:

- `get_function_name[func]()` - returns the source name of a function.
- `get_linkage_name[func]()` - returns the symbol/linkage name of a function.

Example:

```mojo
from std.reflection import reflect, get_function_name

struct Point:
    var x: Int
    var y: Float64

def my_function():
    pass

def main():
    print(reflect[Point].name())             # "Point"
    print(get_function_name[my_function]())  # "my_function"
```
"""

from std.sys.info import CompilationTarget
from std.collections.string.string_span import get_static_string

from .reflect import reflect


def get_linkage_name[
    FuncType: AnyType,
    //,
    func: FuncType,
    *,
    target: CompilationTarget = CompilationTarget.current(),
]() -> StaticString:
    """Returns `func`'s symbol name.

    Parameters:
        FuncType: Type of func.
        func: A mojo function.
        target: The compilation target, defaults to the current target.

    Returns:
        Symbol name.
    """
    comptime res = __mlir_attr[
        `#kgen.get_linkage_name<`,
        target._mlir_value,
        `,`,
        func,
        `> : !kgen.string`,
    ]
    return StringLiteral[res]().as_string_slice()


def get_function_name[FuncType: AnyType, //, func: FuncType]() -> StaticString:
    """Returns `func`'s name as declared in the source code.

    The returned name does not include any information about the function's
    parameters, arguments, or return type, just the name as declared in the
    source code.

    Parameters:
        FuncType: Type of func.
        func: A mojo function.

    Returns:
        The function's name as declared in the source code.
    """
    comptime res = __mlir_attr[
        `#kgen.get_source_name<`, func, `> : !kgen.string`
    ]
    return StringLiteral[res]().as_string_slice()


# TODO: This currently does not strip the module name from the inner type name.
# For example, Generic[Foo] should return "Generic[Foo]" but currently returns
# "Generic[module_name.Foo]".
def _unqualified_type_name[T: AnyType]() -> StaticString:
    comptime name = reflect[T].name()
    comptime if case .some(parameter_list_start) = name.find("["):
        comptime split = List(name[byte=:parameter_list_start].split("."))
        comptime base_name = split[len(split) - 1]
        comptime parameters = name[byte=parameter_list_start:]
        return get_static_string[base_name, parameters]()
    else:
        # HACK: Split is evaluated twice because `List[StringSpan]` cannot
        # be materialized to runtime from a comptime context.
        comptime n = len(List(name.split(".")))
        return List(name.split("."))[n - 1]
