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
"""Implements type rebind/trait downcast.

These are Mojo built-ins, so you don't need to import them.
"""

import std.memory


@__unsafe_nested_origins_read_none
@always_inline("builtin")
def rebind[
    SrcType: TrivialRegisterPassable,
    //,
    DestType: TrivialRegisterPassable,
](src: SrcType) -> DestType:
    """Statically assert that a parameter input type `SrcType` resolves to the
    same type as a parameter result type `DestType` after function
    instantiation and "rebind" the input to the result type.

    This function is meant to be used in uncommon cases where a parametric type
    depends on the value of a constrained parameter in order to manually refine
    the type with the constrained parameter value.

    Parameters:
        SrcType: The original type.
        DestType: The type to rebind to.

    Args:
        src: The value to rebind.

    Returns:
        The rebound value of `DestType`.
    """
    return __mlir_op.`kgen.rebind`[_type=DestType](src)


@__unsafe_nested_origins_read_none
@inline(.nodebug)
def rebind[
    SrcType: AnyType,
    //,
    DestType: AnyType,
](ref src: SrcType) -> ref[src] DestType:
    """Statically assert that a parameter input type `SrcType` resolves to the
    same type as a parameter result type `DestType` after function
    instantiation and "rebind" the input to the result type, returning a
    reference to the input value with an adjusted type.

    This function is meant to be used in uncommon cases where a parametric type
    depends on the value of a constrained parameter in order to manually refine
    the type with the constrained parameter value.

    Parameters:
        SrcType: The original type.
        DestType: The type to rebind to.

    Args:
        src: The value to rebind.

    Returns:
        A reference to the value rebound as `DestType`.
    """
    var lit = __get_mvalue_as_litref(src)
    var rebound = rebind[Pointer[DestType, origin_of(src)]._mlir_type](lit)
    return __get_litref_as_mvalue(rebound)


@__unsafe_nested_origins_read_none
@inline(.nodebug)
def rebind_var[
    SrcType: AnyType,
    //,
    DestType: Movable,
](var src: SrcType, out dest: DestType):
    """Statically assert that a parameter input type `SrcType` resolves to the
    same type as a parameter result type `DestType` after function
    instantiation and "rebind" the input to the result type, returning a
    owned variable with an adjusted type.

    Unlike `rebind`, this function takes an owned variable and returns an owned
    variable via moving the value from the input to the output.

    This function is meant to be used in uncommon cases where a parametric type
    depends on the value of a constrained parameter in order to manually refine
    the type with the constrained parameter value.

    Parameters:
        SrcType: The original type.
        DestType: The type to rebind to.

    Args:
        src: The value to rebind.

    Returns:
        An owned value rebound as `DestType`.
    """
    ref dest_ref = rebind[DestType](src)
    dest = Pointer(to=dest_ref).unsafe_take_pointee()
    std.memory.unsafe_forget_deinit(src^)


comptime downcast[
    T: AnyType,
    _Trait: type_of(AnyType),
] = __mlir_attr[`#kgen.downcast<:`, type_of(T), ` `, +T, `> : `, _Trait]
"""Type alias for downcasting a type to conform to a trait.

Parameters:
    T: The type to downcast.
    _Trait: The trait type to downcast to.
"""
