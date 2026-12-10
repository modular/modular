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
"""Standard library prelude: fundamental types, traits, and operations auto-imported.

This package's contents form the basic vocabulary of Mojo programming that every
developer uses. It is implicitly imported to every Mojo program.

The `prelude` package contains the core types, traits, and functions that are
automatically imported into every Mojo program. It provides the foundational
building blocks of the language including basic types (Int, String, Bool),
essential traits (Copyable, Movable, Equatable), memory primitives (Pointer,
Span), and common operations (print, len, range). This package defines the
default namespace that makes Mojo code immediately usable without explicit
imports.
"""

from std.collections import (
    Dict,
    Array,
    KeyElement,
    List,
    Optional,
    ImmSpan,
    MutSpan,
    Span,
)
from std.collections.string import (
    Codepoint,
    ImmStringSpan,
    ImmStringSlice,
    StaticString,
    String,
    StringSpan,
    StringSlice,
    ascii,
    atof,
    atol,
    chr,
    ord,
)
from std.format import Writable, Writer, repr
from std.hash.hash import Hashable, hash, hash_bytes
from std.io.file import FileHandle, open
from std.io.file_descriptor import BorrowedFileDescriptor, RawFileDescriptor
from std.io.io import input, print

from std.builtin.anytype import (
    Some,
    SomeTypeList,
)
from std.builtin.bool import Bool, Boolable, all, any
from std.builtin.breakpoint import breakpoint
from std.builtin.builtin_slice import Slice, slice
from std.builtin.calling_convention import CallingConvention
from std.builtin.comparable import Comparable, Equatable
from std.builtin.debug_assert import debug_assert
from std.builtin.dtype import DType
from std.builtin.inline_level import InlineLevel
from std.builtin.enum_like import EnumLike
from std.builtin.error import Error
from std.builtin.float_literal import FloatLiteral
from std.builtin.floatable import Floatable, FloatableRaising
from std.builtin.format_int import bin, hex, oct
from std.builtin.identifiable import Identifiable
from std.builtin.int import (
    Indexer,
    Intable,
    IntableRaising,
    index,
)
from std.builtin.int_literal import IntLiteral
from std.builtin.len import Sized, SizedRaising, len
from std.math.math import (
    Absable,
    Roundable,
    abs,
    divmod,
    max,
    min,
    pow,
    round,
)
from std.builtin.none import NoneType
from std.builtin.range import range
from std.builtin.rebind import rebind, rebind_var
from std.builtin.reversed import ReversibleRange, reversed
from std.builtin.simd_length import SIMDLength
from std.simd import (
    SIMD,
    BFloat16,
    Byte,
    Float4_e2m1fn,
    Float8_e4m3fn,
    Float8_e4m3fnuz,
    Float8_e5m2,
    Float8_e5m2fnuz,
    Float8_e8m0fnu,
    Float16,
    Float32,
    Float64,
    Int,
    Int8,
    Int16,
    Int32,
    Int64,
    Int128,
    Int256,
    Scalar,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    UInt128,
    UInt256,
    UInt,
)
from std.builtin.sort import partition, sort
from std.builtin.string_literal import StringLiteral
from std.builtin.swap import swap
from std.builtin.tuple import Tuple
from std.builtin.type_aliases import Never
from std.builtin.value import (
    Defaultable,
    materialize,
    RegisterPassable,
    TrivialRegisterPassable,
)
from std.builtin.variadics import (
    TypeList,
    ParameterList,
    VariadicList,
    VariadicPack,
)
from std.documentation import doc_hidden
from std.iter import (
    Iterable,
    IterableOwned,
    Iterator,
    StopIteration,
    enumerate,
    filter,
    iter,
    map,
    next,
    zip,
)
from std.memory import (
    alloc as _alloc,
    AddressSpace,
    ImmOpaquePointer as _ImmOpaquePointer,
    MutOpaquePointer as _MutOpaquePointer,
    OpaquePointer as _OpaquePointer,
    OptionalImmPointer,
    OptionalMutPointer,
    OptionalPointer,
    ImmPointer,
    MutPointer,
    Pointer,
)
from std.origin import (
    AnyOrigin,
    ImmAnyOrigin,
    ImmutAnyOrigin,
    ImmOrigin,
    MutAnyOrigin,
    MutOrigin,
    Origin,
    OriginSet,
    ImmStaticOrigin,
    UntrackedOrigin,
    ImmUntrackedOrigin,
    MutUntrackedOrigin,
    UnsafeUntrackedOrigin,
    ImmUnsafeUntrackedOrigin,
    MutUnsafeUntrackedOrigin,
    UnsafeAnyOrigin,
    MutUnsafeAnyOrigin,
    ImmUnsafeAnyOrigin,
)
from std.reflection import reflect
from std.traits import (
    AnyType,
    Copyable,
    Deinitable,
    ImplicitlyCopyable,
    Movable,
)
from std.traits.deinitable import deinit

# These names left the prelude. The aliases keep code that relied on the
# prelude compiling, with a warning that says where to import from.
# TODO: Remove these aliases after the next stable release.


@deprecated(
    "`OpaquePointer` is no longer in the prelude; import it from `std.memory`."
)
comptime OpaquePointer = _OpaquePointer
"""Deprecated: import `OpaquePointer` from `std.memory`."""


@deprecated(
    "`MutOpaquePointer` is no longer in the prelude; import it from"
    " `std.memory`."
)
comptime MutOpaquePointer = _MutOpaquePointer
"""Deprecated: import `MutOpaquePointer` from `std.memory`."""


@deprecated(
    "`ImmOpaquePointer` is no longer in the prelude; import it from"
    " `std.memory`."
)
comptime ImmOpaquePointer = _ImmOpaquePointer
"""Deprecated: import `ImmOpaquePointer` from `std.memory`."""


@deprecated("`alloc` is no longer in the prelude; import it from `std.memory`.")
comptime alloc = _alloc
"""Deprecated: import `alloc` from `std.memory`."""
