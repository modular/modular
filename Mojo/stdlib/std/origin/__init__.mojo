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
"""Defines Mojo's origin types.

An origin is a compile-time value that names the variable a reference
borrows from, and whether that reference permits mutation. The compiler uses
origins to check that a reference never outlives the value it points to,
enforce mutable exclusivity between references, and destroy values as soon as
their last use.

Most origins are inferred automatically—from `ref` arguments, from parametric
types like `Pointer` and `Span`, or from `origin_of()`. Reach for `Origin` and
its aliases (`ImmOrigin`, `MutOrigin`, `ImmUnsafeUntrackedOrigin`,
`MutUnsafeUntrackedOrigin`, `ImmStaticOrigin`) when an API needs to name an
origin explicitly.

For the full picture, see the
[lifetimes guide](https://mojolang.org/docs/manual/values/lifetimes/).
"""


enum NestedOriginAccess(TrivialRegisterPassable):
    """Describes how a function may access origins embedded in its arguments."""

    # Case indices match the access modes in function origin metadata.
    case unrestricted
    """Allows reads and writes through embedded origins, subject to mutability."""

    case read_only
    """Allows reads but not writes through embedded origins."""

    case read_none
    """Disallows reads and writes through embedded origins."""

    @always_inline("builtin")
    def _mlir_access_mode(self) -> __mlir_type.i32:
        # Project the tag directly so this also works for symbolic modes.
        return __mlir_op.`pop.cast_to_builtin`[_type=__mlir_type.i32](
            __mlir_op.`pop.cast`[
                _type=Int32._mlir_type,
                fastmathFlags=__mlir_attr.`#pop.fmf<fast>`,
            ](self.__enum_storage._mlir_value)
        )


comptime ImmOrigin = Origin[mut=False]
"""Immutable origin reference type."""

comptime MutOrigin = Origin[mut=True]
"""Mutable origin reference type."""

comptime AnyOrigin[*, mut: Bool] = Origin[
    _mlir_origin=__mlir_attr[
        `#lit.any.origin : !lit.origin<`, +mut._mlir_value, `>`
    ],
]()
"""An origin that might access any memory value.

Parameters:
    mut: Whether the origin is mutable.
"""

comptime ImmAnyOrigin = AnyOrigin[mut=False]
"""The immutable origin that might access any memory value."""


comptime MutAnyOrigin = AnyOrigin[mut=True]
"""The mutable origin that might access any memory value."""

comptime UnsafeAnyOrigin[*, mut: Bool] = Origin[
    _mlir_origin=__mlir_attr[
        `#lit.any.origin : !lit.origin<`, +mut._mlir_value, `>`
    ],
]()
"""The universal origin: an unsafe origin that might alias any memory value.

Parameters:
    mut: Whether the origin is mutable.

Because a reference with this origin might alias any live value, it forces the
lifetime checker into its most conservative behavior, defeating the guarantees
the origin system is meant to provide:

- It extends unrelated lifetimes. Every other value in scope is kept alive for
  as long as the reference is live, even values it never points to, effectively
  halting ASAP destruction.
- It hides unused-variable warnings, since the compiler treats every in-scope
  variable as potentially aliased.
- It disables mutable exclusivity checking, since the compiler cannot prove
  which value the reference aliases.

**Safety:** This is a temporary compiler escape hatch from Mojo's early days,
not a capability to reach for. It will never be stabilized and is slated for
deprecation and removal. The `Unsafe` prefix marks every use as a place to
migrate away from; prefer a concrete origin so the compiler can continue to
track lifetimes and exclusivity.
"""

comptime ImmUnsafeAnyOrigin = UnsafeAnyOrigin[mut=False]
"""The immutable universal origin that might alias any memory value.

This is an unsafe escape hatch slated for removal. See `UnsafeAnyOrigin`.
"""

comptime MutUnsafeAnyOrigin = UnsafeAnyOrigin[mut=True]
"""The mutable universal origin that might alias any memory value.

This is an unsafe escape hatch slated for removal. See `UnsafeAnyOrigin`.
"""

comptime UnsafeUntrackedOrigin[*, mut: Bool] = Origin[
    _mlir_origin=__mlir_attr[
        `#lit.origin.union<> : !lit.origin<`,
        +mut._mlir_value,
        `>`,
    ],
]()
"""The empty origin, which keeps no value alive.

Parameters:
    mut: Whether the origin is mutable.

An origin is the set of values that a reference might point into. While the
reference is in use, the compiler keeps every value in that set alive, and
checks mutable exclusivity against them. This origin is the empty set, the
same origin as `origin_of()`. A reference with this origin keeps no value
alive, and the compiler checks nothing about the memory it points to.

Use it for memory that no Mojo value owns, such as memory that a C library
returns, a fixed hardware address, or heap allocated memory.

**Safety:** The compiler can't check that the memory behind a reference with
this origin is still valid. You must make sure that:

- The memory outlives every use of the reference. Mojo destroys a value after
  its last use, and a use through an untracked reference isn't a use of the
  value, so Mojo can destroy the value while the reference is still in use.
- No other reference accesses the memory in a way that conflicts with this
  one, because the compiler can't enforce mutable exclusivity for it.

The `Unsafe` prefix marks each place where your code, not the compiler,
guarantees these things.
"""

comptime ImmUnsafeUntrackedOrigin = UnsafeUntrackedOrigin[mut=False]
"""The immutable empty origin, which keeps no value alive.

See `UnsafeUntrackedOrigin` for why this origin is unsafe.
"""

comptime MutUnsafeUntrackedOrigin = UnsafeUntrackedOrigin[mut=True]
"""The mutable empty origin, which keeps no value alive.

See `UnsafeUntrackedOrigin` for why this origin is unsafe.
"""


@deprecated(use=UnsafeUntrackedOrigin)
comptime UntrackedOrigin[*, mut: Bool] = UnsafeUntrackedOrigin[mut=mut]
"""Deprecated: The former name of `UnsafeUntrackedOrigin`.

Use `UnsafeUntrackedOrigin` instead.

Parameters:
    mut: Whether the origin is mutable.
"""


@deprecated(use=ImmUnsafeUntrackedOrigin)
comptime ImmUntrackedOrigin = ImmUnsafeUntrackedOrigin
"""Deprecated: The former name of `ImmUnsafeUntrackedOrigin`.

Use `ImmUnsafeUntrackedOrigin` instead.
"""


@deprecated(use=MutUnsafeUntrackedOrigin)
comptime MutUntrackedOrigin = MutUnsafeUntrackedOrigin
"""Deprecated: The former name of `MutUnsafeUntrackedOrigin`.

Use `MutUnsafeUntrackedOrigin` instead.
"""

# Static constants are a named subset of the global origin.
comptime ImmStaticOrigin = Origin[
    _mlir_origin=__mlir_attr[
        `#lit.origin.field<`,
        `#lit.static.origin : !lit.origin<false>`,
        `, "__constants__"> : !lit.origin<false>`,
    ]
]()
"""An origin for strings and other always-immutable static constants."""

comptime OriginSet = __mlir_type.`!lit.origin.set`
"""A set of origin parameters."""


comptime _LitOriginTypeOfMut[mut: Bool] = __mlir_type[
    `!lit.origin<`, mut._mlir_value, `>`
]


struct Origin[mut: Bool, _mlir_origin: _LitOriginTypeOfMut[mut], //](
    TrivialRegisterPassable
):
    """This represents a origin reference for a memory value.

    Parameters:
        mut: Whether the origin is mutable.
        _mlir_origin: The raw MLIR origin value.
    """

    # ===-------------------------------------------------------------------===#
    # Life cycle methods
    # ===-------------------------------------------------------------------===#

    @always_inline("builtin")
    def __init__(out self):
        """Constructs an Origin."""
        pass

    @always_inline("builtin")
    @implicit
    def __init__(v: Origin) -> ImmOrigin[_mlir_origin=v._mlir_origin]:
        """Implicitly convert an origin to an immutable one.

        Args:
            v: The origin to convert.
        """
        return {}

    @always_inline("builtin")
    @staticmethod
    def unsafe_mut_cast[
        dest_mut: Bool
    ]() -> Origin[
        _mlir_origin=__mlir_attr[
            `#lit.origin.mutcast<`,
            Self._mlir_origin,
            `> : !lit.origin<`,
            dest_mut._mlir_value,
            `>`,
        ]
    ]:
        """Casts this origin to a different mutability, potentially introducing
        more mutability, which is an unsafe operation.

        Parameters:
            dest_mut: The desired mutability of the resulting origin.

        Returns:
            The same origin but with a new specified mutability.
        """
        return {}

    comptime equals[rhs: Origin]: Bool = __mlir_attr[
        `#lit.origin.eq<`,
        Self._mlir_origin,
        `, `,
        rhs._mlir_origin,
        `> : i1`,
    ]
    """Is true if self is equal to rhs.  This predicate can only be
    used in 'where' clauses and other expressions evaluated at parse time.
    It may not be used in 'comptime if' and similar expressions.

    Parameters:
        rhs: The other origin to compare to.
    """

    comptime contains[element: Origin]: Bool = Self.equals[
        origin_of(Self._mlir_origin, element._mlir_origin)
    ]
    """Is true if self is a superset of element.  This predicate can
    only be used in 'where' clauses and other expressions evaluated at parse
    time. It may not be used in 'comptime if' and similar expressions.

    Parameters:
        element: The origin to check if it is a subset of Self.
    """

    comptime _get_element[index: Int] = Origin[
        _mlir_origin=__mlir_attr[
            `#lit.origin.element<`,
            Self._mlir_origin,
            `, `,
            index.__mlir_index__(),
            `> : `,
            type_of(Self._mlir_origin),
        ]
    ]()
    """Returns an indexed element sub-origin of this origin.

    Element origins distinguish direct elements of inline aggregates such as
    tuples and variadic packs.

    Parameters:
        index: The compile-time element index.
    """

    comptime _get_owned_interior[name: StringLiteral] = Origin[
        _mlir_origin=__mlir_attr[
            `#lit.interior.origin<`,
            Self._mlir_origin,
            `, `,
            name.value,
            `> : `,
            type_of(Self._mlir_origin),
        ]
    ]()
    """Returns an interior sub-origin of this origin.

    Interior origins are an experimental feature that name storage that is owned
    by a container, usually reached through a pointer indirection or inlined
    into it. The base origin governs invalidation of the interior origin.

    Parameters:
        name: A compile-time string that identifies the interior object in
            diagnostics and invalidation tracking.
    """

    comptime _subtree = Origin[
        _mlir_origin=__mlir_attr[
            `#lit.origin.subtree<`,
            Self._mlir_origin,
            `> : `,
            type_of(Self._mlir_origin),
        ]
    ]()
    """Returns a subtree view over this origin and every origin derived from
    it.

    A subtree origin is an experimental feature that does not name one
    specific storage location. Instead, it represents a reference that could
    point to storage governed by this origin itself, or by any origin formed
    by applying field, element, or interior origin projections beneath it.
    This lets an API abstract over the precise interior region being referenced
    while still preserving ownership and invalidation semantics.
    """
