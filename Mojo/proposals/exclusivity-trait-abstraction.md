# Making exclusivity checking compositional across traits

Author: Chris Lattner

Status: Draft.

Date: November 28, 2026.

**TL;DR:** This proposal preserves exclusivity obligations when traits and
generic types hide the origins a value carries. It applies checked nested-origin
contracts to those hidden origins and to foundational traits such as `Movable`.

## Introduction

Exclusivity checking lets a function reason locally about its memory accesses.
Two immutable accesses may overlap, but a mutable access cannot overlap another
access to the same storage during the call. For example, a function that takes
two `mut` arguments can assume they refer to disjoint storage. The caller
establishes that guarantee from the function's signature, without inspecting its
body.

This proposal builds on
[Refining function access sets in Mojo](origin-access-refinement.md). It takes
access contracts as given and asks what happens when an abstract type hides the
origins those contracts govern. A trait can expose some origins through
associated comptimes while leaving others unnamed. In either case, callers must
still establish the exclusivity guarantees that concrete implementations rely
on.

## Motivation

Ignoring origins carried by abstract types lets a generic call violate the
exclusivity guarantees that a concrete implementation relies on.

Consider the following trait:

```mojo
trait IndirectAccess:
    def access(self, mut x: Int):
        ...

    def forward[U: IndirectAccess](self, other: U):
        ...
```

A concrete implementation of this trait might contain a mutable pointer:

```mojo
@fieldwise_init
struct IntRef[o: MutOrigin](IndirectAccess):
    var ptr: Pointer[Int, Self.o]

    def access(self, mut x: Int):
        swap(self.ptr[], x)

    def forward[U: IndirectAccess](self, other: U):
        other.access(self.ptr[])
```

The implementation of `access` relies on an ordinary exclusivity guarantee: its
caller must establish that the mutable origin carried by `self` does not overlap
with the mutable argument `x`.

However, the following generic function currently compiles:

```mojo
def duplicate[T: IndirectAccess](a: T):
    a.forward(a)
```

We can invoke it with:

```mojo
var x = 42
var p = IntRef(Pointer(to=x))
duplicate(p)
```

Consider the sequence of calls:

1. The call to `duplicate(p)` provides one mutable nested origin.

2. The call to `a.forward(a)` provides two accesses to that same nested origin.
   The conflict is missed because the nested origin is erased by abstraction of
   `T`.

3. The call to `other.access(self.ptr[])` similarly conceals a conflict between
   the nested origin of `U` and an explicit mutable argument.

4. The concrete implementation of `access` invokes `swap` on two references to
   the same storage.

The concrete implementation of `access` is not the problem. It is a perfectly
reasonable implementation when invoked with the appropriate exclusivity
guarantees.

The problem is that generic abstraction allows its callers to bypass their
responsibility for establishing those guarantees.

### Design direction

The fundamental principle of this proposal is that **type abstraction may hide
the identities of origins, but it must not erase the exclusivity obligations
associated with accessing them.**

Applying [checked nested-origin contracts][nested-contracts] to abstract types
keeps that rule practical. For example, `List.append()` needs to move values
of type `T` without accessing the storage those values might reference, even
when the list cannot name the origins carried by `T`.

[nested-contracts]: origin-access-refinement.md#checked-nested-origin-contracts

## Detailed design

### Witness-rooted origins

Mojo's origin model allows generic code to reason about origins whose concrete
identities are supplied by callers. Trait-associated values introduce another
way to abstract the identity of an origin.

Consider a trait describing a mutable pointer-like abstraction:

```mojo
trait MutableDereferenceable:
    comptime pointee_origin: MutOrigin

    def __getitem__(self) -> ref[Self.pointee_origin] Int:
        ...
```

A concrete implementation can expose one of its nested origins through the
associated value:

```mojo
@fieldwise_init
struct IntRef[o: MutOrigin](MutableDereferenceable):
    comptime pointee_origin = Self.o

    var ptr: Pointer[Int, Self.o]

    def __getitem__(self) -> ref[Self.o] Int:
        return self.ptr[]
```

This allows generic code to obtain a mutable reference without knowing the
concrete identity of its origin:

```mojo
def increment[T: MutableDereferenceable](a: T):
    a[] += 1
```

We refer to an origin such as `T.pointee_origin` as a **witness-rooted origin**.

The origin is individually identifiable during generic checking, but its
concrete identity is supplied by a trait witness.

#### Overlap analysis

Two distinct witness-rooted origins are not necessarily disjoint.

For example:

```mojo
def exchange[T: MutableDereferenceable](a: T, b: T):
    swap(a[], b[])  # Error.
```

The two references have exactly the same symbolic origin, `T.pointee_origin`.
The associated value is a property of the type, not of individual instances of
the type.

Using distinct type parameters does not independently establish disjointness
either:

```mojo
def exchange[
    T: MutableDereferenceable,
    U: MutableDereferenceable,
](a: T, b: U):
    swap(a[], b[])
```

The origins `T.pointee_origin` and `U.pointee_origin` may resolve to the same
concrete origin. Origin overlap analysis cannot conclude that they are disjoint
simply because they are represented by different witness expressions.

Whether this call can be accepted depends on whether some other guarantee
establishes compatibility, as discussed below.

However, witness-rooted origins should not be treated as unrestricted aliasing
wildcards. An origin determined by a type parameter of a function cannot refer
to a local variable introduced within that function.

Consequently, the following function should be valid:

```mojo
def exchange_with_local[T: MutableDereferenceable](a: T):
    var tmp = 42
    swap(a[], tmp)  # OK.
```

The storage of `tmp` is necessarily disjoint from the storage described by
`T.pointee_origin`.

We therefore propose the following conservative overlap rules for witness-rooted
origins derived from incoming type parameters:

| Other origin                             | Relationship            |
|------------------------------------------|-------------------------|
| The same witness-rooted origin           | Overlapping             |
| A different witness-rooted origin        | Potentially overlapping |
| An incoming argument or origin parameter | Potentially overlapping |
| An origin rooted in fresh local storage  | Disjoint                |

These rules describe what origin analysis can establish independently of the
exclusivity guarantees provided by the enclosing function's caller.

The freshness rule only applies to origins determined before entering the
function. An associated origin of a type constructed within the function may
depend on a local origin.

We do not propose additional type-based disambiguation of witness-rooted origins
at this time.

### Potentially erased nested origins

Witness-rooted origins are abstract but individually identifiable. Generic types
introduce another form of abstraction: they may carry origins whose existence is
not apparent from the type's trait constraints.

Consider:

```mojo
def example[T: AnyType](value: T):
    ...
```

The concrete type substituted for `T` could be an `Int`, a pointer, a span, or a
more complicated type carrying several origins.

During generic checking, the compiler does not necessarily know whether `T`
carries nested origins, how many it carries, their identities, or their
mutability.

We refer to these as **potentially erased nested origins**.

Erasing an origin through type abstraction does not itself make a program
unsafe. For example, `AnyType` does not provide any operations that allow
generic code to dereference a pointer contained in a value of type `T`.

The problem arises when a trait requirement or another generic operation
provides a means of exercising those origins.

We want to distinguish carrying an access capability from exercising it, while
ensuring that exercising it remains subject to exclusivity checking.

#### Representing nested-origin collections

Conceptually, we introduce the notion of a collection of nested origins
associated with a type:

```text
NestedOrigins(T)
```

This is not a proposed source-language expression. It is a way to describe the
information the compiler needs to preserve during generic checking.

For a concrete type, the collection is determined by the existing rules for
discovering nested origins.

For an abstract type, the collection may be opaque. It represents the nested
origins of the eventual concrete type without requiring the compiler to
enumerate them.

Nested-origin discovery must compose through types. For example, `List[T]`
carries the nested origins associated with `T`, even when `T` is abstract.

Wrapping a value in another type must not erase its nested origins. Similarly,
copying or moving a value does not introduce fresh nested origins.

An opaque nested-origin collection:

- May be empty.

- May contain multiple origins of differing mutability.

- May overlap with other incoming origins or nested-origin collections.

- Cannot overlap with fresh local roots if it is determined by an incoming type
  parameter.

Unlike an ordinary origin, the collection describes potentially many origins. We
must preserve this distinction during exclusivity checking.

#### Default access behavior

Passing an argument of an abstract type contributes potential accesses to its
nested origins, just as passing a concrete origin-bearing type does today.

The default access to each constituent origin is determined by that origin's
mutability.

For example:

```mojo
def read_two[T: AnyType](a: T, b: T):
    pass

def duplicate[T: AnyType](a: T):
    read_two(a, a)  # Error.
```

Under the proposed model, the call to `read_two` contributes two potentially
conflicting accesses to the nested origins of `T`.

The compiler cannot establish that these collections are empty or that all their
constituent origins are immutable. It must therefore conservatively reject the
call.

This is intentionally conservative. The implementation of `read_two` does not
actually access any nested origins, but its signature does not establish this
property.

#### Applying nested-origin contracts to opaque collections

The [nested-origin mode][nested-contracts] applies to opaque collections as
well as individually identifiable origins. If `read_two()` declares
`accesses(nested_origins=.read_none)`, the call `read_two(a, a)` contributes no
nested accesses and is valid without knowing `T`. With `.read_only`, both
arguments may read through the same collection, but those reads can still
conflict with an overlapping write.

Copying or moving a value, or projecting a reference from it, does not drop
the restriction. For example, a trait method can return a reference rooted
in a restricted collection without accessing its referent. Dereferencing the
result still exercises the original capability.

### Preserving incoming exclusivity guarantees

Conservatively accounting for potentially erased nested origins is necessary,
but it is not sufficient for a practical generic programming model.

Consider:

```mojo
def forward[
    T: IndirectAccess,
    U: IndirectAccess,
](a: T, b: U):
    a.forward(b)
```

The nested origins of `T` and `U` are abstract, so ordinary origin overlap
analysis cannot establish that they are disjoint.

However, the caller of `forward` was already responsible for establishing
compatibility between these nested-origin accesses.

The implementation should be able to reuse that guarantee when forwarding the
arguments to another function.

Contrast this with:

```mojo
def duplicate[T: IndirectAccess](a: T):
    a.forward(a)  # Error.
```

The caller of `duplicate` established the validity of one collection of
nested-origin accesses. It did not establish that two accesses to that
collection would be compatible.

This distinction is fundamental to compositional exclusivity checking.

#### Incoming access groups

We can describe this model conceptually in terms of **incoming access groups**.

An incoming access group represents a portion of the access contract that the
caller has established. It may describe an individually identifiable origin or a
collection of nested origins.

For example, the signature of:

```mojo
def forward[T: IndirectAccess, U: IndirectAccess](a: T, b: U):
    ...
```

introduces the following conceptual groups:

| Group | Origins                                | Access mode |
|-------|----------------------------------------|-------------|
| A     | Storage of `a`                         | Immutable   |
| B     | `NestedOrigins(T)` associated with `a` | Default     |
| C     | Storage of `b`                         | Immutable   |
| D     | `NestedOrigins(U)` associated with `b` | Default     |

The caller must establish compatibility between these accesses, including any
checks required by their concrete expansion.

The implementation can reuse the compatibility guarantees established between
groups B and D when invoking `a.forward(b)`.

Importantly, the groups have identities independent of the origins they
describe. Two independently checked incoming accesses must not be conflated
merely because their types or origin expressions are identical.

Conversely, duplicating one incoming access must not manufacture a second
independently checked access.

An incoming access group is not a linear or consumable value. A function may
exercise it repeatedly in sequential operations.

#### Compatibility is not disjointness

The caller establishes compatibility according to the modes of the incoming
accesses.

For example, two incoming nested-origin collections may overlap if the accesses
to their overlapping constituent origins are immutable.

Consequently, the compiler cannot replace a compatibility guarantee with an
unconditional disjointness assumption.

An incoming compatibility guarantee may be reused when the accesses being
checked are covered by the corresponding incoming groups, and their modes do not
exceed those established by the caller.

Narrowing an access preserves compatibility. Strengthening an access does not
necessarily preserve it.

#### Forwarding and subdividing accesses

Consider again the call:

```mojo
a.forward(a)
```

Both nested-origin accesses are derived from the same incoming access group.
There is no independently established compatibility guarantee between them.

The compiler must therefore prove their compatibility through other means, which
it cannot do in this example.

However, subdividing an incoming access is allowed when ordinary origin analysis
establishes that the resulting accesses are compatible.

For example:

```mojo
def exchange_fields(mut value: Pair):
    swap(value.first, value.second)  # OK.
```

Similarly, two immutable accesses derived from the same incoming group are
compatible.

The model must also preserve the distinction between forwarding an opaque
collection and subdividing it.

Forwarding an entire collection with an equivalent or narrower contract can
reuse the checks established by the caller for that collection. Extracting
multiple origins from the collection and exercising them independently may
require additional checks.

In particular, mere membership in the same opaque collection does not establish
that two origins are disjoint.

#### Fresh storage

An incoming nested-origin collection is disjoint from roots introduced within
the function.

This allows generic code to combine accesses to incoming nested origins with
accesses to fresh local storage.

However, moving an incoming value into a local variable only introduces fresh
storage for the value itself. It does not introduce fresh nested origins.

The same principle applies when storing the value in a locally constructed
aggregate or container.

#### Summary

When checking two potentially conflicting accesses within a function, the
compiler may establish compatibility through:

- Ordinary origin overlap analysis.

- Compatible access modes.

- Freshness of local storage.

- Compatibility guarantees established between incoming access groups.

If none of these mechanisms establishes compatibility, the operation is
rejected.

Incoming access groups describe the semantics we want to preserve. They do not
prescribe a particular compiler representation.

### Relating witness-rooted origins to nested-origin collections

Witness-rooted origins can expose origins that would otherwise be erased by type
abstraction.

For example, `IntRef.pointee_origin` exposes the origin parameter of `IntRef`.

When checking generic code constrained by `MutableDereferenceable`, the compiler
should understand that accesses through `T.pointee_origin` are covered by the
nested origins associated with `T`.

This relationship is necessary for both directions of access checking:

- Restricting accesses to the nested origins of `T` must also restrict accesses
  through `T.pointee_origin`.

- Establishing compatibility for the nested origins of `T` should allow
  compatible accesses through `T.pointee_origin`.

We propose that an origin-valued associated value used to expose a nested access
capability must be covered by the concrete type's nested-origin collection.

This is a requirement on the trait conformance. In the `IntRef` example, it
follows directly from the definition:

```mojo
comptime pointee_origin = Self.o
```

The associated value exposes an existing nested origin rather than introducing
an independent origin.

More generally, the conformance checker must establish coverage using the
existing origin model, including appropriate mutability.

An associated value must not introduce an access capability that is absent from
the access contract seen by generic callers.

With this relationship established, consider:

```mojo
def exchange[
    T: MutableDereferenceable,
    U: MutableDereferenceable,
](a: T, b: U):
    swap(a[], b[])
```

The compiler cannot independently establish that the two witness-rooted origins
are disjoint. However, it can reuse a sufficient compatibility guarantee
established between their corresponding incoming nested-origin collections.

This is not type-based alias disambiguation. It is an application of the
exclusivity guarantees already established by the caller.

If the necessary coverage or compatibility cannot be established, the compiler
conservatively rejects the operation.

We should also continue to reject explicitly conflicting accesses to the same
known mutable witness-rooted origin, rather than reasoning from contradictory
incoming assumptions.

### Trait requirements and conformance checking

Conformance uses the existing access-contract convertibility rules. After
substitution, the requirement's access set, including its opaque collections,
must cover the implementation's accesses. An implementation can promise less
access, but it cannot impose stronger exclusivity preconditions.

Generic calls use the trait requirement's contract, including any associated
mode it exposes. A generic `.read_none` body cannot call a requirement that
permits access through its restricted collection just because some conformances
do not use that access. A concrete call can use the more precise contract of
the selected implementation.

## Applying the design

### Movable

The most important initial application of this design is the move initializer
required by `Movable`.

We propose strengthening its contract to prohibit all nested-origin accesses:

```mojo
trait Movable:
    def __init__(
        out self, *, deinit move: Self
    ) accesses(nested_origins=.read_none):
        ...
```

Moving a value should manipulate the value itself without accessing memory
through origins carried by that value.

For example, the following move initializer satisfies the requirement:

```mojo
struct IntRef[o: MutOrigin](Movable):
    var ptr: Pointer[Int, Self.o]

    def __init__(
        out self, *, deinit move: Self
    ) accesses(nested_origins=.read_none):
        self.ptr = move.ptr^
```

However, a move initializer that also modifies the pointee does not:

```mojo
    def __init__(
        out self, *, deinit move: Self
    ) accesses(nested_origins=.read_none):
        move.ptr[] += 1  # Error.
        self.ptr = move.ptr^
```

This is an intentional restriction on the semantics of `Movable`.

Note that the restriction does not prohibit manipulating storage owned by the
value. Owned interior storage and storage accessed through nested origins are
distinct.

Synthesized move initializers satisfy the requirement compositionally when the
operations used to move their fields satisfy it.

The original `accesses` proposal discusses establishing an immutable
nested-origin contract on `Movable`. We propose the stronger `.read_none` mode
because moving a value should not require reading through its borrowed origins
either.

This distinction allows moving an origin-bearing value even when another
operation requires mutable access to the storage it references.

### Equatable

We propose that the equality requirement of `Equatable` permit only immutable
accesses through nested origins:

```mojo
trait Equatable:
    def __eq__(self, rhs: Self) -> Bool accesses(nested_origins=.read_only):
        ...
```

Unlike moving a value, comparing values may reasonably require inspecting memory
through their nested origins.

For example, a type representing a borrowed sequence may implement equality by
comparing its elements.

The immutable contract supports this behavior while allowing generic equality to
work with types carrying overlapping mutable origins:

```mojo
def equal[T: Equatable](
    a: T, b: T
) -> Bool accesses(nested_origins=.read_only):
    return a == b
```

A concrete implementation that compares pointer identities rather than pointee
values may provide the stronger `.read_none` guarantee.

### List.append

With the proposed contract on `Movable`, `List.append` can similarly declare:

```mojo
struct List[T: Movable]:

    def append(
        mut self, var value: Self.T
    ) accesses(nested_origins=.read_none):
        ...
```

This contract permits the function to manipulate the list object, change its
owned allocation, and move values of type `T` into or within that allocation.

It prohibits accessing memory through the nested origins carried by those
values.

The `Movable` requirement establishes exactly the guarantee needed to perform
these operations without exercising the nested origins of `T`.

The internal storage and reallocation operations used by `append` must
themselves provide appropriate access contracts. With these contracts in place,
the compiler can verify `append` without knowing the concrete element type and
without relying on an unsafe decorator.

This same reasoning applies to other generic containers and value-manipulation
operations.

### Other foundational traits

We should consider similar restrictions on the operations provided by other
foundational traits.

| Trait                | Candidate nested-origin contract |
|----------------------|----------------------------------|
| `Movable`            | None                             |
| `ImplicitlyCopyable` | None                             |
| `Copyable`           | None or immutable                |
| `Equatable`          | Immutable                        |
| `Comparable`         | Immutable                        |
| `Hashable`           | Immutable                        |

The proposed changes to `Movable` and `Equatable` are the primary examples
motivating this design. The other traits should be evaluated individually.

An access restriction concerns memory accessed through nested origins. It is not
a general restriction on unrelated effects such as allocation or I/O.

## Closing the soundness hole

We can now revisit the original `IndirectAccess` example.

The trait and its concrete implementation can keep their default contracts.
In `forward()`, the incoming contract establishes compatibility between the
nested accesses of `self` and `other`. The implementation reuses that
guarantee when it passes the pointee of `self` to `other.access()`.

The compiler rejects `a.forward(a)` in `duplicate()`: it needs compatibility
between two potentially conflicting accesses to a collection for which
`duplicate()` received only one incoming access. Declaring `duplicate()`
`.read_none` does not help because `forward()` still permits nested accesses.
Changing the trait requirement to `.read_none` would in turn reject the
original implementation, which accesses the pointee.

## Compiler implementation

The compiler can reuse `FnOriginMetadataAttr` and its checked nested-origin
mode. It needs to extend the analysis behind that contract:

- Extend origin overlap analysis to conservatively handle witness-rooted
  origins.

- Extend nested-origin discovery to preserve potentially erased nested-origin
  collections through abstract and composite types.

- Preserve and reuse the compatibility guarantees established by incoming access
  contracts.

- Check coverage of witness-rooted origins by nested-origin collections.

- Extend access-contract verification and function convertibility to account for
  opaque collections.

- Update foundational traits and standard-library operations to use checked
  nested-origin access contracts.

These checks should continue to operate before generic elaboration.

In particular, an opaque collection is a symbolic representation of the accesses
that will exist after type substitution. It is not a replacement for those
accesses with a single arbitrary origin.

When the compiler has more precise type information, the collection must expand
according to the existing concrete nested-origin rules. This includes retaining
distinct access obligations rather than merging them merely because they
overlap.

### Soundness invariant

The intended soundness argument follows from three properties:

1. **Call checking:** Every call establishes compatibility between the accesses
   permitted by the callee's declared contract.

2. **Implementation checking:** Every access performed by an implementation is
   covered by its declared contract. Calls made by the implementation must
   establish their own compatibility, potentially reusing guarantees provided by
   the enclosing caller.

3. **Interface substitution:** Substituting a concrete type or function
   implementation for an abstract interface must not introduce an access
   obligation absent from that interface.

The implementation must preserve these properties across type substitution and
origin abstraction.

In particular, it must not assume that distinct opaque collections are disjoint,
manufacture additional compatibility guarantees when values are copied, or allow
witness-rooted origins to bypass access restrictions.

### Diagnostics

Diagnostics should explain when a conflict involves potentially erased nested
origins rather than an ordinary known-origin conflict.

For example:

```mojo
def duplicate[T: IndirectAccess](a: T):
    a.forward(a)
```

A diagnostic might say:

```text
error: potentially conflicting nested-origin accesses in call to 'forward'
note: the 'self' and 'other' arguments may access the same mutable
      origins carried by the abstract type 'T'
note: the requirement 'IndirectAccess.forward' does not restrict
      accesses to nested origins
```

Diagnostics for violations of access contracts should identify the operation and
the restricting declaration.

We should avoid mechanically suggesting that users add `.read_none`
to functions with exclusivity diagnostics. The annotation represents a semantic
guarantee that the implementation must actually satisfy.

## Alternatives considered

### Restricting concrete trait implementations

Instead of preserving potentially erased nested-origin accesses, we could
restrict concrete trait implementations so that they cannot rely on exclusivity
involving origins erased by their trait interfaces.

For example, we could reject the implementation of `IndirectAccess.access` that
exchanges a pointee with its mutable argument.

This would address the soundness problem by weakening the guarantees available
to concrete implementations.

However, it unnecessarily restricts the kinds of abstractions that traits can
express. The implementation of `IndirectAccess.access` is reasonable when called
with the appropriate exclusivity guarantees.

We prefer to preserve those guarantees through abstraction and require callers
to establish them.

### Conservatism without access refinement

We could preserve potentially erased nested-origin accesses without providing a
way to refine them.

This would address the soundness hole, but would introduce unnecessary conflicts
into common generic programming patterns.

Moving values, comparing pointers, and appending values to containers would
encounter conflicts even when their implementations never exercise the nested
origins involved.

Applying the existing nested-origin modes to opaque collections makes the
conservative model practical.

### Inferring contracts or checking after elaboration

We could analyze function implementations to discover their accesses or defer
exclusivity checking until generic elaboration reveals concrete types.

Neither approach preserves the existing model of checking generic
implementations against declared interfaces.

A function's access contract should be determined by its signature. The compiler
verifies that the implementation satisfies that contract rather than discovering
the contract for callers.

## Compatibility and staging

This proposal introduces source-visible changes to exclusivity checking.

Some currently accepted generic code will be rejected because potentially erased
nested origins are no longer ignored.

In many cases, the appropriate migration will be to declare a narrower access
contract and verify that the operations used by the function satisfy that
contract.

Changes to foundational traits are also source-visible. For example, a move
initializer that accesses memory through nested origins will no longer satisfy
`Movable`.

We should stage the compiler and standard-library changes together so that
common generic programming patterns remain practical as the more conservative
checking rules are introduced.

The existing decorator:

```mojo
@__unsafe_nested_origins_read_only
```

should ultimately be eliminated.

Depending on the actual requirements of a function, it may be replaced with
`accesses(nested_origins=.read_none)` or
`accesses(nested_origins=.read_only)`, or a more precise origin-specific
refinement.

In particular, replacing the unsafe decorator requires verifying the
implementation against the replacement contract. It is not sufficient to
mechanically replace one unchecked assertion with another.

## Future directions

This proposal deliberately focuses on establishing a conservative and
compositional foundation for exclusivity checking.

We may eventually want more selective ways to quantify over nested origins. For
example, it may be useful to restrict the nested origins of one argument or type
parameter rather than those of an entire function. There is no proposed
syntax for these selective refinements here.

More precise disambiguation of witness-rooted origins, explicit disjointness
constraints, and dependency on complete access sets are also natural extensions
of this model. The implemented parametric mode covers nested origins only.

We defer these extensions, along with additional interactions involving trait
downcasts, until the core design is established.

## Summary

Mojo's exclusivity guarantees depend on a contract between callers and callees.
Generic abstraction must preserve that contract even when it conceals the
identities of origins carried by values.

This proposal extends exclusivity checking to conservatively account for
witness-rooted origins and potentially erased nested origins.

It applies checked nested-origin contracts to opaque collections, so generic
functions and trait requirements can distinguish manipulating values from
exercising the access capabilities those values carry.

Finally, it allows generic implementations to reuse exclusivity guarantees
established by their callers without manufacturing additional guarantees when
access capabilities are duplicated or abstracted.

Together, these changes address the existing trait-related exclusivity soundness
hole, eliminate ad hoc nested-origin decorators, and provide a principled
foundation for generic programming with origin-bearing types.
