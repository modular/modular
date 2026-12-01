# Exclusivity checking in Mojo

Author: Chris Lattner

Status: Draft.

Date: November 28, 2026.

**TL;DR:** Exclusivity checking is a fundamental part of Mojo's memory safety
and value semantics model. This document explains how exclusivity checking
works, how it interacts with origins and argument conventions, and how nested
origins complicate the model. It identifies several limitations in the current
design, including a soundness hole involving origins erased through type
abstraction.

## Introduction

Mojo combines the predictability of value semantics with the performance and
flexibility of reference semantics. These goals are sometimes in tension:
references allow multiple parts of a program to access the same memory, which
can make it difficult to reason about how a function behaves.

Consider a simple function that appends a string to another string twice:

```mojo
def append_twice(mut a: String, b: String):
    a += b
    a += b
```

Given the following call, the behavior is straightforward:

```mojo
var a = String("x")
var b = String("y")
append_twice(a, b)
# a is now "xyy".
```

However, what should happen if we pass the same string to both arguments?

```mojo
var a = String("x")
append_twice(a, a)
```

One interpretation is that this should produce `"xxx"`. However, if both
arguments reference the same storage, the first append changes the value of `b`
as well as `a`, and the second append may produce `"xxxx"` instead.

More fundamentally, the implementation of string concatenation may rely on the
assumption that its input and output do not overlap. Violating that assumption
can lead to correctness problems considerably more serious than an unexpected
string.

Mojo rejects the call. The mutable access provided through `a` conflicts with
the immutable access provided through `b`.

This is an example of **exclusivity checking**.

Exclusivity checking is important for several reasons:

- It makes programs easier to understand by preventing unexpected interactions
  between arguments.

- It allows function implementations to reason locally about memory accesses
  without defensively handling arbitrary aliasing.

- It establishes invariants that implementations of fundamental data structures
  and algorithms can rely upon.

- It provides opportunities for compiler optimizations based on the absence of
  conflicting accesses.

Exclusivity checking is distinct from ownership and lifetime checking. A program
may have valid references to initialized objects and still violate exclusivity
by accessing those objects in conflicting ways.

This document describes the exclusivity model independently of lifetime
checking, interior-origin invalidation, and destructor insertion. Those topics
are discussed in the [origin design document](origin-design.md) and are outside
the scope of this document.

## The basics of exclusivity checking

### Immutable and mutable accesses

The basic rule of exclusivity checking is simple:

> Multiple accesses to the same storage are permitted if they are all immutable.
> A mutable access requires exclusive access to the storage it describes.

For example, a function can accept two immutable arguments:

```mojo
def compare(a: String, b: String) -> Bool:
    return a == b
```

It is perfectly reasonable to pass the same value to both arguments:

```mojo
var s = String("hello")
compare(s, s)  # OK.
```

Neither argument permits mutation, so there is no possibility of one access
interfering with the other.

In contrast, consider:

```mojo
def exchange(mut a: String, mut b: String):
    swap(a, b)
```

Passing two different variables is valid:

```mojo
var a = String("hello")
var b = String("world")
exchange(a, b)  # OK.
```

Passing the same variable twice is not:

```mojo
exchange(a, a)  # Error.
```

The two arguments would provide conflicting mutable accesses to the same
storage.

Likewise, a mutable access conflicts with an overlapping immutable access:

```mojo
def update(mut a: String, b: String):
    a += b

update(a, a)  # Error.
```

We can summarize these rules in a compatibility matrix:

| Overlapping accesses | Immutable  | Mutable  |
|----------------------|------------|----------|
| Immutable            | Compatible | Conflict |
| Mutable              | Conflict   | Conflict |

Note that this matrix only applies to accesses to overlapping storage. Two
mutable accesses to independent objects are perfectly valid.

Exclusivity checking therefore involves two independent questions:

1. Can two accesses overlap?

2. If they overlap, are their access modes compatible?

Much of the complexity of exclusivity checking comes from answering the first
question.

### Exclusivity applies to accesses, not the existence of references

It is important to distinguish a reference from an access to memory through that
reference.

Mojo allows multiple mutable references to the same storage to exist:

```mojo
var x = 42

ref a = x
ref b = x
```

We can exercise those references sequentially:

```mojo
a += 1
b += 1
```

There is no inherent problem here. Both references describe the same storage,
but the two mutations occur independently.

However, using them together in an operation that requires two exclusive
accesses is not valid:

```mojo
swap(a, b)  # Error.
```

This distinction is fundamental to Mojo's programming model.

A mutable reference represents a capability to mutate memory. It does not
permanently reserve exclusive access to that memory for the entire lifetime of
the reference.

Instead, exclusivity is established when that capability is exercised in an
operation that requires exclusive access.

In particular, when a function is invoked, the accesses described by its
signature must be compatible for the duration of the call.

This allows programs to maintain several views into the same storage, pass
references around, and manipulate reference-bearing values without necessarily
introducing conflicts.

The existence of a reference and the exercise of its access capability are
separate concepts.

### Argument conventions

Mojo's argument conventions describe how functions receive and operate on
values. They also establish the default direct accesses associated with
arguments.

For example:

```mojo
def example(a: String, mut b: String):
    ...
```

The default argument convention provides immutable access to `a`, whereas the
`mut` convention provides mutable access to `b`.

Other conventions have different implications:

| Convention       | Meaning relevant to exclusivity                         |
|------------------|---------------------------------------------------------|
| Default (`read`) | Provides immutable access to a value                    |
| `mut`            | Provides exclusive mutable access to an existing value  |
| `ref`            | Provides a reference whose mutability may be parametric |
| `var`            | Transfers ownership of a value to the callee            |
| `out`            | Provides storage in which a result is initialized       |
| `deinit`         | Provides access to a value that the callee consumes     |

The details of these conventions are described in the
[Mojo manual](https://mojolang.org/docs/manual/values/ownership/).

For the purposes of this document, the important point is that argument
conventions provide information about the accesses a function may perform.

Ownership conventions require some additional care. For example, passing a value
to a `var` argument may involve making a copy, transferring an existing value,
or constructing a new value. Exclusivity checking must account for the accesses
involved in those operations, rather than simply treating every `var` argument
as a mutable borrow of the caller's original variable.

Similarly, result initialization can introduce accesses to storage supplied by
the calling context.

We primarily use immutable and mutable arguments in this document because they
illustrate the fundamental exclusivity rules without these additional
complications.

### Exclusivity is a property of the interface

Consider the following function:

```mojo
def example(mut a: String, b: String):
    pass
```

Although the implementation does not actually access either argument, the
signature permits a mutable access to `a` and an immutable access to `b`.

Consequently:

```mojo
var s = String("hello")
example(s, s)  # Error.
```

The compiler does not need to inspect the implementation of `example` to make
this determination.

This is intentional. The function may be implemented in another module, its
implementation may change, or the call may occur through a function value or a
trait requirement.

A function's signature describes an upper bound on the accesses it may perform.
It is not a description of the accesses that its current implementation happens
to perform.

This means that exclusivity checking is conservative by design.

The [function access refinement proposal](origin-access-refinement.md)
introduces a way to narrow these default accesses explicitly. We discuss the
motivation for that feature later in this document.

## Origins and exclusivity checking

The examples so far have relied on a relatively simple notion of aliasing: two
arguments either reference the same variable or they do not.

Real programs contain references to struct fields, dynamically allocated
storage, elements of containers, and values returned by other functions. The
compiler needs a way to reason about the storage described by those references.

Mojo uses **origins** for this purpose.

### Root origins

An origin is a symbolic compile-time description of storage, together with
information about its mutability.

Origins are not memory addresses. The compiler can reason about them without
knowing where a value will ultimately be stored at runtime.

For example:

```mojo
var a = 42
var b = 100

ref x = a
ref y = b
ref z = a
```

Conceptually, `x` and `z` have origins derived from `a`, while `y` has an origin
derived from `b`.

The compiler can therefore determine that:

```mojo
swap(x, y)  # OK.
swap(x, z)  # Error.
```

The first call accesses independent storage, while the second call attempts to
establish two mutable accesses to the same origin.

Most origins are created and propagated implicitly by the compiler. When
necessary, a programmer can explicitly name an origin using the `origin_of()`
operator.

For example:

```mojo
origin_of(a)
```

We refer to an origin associated with a variable or another independently
identifiable storage location as a *root origin*.

### Field origins

Treating every reference into a value as having the origin of the entire value
would be unnecessarily conservative.

Consider:

```mojo
@fieldwise_init
struct Pair:
    var first: Int
    var second: Int
```

It is perfectly reasonable to exchange its fields:

```mojo
var p = Pair(1, 2)
swap(p.first, p.second)  # OK.
```

Although both fields belong to the same value, they occupy independent storage.

Mojo's origin model preserves field projections, allowing the compiler to
distinguish the origins of `p.first` and `p.second`.

Conceptually, these origins form a hierarchy:

```text
p
├── p.first
└── p.second
```

The two field origins are disjoint from one another, but each overlaps the
origin of `p` itself.

Consequently:

```mojo
def update_pair(mut p: Pair, mut field: Int):
    ...

update_pair(p, p.first)  # Error.
```

The first argument provides mutable access to the entire pair, which includes
the storage accessed through the second argument.

This illustrates that origin overlap is not simply origin equality. Different
origins may describe overlapping regions of storage.

### Interior origins

Many values own storage that is not physically contained within the value
itself.

For example, a `List` typically owns an allocation containing its elements. The
list object contains information such as a pointer, size, and capacity, while
its elements reside in a separate allocation.

Conceptually:

```text
list
├── list metadata
└── owned allocation
    ├── element 0
    ├── element 1
    └── ...
```

The storage occupied by the list's elements is still part of the storage owned
by the list.

Mojo represents such relationships using *interior origins*. These allow the
compiler to reason about references into indirectly owned storage.

Unlike struct field accesses, indexing into a dynamically sized collection does
not generally provide statically distinguishable origins for individual
elements.

For example:

```mojo
swap(list[i], list[j])
```

Even if the programmer knows that `i` and `j` are different, the origin model
does not generally prove that the two indexing operations produce disjoint
references.

Such accesses are conservatively considered to overlap unless the API exposes a
more precise relationship.

Named interior origins can also allow a type to distinguish independent regions
of indirectly owned storage, in much the same way that field origins distinguish
independent fields.

The detailed rules for interior origins are described in the
[origin design document](origin-design.md).

### Subtree origins

Sometimes a function or interface needs to describe storage within an object
without identifying a particular field or interior origin.

For example, a generic collection interface may return a reference into the
storage owned by a collection, without exposing the collection's concrete
representation.

Subtree origins provide a way to abstract over a region of the origin hierarchy.

A subtree origin can overlap with origins within the subtree it describes. It
must not be treated as a new independent root simply because its symbolic
representation is different.

The significance of subtree origins for this document is that origin abstraction
already exists within Mojo's origin algebra. We do not always need to know the
most precise identity of an origin to reason conservatively about its possible
overlap.

### Origin unions

Sometimes a reference may have one of several possible origins.

For example:

```mojo
def select(
    condition: Bool,
    mut a: Int,
    mut b: Int,
) -> ref[a, b] Int:
    return a if condition else b
```

The returned reference may describe the storage of either argument. Its origin
is a union of the two argument origins.

For exclusivity checking, an access through the returned reference must be
considered potentially overlapping with accesses to either constituent origin.

For example:

```mojo
var x = 1
var y = 2

ref selected = select(condition, x, y)

swap(selected, x)  # Potential conflict.
```

The compiler cannot generally use the runtime value of `condition` to establish
which storage is accessed.

Origin unions are another example of the origin model deliberately describing a
conservative approximation of the storage that a reference may access.

### Special origins

Mojo also has several special origins, including static origins, untracked
origins, and unsafe wildcard origins.

These serve purposes outside the ordinary model of origins derived from tracked
storage.

In particular, unsafe origins can bypass some of the normal guarantees provided
by origin analysis. Code using such escape hatches is responsible for preserving
the necessary invariants.

The discussion in this document concerns the guarantees established by the
ordinary, checked origin model. We do not propose changes to unsafe-origin
semantics here.

### Origin overlap analysis

The preceding examples illustrate that origins form an algebra for reasoning
about possible overlap.

| Relationship                                                  | Overlap                                  |
|---------------------------------------------------------------|------------------------------------------|
| Independent local roots                                       | No                                       |
| An origin and itself                                          | Yes                                      |
| Independent fields of a struct                                | No                                       |
| An aggregate and one of its fields                            | Yes                                      |
| Independent named interior origins                            | No, when established by the origin model |
| Two arbitrary elements sharing a collection's interior origin | Potentially                              |
| A subtree and an origin within that subtree                   | Potentially                              |
| A union and one of its constituents                           | Potentially                              |

The compiler combines this overlap analysis with the access compatibility rules
described earlier.

If two accesses may overlap and either access is mutable, the compiler must
establish that the accesses are compatible through some additional guarantee or
reject the operation.

This is conservative alias analysis: failing to prove that two accesses are
independent is not the same as proving that they access exactly the same memory.

## Exclusivity as a contract between functions

So far, we have primarily discussed exclusivity from the perspective of callers.
However, the most important benefit of exclusivity checking is the guarantees it
establishes for callees.

Consider:

```mojo
def exchange(mut a: String, mut b: String):
    swap(a, b)
```

The compiler does not know which concrete variables will be passed to
`exchange`.

Nevertheless, when checking the implementation of `exchange`, it can establish
that passing `a` and `b` to `swap` is valid.

This is because every caller of `exchange` is required to establish
compatibility between the two mutable accesses.

The implementation of `exchange` can reuse that guarantee.

Now consider:

```mojo
def duplicate(mut a: String):
    exchange(a, a)  # Error.
```

The caller of `duplicate` establishes one exclusive access to `a`. It does not
establish two independent exclusive accesses.

Consequently, the implementation cannot manufacture an additional exclusivity
guarantee simply by passing the same argument twice.

This illustrates the compositional nature of exclusivity checking.

### Incoming exclusivity guarantees

The compiler must distinguish between two independently checked incoming
accesses and two accesses derived from the same incoming access.

For example:

```mojo
def forward(mut a: String, mut b: String):
    exchange(a, b)  # OK.
```

The two accesses required by `exchange` are covered by independently checked
accesses in the signature of `forward`.

In contrast:

```mojo
def invalid_forward(mut a: String):
    exchange(a, a)  # Error.
```

Both accesses required by `exchange` are derived from the same incoming access.

Moving values into other variables, deriving references, or otherwise changing
how an access is expressed must not manufacture additional exclusivity
guarantees.

These guarantees can also be subdivided when origin analysis establishes that
the resulting accesses are compatible.

For example:

```mojo
def exchange_fields(mut p: Pair):
    swap(p.first, p.second)  # OK.
```

The caller provides one exclusive access to `p`. The implementation can
subdivide that access into exclusive accesses to two independent fields.

There is no need to require the caller to establish separate exclusivity for
each field.

### Compatibility is not always disjointness

It is important to characterize the guarantees established by callers precisely.

Consider:

```mojo
def example(a: String, b: String):
    ...
```

The compiler cannot conclude that `a` and `b` describe independent storage.
Passing the same string to both arguments is valid.

The caller has established compatibility between two immutable accesses, not
disjointness between their origins.

In general, the guarantee established by a caller depends on both the origins
involved and their access modes.

This distinction becomes particularly important when we consider nested origins
and generic abstractions, which may carry collections of both mutable and
immutable origins.

### Checking functions independently

The exclusivity model establishes two complementary responsibilities:

- The caller must establish that the accesses described by the callee's
  interface are compatible.

- The callee must operate within the access permissions described by its
  interface.

This allows functions to be checked independently of their callers and callees.

When a function calls another function, it uses the latter's signature to
determine its access requirements. It does not need to inspect the
implementation.

When checking the implementation of a function, the compiler may rely on the
guarantees that every valid caller must establish.

We can therefore state a central invariant of the exclusivity model:

> A function implementation may rely on an exclusivity guarantee only if that
> guarantee follows from its interface or is established within the
> implementation.

This invariant becomes more difficult to maintain when the types of function
arguments themselves contain origins.

## Nested origins

The accesses we have discussed so far are primarily derived from the argument
conventions of functions.

However, the type of a value can also describe accesses to storage.

### Pointer-like values

Consider Mojo's `Pointer` type, simplified here to illustrate its origin
parameter:

```mojo
struct Pointer[
    mut: Bool,
    //,
    T: AnyType,
    origin: Origin[mut=mut],
]:
    ...
```

A pointer carries an origin that describes the memory to which it refers.

For example:

```mojo
var x = 42
var p = Pointer(to=x)
```

There are two distinct storage locations involved:

- The storage occupied by the pointer `p`.

- The storage occupied by the integer `x`.

The pointer's type carries an origin describing the second storage location.

Conceptually:

```text
origin_of(p)                     origin_of(x)
┌───────────────┐                ┌───────────────┐
│ Pointer       │───────────────>│ Int           │
│               │                │ 42            │
└───────────────┘                └───────────────┘
```

We refer to an origin embedded within the type of a value as a
**nested origin**.

The direct origin of `p` describes the pointer value itself. Its nested origin
describes the storage accessible through the pointer.

These origins are independently relevant to exclusivity checking.

### Nested mutability is independent of argument conventions

Consider:

```mojo
def increment[o: MutOrigin](p: Pointer[Int, o]):
    p[] += 1
```

The argument `p` uses the default immutable argument convention.

Nevertheless, the function can mutate the integer referenced by `p`.

The immutable argument convention prevents mutation of the pointer object
itself. It does not prevent mutation through the mutable origin carried by its
type.

This is analogous to a constant pointer to mutable data in other systems
programming languages.

For exclusivity checking, the function signature describes two accesses:

| Origin            | Access    |
|-------------------|-----------|
| Storage of `p`    | Immutable |
| Nested origin `o` | Mutable   |

The distinction also applies in the opposite direction.

A function may receive a mutable reference to a pointer whose pointee is
immutable. The function may modify the pointer object, subject to its type
constraints, but cannot mutate the referenced storage through its immutable
origin.

The mutability of an argument and the mutability of its nested origins are
independent properties.

### Conflicts between direct and nested accesses

Consider a function that exchanges a pointed-to integer with another integer:

```mojo
def exchange[o: MutOrigin](p: Pointer[Int, o], mut x: Int):
    swap(p[], x)
```

The signature describes three accesses:

| Origin            | Access    |
|-------------------|-----------|
| Storage of `p`    | Immutable |
| Nested origin `o` | Mutable   |
| Storage of `x`    | Mutable   |

The caller must establish compatibility between these accesses.

For example:

```mojo
var a = 42
var b = 100
var p = Pointer(to=a)

exchange(p, b)  # OK.
exchange(p, a)  # Error.
```

In the second call, the mutable access through the nested origin of `p`
conflicts with the mutable access provided through the second argument.

This is necessary even though the pointer argument itself is immutable.

When checking the implementation of `exchange`, the compiler relies on the
caller to establish this guarantee. Otherwise, it would be unable to establish
the validity of the call to `swap`.

Nested origins therefore participate in the same caller-callee exclusivity
contract as ordinary argument origins.

### Conflicts between nested origins

Nested origins can also conflict with one another.

For example:

```mojo
def exchange_pointers[
    a_origin: MutOrigin,
    b_origin: MutOrigin,
](
    a: Pointer[Int, a_origin],
    b: Pointer[Int, b_origin],
):
    swap(a[], b[])
```

Both arguments use the default immutable argument convention. However, both
carry mutable nested origins.

Consider:

```mojo
var x = 42
var y = 100

var p = Pointer(to=x)
var q = Pointer(to=y)

exchange_pointers(p, q)  # OK.
exchange_pointers(p, p)  # Error.
```

In the second call, the compiler must detect the conflict between the two
accesses to the same mutable nested origin.

Having two independent pointer objects would not solve the problem if both
objects carried the same mutable origin.

The storage of the pointers may be independent while the storage described by
their nested origins overlaps.

### Nested origins in composite types

Nested origins are not limited to pointer-like types.

Consider:

```mojo
struct Wrapper[T: AnyType]:
    var value: T
```

If `T` is a pointer type carrying an origin `o`, then `Wrapper[T]` also carries
`o`.

Wrapping a pointer in another struct does not eliminate its ability to access
memory through its nested origin.

The same applies recursively to more complicated types, such as:

```mojo
List[Span[Int, o]]
```

A list of spans owns storage containing span values. Each span provides access
to some externally referenced storage.

Conceptually:

```text
List[Span[Int, o]]
│
└── Owned allocation
    ├── Span ─────────┐
    ├── Span ─────────┼──> Storage described by o
    └── Span ─────────┘
```

The list's owned storage is distinct from the storage described by the spans'
nested origin.

An operation on the list may manipulate its owned storage without accessing the
elements referenced by the spans. Alternatively, an operation may exercise the
nested origin by accessing those elements.

This distinction becomes important when we consider generic containers.

Also note that an origin does not necessarily describe a single runtime address.
Two spans may describe different portions of an allocation while carrying the
same origin. Unless the origin model establishes a finer-grained distinction,
the compiler must conservatively consider their accesses potentially
overlapping.

### Nested origins are a property of types

The existing exclusivity checker derives nested origins from the types of
values.

It does not generally inspect a function's implementation to determine which
origins are actually dereferenced. Nor does it need to inspect the runtime
contents of an object to discover its origins.

Even a type that merely carries an origin as a parameter, without physically
storing a pointer, can contribute nested-origin accesses to exclusivity
checking.

This is an important consequence of making exclusivity part of the function's
interface rather than a property inferred from the implementation.

However, as we discuss below, this approach presents challenges when the type is
abstract or when the function does not actually access memory through its nested
origins.

## The current access model

We can now describe the ordinary exclusivity model in terms of the accesses
associated with a function signature.

Conceptually, a function signature describes a collection of accesses derived
from:

- The conventions of its arguments.

- The nested origins carried by the types of its arguments.

- Any additional origins described by the signature, such as those associated
  with captures or result storage.

- Explicit refinements to its default access contract, where available.

Each access consists of an origin and an access mode.

The compiler checks compatibility between the relevant accesses at a call site,
substituting the origins of the actual arguments.

It is important to preserve the individual identities of these accesses. We
cannot simply deduplicate the origins involved in a call.

For example, the following two accesses conflict:

```text
(origin_of(x), mutable)
(origin_of(x), mutable)
```

Collapsing them into one access would conceal the conflict.

Within the implementation of a function, the compiler can rely on compatibility
guarantees established by the caller, as described above.

The current model works well when the origins involved are individually
identifiable and the default access assumptions accurately describe what a
function needs to do.

There are, however, several important limitations.

## Problems with the current model

### Overly conservative accesses to nested origins

Consider the implementation of pointer equality:

```mojo
struct Pointer[
    mut: Bool,
    //,
    T: AnyType,
    origin: Origin[mut=mut],
]:

    def __eq__(self, rhs: Self) -> Bool:
        ...
```

Pointer equality compares the addresses stored in two pointer values. It does
not need to access the memory to which either pointer refers.

Nevertheless, if the pointers carry the same mutable origin, their default
access contracts describe two conflicting mutable accesses.

Consequently, an expression as simple as:

```mojo
p == q
```

could be rejected when both pointers carry the same mutable origin.

This is not a problem with the semantics of pointer equality. It is a problem
with the access contract associated with the function.

The current implementation works around this problem using a special decorator:

```mojo
    @__unsafe_nested_origins_read_only
    def __eq__(self, rhs: Self) -> Bool:
        ...
```

This causes exclusivity checking to treat the nested-origin accesses as
immutable rather than mutable.

Since immutable accesses may overlap, the pointers can be compared even when
their nested origins are the same.

However, the decorator still does not describe the precise semantics of pointer
equality. The implementation does not merely refrain from mutating the pointees:
it does not access them at all.

There is a meaningful distinction between:

- A function that does not access memory through a nested origin.

- A function that reads memory through a nested origin.

- A function that may mutate memory through a nested origin.

The first function should be permitted to execute even when some other access
mutates the referenced storage. The second function should not.

The existing decorator only partially captures this distinction.

The [function access refinement proposal](origin-access-refinement.md) provides
a more principled way to describe these restrictions for individually
identifiable origins.

### Generic container operations

A more complicated example occurs in `List.append`:

```mojo
struct List[T: Movable]:

    # FIXME: This annotation is needed to support List[Span[x, o]]
    # types with mutable origins.
    @__unsafe_nested_origins_read_only
    def append(mut self, var value: Self.T):
        ...
```

Consider appending a mutable span to a list of mutable spans carrying the same
origin.

The default access model associates a mutable nested-origin access with both the
list and the appended value.

However, appending a span to a list should not require accessing the elements
referenced by the span.

The list implementation needs to manipulate the list's owned storage and move
values into that storage. It may also need to allocate a larger buffer and move
the existing values into it.

None of these operations inherently requires accessing memory through the
origins carried by those values.

There is an additional complication here: `List.append` is generic over `T`.

Unlike `Pointer.__eq__`, it cannot explicitly name all the origins that it does
not access. There may be no such origins, one origin, or many origins, depending
on the concrete element type.

Furthermore, the list implementation invokes operations provided by the
`Movable` trait. To establish that `append` does not access nested origins, we
also need to know whether those operations access nested origins.

The current unsafe decorator allows the implementation to bypass the
conservative exclusivity rules, but it does not establish a checked,
compositional guarantee.

This example illustrates two missing capabilities in the current model:

- A way to describe accesses to nested origins that cannot be individually
  enumerated.

- A way for trait requirements to communicate restrictions on accesses through
  those origins.

These problems are not specific to `List`. They apply generally to generic code
that copies, moves, compares, or otherwise manipulates origin-bearing values.

### Type abstraction and nested origins

Traits allow Mojo functions to abstract over concrete types.

For example:

```mojo
def example[T: AnyType](value: T):
    ...
```

The implementation of `example` does not know the concrete representation of
`T`.

This is normally a desirable property. It allows generic code to be checked
against an interface without depending on implementation details of the types
that satisfy that interface.

However, the concrete type substituted for `T` may carry nested origins.

For example, `T` might be:

```mojo
Int
```

which carries no nested origins, or:

```mojo
Pointer[Int, o]
```

which carries an origin, or a more complicated aggregate carrying multiple
origins.

When checking `example`, the compiler cannot necessarily determine:

- Whether `T` carries any nested origins.

- How many nested origins it carries.

- The identities of those origins.

- The mutability of those origins.

- Whether they overlap with other origins.

We refer to these as **potentially erased nested origins**.

Here, erasure refers to information hidden from the compiler during generic
checking. It does not imply runtime type erasure or dynamic dispatch.

### Erasure is not inherently unsafe

The fact that a type carries origins hidden from a generic implementation is not
itself a soundness problem.

Consider:

```mojo
def read_two[T: AnyType](a: T, b: T):
    pass

def duplicate[T: AnyType](a: T):
    read_two(a, a)
```

If `T` is substituted with a pointer type carrying a mutable origin, the call to
`read_two` conceptually passes two values carrying the same mutable origin.

However, the implementation of `read_two` cannot dereference those pointers
through the `AnyType` interface.

Consequently, this example does not demonstrate an actual conflicting access to
memory.

It would be undesirable to conclude from this example that abstract types must
not contain nested origins. Generic programming fundamentally depends on being
able to abstract over the representations of values.

Instead, we need to distinguish between a value carrying an access capability
and an operation exercising that capability.

Traits become particularly interesting because they can provide operations that
exercise capabilities hidden by type abstraction.

There are two different ways in which this can occur.

## Origins exposed through trait witnesses

A trait can explicitly expose an origin through an associated compile-time
value.

Consider a trait describing a mutable pointer-like abstraction:

```mojo
trait MutableDereferenceable:
    comptime pointee_origin: MutOrigin

    def __getitem__(self) -> ref[Self.pointee_origin] Int:
        ...
```

A concrete implementation might expose an origin parameter of its type:

```mojo
@fieldwise_init
struct IntRef[o: MutOrigin](MutableDereferenceable):
    comptime pointee_origin = Self.o

    var ptr: Pointer[Int, Self.o]

    def __getitem__(self) -> ref[Self.o] Int:
        return self.ptr[]
```

The trait exposes enough information for generic code to obtain a mutable
reference to an integer.

For example, we would like to support:

```mojo
def increment[T: MutableDereferenceable](a: T):
    a[] += 1
```

The compiler knows that the origin of the reference is `T.pointee_origin`, and
that the origin is mutable.

However, it does not know the concrete identity of that origin.

We refer to such an origin as a **witness-rooted origin**, because its identity
is determined by a trait witness.

Unlike a completely erased nested origin, a witness-rooted origin is
individually identifiable. We can name it in generic code and reason about its
relationships with other origins.

Nevertheless, those relationships require care.

### The same witness-rooted origin

Consider:

```mojo
def exchange[T: MutableDereferenceable](a: T, b: T):
    swap(a[], b[])
```

Both references returned by `__getitem__` have the same symbolic origin:

```text
T.pointee_origin
```

The associated value is a property of the type `T`, not a property of each
instance of `T`.

Consequently, the compiler cannot establish independent mutable accesses to
these references merely because they were obtained from different argument
values.

The two arguments might occupy independent storage while providing access to the
same underlying integer.

We must reject the conflicting accesses.

### Different witness-rooted origins

Now consider using two distinct type parameters:

```mojo
def exchange[
    T: MutableDereferenceable,
    U: MutableDereferenceable,
](a: T, b: U):
    swap(a[], b[])
```

The two references have different symbolic origin expressions:

```text
T.pointee_origin
U.pointee_origin
```

However, different symbolic expressions do not necessarily describe independent
storage.

For example, both type parameters might be substituted with the same concrete
type.

Even if the types are different, their associated origins may be the same. Two
completely different pointer-like abstractions could refer to the same
underlying storage.

Therefore, the compiler cannot conclude that witness-rooted origins are disjoint
merely because they have different symbolic representations.

Any valid exclusivity guarantee must come from some additional relationship,
such as one established by the enclosing function's caller.

### Witness-rooted origins and local storage

Although witness-rooted origins require conservative overlap analysis, they are
not arbitrary unknown memory addresses.

Consider:

```mojo
def exchange_with_local[T: MutableDereferenceable](a: T):
    var tmp = 42
    swap(a[], tmp)
```

The concrete identity of `T.pointee_origin` is determined by the type
substituted for `T` before entering the function.

It cannot describe the storage of `tmp`, which is introduced within the
function.

This is a case that we should be able to accept without knowing the concrete
identity of the witness-rooted origin.

The same reasoning does not necessarily apply to incoming arguments:

```mojo
def exchange_with_argument[T: MutableDereferenceable](
    a: T,
    mut x: Int,
):
    swap(a[], x)
```

The origin exposed by `T` may describe the same storage as `x`.

The compiler must not assume that the two are disjoint unless the function's
interface establishes that guarantee.

There is therefore an important distinction between origins rooted in freshly
introduced storage and origins describing storage received from callers.

An additional complication is that a type constructed within a function may
itself carry an origin derived from local storage. Freshness reasoning must
account for where an abstract origin was introduced, rather than treating all
witness-rooted origins identically.

### The problem with witness-rooted origins

Witness-rooted origins introduce a challenge for origin overlap analysis.

We need to reason about abstract origins conservatively enough to prevent
conflicting accesses, but precisely enough to allow ordinary operations such as
incrementing a referenced value or exchanging it with a freshly created local
value.

We may eventually be able to establish additional disjointness properties
through type-based reasoning, but such precision is not necessary to identify
the fundamental correctness requirements.

The more important question is how these abstract origins relate to the
exclusivity guarantees established by function interfaces.

## Origins hidden behind trait requirements

Witness-rooted origins are relatively explicit: a trait exposes an associated
origin, and a generic function can name it.

However, a trait does not need to expose an origin to provide operations that
exercise it.

This leads to a more fundamental problem in the current exclusivity model.

### A motivating example

Consider the following trait:

```mojo
trait IndirectAccess:
    def access(self, mut x: Int):
        ...

    def forward[U: IndirectAccess](self, other: U):
        ...
```

Neither requirement mentions any nested origins.

Now consider a concrete implementation that contains a mutable pointer:

```mojo
@fieldwise_init
struct IntRef[o: MutOrigin](IndirectAccess):
    var ptr: Pointer[Int, Self.o]

    def access(self, mut x: Int):
        swap(self.ptr[], x)

    def forward[U: IndirectAccess](self, other: U):
        other.access(self.ptr[])
```

The `access` method exchanges the integer referenced by the pointer with its
mutable argument.

This is a reasonable implementation.

When checking `access`, the compiler knows that its concrete signature describes
the following accesses:

| Origin                 | Access    |
|------------------------|-----------|
| Storage of `self`      | Immutable |
| Nested origin `Self.o` | Mutable   |
| Storage of `x`         | Mutable   |

Consequently, the compiler can assume that the pointee of `self.ptr` and `x` do
not overlap.

Its caller is responsible for establishing that guarantee.

For a concrete call, this works as expected:

```mojo
var x = 42
var y = 100

var p = IntRef(Pointer(to=x))

p.access(y)  # OK.
p.access(x)  # Error.
```

However, generic code can currently circumvent the check.

### Exercising the soundness hole

Consider:

```mojo
def duplicate[T: IndirectAccess](a: T):
    a.forward(a)
```

This function compiles under the current model.

We can invoke it as follows:

```mojo
var x = 42
var p = IntRef(Pointer(to=x))

duplicate(p)
```

Let us examine each function call.

#### The call to duplicate

```mojo
duplicate(p)
```

The concrete type of `p` carries the mutable origin of `x`.

There is only one argument providing access through that nested origin, so no
conflict is introduced at this call boundary.

#### The call to forward

```mojo
a.forward(a)
```

Within `duplicate`, the type `T` is abstract.

Both arguments to `forward` provide immutable access to the storage occupied by
`a`. Those accesses are compatible.

However, the concrete type of `a` also carries a mutable nested origin.

The call effectively provides two mutable accesses to that origin. The current
exclusivity checker does not see this conflict because the origin is erased by
abstraction of `T`.

#### The call to access

```mojo
other.access(self.ptr[])
```

Within the implementation of `forward`, the concrete type of `self` is known,
but the type `U` of `other` is abstract.

The second argument provides mutable access to the pointee of `self.ptr`.

The first argument also provides mutable access to the same storage through its
erased nested origin.

Again, the current checker does not see the conflict.

#### The call to swap

Finally, the concrete implementation of `access` executes:

```mojo
swap(self.ptr[], x)
```

Both arguments now describe the same integer.

However, the implementation was checked under the assumption that the two
mutable accesses were exclusive.

The complete sequence is:

```text
duplicate(p)
    │
    └── a.forward(a)
            │
            │  Conflict concealed by abstraction of T.
            │
            └── other.access(self.ptr[])
                    │
                    │  Conflict concealed by abstraction of U.
                    │
                    └── swap(self.ptr[], x)
                            │
                            └── Both references access the same integer.
```

This is a violation of the exclusivity invariant.

The example does not require a trait-associated origin, a reference-returning
trait requirement, or an explicitly unsafe operation.

The nested origin is entirely absent from the abstract interface, yet the
concrete implementation is able to exercise it.

### Why this is a soundness problem

The problem is not that the concrete implementation of `access` is inherently
invalid.

The implementation is valid when invoked with compatible accesses. The compiler
should be able to establish this property without knowing all the places where
the method will be called.

The problem is that the interface seen by generic callers does not preserve all
the exclusivity obligations imposed by the concrete implementation.

The concrete implementation relies on a precondition that generic callers have
not established.

In other words, type abstraction has erased part of the contract between caller
and callee.

This violates the compositional nature of the exclusivity model.

Note that this example demonstrates a violation of the exclusivity invariant,
not necessarily observable memory corruption in this particular integer example.

Nevertheless, the invariant is one that implementations of memory-manipulating
algorithms and compiler optimizations are intended to rely upon. We cannot
consider exclusivity checking sound if ordinary checked code can circumvent it.

### Why conservative treatment alone is insufficient

One possible response would be to conservatively assume that every abstract type
may carry arbitrary mutable nested origins.

This would prevent generic callers from silently ignoring the access
requirements of concrete implementations.

However, it would also reject many operations that never exercise nested
origins.

For example, our earlier function:

```mojo
def read_two[T: AnyType](a: T, b: T):
    pass
```

would be conservatively considered to make potentially conflicting accesses when
called with the same argument twice, despite doing nothing.

Similarly, many generic container operations, move operations, and equality
comparisons would encounter unnecessary exclusivity conflicts.

The challenge is therefore not simply making exclusivity checking more
conservative.

We need a model that preserves exclusivity obligations through abstraction while
retaining enough information about operations to avoid unnecessary restrictions.

## Open problems

The preceding discussion identifies several related problems that need to be
addressed to establish a complete exclusivity model.

### 1. Describing accesses to nested origins

The current default treatment of nested origins is overly conservative for
operations that manipulate reference-bearing values without exercising their
reference capabilities.

Pointer comparison and moving values are important examples.

We need to distinguish operations that perform no nested-origin accesses from
operations that perform immutable or mutable nested-origin accesses.

The existing nested-origin decorators provide partial workarounds, but they do
not provide a general, checked, compositional model.

The [function access refinement proposal](origin-access-refinement.md)
establishes a foundation for addressing this problem.

### 2. Reasoning about witness-rooted origins

An origin exposed through a trait-associated value has an identifiable symbolic
representation but an unknown concrete identity.

Distinct witness-rooted origins may overlap with one another or with other
incoming origins.

However, an origin determined by an incoming type parameter cannot describe
storage freshly introduced within the function.

We need conservative overlap rules that account for these distinctions without
treating witness-rooted origins as entirely unrestricted wildcards.

We should be able to establish a sound initial model without requiring
sophisticated type-based alias analysis.

### 3. Preserving potentially erased nested origins

The compiler must account for origins carried by abstract types, even when it
cannot individually identify those origins.

Such an abstraction may represent an empty collection of origins or a collection
containing multiple mutable and immutable origins.

Exclusivity checking must preserve the obligations associated with that
collection through generic calls and composite types.

In particular, wrapping a value in another type or abstracting it through a
trait must not erase the exclusivity obligations associated with its nested
origins.

### 4. Describing the access contracts of generic operations

Conservatively accounting for erased nested origins is not practical unless
generic operations can communicate restrictions on their accesses.

In particular, generic implementations need to be able to rely on access
guarantees provided by trait requirements.

For example, a generic container that moves values needs to know whether the
move operation exercises the nested origins carried by those values.

Such guarantees must be part of the interface of the operation, rather than
inferred from the implementation of an eventual concrete witness.

They must also be preserved by trait conformance checking and function type
conversions.

### 5. Preserving incoming exclusivity guarantees

A function receiving two independently checked accesses should be able to
forward those accesses without needing to establish their compatibility from
scratch.

This applies equally to ordinary origins and collections of potentially erased
nested origins.

However, duplicating an incoming access must not manufacture an additional
compatibility guarantee.

Nor should the compiler assume that two collections of origins are disjoint
merely because their accesses are compatible.

We need to preserve the distinction between the origins associated with a value
and the exclusivity guarantees associated with an incoming access to those
origins.

This becomes particularly important when a witness-rooted origin exposes part of
an otherwise erased collection of nested origins.

### 6. Preserving compositional checking

Mojo checks generic implementations against their declared interfaces rather
than relying on the details of eventual concrete instantiations.

Any solution to these problems should preserve this property.

In particular, it should not require callers to analyze function implementations
to discover their access behavior, nor should it require checking to be deferred
until generic elaboration reveals the concrete identities of origins.

The goal is to maintain the same caller-callee contract across all abstraction
boundaries.

## Summary

Exclusivity checking allows Mojo programs to combine the flexibility of
reference semantics with the ability to reason locally about memory accesses.

The basic model is straightforward: immutable accesses may overlap, whereas
mutable accesses require exclusivity. Mojo uses origins to reason symbolically
about the storage involved in those accesses.

The model becomes more interesting when values carry nested origins. Accessing a
value and accessing memory through the origins carried by that value are
distinct operations, potentially subject to different access restrictions.

Generic programming introduces additional complexity because type abstraction
can conceal nested origins. Those origins may be explicitly exposed through
trait-associated values, or their existence may be entirely hidden behind trait
requirements.

The current model is simultaneously too conservative when values carry known
nested origins that are not accessed, and insufficiently conservative when
nested origins are erased through abstraction.

These problems are related. Solving them requires a way to preserve access
obligations across abstraction boundaries while allowing interfaces to describe
the accesses that their implementations are permitted to perform.

The fundamental requirement is that a function implementation must never rely on
an exclusivity guarantee that its caller has not established.

The companion proposal, *Making exclusivity checking compositional in Mojo*,
develops a solution to these problems by extending the origin model and the
`accesses` feature.

## References

- [Mojo manual: Ownership and argument conventions](https://mojolang.org/docs/manual/values/ownership/).

- [Mojo manual: Lifetimes, origins, and references](https://mojolang.org/docs/manual/values/lifetimes/).

- [Mojo origin and lifetime design](origin-design.md).

- [Refining function access sets in Mojo](origin-access-refinement.md).

- [Exclusivity checking regression tests](../test/mojo-parser/exprs/exclusivity_diags.mojo).

- *Making exclusivity checking compositional in Mojo* — companion proposal.
